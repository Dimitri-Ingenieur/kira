// SPDX-License-Identifier: Apache-2.0
// t_fault [seed]
// A read from the disk that fails must end the call with an error and leave nothing wrong behind: afterwards the engine
// gives the same logits as before.  While loading it must end in an exception and not in a crash.  REAL=1: on the GPU.
#include "../src/engine.h"
#include "../src/tiny.h"
#include <cmath>
#include <dlfcn.h>
#include <random>
#include <unistd.h>

static std::atomic<int> fuse{0}, reads{0};        // the n-th read from now on fails, 0 = none
static std::atomic<u64> from{0}, to{0}, lost{0};  // all reads of this part of the file fail; so many did
extern "C" ssize_t pread(int fd, void * d, size_t n, off_t o) {      // takes the place of the C library's
    static ssize_t (* const real)(int, void *, size_t, off_t) = (ssize_t (*)(int, void *, size_t, off_t)) dlsym(RTLD_NEXT, "pread");
    reads++;
    if ((u64) o >= from && (u64) o + n <= to) { lost++; errno = EIO; return -1; }
    int f = fuse.load();
    while (f > 0 && !fuse.compare_exchange_weak(f, f - 1)) {}
    if (f == 1) { errno = EIO; return -1; }
    return real(fd, d, n, o);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setenv("KIRA_EXACT", "1", 1);               // otherwise the logits depend on where the experts lie
    const char * tmp = getenv("TMPDIR");
    const std::string file = strf("%s/kira-fault-%d.gguf", tmp && *tmp ? tmp : "/tmp", (int) getpid());
    std::mt19937 r(argc > 1 ? (unsigned) atoi(argv[1]) : 1);
    int bad = 0;
    try {
        write_tiny(file, 1, TINY_SMALL);
        EngineOptions o;
        o.model = file; o.emulate = !getenv("REAL"); o.ctx = 2048; o.ubatch = 256; o.io_threads = 6; o.verbose = false;
        o.store.vram_gb = 0.02; o.store.ram_gb = 0.03;                // most experts stay on the disk
        {
            Engine e(o);
            const size_t V = (size_t) e.hp().n_vocab;
            std::vector<int> tok(32);
            for (int & t : tok) t = (int) (r() % V);
            auto all = [&] {                      // 20 tokens at once, the others one by one
                std::vector<float> out;
                e.clear();
                for (size_t i = 0; i < tok.size();) { const int n = i ? 1 : 20; const float * l = e.eval(&tok[i], n, true); out.insert(out.end(), l, l + (size_t) n * V); i += (size_t) n; }
                return out;
            };
            auto off = [&](const std::vector<float> & a, const std::vector<float> & b) {       // largest relative deviation of a position
                double s = 0, d = 0, w = 0;
                for (size_t i = 0; i < a.size(); i++) {
                    s += (double) a[i] * a[i]; d += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
                    if (i % V == V - 1) { w = vmax(w, std::isfinite(d) ? sqrt(d / s) : 1e9); s = d = 0; }
                }
                return w;
            };
            const double t0 = now_s();
            std::vector<std::vector<float>> good{all()};
            printf("%.1f s per run\n", now_s() - t0);
            const int rounds = (int) env_int("ROUNDS", 40);
            int failed = 0, stuck = 0, wrong = 0;
            double most = 0;
            for (int k = 0; k < rounds; k++) {
                fuse = 1 + (int) (r() % 1200);
                try { all(); } catch (const std::exception &) { failed++; }
                fuse = 0;
                try {
                    const std::vector<float> now = all();
                    double w = 1e9;
                    for (auto & g : good) w = vmin(w, off(g, now));
                    // two experts may be equally good up to the last bit: then the same comes out now and then without a failure
                    for (int i = 0; i < 25 && w > 0.005; i++) if (off(now, all()) < 0.005) { good.push_back(now); w = 0; }
                    wrong += w > 0.005;
                    most = vmax(most, w);
                } catch (const std::exception & x) { if (!stuck++) printf("still failing: %s\n", x.what()); }
            }
            if (good.size() > 1) printf("%zu outcomes are possible without a failure (a tie between two experts)\n", good.size());
            printf("%d rounds with a failing read: %d ended with an error; afterwards %d still failed and %d gave other logits (largest deviation %.1e)\n", rounds, failed, stuck, wrong, most);
            bad += stuck + wrong + (failed < rounds / 4);

            // The rows of the n-gram table for the next batch are read ahead.  Here that fails, and the prompt is stopped before it
            // needs them: nothing of this error may be left when the prompt comes back.
            const int half = o.ubatch;
            std::vector<int> text(2 * (size_t) half, 5);
            for (size_t i = (size_t) half; i < text.size(); i++) text[i] = (int) (r() % V);
            for (int n : {half, 1}) { e.clear(); e.eval(text.data(), n); }           // now the rows of the first half are in memory
            e.clear();
            const Gguf g(file);
            const GgufTensor & rows = g.need("per_layer_token_embd.weight");
            from = rows.off + 4096; to = rows.off + rows.bytes - 4096;
            e.on_progress = [&](int done, int) { return done < half; };
            const bool stopped = !e.eval(text.data(), 2 * half);
            to = 0;
            e.on_progress = nullptr;
            const int kept = e.reuse(text);
            e.eval(text.data() + kept, 2 * half - kept);                             // throws if the error is still there
            printf("a prompt was stopped while %d reads for its next batch failed; it came back with %d tokens kept\n", (int) lost.load(), kept);
            bad += !stopped || !lost || kept != half;
        }
        int thrown = 0;
        const int loads = (int) env_int("LOADS", 40);
        reads = 0;
        if (loads) { Engine e(o); }
        const unsigned per = (unsigned) reads.load();
        for (int k = 0; k < loads; k++) {
            fuse = 2 + (int) (r() % vmax(1u, per - 1));                 // the first read only asks whether the file can be read directly
            try { Engine e(o); } catch (const std::exception &) { thrown++; }
            fuse = 0;
        }
        printf("%d loads with a failing read (one of %u): %d ended with an exception, none with a crash\n", loads, per, thrown);
        bad += thrown < loads;
    } catch (const std::exception & e) { printf("error: %s\n", e.what()); bad++; }
    unlink(file.c_str());
    printf("%s\n", bad ? "SOMETHING IS WRONG" : "ok");
    return bad != 0;
}
