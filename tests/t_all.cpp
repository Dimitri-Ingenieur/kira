// SPDX-License-Identifier: Apache-2.0
// t_all MODEL TOKENS.txt TEXT.txt OUT.bin: speed with the real model and the logits of TOKENS, everything with one load
#include "../src/engine.h"
#include "../src/sampler.h"
#include "../src/tokenizer.h"
#include <cstring>
#include <fstream>
#include <sstream>
int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "t_all MODEL TOKENS.txt TEXT.txt OUT.bin\n"); return 2; }
    try {
        setvbuf(stdout, nullptr, _IOLBF, 0);
        (void) keep_in_place();
        std::vector<int> tok, lng;
        { std::ifstream f(argv[2]); for (int t; f >> t;) tok.push_back(t); }
        EngineOptions o;
        o.model = argv[1]; o.ctx = 65536; o.ubatch = (int) env_int("UB", 4096);
        o.store.usage_file = getenv("STATS") ? getenv("STATS") : "";
        const double tl = now_s();
        Engine e(o);
        printf("loaded in %.1f s\n", now_s() - tl);
        Experts & x = e.experts();
        { Tokenizer t(e.file()); std::ifstream f(argv[3]); std::stringstream ss; ss << f.rdbuf(); t.encode(ss.str(), false, lng); }
        const size_t V = (size_t) e.hp().n_vocab;
        auto prompt = [&](const std::vector<int> & v, int n, bool all, const char * out) {
            if (n > (int) v.size()) return;
            e.clear();
            const StoreStats a = x.st;
            const double t0 = now_s();
            const float * l = e.eval(v.data(), n, all);
            const double d = now_s() - t0, s = vmax(1.0, (double) (x.st.vram + x.st.ram + x.st.disk - a.vram - a.ram - a.disk));
            printf("prompt %5d tokens%s, %d lanes, few %3d: %7.2f s = %6.1f tokens/s   experts VRAM %.1f%% RAM %.1f%% disk %.2f%%, %llu streamed\n", n, all ? ", all logits" : "", x.n_lanes, x.few_most, d, n / d,
                   100 * (double) (x.st.vram - a.vram) / s, 100 * (double) (x.st.ram - a.ram) / s, 100 * (double) (x.st.disk - a.disk) / s, (unsigned long long) (x.st.streamed - a.streamed));
            if (out) { FILE * f = fopen(out, "wb"); i32 hd[2] = {n, (i32) V}; fwrite(hd, 4, 2, f); fwrite(l, 4, (size_t) n * V, f); fclose(f); }
        };
        auto answer = [&](int n, int gen, int parts) {
            e.clear();
            const float * z = e.eval(lng.data(), n);
            SampleOptions so;
            so.temp = 0.7f; so.seed = 1;
            Sampler sm(so, (int) V);
            std::vector<int> made;
            for (int r = 0; r < parts; r++) {
                const Profile a = e.prof;
                const StoreStats b = x.st;
                const double t0 = now_s();
                for (int k = 0; k < gen; k++) { const int id = sm.pick(z, made); made.push_back(id); z = e.eval(&id, 1); }
                const double d = now_s() - t0, f = 1e3 / gen, s = vmax(1.0, (double) (x.st.vram + x.st.ram + x.st.disk - b.vram - b.ram - b.disk));
                printf("answer after %d tokens, part %d: %5.2f tokens/s, %.1f ms: GPU until routing %.1f, CPU experts %.1f, disk %.1f; VRAM %.1f%% RAM %.1f%% disk %.2f%%; per token %.1f streamed, %.2f swapped\n", n, r + 1, gen / d, d * f,
                       (e.prof.route_wait - a.route_wait) * f, (x.st.t_cpu - b.t_cpu) * f, (x.st.t_disk - b.t_disk) * f, 100 * (double) (x.st.vram - b.vram) / s, 100 * (double) (x.st.ram - b.ram) / s,
                       100 * (double) (x.st.disk - b.disk) / s, (double) (x.st.streamed - b.streamed) / gen, (double) (x.st.swaps - b.swaps) / gen);
            }
        };
        auto passes = [&](int n, int gen) {       // the text goes on, several tokens at a time
            e.clear();
            e.eval(lng.data(), n);
            for (int r = 0, at = n; r < 2; r++) for (int m : {1, 2, 3, 4}) {
                const Profile a = e.prof;
                const StoreStats b = x.st;
                const double t0 = now_s();
                int k = 0;
                for (; k * m < gen; k++, at += m) e.eval(lng.data() + at, m, m > 1);
                const double d = now_s() - t0, f = 1e3 / k, s = vmax(1.0, (double) (x.st.vram + x.st.ram + x.st.disk - b.vram - b.ram - b.disk));
                printf("%d tokens per pass: %.1f ms per pass, %.1f per token: GPU until routing %.1f, CPU experts %.1f; VRAM %.1f%%, %.1f experts per layer\n", m, d * f, d * f / m, (e.prof.route_wait - a.route_wait) * f, (x.st.t_cpu - b.t_cpu) * f, 100 * (double) (x.st.vram - b.vram) / s, s / k / e.hp().n_layer);
            }
        };
        const std::string what = getenv("DO") ? getenv("DO") : "logits,lanes,few,answer,passes,long,profile";
        auto on = [&](const char * w) { return what.find(w) != std::string::npos; };
        prompt(tok, (int) tok.size(), true, on("logits") ? argv[4] : nullptr);
        const int L = x.n_lanes, F = x.few_most;
        if (on("lanes")) for (int n : {128, 512, 1428, 4096}) for (int k = 0; k < 4; k++) { x.n_lanes = k & 1 ? 1 : L; prompt(lng, n, false, nullptr); }
        x.n_lanes = L;
        if (on("few")) { for (int n : {1428, 4096}) for (int k = 0; k < 2; k++) for (int f : {8, 12, 16, 24, 32}) { x.few_most = f; prompt(lng, n, false, nullptr); } }
        x.few_most = F;
        if (on("answer")) answer(512, 48, 3);
        if (on("passes")) passes(512, 48);
        if (on("long")) prompt(lng, 16384, false, nullptr);
        if (on("profile")) {
            for (int n : {1428, 4096}) { e.device().profile(true); prompt(lng, n, false, nullptr); e.device().profile(false); }
            e.device().profile(true); { int id = 5; for (int i = 0; i < 12; i++) e.eval(&id, 1); } e.device().profile(false);
        }
    } catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
}
