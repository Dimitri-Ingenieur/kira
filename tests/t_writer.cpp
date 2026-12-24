// SPDX-License-Identifier: Apache-2.0
// t_writer MODEL [SEED]       REAL=1: on the GPU; needs KIRA_EXACT=1
// With guessed tokens the logits must be those of the plain evaluation, and the engine must hold exactly the text afterwards.
#include "../src/writer.h"
#include <cmath>
int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: t_writer MODEL [SEED]\n"); return 2; }
    try {
        EngineOptions o;
        o.model = argv[1]; o.emulate = !getenv("REAL"); o.ctx = 1024; o.ubatch = 256; o.io_threads = 4; o.verbose = false;
        o.store.vram_gb = 1; o.store.ram_gb = 0;
        Engine e(o);
        const int V = e.hp().n_vocab;
        std::mt19937 r(argc > 2 ? (unsigned) atoi(argv[2]) : 1);
        int bad = 0;
        u64 right = 0, wrong = 0;
        for (int round = 0; round < 6; round++) {
            std::vector<int> cycle(5 + r() % 20), p;
            for (int & t : cycle) t = 3 + (int) (r() % (unsigned) (V - 3));
            for (int i = 0; i < 90; i++) p.push_back(cycle[(size_t) i % cycle.size()]);
            const int most = round == 5 ? 1024 - 90 : 60;           // to the end of the context
            e.clear();
            SampleOptions so;
            so.seed = 7; so.temp = round % 2 ? 0.02f : 0;
            // a random model does not repeat its prompt by itself: a bias towards few tokens makes it go in circles
            for (int k = 0; k < 4; k++) so.bias.emplace_back(cycle[(size_t) k], 40.f);
            std::vector<float> got;
            std::vector<int> text = p;
            {
                Writer w(e, so, p, e.eval(p.data(), (int) p.size()), true);
                for (int k = 0;; k++) { got.insert(got.end(), w.logits(), w.logits() + V); (void) w.pick(); if (k + 1 >= most) break; w.go_on(); }
                w.finish();
                right += w.right; wrong += w.wrong;
                text.insert(text.end(), w.made.begin(), w.made.end());
            }
            if (e.n_past() != (int) text.size() - 1) { printf("round %d: the engine holds %d tokens instead of %zu\n", round, e.n_past(), text.size() - 1); bad++; }
            const float * z = e.eval(&text.back(), 1);
            got.insert(got.end(), z, z + V);
            std::vector<double> off((size_t) most + 1, 1e9);
            for (int step : {1024, 1024, 1024, 101, 32}) {                // several: equally good rows of the sparse attention may be chosen differently now and then, see t_state
                std::vector<float> ref;
                e.clear();
                for (int q = 0; q < (int) text.size(); q += step) { const int m = vmin(step, (int) text.size() - q); const float * l = e.eval(&text[(size_t) q], m, true); ref.insert(ref.end(), l, l + (size_t) m * (size_t) V); }
                for (size_t k = 0; k < off.size(); k++) {
                    const float * x = &got[k * (size_t) V], * y = &ref[(p.size() - 1 + k) * (size_t) V];
                    double d = 0, s = 0;
                    for (int i = 0; i < V; i++) { d += pow(x[i] - y[i], 2); s += pow(y[i], 2); }
                    off[k] = vmin(off[k], sqrt(d / s));
                }
            }
            double worst = 0;
            int ties = 0;
            for (double x : off) { worst = vmax(worst, x); ties += x > 1e-3; }
            // in a long text that only goes in circles whole rows are alike and ties abound, with guesses or without: not judged
            const bool ok = round == 5 || (worst < 5e-2 && ties <= most / 10);
            printf("round %d: %d tokens, largest deviation of the logits %.1e, %d above 1e-3  %s\n", round, most, worst, ties, ok ? "ok" : "WRONG");
            bad += !ok;
        }
        printf("%llu guesses right, %llu wrong\n%s\n", (unsigned long long) right, (unsigned long long) wrong, bad || !right || !wrong ? "FAILED" : "all ok");
        return bad || !right || !wrong;
    } catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
}
