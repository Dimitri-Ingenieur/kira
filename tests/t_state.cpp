// SPDX-License-Identifier: Apache-2.0
// t_state MODEL TOKENS.txt [vram_mb ram_mb]       REAL=1: on the GPU; experts in the RAM need KIRA_EXACT=1
// Pruned prompts, single tokens after a prompt, checkpoints, prompt reuse and taking tokens back must all give the logits
// of a plain evaluation.  There are several of these: the rows of the window and the keys are stored as fp16, now and then that
// makes two of them equally good, and then the last bit of a sum decides which one is taken.
#include "../src/engine.h"
#include <cmath>
#include <fstream>
#include <algorithm>
static int bad = 0;
int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: t_state MODEL TOKENS.txt [VRAM_MB RAM_MB]\n"); return 2; }
    try {
        std::vector<int> tok;
        { std::ifstream f(argv[2]); int t; while (f >> t) tok.push_back(t); }
        EngineOptions o;
        o.model = argv[1]; o.emulate = !getenv("REAL"); o.ctx = 4096; o.ubatch = (int) env_int("UB", 256); o.io_threads = 4; o.verbose = false;
        o.store.vram_gb = argc > 3 ? atof(argv[3]) / 1000 : 1; o.store.ram_gb = argc > 4 ? atof(argv[4]) / 1000 : 0;
        Engine e(o);
        const size_t V = (size_t) e.hp().n_vocab;
        typedef std::vector<std::vector<float>> Plain;
        auto plain = [&](const std::vector<int> & t) {                    // the logits of all positions, evaluated in pieces of different length
            Plain v;
            for (int step : {4096, 4096, 4096, 101, 32}) {
                e.clear();
                v.emplace_back();
                for (int p = 0; p < (int) t.size(); p += step) { const int m = vmin(step, (int) t.size() - p); const float * l = e.eval(&t[(size_t) p], m, true); v.back().insert(v.back().end(), l, l + (size_t) m * V); }
            }
            return v;
        };
        Plain L = plain(tok);
        int ties = 0;
        auto cmp = [&](const char * what, const float * l, int pos) {     // l: logits after tok[pos]
            double err = 1e9; bool same = false;
            for (auto & x : L) {
                double s = 0, d = 0; size_t a = 0, b = 0;
                const float * r = &x[(size_t) pos * V];
                for (size_t i = 0; i < V; i++) { s += r[i] * r[i]; d += (r[i] - l[i]) * (r[i] - l[i]); if (r[i] > r[a]) a = i; if (l[i] > l[b]) b = i; }
                if (sqrt(d / s) < err) { err = sqrt(d / s); same = a == b; }
            }
            const bool tie = err >= 1e-3 && same && err < 5e-2, ok = err < 1e-3 || tie;     // yet another outcome
            ties += tie;
            bad += !ok;
            printf("%-46s position %4d  relative error %.1e  %s\n", what, pos, err, tie ? "ok (a tie went the other way)" : ok ? "ok" : "DIFFERENT");
        };
        auto gen = [&](const char * what, int from, int to, int step) {
            for (int p = from; p < to; p += step) { const int m = vmin(step, to - p); const float * l = e.eval(&tok[(size_t) p], m); if (p + m == to || p == from) cmp(what, l, p + m - 1); }
        };
        e.clear();
        cmp("pruned prompt", e.eval(tok.data(), 640), 639);
        gen("single tokens after it", 640, 652, 1);
        e.checkpoint();
        gen("three at a time", 652, 670, 3);
        std::vector<int> p(tok.begin(), tok.begin() + 690);
        for (int i = 660; i < 690; i++) p[(size_t) i] = tok[(size_t) i];
        p[665] ^= 1;                                                      // differs from 665 on
        int c = e.reuse(p);
        printf("reuse with 665 common tokens: %d kept\n", c);
        bad += c != 665 && c != 652;
        gen("after reuse", c, 690, 690 - c);
        e.clear();
        e.eval(tok.data(), 200); e.checkpoint();
        e.eval(&tok[200], 101); e.checkpoint();                           // odd position: a half pair is open
        e.eval(&tok[301], 299);
        std::vector<int> r(tok.begin(), tok.begin() + 420);
        r[350] ^= 1;
        c = e.reuse(r);
        printf("reuse with 350 common tokens: %d kept\n", c);
        bad += c != 301;
        gen("after a checkpoint at an odd position", c, 330, 1);
        gen("  and a batch", 330, 420, 90);
        r.resize(410); r[250] ^= 1;                                       // too short for the rows that are there
        c = e.reuse(r);
        printf("reuse with 250 common tokens: %d kept\n", c);
        bad += c != 200;
        gen("after the first checkpoint", c, 410, 210);
        r.assign(tok.begin(), tok.begin() + 560); r[380] ^= 1;            // long enough
        c = e.reuse(r);
        printf("reuse with 380 common tokens: %d kept\n", c);
        bad += c != 380;
        gen("directly", c, 560, 180);
        r.assign(tok.begin(), tok.begin() + 300); r[100] ^= 1;
        c = e.reuse(r);
        printf("reuse with 100 common tokens: %d kept\n", c);
        bad += c != 0;
        gen("from the start", 0, 300, 300);
        for (int k = 1; k <= 3; k++) {                                    // drafts that are thrown away
            int w[4] = {tok[(size_t) (299 + k)], 7, 8, 9};
            e.eval(w, 4); e.drop(3);
        }
        gen("after dropped drafts", 303, 311, 1);
        std::vector<int> same(tok.begin(), tok.begin() + 311);
        c = e.reuse(same);
        printf("reuse of the very same prompt: %d kept\n", c);
        bad += c != 310;
        gen("last token again", c, 311, 1);
        e.clear();                                                        // a stopped prompt
        e.on_progress = [](int done, int) { return done < 400; };
        if (e.eval(tok.data(), 690)) { bad++; printf("the prompt was not stopped\n"); }
        printf("stopped after %d tokens\n", e.n_past());
        std::vector<int> shorter(tok.begin(), tok.begin() + 530), longer(tok.begin(), tok.begin() + 695);
        c = e.reuse(longer);
        printf("continue with a longer prompt: %d kept\n", c);
        bad += c != 512 || e.reaches(600) || !e.reaches(695);             // a stop on the way would need rows that the stopped prompt left out
        e.on_progress = nullptr;
        gen("after a stopped prompt", c, 695, 695 - c);
        e.checkpoint(1);
        gen("next token", 695, 697, 1);
        shorter.assign(tok.begin(), tok.begin() + 700);
        shorter[694] ^= 1;                                                // as after <think>: only the last prompt token differs
        c = e.reuse(shorter);
        printf("back to one token before the end of the prompt: %d kept\n", c);
        bad += c != 694;
        gen("again from there", c, 698, 1);
        e.clear();
        e.on_progress = [](int done, int) { return done < 400; };
        (void) e.eval(tok.data(), 690);
        e.on_progress = nullptr;
        shorter.assign(tok.begin(), tok.begin() + 530);                   // needs rows the stopped prompt left out
        c = e.reuse(shorter);
        printf("a shorter prompt after a stopped one: %d kept\n", c);
        bad += c != 0;
        gen("shorter prompt", c, 530, 530 - c);
        e.clear();                                                        // two conversations take turns
        std::vector<int> two(tok.rbegin(), tok.rbegin() + 420), one(tok.begin(), tok.begin() + 460);
        Plain L2 = plain(two);
        e.clear();
        e.eval(tok.data(), 333); e.checkpoint(1);
        gen("first conversation", 333, 340, 1);
        c = e.reuse(two);
        printf("another conversation: %d kept\n", c);
        bad += c != 0;
        e.eval(two.data(), 400); e.checkpoint(1);
        c = e.reuse(one);
        printf("back to the first conversation: %d kept\n", c);
        bad += c != 340;
        gen("it goes on", c, 460, 460 - c);
        L.swap(L2); tok.swap(two);
        c = e.reuse(tok);
        printf("back to the second conversation: %d kept\n", c);
        bad += c != 400;
        gen("it goes on", c, 420, 5);
        L.swap(L2); tok.swap(two);
        one.resize(400); one[335] ^= 1;                                   // the first one, but the last question is another
        c = e.reuse(one);
        printf("an earlier point of the first conversation: %d kept\n", c);
        bad += c != 332;
        gen("from there", c, 335, 3);
        e.clear();                                                        // a conversation that comes back brings only its last window along
        e.eval(tok.data(), 640); e.checkpoint(1);
        (void) e.reuse(two);
        e.eval(two.data(), 400);
        r.assign(tok.begin(), tok.begin() + 645);
        c = e.reuse(r);
        printf("back to a long conversation: %d kept\n", c);
        bad += c != 640;
        r.assign(tok.begin(), tok.begin() + 690); r[300] ^= 1;
        c = e.reuse(r);
        printf("with only 300 common tokens then: %d kept\n", c);
        gen("from there", c, 690, 690 - c);
        e.clear();                                                        // a snapshot knows the first half of its last pair only
        e.eval(tok.data(), 28); e.checkpoint();
        e.eval(&tok[28], 650);
        r.assign(tok.begin(), tok.begin() + 90); r[60] ^= 1;
        c = e.reuse(r);
        printf("back to an early checkpoint: %d kept\n", c);
        bad += c != 28;
        gen("from there", c, 60, 60 - c);
        r[15] ^= 1;
        c = e.reuse(r);
        printf("with only 15 common tokens then: %d kept\n", c);
        r.assign(tok.begin(), tok.begin() + 60);
        gen("from there", c, 60, 60 - c);
        e.clear();                                                        // only the first token in common with one that waits: too few for the layers that take two at a time
        r = {tok[0], tok[1] ^ 1};
        e.eval(r.data(), 2); e.checkpoint(1);
        (void) e.reuse(two);
        e.eval(two.data(), 40);
        r.assign(tok.begin(), tok.begin() + 90);
        c = e.reuse(r);
        printf("one common token: %d kept\n", c);
        bad += c != 1;
        gen("from there", c, 4, 1);
        gen("  and on", 4, 90, 86);
        e.clear();                                                        // so many checkpoints that a new one drops an old one
        std::vector<int> odd(tok.begin(), tok.begin() + 1000);
        odd[100] ^= 1;
        for (size_t i = 0; i < 200; i += 8) { e.eval(&odd[i], 8); e.checkpoint(); }
        e.eval(&odd[200], 800);
        r.assign(tok.begin(), tok.begin() + 150);
        c = e.reuse(r);
        printf("many checkpoints and 100 common tokens: %d kept\n", c);
        bad += c != 96;
        gen("from there", c, 150, 150 - c);
        e.clear();                                                        // as far back as the ring of the window reaches: the row before is overwritten
        e.eval(tok.data(), 1000, true);                                   // with all rows of the upper layers
        try { for (;;) e.drop(1); } catch (const std::exception &) {}
        const int edge = e.n_past();
        odd.assign(tok.begin(), tok.begin() + 1000);
        odd[(size_t) edge - 1] ^= 1;
        e.clear();
        e.eval(odd.data(), 1000, true);
        r.assign(odd.begin(), odd.begin() + edge + 2); r[(size_t) edge] ^= 1;
        c = e.reuse(r);
        e.eval(&r[(size_t) c], edge + 1 - c); e.checkpoint(1);
        (void) e.reuse(two);
        e.eval(two.data(), 40);
        const int back = e.reuse(odd);
        r.assign(tok.begin(), tok.begin() + edge + 4);
        printf("back to the edge at %d: %d kept, after another conversation %d", edge, c, back);
        bad += c != edge || back != edge;
        c = e.reuse(r);
        printf(", with one token less in common %d\n", c);
        gen("from there", c, edge, edge - c);
        gen("  and on", edge, edge + 4, 1);
        try { std::vector<int> big(5000, 5); e.clear(); e.eval(big.data(), 5000); bad++; printf("too long a prompt was accepted\n"); } catch (const std::exception & x) { printf("too long a prompt: %s\n", x.what()); }
        gen("after the refused prompt", 0, 90, 90);
        if (ties > 6) { bad++; printf("%d ties are too many to be ties\n", ties); }
        printf("%s\n", bad ? "FAILED" : "all ok");
        return bad != 0;
    } catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
}
