// SPDX-License-Identifier: Apache-2.0
// t_engine MODEL TOKENS.txt OUT.bin batch[,batch...] [vram_mb ram_mb]
// Evaluates the tokens in batches of the given sizes (the last size repeats) and writes all logits.  REAL=1: on the GPU.
#include "../src/engine.h"
#include <cstring>
#include <fstream>
#include <sstream>
int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: t_engine MODEL TOKENS.txt OUT.bin BATCH[,BATCH...] [VRAM_MB RAM_MB]\n"); return 2; }
    try {
        std::vector<int> tok, sz;
        { std::ifstream f(argv[2]); int t; while (f >> t) tok.push_back(t); }
        { std::stringstream ss(argv[4]); std::string x; while (std::getline(ss, x, ',')) sz.push_back(atoi(x.c_str())); }
        EngineOptions o;
        o.model = argv[1]; o.emulate = !getenv("REAL"); o.ctx = (int) env_int("CTX", 4096); o.ubatch = (int) env_int("UB", 512); o.io_threads = (int) env_int("IO", 4);
        o.store.vram_gb = argc > 5 ? atof(argv[5]) / 1000 : 0.02; o.store.ram_gb = argc > 6 ? atof(argv[6]) / 1000 : 1;
        o.verbose = getenv("V") != nullptr; o.store.stream = !getenv("NOSTREAM");
        Engine e(o);
        FILE * f = fopen(argv[3], "wb");
        i32 hd[2] = {(i32) tok.size(), e.hp().n_vocab};
        fwrite(hd, 4, 2, f);
        const double t0 = now_s();
        size_t k = 0;
        for (size_t i = 0; i < tok.size();) {
            const int n = (int) vmin(tok.size() - i, (size_t) sz[vmin(k++, sz.size() - 1)]);
            const float * l = e.eval(&tok[i], n, true);
            fwrite(l, 4, (size_t) n * (size_t) e.hp().n_vocab, f);
            i += (size_t) n;
        }
        fclose(f);
        fprintf(stderr, "%zu tokens in %.1f s; %s; launches per token %.0f; engram rows %s\n", tok.size(), now_s() - t0, e.experts().summary().c_str(), (double) e.prof.launches / (double) e.prof.tokens, "ok");
    } catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
}
