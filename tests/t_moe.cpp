// SPDX-License-Identifier: Apache-2.0
// the CPU lane against plain float arithmetic on the experts of the tiny model
#include "../src/cpu_moe.h"
#include "../src/gguf.h"
#include "../src/quant.h"
#include <cmath>
#include <random>
int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: t_moe MODEL [THREADS]\n"); return 2; }
    Gguf q(argv[1]);
    bool bad = false;
    const int D = (int) q.need_num(".embedding_length"), F = (int) q.need_num(".expert_feed_forward_length"), NL = (int) q.need_num(".block_count");
    Topo topo = Topo::detect();
    Pool pool(topo, argc > 2 ? atoi(argv[2]) : 0);
    printf("%d nodes, %d threads\n", topo.nodes(), pool.size());
    CpuMoe moe(pool, 10.f);
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    const int N = 11;
    std::vector<float> x((size_t) (N * D)), out((size_t) (N * D)), ref((size_t) (N * D));
    for (auto & v : x) v = nd(rng);
    moe.reserve(N, D);
    moe.set_input(x.data(), 0, N / 2);                          // in two pieces
    moe.set_input(x.data(), N / 2, N);
    for (int il = 0; il < NL; il++) for (int parts = 1; parts <= 4; parts *= 2) {
        const GgufTensor & tg = q.need(strf("blk.%d.ffn_gate_exps.weight", il)), & tu = q.need(strf("blk.%d.ffn_up_exps.weight", il)), & td = q.need(strf("blk.%d.ffn_down_exps.weight", il));
        ExpertGeom g = ExpertGeom::make(D, F, tg.type, tu.type, td.type, parts);
        const int K = 5;
        std::vector<AlignedBuf> mem(K);
        std::vector<CpuJob> jobs(K);
        std::vector<std::vector<int>> toks(K);
        std::vector<std::vector<float>> w(K);
        std::fill(ref.begin(), ref.end(), 0.f);
        for (int k = 0; k < K; k++) {
            const u64 e = rng() % (u64) tg.ne[2];
            AlignedBuf a, b, c;
            const u8 * pg = q.read_direct(tg, e * tg.bytes / (u64) tg.ne[2], tg.bytes / (u64) tg.ne[2], a), * pu = q.read_direct(tu, e * tu.bytes / (u64) tu.ne[2], tu.bytes / (u64) tu.ne[2], b),
                     * pd = q.read_direct(td, e * td.bytes / (u64) td.ne[2], td.bytes / (u64) td.ne[2], c);
            KIRA_ASSERT(g.bytes() == tg.bytes / (u64) tg.ne[2] + tu.bytes / (u64) tu.ne[2] + td.bytes / (u64) td.ne[2]);
            mem[(size_t) k].resize(g.bytes());
            u8 * part[KIRA_MAXPART];
            for (int p = 0; p < g.parts; p++) part[p] = mem[(size_t) k].p + (size_t) p * g.part_bytes;
            g.pack(pg, pu, pd, part);
            for (int t = 0; t < N; t++) if (rng() % 3 || t == k) { toks[(size_t) k].push_back(t); w[(size_t) k].push_back(0.1f + 0.1f * (float) (rng() % 9)); }
            CpuJob & j = jobs[(size_t) k];
            for (int p = 0; p < g.parts; p++) j.part[p] = part[p];
            j.g = &g; j.n_tok = (int) toks[(size_t) k].size(); j.tok = toks[(size_t) k].data(); j.w = w[(size_t) k].data();
            std::vector<float> G((size_t) (F * D)), U((size_t) (F * D)), W((size_t) (F * D));
            for (int r = 0; r < F; r++) { dequant_row(tg.type, pg + (size_t) r * tg.row_bytes(), &G[(size_t) (r * D)], D); dequant_row(tu.type, pu + (size_t) r * tu.row_bytes(), &U[(size_t) (r * D)], D); }
            for (int r = 0; r < D; r++) dequant_row(td.type, pd + (size_t) r * td.row_bytes(), &W[(size_t) (r * F)], F);
            for (int i = 0; i < j.n_tok; i++) {
                const float * X = &x[(size_t) (j.tok[i] * D)];
                std::vector<float> h((size_t) F);
                for (int r = 0; r < F; r++) {
                    double a1 = 0, b1 = 0;
                    for (int c1 = 0; c1 < D; c1++) { a1 += G[(size_t) (r * D + c1)] * X[c1]; b1 += U[(size_t) (r * D + c1)] * X[c1]; }
                    a1 = fmin(a1, 10); b1 = fmax(fmin(b1, 10), -10);
                    h[(size_t) r] = (float) (a1 / (1 + exp(-a1)) * b1);
                }
                for (int r = 0; r < D; r++) { double s = 0; for (int c1 = 0; c1 < F; c1++) s += W[(size_t) (r * F + c1)] * h[(size_t) c1]; ref[(size_t) (j.tok[i] * D + r)] += j.w[i] * (float) s; }
            }
        }
        std::fill(out.begin(), out.end(), 7.f);
        moe.run(jobs.data(), 2, out.data(), 0, N);           // in two calls, the second adds
        moe.run(jobs.data() + 2, K - 2, out.data(), 0, 0);
        double e = 0, n = 0;
        for (size_t i = 0; i < out.size(); i++) { e += pow(out[i] - ref[i], 2); n += pow(ref[i], 2); }
        const double rel = sqrt(e / n);
        bad |= !(rel < 0.03);
        printf("layer %2d %s/%s/%s parts %d: relative difference %.2f%% %s\n", il, type_name(tg.type), type_name(tu.type), type_name(td.type), g.parts, 100 * rel, rel < 0.03 ? "ok" : "BAD");
    }
    return bad;
}
