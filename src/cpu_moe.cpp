// SPDX-License-Identifier: Apache-2.0
#include "cpu_moe.h"
#include "cpu_kernels.h"
#include "gguf.h"
#include "quant.h"
#include "simd.h"

ExpertGeom ExpertGeom::make(int n_embd, int n_ff, int gate, int up, int down, int parts) {
    ExpertGeom g;
    KIRA_CHECK(n_embd % 256 == 0 && n_ff % 256 == 0, "expert matrices %d x %d do not fit the block size", n_embd, n_ff);
    for (int t : {gate, up, down})
        KIRA_CHECK(is_expert_type(t), "expert type %s is not supported (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, MXFP4 are)", type_name(t));
    while (parts > 1 && ((n_ff / 64) % parts || (n_embd / 64) % parts)) parts--;
    g.n_embd = n_embd; g.n_ff = n_ff; g.parts = parts;
    g.ty_gate = gate; g.ty_up = up; g.ty_down = down;
    g.nb_in = n_embd / 256; g.nb_ff = n_ff / 256;
    g.ppf = n_ff / 64 / parts; g.ppd = n_embd / 64 / parts;
    g.off_up = (size_t) (g.ppf * g.nb_in) * (size_t) pk_block(gate);
    g.off_down = g.off_up + (size_t) (g.ppf * g.nb_in) * (size_t) pk_block(up);
    g.part_bytes = g.off_down + (size_t) (g.ppd * g.nb_ff) * (size_t) pk_block(down);
    return g;
}
void ExpertGeom::pack(const u8 * gate, const u8 * up, const u8 * down, u8 * const * part) const {
    auto put = [&](int ty, const u8 * raw, int nblk, int ppp, size_t off) {
        const size_t rows64 = 64 * (size_t) nblk * 256 / (size_t) type_block(ty) * (size_t) type_bytes(ty);
        for (int p = 0; p < parts * ppp; p++)
            pack_expert_panel(ty, raw + (size_t) p * rows64, nblk, part[p / ppp] + off + (size_t) (p % ppp) * (size_t) nblk * (size_t) pk_block(ty));
    };
    put(ty_gate, gate, nb_in, ppf, 0);
    put(ty_up, up, nb_in, ppf, off_up);
    put(ty_down, down, nb_ff, ppd, off_down);
}

void CpuMoe::reserve(int n_rows, int d) {
    n_embd = d;
    nb = d / 256;
    const size_t n = (size_t) n_rows * (size_t) d;
    if (exact ? xf.size() < n : xq.size() < n) { if (exact) xf.resize(n); else { xq.resize(n); xs.resize((size_t) n_rows * (size_t) nb); } }
}
void CpuMoe::set_input(const float * x, int r0, int r1) {
    const size_t d = (size_t) n_embd;
    auto one = [&](int r) {
        const float * v = x + (size_t) r * d;
        if (exact) memcpy(&xf[(size_t) r * d], v, d * sizeof(float));
        else act_quantize(v, n_embd, &xq[(size_t) r * d], &xs[(size_t) r * (size_t) nb]);
    };
    if (r1 - r0 < 8) { for (int r = r0; r < r1; r++) one(r); return; }
    std::atomic<int> next{r0};
    pool.each([&](int) { for (int r; (r = next.fetch_add(4)) < r1;) for (int i = r; i < vmin(r + 4, r1); i++) one(i); });
}

// How n panels are given to the threads: one by one, but the last ones, half as many as there are threads, in quarters.  Then all
// threads finish at about the same time, although some cores are twice as fast as others.
struct Pieces {
    int whole, count;
    Pieces(int n, int threads) : whole(n - vmin(n, threads / 2)), count(4 * n - 3 * whole) {}
    int get(int i, int & r0, int & r1) const {              // piece i is the rows r0 to r1 - 1 of the panel returned
        const int q = i - whole;
        r0 = q < 0 ? 0 : q % 4 * 16;
        r1 = q < 0 ? 64 : r0 + 16;
        return q < 0 ? i : whole + q / 4;
    }
};

void CpuMoe::run(const CpuJob * jobs, int K, float * out, int z0, int z1) {
    if (!K || exact) {
        if (z1 > z0) memset(out + (size_t) z0 * (size_t) n_embd, 0, (size_t) (z1 - z0) * (size_t) n_embd * sizeof(float));
        if (K) run_exact(jobs, K, out);
        return;
    }
    const ExpertGeom & g0 = *jobs[0].g;
    const int nff = g0.n_ff, P = g0.parts, nbf = g0.nb_ff, d = g0.n_embd;
    base.resize((size_t) K);
    size_t rows = 0;
    for (int k = 0; k < K; k++) { base[(size_t) k] = rows; rows += (size_t) jobs[k].n_tok; }
    for (AlignedBuf & a : act) a.resize(rows * (size_t) nff * 4);
    aq.resize(rows * (size_t) nff);
    as.resize(rows * (size_t) nbf * 4);
    float * const A[2] = {(float *) act[0].p, (float *) act[1].p}, * const S = (float *) as.p;
    int8_t * const Q = (int8_t *) aq.p;
    if (n_cnt < (size_t) (K * nbf)) { n_cnt = (size_t) (K * nbf); cnt.reset(new std::atomic<int>[n_cnt]); }
    for (int i = 0; i < K * nbf; i++) cnt[(size_t) i].store(2 * 256 + 1, std::memory_order_relaxed);
    for (int p = 0; p < P; p++) { c1[p].v.store(0, std::memory_order_relaxed); c2[p].v.store(0, std::memory_order_relaxed); }
    const Pieces first(2 * K * g0.ppf, pool.size() / P), second(g0.ppd, pool.size() / P);

    pool.each([&](int tid) {
        const int home = pool.node(tid) % P;
        alignas(32) float D[8][64];
        float * y[8];
        const int8_t * q[8];
        const float * s[8];
        int r0, r1;
        for (int o = 0; o < P; o++) {                       // own node first, then help the others
            const int part = (home + o) % P;
            for (int i; (i = c1[part].v.fetch_add(1, std::memory_order_relaxed)) < first.count;) {      // gate and up in turn
                const int n = first.get(i, r0, r1), up = n % 2, k = n / (2 * g0.ppf), p = n / 2 % g0.ppf, row = (part * g0.ppf + p) * 64, b = row / 256;
                const CpuJob & j = jobs[k];
                const ExpertGeom & g = *j.g;
                const int ty = up ? g.ty_up : g.ty_gate;
                const u8 * w = j.part[part] + (up ? g.off_up : 0) + (size_t) (p * g.nb_in) * (size_t) pk_block(ty);
                for (int t = 0; t < j.n_tok; t += 8) {
                    const int T = vmin(8, j.n_tok - t);
                    for (int c = 0; c < T; c++) {
                        q[c] = &xq[(size_t) j.tok[t + c] * (size_t) d];
                        s[c] = &xs[(size_t) j.tok[t + c] * (size_t) nb];
                        y[c] = A[up] + (base[(size_t) k] + (size_t) (t + c)) * (size_t) nff + row;
                    }
                    panel_fn(ty, T)(w, g.nb_in, r0, r1, q, s, y, nullptr);
                }
                // whoever completes a block of 256 activations quantises it
                std::atomic<int> & missing = cnt[(size_t) (k * nbf + b)];
                if (missing.fetch_sub(r1 - r0, std::memory_order_acq_rel) - (r1 - r0) > 1) continue;
                for (size_t r = base[(size_t) k]; r < base[(size_t) k] + (size_t) j.n_tok; r++) {
                    float * a = A[0] + r * (size_t) nff + 256 * b;
                    swiglu_clamp(a, A[1] + r * (size_t) nff + 256 * b, lim, 256, a);
                    act_quantize(a, 256, Q + r * (size_t) nff + 256 * b, S + r * (size_t) nbf + b);
                }
                missing.store(0, std::memory_order_release);
            }
        }
        for (int c = 0; c < 8; c++) y[c] = D[c];
        for (int o = 0; o < P; o++) {                       // down: by now somebody works on the last activations, for which its kernels wait
            const int part = (home + o) % P;
            for (int i; (i = c2[part].v.fetch_add(1, std::memory_order_relaxed)) < second.count;) {
                const int p = second.get(i, r0, r1), row = (part * g0.ppd + p) * 64;
                for (int r = z0; r < z1; r++) memset(out + (size_t) r * (size_t) d + row + r0, 0, (size_t) (r1 - r0) * sizeof(float));
                for (int k = 0; k < K; k++) {
                    const CpuJob & j = jobs[k];
                    const ExpertGeom & g = *j.g;
                    const u8 * pd = j.part[part] + g.off_down + (size_t) (p * g.nb_ff) * (size_t) pk_block(g.ty_down);
                    for (int t = 0; t < j.n_tok; t += 8) {
                        const int T = vmin(8, j.n_tok - t);
                        for (int c = 0; c < T; c++) {
                            const size_t r = base[(size_t) k] + (size_t) (t + c);
                            q[c] = Q + r * (size_t) nff;
                            s[c] = S + r * (size_t) nbf;
                        }
                        panel_fn(g.ty_down, T)(pd, g.nb_ff, r0, r1, q, s, y, &cnt[(size_t) (k * nbf)]);
                        for (int c = 0; c < T; c++) {
                            float * z = out + (size_t) j.tok[t + c] * (size_t) d + row;
                            const Vf w = f_set(j.w[t + c]);
                            for (int r = r0; r < r1; r += 8) f_store(z + r, f_fma(w, f_load(D[c] + r), f_load(z + r)));
                        }
                    }
                }
            }
        }
    });
}

void CpuMoe::run_exact(const CpuJob * jobs, int K, float * out) {
    std::atomic<int> next{0};
    std::vector<std::vector<float>> y((size_t) K);
    pool.each([&](int) {
        for (int k; (k = next.fetch_add(1)) < K;) {
            const CpuJob & j = jobs[k];
            const ExpertGeom & g = *j.g;
            const size_t D = (size_t) g.n_embd, F = (size_t) g.n_ff, N = (size_t) j.n_tok;
            std::vector<float> h[2] = {std::vector<float>(N * F), std::vector<float>(N * F)}, w;
            y[(size_t) k].assign(N * D, 0.f);
            auto mul = [&](int ty, size_t off, int nblk, int ppp, const float * in, bool by_tok, float * o, size_t rows) {
                const size_t C = (size_t) nblk * 256, rb = C / (size_t) type_block(ty) * (size_t) type_bytes(ty);
                std::vector<u8> raw(64 * rb);
                w.resize(C);
                for (int p = 0; p < ppp * g.parts; p++) {
                    unpack_expert_panel(ty, j.part[p / ppp] + off + (size_t) (p % ppp * nblk) * (size_t) pk_block(ty), nblk, raw.data());
                    for (size_t r = 0; r < 64; r++) {
                        dequant_row(ty, raw.data() + r * rb, w.data(), (i64) C);
                        for (size_t t = 0; t < N; t++) {
                            const float * x = in + (by_tok ? (size_t) j.tok[t] : t) * C;
                            double s = 0;
                            for (size_t c = 0; c < C; c++) s += (double) w[c] * x[c];
                            o[t * rows + (size_t) p * 64 + r] = (float) s;
                        }
                    }
                }
            };
            mul(g.ty_gate, 0, g.nb_in, g.ppf, xf.data(), true, h[0].data(), F);
            mul(g.ty_up, g.off_up, g.nb_in, g.ppf, xf.data(), true, h[1].data(), F);
            swiglu_clamp(h[0].data(), h[1].data(), lim, (int) (N * F), h[0].data());
            mul(g.ty_down, g.off_down, g.nb_ff, g.ppd, h[0].data(), false, y[(size_t) k].data(), D);
        }
    });
    for (int k = 0; k < K; k++) for (int t = 0; t < jobs[k].n_tok; t++) {
        const size_t D = (size_t) n_embd;
        float * o = out + (size_t) jobs[k].tok[t] * D;
        for (size_t d = 0; d < D; d++) o[d] += jobs[k].w[t] * y[(size_t) k][(size_t) t * D + d];
    }
}
