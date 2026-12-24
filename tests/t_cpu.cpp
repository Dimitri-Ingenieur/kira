// SPDX-License-Identifier: Apache-2.0
// The expert kernels of the CPU against exact arithmetic on random blocks, then their speed on one core
#include "../src/cpu_kernels.h"
#include "../src/gguf.h"
#include "../src/quant.h"
#include <cmath>
#include <random>
#include <vector>

// Calls a kernel as CpuMoe does: for the whole panel or for quarters of it.
static void whole(int ty, int T, const u8 * p, int nb, const int8_t * const * xq, const float * const * xs, float * const * op) {
    const int step = T % 2 ? 64 : 16;
    for (int r = 0; r < 64; r += step) panel_fn(ty, T)(p, nb, r, r + step, xq, xs, op, nullptr);
}

// One block with all scales 1: the sums of a row are integers and have to be right to the last digit.  Only at the end eight of them are
// added up as floats, and there are two ways to share the products among these eight: a kernel takes 32 or 64 at a time.  The first row
// holds the largest weights, so with activations of 127 it shows sums that do not fit.  far: MXFP4 with exponents that lie far apart.
static bool same_integers(int ty, std::mt19937 & rng, bool far) {
    const size_t rb = (size_t) (256 / type_block(ty)) * (size_t) type_bytes(ty);
    std::vector<u8> raw(rb * 64);
    for (size_t i = 0; i < raw.size(); i++) raw[i] = i < rb ? 255 : (u8) rng();
    for (size_t i = 0; i < raw.size(); i += (size_t) type_bytes(ty)) {
        if (ty == VT_MXFP4) raw[i] = (u8) (128 + (far ? i / rb % 2 * 15 : 0));
        else { raw[i] = 0; raw[i + 1] = 0x3c; }
    }
    if (ty == VT_MXFP4) memset(&raw[3 * rb + 17], 0, 17);                 // zeros without an exponent
    AlignedBuf pk((size_t) pk_block(ty));
    pack_expert_panel(ty, raw.data(), 1, pk.p);
    const float k = ty == VT_MXFP4 || ty == VT_IQ3_S ? 1.f : ty == VT_IQ3_XXS ? 4.f : 8.f;       // makes integers of the weights
    int8_t q[8][256]; const int8_t * xq[8]; const float * xs[8]; float o[8][64], * op[8];
    for (int t = 0; t < 8; t++) {
        for (auto & v : q[t]) v = (int8_t) (t == 0 ? -127 : t == 1 ? 127 : (int) (rng() % 255) - 127);
        xq[t] = q[t]; xs[t] = &k; op[t] = o[t];
    }
    bool ok = true;
    for (int T = 1; T <= 8; T++) {
        whole(ty, T, pk.p, 1, xq, xs, op);
        for (int r = 0; r < 64; r++) {
            float w[256];
            dequant_row(ty, raw.data() + (size_t) r * rb, w, 256);
            for (int t = 0; t < T; t++) {
                float a[2][8] = {};
                for (int c = 0; c < 256; c++) for (int way = 0; way < 2; way++) a[way][way ? c % 32 / 16 * 4 + c / 32 % 2 * 2 + c % 16 / 8 : c % 32 / 4] += k * w[c] * (float) q[t][c];
                auto sum = [&](const float * s) {
                    return ty == VT_MXFP4 ? ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]))
                                          : ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
                };
                ok &= o[t][r] == sum(a[0]) || o[t][r] == sum(a[1]);
            }
        }
    }
    return ok;
}

int main(int argc, char **) {
    std::mt19937 rng(5);
    const int types[] = {VT_IQ2_XXS, VT_IQ2_XS, VT_IQ2_S, VT_IQ3_XXS, VT_IQ3_S, VT_MXFP4};
    const bool bench = argc > 1;
    int bad = 0;
    for (int ty : types) {
        const int nb = 9, cols = nb * 256;
        const size_t rb = (size_t) (cols / type_block(ty)) * (size_t) type_bytes(ty);
        std::vector<u8> raw(rb * 64);
        for (auto & c : raw) c = (u8) rng();
        for (size_t i = 0; i < raw.size(); i += (size_t) type_bytes(ty)) {   // sane scales
            if (ty == VT_MXFP4) raw[i] = (u8) (115 + rng() % 12);
            else { u16 h = f32_to_f16(0.001f * (float) (1 + rng() % 100)); memcpy(&raw[i], &h, 2); }
        }
        AlignedBuf pk((size_t) nb * (size_t) pk_block(ty));
        pack_expert_panel(ty, raw.data(), nb, pk.p);
        std::vector<float> w(64 * (size_t) cols);
        for (int r = 0; r < 64; r++) dequant_row(ty, raw.data() + (size_t) r * rb, w.data() + r * cols, cols);
        std::vector<float> x(8 * (size_t) cols), s(8 * nb);
        std::vector<int8_t> q(8 * (size_t) cols);
        std::normal_distribution<float> nd;
        for (auto & v : x) v = nd(rng) * 3;
        const int8_t * xq[8]; const float * xs[8]; float o[8][64], * op[8];
        for (int t = 0; t < 8; t++) {
            act_quantize(&x[(size_t) (t * cols)], cols, &q[(size_t) (t * cols)], &s[(size_t) (t * nb)]);
            xq[t] = &q[(size_t) (t * cols)]; xs[t] = &s[(size_t) (t * nb)]; op[t] = o[t];
        }
        double worst = 0, qerr = 0, qn = 0;
        for (int T = 1; T <= 8; T++) {
            whole(ty, T, pk.p, nb, xq, xs, op);
            for (int t = 0; t < T; t++) for (int r = 0; r < 64; r++) {
                double e = 0, n = 0, f = 0;
                for (int c = 0; c < cols; c++) {
                    const double p = (double) w[(size_t) (r * cols + c)] * q[(size_t) (t * cols + c)] * s[(size_t) (t * nb + c / 256)];
                    e += p; n += fabs(p); f += (double) w[(size_t) (r * cols + c)] * x[(size_t) (t * cols + c)];
                }
                worst = vmax(worst, fabs(e - o[t][r]) / n);
                qerr += (f - e) * (f - e); qn += f * f;
            }
        }
        const bool same = same_integers(ty, rng, false) && same_integers(ty, rng, true);
        if (worst > 1e-6 || !same) bad++;
        printf("%-8s error vs exact %.1e %s, integers %s, int8 activations alone cost %.2f%%", type_name(ty), worst, worst > 1e-6 ? "BAD" : "ok",
               same ? "ok" : "BAD", 100 * sqrt(qerr / qn));
        if (bench) {   // 48 MB of weights, so the caches do not help
            const int NB = 20, P = (int) (48e6 / (NB * pk_block(ty)));
            AlignedBuf big((size_t) P * NB * (size_t) pk_block(ty));
            for (size_t i = 0; i < big.n; i++) big.p[i] = pk.p[i % ((size_t) nb * (size_t) pk_block(ty))];
            std::vector<int8_t> bq(8 * 5120); std::vector<float> bs(160, 0.01f);
            for (auto & v : bq) v = (int8_t) ((int) (rng() % 255) - 127);
            for (int t = 0; t < 8; t++) { xq[t] = &bq[(size_t) t * 5120]; xs[t] = &bs[(size_t) t * 20]; }
            for (int T : {1, 4, 8}) {
                double best = 1e9;
                for (int rep = 0; rep < 4; rep++) {
                    double t0 = now_s();
                    for (int p = 0; p < P; p++) panel_fn(ty, T)(big.p + (size_t) p * NB * (size_t) pk_block(ty), NB, 0, 64, xq, xs, op, nullptr);
                    best = vmin(best, now_s() - t0);
                }
                const double gw = (double) P * NB * 64 * 256 / 1e9;
                printf("  T=%d %.2f Gweights/s/token-pass (%.2f GB/s)", T, gw * T / best, (double) P * NB * pk_block(ty) / best / 1e9);
            }
        }
        printf("\n");
    }
    // activations: every fourth value lies in the middle of two integers
    float x[512], s[2]; int8_t q[512]; int wrong = 0;
    for (int i = 0; i < 512; i++) x[i] = i % 256 == 7 ? -127.f : i % 4 ? (float) ((i * 77) % 512 - 256) * 0.49f : (float) (i % 256 - 126) + 0.5f;
    act_quantize(x, 512, q, s);
    for (int i = 0; i < 512; i++) wrong += q[i] != (int) nearbyintf(x[i]) || s[i / 256] != 1.f;
    printf("rounding %d wrong %s\n", wrong, wrong ? "BAD" : "ok");
    // activation function
    float g[512], u[512], y[512]; double we = 0;
    for (int i = 0; i < 512; i++) { g[i] = (float) (i - 256) * 0.06f; u[i] = (float) ((i * 37) % 512 - 256) * 0.05f; }
    swiglu_clamp(g, u, 10, 512, y);
    for (int i = 0; i < 512; i++) {
        double a = fmin(g[i], 10), b = fmax(fmin(u[i], 10), -10), z = a / (1 + exp(-a)) * b;
        we = vmax(we, fabs(z - y[i]) / (fabs(z) + 1e-6));
    }
    printf("swiglu   relative error %.1e %s\n", we, we > 2e-6 ? "BAD" : "ok");
    return bad || wrong || we > 2e-6;
}
