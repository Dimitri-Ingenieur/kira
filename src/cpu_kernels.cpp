// SPDX-License-Identifier: Apache-2.0
#include "cpu_kernels.h"
#include "gguf.h"
#include "quant.h"
#include "simd.h"

#define EACH(t, T) KIRA_UNROLL4 for (int t = 0; t < T; t++)      // up to four tokens; written out, the sums stay in registers
#ifdef __clang__
#define KIRA_UNROLL4 _Pragma("clang loop unroll(full)")
#else
#define KIRA_UNROLL4 _Pragma("GCC unroll 4")
#endif
#ifdef KIRA_MCA   // markers for llvm-mca
#define MCA(x) __asm__ volatile("# LLVM-MCA-" x)
#else
#define MCA(x)
#endif

void act_quantize(const float * x, int n, int8_t * q, float * s) {
    for (int b = 0; b < n / 256; b++, x += 256, q += 256) {
        Vf m = f_set(0);
        for (int i = 0; i < 256; i += 8) m = f_max(m, f_abs(f_load(x + i)));
        const float mx = f_top(m);
        if (!(mx > 0)) { memset(q, 0, 256); s[b] = 0; continue; }
        const Vf iv = f_set(127.0f / mx);
        s[b] = mx / 127.0f;
        for (int i = 0; i < 256; i += 32) v_store(q + i, v_round(iv * f_load(x + i), iv * f_load(x + i + 8), iv * f_load(x + i + 16), iv * f_load(x + i + 24)));
    }
}

// one group of 32 weights: magnitudes g, sign mask m, scales ls, group index k
template <int T> SI void group32(V * acc, const int8_t * const * x, int k, V g, V m, V ls) {
    EACH(t, T) acc[t] = v_dot<T == 1>(acc[t], g, m, v_load(x[t] + 32 * k), ls);
}
#define GROUPS(BODY) do { { enum { k = 0 }; BODY; } { enum { k = 1 }; BODY; } { enum { k = 2 }; BODY; } { enum { k = 3 }; BODY; } \
                          { enum { k = 4 }; BODY; } { enum { k = 5 }; BODY; } { enum { k = 6 }; BODY; } { enum { k = 7 }; BODY; } } while (0)

// each functor: G payload bytes, K constant factor of d, run<T>() adds one row block to T integer accumulators
struct K_iq2_xxs {
    static constexpr int G = 64;
    static constexpr float K = 0.125f;
    template <int T> SI void run(const u8 * p, const int8_t * const * x, V * acc) {
        const V s = v_load(p + 32);
        const V f = parity8(s & v_set8(127)), ls = scale_bits(s);
        GROUPS(group32<T>(acc, x, k, load4x64(kGrid.g2xxs, p[4 * k], p[4 * k + 1], p[4 * k + 2], p[4 * k + 3]), sign_mask<k>(f), scale16<k>(ls)));
    }
};
// 9 or 10 bit indices: low bytes and high bits in split order -> 16-bit values, ix[16*(g/4) + 8*(l/2) + 2*(g%4) + l%2]
SI void widen_idx(V lo, V hi, u16 * ix) {
    v_zip(lo, hi, ix);
    __asm__("" : "+m"(*(u16 (*)[32]) ix));   // read the indices back from memory instead of extracting them lane by lane
}
#define IX4(ix, g) (ix)[16 * ((g) / 4) + 2 * ((g) % 4)], (ix)[16 * ((g) / 4) + 2 * ((g) % 4) + 1], \
                   (ix)[16 * ((g) / 4) + 2 * ((g) % 4) + 8], (ix)[16 * ((g) / 4) + 2 * ((g) % 4) + 9]
struct K_iq2_xs {
    static constexpr int G = 72;
    static constexpr float K = 0.125f;
    template <int T> SI void run(const u8 * p, const int8_t * const * x, V * acc) {
        const V s = v_load(p + 32);
        const V f = parity8(s & v_set8(127)), ls = scale_nibbles(p + 64);
        alignas(32) u16 ix[32];
        widen_idx(v_load(p), v_top(s), ix);
        GROUPS(group32<T>(acc, x, k, load4x64(kGrid.g2xs, IX4(ix, k)), sign_mask<k>(f), scale8<k>(ls)));
    }
};
struct K_iq2_s {
    static constexpr int G = 80;
    static constexpr float K = 0.125f;
    template <int T> SI void run(const u8 * p, const int8_t * const * x, V * acc) {
        const V f = v_load(p + 32), ls = scale_nibbles(p + 72);
        alignas(32) u16 ix[32];
        widen_idx(v_load(p), v_shifts(load64(p + 64), 0, 2, 4, 6) & v_set8(3), ix);
        GROUPS(group32<T>(acc, x, k, load4x64(kGrid.g2s, IX4(ix, k)), sign_mask<k>(f), scale8<k>(ls)));
    }
};
struct K_iq3_xxs {
    static constexpr int G = 96;
    static constexpr float K = 0.25f;
    template <int T> SI void run(const u8 * p, const int8_t * const * x, V * acc) {
        const V s = v_load(p + 64);
        const V f = parity8(s & v_set8(127)), ls = scale_bits(s);
        GROUPS(group32<T>(acc, x, k, load8x32(kGrid.g3xxs, p + 8 * k), sign_mask<k>(f), scale16<k>(ls)));
    }
};
struct K_iq3_s {
    static constexpr int G = 108;
    static constexpr float K = 1.0f;
    template <int T> SI void run(const u8 * p, const int8_t * const * x, V * acc) {
        const V f = v_load(p + 64), one = v_set8(1);
        const u64 hi = load64(p + 96);
        alignas(32) u16 ix[64];
        widen_idx(v_load(p), v_shifts(hi, 0, 1, 2, 3) & one, ix);
        widen_idx(v_load(p + 32), v_shifts(hi, 4, 5, 6, 7) & one, ix + 32);
        const V ls = scale_nibbles4(p + 104);
        // bytes 0-7 | 16-23 of each half went to the first vector, 8-15 | 24-31 to the second
        GROUPS(group32<T>(acc, x, k, load8x32(kGrid.g3s, ix + 32 * (k / 4) + 16 * (k % 2) + 8 * ((k % 4) / 2)), sign_mask<k>(f), scale8<k>(ls)));
    }
};

template <class F, int T>
static void panel_iq(const u8 * p, int nb, const int8_t * const * xq, const float * const * xs, float * const * out) {
    alignas(32) float acc[T][64][8];
    memset(acc, 0, sizeof acc);
    for (int b = 0; b < nb; b++, p += 64 * (F::G + 2)) {
        const int8_t * x[T];
        for (int t = 0; t < T; t++) x[t] = xq[t] + 256 * b;
        alignas(32) float d[T][64];
        for (int r = 0; r < 64; r += 8) {
            const Vf v = f_half(p + 64 * F::G + 2 * r);
            for (int t = 0; t < T; t++) f_store(d[t] + r, f_set(F::K * xs[t][b]) * v);
        }
        for (int r = 0; r < 64; r++) {
            MCA("BEGIN");
            const u8 * q = p + r * F::G;
            prefetch(q + 768);
            if (F::G > 64) prefetch(q + 832);
            V a[T];
            EACH(t, T) a[t] = v_zero();
            F::template run<T>(q, x, a);
            EACH(t, T) f_store(acc[t][r], f_fma(f_int(a[t]), f_all(&d[t][r]), f_load(acc[t][r])));
            MCA("END");
        }
    }
    for (int t = 0; t < T; t++) for (int r = 0; r < 64; r += 8) f_sums(acc[t] + r, out[t] + r);
}

template <int T>
static void panel_mxfp4(const u8 * p, int nb, const int8_t * const * xq, const float * const * xs, float * const * out) {
    alignas(32) float acc[T][64][8];
    memset(acc, 0, sizeof acc);
    for (int b = 0; b < nb; b++, p += 64 * 136) {
        for (int r = 0; r < 64; r++) {
            MCA("BEGIN");
            const u8 * q = p + r * 128;
            prefetch(q + 1024);
            prefetch(q + 1088);
            alignas(32) float sc[8];
            fp4_scales(p + 64 * 128 + 8 * r, sc);
            Vf f[T];
            EACH(t, T) f[t] = f_set(0);
#pragma GCC unroll 8
            for (int k = 0; k < 8; k++) {
                const V w = fp4(q + 16 * k);
                EACH(t, T) {
                    const V i = v_dot4(w, v_load(xq[t] + 256 * b + 32 * k));
                    f[t] = f_fma(f_int(i), f_all(sc + k), f[t]);
                }
            }
            EACH(t, T) f_store(acc[t][r], f_fma(f[t], f_set(xs[t][b]), f_load(acc[t][r])));
            MCA("END");
        }
    }
    for (int t = 0; t < T; t++) for (int r = 0; r < 64; r++) out[t][r] = f_sum(f_load(acc[t][r]));
}

PanelFn panel_fn(int type, int T) {
    KIRA_ASSERT(T >= 1 && T <= 4);
#define ROW(F) { panel_iq<F, 1>, panel_iq<F, 2>, panel_iq<F, 3>, panel_iq<F, 4> }
    static const PanelFn f[6][4] = {ROW(K_iq2_xxs), ROW(K_iq2_xs), ROW(K_iq2_s), ROW(K_iq3_xxs), ROW(K_iq3_s),
                                    {panel_mxfp4<1>, panel_mxfp4<2>, panel_mxfp4<3>, panel_mxfp4<4>}};
#undef ROW
    const int i = type == VT_IQ2_XXS ? 0 : type == VT_IQ2_XS ? 1 : type == VT_IQ2_S ? 2 : type == VT_IQ3_XXS ? 3 :
                  type == VT_IQ3_S ? 4 : type == VT_MXFP4 ? 5 : -1;
    KIRA_CHECK(i >= 0, "no CPU kernel for expert type %s", type_name(type));
    return f[i][T - 1];
}

SI Vf exp8(Vf x) {   // |relative error| < 2e-7; coefficients of expf in the Cephes library
    x = f_max(f_min(x, f_set(88.0f)), f_set(-87.0f));
    const Vf n = f_round(x * f_set(1.44269504088896341f));
    Vf r = f_fnma(n, f_set(0.693359375f), x);
    r = f_fnma(n, f_set(-2.12194440e-4f), r);
    Vf p = f_set(1.9875691500e-4f);
    p = f_fma(p, r, f_set(1.3981999507e-3f));
    p = f_fma(p, r, f_set(8.3334519073e-3f));
    p = f_fma(p, r, f_set(4.1665795894e-2f));
    p = f_fma(p, r, f_set(1.6666665459e-1f));
    p = f_fma(p, r, f_set(5.0000001201e-1f));
    p = f_fma(p, r * r, r + f_set(1.0f));
    return p * f_pow2(n);
}
void swiglu_clamp(const float * g, const float * u, float lim, int n, float * y) {
    const Vf L = f_set(lim), N = f_set(-lim), one = f_set(1.0f), z = f_set(0);
    KIRA_ASSERT(n % 8 == 0);
    for (int i = 0; i < n; i += 8) {
        const Vf a = f_min(f_load(g + i), L);
        const Vf b = f_max(f_min(f_load(u + i), L), N);
        f_store(y + i, b * (a / (one + exp8(z - a))));
    }
}
