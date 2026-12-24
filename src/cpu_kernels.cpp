// SPDX-License-Identifier: Apache-2.0
#undef _FORTIFY_SOURCE      // set by some compilers: each memcpy of simd.h would be a call that checks bounds, in the innermost loops
#include "cpu_kernels.h"
#include "gguf.h"
#include "quant.h"
#include "simd.h"
#include <cmath>

#define EACH(t, T) KIRA_UNROLL for (int t = 0; t < T; t++)       // up to eight tokens; written out, the sums stay in registers
#ifdef __clang__
#define KIRA_UNROLL _Pragma("clang loop unroll(full)")
#else
#define KIRA_UNROLL _Pragma("GCC unroll 8")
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
#ifdef KIRA_PAIRS
template <int T> struct Sums {
    V y[T], g, m;                                                // g, m: the first group of a pair waits here for the second one
    V & operator[](int t) { return y[t]; }
};
template <int T> SI void group32(Sums<T> & y, const int8_t * const * x, int k, V g, V m, V ls) {
    if (k % 2) EACH(t, T) y[t] = v_dot2(y[t], y.g, y.m, v_load(x[t] + 32 * k - 32), g, m, v_load(x[t] + 32 * k), ls);
    y.g = g; y.m = m;
}
#else
template <int T> using Sums = V[T];
template <int T> SI void group32(Sums<T> & y, const int8_t * const * x, int k, V g, V m, V ls) {
    EACH(t, T) y[t] = v_dot<T == 1>(y[t], g, m, v_load(x[t] + 32 * k), ls);
}
SI V signs7(V s) { return parity8(s & v_set8(127)); }
SI V signs8(V s) { return s; }
#endif
#define GROUPS(BODY) do { { enum { k = 0 }; BODY; } { enum { k = 1 }; BODY; } { enum { k = 2 }; BODY; } { enum { k = 3 }; BODY; } \
                          { enum { k = 4 }; BODY; } { enum { k = 5 }; BODY; } { enum { k = 6 }; BODY; } { enum { k = 7 }; BODY; } } while (0)

// each functor: G payload bytes, K constant factor of d, run<T>() adds one row block to T integer accumulators
struct K_iq2_xxs {
    static constexpr int G = 64, IX = 0;
    static constexpr float K = 0.125f;
    template <int T> SI void run(const u8 * p, const u16 *, const int8_t * const * x, Sums<T> & acc) {
        const V s = v_load(p + 32), ls = scale_bits(s);
        const auto f = signs7(s);
        GROUPS(group32<T>(acc, x, k, load4x64(kGrid.g2xxs, p[4 * k], p[4 * k + 1], p[4 * k + 2], p[4 * k + 3]), sign_mask<k>(f), scale16<k>(ls)));
    }
};
// 9 or 10 bit indices: index() makes 16-bit values of low bytes and high bits in split order, ix[16*(g/4) + 8*(l/2) + 2*(g%4) + l%2]
#define IX4(ix, g) (ix)[16 * ((g) / 4) + 2 * ((g) % 4)], (ix)[16 * ((g) / 4) + 2 * ((g) % 4) + 1], \
                   (ix)[16 * ((g) / 4) + 2 * ((g) % 4) + 8], (ix)[16 * ((g) / 4) + 2 * ((g) % 4) + 9]
struct K_iq2_xs {
    static constexpr int G = 72, IX = 32;
    static constexpr float K = 0.125f;
    SI void index(const u8 * p, u16 * ix) { v_zip(v_load(p), v_top(v_load(p + 32)), ix); }
    template <int T> SI void run(const u8 * p, const u16 * ix, const int8_t * const * x, Sums<T> & acc) {
        const auto f = signs7(v_load(p + 32));
        const V ls = scale_nibbles(p + 64);
        GROUPS(group32<T>(acc, x, k, load4x64(kGrid.g2xs, IX4(ix, k)), sign_mask<k>(f), scale8<k>(ls)));
    }
};
struct K_iq2_s {
    static constexpr int G = 80, IX = 32;
    static constexpr float K = 0.125f;
    SI void index(const u8 * p, u16 * ix) { v_zip(v_load(p), v_shifts(load64(p + 64), 0, 2, 4, 6) & v_set8(3), ix); }
    template <int T> SI void run(const u8 * p, const u16 * ix, const int8_t * const * x, Sums<T> & acc) {
        const auto f = signs8(v_load(p + 32));
        const V ls = scale_nibbles(p + 72);
        GROUPS(group32<T>(acc, x, k, load4x64(kGrid.g2s, IX4(ix, k)), sign_mask<k>(f), scale8<k>(ls)));
    }
};
struct K_iq3_xxs {
    static constexpr int G = 96, IX = 0;
    static constexpr float K = 0.25f;
    template <int T> SI void run(const u8 * p, const u16 *, const int8_t * const * x, Sums<T> & acc) {
        const V s = v_load(p + 64), ls = scale_bits(s);
        const auto f = signs7(s);
        GROUPS(group32<T>(acc, x, k, load8x32(kGrid.g3xxs, p + 8 * k), sign_mask<k>(f), scale16<k>(ls)));
    }
};
struct K_iq3_s {
    static constexpr int G = 108, IX = 64;
    static constexpr float K = 1.0f;
    SI void index(const u8 * p, u16 * ix) {
        const V one = v_set8(1);
        const u64 hi = load64(p + 96);
        v_zip(v_load(p), v_shifts(hi, 0, 1, 2, 3) & one, ix);
        v_zip(v_load(p + 32), v_shifts(hi, 4, 5, 6, 7) & one, ix + 32);
    }
    template <int T> SI void run(const u8 * p, const u16 * ix, const int8_t * const * x, Sums<T> & acc) {
        const auto f = signs8(v_load(p + 64));
        const V ls = scale_nibbles4(p + 104);
        // bytes 0-7 | 16-23 of each half went to the first vector, 8-15 | 24-31 to the second
        GROUPS(group32<T>(acc, x, k, load8x32(kGrid.g3s, ix + 32 * (k / 4) + 16 * (k % 2) + 8 * ((k % 4) / 2)), sign_mask<k>(f), scale8<k>(ls)));
    }
};

// Asks for the row of G bytes that is read 1.5 KB after row q.  After the last of the n rows of a piece comes the first one in the next
// block; left: rows from q to the end of this one.
template <int G, int BLOCK> SI void ahead(const u8 * q, int left, int n) {
    const int far = vmin(1536 / G, n);
    q += far * G + (far < left ? 0 : BLOCK - n * G);
    prefetch(q);
    if (G > 64) prefetch(q + 64);
}
SI void wait_for(const std::atomic<int> * busy, int b) { if (busy) while (busy[b].load(std::memory_order_acquire)) cpu_relax(); }

template <class F, int T>
static void panel_iq(const u8 * p, int nb, int r0, int r1, const int8_t * const * xq, const float * const * xs, float * const * out, const std::atomic<int> * busy) {
    constexpr int G = F::G, BLOCK = 64 * (G + 2);
    alignas(32) float acc[T][64][8];
    for (int t = 0; t < T; t++) memset(acc[t][r0], 0, (size_t) (r1 - r0) * 32);
    for (int b = 0; b < nb; b++, p += BLOCK) {
        wait_for(busy, b);
        const int8_t * x[T];
        for (int t = 0; t < T; t++) x[t] = xq[t] + 256 * b;
        alignas(32) float d[T][64];
        for (int r = r0; r < r1; r += 8) {
            const Vf v = f_half(p + 64 * G + 2 * r);
            for (int t = 0; t < T; t++) f_store(d[t] + r, f_set(F::K * xs[t][b]) * v);
        }
        prefetch(p + BLOCK + 64 * G + 2 * r0);
        alignas(32) u16 ix[8][64];             // of eight rows: read back at once, they would still be on the way to the cache
        for (int r = r0; r < r1; r++) {
            MCA("BEGIN");
            const u8 * q = p + r * G;
            ahead<G, BLOCK>(q, r1 - r, r1 - r0);
            if constexpr (F::IX) if (r % 8 == 0) for (int i = 0; i < 8; i++) F::index(q + i * G, ix[i]);
            Sums<T> a;
            EACH(t, T) a[t] = v_zero();
            F::template run<T>(q, ix[r % 8], x, a);
            EACH(t, T) f_store(acc[t][r], f_fma(f_int(a[t]), f_all(&d[t][r]), f_load(acc[t][r])));
            MCA("END");
        }
    }
    for (int t = 0; t < T; t++) for (int r = r0; r < r1; r += 8) f_sums(acc[t] + r, out[t] + r);
}

template <class, int T>
static void panel_mxfp4(const u8 * p, int nb, int r0, int r1, const int8_t * const * xq, const float * const * xs, float * const * out, const std::atomic<int> * busy) {
    constexpr int BLOCK = 64 * 136;
    alignas(32) float acc[T][64][8];
    for (int t = 0; t < T; t++) memset(acc[t][r0], 0, (size_t) (r1 - r0) * 32);
    for (int b = 0; b < nb; b++, p += BLOCK) {
        wait_for(busy, b);
        const u8 * e = p + 64 * 128;           // eight exponents per row
#ifdef KIRA_PAIRS
        const int low = vmax<int>(e[8 * r0], 8) - 7;
        const bool near = fp4_near(e + 8 * r0, 8 * (r1 - r0), low);
        const int8_t * x[T];
        float d[T];
        for (int t = 0; t < T; t++) { x[t] = xq[t] + 256 * b; d[t] = ldexpf(xs[t][b], low - 128); }
#endif
        for (int r = r0; r < r1; r++) {
            MCA("BEGIN");
            const u8 * q = p + r * 128;
            ahead<128, BLOCK>(q, r1 - r, r1 - r0);
            if (r % 8 == 0) prefetch(e + BLOCK + 8 * r);
#ifdef KIRA_PAIRS
            if (near) {                        // as it always is in practice: the exponents of a whole matrix differ by five or so
                const V ls = fp4_powers(e + 8 * r, low);
                Sums<T> a;
                EACH(t, T) a[t] = v_zero();
                GROUPS(const V w = fp4(q + 16 * k); group32<T>(a, x, k, v_abs(w), w, scale16<k>(ls)));
                EACH(t, T) f_store(acc[t][r], f_fma(f_int(a[t]), f_all(d + t), f_load(acc[t][r])));
                continue;
            }
#endif
            alignas(32) float sc[8];
            fp4_scales(e + 8 * r, sc);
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
    for (int t = 0; t < T; t++) for (int r = r0; r < r1; r++) out[t][r] = f_sum(f_load(acc[t][r]));
}

PanelFn panel_fn(int type, int T) {
    KIRA_ASSERT(T >= 1 && T <= 8);
#define ROW(P, F) { P<F, 1>, P<F, 2>, P<F, 3>, P<F, 4>, P<F, 5>, P<F, 6>, P<F, 7>, P<F, 8> }
    static const PanelFn f[6][8] = {ROW(panel_iq, K_iq2_xxs), ROW(panel_iq, K_iq2_xs), ROW(panel_iq, K_iq2_s), ROW(panel_iq, K_iq3_xxs), ROW(panel_iq, K_iq3_s),
                                    ROW(panel_mxfp4, void)};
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
