// SPDX-License-Identifier: Apache-2.0
// What the CPU kernels are made of: operations on 32 bytes (V) and on 8 floats (Vf).  With AVX2 each is one register, everywhere
// else two halves of 16 bytes; the kernels never depend on it.
//
// All versions compute the same integers.  With AVX2 and SSSE3 the sum of two products saturates at 16 bits, elsewhere it
// would wrap, but it never gets there: weights are at most 62 (IQ3_XXS) and activations 127, and 2 * 62 * 127 = 15748.
#pragma once
#include "common.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define SI static inline __attribute__((always_inline))
SI void prefetch(const void * p) { __builtin_prefetch(p, 0, 3); }
SI u64 load64(const u8 * p) { u64 x; memcpy(&x, p, 8); return x; }

#define R8(a) a, a, a, a, a, a, a, a
#define W4(a) a, a + 1, a, a + 1, a, a + 1, a, a + 1
#define W8(a) W4(a), W4(a)

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
typedef __m256i V;
typedef __m256 Vf;
SI V    v_load(const void * p)    { return _mm256_loadu_si256((const V *) p); }
SI void v_store(void * p, V x)    { _mm256_storeu_si256((V *) p, x); }
SI V    v_zero()                  { return _mm256_setzero_si256(); }
SI V    v_set8(int x)             { return _mm256_set1_epi8((char) x); }
SI Vf   f_load(const float * p)   { return _mm256_loadu_ps(p); }
SI void f_store(float * p, Vf x)  { _mm256_storeu_ps(p, x); }
SI Vf   f_set(float x)            { return _mm256_set1_ps(x); }
SI Vf   f_all(const float * p)    { return _mm256_broadcast_ss(p); }          // read from memory, never taken out of a register
SI Vf   f_min(Vf a, Vf b)         { return _mm256_min_ps(a, b); }
SI Vf   f_max(Vf a, Vf b)         { return _mm256_max_ps(a, b); }
SI Vf   f_abs(Vf a)               { return _mm256_and_ps(_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)), a); }
SI Vf   f_fma(Vf a, Vf b, Vf c)   { return _mm256_fmadd_ps(a, b, c); }        // a * b + c
SI Vf   f_fnma(Vf a, Vf b, Vf c)  { return _mm256_fnmadd_ps(a, b, c); }       // c - a * b
SI Vf   f_int(V x)                { return _mm256_cvtepi32_ps(x); }
SI Vf   f_round(Vf x)             { return _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
SI Vf   f_pow2(Vf n)              { return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)); }
SI Vf   f_half(const u8 * p)      { return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) p)); }
SI float f_sum(Vf x) {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    return _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1)));
}
SI float f_top(Vf x) {               // the largest one
    __m128 h = _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    return _mm_cvtss_f32(_mm_max_ss(h, _mm_shuffle_ps(h, h, 1)));
}
SI void f_sums(const float (*x)[8], float * y) {     // the sums of eight rows
    const Vf * a = (const Vf *) x[0];
    const Vf u = _mm256_hadd_ps(_mm256_hadd_ps(a[0], a[1]), _mm256_hadd_ps(a[2], a[3]));
    const Vf v = _mm256_hadd_ps(_mm256_hadd_ps(a[4], a[5]), _mm256_hadd_ps(a[6], a[7]));
    _mm256_storeu_ps(y, _mm256_add_ps(_mm256_permute2f128_ps(u, v, 0x20), _mm256_permute2f128_ps(u, v, 0x31)));
}
SI V v_round(Vf a, Vf b, Vf c, Vf d) {               // 32 floats -> bytes
    const V r = _mm256_packs_epi16(_mm256_packs_epi32(_mm256_cvtps_epi32(a), _mm256_cvtps_epi32(b)), _mm256_packs_epi32(_mm256_cvtps_epi32(c), _mm256_cvtps_epi32(d)));
    return _mm256_permutevar8x32_epi32(r, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

#define S4(a) (a), -1, (a), -1, (a), -1, (a), -1
#define S8(a) S4(a), S4(a)
#define EIGHT(M) {M(0)}, {M(1)}, {M(2)}, {M(3)}, {M(4)}, {M(5)}, {M(6)}, {M(7)}
#define SGN(g) R8(2 * g), R8(2 * g + 1), R8(2 * g), R8(2 * g + 1)
#if defined(__GFNI__) && (defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__)))
#define KIRA_PAIRS                   // see v_dot2; the tables pick the factors of two groups for it, G and G ^ 1
#define SCB(g) S4(g & 6), S4(g | 1), S4(g & 6), S4(g | 1)
#define SCW(g) W4(2 * (g & 6)), W4(2 * (g | 1)), W4(2 * (g & 6)), W4(2 * (g | 1))
#else
#define SCB(g) S8(g), S8(g)
#define SCW(g) W8(2 * g), W8(2 * g)
#endif
alignas(32) static const int8_t kSign[8][32] = {EIGHT(SGN)};     // sign bytes of group g, each eight times
alignas(32) static const int8_t kByte[8][32] = {EIGHT(SCB)};     // byte g of each lane as 16-bit value
alignas(32) static const int8_t kWord[8][32] = {EIGHT(SCW)};     // 16-bit value g of each lane
#define SHUF(v, tab, g) _mm256_shuffle_epi8(v, _mm256_load_si256((const V *) (tab)[g]))

SI V v_top(V s) { return _mm256_and_si256(_mm256_srli_epi16(s, 7), _mm256_set1_epi8(1)); }       // bit 7 of every byte
SI V v_shifts(u64 q, int a, int b, int c, int d) {   // four times the 8 bytes, shifted to the right
    return _mm256_srlv_epi64(_mm256_set1_epi64x((long long) q), _mm256_setr_epi64x(a, b, c, d));
}
SI void v_zip(V lo, V hi, u16 * y) {   // low and high bytes -> 16-bit values: number 0-7 | 16-23 | 8-15 | 24-31
    _mm256_store_si256((V *) y, _mm256_unpacklo_epi8(lo, hi));
    _mm256_store_si256((V *) (y + 16), _mm256_unpackhi_epi8(lo, hi));
}
#ifdef KIRA_PAIRS
// The signs of all groups at once: byte j of m holds the signs number j of groups 0 to 6 from bit 7 downwards and a one below them,
// so that shifted by G it is below or above zero, never zero.  Group 7 has a vector of its own.
struct Signs { V m, last; };
SI Signs signs(V s, u64 top) {       // sign bytes in split order; top: the bits of such a byte whose parity is the eighth sign
    const V bits = _mm256_set1_epi64x((long long) (top << 56 | 0x40201008040201));
    const V a = _mm256_shuffle_epi8(s, _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, -1, 1, 3, 5, 7, 9, 11, 13, -1)));
    const V b = _mm256_shuffle_epi8(s, _mm256_broadcastsi128_si256(_mm_setr_epi8(14, -1, -1, -1, -1, -1, -1, -1, 15, -1, -1, -1, -1, -1, -1, -1)));
    return {_mm256_gf2p8affine_epi64_epi8(bits, a, 1), _mm256_gf2p8affine_epi64_epi8(bits, b, 1)};
}
SI Signs signs7(V s) { return signs(s, 0x7f); }
SI Signs signs8(V s) { return signs(s, 0x80); }
template <int G> SI V sign_mask(const Signs & s) { return G == 7 ? s.last : _mm256_slli_epi16(s.m, G); }
#else
SI V parity8(V t) {   // sets bit 7 of every byte so that the byte has an even number of ones; bit 7 must be 0
    const V tab = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    const V n = _mm256_and_si256(_mm256_xor_si256(t, _mm256_srli_epi16(t, 4)), _mm256_set1_epi8(15));
    return _mm256_or_si256(t, _mm256_shuffle_epi8(tab, n));
}
template <int G> SI V sign_mask(V s) {   // sign bytes in split order -> 32 byte masks (0 or -1) of group G
    const V bits = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    return _mm256_cmpeq_epi8(_mm256_and_si256(SHUF(s, kSign, G), bits), bits);
}
#endif
// 2*scale+1 of the 8 groups, from which scale16 (after scale_bits) or scale8 pick the factors of group G for v_dot
SI V scale_bits(V s) {   // from bit 7 of the sign bytes, as 16-bit values in both lanes
    const V w = _mm256_maddubs_epi16(v_top(s), _mm256_setr_epi64x(0x0402040204020402ll, 0x0402040204020402ll, 0x1008100810081008ll, 0x1008100810081008ll));
    return _mm256_or_si256(_mm256_add_epi16(w, _mm256_permute2x128_si256(w, w, 1)), _mm256_set1_epi16(1));
}
SI V scale_nibbles(const u8 * p) {   // 8 bytes: low lane from the low nibbles, high lane from the high nibbles
    const V v = _mm256_and_si256(v_shifts(load64(p), 0, 0, 4, 4), _mm256_set1_epi8(15));
    return _mm256_or_si256(_mm256_add_epi8(v, v), _mm256_set1_epi8(1));
}
SI V scale_nibbles4(const u8 * p) {   // 4 bytes: groups 0-3 from the low nibbles, 4-7 from the high ones, the same in both lanes
    int s;
    memcpy(&s, p, 4);
    const V v = _mm256_set1_epi32(s), m = _mm256_set1_epi8(15);
    const V n = _mm256_blend_epi32(_mm256_and_si256(v, m), _mm256_and_si256(_mm256_srli_epi16(v, 4), m), 0xAA);
    return _mm256_or_si256(_mm256_add_epi8(n, n), _mm256_set1_epi8(1));
}
template <int G> SI V scale16(V s) { return SHUF(s, kWord, G); }
template <int G> SI V scale8(V s) { return SHUF(s, kByte, G); }
#ifdef KIRA_PAIRS
SI V load4x64(const u64 * g, u32 a, u32 b, u32 c, u32 d) {          // the small cores of Intel need two steps for each operation on 32 bytes
#define TWO(a, b) _mm_castps_si128(_mm_loadh_pi(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i *) (g + a))), (const __m64 *) (g + b)))
    return _mm256_inserti128_si256(_mm256_castsi128_si256(TWO(a, b)), TWO(c, d), 1);
#undef TWO
}
#else
// broadcasts and blends instead of inserts: the shuffle port is the scarce one on many Intel cores
SI V load4x64(const u64 * g, u32 a, u32 b, u32 c, u32 d) {
    const V x = _mm256_blend_epi32(_mm256_set1_epi64x((long long) g[a]), _mm256_set1_epi64x((long long) g[b]), 0x0C);
    const V y = _mm256_blend_epi32(_mm256_set1_epi64x((long long) g[c]), _mm256_set1_epi64x((long long) g[d]), 0xC0);
    return _mm256_blend_epi32(x, y, 0xF0);
}
#endif
template <class I> SI V load8x32(const u32 * g, const I * i) {
#define BL(a, b, m) _mm256_blend_epi32(a, b, m)
#define BC(k) _mm256_set1_epi32((int) g[i[k]])
    return BL(BL(BL(BC(0), BC(1), 0x02), BL(BC(2), BC(3), 0x08), 0x0C), BL(BL(BC(4), BC(5), 0x20), BL(BC(6), BC(7), 0x80), 0xC0), 0xF0);
#undef BL
#undef BC
}
// y + the sums of four neighbouring products: magnitude g, negative where the mask m is set, times activation x, times factor s.
// ONE: there is a single token, otherwise the compiler shares what depends on g and m between the tokens
template <bool ONE> SI V v_dot(V y, V g, V m, V x, V s) {
    const V v = ONE ? _mm256_sub_epi8(_mm256_xor_si256(m, x), m) : _mm256_sign_epi8(x, _mm256_or_si256(m, _mm256_set1_epi8(1)));
    return _mm256_add_epi32(y, _mm256_madd_epi16(_mm256_maddubs_epi16(g, v), s));
}
SI V v_dot4(V w, V x) {   // the sums for signed weights without a factor
    const V g = _mm256_abs_epi8(w), v = _mm256_sign_epi8(x, w);
    return _mm256_madd_epi16(_mm256_maddubs_epi16(g, v), _mm256_set1_epi16(1));
}
#ifdef KIRA_PAIRS
// The same for two groups: magnitudes g and h, signs m and n, activations x and z.  The sums (at most 4 * 62 * 127 = 31496) fit in 16 bits,
// so that one multiplication by the factors serves both groups: three do the work of four.
SI V v_fresh() { V z; __asm__("vpxor %x0, %x0, %x0" : "=x"(z)); return z; }       // free; the compiler would copy a zero, which small cores have to compute
SI V v_dot2(V y, V g, V m, V x, V h, V n, V z, V s) {
    const V a = _mm256_dpbusd_epi32(v_fresh(), g, _mm256_sign_epi8(x, m)), b = _mm256_dpbusd_epi32(v_fresh(), h, _mm256_sign_epi8(z, n));
    return _mm256_dpwssd_epi32(y, _mm256_packs_epi32(a, b), s);
}
SI V v_abs(V w) { return _mm256_abs_epi8(w); }
SI bool fp4_near(const u8 * p, int n, int low) {     // are these n exponents low to low + 14?  Then fp4_powers fit in 16 bits
    V m = v_zero();
    for (int i = 0; i < n; i += 32) m = _mm256_max_epu8(m, _mm256_sub_epi8(v_load(p + i), v_set8(low)));
    m = _mm256_subs_epu8(m, v_set8(14));
    return _mm256_testz_si256(m, m);
}
SI V fp4_powers(const u8 * p, int low) {             // 2^(e-low) of the 8 groups for scale16
    const V f = _mm256_sllv_epi32(_mm256_set1_epi32(1), _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) p)), _mm256_set1_epi32(low)));
    return _mm256_permute4x64_epi64(_mm256_packus_epi32(f, f), 0x88);
}
#endif
SI V fp4(const u8 * p) {   // 16 bytes: weights 0-15 from the low nibbles, 16-31 from the high ones
    const V lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m128i n = _mm_loadu_si128((const __m128i *) p);
#ifdef KIRA_PAIRS
    return _mm256_shuffle_epi8(lut, _mm256_gf2p8affine_epi64_epi8(_mm256_broadcastsi128_si256(n), _mm256_setr_epi64x(0x0102040800000000, 0x0102040800000000, 0x1020408000000000, 0x1020408000000000), 0));
#else
    return _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(n), _mm_srli_epi16(n, 4), 1), _mm256_set1_epi8(15)));
#endif
}
SI void fp4_scales(const u8 * p, float * y) {   // eight times 2^(e-128), built directly in the exponent field
    const V e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) p));
    _mm256_store_si256((V *) y, _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23));
}

#else
// The halves are vectors of the compiler (GCC and clang have them for every target); h_* is what the instruction sets do in different ways.
typedef u8      Hu8  __attribute__((vector_size(16)));
typedef int8_t  Hs8  __attribute__((vector_size(16)));
typedef u16     Hu16 __attribute__((vector_size(16)));
typedef int16_t Hs16 __attribute__((vector_size(16)));
typedef u32     Hu32 __attribute__((vector_size(16)));
typedef i32     Hs32 __attribute__((vector_size(16)));
typedef u64     Hu64 __attribute__((vector_size(16)));
typedef float   Hf   __attribute__((vector_size(16)));
#ifdef __clang__
#define MIX(H, a, b, ...) __builtin_shufflevector((H) (a), (H) (b), __VA_ARGS__)       // elements of a and b by number
#else
#define MIX(H, a, b, ...) __builtin_shuffle((H) (a), (H) (b), (H) {__VA_ARGS__})
#endif
#define ZIP_LO 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23
#define ZIP_HI 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31
#define BITS {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128}

// h_even: parity8;  h_sign: sign_mask;  h_fp4: nibbles -> weights;  h_pick: the factor number G in the lanes h_dot wants;  h_dot4: v_dot4;
// h_near: floats -> the nearest integers, ties to even;  h_wide: four half floats
#if defined(__SSSE3__)
SI Hu8 h_look(Hu8 t, Hu8 i) { return (Hu8) _mm_shuffle_epi8((__m128i) t, (__m128i) i); }
SI Hu8 h_even(Hu8 t) {
    const Hu8 tab = {0, 128, 128, 0, 128, 0, 0, 128, 128, 0, 0, 128, 0, 128, 128, 0};
    return t | h_look(tab, (t ^ (Hu8) ((Hu16) t >> 4)) & 15);
}
template <int G> SI Hu8 h_sign(Hu8 s) {
    const Hu8 bits = BITS;
    return (Hu8) ((MIX(Hu8, s, s, R8(2 * G), R8(2 * G + 1)) & bits) == bits);
}
SI Hu8 h_fp4(Hu8 n) {
    const Hs8 tab = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    return h_look((Hu8) tab, n);
}
template <int G> SI Hu8 h_pick(Hu8 s) { return MIX(Hu8, s, s, W8(2 * G)); }
SI Hs32 h_dot4(Hu8 w, Hu8 x) {
    const __m128i g = _mm_abs_epi8((__m128i) w), v = _mm_sign_epi8((__m128i) x, (__m128i) w);
    return (Hs32) _mm_madd_epi16(_mm_maddubs_epi16(g, v), _mm_set1_epi16(1));
}
template <bool ONE> SI Hs32 h_dot(Hu8 g, Hu8 m, Hu8 x, Hu8 s) {
    const __m128i v = ONE ? (__m128i) ((x ^ m) - m) : _mm_sign_epi8((__m128i) x, (__m128i) (m | 1));
    return (Hs32) _mm_madd_epi16(_mm_maddubs_epi16((__m128i) g, v), (__m128i) s);
}
#elif defined(__aarch64__)
SI Hu8 h_even(Hu8 t) { return (Hu8) vsliq_n_u8((uint8x16_t) t, vcntq_u8((uint8x16_t) t), 7); }
template <int G> SI Hu8 h_sign(Hu8 s) {
    const Hu8 bits = BITS;
    return (Hu8) vtstq_u8((uint8x16_t) MIX(Hu8, s, s, R8(2 * G), R8(2 * G + 1)), (uint8x16_t) bits);
}
SI Hu8 h_fp4(Hu8 n) {
    const Hs8 tab = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    return (Hu8) vqtbl1q_s8((int8x16_t) tab, (uint8x16_t) n);
}
template <int G> SI Hu8 h_pick(Hu8 s) {
    const uint16x8_t w = (uint16x8_t) s;
    return (Hu8) vdupq_laneq_u32(G < 4 ? vmovl_u16(vget_low_u16(w)) : vmovl_high_u16(w), G & 3);
}
SI Hs32 h_dot4(Hu8 w, Hu8 x) {
    const int8x16_t a = (int8x16_t) w, b = (int8x16_t) x;
#ifdef __ARM_FEATURE_DOTPROD
    return (Hs32) vdotq_s32(vdupq_n_s32(0), a, b);
#else
    return (Hs32) vpaddlq_s16(vpaddq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b)), vmull_high_s8(a, b)));
#endif
}
template <bool ONE> SI Hs32 h_dot(Hu8 g, Hu8 m, Hu8 x, Hu8 s) { return h_dot4((g ^ m) - m, x) * (Hs32) s; }
#else
SI Hu8 h_even(Hu8 t) {
    Hu16 x = (Hu16) t;
    x ^= x >> 4;
    x ^= x >> 2;
    x ^= x >> 1;
    return t | (Hu8) (x << 7 & 0x8080);
}
template <int G> SI Hu8 h_sign(Hu8 s) {
    const Hu8 a = G < 4 ? MIX(Hu8, s, s, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7) : MIX(Hu8, s, s, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);
    const Hu16 b = G & 2 ? MIX(Hu16, a, a, 4, 4, 5, 5, 6, 6, 7, 7) : MIX(Hu16, a, a, 0, 0, 1, 1, 2, 2, 3, 3);
    const Hu32 c = G & 1 ? MIX(Hu32, b, b, 2, 2, 3, 3) : MIX(Hu32, b, b, 0, 0, 1, 1);
    const Hu8 bits = BITS;
    return (Hu8) (((Hu8) c & bits) == bits);
}
SI Hu8 h_fp4(Hu8 n) {
    const Hs8 k = (Hs8) (n & 7), m = (Hs8) n > 7;
    return (Hu8) (((k + ((k > 4) & 1) + ((k > 5) & 1) + ((k > 6) & 3)) ^ m) - m);
}
#if defined(__SSE2__)
template <int G> SI Hu8 h_pick(Hu8 s) { return (Hu8) MIX(Hu16, s, s, R8(G)); }
SI Hs16 h_dot2(Hu8 w, Hu8 x) {   // the upper half of (256 w) * (256 x) is w * x
    const __m128i a = (__m128i) w, b = (__m128i) x, m = _mm_set1_epi16(-256);
    const __m128i even = _mm_mulhi_epi16(_mm_slli_epi16(a, 8), _mm_slli_epi16(b, 8)), odd = _mm_mulhi_epi16(_mm_and_si128(a, m), _mm_and_si128(b, m));
    return (Hs16) _mm_add_epi16(even, odd);
}
SI Hs32 h_dot4(Hu8 w, Hu8 x) { return (Hs32) _mm_madd_epi16((__m128i) h_dot2(w, x), _mm_set1_epi16(1)); }
template <bool ONE> SI Hs32 h_dot(Hu8 g, Hu8 m, Hu8 x, Hu8 s) { return (Hs32) _mm_madd_epi16((__m128i) h_dot2((g ^ m) - m, x), (__m128i) s); }
#else
template <int G> SI Hu8 h_pick(Hu8 s) { return (Hu8) ((Hu32) {} + (u32) ((Hu16) s)[G]); }
SI Hs16 h_dot2(Hu8 w, Hu8 x) {
    const Hs16 a = (Hs16) w, b = (Hs16) x;
    return ((Hs16) ((Hu16) a << 8) >> 8) * ((Hs16) ((Hu16) b << 8) >> 8) + (a >> 8) * (b >> 8);
}
SI Hs32 h_dot4(Hu8 w, Hu8 x) {
    const Hs32 t = (Hs32) h_dot2(w, x);
    return ((Hs32) ((Hu32) t << 16) >> 16) + (t >> 16);
}
template <bool ONE> SI Hs32 h_dot(Hu8 g, Hu8 m, Hu8 x, Hu8 s) { return h_dot4((g ^ m) - m, x) * (Hs32) s; }
#endif
#endif

#if defined(__SSE2__)
SI Hs32 h_near(Hf x) { return (Hs32) _mm_cvtps_epi32((__m128) x); }
#elif defined(__aarch64__)
SI Hs32 h_near(Hf x) { return (Hs32) vcvtnq_s32_f32((float32x4_t) x); }
#else
SI Hs32 h_near(Hf x) { return (Hs32) (x + 0x1.8p23f) - 0x4b400000; }      // |x| < 2^22
#endif

struct V { Hu8 a, b; };
struct Vf { Hf a, b; };
SI V  operator&(V x, V y)   { return {x.a & y.a, x.b & y.b}; }
SI Vf operator+(Vf x, Vf y) { return {x.a + y.a, x.b + y.b}; }
SI Vf operator-(Vf x, Vf y) { return {x.a - y.a, x.b - y.b}; }
SI Vf operator*(Vf x, Vf y) { return {x.a * y.a, x.b * y.b}; }
SI Vf operator/(Vf x, Vf y) { return {x.a / y.a, x.b / y.b}; }

template <class H> SI H h_load(const void * p) { H x; memcpy(&x, p, 16); return x; }
SI V    v_load(const void * p)    { return {h_load<Hu8>(p), h_load<Hu8>((const u8 *) p + 16)}; }
SI void v_store(void * p, V x)    { memcpy(p, &x.a, 16); memcpy((u8 *) p + 16, &x.b, 16); }
SI V    v_zero()                  { return {(Hu8) {}, (Hu8) {}}; }
SI V    v_set8(int x)             { return {(Hu8) {} + (u8) x, (Hu8) {} + (u8) x}; }
SI Vf   f_load(const float * p)   { return {h_load<Hf>(p), h_load<Hf>(p + 4)}; }
SI void f_store(float * p, Vf x)  { memcpy(p, &x.a, 16); memcpy(p + 4, &x.b, 16); }
SI Vf   f_set(float x)            { const Hf h = {x, x, x, x}; return {h, h}; }
SI Vf   f_all(const float * p)    { return f_set(*p); }
SI Vf   f_min(Vf a, Vf b)         { return {a.a < b.a ? a.a : b.a, a.b < b.b ? a.b : b.b}; }
SI Vf   f_max(Vf a, Vf b)         { return {a.a > b.a ? a.a : b.a, a.b > b.b ? a.b : b.b}; }
SI Vf   f_abs(Vf a)               { return {(Hf) ((Hu32) a.a & 0x7fffffff), (Hf) ((Hu32) a.b & 0x7fffffff)}; }
SI Vf   f_fma(Vf a, Vf b, Vf c)   { return {a.a * b.a + c.a, a.b * b.b + c.b}; }      // one rounding if the target can, else two
SI Vf   f_fnma(Vf a, Vf b, Vf c)  { return {c.a - a.a * b.a, c.b - a.b * b.b}; }
SI Vf   f_int(V x)                { return {__builtin_convertvector((Hs32) x.a, Hf), __builtin_convertvector((Hs32) x.b, Hf)}; }
SI Vf   f_round(Vf x)             { return f_int({(Hu8) h_near(x.a), (Hu8) h_near(x.b)}); }
SI Vf   f_pow2(Vf n)              { return {(Hf) ((h_near(n.a) + 127) << 23), (Hf) ((h_near(n.b) + 127) << 23)}; }
SI Vf   f_half(const u8 * p) {
    u16 h[8];
    float f[8];
    memcpy(h, p, 16);
    for (int i = 0; i < 8; i++) f[i] = f16_to_f32(h[i]);
    return f_load(f);
}
SI float f_sum(Vf x) {
    const Hf h = x.a + x.b;
    return (h[0] + h[2]) + (h[1] + h[3]);
}
SI float f_top(Vf x) {
    const Hf h = x.a > x.b ? x.a : x.b;
    return vmax(vmax(h[0], h[2]), vmax(h[1], h[3]));
}
SI void f_sums(const float (*x)[8], float * y) {
    for (int i = 0; i < 8; i++) y[i] = ((x[i][0] + x[i][1]) + (x[i][2] + x[i][3])) + ((x[i][4] + x[i][5]) + (x[i][6] + x[i][7]));
}
SI V v_round(Vf a, Vf b, Vf c, Vf d) {
    const Hs32 h[8] = {h_near(a.a), h_near(a.b), h_near(b.a), h_near(b.b), h_near(c.a), h_near(c.b), h_near(d.a), h_near(d.b)};
    i32 x[32];
    u8 y[32];
    memcpy(x, h, sizeof x);
    for (int i = 0; i < 32; i++) y[i] = (u8) x[i];
    return v_load(y);
}

SI V v_top(V s) { return {s.a >> 7, s.b >> 7}; }
SI V v_shifts(u64 q, int a, int b, int c, int d) { return {(Hu8) (Hu64) {q >> a, q >> b}, (Hu8) (Hu64) {q >> c, q >> d}}; }
SI void v_zip(V lo, V hi, u16 * y) {
    v_store(y, {MIX(Hu8, lo.a, hi.a, ZIP_LO), MIX(Hu8, lo.b, hi.b, ZIP_LO)});
    v_store(y + 16, {MIX(Hu8, lo.a, hi.a, ZIP_HI), MIX(Hu8, lo.b, hi.b, ZIP_HI)});
}
SI V parity8(V t) { return {h_even(t.a), h_even(t.b)}; }
template <int G> SI V sign_mask(V s) { return {h_sign<G>(s.a), h_sign<G>(s.b)}; }
// here the factors are always 16-bit values
SI V scale_bits(V s) {
    const Hu16 x = (Hu16) s.a, y = (Hu16) s.b;
    const Hu8 w = (Hu8) ((x >> 6 & 2) | (x >> 13 & 4) | (y >> 4 & 8) | (y >> 11 & 16) | 1);
    return {w, w};
}
SI Hu8 h_factors(u64 s) {   // eight scales
    const Hu8 w = (Hu8) (Hu64) {2 * s + 0x0101010101010101, 0}, zero = {};
    return MIX(Hu8, w, zero, ZIP_LO);
}
SI V scale_nibbles(const u8 * p) {
    const u64 q = load64(p), m = 0x0f0f0f0f0f0f0f0f;
    return {h_factors(q & m), h_factors(q >> 4 & m)};
}
SI V scale_nibbles4(const u8 * p) {
    u32 q;
    memcpy(&q, p, 4);
    const Hu8 w = h_factors((q & 0x0f0f0f0f) | (u64) (q >> 4 & 0x0f0f0f0f) << 32);
    return {w, w};
}
template <int G> SI V scale16(V s) { return {h_pick<G>(s.a), h_pick<G>(s.b)}; }
template <int G> SI V scale8(V s) { return scale16<G>(s); }
SI V load4x64(const u64 * g, u32 a, u32 b, u32 c, u32 d) { return {(Hu8) (Hu64) {g[a], g[b]}, (Hu8) (Hu64) {g[c], g[d]}}; }
template <class I> SI V load8x32(const u32 * g, const I * i) {
    return {(Hu8) (Hu32) {g[i[0]], g[i[1]], g[i[2]], g[i[3]]}, (Hu8) (Hu32) {g[i[4]], g[i[5]], g[i[6]], g[i[7]]}};
}
template <bool ONE> SI V v_dot(V y, V g, V m, V x, V s) {
    return {(Hu8) ((Hs32) y.a + h_dot<ONE>(g.a, m.a, x.a, s.a)), (Hu8) ((Hs32) y.b + h_dot<ONE>(g.b, m.b, x.b, s.b))};
}
SI V v_dot4(V w, V x) { return {(Hu8) h_dot4(w.a, x.a), (Hu8) h_dot4(w.b, x.b)}; }
SI V fp4(const u8 * p) {
    const Hu8 n = h_load<Hu8>(p);
    return {h_fp4(n & 15), h_fp4(n >> 4)};
}
SI void fp4_scales(const u8 * p, float * y) {
    u32 e[8];
    for (int i = 0; i < 8; i++) e[i] = ((u32) p[i] - 1) << 23;
    memcpy(y, e, 32);
}
#endif
