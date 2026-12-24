// SPDX-License-Identifier: Apache-2.0
// GPU kernels.  Included by gpu_hip.cpp (AMD), gpu_cuda_kernels.cpp (NVIDIA) and gpu_emu.cpp (host compiler, lanes as fibers).
// The including file defines: DEV, KERNEL(max lanes per group), SHARED, BARRIER(), WAVE(), TID, GID, CP(T), TO_CP(T, p),
// ATOMIC_INC(p), UNROLL(n), OPAQUE(x) (keeps the compiler from splitting a word operation), LOADED(v) (all of v[8] is there:
// so the loads go out together), the math macros, h2f, f2h, PERM,
// DOT2(a, b, s) = s + the products of two pairs of fp16,
// Wide (words that all lanes of a wave want: each lane fetches one, [i] hands it to all)
//
// Rules the kernels follow so that they are fast on GCN:
//  - one lane = one row (or one token); whatever all lanes share is read through CP pointers, which become scalar loads
//  - except in bulk: a wave waits for each scalar load, so large amounts go through the vector path (Wide)
//  - a wave reads and writes neighbouring addresses; rows 4096 bytes apart (or a multiple) meet in the same set of the cache
//  - weights are read in 16-byte pieces, up to eight of them at once: a wave that waits for each piece spends its time waiting
//  - few, short LDS phases; no global atomics
#include "iq_grids.h"
#include "kernel_args.h"

typedef unsigned int   uk;
typedef unsigned short hk;
typedef uk v4u __attribute__((vector_size(16), aligned(4)));

// What a file may define, too, if the plain way is slow on its hardware:
#ifndef LD16         // 16 bytes at an address that is a multiple of A
#define LD16(A, p) (*(const v4u *) (p))
#define ST16(p, v) (*(v4u *) (p) = (v))
#endif
#ifndef ROW          // n floats (a multiple of 32) that all lanes of a wave want; none of them may have returned before
#define ROW(n) CP(float)
#define TO_ROW(n, p) TO_CP(float, p)
#endif
#ifndef HEADS_WORDS  // every head with every word of a key: a head after the other, or a word after the other
#define HEADS_WORDS(h, j) UNROLL(4) for (int h = 0; h < ATT_H; h++) UNROLL(32) for (int j = 0; j < 32; j++)
#endif

DEV v4u   ld4(const void * p) { return LD16(16, p); }          // both only at multiples of 16
DEV void  st4(void * p, v4u v) { ST16(p, v); }
DEV float fma_(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
DEV float s8f(uk v, int k) { return (float) (int) (signed char) (v >> (8 * k)); }
DEV float as_f(uk v) { union { uk u; float f; } c; c.u = v; return c.f; }
DEV uk    as_u(float v) { union { uk u; float f; } c; c.f = v; return c.u; }
DEV float fmin_(float a, float b) { return a < b ? a : b; }
DEV float fmax_(float a, float b) { return a > b ? a : b; }
DEV float swiglu_(float g, float u, float lim) {
    g = fmin_(g, lim);
    u = fmax_(fmin_(u, lim), -lim);
    return g / (1.0f + EXPF(-g)) * u;
}

// ---------------------------------------------------------------------------------------------------- block decoders
// A sink takes the weights of one block of 256: q4(j, w, s) = weights j..j+3 as signed bytes of w with scale s,
// end(s) = the scale group is complete, blk(d) = block scale, f1(j, v) = weight j as float.
struct SinkMv {   // running sum of weight * x
    ROW(256) x;
    float acc, bs, gs;
    DEV void init() { acc = bs = gs = 0; }
    DEV void q4(int j, uk w, float) {
        gs = fma_(s8f(w, 0), x[j], gs);
        gs = fma_(s8f(w, 1), x[j + 1], gs);
        gs = fma_(s8f(w, 2), x[j + 2], gs);
        gs = fma_(s8f(w, 3), x[j + 3], gs);
    }
    DEV void end(float s) { bs = fma_(gs, s, bs); gs = 0; }
    DEV void begin(float) {}
    DEV void blk(float d) { acc = fma_(bs, d, acc); bs = 0; }
    DEV void f1(int j, float v) { acc = fma_(v, x[j], acc); }
};
// Unpacked weights for many tokens: 64 rows x 16 columns of fp16 and one float scale per row.  The fp16 hold the small
// integers of the format (or the significant bits of floats), so nothing is rounded.  Always four rows of columns 0-7, then the
// same rows of columns 8-15: a store of all lanes fills whole pieces of 64 bytes (NVIDIA takes 1.5 times as long for halves of 32).
constexpr int UNP = 576;   // words per piece: 512 weights + 64 scales
struct SinkF16 {
    uk * out;     // piece 0 of this block
    int row;
    bool rest;
    float d, b[16];
    uk h[8];
    DEV void init() {}
    DEV void begin(float v) { d = v; }
    DEV void put(int j) {   // whole pieces of 16 bytes: single words would keep the memory busy three times as long
        uk * o = out + (j >> 4) * UNP + (row >> 2) * 32 + (row & 3) * 4;
        const v4u a = {h[0], h[1], h[2], h[3]}, c = {h[4], h[5], h[6], h[7]};
        st4(o, a);
        st4(o + 16, c);
    }
    DEV void q4(int j, uk w, float s) {
        const int i = (j & 15) >> 1;
        if (i == 0) ((float *) out)[(j >> 4) * UNP + 512 + row] = s * d;
        h[i] = (uk) f2h(s8f(w, 0)) | (uk) f2h(s8f(w, 1)) << 16;
        h[i + 1] = (uk) f2h(s8f(w, 2)) | (uk) f2h(s8f(w, 3)) << 16;
        if (i == 6) put(j);
    }
    DEV void end(float) {}
    DEV void blk(float) {}
    DEV uk top() const {   // power of two of the largest value
        uk m = 0;
        UNROLL(16) for (int i = 0; i < 16; i++) { const uk a = as_u(b[i]) & 0x7f800000u; m = a > m ? a : m; }
        return m < 0x10000000u || m > 0x70000000u ? 0x3f800000u : m;      // zeros and absurd values: scale 1
    }
    DEV void f1(int j, float v) {
        b[j & 15] = v;
        if ((j & 15) != 15) return;
        uk m = top();
        if (rest) {
            const float up = as_f(0x7f000000u - m), dn = as_f(m);
            UNROLL(16) for (int i = 0; i < 16; i++) b[i] -= h2f(f2h(b[i] * up)) * dn;
            m = top();
        }
        const float inv = as_f(0x7f000000u - m);
        ((float *) out)[(j >> 4) * UNP + 512 + row] = as_f(m);
        UNROLL(8) for (int i = 0; i < 8; i++) h[i] = (uk) f2h(b[2 * i] * inv) | (uk) f2h(b[2 * i + 1] * inv) << 16;
        put(j);
    }
};

// tables in LDS: magnitudes as bytes, two words per 2-bit entry, one per 3-bit entry
DEV uk lev2(uk c) {   // four 2-bit codes -> bytes 8 / 25 / 43
    uk x = (c & 3) | (c & 12) << 6 | (c & 48) << 12 | (c & 192) << 18;
    return x * 17 + 0x08080808u + ((x >> 1) & 0x01010101u);
}
DEV uk spread3(uk c) { return (c & 7) | (c & 0x38) << 5 | (c & 0x1c0) << 10 | (c & 0xe00) << 15; }
DEV uk lev3x(uk c) { uk x = spread3(c); return x * 8 + 0x04040404u + ((x & (x >> 1) & (x >> 2)) & 0x01010101u) * 2; }
DEV uk lev3s(uk c) { return spread3(c) * 2 + 0x01010101u; }

template <int TY> struct Tab { static constexpr int words = 1; };
template <> struct Tab<VT_IQ2_XXS> { static constexpr int words = 512; };
template <> struct Tab<VT_IQ2_XS>  { static constexpr int words = 1024; };
template <> struct Tab<VT_IQ2_S>   { static constexpr int words = 2048; };
template <> struct Tab<VT_IQ3_XXS> { static constexpr int words = 256; };
template <> struct Tab<VT_IQ3_S>   { static constexpr int words = 512; };
template <int TY> DEV void tab_init(uk * L, int tid, int n) {   // every lane of the group fills its share
    if (Tab<TY>::words == 1) return;
    const int e = TY == VT_IQ2_XXS || TY == VT_IQ3_XXS ? 256 : TY == VT_IQ2_S ? 1024 : 512;
    for (int i = tid; i < e; i += 4 * n) {
        uk c[4];
        UNROLL(4) for (int k = 0; k < 4; k++) {
            const int q = (i + k * n) & (e - 1);
            c[k] = TY == VT_IQ2_XXS ? kira_grid2xxs[q & 255] : TY == VT_IQ2_XS ? kira_grid2xs[q & 511] : TY == VT_IQ2_S ? kira_grid2s[q & 1023] :
                   TY == VT_IQ3_XXS ? kira_grid3xxs[q & 255] : kira_grid3s[q & 511];
        }
        UNROLL(4) for (int k = 0; k < 4; k++) {
            const int q = (i + k * n) & (e - 1);      // a wrapped index writes its entry a second time
            if (TY == VT_IQ3_XXS) L[q] = lev3x(c[k]);
            else if (TY == VT_IQ3_S) L[q] = lev3s(c[k]);
            else { L[2 * q] = lev2(c[k]); L[2 * q + 1] = lev2(c[k] >> 8); }
        }
    }
    BARRIER();
}

DEV uk neg_bytes(uk m, uk s) {   // bytes of m (none of them 0), negated where the byte of s is 1
    uk h = s << 8;
    OPAQUE(h);                    // otherwise this becomes a slow multiplication by 255
    return (m ^ (h - s)) + s;
}
DEV uk negate4(uk m, uk n) { return neg_bytes(m, (n * 0x00204081u) & 0x01010101u); }   // sign bits in the low four bits of n
DEV uk parity7(uk t) {   // completes four 7-bit sign groups to an even number of minus signs; bit 7 of each byte must be 0
    uk p = t ^ (t >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return t | (p & 0x01010101u) << 7;
}
// sign bytes in split order: the two bytes of quarters 0,1 (h = 0) or 2,3 (h = 1) of group g
DEV uk sgn2(const uk * S, int g, int h) { return S[4 * h + (g >> 1)] >> (16 * (g & 1)); }
DEV float scale_bits(uk a, uk b) {   // bit 7 of four sign bytes -> 2 s + 1
    const uk s = ((a >> 7) & 1) | ((a >> 14) & 2) | ((b >> 5) & 4) | ((b >> 12) & 8);
    return (float) (2 * s + 1);
}

template <int TY, bool IL> struct Dec;

// address of 16-byte piece c of this lane: interleaved over the 64 rows, or contiguous per row
template <int TY, bool IL> DEV v4u piece(const u8k * pb, int lane, int c) {
    return IL ? ld4(pb + c * 1024 + lane * 16) : LD16(pk_payload(TY) & -pk_payload(TY), pb + lane * pk_payload(TY) + c * 16);
}
template <int TY> DEV float tail_d(const u8k * pb, int lane) { return h2f(*(const hk *) (pb + 64 * pk_payload(TY) + lane * 2)); }

template <bool IL> struct Dec<VT_Q6_K, IL> {
    template <class S> DEV static void run(const u8k * pb, int lane, const uk *, S & s) {
        const float d = tail_d<VT_Q6_K>(pb, lane);
        const v4u sc = piece<VT_Q6_K, IL>(pb, lane, 12);
        s.begin(d);
        UNROLL(4) for (int q = 0; q < 4; q++) {
            uk w[12];
            UNROLL(3) for (int c = 0; c < 3; c++) {
                const v4u v = piece<VT_Q6_K, IL>(pb, lane, 3 * q + c);
                w[4 * c] = v[0]; w[4 * c + 1] = v[1]; w[4 * c + 2] = v[2]; w[4 * c + 3] = v[3];
            }
            UNROLL(4) for (int k = 0; k < 4; k++) {
                const float f = s8f(sc[q], k) * 0.25f;   // the weights sit in the upper six bits
                const uk a = w[3 * k], b = w[3 * k + 1], c = w[3 * k + 2];
                const int j = 64 * q + 16 * k;
                uk m0 = a & 0xfcfcfcfcu, m1 = b & 0xfcfcfcfcu, m2 = c & 0xfcfcfcfcu;
                OPAQUE(m0); OPAQUE(m1); OPAQUE(m2);      // one AND per word, not one per byte
                s.q4(j, m0, f);
                s.q4(j + 4, m1, f);
                s.q4(j + 8, m2, f);
                s.q4(j + 12, (a & 0x03030303u) << 6 | (b & 0x03030303u) << 4 | (c & 0x03030303u) << 2, f);
                s.end(f);
            }
        }
        s.blk(d);
    }
};
template <bool IL> struct Dec<VT_Q8_0, IL> {
    template <class S> DEV static void run(const u8k * pb, int lane, const uk *, S & s) {
        const v4u sc = piece<VT_Q8_0, IL>(pb, lane, 16);
        s.begin(1.0f);
        v4u p[8];
        UNROLL(8) for (int g = 0; g < 8; g++) {
            if (!(g & 3)) { UNROLL(8) for (int c = 0; c < 8; c++) p[c] = piece<VT_Q8_0, IL>(pb, lane, 2 * g + c); LOADED(p); }
            const float f = g & 1 ? h2f((hk) (sc[g >> 1] >> 16)) : h2f((hk) sc[g >> 1]);
            UNROLL(2) for (int c = 0; c < 2; c++) {
                const v4u v = p[2 * (g & 3) + c];
                const int j = 32 * g + 16 * c;
                s.q4(j, v[0], f); s.q4(j + 4, v[1], f); s.q4(j + 8, v[2], f); s.q4(j + 12, v[3], f);
            }
            s.end(f);
        }
        s.blk(1.0f);
    }
};
template <bool IL> struct Dec<VT_BF16, IL> {
    template <class S> DEV static void run(const u8k * pb, int lane, const uk *, S & s) {
        v4u p[8];
        UNROLL(32) for (int c = 0; c < 32; c++) {
            if (!(c & 7)) { UNROLL(8) for (int i = 0; i < 8; i++) p[i] = piece<VT_BF16, IL>(pb, lane, c + i); LOADED(p); }
            const v4u v = p[c & 7];
            UNROLL(4) for (int i = 0; i < 4; i++) { s.f1(8 * c + 2 * i, as_f(v[i] << 16)); s.f1(8 * c + 2 * i + 1, as_f(v[i] & 0xffff0000u)); }
        }
    }
};
template <bool IL> struct Dec<VT_F16, IL> {
    template <class S> DEV static void run(const u8k * pb, int lane, const uk *, S & s) {
        v4u p[8];
        UNROLL(32) for (int c = 0; c < 32; c++) {
            if (!(c & 7)) { UNROLL(8) for (int i = 0; i < 8; i++) p[i] = piece<VT_F16, IL>(pb, lane, c + i); LOADED(p); }
            const v4u v = p[c & 7];
            UNROLL(4) for (int i = 0; i < 4; i++) { s.f1(8 * c + 2 * i, h2f((hk) v[i])); s.f1(8 * c + 2 * i + 1, h2f((hk) (v[i] >> 16))); }
        }
    }
};
template <bool IL> struct Dec<VT_F32, IL> {
    template <class S> DEV static void run(const u8k * pb, int lane, const uk *, S & s) {
        v4u p[8];
        UNROLL(64) for (int c = 0; c < 64; c++) {
            if (!(c & 7)) { UNROLL(8) for (int i = 0; i < 8; i++) p[i] = piece<VT_F32, IL>(pb, lane, c + i); LOADED(p); }
            const v4u v = p[c & 7];
            UNROLL(4) for (int i = 0; i < 4; i++) s.f1(4 * c + i, as_f(v[i]));
        }
    }
};
template <bool IL> struct Dec<VT_MXFP4, IL> {
    DEV static uk nib(uk n) {   // four nibbles in the low halves of the bytes -> signed bytes, values doubled
        const uk i = n & 0x07070707u, s = (n >> 3) & 0x01010101u;
        uk h = s << 8;
        OPAQUE(h);
        const uk m = h - s;       // 0xff in the bytes of negative values; two tables, because -0 exists here
        return (m & PERM(0xf4f8fafcu, 0xfdfeff00u, i)) | (~m & PERM(0x0c080604u, 0x03020100u, i));
    }
    template <class S> DEV static void run(const u8k * pb, int lane, const uk *, S & s) {
        const uk * e = (const uk *) (pb + 64 * 128 + lane * 8);
        const uk e0 = e[0], e1 = e[1];
        s.begin(1.0f);
        UNROLL(8) for (int g = 0; g < 8; g++) {
            const uk x = ((g < 4 ? e0 : e1) >> (8 * (g & 3))) & 255;
            const float f = as_f((x - 1) << 23);          // 2^(e-128)
            const v4u v = piece<VT_MXFP4, IL>(pb, lane, g);
            UNROLL(4) for (int i = 0; i < 4; i++) s.q4(32 * g + 4 * i, nib(v[i] & 0x0f0f0f0fu), f);
            UNROLL(4) for (int i = 0; i < 4; i++) s.q4(32 * g + 16 + 4 * i, nib((v[i] >> 4) & 0x0f0f0f0fu), f);
            s.end(f);
        }
        s.blk(1.0f);
    }
};
template <bool IL> struct Dec<VT_IQ2_XXS, IL> {
    template <class S> DEV static void run(const u8k * pb, int lane, const uk * L, S & s) {
        const float d = tail_d<VT_IQ2_XXS>(pb, lane) * 0.125f;
        const v4u i0 = piece<VT_IQ2_XXS, IL>(pb, lane, 0), i1 = piece<VT_IQ2_XXS, IL>(pb, lane, 1);
        const v4u s0 = piece<VT_IQ2_XXS, IL>(pb, lane, 2), s1 = piece<VT_IQ2_XXS, IL>(pb, lane, 3);
        const uk R[8] = {s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3]};
        uk F[8];
        UNROLL(8) for (int i = 0; i < 8; i++) F[i] = parity7(R[i] & 0x7f7f7f7fu);
        s.begin(d);
        UNROLL(8) for (int g = 0; g < 8; g++) {
            const float f = scale_bits(sgn2(R, g, 0), sgn2(R, g, 1));
            const uk ix = g < 4 ? i0[g] : i1[g & 3];
            UNROLL(4) for (int l = 0; l < 4; l++) {
                const uk sg = sgn2(F, g, l >> 1) >> (8 * (l & 1)), e = (ix >> (8 * l)) & 255;
                s.q4(32 * g + 8 * l, negate4(L[2 * e], sg & 15), f);
                s.q4(32 * g + 8 * l + 4, negate4(L[2 * e + 1], (sg >> 4) & 15), f);
            }
            s.end(f);
        }
        s.blk(d);
    }
};
// IQ2_XS and IQ2_S differ in where the high index bits come from
template <int TY, bool IL> struct Dec2 {
    template <class S> DEV static void run(const u8k * pb, int lane, const uk * L, S & s) {
        const float d = tail_d<TY>(pb, lane) * 0.125f;
        const v4u a0 = piece<TY, IL>(pb, lane, 0), a1 = piece<TY, IL>(pb, lane, 1);
        const v4u s0 = piece<TY, IL>(pb, lane, 2), s1 = piece<TY, IL>(pb, lane, 3);
        const uk A[8] = {a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]};
        const uk R[8] = {s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3]};
        uk F[8], hi0 = 0, hi1 = 0;
        const uk * z = (const uk *) (pb + lane * pk_payload(TY) + 64);
        uk c0, c1;
        if (TY == VT_IQ2_S) { const v4u v = ld4(z); hi0 = v[0]; hi1 = v[1]; c0 = v[2]; c1 = v[3]; }
        else { c0 = z[0]; c1 = z[1]; }
        UNROLL(8) for (int i = 0; i < 8; i++) F[i] = TY == VT_IQ2_S ? R[i] : parity7(R[i] & 0x7f7f7f7fu);
        s.begin(d);
        UNROLL(8) for (int g = 0; g < 8; g++) {
            const uk sc = ((g < 4 ? c0 : c1) >> (8 * (g & 3))) & 255;
            UNROLL(2) for (int h = 0; h < 2; h++) {
                const float f = (float) (2 * ((sc >> (4 * h)) & 15) + 1);
                const uk sw = sgn2(F, g, h), rw = sgn2(R, g, h), aw = sgn2(A, g, h);
                UNROLL(2) for (int l = 0; l < 2; l++) {
                    const int pos = 2 * g + l;                          // position inside this half
                    uk e = (aw >> (8 * l)) & 255;
                    if (TY == VT_IQ2_S) e |= (((pos & 4 ? hi1 : hi0) >> (8 * (pos & 3) + 2 * (2 * h + (pos >> 3)))) & 3) << 8;
                    else                e |= ((rw >> (8 * l + 7)) & 1) << 8;
                    const uk sg = sw >> (8 * l);
                    const int j = 32 * g + 16 * h + 8 * l;
                    s.q4(j, negate4(L[2 * e], sg & 15), f);
                    s.q4(j + 4, negate4(L[2 * e + 1], (sg >> 4) & 15), f);
                }
                s.end(f);
            }
        }
        s.blk(d);
    }
};
template <bool IL> struct Dec<VT_IQ2_XS, IL> : Dec2<VT_IQ2_XS, IL> {};
template <bool IL> struct Dec<VT_IQ2_S, IL> : Dec2<VT_IQ2_S, IL> {};
template <int TY, bool IL> struct Dec3 {   // IQ3_XXS, IQ3_S
    template <class S> DEV static void run(const u8k * pb, int lane, const uk * L, S & s) {
        const bool XX = TY == VT_IQ3_XXS;
        const float d = tail_d<TY>(pb, lane) * (XX ? 0.25f : 1.0f);
        const v4u s0 = piece<TY, IL>(pb, lane, 4), s1 = piece<TY, IL>(pb, lane, 5);
        const uk R[8] = {s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3]};
        uk F[8], hi0 = 0, hi1 = 0, sc = 0;
        if (!XX) { const uk * z = (const uk *) (pb + lane * pk_payload(TY) + 96); hi0 = z[0]; hi1 = z[1]; sc = z[2]; }
        UNROLL(8) for (int i = 0; i < 8; i++) F[i] = XX ? parity7(R[i] & 0x7f7f7f7fu) : R[i];
        s.begin(d);
        UNROLL(4) for (int c = 0; c < 4; c++) {
            const v4u ix = piece<TY, IL>(pb, lane, c);
            UNROLL(2) for (int gg = 0; gg < 2; gg++) {
                const int g = 2 * c + gg;
                const float f = XX ? scale_bits(sgn2(R, g, 0), sgn2(R, g, 1)) : (float) (2 * ((sc >> (8 * (g & 3) + (g & 4))) & 15) + 1);
                UNROLL(8) for (int i = 0; i < 8; i++) {
                    uk e = (ix[2 * gg + (i >> 2)] >> (8 * (i & 3))) & 255;
                    if (!XX) e |= (((i & 4 ? hi1 : hi0) >> (8 * (i & 3) + g)) & 1) << 8;
                    const uk sg = sgn2(F, g, i >> 2) >> (4 * (i & 3));
                    s.q4(32 * g + 4 * i, negate4(L[e], sg & 15), f);
                }
                s.end(f);
            }
        }
        s.blk(d);
    }
};
template <bool IL> struct Dec<VT_IQ3_XXS, IL> : Dec3<VT_IQ3_XXS, IL> {};
template <bool IL> struct Dec<VT_IQ3_S, IL> : Dec3<VT_IQ3_S, IL> {};

// ------------------------------------------------------------------------------------------------- matrix * vector
// Memory and LDS answer after hundreds of clocks, so the loops below ask for many values at once (constant bounds, fully
// unrolled, indices clamped instead of branches around the loads) before they use the first one.
DEV float wave_sum(const float (*part)[64], int first, int n, int lane) {
    float v[16], y = 0;
    UNROLL(16) for (int w = 0; w < 16; w++) v[w] = part[first + (w < n ? w : 0)][lane];
    UNROLL(16) for (int w = 0; w < 16; w++) y += w < n ? v[w] : 0.0f;
    return y;
}
template <int TY, bool IL> KERNEL(1024) void k_matvec(MatvecArgs a) {
    SHARED float part[16][64];
    SHARED uk L[Tab<TY>::words];
    const int lane = TID & 63, wv = WAVE();
    const int t = GID / a.panels, panel = GID % a.panels;
    tab_init<TY>(L, TID, 64 * a.nw);
    const int xr = a.use_idx ? a.tok[t] : t;
    const float * x = a.x + (size_t) xr * a.x_stride + (a.grp_panels ? panel / a.grp_panels * a.grp_cols : 0);
    const int b0 = a.nb * wv / a.nw, b1 = a.nb * (wv + 1) / a.nw;
    const u8k * pb = a.w + (size_t) (panel * a.nb + b0) * pk_block(TY);
    SinkMv s;
    s.init();
    for (int b = b0; b < b1; b++, pb += pk_block(TY)) {
        s.x = TO_ROW(256, x + 256 * b);
        Dec<TY, IL>::run(pb, lane, L, s);
    }
    part[wv][lane] = s.acc;
    BARRIER();
    if (TID >= 64) return;
    float y = wave_sum(part, 0, a.nw, lane);
    if (a.rope_mod && panel % a.rope_mod == a.rope_mod - 1) {   // pairs (2i, 2i+1) of the last 64 dimensions of a head
        const float z = wave_sum(part, 0, a.nw, lane ^ 1);
        const float co = a.rope[(size_t) t * 64 + (lane & ~1)], si = a.rope[(size_t) t * 64 + (lane | 1)];
        y = lane & 1 ? z * si + y * co : y * co - z * si;
    }
    const int r = panel * 64 + lane;
    if (r < a.rows) a.y[(size_t) t * a.y_stride + r] = y * a.scale;
}

// gate and up of one expert (or of the shared expert) and the activation in between
template <int TY, bool IL> KERNEL(1024) void k_gateup(GateUpArgs a) {
    SHARED float part[16][64];
    SHARED uk L[Tab<TY>::words];
    const int lane = TID & 63, wv = WAVE();
    const int j = GID / a.panels, p = GID % a.panels;
    tab_init<TY>(L, TID, 128 * a.nw);
    const float * x = a.x + (size_t) a.job[j].tok * a.x_stride;
    const int up = a.mode ? a.mode == 2 : wv >= a.nw;               // half of the waves each, or all of them for one matrix
    const int w = a.mode ? wv : up ? wv - a.nw : wv, nw = a.mode ? 2 * a.nw : a.nw;
    const int b0 = a.nb * w / nw, b1 = a.nb * (w + 1) / nw;
    const u8k * pb = a.job[j].base + (size_t) (p / a.ppp) * a.part_bytes + (up ? a.off_up : a.off_gate) + (size_t) (p % a.ppp * a.nb + b0) * pk_block(TY);
    SinkMv s;
    s.init();
    for (int b = b0; b < b1; b++, pb += pk_block(TY)) {
        s.x = TO_ROW(256, x + 256 * b);
        Dec<TY, IL>::run(pb, lane, L, s);
    }
    part[wv][lane] = s.acc;
    BARRIER();
    if (TID >= 64) return;
    const float g = wave_sum(part, 0, a.nw, lane), u = wave_sum(part, a.nw, a.nw, lane);
    a.a[(size_t) j * a.a_stride + p * 64 + lane] = a.mode ? g + u : swiglu_(g, u, a.lim);
}

// weighted sum of the down projections of all experts of a token
template <int TY, bool IL> KERNEL(1024) void k_down(DownArgs a) {
    SHARED float part[16][64];
    SHARED uk L[Tab<TY>::words];
    const int lane = TID & 63, wv = WAVE();
    const int t = GID / a.panels, p = GID % a.panels;
    tab_init<TY>(L, TID, 64 * a.nw);
    const int n = (a.first[t + 1] - a.first[t]) * a.nb;
    const int u0 = n * wv / a.nw, u1 = n * (wv + 1) / a.nw;
    float acc = 0;
    SinkMv s;
    s.init();
    for (int u = u0; u < u1; u++) {
        const int j = a.first[t] + u / a.nb, b = u % a.nb;
        const u8k * pb = a.job[j].base + (size_t) (p / a.ppp) * a.part_bytes + a.off_down + (size_t) (p % a.ppp * a.nb + b) * pk_block(TY);
        s.x = TO_ROW(256, a.a + (size_t) j * a.a_stride + 256 * b);
        Dec<TY, IL>::run(pb, lane, L, s);
        acc = fma_(s.acc, a.job[j].w, acc);
        s.acc = 0;
    }
    part[wv][lane] = acc;
    BARRIER();
    if (TID >= 64) return;
    const float y = wave_sum(part, 0, a.nw, lane);
    float * o = a.y + (size_t) a.row[t] * a.y_stride + p * 64 + lane;
    *o = a.add ? *o + y : y;
}

KERNEL(256) void k_act(ActArgs a) {   // GID = row, 256 lanes
    for (int i = TID; i < a.n; i += 256)
        a.a[(size_t) GID * a.stride_out + i] = swiglu_(a.g[(size_t) GID * a.stride_in + i], a.u[(size_t) GID * a.stride_in + i], a.lim);
}

// ------------------------------------------------------------------------------------------------- hyper-connections
KERNEL(64) void k_hcpost(HcPostArgs a) {   // group = (token, slice of the dimensions)
    SHARED float L[64][25];
    const int lane = TID, t = GID / a.ngrp, g = GID % a.ngrp, D = a.D;
    float * X = a.X + (size_t) t * 4 * D;
    CP(float) m = TO_CP(float, a.mix + (size_t) t * KIRA_MIX);
    float P[25];
    UNROLL(25) for (int r = 0; r < 25; r++) P[r] = 0;
    for (int k = 0; k < a.dpl; k++) {
        const int d = (g * a.dpl + k) * 64 + lane;
        v4u f[4][6];
        if (a.fn) UNROLL(4) for (int s = 0; s < 4; s++) UNROLL(6) for (int c = 0; c < 6; c++) f[s][c] = ld4(a.fn + ((size_t) s * D + d) * 24 + 4 * c);
        float x[4] = {X[d], X[D + d], X[2 * D + d], X[3 * D + d]};
        if (a.mix) {
            const size_t i = (size_t) t * D + d;
            float c = a.a[i];
            if (a.b) c += a.b[i];
            if (a.c) c += a.c[i];
            float y[4];
            UNROLL(4) for (int o = 0; o < 4; o++) {
                float v = c * m[4 + o];
                UNROLL(4) for (int s = 0; s < 4; s++) v = fma_(x[s], m[8 + o + 4 * s], v);
                y[o] = v;
            }
            UNROLL(4) for (int o = 0; o < 4; o++) { x[o] = y[o]; X[o * D + d] = y[o]; }
        }
        if (a.fn) {
            UNROLL(4) for (int s = 0; s < 4; s++) {
                UNROLL(6) for (int c = 0; c < 6; c++)
                    UNROLL(4) for (int i = 0; i < 4; i++) P[4 * c + i] = fma_(as_f(f[s][c][i]), x[s], P[4 * c + i]);
                P[24] = fma_(x[s], x[s], P[24]);
            }
        }
    }
    if (a.fn == nullptr) return;
    UNROLL(25) for (int r = 0; r < 25; r++) L[lane][r] = P[r];
    BARRIER();
    if (lane >= 25) return;
    float v = 0;
    for (int i = 0; i < 64; i += 16) {
        float q[16];
        UNROLL(16) for (int k = 0; k < 16; k++) q[k] = L[i + k][lane];
        UNROLL(16) for (int k = 0; k < 16; k++) v += q[k];
    }
    a.part[(size_t) GID * 25 + lane] = v;
}

constexpr int HCF_LANES = 640;       // lanes that build the collapsed input, besides the 64 of the mix
KERNEL(704) void k_hcfin(HcFinArgs a) {   // group = token: wave 0 computes the mix, the others the collapsed and normed input
    SHARED float PP[2048];
    SHARED float M[25];
    SHARED float Q[HCF_LANES];
    SHARED float Q2[32];
    const int t = GID, D = a.D, l = TID - 64;
    CP(float) w = TO_CP(float, a.pre + (size_t) t * KIRA_MIX);
    const float * X = a.X + (size_t) t * 4 * D;
    float c[8];
    if (TID < 64) {
        if (a.part) {                // up to 80 x 25 partial sums
            const float * p = a.part + (size_t) t * a.ngrp * 25;
            const int n = a.ngrp * 25;
            float v[32];
            UNROLL(32) for (int k = 0; k < 32; k++) { const int i = k * 64 + TID; v[k] = p[i < n ? i : 0]; }
            UNROLL(32) for (int k = 0; k < 32; k++) { const int i = k * 64 + TID; PP[i] = i < n ? v[k] : 0.0f; }
        }
    } else {
        float x[8][4], q = 0;
        UNROLL(8) for (int k = 0; k < 8; k++) {
            const int d = l + k * HCF_LANES, e = d < D ? d : l;
            x[k][0] = X[e];
            if (a.pre) { x[k][1] = X[D + e]; x[k][2] = X[2 * D + e]; x[k][3] = X[3 * D + e]; }
        }
        UNROLL(8) for (int k = 0; k < 8; k++) {
            c[k] = a.pre ? x[k][0] * w[0] + x[k][1] * w[1] + x[k][2] * w[2] + x[k][3] * w[3] : x[k][0];
            if (l + k * HCF_LANES < D) q = fma_(c[k], c[k], q);
        }
        Q[l] = q;
    }
    BARRIER();
    if (TID < 64) {
        if (a.part && TID < 25) {
            float v = 0;
            for (int g = 0; g < 80; g += 16) {
                float q[16];
                UNROLL(16) for (int k = 0; k < 16; k++) q[k] = PP[(g + k) * 25 + TID];
                UNROLL(16) for (int k = 0; k < 16; k++) v += q[k];
            }
            M[TID] = v;
        }
    } else if (l < 32) {
        float q[20], v = 0;
        UNROLL(20) for (int k = 0; k < 20; k++) q[k] = Q[l * 20 + k];
        UNROLL(20) for (int k = 0; k < 20; k++) v += q[k];
        Q2[l] = v;
    }
    BARRIER();
    if (TID < 64) {
        if (!a.part) return;
        const float inv = 1.0f / SQRTF(M[24] / (float) (4 * D) + a.rms_eps);
        float m[24], C[16];          // C[dst + 4 src]
        UNROLL(8) for (int i = 0; i < 8; i++) {
            const float s = 1.0f / (1.0f + EXPF(-(M[i] * inv * a.scale[i >> 2] + a.base[i])));
            m[i] = i < 4 ? s + a.hc_eps : 2.0f * s;
        }
        UNROLL(4) for (int s = 0; s < 4; s++) {
            float mx = -3.0e38f, sum = 0;
            UNROLL(4) for (int o = 0; o < 4; o++) { const int i = o + 4 * s; C[i] = M[8 + i] * inv * a.scale[2] + a.base[8 + i]; mx = fmax_(mx, C[i]); }
            UNROLL(4) for (int o = 0; o < 4; o++) { C[o + 4 * s] = EXPF(C[o + 4 * s] - mx); sum += C[o + 4 * s]; }
            const float r = RCPF(sum);
            UNROLL(4) for (int o = 0; o < 4; o++) C[o + 4 * s] = C[o + 4 * s] * r + a.hc_eps;
        }
        for (int it = 0; it < a.iters; it++) {
            if (it) {
                UNROLL(4) for (int s = 0; s < 4; s++) {
                    const float r = RCPF(C[4 * s] + C[4 * s + 1] + C[4 * s + 2] + C[4 * s + 3] + a.hc_eps);
                    UNROLL(4) for (int o = 0; o < 4; o++) C[o + 4 * s] *= r;
                }
            }
            UNROLL(4) for (int o = 0; o < 4; o++) {
                const float r = RCPF(C[o] + C[o + 4] + C[o + 8] + C[o + 12] + a.hc_eps);
                UNROLL(4) for (int s = 0; s < 4; s++) C[o + 4 * s] *= r;
            }
        }
        if (TID == 0) {
            UNROLL(16) for (int i = 0; i < 16; i++) m[8 + i] = C[i];
            UNROLL(24) for (int i = 0; i < 24; i++) a.mix[(size_t) t * KIRA_MIX + i] = m[i];
        }
        return;
    }
    float r[32], q = 0;
    UNROLL(32) for (int i = 0; i < 32; i++) r[i] = Q2[i];
    UNROLL(32) for (int i = 0; i < 32; i++) q += r[i];
    const float inv = 1.0f / SQRTF(q / (float) D + a.rms_eps);
    float nv[8];
    UNROLL(8) for (int k = 0; k < 8; k++) { const int d = l + k * HCF_LANES; nv[k] = a.norm[d < D ? d : l]; }
    UNROLL(8) for (int k = 0; k < 8; k++) {
        const int d = l + k * HCF_LANES;
        if (d >= D) continue;
        const float v = c[k] * inv * nv[k];
        a.cur[(size_t) t * D + d] = v;
        if (a.cur_host) a.cur_host[(size_t) t * D + d] = v;
    }
}

KERNEL(1024) void k_engram(EngramArgs a) {   // 1024 lanes, group = token
    SHARED float L[1024];
    SHARED float R[12];
    const int t = GID, D = a.D, n = (D + 1023) / 1024;
    float * X = a.X + (size_t) t * 4 * D;
    const float * K = a.kv + (size_t) t * 5 * D;
    float sum[12];
    UNROLL(4) for (int h = 0; h < 4; h++) {
        float xx = 0, kk = 0, xk = 0;
        for (int b = 0; b < n; b += 5) {
            float x[5], k[5], g[5];
            UNROLL(5) for (int i = 0; i < 5; i++) {
                const int d = TID + (b + i) * 1024, e = h * D + (d < D ? d : 0);
                x[i] = X[e]; k[i] = K[e]; g[i] = a.gate[e];
            }
            UNROLL(5) for (int i = 0; i < 5; i++) if (TID + (b + i) * 1024 < D) {
                xx = fma_(x[i], x[i], xx);
                kk = fma_(k[i], k[i], kk);
                xk = fma_(x[i] * k[i], g[i], xk);
            }
        }
        sum[3 * h] = xx; sum[3 * h + 1] = kk; sum[3 * h + 2] = xk;
    }
    UNROLL(12) for (int i = 0; i < 12; i++) {   // one after the other through the same LDS array
        L[TID] = sum[i];
        BARRIER();
        if (TID < 64) {
            float q[16], v = 0;
            UNROLL(16) for (int k = 0; k < 16; k++) q[k] = L[TID + 64 * k];
            UNROLL(16) for (int k = 0; k < 16; k++) v += q[k];
            L[TID] = v;
        }
        BARRIER();
        if (TID == 0) {
            float v = 0;
            for (int k = 0; k < 64; k += 16) {
                float q[16];
                UNROLL(16) for (int z = 0; z < 16; z++) q[z] = L[k + z];
                UNROLL(16) for (int z = 0; z < 16; z++) v += q[z];
            }
            R[i] = v;
        }
        BARRIER();
    }
    UNROLL(4) for (int h = 0; h < 4; h++) {
        const float rx = SQRTF(R[3 * h] / (float) D + a.rms_eps), rk = SQRTF(R[3 * h + 1] / (float) D + a.rms_eps);
        const float dot = R[3 * h + 2] / (rx * rk) / SQRTF((float) D);
        const float mag = SQRTF(fmax_(dot < 0 ? -dot : dot, 1e-6f));
        const float g = 1.0f / (1.0f + EXPF(dot < 0 ? mag : -mag));
        for (int b = 0; b < n; b += 5) {
            float x[5], v[5];
            UNROLL(5) for (int i = 0; i < 5; i++) { const int d = TID + (b + i) * 1024, e = d < D ? d : 0; x[i] = X[h * D + e]; v[i] = K[4 * D + e]; }
            UNROLL(5) for (int i = 0; i < 5; i++) { const int d = TID + (b + i) * 1024; if (d < D) X[h * D + d] = fma_(v[i], g, x[i]); }
        }
    }
}

// ------------------------------------------------------------------------------------------------- attention inputs
// sum of one value per lane over up to 512 lanes: 32 lanes add 16 values each, then everybody adds the 32 sums
DEV float sum512(float * S, float * S2, float v, int tid, int n) {
    S[tid] = v;
    BARRIER();
    if (tid < 32) {
        float q[16], s = 0;
        UNROLL(16) for (int k = 0; k < 16; k++) { const int i = tid * 16 + k; q[k] = S[i < n ? i : 0]; }
        UNROLL(16) for (int k = 0; k < 16; k++) s += tid * 16 + k < n ? q[k] : 0.0f;
        S2[tid] = s;
    }
    BARRIER();
    float q[32], s = 0;
    UNROLL(32) for (int k = 0; k < 32; k++) q[k] = S2[k];
    UNROLL(32) for (int k = 0; k < 32; k++) s += q[k];
    return s;
}

KERNEL(256) void k_prep(PrepArgs a) {   // 256 lanes, group = token; n_qr <= 1280, n_kv <= 512
    SHARED float S[256];
    SHARED float S2[32];
    float * qr = a.qr + (size_t) GID * a.qr_stride;
    const float * kv = a.kv + (size_t) GID * a.kv_stride;
    const int np = a.n_kv / 2, ip = TID < np ? TID : 0;
    float q[5], w[5], s = 0;
    UNROLL(5) for (int k = 0; k < 5; k++) { const int i = TID + 256 * k, e = i < a.n_qr ? i : 0; q[k] = qr[e]; w[k] = a.qr_norm[e]; }
    float x = kv[2 * ip] , y = kv[2 * ip + 1];
    const float wx = a.kv_norm[2 * ip], wy = a.kv_norm[2 * ip + 1];
    UNROLL(5) for (int k = 0; k < 5; k++) if (TID + 256 * k < a.n_qr) s = fma_(q[k], q[k], s);
    s = sum512(S, S2, s, TID, 256);
    BARRIER();
    float u = sum512(S, S2, TID < np ? x * x + y * y : 0.0f, TID, 256);
    s = 1.0f / SQRTF(s / (float) a.n_qr + a.rms_eps);
    u = 1.0f / SQRTF(u / (float) a.n_kv + a.rms_eps);
    UNROLL(5) for (int k = 0; k < 5; k++) { const int i = TID + 256 * k; if (i < a.n_qr) qr[i] = q[k] * s * w[k]; }
    if (TID >= np) return;
    x *= u * wx;
    y *= u * wy;
    const int r = TID - (np - 32);
    if (r >= 0) {
        const float * rope = a.rope + (size_t) GID * 64;
        const float co = rope[2 * r], si = rope[2 * r + 1], z = x * co - y * si;
        y = x * si + y * co;
        x = z;
    }
    ((uk *) (a.ring + (size_t) ((a.pos0 + GID) % a.ring_n) * a.n_kv))[TID] = (uk) f2h(x) | (uk) f2h(y) << 16;
}

KERNEL(512) void k_comp1(CompressArgs a) {   // lanes = dimensions; group = new compressed row: normed latent without rotation
    SHARED float S[512];
    SHARED float S2[32];
    const int row = a.row0 + GID, n = a.n_kv;
    float v;
    if (a.ratio == 1) v = a.skv[(size_t) (row % a.state_n) * n + TID];
    else {
        const size_t p0 = (size_t) ((2 * row) % a.state_n) * n + TID, p1 = (size_t) ((2 * row + 1) % a.state_n) * n + TID;
        const float v0 = a.skv[p0], v1 = a.skv[p1], g0 = a.sgate[p0], g1 = a.sgate[p1];
        const float g = 1.0f / (1.0f + EXPF(g1 - g0));       // softmax over the two positions
        v = v0 * g + v1 * (1.0f - g);
    }
    const float q = sum512(S, S2, v * v, TID, n);
    a.latent[(size_t) GID * n + TID] = v / SQRTF(q / (float) n + a.rms_eps) * a.norm[TID];
}
KERNEL(512) void k_comp2(CompressArgs a) {   // lanes = pairs of dimensions: rotation of latent and index key, stored as fp16
    SHARED float S[512];
    SHARED float S2[32];
    const int row = a.row0 + GID, n = a.n_kv, np = (n + a.n_ik) / 2, i = TID < np ? TID : 0;
    const bool k = i >= n / 2;                               // index key part
    const int len = (k ? a.n_ik : n) / 2, j = k ? i - n / 2 : i, r = j - (len - 32);
    const float * src = k ? a.ikey + (size_t) GID * a.n_ik : a.latent + (size_t) GID * n;
    float x = src[2 * j], y = src[2 * j + 1];
    const float q = sum512(S, S2, k && TID < np ? x * x + y * y : 0.0f, TID, 512);
    if (TID >= np) return;
    if (k) {
        const float inv = 1.0f / SQRTF(q / (float) a.n_ik + a.rms_eps);
        x *= inv * a.ik_norm[2 * j];
        y *= inv * a.ik_norm[2 * j + 1];
    }
    if (r >= 0) {                                            // both parts carry the rotation on their last 64 dimensions
        const float * rope = a.rope + (size_t) GID * 64;
        const float co = rope[2 * r], si = rope[2 * r + 1], z = x * co - y * si;
        y = x * si + y * co;
        x = z;
    }
    ((uk *) (a.comp + (size_t) row * (n + a.n_ik)))[TID] = (uk) f2h(x) | (uk) f2h(y) << 16;
}

// ------------------------------------------------------------------------------------------------- sparse selection
KERNEL(64) void k_score(ScoreArgs a) {   // 64 lanes = 64 rows; group = (token, row range)
    const int ng = (a.n_rows + 63) / 64, t = GID / ng, i = GID % ng * 64 + TID;
    if (i >= a.n_rows) return;
    const int vis = (a.pos0 + t + 1) / a.ratio;
    int row = i;
    if (a.cand) {
        const int * c = a.cand + (size_t) t * (1 + a.cand_max);
        row = i / a.cand_bs < c[0] ? c[1 + i / a.cand_bs] * a.cand_bs + i % a.cand_bs : 0x7fffffff;
    }
    float * out = a.score + (size_t) t * a.n_rows + i;
    if (row >= vis) { *out = -INFINITY_; return; }
    const uk * k = (const uk *) (a.comp + (size_t) row * a.stride + a.key_off);
    uk key[64];                                              // 128 dimensions
    UNROLL(16) for (int c = 0; c < 16; c++) { const v4u v = ld4(k + 4 * c); key[4 * c] = v[0]; key[4 * c + 1] = v[1]; key[4 * c + 2] = v[2]; key[4 * c + 3] = v[3]; }
    CP(float) q = TO_CP(float, a.iq + (size_t) t * a.iq_stride);
    CP(float) w = TO_CP(float, a.iw + (size_t) t * a.iw_stride);
    float s = 0;
    for (int h = 0; h < a.n_ih; h++, q += 128) {
        float d = 0;
        UNROLL(64) for (int j = 0; j < 64; j++) { d = fma_(h2f((hk) key[j]), q[2 * j], d); d = fma_(h2f((hk) (key[j] >> 16)), q[2 * j + 1], d); }
        s = fma_(fmax_(d, 0.0f), w[h], s);
    }
    *out = s;
}

DEV uk order_key(float f) { const uk u = as_u(f); return u & 0x80000000u ? ~u : u | 0x80000000u; }

constexpr int TK_L = 1024;           // lanes per group
constexpr int TK_C = 8;              // keys per lane and step
KERNEL(1024) void k_topk(TopkArgs a) {   // group = token: exact selection by a radix search over the score bits
    SHARED uk H[2048];
    SHARED uk G[64];
    SHARED uk V[4];                 // [0] prefix, [1] still wanted, [2] output count, [3] ties taken
    const int t = GID;
    const int vis = (a.pos0 + t + 1) / a.ratio;
    int * out = a.out + (size_t) t * (1 + a.k);
    int n = a.bs > 1 ? (vis + a.bs - 1) / a.bs : a.n_rows;          // candidates
    const int newest = a.bs > 1 && vis > 0 ? (vis - 1) / a.bs : -1;
    const int * cand = a.cand ? a.cand + (size_t) t * (1 + a.cand_max) : nullptr;
    if (cand) n = min_(n, cand[0] * a.cand_bs);
    else if (a.bs <= 1) n = min_(n, vis);
    const float * sc = a.score + (size_t) t * a.n_rows;
    if (n <= a.k && !cand) {        // everything visible is selected
        for (int i = TID; i < n; i += TK_L) out[1 + i] = i;
        if (TID == 0) out[0] = n;
        return;
    }
    const uk low = order_key(-INFINITY_);
    // keys of candidates i, i+L, ..: K[0..TK_C-1]; out of range = masked
#define KEYS(i, K) uk K[TK_C]; \
    if (a.bs > 1) { \
        UNROLL(8) for (int c_ = 0; c_ < TK_C; c_++) { \
            const int b_ = (i) + c_ * TK_L; float v_[8], m_ = -INFINITY_; \
            UNROLL(8) for (int z_ = 0; z_ < 8; z_++) { const int r_ = b_ * a.bs + z_; v_[z_] = sc[z_ < a.bs && r_ < vis ? r_ : 0]; } \
            UNROLL(8) for (int z_ = 0; z_ < 8; z_++) if (z_ < a.bs && b_ * a.bs + z_ < vis) m_ = fmax_(m_, v_[z_]); \
            K[c_] = b_ == newest ? 0xffffffffu : b_ < n ? order_key(m_) : low; \
        } \
    } else { \
        float v_[TK_C]; \
        UNROLL(8) for (int c_ = 0; c_ < TK_C; c_++) { const int b_ = (i) + c_ * TK_L; v_[c_] = sc[b_ < n ? b_ : 0]; } \
        UNROLL(8) for (int c_ = 0; c_ < TK_C; c_++) K[c_] = (i) + c_ * TK_L < n ? order_key(v_[c_]) : low; \
    }
    H[TID] = 0; H[TID + 1024] = 0;
    if (TID == 0) { V[0] = 0; V[1] = (uk) a.k; V[2] = 0; V[3] = 0; }
    BARRIER();
    for (int pass = 0; pass < 3; pass++) {
        const int sh = pass == 0 ? 21 : pass == 1 ? 10 : 0, bits = pass == 2 ? 10 : 11;
        const uk pre = V[0];
        for (int i = TID; i < n; i += TK_L * TK_C) {
            KEYS(i, K)
            UNROLL(8) for (int c = 0; c < TK_C; c++)
                if (K[c] > low && (pass == 0 || (K[c] >> (sh + bits)) == pre)) ATOMIC_INC(&H[(K[c] >> sh) & ((1u << bits) - 1)]);
        }
        BARRIER();
        if (TID < 64) {
            uk s = 0;
            for (int i = 0; i < 32; i += 16) {
                uk q[16];
                UNROLL(16) for (int k = 0; k < 16; k++) q[k] = H[TID * 32 + i + k];
                UNROLL(16) for (int k = 0; k < 16; k++) s += q[k];
            }
            G[TID] = s;
        }
        BARRIER();
        if (TID == 0) {             // largest digit whose tail holds the wanted count
            uk want = V[1];
            int g = 63;
            while (g > 0 && G[g] < want) want -= G[g--];
            int d = g * 32 + 31;
            while (d > 0 && H[d] < want) want -= H[d--];
            V[0] = pass == 0 ? (uk) d : V[0] << bits | (uk) d;
            V[1] = want;            // how many of the keys equal to the final prefix are taken
        }
        BARRIER();
        H[TID] = 0; H[TID + 1024] = 0;
        BARRIER();
    }
    const uk T = V[0], ties = V[1];
    for (int i = TID; i < n; i += TK_L * TK_C) {
        KEYS(i, K)
        UNROLL(8) for (int c = 0; c < TK_C; c++) {
            if (K[c] <= low || K[c] < T) continue;           // masked or too small
            if (K[c] == T && ATOMIC_INC(&V[3]) >= ties) continue;
            const int o = (int) ATOMIC_INC(&V[2]);
            int id = i + c * TK_L;
            if (cand) id = cand[1 + id / a.cand_bs] * a.cand_bs + id % a.cand_bs;
            if (o < a.k) out[1 + o] = id;
        }
    }
    BARRIER();
    if (TID == 0) out[0] = min_((int) V[2], a.k);
#undef KEYS
}

// ------------------------------------------------------------------------------------------------- attention
constexpr int ATT_H = 4;            // heads per group; fewer are slower, because every group reads all keys
// p is stored [tok][group of 4 heads][key][4]; key = position in the window, then a.win + position in the selection

KERNEL(1024) void k_attn_p(AttnArgs a) {  // lanes = keys (window, then selected rows); group = (token, four heads)
    SHARED float E[ATT_H][1024];
    SHARED float R[ATT_H][64];
    SHARED float M[ATT_H];
    const int nhg = a.n_head / ATT_H, t = GID / nhg, h0 = GID % nhg * ATT_H, k = TID, nk = (a.kmax + 63) & ~63;
    const int pos = a.pos0 + t;
    const int * sel = a.sel ? a.sel + (size_t) t * a.sel_stride : nullptr;
    const uk * row = (const uk *) a.ring;           // any readable address for masked lanes
    bool on = false;
    if (k < a.win) {
        const int p = pos - k;
        if (p >= 0) { on = true; row = (const uk *) (a.ring + (size_t) (p % a.ring_n) * a.n_kv); }
    } else if (sel && k - a.win < sel[0]) {
        on = true;
        row = (const uk *) (a.comp + (size_t) sel[1 + k - a.win] * a.stride);
    }
    float d[ATT_H];
    UNROLL(4) for (int h = 0; h < ATT_H; h++) d[h] = 0;
    const float * q0 = a.q + ((size_t) t * a.n_head + h0) * a.n_kv;
    for (int c = 0; c < a.n_kv / 64; c++) {
        uk key[32];
        UNROLL(8) for (int i = 0; i < 8; i++) {
            const v4u v = ld4(row + 32 * c + 4 * i);
            key[4 * i] = v[0]; key[4 * i + 1] = v[1]; key[4 * i + 2] = v[2]; key[4 * i + 3] = v[3];
        }
        ROW(64) q[ATT_H];
        HEADS_WORDS(h, j) {
            if (!j) q[h] = TO_ROW(64, q0 + h * a.n_kv + 64 * c);
            d[h] = fma_(h2f((hk) key[j]), q[h][2 * j], d[h]);
            d[h] = fma_(h2f((hk) (key[j] >> 16)), q[h][2 * j + 1], d[h]);
        }
    }
    const float ks = 1.0f / SQRTF((float) a.n_kv);
    UNROLL(4) for (int h = 0; h < ATT_H; h++) { d[h] = on ? d[h] * ks : -INFINITY_; E[h][k] = d[h]; }
    BARRIER();
#define PER_WAVE(h, v) float v[16]; UNROLL(16) for (int i = 0; i < 16; i++) v[i] = E[h][k + 64 * i < nk ? k + 64 * i : k]
#define ALL64(h, v, BODY) for (int b = 0; b < 64; b += 16) { float v[16]; UNROLL(16) for (int i = 0; i < 16; i++) v[i] = R[h][b + i]; UNROLL(16) for (int i = 0; i < 16; i++) BODY; }
    if (k < 64) UNROLL(4) for (int h = 0; h < ATT_H; h++) {
        PER_WAVE(h, v);
        float m = -INFINITY_;
        UNROLL(16) for (int i = 0; i < 16; i++) m = fmax_(m, v[i]);
        R[h][k] = m;
    }
    BARRIER();
    if (k < ATT_H) {
        float m = a.sinks[h0 + k];
        ALL64(k, v, m = fmax_(m, v[i]))
        M[k] = m;
    }
    BARRIER();
    UNROLL(4) for (int h = 0; h < ATT_H; h++) { d[h] = on ? EXPF(d[h] - M[h]) : 0.0f; E[h][k] = d[h]; }
    BARRIER();
    if (k < 64) UNROLL(4) for (int h = 0; h < ATT_H; h++) {
        PER_WAVE(h, v);
        float s = 0;
        UNROLL(16) for (int i = 0; i < 16; i++) s += k + 64 * i < nk ? v[i] : 0.0f;
        R[h][k] = s;
    }
    BARRIER();
    if (k < ATT_H) {
        float s = EXPF(a.sinks[h0 + k] - M[k]);
        ALL64(k, v, s += v[i])
        E[k][0] = 1.0f / s;
    }
    BARRIER();
    if (k < a.kmax) {
        float * o = a.p + (((size_t) t * nhg + h0 / ATT_H) * a.kmax + k) * ATT_H;
        UNROLL(4) for (int h = 0; h < ATT_H; h++) o[h] = d[h] * E[h][0];
    }
#undef PER_WAVE
#undef ALL64
}

constexpr int ATV_W = 4;            // waves that share the keys
KERNEL(256) void k_attn_v(AttnArgs a) {   // lanes = pairs of dimensions; group = (token, four heads, 128 dimensions)
    SHARED float L[ATV_W][64][8];
    const int nhg = a.n_head / ATT_H, nd = a.n_kv / 128, lane = TID & 63, wv = WAVE();
    const int t = GID / (nhg * nd), hg = GID / nd % nhg, c = GID % nd;
    const int pos = a.pos0 + t, pr = pos % a.ring_n;
    const int nw = pos + 1 < a.win ? pos + 1 : a.win;
    CP(float) p = TO_CP(float, a.p + ((size_t) t * nhg + hg) * a.kmax * ATT_H);
    const uk lo = (uk) (256 * c + 4 * lane);                 // byte offset inside a row; 32-bit offsets keep the addressing cheap
    float s[8];
    UNROLL(8) for (int i = 0; i < 8; i++) s[i] = 0;
    // K keys at once: all loads first; IDX(k) = row number, G(k) = index into p, LAST = first key not to use
#define KEYS16(BASE, BYTES, IDX, G, LAST) { \
        uk v[16]; \
        UNROLL(16) for (int i = 0; i < 16; i++) { const int k = b + i < (LAST) ? b + i : b; v[i] = *(const uk *) ((const char *) (BASE) + (size_t) ((uk) (IDX) * (uk) (BYTES) + lo)); } \
        CP(float) w_ = p + (G) * ATT_H; \
        UNROLL(16) for (int i = 0; i < 16; i++) { \
            const float v0 = h2f((hk) v[i]), v1 = h2f((hk) (v[i] >> 16)); \
            UNROLL(4) for (int h = 0; h < ATT_H; h++) { const float w = b + i < (LAST) ? w_[i * ATT_H + h] : 0.0f; s[2 * h] = fma_(v0, w, s[2 * h]); s[2 * h + 1] = fma_(v1, w, s[2 * h + 1]); } \
        } }
    {
        const int k0 = nw * wv / ATV_W, k1 = nw * (wv + 1) / ATV_W;
        int b = k0;
        for (; b + 16 <= k1; b += 16) KEYS16(a.ring, a.n_kv * 2, (pr - k < 0 ? pr - k + a.ring_n : pr - k), b, 0x7fffffff)
        if (b < k1) KEYS16(a.ring, a.n_kv * 2, (pr - k < 0 ? pr - k + a.ring_n : pr - k), b, k1)
    }
    if (a.sel) {
        CP(int) sel = TO_CP(int, a.sel + (size_t) t * a.sel_stride);
        const int ns = sel[0], k0 = ns * wv / ATV_W, k1 = ns * (wv + 1) / ATV_W;
        int b = k0;
        for (; b + 16 <= k1; b += 16) KEYS16(a.comp, a.stride * 2, sel[1 + k], a.win + b, 0x7fffffff)
        if (b < k1) KEYS16(a.comp, a.stride * 2, sel[1 + k], a.win + b, k1)
    }
#undef KEYS16
    UNROLL(8) for (int i = 0; i < 8; i++) L[wv][lane][i] = s[i];
    BARRIER();
    if (TID >= 64) return;
    UNROLL(8) for (int i = 0; i < 8; i++) { s[i] = 0; UNROLL(4) for (int w = 0; w < ATV_W; w++) s[i] += L[w][lane][i]; }
    if (c == nd - 1 && lane >= 32) {   // undo the rotation of the last 64 dimensions
        const float co = a.rope[(size_t) t * 64 + 2 * (lane - 32)], si = a.rope[(size_t) t * 64 + 2 * (lane - 32) + 1];
        UNROLL(4) for (int h = 0; h < ATT_H; h++) { const float x = s[2 * h], y = s[2 * h + 1]; s[2 * h] = x * co + y * si; s[2 * h + 1] = y * co - x * si; }
    }
    float * o = a.out + ((size_t) t * a.n_head + hg * ATT_H) * a.n_kv + 128 * c + 2 * lane;
    UNROLL(4) for (int h = 0; h < ATT_H; h++) { o[h * a.n_kv] = s[2 * h]; o[h * a.n_kv + 1] = s[2 * h + 1]; }
}

// ------------------------------------------------------------------------------------------------- many tokens
template <int TY, bool IL> KERNEL(64) void k_deq(DeqArgs a) {   // 64 lanes = rows; group = one block of one panel
    SHARED uk L[Tab<TY>::words];
    tab_init<TY>(L, TID, 64);
    SinkF16 s;
    s.init();
    s.out = a.out + (size_t) GID * 16 * UNP;
    s.row = TID;
    s.rest = TY == VT_F32 && a.rest;
    const bool second = a.one && GID >= a.one;
    const int g = second ? GID - a.one : GID, p = g / a.nb, b = g % a.nb;
    const u8k * w = a.w + (second ? a.next : 0) + (a.ppp ? (size_t) (p / a.ppp) * a.part_bytes + (size_t) (p % a.ppp * a.nb + b) * pk_block(TY) : (size_t) g * pk_block(TY));
    Dec<TY, IL>::run(w, TID, L, s);
}

DEV uk pair(float a, float b) {   // two fp16; what does not fit becomes the largest value
    return (uk) f2h(fmax_(fmin_(a, 65504.0f), -65504.0f)) | (uk) f2h(fmax_(fmin_(b, 65504.0f), -65504.0f)) << 16;
}
KERNEL(64) void k_gather(GatherArgs a) {   // 64 lanes = tokens; group = (64 tokens, KIRA_GATHER_CC times 16 columns)
    const int n = (a.cc + KIRA_GATHER_CC - 1) / KIRA_GATHER_CC, tg = GID / n, c0 = GID % n * KIRA_GATHER_CC;
    const int slot = tg * 64 + TID, sl = slot < a.n_tok ? slot : a.n_tok - 1;
    const size_t at = (size_t) (a.tok ? a.tok[sl] : sl) * a.x_stride + 16 * c0;
    uk * o = a.out + ((size_t) tg * a.cc + c0) * 512 + 4 * TID;
    UNROLL(4) for (int c = 0; c < KIRA_GATHER_CC; c++) if (c0 + c < a.cc) {
        v4u v[4], u[4], h[2];
        UNROLL(4) for (int i = 0; i < 4; i++) v[i] = ld4(a.x + at + 16 * c + 4 * i);
        if (a.u) {
            UNROLL(4) for (int i = 0; i < 4; i++) u[i] = ld4(a.u + at + 16 * c + 4 * i);
            UNROLL(4) for (int i = 0; i < 4; i++) UNROLL(4) for (int k = 0; k < 4; k++) v[i][k] = as_u(swiglu_(as_f(v[i][k]), as_f(u[i][k]), a.lim));
        }
        UNROLL(8) for (int i = 0; i < 8; i++) h[i >> 2][i & 3] = pair(as_f(v[i >> 1][2 * (i & 1)]), as_f(v[i >> 1][2 * (i & 1) + 1]));
        st4(o + 512 * c, h[0]);
        st4(o + 512 * c + 256, h[1]);
    }
}

// 64 lanes = tokens; group = (64 * TG tokens, 16 rows of a panel); CB pieces of 16 columns are loaded ahead
template <int TG, int CB> KERNEL(64) void k_gemm(GemmArgs a) {
    constexpr int R = KIRA_GEMM_ROWS;
    const int last = (a.n_tok - 1) / 64, ng = a.panels * (64 / R), one = ng * (last / TG + 1);
    const bool second = GID >= one;
    const int gid = second ? GID - one : GID, tg = gid / ng, g = gid % ng, panel = g / (64 / R), r0 = g % (64 / R) * R;
    const uk * w = (second ? a.w2 : a.w) + (size_t) panel * a.cc * UNP;
    const int c1 = a.grp_panels ? (a.panel0 + panel) / a.grp_panels * a.grp_cc : 0;
    const uk * x[TG];
    float acc[TG][R];
    UNROLL(4) for (int t = 0; t < TG; t++) {
        const int b = tg * TG + t;
        x[t] = a.x + ((size_t) (b < last ? b : last) * a.x_cc + c1) * 512 + 4 * TID;
        UNROLL(16) for (int r = 0; r < R; r++) acc[t][r] = 0;
    }
    for (int c = 0; c < a.cc; c += CB) {
        Wide v[CB][2], s[CB];
        uk z[CB][TG][8];
        UNROLL(2) for (int b = 0; b < CB; b++) {
            const uk * q = w + (size_t) (c + b) * UNP;
            v[b][0] = Wide(q + 8 * r0, 64);
            v[b][1] = Wide(q + 8 * r0 + 64, 64);
            s[b] = Wide(q + 512 + r0, R);
            UNROLL(4) for (int t = 0; t < TG; t++) UNROLL(2) for (int i = 0; i < 2; i++) {
                const v4u u = ld4(x[t] + (size_t) (c + b) * 512 + 256 * i);
                UNROLL(4) for (int k = 0; k < 4; k++) z[b][t][4 * i + k] = u[k];
            }
        }
        UNROLL(2) for (int b = 0; b < CB; b++) UNROLL(16) for (int r = 0; r < R; r++) {
            float m[TG];
            UNROLL(4) for (int t = 0; t < TG; t++) m[t] = 0;
            UNROLL(8) for (int k = 0; k < 8; k++) {
                const auto d = v[b][r >> 3][32 * (r >> 2 & 1) + 16 * (k >> 2) + 4 * (r & 3) + (k & 3)];
                UNROLL(4) for (int t = 0; t < TG; t++) m[t] = DOT2(d, z[b][t][k], m[t]);
            }
            const float f = as_f(s[b][r]);
            UNROLL(4) for (int t = 0; t < TG; t++) acc[t][r] = fma_(m[t], f, acc[t][r]);
        }
    }
    const int row0 = (a.panel0 + panel) * 64 + r0;
    UNROLL(4) for (int t = 0; t < TG; t++) {
        const int slot = (tg * TG + t) * 64 + TID;
        if (slot < a.n_tok) {
            const float f = a.tw ? a.tw[slot] * a.scale : a.scale;
            float * y = (second ? a.y2 : a.y) + (size_t) (a.y_slot || !a.tok ? slot : a.tok[slot]) * a.y_stride + row0;
            UNROLL(16) for (int r = 0; r < R; r++) if (row0 + r < a.rows) y[r] = a.add ? y[r] + acc[t][r] * f : acc[t][r] * f;
        }
    }
}

KERNEL(1024) void k_rope(RopeArgs a) {   // rotates the last 64 dimensions of every head; lanes = pairs, group = token
    const float * ro = a.rope + (size_t) GID * 64;
    for (int i = TID; i < a.n_head * 32; i += 1024) {
        const int h = i >> 5, k = i & 31;
        float * q = a.q + (size_t) GID * a.stride + h * a.dim + a.dim - 64 + 2 * k;
        const float co = ro[2 * k], si = ro[2 * k + 1], x = q[0], y = q[1];
        q[0] = x * co - y * si;
        q[1] = x * si + y * co;
    }
}
KERNEL(64) void k_fill(FillArgs a) {   // 64 lanes, 4096 floats per group
    for (size_t i = (size_t) GID * 4096 + TID; i < a.n && i < ((size_t) GID + 1) * 4096; i += 64) a.p[i] = 0;
}
KERNEL(64) void k_add(AddArgs a) {   // 64 lanes, 4096 floats per group
    const size_t base = (size_t) GID * 4096;
    UNROLL(4) for (int b = 0; b < 4; b++) {       // 16 pieces of 4 floats per lane, four at a time
        v4u y[4], u[4], v[4];
        UNROLL(4) for (int i = 0; i < 4; i++) {
            const size_t p = base + 1024 * b + 256 * i + 4 * TID, q = p + 4 <= a.n ? p : 0;
            y[i] = ld4(a.y + q); u[i] = ld4(a.a + q);
            if (a.b) v[i] = ld4(a.b + q);
        }
        UNROLL(4) for (int i = 0; i < 4; i++) {
            const size_t p = base + 1024 * b + 256 * i + 4 * TID;
            if (p + 4 > a.n) continue;
            UNROLL(4) for (int k = 0; k < 4; k++) y[i][k] = as_u(as_f(y[i][k]) + (a.b ? as_f(u[i][k]) + as_f(v[i][k]) : as_f(u[i][k])));
            st4(a.y + p, y[i]);
        }
    }
}
KERNEL(128) void k_rows(RowsArgs a) {   // group = row
    const float * x = a.x + (size_t) (a.from ? a.from[GID] : GID) * a.D;
    float * y = a.y + (size_t) (a.to ? a.to[GID] : GID) * a.D;
    for (int b = 4 * TID; b < a.D; b += 5 * 512) {
        v4u v[5], u[5];
        UNROLL(5) for (int k = 0; k < 5; k++) { const int d = b + 512 * k < a.D ? b + 512 * k : b; v[k] = ld4(x + d); if (a.add) u[k] = ld4(y + d); }
        UNROLL(5) for (int k = 0; k < 5; k++) {
            if (b + 512 * k >= a.D) continue;
            if (a.add) UNROLL(4) for (int i = 0; i < 4; i++) v[k][i] = as_u(as_f(u[k][i]) + as_f(v[k][i]));
            st4(y + b + 512 * k, v[k]);
        }
    }
}
KERNEL(1024) void k_embed(EmbedArgs a) {   // 1024 lanes, group = token
    for (int b = TID; b < a.D; b += 5 * 1024) {
        float v[5];
        UNROLL(5) for (int k = 0; k < 5; k++) { const int d = b + k * 1024; v[k] = a.e[(size_t) GID * a.D + (d < a.D ? d : 0)]; }
        UNROLL(5) for (int k = 0; k < 5; k++) {
            const int d = b + k * 1024;
            if (d < a.D) UNROLL(4) for (int s = 0; s < 4; s++) a.X[((size_t) GID * 4 + s) * a.D + d] = v[k];
        }
    }
}

// ------------------------------------------------------------------------------------------------- pictures
KERNEL(64) void k_vnorm(VNormArgs a) {   // 64 lanes with 4 x 4 numbers each; group = patch
    SHARED float S[64];
    SHARED float S2[32];
    const size_t o = (size_t) GID * a.D;
    const int nj = a.D / 256;
    v4u x[4], w[4];
    float s = 0;
    UNROLL(4) for (int j = 0; j < 4; j++) if (j < nj) {
        const int i = 256 * j + 4 * TID;
        x[j] = ld4(a.x + o + i);
        w[j] = ld4(a.w + i);
        if (a.add) { const v4u u = ld4(a.add + o + i); UNROLL(4) for (int k = 0; k < 4; k++) x[j][k] = as_u(as_f(x[j][k]) + as_f(u[k])); }
        if (a.bias) { const v4u u = ld4(a.bias + i); UNROLL(4) for (int k = 0; k < 4; k++) x[j][k] = as_u(as_f(x[j][k]) + as_f(u[k])); }
        UNROLL(4) for (int k = 0; k < 4; k++) s = fma_(as_f(x[j][k]), as_f(x[j][k]), s);
    }
    s = sum512(S, S2, s, TID, 64);
    s = 1.0f / SQRTF(s / (float) a.D + a.eps);
    UNROLL(4) for (int j = 0; j < 4; j++) if (j < nj) {
        const int i = 256 * j + 4 * TID;
        if (a.add || a.bias) st4(a.x + o + i, x[j]);
        UNROLL(4) for (int k = 0; k < 4; k++) x[j][k] = as_u(as_f(x[j][k]) * s * as_f(w[j][k]));
        st4(a.y + o + i, x[j]);
    }
}
KERNEL(64) void k_vqkv(VQkvArgs a) {   // lanes = (every fourth head, 4 dimensions); group = patch
    const int D = 64 * a.heads, j = TID & 15, t = a.first + GID;
    const float * in = a.qkv + (size_t) GID * 3 * D;
    for (int h = TID >> 4; h < a.heads; h += 4) {
        const size_t row = (size_t) h * a.n + t;
        v4u v = ld4(in + 2 * D + 64 * h + 4 * j), b = ld4(a.bias + 2 * D + 64 * h + 4 * j);
        UNROLL(4) for (int i = 0; i < 4; i++) v[i] = as_u(as_f(v[i]) + as_f(b[i]));
        st4(a.v + row * 64 + 4 * j, v);
        const int p = j & 7;                      // the numbers 4p .. 4p+3 turn together with those 32 further on
        const v4u r0 = ld4(a.rope + (size_t) t * 64 + 8 * p), r1 = ld4(a.rope + (size_t) t * 64 + 8 * p + 4);
        const int s = j < 8 ? 0 : D;
        const float f = j < 8 ? 0.125f : 1.0f;
        const v4u x = ld4(in + s + 64 * h + 4 * p), y = ld4(in + s + 64 * h + 32 + 4 * p);
        const v4u c = ld4(a.bias + s + 64 * h + 4 * p), d = ld4(a.bias + s + 64 * h + 32 + 4 * p);
        float lo[4], hi[4];
        UNROLL(4) for (int i = 0; i < 4; i++) {
            const float co = as_f(i < 2 ? r0[2 * (i & 1)] : r1[2 * (i & 1)]), si = as_f(i < 2 ? r0[2 * (i & 1) + 1] : r1[2 * (i & 1) + 1]);
            const float u = as_f(x[i]) + as_f(c[i]), w = as_f(y[i]) + as_f(d[i]);
            lo[i] = (u * co - w * si) * f;
            hi[i] = (w * co + u * si) * f;
        }
        uk * o = (j < 8 ? a.q : a.k) + row * 32 + 2 * p;
        o[0] = pair(lo[0], lo[1]); o[1] = pair(lo[2], lo[3]);
        o[16] = pair(hi[0], hi[1]); o[17] = pair(hi[2], hi[3]);
    }
}
// Softmax in one pass: the sums are relative to the largest score so far and shrink when a larger one turns up.
KERNEL(64) void k_vattn(VAttnArgs a) {   // 64 lanes = queries; group = (head, 64 queries)
    const int nb = (a.n + 63) / 64, h = GID / nb, slot = GID % nb * 64 + TID, t = slot < a.n ? slot : a.n - 1;
    const size_t base = (size_t) h * a.n;
    uk q[32];
    UNROLL(8) for (int i = 0; i < 8; i++) { const v4u u = ld4(a.q + (base + t) * 32 + 4 * i); UNROLL(4) for (int k = 0; k < 4; k++) q[4 * i + k] = u[k]; }
    float acc[64], sum = 0, most = -1e30f;
    UNROLL(64) for (int d = 0; d < 64; d++) acc[d] = 0;
    for (int j = 0; j < a.n; j += 4) {
        Wide key[4], val[4];
        float s[4], top = -1e30f;
        UNROLL(4) for (int b = 0; b < 4; b++) {
            const size_t e = base + (j + b < a.n ? j + b : a.n - 1);
            key[b] = Wide(a.k + e * 32, 32);
            val[b] = Wide((const uk *) a.v + e * 64, 64);
        }
        UNROLL(4) for (int b = 0; b < 4; b++) {
            float m = 0;
            UNROLL(32) for (int i = 0; i < 32; i++) { const auto d = key[b][i]; m = DOT2(d, q[i], m); }
            s[b] = j + b < a.n ? m : -1e30f;
            top = fmax_(top, s[b]);
        }
        if (top > most) {
            const float f = EXPF(most - top);
            most = top;
            sum *= f;
            UNROLL(64) for (int d = 0; d < 64; d++) acc[d] *= f;
        }
        UNROLL(4) for (int b = 0; b < 4; b++) {
            const float p = j + b < a.n ? EXPF(s[b] - most) : 0.0f;
            sum += p;
            UNROLL(64) for (int d = 0; d < 64; d++) acc[d] = fma_(as_f(val[b][d]), p, acc[d]);
        }
    }
    if (slot >= a.n) return;
    const float f = 1.0f / sum;
    float * y = a.y + (size_t) t * 64 * a.heads + 64 * h;
    UNROLL(16) for (int i = 0; i < 16; i++) {
        v4u u;
        UNROLL(4) for (int k = 0; k < 4; k++) u[k] = as_u(acc[4 * i + k] * f);
        st4(y + 4 * i, u);
    }
}

// ------------------------------------------------------------------------------------------------- dispatch
// F(id, type, interleaved, kernel, args): one line per launchable kernel instance
#define KIRA_FOR_DENSE(M)  M(VT_Q6_K) M(VT_Q8_0) M(VT_BF16) M(VT_F16) M(VT_F32)
#define KIRA_FOR_EXPERT(M) M(VT_IQ2_XXS) M(VT_IQ2_XS) M(VT_IQ2_S) M(VT_IQ3_XXS) M(VT_IQ3_S) M(VT_MXFP4)
