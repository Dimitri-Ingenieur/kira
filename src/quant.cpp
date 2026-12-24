// SPDX-License-Identifier: Apache-2.0
#include "quant.h"
#include "gguf.h"
#include "iq_grids.h"
#include <vector>

Grids::Grids() {
    static const u8 l2[4] = {8, 25, 43, 43}, l3[8] = {4, 12, 20, 28, 36, 44, 52, 62};
    auto two = [&](u16 c) { u64 v = 0; for (int i = 0; i < 8; i++) v |= (u64) l2[(c >> (2 * i)) & 3] << (8 * i); return v; };
    for (int i = 0; i < 256; i++) g2xxs[i] = two(kira_grid2xxs[i]);
    for (int i = 0; i < 512; i++) g2xs[i] = two(kira_grid2xs[i]);
    for (int i = 0; i < 1024; i++) g2s[i] = two(kira_grid2s[i]);
    for (int i = 0; i < 256; i++) { u32 v = 0; for (int j = 0; j < 4; j++) v |= (u32) l3[(kira_grid3xxs[i] >> (3 * j)) & 7] << (8 * j); g3xxs[i] = v; }
    for (int i = 0; i < 512; i++) { u32 v = 0; for (int j = 0; j < 4; j++) v |= (u32) (2 * ((kira_grid3s[i] >> (3 * j)) & 7) + 1) << (8 * j); g3s[i] = v; }
}
const Grids kGrid;

static inline u16 rd16(const u8 * p) { u16 v; memcpy(&v, p, 2); return v; }
static inline u32 rd32(const u8 * p) { u32 v; memcpy(&v, p, 4); return v; }

static inline void put8(float * y, u64 mags, u32 signs, float s) {
    for (int j = 0; j < 8; j++) {
        const float m = s * (float) ((mags >> (8 * j)) & 255);
        y[j] = (signs >> j) & 1 ? -m : m;
    }
}

// payload/tail split of one GGUF block of 256 weights: payload p, scale d
static void deq_iq(int type, const u8 * p, float d, float * y) {
    switch (type) {
        case VT_IQ2_XXS:
            for (int g = 0; g < 8; g++, y += 32) {
                const u32 idx = rd32(p + 8 * g), sg = rd32(p + 8 * g + 4);
                const float s = d * 0.125f * (float) (2 * (sg >> 28) + 1);
                for (int l = 0; l < 4; l++) put8(y + 8 * l, kGrid.g2xxs[(idx >> (8 * l)) & 255], sign8((sg >> (7 * l)) & 127), s);
            }
            break;
        case VT_IQ2_XS:
            for (int g = 0; g < 32; g++, y += 8) {
                const u32 q = rd16(p + 2 * g), sc = (p[64 + g / 4] >> (g & 2 ? 4 : 0)) & 15;
                put8(y, kGrid.g2xs[q & 511], sign8(q >> 9), d * 0.125f * (float) (2 * sc + 1));
            }
            break;
        case VT_IQ2_S:
            for (int g = 0; g < 32; g++, y += 8) {
                const u32 sc = (p[72 + g / 4] >> (g & 2 ? 4 : 0)) & 15, hi = (p[64 + g / 4] >> (2 * (g & 3))) & 3;
                put8(y, kGrid.g2s[p[g] | hi << 8], p[32 + g], d * 0.125f * (float) (2 * sc + 1));
            }
            break;
        case VT_IQ3_XXS:
            for (int g = 0; g < 8; g++, y += 32) {
                const u32 sg = rd32(p + 64 + 4 * g);
                const float s = d * 0.25f * (float) (2 * (sg >> 28) + 1);
                for (int l = 0; l < 4; l++)
                    put8(y + 8 * l, kGrid.g3xxs[p[8 * g + 2 * l]] | (u64) kGrid.g3xxs[p[8 * g + 2 * l + 1]] << 32, sign8((sg >> (7 * l)) & 127), s);
            }
            break;
        case VT_IQ3_S:
            for (int g = 0; g < 32; g++, y += 8) {
                const u32 sc = (p[104 + g / 8] >> (g & 4 ? 4 : 0)) & 15, hi = p[64 + g / 4] >> (2 * (g & 3));
                put8(y, kGrid.g3s[p[2 * g] | (hi & 1) << 8] | (u64) kGrid.g3s[p[2 * g + 1] | (hi & 2) << 7] << 32, p[72 + g],
                     d * (float) (2 * sc + 1));
            }
            break;
    }
}

bool can_dequant(int t) {
    return is_expert_type(t) || is_dense_type(t) || t == VT_Q5_K || t == VT_Q4_K;
}

void dequant_row(int type, const u8 * s, float * y, i64 n) {
    static const float fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, -0.f, -1, -2, -3, -4, -6, -8, -12};
    switch (type) {
        case VT_F32: memcpy(y, s, (size_t) n * 4); return;
        case VT_F16: for (i64 i = 0; i < n; i++) y[i] = f16_to_f32(rd16(s + 2 * i)); return;
        case VT_BF16: for (i64 i = 0; i < n; i++) y[i] = bf16_to_f32(rd16(s + 2 * i)); return;
        case VT_Q8_0:
            for (i64 b = 0; b < n / 32; b++, s += 34) {
                const float d = f16_to_f32(rd16(s));
                for (int i = 0; i < 32; i++) y[32 * b + i] = d * (float) (int8_t) s[2 + i];
            }
            return;
        case VT_MXFP4:
            for (i64 b = 0; b < n / 32; b++, s += 17) {
                const float d = mxfp4_scale(s[0]);
                for (int i = 0; i < 16; i++) { y[32 * b + i] = d * fp4[s[1 + i] & 15]; y[32 * b + 16 + i] = d * fp4[s[1 + i] >> 4]; }
            }
            return;
        case VT_Q6_K:
            for (i64 b = 0; b < n / 256; b++, s += 210) {
                const float d = f16_to_f32(rd16(s + 208));
                for (int i = 0; i < 256; i++) {
                    const int h = i >> 7, k = i & 31, q = (i >> 5) & 3;   // half, position, quarter
                    const u8 lo = s[64 * h + k + 32 * (q & 1)];
                    const int v = ((q & 2 ? lo >> 4 : lo & 15) | ((s[128 + 32 * h + k] >> (2 * q)) & 3) << 4) - 32;
                    y[256 * b + i] = d * (float) (int8_t) s[192 + i / 16] * (float) v;
                }
            }
            return;
        case VT_Q4_K: case VT_Q5_K: {
            const bool five = type == VT_Q5_K;
            for (i64 b = 0; b < n / 256; b++, s += five ? 176 : 144) {
                const float d = f16_to_f32(rd16(s)), dm = f16_to_f32(rd16(s + 2));
                const u8 * sc = s + 4, * qh = s + 16, * qs = five ? s + 48 : s + 16;
                for (int g = 0; g < 8; g++) {
                    const int ls = g < 4 ? sc[g] & 63 : (sc[g + 4] & 15) | (sc[g - 4] >> 6) << 4;
                    const int lm = g < 4 ? sc[g + 4] & 63 : (sc[g + 4] >> 4) | (sc[g] >> 6) << 4;
                    for (int i = 0; i < 32; i++) {
                        const u8 q = qs[32 * (g / 2) + i];
                        int v = g & 1 ? q >> 4 : q & 15;
                        if (five) v |= ((qh[i] >> g) & 1) << 4;
                        y[256 * b + 32 * g + i] = d * (float) ls * (float) v - dm * (float) lm;
                    }
                }
            }
            return;
        }
        default: {
            KIRA_CHECK(is_expert_type(type), "cannot decode tensor type %s", type_name(type));
            const int bs = pk_payload(type) + 2;
            for (i64 b = 0; b < n / 256; b++) deq_iq(type, s + b * bs + 2, f16_to_f32(rd16(s + b * bs)), y + 256 * b);
        }
    }
}

static inline int split_pos(int j) { return 16 * ((j >> 1) & 1) + 2 * (j >> 2) + (j & 1); }   // j = 4*group + quarter

static void pack_payload(int type, const u8 * s, u8 * d) {   // s: GGUF block without its scale
    memset(d, 0, (size_t) pk_payload(type));
    switch (type) {
        case VT_IQ2_XXS:
        case VT_IQ3_XXS: {
            const bool two = type == VT_IQ2_XXS;
            u8 * sg = d + (two ? 32 : 64);
            for (int g = 0; g < 8; g++) {
                if (two) memcpy(d + 4 * g, s + 8 * g, 4); else memcpy(d + 8 * g, s + 8 * g, 8);
                const u32 w = rd32(two ? s + 8 * g + 4 : s + 64 + 4 * g);
                for (int l = 0; l < 4; l++) sg[split_pos(4 * g + l)] = (u8) (((w >> (7 * l)) & 127) | ((w >> (28 + l)) & 1) << 7);
            }
            break;
        }
        case VT_IQ2_XS:
            for (int j = 0; j < 32; j++) {
                const u32 q = rd16(s + 2 * j);
                d[split_pos(j)] = (u8) q;
                d[32 + split_pos(j)] = (u8) (q >> 9 | ((q >> 8) & 1) << 7);
            }
            memcpy(d + 64, s + 64, 8);
            break;
        case VT_IQ2_S:
            for (int j = 0; j < 32; j++) {
                const int i = split_pos(j);
                d[i] = s[j];
                d[32 + i] = s[32 + j];
                d[64 + (i & 7)] |= (u8) (((s[64 + j / 4] >> (2 * (j & 3))) & 3) << (2 * (i >> 3)));
            }
            memcpy(d + 72, s + 72, 8);
            break;
        case VT_IQ3_S:
            memcpy(d, s, 64);
            for (int j = 0; j < 32; j++) d[64 + split_pos(j)] = s[72 + j];
            for (int i = 0; i < 64; i++) d[96 + (i & 7)] |= (u8) (((s[64 + i / 8] >> (i & 7)) & 1) << (i >> 3));
            for (int g = 0; g < 8; g++) d[104 + (g & 3)] |= (u8) (((s[104 + g / 2] >> (4 * (g & 1))) & 15) << (g & 4));
            break;
        default: KIRA_ASSERT(!"payload type");
    }
}

void pack_expert_panel(int type, const u8 * rows, int nb, u8 * dst) {
    const int G = pk_payload(type), T = pk_tail(type);
    if (type == VT_MXFP4) {
        const size_t rb = (size_t) nb * 8 * 17;
        for (int b = 0; b < nb; b++, dst += pk_block(type))
            for (int r = 0; r < 64; r++) {
                const u8 * s = rows + (size_t) r * rb + (size_t) b * 8 * 17;
                for (int k = 0; k < 8; k++) {
                    memcpy(dst + r * G + 16 * k, s + 17 * k + 1, 16);
                    dst[64 * G + r * T + k] = vmax<u8>(s[17 * k], 1);       // zeros may have the exponent 0, of which the kernels would make infinity
                }
            }
        return;
    }
    const size_t rb = (size_t) nb * (size_t) (G + 2);
    for (int b = 0; b < nb; b++, dst += pk_block(type))
        for (int r = 0; r < 64; r++) {
            const u8 * s = rows + (size_t) r * rb + (size_t) b * (size_t) (G + 2);
            pack_payload(type, s + 2, dst + r * G);
            memcpy(dst + 64 * G + r * 2, s, 2);
        }
}

static void unpack_payload(int type, const u8 * d, u8 * s) {
    memset(s, 0, (size_t) pk_payload(type));
    switch (type) {
        case VT_IQ2_XXS:
        case VT_IQ3_XXS: {
            const bool two = type == VT_IQ2_XXS;
            const u8 * sg = d + (two ? 32 : 64);
            for (int g = 0; g < 8; g++) {
                if (two) memcpy(s + 8 * g, d + 4 * g, 4); else memcpy(s + 8 * g, d + 8 * g, 8);
                u32 w = 0;
                for (int l = 0; l < 4; l++) { const u32 b = sg[split_pos(4 * g + l)]; w |= (b & 127) << (7 * l) | (b >> 7) << (28 + l); }
                memcpy(two ? s + 8 * g + 4 : s + 64 + 4 * g, &w, 4);
            }
            break;
        }
        case VT_IQ2_XS:
            for (int j = 0; j < 32; j++) {
                const u32 b = d[32 + split_pos(j)];
                const u16 q = (u16) (d[split_pos(j)] | (b >> 7) << 8 | (b & 127) << 9);
                memcpy(s + 2 * j, &q, 2);
            }
            memcpy(s + 64, d + 64, 8);
            break;
        case VT_IQ2_S:
            for (int j = 0; j < 32; j++) {
                const int i = split_pos(j);
                s[j] = d[i];
                s[32 + j] = d[32 + i];
                s[64 + j / 4] |= (u8) (((d[64 + (i & 7)] >> (2 * (i >> 3))) & 3) << (2 * (j & 3)));
            }
            memcpy(s + 72, d + 72, 8);
            break;
        case VT_IQ3_S:
            memcpy(s, d, 64);
            for (int j = 0; j < 32; j++) s[72 + j] = d[64 + split_pos(j)];
            for (int i = 0; i < 64; i++) s[64 + i / 8] |= (u8) (((d[96 + (i & 7)] >> (i >> 3)) & 1) << (i & 7));
            for (int g = 0; g < 8; g++) s[104 + g / 2] |= (u8) (((d[104 + (g & 3)] >> (g & 4)) & 15) << (4 * (g & 1)));
            break;
        default: KIRA_ASSERT(!"payload type");
    }
}
void unpack_expert_panel(int type, const u8 * p, int nb, u8 * rows) {
    const int G = pk_payload(type), T = pk_tail(type);
    const size_t rb = type == VT_MXFP4 ? (size_t) nb * 8 * 17 : (size_t) nb * (size_t) (G + 2);
    for (int b = 0; b < nb; b++, p += pk_block(type))
        for (int r = 0; r < 64; r++) {
            u8 * d = rows + (size_t) r * rb + (size_t) b * (rb / (size_t) nb);
            if (type == VT_MXFP4) for (int k = 0; k < 8; k++) { d[17 * k] = p[64 * G + r * T + k]; memcpy(d + 17 * k + 1, p + r * G + 16 * k, 16); }
            else { memcpy(d, p + 64 * G + r * 2, 2); unpack_payload(type, p + r * G, d + 2); }
        }
}

int dense_target(int t) { return is_dense_type(t) ? t : VT_BF16; }
size_t packed_dense_bytes(int to, i64 rows, i64 cols) { return (size_t) ((rows + 63) / 64) * (size_t) (cols / 256) * (size_t) pk_block(to); }

void pack_dense(int from, int to, const u8 * src, i64 rows, i64 cols, u8 * dst) {
    KIRA_ASSERT(cols % 256 == 0 && (from == to || (to == VT_BF16 && can_dequant(from))));
    const int nb = (int) (cols / 256), G = pk_payload(to), T = pk_tail(to), B = pk_block(to);
    const size_t rb = (size_t) (cols / type_block(from)) * (size_t) type_bytes(from);
    memset(dst, 0, packed_dense_bytes(to, rows, cols));
    std::vector<float> tmp(from == to ? 0 : (size_t) cols);
    for (i64 row = 0; row < rows; row++) {
        const u8 * s = src + (size_t) row * rb;
        if (from != to) dequant_row(from, s, tmp.data(), cols);
        const int r = (int) (row & 63);
        for (int b = 0; b < nb; b++) {
            u8 * D = dst + ((size_t) (row / 64) * (size_t) nb + (size_t) b) * (size_t) B;
            alignas(16) u8 pl[1024];
            if (from != to) {
                for (int i = 0; i < 256; i++) {   // round to nearest BF16
                    u32 v;
                    memcpy(&v, &tmp[(size_t) (256 * b + i)], 4);
                    const u16 h = (u16) ((v + 0x7fff + ((v >> 16) & 1)) >> 16);
                    memcpy(pl + 2 * i, &h, 2);
                }
            } else if (to == VT_Q6_K) {
                // 16 weights in 3 words: twelve sit in the upper 6 bits of a byte, the lower 2 bits carry the other four
                const u8 * q = s + 210 * (size_t) b;
                u32 v[64], out[48];               // four weights each
                for (int n = 0; n < 8; n++) {
                    const u8 * lo = q + 64 * (n >> 2) + 32 * (n & 1), * hi = q + 128 + 32 * (n >> 2);
                    u8 * w = (u8 *) v + 32 * n;
                    const int l = n & 2 ? 4 : 0, h = 2 * (n & 3);
                    for (int k = 0; k < 32; k++) w[k] = (u8) ((((lo[k] >> l) & 15) | ((hi[k] >> h) & 3) << 4) ^ 32);      // less 32, as 6 bits
                }
                for (int g = 0; g < 16; g++) {
                    const u32 w = v[4 * g + 3], two = 0x03030303;
                    out[3 * g] = v[4 * g] << 2 | (w >> 4 & two); out[3 * g + 1] = v[4 * g + 1] << 2 | (w >> 2 & two); out[3 * g + 2] = v[4 * g + 2] << 2 | (w & two);
                }
                memcpy(pl, out, 192);
                memcpy(pl + 192, q + 192, 16);
                memcpy(D + 64 * G + r * T, q + 208, 2);
            } else if (to == VT_Q8_0) {
                const u8 * q = s + 34 * 8 * (size_t) b;
                for (int k = 0; k < 8; k++) { memcpy(pl + 32 * k, q + 34 * k + 2, 32); memcpy(pl + 256 + 2 * k, q + 34 * k, 2); }
            } else {
                memcpy(pl, s + (size_t) b * (size_t) G, (size_t) G);
            }
            for (int c = 0; c < G / 16; c++) memcpy(D + (c * 64 + r) * 16, pl + 16 * c, 16);
        }
    }
}
