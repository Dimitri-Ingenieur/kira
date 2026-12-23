// SPDX-License-Identifier: Apache-2.0
// Decoding of the GGUF block formats and packing into the layout of layout.h.
#pragma once
#include "common.h"
#include "layout.h"

struct Grids {              // codebooks expanded to one byte per weight (magnitudes)
    alignas(64) u64 g2xxs[256];
    alignas(64) u64 g2xs[512];
    alignas(64) u64 g2s[1024];
    alignas(64) u32 g3xxs[256];
    alignas(64) u32 g3s[512];
    Grids();
};
extern const Grids kGrid;

// 7 stored sign bits -> 8 (the count of minus signs in a group of 8 is even)
inline u32 sign8(u32 s7) { return s7 | ((u32) (__builtin_popcount(s7) & 1) << 7); }
// scale of an MXFP4 block for weights stored as 0,1,2,3,4,6,8,12
inline float mxfp4_scale(u32 e) { return __builtin_ldexpf(1.0f, (int) e - 128); }

bool can_dequant(int type);
void dequant_row(int type, const u8 * src, float * dst, i64 n);

// 64 rows of nb blocks of 256 weights: GGUF rows -> one packed panel (expert layout)
void pack_expert_panel(int type, const u8 * rows, int nb, u8 * dst);
// the inverse, used by the checks
void unpack_expert_panel(int type, const u8 * panel, int nb, u8 * rows);
// rows x cols of any decodable type -> dense GPU layout of type `to` (Q6_K and Q8_0 only from themselves)
size_t packed_dense_bytes(int to, i64 rows, i64 cols);
void pack_dense(int from, int to, const u8 * src, i64 rows, i64 cols, u8 * dst);
int dense_target(int type);   // the GPU type a dense tensor of this GGUF type is stored as
