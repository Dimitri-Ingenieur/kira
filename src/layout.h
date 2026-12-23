// SPDX-License-Identifier: Apache-2.0
// Tensor types and the packed weight layout shared by the CPU and the GPU kernels.
//
// A matrix of R rows and C columns (C a multiple of 256) is cut into panels of 64 rows.  Inside a panel the blocks of
// 256 columns follow each other, and inside a block the 64 rows follow each other, so one pass over a panel reads
// memory strictly forward on the CPU, and on the GPU the 64 lanes of a wave each own one row.
//
//   experts:  [panel][block]{ [row] payload(type) ... , [row] tail(type) ... }          (same bytes in RAM and VRAM)
//   dense:    [panel][block]{ [16-byte chunk][row] 16 bytes ... , [row] tail(type) ... }  (VRAM only)
//
// payload = everything but the block scale, tail = the block scale(s): fp16 d, for MXFP4 eight E8M0 exponents.
//
// The payloads hold the same bits as the GGUF blocks (nothing is lost, nothing grows), reordered so that both kernels
// need few instructions to spread them.  Group g = 32 weights, l = its quarter of 8 weights, "split order" of the 32
// quarters: position 16*(l/2) + 2*g + (l%2), i.e. quarters 0,1 of all groups first, then quarters 2,3.
//   IQ2_XXS  idx[32] linear            | sign[32] split, bit 7 = bit l of the group's 4-bit scale
//   IQ2_XS   idx low byte[32] split    | sign[32] split, bit 7 = index bit 8            | scale[8]: byte g = s(l=0,1) | s(l=2,3)<<4
//   IQ2_S    idx low byte[32] split    | sign[32] split, all 8 signs | hi[8]: index bits 8,9 of split position i = hi[i%8] >> 2*(i/8)
//                                                                    | scale[8] as IQ2_XS
//   IQ3_XXS  idx[64] linear (4 weights each) | sign[32] split, bit 7 = bit l of the group's scale
//   IQ3_S    idx low byte[64] linear   | sign[32] split | hi[8]: index bit 8 of position i = hi[i%8] >> (i/8) | scale[4]: byte k = s(k) | s(k+4)<<4
//   MXFP4    8 x 16 bytes, low nibbles = weights 0..15, high nibbles = weights 16..31 of a group
//   Q6_K     per 16 weights 3 words: twelve weights in the upper 6 bits of the bytes, the lower bits carry four more; then 16 int8 scales
//   Q8_0     256 int8, 8 fp16 scales
#pragma once
#include <stdint.h>

enum VType : int {   // the numbers are GGUF's type ids
    VT_F32 = 0, VT_F16 = 1, VT_Q8_0 = 8, VT_Q4_K = 12, VT_Q5_K = 13, VT_Q6_K = 14, VT_IQ2_XXS = 16, VT_IQ2_XS = 17,
    VT_IQ3_XXS = 18, VT_IQ3_S = 21, VT_IQ2_S = 22, VT_I32 = 26, VT_BF16 = 30, VT_MXFP4 = 39,
};

#if defined(__HIP__) || defined(__CUDACC__)
#define KIRA_HD __host__ __device__
#else
#define KIRA_HD
#endif

// packed bytes per 256 weights of one row
KIRA_HD constexpr int pk_payload(int t) {
    return t == VT_IQ2_XXS ? 64 : t == VT_IQ2_XS ? 72 : t == VT_IQ2_S ? 80 : t == VT_IQ3_XXS ? 96 : t == VT_IQ3_S ? 108 :
           t == VT_MXFP4 ? 128 : t == VT_Q6_K ? 208 : t == VT_Q8_0 ? 272 : t == VT_BF16 || t == VT_F16 ? 512 : t == VT_F32 ? 1024 : 0;
}
KIRA_HD constexpr int pk_tail(int t) { return t == VT_MXFP4 ? 8 : t == VT_Q8_0 || t == VT_BF16 || t == VT_F16 || t == VT_F32 ? 0 : 2; }
KIRA_HD constexpr int pk_block(int t) { return 64 * (pk_payload(t) + pk_tail(t)); }   // bytes of one block of a panel

constexpr bool is_expert_type(int t) {
    return t == VT_IQ2_XXS || t == VT_IQ2_XS || t == VT_IQ2_S || t == VT_IQ3_XXS || t == VT_IQ3_S || t == VT_MXFP4;
}
constexpr bool is_dense_type(int t) { return t == VT_Q6_K || t == VT_Q8_0 || t == VT_BF16 || t == VT_F16 || t == VT_F32; }
