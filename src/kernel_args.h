// SPDX-License-Identifier: Apache-2.0
// Argument blocks of the GPU kernels and their ids; plain data, shared by the host code and the device code.
#pragma once
#include "layout.h"
#include <stddef.h>

typedef unsigned char u8k;

constexpr int KIRA_MAXJOB = 24;          // experts per launch in token-by-token mode
constexpr int KIRA_MIX = 24;             // hyper-connection mix per token: pre[4], post[4], comb[16]

enum KernelId : int {
    KN_MATVEC,      // y = W x                              (type, interleaved)
    KN_GATEUP,      // a = silu(min(G x, L)) * clamp(U x)   (type, interleaved)
    KN_DOWN,        // y = sum over jobs of w * D a          (type, interleaved)
    KN_ACT,         // a = swiglu(g, u) elementwise
    KN_HCPOST,      // hyper-connection update of the streams + partial sums for the next mix
    KN_HCFIN,       // mix from the partial sums; collapse of the streams + norm
    KN_ENGRAM,      // gated n-gram memory added to the streams
    KN_PREP,        // norm of the low-rank query and of the kv vector, kv into the window ring
    KN_COMP1,       // latents of new compressed kv rows
    KN_COMP2,       // their rotation and storage together with the index keys
    KN_SCORE,       // index scores of the compressed rows
    KN_TOPK,        // best rows (or best blocks of rows) per token
    KN_ATTN_P,      // attention weights
    KN_ATTN_V,      // weighted sum of the values
    KN_DEQ,         // packed weights -> fp16               (type, interleaved)
    KN_GATHER,      // inputs of many tokens side by side as fp16, the way KN_GEMM wants them
    KN_GEMM,        // y = W x for many tokens              (type: 64-token blocks per wave, 1, 2 or 4)
    KN_ROPE,        // rotation of the queries of many tokens
    KN_FILL,        // zero floats
    KN_ADD,         // y += a + b
    KN_ROWS,        // copies or adds rows, also from and to host memory
    KN_EMBED,       // four copies of the token embeddings
    KN_VNORM,       // vision: residual sum and norm
    KN_VQKV,        // vision: queries, keys and values per head, with their rotation
    KN_VATTN,       // vision: attention of all patches to all patches
    KN_COUNT
};

struct Job { const u8k * base; int tok; float w; };

struct MatvecArgs {
    const u8k * w;                  // packed matrix
    const float * x;                // [tok][x_stride]
    float * y;                      // [tok][y_stride]
    int panels, nb, nw;             // panels, blocks per row, waves that share the blocks
    int rows;                       // rows to write (the last panel may be padded)
    int x_stride, y_stride;
    int grp_panels, grp_cols;       // block-diagonal matrices: every grp_panels panels read the next grp_cols inputs
    int rope_mod;                   // > 0: panels per head; the last panel of each head is rotated
    const float * rope;             // [tok][32][cos,sin]
    float scale;
    int use_idx;                    // 1: token t reads x row tok[t]
    int tok[16];
};
struct GateUpArgs {
    Job job[KIRA_MAXJOB];
    size_t off_gate, off_up, part_bytes;
    int panels, ppp, nb, nw;        // panels of one matrix, panels per part
    const float * x;
    float * a;                      // [job][a_stride]
    int x_stride, a_stride;
    float lim;
    int mode;                       // 0: activation of both; 1, 2: only gate or only up, without the activation
};
struct DownArgs {
    Job job[KIRA_MAXJOB];
    int first[KIRA_MAXJOB + 1];       // jobs of output t: first[t] .. first[t+1]-1
    int row[KIRA_MAXJOB];             // its row in y
    size_t off_down, part_bytes;
    int panels, ppp, nb, nw;
    const float * a;                // [job][a_stride]
    float * y;                      // [row][y_stride]
    int a_stride, y_stride, add;
};
struct ActArgs { const float * g; const float * u; float * a; int stride_in, stride_out, n; float lim; };
struct HcPostArgs {
    float * X;                      // [tok][4][D]
    const float * a, * b, * c;      // summands of the sublayer output [tok][D]; b and c may be null
    const float * mix;              // [tok][24]; null = streams stay as they are
    const float * fn;               // [4][D][24]; null = no partial sums
    float * part;                   // [tok][ngrp][25], ngrp <= 80
    int ngrp, dpl, D;               // groups per token, dims per lane and stream
};
struct HcFinArgs {
    const float * X;
    const float * part;             // null = no mix
    float * mix;                    // [tok][24]
    const float * scale, * base;    // [3], [24]
    const float * pre;              // [tok][24], the first four are the weights; null = take stream 0
    const float * norm;             // [D]
    float * cur;                    // [tok][D]
    float * cur_host;               // second copy, may be null
    int ngrp, D, iters;
    float hc_eps, rms_eps;
};
struct EngramArgs { float * X; const float * kv; const float * gate; int D; float rms_eps; };
struct PrepArgs {
    float * qr;  const float * qr_norm; int n_qr, qr_stride;
    const float * kv; const float * kv_norm; int n_kv, kv_stride;
    unsigned short * ring;          // [ring_n][n_kv] fp16
    const float * rope;
    int pos0, ring_n;
    float rms_eps;
};
struct CompressArgs {
    const float * skv, * sgate;     // state rings [state_n][n_kv]; gate null for ratio 1
    const float * norm;             // [n_kv]
    float * latent;                 // [block][n_kv], written by the first, read by the second kernel
    const float * ikey;             // [block][n_ik] = index projection of the latent, not normed yet
    const float * ik_norm;          // [n_ik]
    unsigned short * comp;          // [row][n_kv + n_ik] fp16
    const float * rope;             // [block][32][2] for the first position of each block
    int state_n, ratio, n_kv, n_ik, row0;
    float rms_eps;
};
struct ScoreArgs {
    const float * iq;               // [tok][n_ih][n_ik]
    const float * iw;               // [tok][n_ih]
    const unsigned short * comp;    // [row][stride]
    const int * cand;               // [tok][1 + cand_max]: count, block ids; null = all rows
    float * score;                  // [tok][n_rows]
    int n_ih, n_ik, stride, key_off, n_rows, cand_max, cand_bs;
    int iq_stride, iw_stride;
    int pos0, ratio;                // visible rows of token t: (pos0 + t + 1) / ratio
};
struct TopkArgs {
    const float * score;            // [tok][n_rows]
    int * out;                      // [tok][1 + k]: count, ids
    const int * cand;               // as in ScoreArgs, to translate positions to rows
    int n_rows, k, bs;              // bs > 1: choose blocks by their best row, the newest block always
    int cand_max, cand_bs;
    int pos0, ratio;
};
struct AttnArgs {
    const float * q;                // [tok][n_head][n_kv]
    const unsigned short * ring;    // window rows [ring_n][n_kv]
    const unsigned short * comp;    // compressed rows [row][stride]
    const int * sel;                // [tok][1 + k]; null = no compressed rows
    const float * sinks;            // [n_head]
    float * p;                      // [tok][n_head/4][kmax][4]
    float * out;                    // [tok][n_head][n_kv]
    const float * rope;             // for the inverse rotation of the output
    int n_head, n_kv, win, kmax, ring_n, stride, sel_stride, pos0;
};
struct DeqArgs {
    const u8k * w;                  // first panel; experts: matrix inside part 0
    unsigned int * out;             // [panel][16*nb] pieces of 576 words, see SinkF16
    int nb, ppp;                    // panels per part, 0 = all in one piece
    size_t part_bytes;
    int rest;                       // F32 only: unpack what the first pass with rest = 0 rounded off
    int one;                        // > 0: groups of the first matrix; a second one of the same shape follows
    size_t next;                    // where it lies, seen from the first
};
constexpr int KIRA_GATHER_CC = 4;     // times 16 columns per group
constexpr int KIRA_GEMM_ROWS = 16;    // rows per wave
struct GatherArgs {
    const float * x;                // [row][x_stride]
    const float * u;                // if there: swiglu(x, u) instead of x
    unsigned int * out;             // [64 tokens][cc][2][token][4] pairs of fp16
    const int * tok;                // the rows; null = 0..n_tok-1
    int n_tok, cc, x_stride;        // cc: columns / 16
    float lim;
};
struct GemmArgs {
    const unsigned int * w;         // [panel][cc] pieces of unpacked weights
    const unsigned int * w2;        // a second matrix of the same shape with results y2, or null
    const unsigned int * x;         // from KN_GATHER
    float * y, * y2;                // [row or slot][y_stride]
    const int * tok;                // tokens; null = 0..n_tok-1
    const float * tw;               // weights; null = 1
    int panels, cc, n_tok, rows;
    int panel0;                     // number of the first panel, when a matrix is worked off in pieces
    int x_cc, y_stride;             // x_cc: columns / 16 of x
    int grp_panels, grp_cc;         // block-diagonal matrices: every grp_panels panels read the next grp_cc * 16 columns
    float scale;
    int y_slot, add;                // y_slot: index y by slot instead of token
};
struct RopeArgs { float * q; const float * rope; int n_head, dim, stride; };
struct FillArgs { float * p; size_t n; };
struct RowsArgs {                   // y[to[i]] = x[from[i]], or += if add
    float * y;
    const float * x;
    const int * to, * from;         // rows; null = 0, 1, 2 ...
    int D, add;                     // floats per row, a multiple of 4
};
struct AddArgs { float * y; const float * a; const float * b; size_t n; };     // b may be null
// The vision encoder: heads of 64 dimensions, D = 64 * heads <= 1024
struct VNormArgs {
    float * x;                      // [patch][D]
    const float * add, * bias;      // x += add + bias; each may be null
    const float * w;                // [D]
    float * y;                      // [patch][D] = norm(x) * w; may be the same memory as add
    int D;
    float eps;
};
struct VQkvArgs {
    const float * qkv, * bias;      // [patch][3 * D], [3 * D]
    const float * rope;             // [patch][32][cos,sin]
    unsigned int * q, * k;          // [head][n][32] pairs of fp16; q with the factor 1/8 of the scores
    float * v;                      // [head][n][64]
    int heads, n, first;            // all patches, the first one of this launch
};
struct VAttnArgs { const unsigned int * q, * k; const float * v; float * y; int heads, n; };       // y [patch][D]
struct EmbedArgs { const float * e; float * X; int D; };                       // e [tok][D] (host memory)
