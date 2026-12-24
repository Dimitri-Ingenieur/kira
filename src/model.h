// SPDX-License-Identifier: Apache-2.0
// DeepSeek V4.1 from a GGUF: hyperparameters, dense weights on the GPU, n-gram memory (Engram) on disk.
#pragma once
#include "gguf.h"
#include "gpu.h"
#include "iopool.h"
#include "pool.h"
#include <memory>
#include <vector>

struct HParams {
    int n_layer = 0, D = 0, n_head = 0, n_kv = 0, n_rot = 0, q_lora = 0, o_lora = 0, o_groups = 0, n_vocab = 0;
    int n_ff = 0, n_expert = 0, n_used = 0, n_shared = 1;
    int win = 0, n_ih = 0, n_ik = 0, topk = 0;
    int cand_src = -1, cand_k = 0, cand_bs = 0;
    int sink_iters = 0;
    int e_ngram = 0, e_heads = 0, e_dim = 0, e_pad = 0;
    float eps = 0, hc_eps = 0, w_scale = 1, clamp = 0;
    bool w_norm = true;
    double rope_base = 0, rope_base_c = 0, yarn_factor = 1, yarn_fast = 32, yarn_slow = 1;
    i64 yarn_orig = 0, ctx_train = 0;
    std::vector<int> ratio, kv_src, idx_src;      // idx_src/kv_src[il] = source layer that il reads, -1 = none
    std::vector<int> e_layers, e_index;           // e_index[il] = position in e_layers or -1
    int last_src = -1;                            // last layer that writes compressed rows
    std::vector<u64> e_mult, e_prime, e_off;
    std::vector<int> e_map;                       // token -> compressed id
    void read(const Gguf & g);
};

struct Dense {                                    // one matrix in GPU layout
    void * w = nullptr;
    int type = 0, rows = 0, cols = 0, panels = 0, nb = 0;
    explicit operator bool() const { return w != nullptr; }
};

struct HcWeights { float * fn = nullptr, * scale = nullptr, * base = nullptr; };
struct LayerWeights {
    Dense wq_a, wkv, wq_b, wo_a, wo_b, cmp_kv, cmp_gate, idx_k, idx_q, idx_w, router, sh_gate, sh_up, sh_down, engram;
    float * attn_norm = nullptr, * qa_norm = nullptr, * kv_norm = nullptr, * sinks = nullptr, * ffn_norm = nullptr;
    float * cmp_norm = nullptr, * ik_norm = nullptr, * engram_gate = nullptr;
    HcWeights hc_attn, hc_ffn;
    std::vector<float> bias, bias_vl;             // routing bias, used on the host; the second for the positions of pictures
};

class Model {
public:
    Model(Gguf & g, Gpu & gpu, Pool & pool);
    ~Model();
    Model(const Model &) = delete;
    HParams hp;
    std::vector<LayerWeights> layer;
    Dense output;
    float * output_norm = nullptr;
    size_t gpu_bytes = 0;
    void embed(const int * tok, int n, float * out);            // rows of the token embedding
private:
    Gguf & g;
    Gpu & gpu;
    Pool & pool;
    const GgufTensor * emb = nullptr;
    std::vector<void *> owned;
    AlignedBuf packed;
    void * staging = nullptr;
    size_t staging_n = 0;
    Dense load(const std::string & name, i64 rows, i64 cols, bool need = true);
    float * vec(const std::string & name, i64 n);
    HcWeights hc(const std::string & prefix);
    void push(void * dst, const void * src, size_t n);
};

// n-gram memory: hashes the last tokens and reads the rows from disk while the GPU is busy.  These are many small reads all over the
// table, 200,000 for 4096 tokens, and an SSD is only fast when it gets many of them at once: hence threads of its own.
class Engram {
public:
    Engram(const Gguf & g, const HParams & hp, Pool & pool);
    int cols() const { return n_cols; }
    // Tokens below zero (pictures) take part in no n-gram: what comes after them sees padding, and they get no rows.
    // hist[i] = token at position pos0 - (ngram-1) + i; starts the reads for tokens pos0 .. pos0+n-1
    void start(const int * hist, i64 pos0, int n);
    void ahead(const int * hist, i64 pos0, int n);     // the same for the batch after that, when there is nothing else to read
    // waits and writes the rows of module e for tokens first .. first+cnt-1 of the batch started last as floats [cnt][cols*dim]
    void get(int e, int first, int cnt, float * out);
    u64 rows_read = 0, rows_cached = 0;
private:
    const Gguf & g;
    const HParams & hp;
    Pool & pool;
    const GgufTensor * t;
    int n_cols = 0;
    size_t row_bytes = 0;
    struct Batch {
        i64 pos0 = 0;
        int n = 0;                                // 0 = none, or its start failed half-way
        std::vector<int> hist;                    // the tokens it was started for
        std::vector<u32> ids;                     // [module][tok][col]
        std::vector<u8> rows;                     // raw rows in the same order
        std::vector<u32> from;                    // where the row of each lies in rows: what comes again is read once
        std::vector<u32> miss;                    // rows on their way from disk, sorted by module
        std::vector<std::unique_ptr<IoPool::Group>> grp;      // [module]
    } two[2];
    int now = 0;                                  // the one that get() reads; the other may be the next
    std::vector<u32> tag;                         // direct-mapped cache of raw rows
    std::vector<u32> seen;                        // finds rows of the batch that are on their way already
    std::vector<u8> cache;
    std::unique_ptr<IoPool> io;                   // the last member: its threads end before what they write to goes
    void begin(Batch & b, const int * hist, i64 pos0, int n, bool urgent);
    void retire(Batch & b);
};
