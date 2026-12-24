// SPDX-License-Identifier: Apache-2.0
// The forward pass and its state: attention window, compressed rows, prompt reuse.
#pragma once
#include "experts.h"
#include "gguf.h"
#include "gpu.h"
#include "iopool.h"
#include "model.h"
#include "picture.h"
#include "pool.h"
#include "vision.h"
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct EngineOptions {
    std::string model;
    std::string vision;                           // the mmproj file; empty: no pictures
    std::shared_ptr<Pictures> pictures;           // those of the prompts; needed with `vision`
    int device = 0;
    bool emulate = false;                         // run the GPU kernels on the CPU (tests)
    int ctx = 32768;
    int ubatch = 2048;                            // prompt tokens per pass
    int threads = 0;                              // CPU threads, 0 = physical cores
    int io_threads = 24;
    StoreOptions store;
    bool verbose = true;
    int exact = 0;                                // tests: 1 = the CPU kernels do not round to 8 bits, 2 = besides, no kernel rounds its inputs to fp16
    std::function<std::unique_ptr<Gpu>()> open_gpu;       // instead of `device` (self test)
};

struct Profile { double vision = 0, route_wait = 0, few = 0, launch = 0, engram = 0, total = 0; u64 tokens = 0, launches = 0; };

class Engine {
public:
    explicit Engine(const EngineOptions & o);
    ~Engine();
    const HParams & hp() const { return model->hp; }
    const Gguf & file() const { return *gguf; }
    Gpu & device() { return *gpu; }
    Experts & experts() { return *exp; }
    int ctx() const { return n_ctx; }
    int n_past() const { return (int) hist.size(); }
    const std::vector<int> & tokens() const { return hist; }

    // Keeps the longest usable common prefix with `prompt` and returns its length (always leaves one token to evaluate).
    // Conversations may take turns: what one of them overwrites waits in the RAM until its text goes on.
    int  reuse(const std::vector<int> & prompt);
    bool reaches(int end) const { return full_from == 0 || n_past() - hp().win + 1 >= full_from || end >= full_from + hp().win; }      // can an eval end there?  The upper layers may lack rows that it needs
    void clear();                                 // forgets everything
    // Appends tokens; those below zero are positions of pictures, which somebody must hold until then.  Returns the logits of the last one, or of all n when `all` is set (slower, for tests and drafts).
    const float * eval(const int * tok, int n, bool all = false);
    // Called between the passes of a long prompt; `false` stops the work: eval returns nullptr and keeps what is done.
    std::function<bool(int done, int total)> on_progress;
    void see(Picture & p);                        // the vision encoder: fills p.rows (vision.cpp); eval calls it where they are missing
    void checkpoint(int back = 0);                // remembers the state `back` tokens before the current position
    void drop(int n);                             // takes back the last n tokens (n <= tokens of the last eval)

    Profile prof;
private:
    struct Opt { float scale = 1; const float * rope = nullptr; int rope_mod = 0, grp_panels = 0, grp_cols = 0; };
    void mul(const Dense & w, const float * x, int xs, float * y, int ys, int n, const Opt & o);
    void mul(const Dense & w, const float * x, int xs, float * y, int ys, int n) { mul(w, x, xs, y, ys, n, Opt()); }
    void room_for_logits(size_t rows);
    void forward(int n, int end, bool all);
    void attention(int il, int a, int b, int n);
    void select_rows(int il, int b, int n);
    void rope_tables(int pos0, int n);
    void hcpost(int first, int n, const float * a, const float * b, const float * c, const float * mix, const HcWeights * next);
    void hcfin(int first, int n, const HcWeights * w, float * mix, const float * pre, const float * norm, bool to_host);
    void route(int il, int first, int n);
    u64  guess(int il, int first, int n);
    std::vector<int> guessed(int il);
    static constexpr int GUESS = 1024;            // most tokens of a guess
    int guess_n = 0, guess_step = 1;              // so many tokens, every guess_step-th one
    const int * guess_tok = nullptr;              // the first of them
    void embed(int pos0, int n);
    bool look(const int * tok, int n, const std::function<bool()> & go_on);
    int  need(int il, int end, bool all) const;   // first position whose input to layer il is needed
    template <class T> T * dev(size_t n) { T * p = (T *) gpu->alloc(n * sizeof(T)); owned.push_back(p); return p; }
    template <class T> T * host(size_t n) { T * p = (T *) gpu->alloc_host(n * sizeof(T)); owned_h.push_back(p); return p; }

    EngineOptions opt;
    std::unique_ptr<Gpu> gpu;
    std::unique_ptr<Gguf> gguf;
    std::unique_ptr<Pool> pool;
    std::unique_ptr<IoPool> io;
    std::unique_ptr<Model> model;
    std::unique_ptr<Engram> engram;
    std::unique_ptr<Vision> vis;
    std::deque<PicturePtr> seen;                  // pictures whose rows are there, the latest at the end
    size_t work_n = 0;                            // bytes at X: between two passes the vision encoder computes there
    std::unique_ptr<Experts> exp;
    std::vector<void *> owned, owned_h;

    int n_ctx = 0, ub = 0, ring_n = 0, att_n = 0, score_cap = 0, hc_dpl1 = 1;
    std::vector<int> hist;                        // all evaluated tokens
    int ring_lo = 0, ring_hi = 0;                 // the rings hold the rows of the positions [ring_lo, ring_hi)
    int full_from = 0;                            // the window rows of every layer are valid from this position on
    int half_from = 0;                            // and so are the first halves of the pairs (skv, sgate)
    struct Snap { int pos; int full_from; std::vector<u8> rows; };
    std::vector<Snap> snaps;
    struct Talk { std::vector<int> hist; std::vector<Snap> snaps; std::vector<u8> comp; };     // a conversation that waits
    std::vector<Talk> talks;                      // the latest at the end
    static constexpr size_t TALKS = 2000 << 20;   // bytes that all of them may take: about 650,000 tokens
    size_t comp_bytes(int il, int tokens) const { return comp[(size_t) il] ? (size_t) (tokens / hp().ratio[(size_t) il]) * (size_t) (hp().n_kv + hp().n_ik) * 2 : 0; }
    void restart() { hist.clear(); snaps.clear(); ring_lo = ring_hi = full_from = half_from = 0; }
    void carry(void * dst, const void * src, size_t n, bool up);
    void park();
    int  resume(const Talk & t, int c);

    // device buffers
    float * X = nullptr, * cur = nullptr, * att = nullptr, * sh = nullptr, * moe = nullptr;
    float * part = nullptr, * mixA = nullptr, * mixF = nullptr;
    float * qr = nullptr, * kv0 = nullptr, * q = nullptr, * p_att = nullptr, * v_att = nullptr, * oa = nullptr;
    float * sh_g = nullptr, * sh_u = nullptr;
    float * iq = nullptr, * iw = nullptr, * score = nullptr, * latent = nullptr, * ikey = nullptr;
    float * ropeN = nullptr, * ropeC = nullptr, * ropeB = nullptr;     // plain, compressed layers, first position of pairs (one buffer)
    float * eng_x = nullptr, * eng_y = nullptr;
    int * sel = nullptr, * cand = nullptr;
    bool cand_on = false;
    u16 * ring = nullptr;                         // [layer][ring_n][n_kv]
    std::vector<u16 *> comp;                      // [layer] compressed rows of source layers
    std::vector<float *> skv, sgate;              // [layer] state of source layers
    u32 * unp = nullptr;                          // unpacked weights
    size_t unp_n = 0;
    u32 * xp = nullptr;                           // inputs of many tokens side by side
    size_t xp_n = 0;
    // host buffers
    float * h_emb = nullptr, * h_cur = nullptr, * h_route = nullptr, * h_next = nullptr, * h_moe = nullptr, * h_logits = nullptr, * h_rope = nullptr, * h_eng = nullptr;
    std::vector<int> r_id;
    std::vector<float> r_w;
    size_t logits_rows = 0;
};
