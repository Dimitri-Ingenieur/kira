// SPDX-License-Identifier: Apache-2.0
// The CPU lane: routed experts on the packed weights in RAM, split by rows over the NUMA nodes.
#pragma once
#include "common.h"
#include "layout.h"
#include "pool.h"
#include <memory>
#include <vector>

constexpr int KIRA_MAXPART = 4;

// Where the matrices of one expert lie.  An expert is stored in P parts (one per NUMA node); part n holds the panels
// n*pan/P .. (n+1)*pan/P of gate, up and down, in this order.
struct ExpertGeom {
    int n_embd = 0, n_ff = 0, parts = 1;
    int ty_gate = 0, ty_up = 0, ty_down = 0;
    int nb_in = 0, nb_ff = 0;            // blocks per row of gate/up and of down
    int ppf = 0, ppd = 0;                // panels per part of gate/up and of down
    size_t off_up = 0, off_down = 0;     // byte offsets inside a part
    size_t part_bytes = 0;
    size_t bytes() const { return part_bytes * (size_t) parts; }
    static ExpertGeom make(int n_embd, int n_ff, int gate, int up, int down, int parts);
    // raw GGUF bytes of the three matrices -> parts
    void pack(const u8 * gate, const u8 * up, const u8 * down, u8 * const * part) const;
};

struct CpuJob {                          // one expert for some tokens of the batch
    const u8 * part[KIRA_MAXPART];
    const ExpertGeom * g;
    int n_tok;
    const int * tok;                     // rows of x and out
    const float * w;                     // routing weights
};

class CpuMoe {
public:
    CpuMoe(Pool & p, float clamp) : pool(p), lim(clamp) {}
    void reserve(int n_rows, int n_embd);                                    // room for so many rows of activations
    void set_input(const float * x, int r0, int r1);                         // quantises the rows r0 .. r1-1 of x, before run() needs them
    void run(const CpuJob * jobs, int n_jobs, float * out, int z0, int z1);  // out[tok] += sum of w * expert(x[tok]); clears the rows z0 .. z1-1 of out before
    bool exact = false;                  // checks only: plain float arithmetic instead of the integer kernels
private:
    void run_exact(const CpuJob * jobs, int n_jobs, float * out);
    std::vector<float> xf;
    Pool & pool;
    float lim;
    int n_embd = 0, nb = 0;
    std::vector<int8_t> xq;
    std::vector<float> xs;
    AlignedBuf act[2], aq, as;
    std::vector<size_t> base;            // first activation row of each job
    std::unique_ptr<std::atomic<int>[]> cnt;     // rows of gate and up that 256 activations still need, and one until they are quantised
    size_t n_cnt = 0;
    struct alignas(64) Ctr { std::atomic<int> v; };
    Ctr c1[KIRA_MAXPART], c2[KIRA_MAXPART];
};
