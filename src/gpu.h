// SPDX-License-Identifier: Apache-2.0
// The little that the engine needs from a GPU runtime.  Implementations: HIP for AMD cards (gpu_hip.cpp), CUDA for NVIDIA
// cards (gpu_cuda.cpp) and a slow emulation on the CPU (gpu_emu.cpp), which serves the tests as reference.
// All of them run the very same kernel source.  A program can hold several of them; what is left out is missing at run time.
#pragma once
#include "common.h"
#include "kernel_args.h"
#include <map>
#include <memory>
#include <string>

constexpr int KIRA_LANES = 3;             // queues whose kernels run side by side
enum Queue { Q_MAIN = 0, Q_SIDE1, Q_SIDE2, Q_UP, Q_DOWN, Q_COUNT };       // the last two only copy

// How long each kind of work took (KIRA_PROF=1 or Gpu::profile): while it is on, a runtime lets everything run one after the other.
class GpuTimes {
    struct Spent { u64 n = 0, bytes = 0; double t = 0, most = 0; };
    std::map<std::string, Spent> spent;
public:
    bool on = env_int("KIRA_PROF", 0) != 0;
    void add(const std::string & what, double seconds, size_t bytes = 0);
    void add(KernelId k, int type, double seconds);
    void add(Queue q, double seconds, size_t bytes);           // a copy
    void print();                                              // the table so far, then it starts anew
};

class Gpu {
public:
    // The cards of all makers count through: first those of AMD, then those of NVIDIA.  Without a usable one: an exception
    // that says what was found and what is missing.
    static std::unique_ptr<Gpu> open(int device);
    static std::unique_ptr<Gpu> open_emu(int threads);
    virtual ~Gpu() {}

    virtual std::string name() const = 0;
    virtual bool   real() const = 0;
    virtual size_t mem_free() = 0;
    virtual bool   in_ram() const { return false; }            // the device memory is a part of the RAM
    virtual void * alloc(size_t bytes) = 0;                    // device memory
    virtual void   release(void * p) = 0;
    virtual void * alloc_host(size_t bytes) = 0;               // pinned memory that kernels can read and write
    virtual void   release_host(void * p) = 0;
    virtual bool   pin(void * p, size_t bytes) = 0;            // page-lock existing memory for fast copies
    virtual size_t pin_limit() { return ~(size_t) 0; }         // how much of it the system allows from now on
    virtual void   unpin(void * p) = 0;
    virtual size_t hold_memory() { return 0; }                 // keeps the runtime's own host memory where it is (see pool.h); returns the bytes

    virtual void copy(Queue q, void * dst, const void * src, size_t bytes) = 0;   // asynchronous; Q_UP and Q_DOWN keep no order
    virtual u64  mark(Queue q) = 0;                            // event behind everything queued so far
    virtual bool done(u64 event) = 0;
    virtual void wait(u64 event) { while (!done(event)) cpu_relax(); }
    virtual void hold(Queue q, u64 event) = 0;                 // queue q continues only after the event
    virtual void finish(Queue q) = 0;

    virtual void profile(bool) {}                              // on: times every kernel, one after the other; off: prints the table
    virtual int  waves() const { return 240; }                 // waves of 64 lanes (or pairs of 32) that compute at the same time
    void on(Queue q) { at = q; }                               // where the next kernels go

    // starts `groups` work groups of `lanes` lanes
    virtual void launch(KernelId k, int type, bool il, u32 groups, u32 lanes, const void * args) = 0;
    template <class A> void run(KernelId k, u32 groups, u32 lanes, const A & a, int type = 0, bool il = false) {
        if (groups) { launches++; launch(k, type, il, groups, lanes, &a); }
    }
    u64 launches = 0;

    // waves per group so that `groups` groups keep the whole GPU busy
    int waves_for(int groups, int most) const { return vmin(most, vmax(1, (2 * waves() + groups - 1) / vmax(1, groups))); }
    void gather(const GatherArgs & a) { run(KN_GATHER, (u32) ((a.n_tok + 63) / 64 * ((a.cc + KIRA_GATHER_CC - 1) / KIRA_GATHER_CC)), 64, a); }
    void gemm(const GemmArgs & a, int lanes = 1) {              // lanes: so many queues do the like at the same time
        const int b = (a.n_tok + 63) / 64, per = a.panels * (64 / KIRA_GEMM_ROWS) * (a.w2 ? 2 : 1);
        int tg = 1;
        double best = 1e30;
        for (int t : {1, 2, 4}) {                               // more tokens per wave use the weights better, but leave fewer waves
            const double c = (t == 1 ? 1.0 : t == 2 ? 1.56 : 2.8) * (0.6 + (double) (lanes * per * ((b + t - 1) / t)) / waves());     // measured
            if (c < best) { best = c; tg = t; }
        }
        run(KN_GEMM, (u32) (per * ((b + tg - 1) / tg)), 64, a, tg);
    }
protected:
    Queue at = Q_MAIN;
};

// One per runtime; gpu.cpp knows those that this program was built with.
struct GpuMaker {
    const char * name;                                         // "AMD"
    int (*count)(std::string & why);                           // usable cards; why: what is in the way of others, or why there are none
    std::string (*label)(int device);                          // name of a card without opening it
    std::unique_ptr<Gpu> (*open)(int device);
};
GpuMaker gpu_hip();
GpuMaker gpu_cuda();
