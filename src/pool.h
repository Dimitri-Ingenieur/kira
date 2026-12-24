// SPDX-License-Identifier: Apache-2.0
// Pinned worker threads (one per physical core, grouped by NUMA node) that spin between short jobs.
#pragma once
#include "common.h"
#include <atomic>
#include <thread>
#include <vector>

struct Topo {
    std::vector<std::vector<int>> cpus;    // [node][core] = one logical cpu per physical core
    static Topo detect();
    int nodes() const { return (int) cpus.size(); }
};

class Pool {
public:
    typedef void (*Fn)(void * arg, int tid);
    // n_threads = 0: every physical core; the calling thread becomes thread 0
    explicit Pool(const Topo & topo, int n_threads = 0, bool pin = true);
    ~Pool();
    int  size() const { return n; }
    int  node(int tid) const { return nodes[(size_t) tid]; }
    int  n_nodes() const { return used_nodes; }
    void lead(bool on) const;              // the calling thread takes (gives up) the core of thread 0
    void run(Fn fn, void * arg);           // returns when all threads are done
    template <class F> void each(F && f) { // f(tid)
        run([](void * a, int tid) { (*(F *) a)(tid); }, &f);
    }
private:
    void worker(int tid);
    int n = 1, used_nodes = 1;
    i64 spin_ns;
    std::vector<int> nodes, cpu;
    std::vector<std::thread> threads;
    alignas(64) std::atomic<u32> gen{0};
    alignas(64) std::atomic<int> left{0};
    alignas(64) std::atomic<int> sleepers{0};
    std::atomic<bool> stop{false};
    Fn fn = nullptr;
    void * arg = nullptr;
};

void pin_to_cpu(int cpu);
void unpin_thread();                       // back to all CPUs of the process; new threads inherit their creator's core
// anonymous memory on huge pages, bound to a NUMA node (-1 = no binding); nullptr when it does not fit
void * numa_alloc(size_t bytes, int node);
void   numa_release(void * p, size_t bytes);
// Fetches such memory from the system before it is filled, piece by piece, one of these for each node.  Where no huge pages are free
// Linux makes some by moving other pages out of the way.  That takes no longer than filling small ones, until only memory is left
// that cannot be moved: then each try costs milliseconds and fails.  So a piece that takes too long gets small pages for the rest,
// and so do ever more pieces behind it before the next try.  Without hurry, as long as nobody waits for the memory, each piece is
// tried and has ten times as long, for it can be slow for some seconds.
class HugePages {
    int skip = 0, wait = 0;
public:
    size_t small = 0;                      // bytes that did not come on huge pages
    void take(void * p, size_t bytes, int node, bool hurry);      // p: multiple of huge_page() from the start of the memory
};
void   make_room(size_t bytes);            // so much memory must be free: the system gives up files that it has cached
size_t huge_page();                        // bytes of one: 2 MB, on ARM also 32 MB (with pages of 16 KB) or 512 MB (64 KB)
size_t huge_bytes(const void * p, size_t bytes);    // how much of [p, p + bytes) lies on huge pages; all of it if the kernel cannot tell

// The driver stops all work of the GPU while Linux moves memory that the GPU has mapped, often for seconds.  Linux moves memory
//  - to look which NUMA node uses it: not if the threads have a memory policy of their own (they inherit it, so call this first);
//  - to the swap file, experts that are rarely used above all: not in a cgroup without swap, which systemd gives to its user;
//  - to make room for huge pages: not what lies on huge pages itself (huge_bytes) or is held by hold_pages.
bool   keep_in_place();                             // the first two; no root needed.  Returns whether swapping is ruled out
size_t hold_pages(const std::vector<std::pair<void *, size_t>> & areas);   // for the rest of the process; returns the bytes held
std::vector<std::pair<void *, size_t>> gpu_areas(size_t most);             // memory of the GPU runtime in this process, areas up to `most` bytes
u64    mem_available();     // MemAvailable of /proc/meminfo, limited by the cgroup
u64    mem_free();          // MemFree: what nothing uses, not even as a cache
