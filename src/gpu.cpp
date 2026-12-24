// SPDX-License-Identifier: Apache-2.0
// Finds the cards of all runtimes that this program was built with.
#include "gguf.h"
#include "gpu.h"
#include <algorithm>
#include <vector>

static std::vector<GpuMaker> makers() {
    std::vector<GpuMaker> v;
#ifdef KIRA_HIP
    v.push_back(gpu_hip());
#endif
#ifdef KIRA_CUDA
    v.push_back(gpu_cuda());
#endif
    return v;
}
std::unique_ptr<Gpu> Gpu::open(int device) {
    const auto all = makers();
    KIRA_CHECK(!all.empty(), "this program was built without support for a graphics card; it runs only with --emulate, which is very slow (see make help)");
    std::string found, why;
    int n = 0;
    for (const GpuMaker & m : all) {
        std::string w;
        const int c = m.count(w);
        if (device >= n && device < n + c) return m.open(device - n);
        for (int i = 0; i < c; i++) found += strf("\n  --device %d: %s", n + i, m.label(i).c_str());
        if (!w.empty()) why += strf("\n  %s: %s", m.name, w.c_str());
        n += c;
    }
    if (n) KIRA_FAIL("there is no graphics card %d, only:%s%s", device, found.c_str(), why.c_str());
    KIRA_FAIL("no usable graphics card%s", why.c_str());
}

void GpuTimes::add(const std::string & what, double t, size_t bytes) {
    Spent & p = spent[what];
    p.n++; p.bytes += bytes; p.t += t; p.most = vmax(p.most, t);
}
void GpuTimes::add(Queue q, double t, size_t bytes) { add(q == Q_UP ? "copy up" : q == Q_DOWN ? "copy down" : "copy in the main queue", t, bytes); }
void GpuTimes::add(KernelId k, int type, double t) {
    static const char * const names[KN_COUNT] = {"matvec", "gateup", "down", "act", "hcpost", "hcfin", "engram", "prep", "comp1", "comp2", "score",
                                                 "topk", "attn_p", "attn_v", "deq", "gather", "gemm", "rope", "fill", "add", "rows", "embed", "vnorm", "vqkv", "vattn"};
    add(k == KN_GEMM ? strf("gemm %d x 64", type) : type ? strf("%s %s", names[k], type_name(type)) : std::string(names[k]), t);
}
void GpuTimes::print() {
    std::vector<std::pair<double, std::string>> v;
    double all = 0;
    for (auto & p : spent) { v.push_back({-p.second.t, p.first}); all += p.second.t; }
    std::sort(v.begin(), v.end());
    fprintf(stderr, "GPU work %26s %10s %6s %10s %10s\n", "calls", "ms", "%", "us each", "longest");
    for (auto & x : v) {
        const Spent & p = spent.at(x.second);
        fprintf(stderr, "  %-24s %8llu %10.1f %6.1f %10.1f %10.1f", x.second.c_str(), (unsigned long long) p.n, p.t * 1e3, 100 * p.t / all, p.t * 1e6 / (double) p.n, p.most * 1e6);
        if (p.bytes) fprintf(stderr, "   %.1f GB/s", (double) p.bytes / 1e9 / p.t);
        fprintf(stderr, "\n");
    }
    spent.clear();
}
