// SPDX-License-Identifier: Apache-2.0
// The GPU side on AMD hardware (compiled as HIP, see the Makefile).
#include "gpu.h"
#include "pool.h"
#include <hip/hip_runtime.h>
#include <iterator>
#include <map>
#include <sstream>
#include <vector>

#define KIRA_TABLE static __constant__ const
#define DEV __device__ __forceinline__
#define KERNEL(n) __global__ __attribute__((amdgpu_flat_work_group_size(1, n)))   // a small limit frees registers
#define SHARED __shared__
#define BARRIER() __syncthreads()
#define TID ((int) threadIdx.x)
#define GID ((int) blockIdx.x)
#define WAVE() ((int) (__builtin_amdgcn_readfirstlane(threadIdx.x) >> 6))     // the same for all lanes of a wave, and known to be
#define CP(T) const __attribute__((address_space(4))) T *                      // constant address space: scalar loads
#define TO_CP(T, p) ((const __attribute__((address_space(4))) T *) (p))
#define KIRA_PRAGMA(x) _Pragma(#x)
#define UNROLL(n) KIRA_PRAGMA(unroll)
#define EXPF __expf_fast
#define SQRTF __builtin_sqrtf
#define RCPF(x) __builtin_amdgcn_rcpf(x)
#define INFINITY_ __builtin_inff()
#define ATOMIC_INC(p) atomicAdd((p), 1u)
#define OPAQUE(x) __asm__("" : "+v"(x))
#define LOADED(v) loaded(v)

namespace hipk {
__device__ __forceinline__ float h2f(unsigned short h) { union { unsigned short u; _Float16 f; } c; c.u = h; return (float) c.f; }
__device__ __forceinline__ unsigned short f2h(float f) { union { unsigned short u; _Float16 f; } c; c.f = (_Float16) f; return c.u; }
__device__ __forceinline__ int min_(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ unsigned PERM(unsigned hi, unsigned lo, unsigned sel) { return __builtin_amdgcn_perm(hi, lo, sel); }
__device__ __forceinline__ float __expf_fast(float x) { return __builtin_expf(x); }
typedef _Float16 half2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float DOT2(unsigned a, unsigned b, float s) {
    union { unsigned u; half2 h; } x, y;
    x.u = a; y.u = b;
#if __has_builtin(__builtin_amdgcn_fdot2)
    return __builtin_amdgcn_fdot2(x.h, y.h, s, false);
#else                                                     // gfx900 and the first RDNA cards lack the instruction
    return __builtin_fmaf((float) x.h.y, (float) y.h.y, __builtin_fmaf((float) x.h.x, (float) y.h.x, s));
#endif
}
typedef unsigned v4u_ __attribute__((vector_size(16), aligned(4)));
// eight and not more: kernels with groups of 1024 lanes have 64 registers
__device__ __forceinline__ void loaded(v4u_ (&v)[8]) { __asm__ volatile("" : "+v"(v[0]), "+v"(v[1]), "+v"(v[2]), "+v"(v[3]), "+v"(v[4]), "+v"(v[5]), "+v"(v[6]), "+v"(v[7])); }
#ifdef __GFX9__
constexpr int WAVE_LANES = 64;                            // GCN and CDNA
#else
constexpr int WAVE_LANES = 32;                            // RDNA: HIP does not support its waves of 64 lanes
#endif
struct Wide {
    unsigned v[64 / WAVE_LANES];
    __device__ __forceinline__ Wide() {}
    __device__ __forceinline__ Wide(const unsigned * p, int n) {      // n words, a power of two up to 64
        UNROLL(2) for (int i = 0; i < 64 / WAVE_LANES; i++) v[i] = p[(threadIdx.x % WAVE_LANES + i * WAVE_LANES) & (n - 1)];
    }
    __device__ __forceinline__ unsigned operator[](int i) const { return __builtin_amdgcn_readlane(v[i / WAVE_LANES], i % WAVE_LANES); }
};
#include "kernels.inl"
}  // namespace hipk

#define HCHK(call) do { hipError_t e_ = (call); if (e_ != hipSuccess) KIRA_FAIL("%s failed: %s (%s:%d)", #call, hipGetErrorString(e_), __FILE__, __LINE__); } while (0)

// Page-locked memory that kernels can use.  Each piece needs a free range of bus addresses, and the search for one takes a second
// when another program has left millions of small ones behind (see hip_count).  So the runtime is asked for large blocks only, and
// what one engine gives back serves the next one of the process.
class HostArena {
    struct Block { u8 * p; size_t n; std::map<size_t, size_t> gaps; };     // offset -> length; two gaps never touch
    static constexpr size_t LEAST = (size_t) 512 << 20;           // enough for the engine with its default sizes
    std::vector<Block> blocks;
    std::map<void *, std::pair<size_t, size_t>> taken;            // address -> block, length
public:
    std::vector<std::pair<void *, size_t>> areas() const {
        std::vector<std::pair<void *, size_t>> v;
        for (auto & b : blocks) v.push_back({b.p, b.n});
        return v;
    }
    void * get(size_t n) {
        n = round_up(vmax<size_t>(n, 1), 4096);
        for (size_t b = 0;; b++) {
            if (b == blocks.size()) {
                void * p = nullptr;
                const size_t m = vmax(n, LEAST);
                HCHK(hipHostMalloc(&p, m, hipHostMallocCoherent));
                blocks.push_back({(u8 *) p, m, {{0, m}}});
            }
            auto & gaps = blocks[b].gaps;
            for (auto g = gaps.begin(); g != gaps.end(); ++g) if (g->second >= n) {
                const size_t at = g->first, left = g->second - n;
                gaps.erase(g);
                if (left) gaps[at + n] = left;
                taken[blocks[b].p + at] = {b, n};
                return blocks[b].p + at;
            }
        }
    }
    void put(void * p) {
        const auto t = taken.find(p);
        if (t == taken.end()) return;
        Block & b = blocks[t->second.first];
        const size_t at = (size_t) ((u8 *) p - b.p);
        size_t n = t->second.second;
        taken.erase(t);
        auto r = b.gaps.lower_bound(at);
        if (r != b.gaps.end() && r->first == at + n) { n += r->second; r = b.gaps.erase(r); }
        if (r != b.gaps.begin()) { const auto l = std::prev(r); if (l->first + l->second == at) { l->second += n; return; } }
        b.gaps[at] = n;
    }
};
static HostArena & host_arena() { static HostArena * a = new HostArena; return *a; }       // never destroyed: the runtime may go first

static hipDeviceProp_t props(int d) { hipDeviceProp_t p; HCHK(hipGetDeviceProperties(&p, d)); return p; }
static std::string describe(const hipDeviceProp_t & p) {       // the runtime counts the compute units of RDNA in pairs
    return strf("%s (%s, %d compute units, %.1f GB)", p.name, p.gcnArchName, p.multiProcessorCount * (p.warpSize == 32 ? 2 : 1), (double) p.totalGlobalMem / 1e9);
}
class HipGpu : public Gpu {
    static constexpr int NEV = 2048;
    const int dev;
    const hipDeviceProp_t prop;
    hipStream_t st[Q_COUNT];
    std::vector<hipEvent_t> evs;
    u64 next = 1;
    GpuTimes times;
    double begin_timed() { if (!times.on) return 0; for (auto & s : st) HCHK(hipStreamSynchronize(s)); return now_s(); }
    double end_timed(double t0) { for (auto & s : st) HCHK(hipStreamSynchronize(s)); return now_s() - t0; }
    u64 sys(const char * what) const {                   // a number that the kernel tells about the card, 0 if it does not
        unsigned long long v = 0;
        FILE * f = fopen(strf("/sys/bus/pci/devices/%04x:%02x:%02x.0/%s", prop.pciDomainID, prop.pciBusID, prop.pciDeviceID, what).c_str(), "r");
        if (!f) return 0;
        if (fscanf(f, "%llu", &v) != 1) v = 0;
        fclose(f);
        return v;
    }
public:
    explicit HipGpu(int d) : dev(d), prop(props(d)) {
        HCHK(hipSetDevice(dev));
        (void) hipSetDeviceFlags(hipDeviceScheduleSpin);       // the engine polls anyway
        for (auto & s : st) HCHK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
        evs.resize(NEV);
        for (auto & e : evs) HCHK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
    }
    ~HipGpu() override {
        if (times.on) times.print();
        for (auto & s : st) { (void) hipStreamSynchronize(s); (void) hipStreamDestroy(s); }
        for (auto & e : evs) (void) hipEventDestroy(e);
    }
    std::string name() const override { return describe(prop); }
    void profile(bool on) override { if (times.on && !on) times.print(); times.on = on; }
    bool real() const override { return true; }
    // Four SIMD units per compute unit, and a wave of 64 lanes keeps one of them busy.  A pair of compute units of RDNA has four,
    // too; they are half as wide, but need two waves each, because an instruction there waits longer for the one before it.
    int waves() const override { return 4 * prop.multiProcessorCount; }
    // An APU takes its memory from the RAM, unless the firmware has set aside more for it than the kernel lets it take.
    bool in_ram() const override { return prop.integrated && sys("mem_info_vram_total") <= sys("mem_info_gtt_total"); }
    size_t mem_free() override {
        size_t f = 0, t = 0;
        if (hipMemGetInfo(&f, &t) != hipSuccess) f = sys("mem_info_vram_total") - sys("mem_info_vram_used");       // old kernels
        if (!in_ram()) return f;
        const u64 av = mem_available(), keep = (u64) 9 << 30;      // for the system and the rest of the program
        return vmin<u64>(f, av > keep ? av - keep : 0);
    }
    void * alloc(size_t n) override { void * p = nullptr; HCHK(hipMalloc(&p, n)); return p; }
    void release(void * p) override { if (p) (void) hipFree(p); }
    void * alloc_host(size_t n) override { return host_arena().get(n); }
    void release_host(void * p) override {
        if (!p) return;
        for (auto & s : st) (void) hipStreamSynchronize(s);       // as hipHostFree does
        host_arena().put(p);
    }
    size_t pin_limit() override {                        // the kernel lets a GPU map about half of the RAM unless told otherwise
        const u64 total = sys("mem_info_gtt_total"), used = sys("mem_info_gtt_used");
        return !total ? ~(size_t) 0 : total > used ? total - used : 0;
    }
    bool pin(void * p, size_t n) override { return hipSetDevice(dev) == hipSuccess && hipHostRegister(p, n, hipHostRegisterDefault) == hipSuccess; }      // comes from a thread of its own
    void unpin(void * p) override { (void) hipHostUnregister(p); }
    size_t hold_memory() override {
        void * p = alloc(4096), * h = alloc_host(4096);  // what the runtime allocates for a queue comes with its first use
        const FillArgs a = {(float *) p, 1024};
        for (int i = 0; i < KIRA_LANES; i++) { on((Queue) (Q_MAIN + i)); run(KN_FILL, 1, 64, a); (void) mark(at); }
        on(Q_MAIN);
        for (Queue q : {Q_UP, Q_DOWN}) { copy(q, q == Q_UP ? p : h, q == Q_UP ? h : p, 4096); (void) mark(q); }
        for (auto & s : st) HCHK(hipStreamSynchronize(s));
        release(p);
        release_host(h);
        auto v = gpu_areas((size_t) 256 << 20);          // larger ones lie on huge pages
        for (auto & a : host_arena().areas()) if (huge_bytes(a.first, a.second) < a.second) v.push_back(a);
        static size_t held = 0;                          // once is enough for the process, the runtime keeps its memory
        if (!held) held = hold_pages(v);
        return held;
    }
    void copy(Queue q, void * d, const void * s, size_t n) override {
        const double t0 = begin_timed();
        HCHK(hipMemcpyAsync(d, s, n, hipMemcpyDefault, st[q]));
        if (times.on) times.add(q, end_timed(t0), n);
    }
    u64 mark(Queue q) override {
        const u64 id = next;
        if (id > NEV) wait(id - NEV);                    // the slot must be free before it is used again
        next++;
        HCHK(hipEventRecord(evs[id % NEV], st[q]));
        return id;
    }
    bool done(u64 id) override {
        if (id + NEV <= next - 1) return true;           // recycled, hence finished
        const hipError_t e = hipEventQuery(evs[id % NEV]);
        if (e == hipErrorNotReady) return false;
        HCHK(e);
        return true;
    }
    void hold(Queue q, u64 id) override { if (!done(id)) HCHK(hipStreamWaitEvent(st[q], evs[id % NEV], 0)); }
    void finish(Queue q) override { HCHK(hipStreamSynchronize(st[q])); }
    void launch(KernelId k, int type, bool il, u32 groups, u32 lanes, const void * args) override {
        using namespace hipk;
        const hipStream_t s = st[at];
        const double t0 = begin_timed();
#define UNPAREN(...) __VA_ARGS__
#define GO(K, A) UNPAREN K<<<groups, lanes, 0, s>>>(*(const A *) args)
#include "dispatch.inl"
#undef GO
        const hipError_t e = hipPeekAtLastError();
        if (e != hipSuccess) KIRA_FAIL("starting GPU kernel %d failed: %s", (int) k, hipGetErrorString(e));
        if (times.on) times.add(k, type, end_timed(t0));
    }
};

// Whether this program holds code for a card that calls itself gfx906:sramecc+:xnack-, for example.  Code for gfx906 runs there
// and code for gfx906:xnack-, but not code for gfx906:xnack+.  gfx11-generic passes for every gfx11, the runtime knows better.
static bool has_code(const std::string & card) {
    std::istringstream targets(KIRA_HIP_TARGETS);
    for (std::string t, part; targets >> t;) {
        std::istringstream parts(t);
        bool fits = true;
        while (std::getline(parts, part, ':'))
            fits &= part.find("-generic") == std::string::npos ? (":" + card + ":").find(":" + part + ":") != std::string::npos : !card.compare(0, part.find('-'), part, 0, part.find('-'));
        if (fits) return true;
    }
    return false;
}
static std::vector<int> hip_cards(std::string & why) {      // the usable ones, by their numbers in the runtime
    std::vector<int> v;
    // Page-lock memory in one piece.  The runtime would use shared virtual memory otherwise, with a bus address for every 4 KB.
    // Behind an IOMMU the kernel keeps these for hours after the program has ended, 20 million of them, and looks through them
    // for each larger piece that any program asks for: 13 seconds instead of one until the runtime has started.
    setenv("HSA_USE_SVM", "0", 0);
    int n = 0;
    if (hipInit(0) != hipSuccess || hipGetDeviceCount(&n) != hipSuccess || n < 1) {
        why = "none found (does rocminfo list it? your user must be in the groups render and video)";
        return v;
    }
    std::string all, others;
    for (int d = 0; d < n; d++) {
        const hipDeviceProp_t p = props(d);
        const std::string card = p.gcnArchName, gfx = " " + card.substr(0, card.find(':'));
        if ((all + " ").find(gfx + " ") == std::string::npos) all += gfx;
        if (has_code(card)) v.push_back(d); else others += strf("%s%s is a %s", others.empty() ? "" : ", ", p.name, p.gcnArchName);
    }
    if (!others.empty()) why = strf("%s, but this program was built for %s: make GPU=\"%s\"", others.c_str(), KIRA_HIP_TARGETS, all.c_str() + 1);
    return v;
}
static int hip_count(std::string & why) { return (int) hip_cards(why).size(); }
static std::string hip_label(int i) { std::string w; return describe(props(hip_cards(w)[(size_t) i])); }
static std::unique_ptr<Gpu> hip_open(int i) { std::string w; return std::unique_ptr<Gpu>(new HipGpu(hip_cards(w)[(size_t) i])); }
GpuMaker gpu_hip() { return {"AMD", hip_count, hip_label, hip_open}; }
