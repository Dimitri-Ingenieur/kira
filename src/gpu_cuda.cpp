// SPDX-License-Identifier: Apache-2.0
// The GPU side on NVIDIA hardware.  It talks to the driver alone: libcuda.so.1 is loaded when it is there, so the program starts
// without it, too.  The kernels come as PTX (gpu_cuda_kernels.cpp), which the driver translates for the card: once for all cards
// and once for those with the tensor cores of Ampere and its successors.
#include "gpu.h"
#include "pool.h"
#include <dlfcn.h>
#include <vector>

__asm__(".pushsection .rodata\nkira_ptx: .incbin \"build/kernels.ptx\"\n.byte 0\nkira_ptx80: .incbin \"build/kernels80.ptx\"\n.byte 0\n.popsection");
extern "C" __attribute__((visibility("hidden"))) const char kira_ptx[], kira_ptx80[];

// The part of NVIDIA's cuda.h that is needed here, see docs.nvidia.com/cuda/cuda-driver-api
typedef int CUresult, CUdevice;
typedef unsigned long long CUdeviceptr;
typedef struct CUctx_st * CUcontext;
typedef struct CUmod_st * CUmodule;
typedef struct CUfunc_st * CUfunction;
typedef struct CUstream_st * CUstream;
typedef struct CUevent_st * CUevent;
enum { CUDA_ERROR_NO_DEVICE = 100, CUDA_ERROR_NOT_READY = 600 };
enum { CU_CTX_SCHED_SPIN = 1, CU_STREAM_NON_BLOCKING = 1, CU_EVENT_DISABLE_TIMING = 2 };
enum { CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76 };
enum { CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM = 91 };
enum { CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0 };
enum { CU_JIT_ERROR_LOG_BUFFER = 5, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6 };
#define CUDA_API(F) \
    F(cuInit, (unsigned)) F(cuGetErrorString, (CUresult, const char **)) \
    F(cuDeviceGetCount, (int *)) F(cuDeviceGet, (CUdevice *, int)) F(cuDeviceGetName, (char *, int, CUdevice)) \
    F(cuDeviceGetAttribute, (int *, int, CUdevice)) F(cuDeviceTotalMem_v2, (size_t *, CUdevice)) \
    F(cuDevicePrimaryCtxSetFlags, (CUdevice, unsigned)) F(cuDevicePrimaryCtxRetain, (CUcontext *, CUdevice)) F(cuCtxSetCurrent, (CUcontext)) \
    F(cuModuleLoadDataEx, (CUmodule *, const void *, unsigned, int *, void **)) F(cuModuleGetFunction, (CUfunction *, CUmodule, const char *)) \
    F(cuFuncGetAttribute, (int *, int, CUfunction)) \
    F(cuLaunchKernel, (CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void **, void **)) \
    F(cuMemGetInfo_v2, (size_t *, size_t *)) F(cuMemAlloc_v2, (CUdeviceptr *, size_t)) F(cuMemFree_v2, (CUdeviceptr)) \
    F(cuMemHostAlloc, (void **, size_t, unsigned)) F(cuMemFreeHost, (void *)) \
    F(cuMemHostRegister_v2, (void *, size_t, unsigned)) F(cuMemHostUnregister, (void *)) \
    F(cuMemcpyAsync, (CUdeviceptr, CUdeviceptr, size_t, CUstream)) \
    F(cuStreamCreate, (CUstream *, unsigned)) F(cuStreamDestroy_v2, (CUstream)) F(cuStreamSynchronize, (CUstream)) \
    F(cuStreamWaitEvent, (CUstream, CUevent, unsigned)) \
    F(cuEventCreate, (CUevent *, unsigned)) F(cuEventDestroy_v2, (CUevent)) F(cuEventRecord, (CUevent, CUstream)) F(cuEventQuery, (CUevent))
static struct {
#define F(name, args) CUresult (*name) args;
    CUDA_API(F)
#undef F
} cu;
static const char * cu_text(CUresult e) { const char * s = nullptr; (void) cu.cuGetErrorString(e, &s); return s ? s : "unknown error"; }
#define CCHK(call) do { const CUresult e_ = cu.call; if (e_) KIRA_FAIL("%s failed: %s (%s:%d)", #call, cu_text(e_), __FILE__, __LINE__); } while (0)

static std::vector<CUdevice> cards;                          // those that can run the kernels
static int cuda_arch(CUdevice dev) {                         // 61 for sm_61
    int major = 0, minor = 0;
    CCHK(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CCHK(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    return 10 * major + minor;
}
static std::string cuda_name(CUdevice dev) {
    char n[256] = "";
    int sms = 0;
    size_t mem = 0;
    CCHK(cuDeviceGetName(n, sizeof n, dev));
    CCHK(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    CCHK(cuDeviceTotalMem_v2(&mem, dev));
    return strf("%s%s (sm_%d, %d SMs, %.1f GB)", strncmp(n, "NVIDIA", 6) ? "NVIDIA " : "", n, cuda_arch(dev), sms, (double) mem / 1e9);
}

class CudaGpu : public Gpu {
    static constexpr int NEV = 2048;
    // Context and kernels of a card stay until the process ends, so that the next engine finds them.
    struct Kernel { CUfunction f = nullptr; int most = 0; };
    struct Card { CUcontext ctx = nullptr; CUmodule mod = nullptr; int sms = 0; bool ampere = false; std::vector<std::string> names; Kernel k[KN_COUNT][64], k80[KN_COUNT][64]; };
    Card & c;
    CUstream st[Q_COUNT];
    std::vector<CUevent> evs;
    u64 next = 1;
    std::string label;
    GpuTimes times;
    int same_address = 0;                                      // kernels find registered memory where the CPU does
    std::map<void *, size_t> registered;                       // from alloc_host

    static Card & card(int d) {
        static std::vector<Card *> all(cards.size());
        if (all[(size_t) d]) return *all[(size_t) d];
        std::unique_ptr<Card> n(new Card);
        const CUdevice dev = cards[(size_t) d];
        n->ampere = vmin<i64>(cuda_arch(dev), env_int("KIRA_CUDA_ARCH", 1000)) >= 80;           // =60: for comparisons
        const char * const ptx = n->ampere ? kira_ptx80 : kira_ptx;
        CCHK(cuDeviceGetAttribute(&n->sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
        (void) cu.cuDevicePrimaryCtxSetFlags(dev, CU_CTX_SCHED_SPIN);         // the engine polls anyway
        CCHK(cuDevicePrimaryCtxRetain(&n->ctx, dev));
        CCHK(cuCtxSetCurrent(n->ctx));
        std::vector<char> log(8192, 0);
        int opt[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
        void * val[] = {log.data(), (void *) (log.size() - 1)};
        const double t0 = now_s();
        const CUresult e = cu.cuModuleLoadDataEx(&n->mod, ptx, 2, opt, val);
        if (e) KIRA_FAIL("the NVIDIA driver cannot translate the GPU kernels: %s\n%s", cu_text(e), log.data());
        if (now_s() - t0 > 1) KIRA_LOG("The NVIDIA driver translated the GPU kernels for this card (%.0f s); it keeps them for the next start.", now_s() - t0);
        for (const char * p = ptx; (p = strstr(p, ".entry ")); p += 7) n->names.emplace_back(p + 7, strcspn(p + 7, "("));
        return *(all[(size_t) d] = n.release());
    }
    // C++ names: k_act is _ZN5cudak5k_actE7ActArgs, k_down<16, false> is _ZN5cudak6k_downILi16ELb0EEEv8DownArgs
    Kernel find(const char * k, int type) {
        const std::string n(k + 1, strcspn(k + 1, "<)")), want = k[1 + n.size()] == '<' ? strf("%sILi%dE", n.c_str(), type) : n + "E";
        Kernel r;
        for (auto & s : c.names) if (s.find(want) != std::string::npos) {
            CCHK(cuModuleGetFunction(&r.f, c.mod, s.c_str()));
            CCHK(cuFuncGetAttribute(&r.most, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, r.f));
        }
        KIRA_CHECK(r.f, "the program has no GPU kernel %s for type %d", n.c_str(), type);
        return r;
    }
    struct Dim { int x, y = 1, z = 1; };
    void start(Kernel & f, const char * name, int type, Dim groups, Dim lanes, const void * args) {
        if (!f.f) f = find(name, type);
        KIRA_CHECK(lanes.x * lanes.y * lanes.z <= f.most, "the GPU kernel %s can run with %d lanes per group on this card, not with %d", name, f.most, lanes.x * lanes.y * lanes.z);
        void * par[] = {(void *) args};
        CCHK(cuLaunchKernel(f.f, (u32) groups.x, (u32) groups.y, (u32) groups.z, (u32) lanes.x, (u32) lanes.y, (u32) lanes.z, 0, st[at], par, nullptr));
    }
    // The kernels of kernels80.inl, if they suit the launch.  How they cut the work was measured with 188 SMs.
    bool spread(KernelId k, int type, bool il, int n, const void * args) {
        Kernel * f = c.k80[k];
        if (k == KN_MATVEC) {
            const MatvecArgs & a = *(const MatvecArgs *) args;
            const int s = n * 8 <= c.sms ? 8 : 4;               // slices of a panel; matrices with many panels are better off with whole ones
            if (!il || a.rope_mod || a.grp_panels || a.nb > 20 || n * s > c.sms) return false;
            start(f[type], "(a_matvec<", type, {n, s}, {64 / s, a.nb}, args);
        } else if (k == KN_GATEUP) {
            const GateUpArgs & a = *(const GateUpArgs *) args;
            if (a.mode || a.nb > 20) return false;
            start(f[type], "(a_gateup<", type, {n, 4}, {16, 2 * (il ? a.nb : (a.nb + 1) / 2)}, args);
        } else if (k == KN_DOWN) {
            const DownArgs & a = *(const DownArgs *) args;
            const int nt = n / a.panels, blocks = (a.first[nt] * a.nb + nt - 1) / nt;
            if (il) return false;
            start(f[type], "(a_down<", type, {n, 2}, {32, vmin(32, vmax(1, (blocks + 1) / 2))}, args);
        } else if (k == KN_ATTN_P || k == KN_ATTN_V) {
            const AttnArgs & a = *(const AttnArgs *) args;
            const int m = n / (a.n_head / 4) / (k == KN_ATTN_V ? a.n_kv / 128 : 1);
            if (a.n_head % 8 || a.n_kv % 128) return false;
            const int even = a.n_head & -a.n_head;              // so many heads in a group come out even, whatever their number
            // the more tokens there are, the larger the groups can be, and large ones load less twice
            if (k == KN_ATTN_V) {
                const int d = m <= 32 ? 32 : 128, h = vmin(m <= 2 ? 8 : m <= 32 ? 16 : 64, even);
                start(f[0], "(a_values)", 0, {a.n_kv / d, a.n_head / h, m}, {d / 8, m <= 2 ? 32 : m <= 32 ? 16 : 1, h / 8}, args);
            } else {
                const int q = m <= 2 ? 16 : 32, h = vmin(q, even);
                start(f[0], "(a_scores)", 0, {(a.kmax + q - 1) / q, a.n_head / h, m}, {m <= 2 ? 16 : 8, q / 4, h / 8}, args);
                start(f[1], "(a_softmax)", 0, {a.n_head / 4, m}, {128}, args);
            }
        } else if (k == KN_HCFIN) {
            const int g = (((const HcFinArgs *) args)->D + 511) / 512 + 1;
            if (n * g > c.sms) return false;
            start(f[0], "(a_hcfin)", 0, {g, n}, {128}, args);
        } else if (k == KN_GEMM) {
            const GemmArgs & a = *(const GemmArgs *) args;
            int t = 1;                                          // 16 * t tokens per group
            while (t < 16 && 16 * t < a.n_tok) t *= 2;
            start(f[t], "(a_gemm<", t, {(a.w2 ? 2 : 1) * a.panels * ((a.n_tok + 16 * t - 1) / (16 * t))}, {512}, args);
        } else return false;
        return true;
    }
    void here() { CCHK(cuCtxSetCurrent(c.ctx)); }              // each thread has a current context of its own
    void sync() { for (auto & s : st) CCHK(cuStreamSynchronize(s)); }
    double begin_timed() { if (!times.on) return 0; sync(); return now_s(); }
    double end_timed(double t0) { sync(); return now_s() - t0; }
public:
    explicit CudaGpu(int d) : c(card(d)), label(cuda_name(cards[(size_t) d])) {
        here();
        for (auto & s : st) CCHK(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
        evs.resize(NEV);
        for (auto & e : evs) CCHK(cuEventCreate(&e, CU_EVENT_DISABLE_TIMING));
        (void) cu.cuDeviceGetAttribute(&same_address, CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM, cards[(size_t) d]);
    }
    ~CudaGpu() override {
        if (times.on) times.print();
        (void) cu.cuCtxSetCurrent(c.ctx);
        for (auto & s : st) { (void) cu.cuStreamSynchronize(s); (void) cu.cuStreamDestroy_v2(s); }
        for (auto & e : evs) (void) cu.cuEventDestroy_v2(e);
    }
    std::string name() const override { return label; }
    void profile(bool on) override { if (times.on && !on) times.print(); times.on = on; }
    bool real() const override { return true; }
    bool tensor_cores() const override { return c.ampere; }
    int waves() const override { return c.sms * 4; }           // one for each scheduler of a multiprocessor; more of them do not help
    size_t mem_free() override { here(); size_t f = 0, t = 0; CCHK(cuMemGetInfo_v2(&f, &t)); return f; }
    void * alloc(size_t n) override {
        here();
        CUdeviceptr p = 0;
        const CUresult e = cu.cuMemAlloc_v2(&p, vmax<size_t>(n, 1));
        if (e) KIRA_FAIL("cuMemAlloc of %.1f MB failed: %s (%.1f MB are free on the card)", (double) n / 1e6, cu_text(e), (double) mem_free() / 1e6);
        return (void *) p;
    }
    void release(void * p) override { if (p) { here(); (void) cu.cuMemFree_v2((CUdeviceptr) p); } }
    // Behind an IOMMU copies are nearly twice as fast from huge pages as from the small ones that cuMemHostAlloc takes.
    void * alloc_host(size_t n) override {
        here();
        void * p = same_address && n >= (size_t) 2 << 20 ? numa_alloc(n, -1) : nullptr;
        if (p && pin(p, n)) { registered[p] = n; return p; }
        numa_release(p, n);
        CCHK(cuMemHostAlloc(&p, vmax<size_t>(n, 1), 0));
        return p;
    }
    void release_host(void * p) override {
        if (!p) return;
        here();
        for (auto & s : st) (void) cu.cuStreamSynchronize(s);
        const auto r = registered.find(p);
        if (r == registered.end()) { (void) cu.cuMemFreeHost(p); return; }
        unpin(p);
        numa_release(p, r->second);
        registered.erase(r);
    }
    bool pin(void * p, size_t n) override { here(); return cu.cuMemHostRegister_v2(p, n, 0) == 0; }
    void unpin(void * p) override { here(); (void) cu.cuMemHostUnregister(p); }
    void copy(Queue q, void * d, const void * s, size_t n) override {
        here();
        const double t0 = begin_timed();
        CCHK(cuMemcpyAsync((CUdeviceptr) d, (CUdeviceptr) s, n, st[q]));
        if (times.on) times.add(q, end_timed(t0), n);
    }
    u64 mark(Queue q) override {
        here();
        const u64 id = next;
        if (id > NEV) wait(id - NEV);                    // the slot must be free before it is used again
        next++;
        CCHK(cuEventRecord(evs[id % NEV], st[q]));
        return id;
    }
    bool done(u64 id) override {
        if (id + NEV <= next - 1) return true;           // recycled, hence finished
        here();
        const CUresult e = cu.cuEventQuery(evs[id % NEV]);
        if (e == CUDA_ERROR_NOT_READY) return false;
        if (e) KIRA_FAIL("cuEventQuery failed: %s", cu_text(e));
        return true;
    }
    void hold(Queue q, u64 id) override { if (!done(id)) CCHK(cuStreamWaitEvent(st[q], evs[id % NEV], 0)); }
    void finish(Queue q) override { here(); CCHK(cuStreamSynchronize(st[q])); }
    void launch(KernelId k, int type, bool il, u32 groups, u32 lanes, const void * args) override {
        const char * name = nullptr;
#define GO(K, A) name = #K
#include "dispatch.inl"
#undef GO
        here();
        const double t0 = begin_timed();
        if (!c.ampere || !spread(k, type, il, (int) groups, args)) start(c.k[k][type], name, type, {(int) groups}, {(int) lanes}, args);
        if (times.on) times.add(k, type, end_timed(t0));
    }
};

static std::string cuda_load() {                             // finds the cards; returns what is in the way of others, or why there are none
    void * h = dlopen("libcuda.so.1", RTLD_NOW);
    if (!h) return "the driver's library is missing (libcuda.so.1)";
#define F(name, args) if (!(cu.name = (decltype(cu.name)) dlsym(h, #name))) return "the driver is too old (" #name " is missing)";
    CUDA_API(F)
#undef F
    int n = 0;
    const CUresult e = cu.cuInit(0);
    if (e && e != CUDA_ERROR_NO_DEVICE) return strf("the driver does not start: %s", cu_text(e));
    if (!e) CCHK(cuDeviceGetCount(&n));
    if (!n) return "none found (does nvidia-smi list it? is it hidden by CUDA_VISIBLE_DEVICES?)";
    const int least = atoi(strstr(kira_ptx, ".target sm_") + 11);
    std::string old;
    for (int i = 0; i < n; i++) {
        CUdevice dev;
        CCHK(cuDeviceGet(&dev, i));
        if (cuda_arch(dev) >= least) cards.push_back(dev); else old += (old.empty() ? "" : ", ") + cuda_name(dev);
    }
    return old.empty() ? "" : strf("%s: too old, the kernels need sm_%d or newer", old.c_str(), least);
}
static int cuda_count(std::string & why) {
    static const std::string bad = [] { try { return cuda_load(); } catch (const std::exception & e) { return std::string(e.what()); } }();
    why = bad;
    return (int) cards.size();
}
static std::string cuda_label(int d) { return cuda_name(cards[(size_t) d]); }
static std::unique_ptr<Gpu> cuda_open(int d) { return std::unique_ptr<Gpu>(new CudaGpu(d)); }
GpuMaker gpu_cuda() { return {"NVIDIA", cuda_count, cuda_label, cuda_open}; }
