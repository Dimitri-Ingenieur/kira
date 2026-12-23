// SPDX-License-Identifier: Apache-2.0
// Runs the GPU kernels on the CPU: every lane is a fiber, a barrier is a switch to the next lane.
#include "gpu.h"
#include "pool.h"
#include <atomic>
#include <functional>
#include <numeric>
#include <sys/mman.h>
#include <thread>
#include <vector>
#if defined(KIRA_UCONTEXT) || !(defined(__x86_64__) || defined(__aarch64__))
#include <ucontext.h>
#undef KIRA_UCONTEXT
#define KIRA_UCONTEXT 1
#endif

namespace emu {
constexpr size_t STACK = 64 << 10;
// kira_fiber_switch leaves the state of the caller in *save and goes on where `to` was left; new_fiber makes a state that starts f
#if KIRA_UCONTEXT         // slow, but every Linux has it
static void kira_fiber_switch(void ** save, void * to) {
    ucontext_t me;
    *save = &me;
    swapcontext(&me, (ucontext_t *) to);
}
static void * new_fiber(u8 * stack, void (*f)()) {
    ucontext_t * c = (ucontext_t *) (stack + STACK) - 1;
    getcontext(c);
    c->uc_stack.ss_sp = stack;
    c->uc_stack.ss_size = (size_t) ((u8 *) c - stack);
    c->uc_link = nullptr;
    makecontext(c, f, 0);
    return c;
}
#elif defined(__aarch64__)
extern "C" void kira_fiber_switch(void ** save, void * to);
__asm__(R"(
    .text
    .globl kira_fiber_switch
    .type kira_fiber_switch, %function
kira_fiber_switch:
    sub sp, sp, #160
    stp x19, x20, [sp]
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]
    mov x9, sp
    str x9, [x0]
    mov sp, x1
    ldp x19, x20, [sp]
    ldp x21, x22, [sp, #16]
    ldp x23, x24, [sp, #32]
    ldp x25, x26, [sp, #48]
    ldp x27, x28, [sp, #64]
    ldp x29, x30, [sp, #80]
    ldp d8, d9, [sp, #96]
    ldp d10, d11, [sp, #112]
    ldp d12, d13, [sp, #128]
    ldp d14, d15, [sp, #144]
    add sp, sp, #160
    ret
    .size kira_fiber_switch, .-kira_fiber_switch
)");
static void * new_fiber(u8 * stack, void (*f)()) {
    void ** s = (void **) (stack + STACK - 160);
    s[10] = nullptr;              // x29: no frame above
    s[11] = (void *) f;           // x30
    return s;
}
#else
extern "C" void kira_fiber_switch(void ** save, void * to);
__asm__(R"(
    .text
    .globl kira_fiber_switch
    .type kira_fiber_switch, @function
kira_fiber_switch:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, (%rdi)
    movq %rsi, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    ret
    .size kira_fiber_switch, .-kira_fiber_switch
)");
static void * new_fiber(u8 * stack, void (*f)()) {
    void ** s = (void **) (stack + STACK - 64);
    *--s = nullptr;               // keeps the stack 16-byte aligned at the entry
    *--s = (void *) f;
    return s - 6;
}
#endif

constexpr int MAXLANE = 1024;
struct Group {               // one per OS thread
    u8 * stacks = nullptr;
    void * sp[MAXLANE], * home = nullptr;
    bool fin[MAXLANE];
    int lane = 0, gid = 0;
    const std::function<void()> * fn = nullptr;
    ~Group() { if (stacks) munmap(stacks, STACK * MAXLANE); }
};
static thread_local Group G;
static void leave() { kira_fiber_switch(&G.sp[G.lane], G.home); }
static void entry() {
    (*G.fn)();
    G.fin[G.lane] = true;
    leave();
    abort();
}
static void run_group(int gid, int lanes, const std::function<void()> & fn) {
    if (!G.stacks) {
        G.stacks = (u8 *) mmap(nullptr, STACK * MAXLANE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        KIRA_ASSERT(G.stacks != MAP_FAILED);
    }
    G.gid = gid;
    G.fn = &fn;
    for (int i = 0; i < lanes; i++) {
        G.sp[i] = new_fiber(G.stacks + STACK * (size_t) i, entry);
        G.fin[i] = false;
    }
    // the order of the lanes between two barriers must not matter: 0 forward, 1 backward, 2 mixed, 3 changes with every group
    static const int order = (int) env_int("KIRA_EMU_ORDER", 0);
    int step = 1, at = 0;
    const int o = order == 3 ? gid % 3 : order;
    if (o == 1) { step = lanes - 1; at = lanes - 1; }
    if (o == 2) { for (step = lanes * 5 / 13 + 1; std::gcd(step, lanes) != 1; step++) {} at = lanes / 3; }
    for (bool more = true; more;) {
        more = false;
        for (int k = 0, i = at; k < lanes; k++, i = (i + step) % lanes) {
            if (G.fin[i]) continue;
            G.lane = i;
            kira_fiber_switch(&G.home, G.sp[i]);
            more |= !G.fin[i];
        }
    }
}
}  // namespace emu

#define DEV static inline __attribute__((always_inline))
#define KERNEL(n) static
#define SHARED static thread_local
#define BARRIER() emu::leave()
#define TID (emu::G.lane)
#define GID (emu::G.gid)
#define WAVE() (emu::G.lane >> 6)
#define CP(T) const T *
#define TO_CP(T, p) ((const T *) (p))
#define KIRA_PRAGMA(x) _Pragma(#x)
#define UNROLL(n)
#define EXPF __builtin_expf
#define SQRTF __builtin_sqrtf
#define RCPF(x) (1.0f / (x))
#define INFINITY_ __builtin_inff()
#define ATOMIC_INC(p) ((*(p))++)
#define OPAQUE(x)
#define LOADED(v)
namespace emuk {
static inline float h2f(unsigned short h) { return f16_to_f32(h); }
static inline unsigned short f2h(float f) { return f32_to_f16(f); }
static inline int min_(int a, int b) { return a < b ? a : b; }
static inline unsigned PERM(unsigned hi, unsigned lo, unsigned sel) {
    unsigned r = 0;
    for (int i = 0; i < 4; i++) { const unsigned s = (sel >> (8 * i)) & 7; r |= (((s < 4 ? lo >> (8 * s) : hi >> (8 * (s - 4))) & 255) << (8 * i)); }
    return r;
}
static inline float DOT2(unsigned a, unsigned b, float s) {
    return __builtin_fmaf(h2f((unsigned short) (a >> 16)), h2f((unsigned short) (b >> 16)), __builtin_fmaf(h2f((unsigned short) a), h2f((unsigned short) b), s));
}
struct Wide {
    const unsigned * p = nullptr;
    Wide() {}
    Wide(const unsigned * q, int) : p(q) {}
    unsigned operator[](int i) const { return p[i]; }
};
#undef DEV
#define DEV inline __attribute__((always_inline))
#include "kernels.inl"
}  // namespace emuk

class EmuGpu : public Gpu {
    int nt;
    u64 ev = 0;
    std::atomic<i64> used{0};
public:
    explicit EmuGpu(int threads) : nt(threads > 0 ? threads : (int) std::thread::hardware_concurrency()) {}
    std::string name() const override { return strf("emulation on %d CPU threads", nt); }
    bool real() const override { return false; }
    size_t mem_free() override { return (size_t) env_int("KIRA_EMU_VRAM_MB", 2048) << 20; }
    void * get(size_t n) {   // guard bytes around the block show writes out of bounds
        u8 * p = (u8 *) aligned_alloc(256, round_up(n + 512, 256));
        KIRA_CHECK(p, "out of memory");
        memset(p, 0xA5, 256);
        memcpy(p, &n, sizeof n);
        memset(p + 256 + n, 0xA5, 256);
        memset(p + 256, 0x7f, n);                    // uninitialised memory reads as NaN
        return p + 256;
    }
    void put(void * q) {
        if (!q) return;
        u8 * p = (u8 *) q - 256;
        size_t n;
        memcpy(&n, p, sizeof n);
        for (int i = 8; i < 256; i++) KIRA_ASSERT(p[i] == 0xA5);
        for (int i = 0; i < 256; i++) KIRA_ASSERT(p[256 + n + (size_t) i] == 0xA5);
        free(p);
    }
    void * alloc(size_t n) override { return get(n); }
    void release(void * p) override { put(p); }
    void * alloc_host(size_t n) override { return get(n); }
    void release_host(void * p) override { put(p); }
    size_t pin_limit() override { const i64 mb = env_int("KIRA_EMU_PIN_MB", -1); return mb < 0 ? ~(size_t) 0 : (size_t) mb << 20; }
    bool pin(void *, size_t) override { return true; }
    void unpin(void *) override {}
    void copy(Queue, void * d, const void * s, size_t n) override { memcpy(d, s, n); }
    u64 mark(Queue) override { return ++ev; }
    bool done(u64) override { return true; }
    void hold(Queue, u64) override {}
    void finish(Queue) override {}
    void go(u32 groups, u32 lanes, const std::function<void()> & fn) {
        KIRA_ASSERT(lanes <= (u32) emu::MAXLANE);
        std::atomic<u32> next{0};
        auto work = [&] { for (u32 g; (g = next.fetch_add(1)) < groups;) emu::run_group((int) g, (int) lanes, fn); };
        const int n = (int) vmin<u32>((u32) nt, groups);
        std::vector<std::thread> th;
        for (int i = 1; i < n && groups * lanes > 2048; i++) th.emplace_back([&] { unpin_thread(); work(); });      // the self test calls from a pinned thread
        work();
        for (auto & t : th) t.join();
    }
    void launch(KernelId k, int type, bool il, u32 groups, u32 lanes, const void * args) override {
        using namespace emuk;
#define UNPAREN(...) __VA_ARGS__
#define GO(K, A) go(groups, lanes, [args] { UNPAREN K(*(const A *) args); })
#include "dispatch.inl"
#undef GO
    }
};
std::unique_ptr<Gpu> Gpu::open_emu(int threads) { return std::unique_ptr<Gpu>(new EmuGpu(threads)); }
