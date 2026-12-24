// SPDX-License-Identifier: Apache-2.0
// The GPU side on NVIDIA hardware: kernels.inl as PTX, which the driver translates for the card.  Compiled by plain clang without
// the CUDA SDK, so the few names that its headers would define are defined here.  gpu_cuda.cpp launches the kernels.
// Compiled twice: for sm_60, which all cards run, and for sm_80, whose tensor cores are in all newer cards, too.
//
// What is different from GCN (measured on Pascal):
//  - a wave is two warps of 32 lanes, and there are no scalar loads: of what all lanes want, each lane of a warp loads its share
//    and shuffles hand it round (Row, Wide)
//  - 16 bytes take no longer than 4, but only from an address that is a multiple of 16; and the compiler joins small loads only
//    where no inline assembly lies between them, so there is none here but for the tensor cores
//  - fp16 must be converted before anything is computed with it: better once for all lanes and tokens (Word)
#include "kernel_args.h"

#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))

#define KIRA_TABLE static __constant__ const
#define DEV __device__ inline __attribute__((always_inline))
// The second number: so many groups shall fit into the registers of a multiprocessor at the same time.  Without it the driver
// saves registers where it should not, and the loads of a lane go out one after the other.
#define KERNEL(n) __global__ __attribute__((launch_bounds(n, n == 1024 ? 1 : n == 64 ? 6 : 0)))
#define SHARED __shared__
#define BARRIER() __syncthreads()
#define TID ((int) __nvvm_read_ptx_sreg_tid_x())
#define GID ((int) __nvvm_read_ptx_sreg_ctaid_x())
#define WAVE() (TID >> 6)
#define CP(T) const T *
#define TO_CP(T, p) ((const T *) (p))
#define LD16(A, p) ld16<A>(p)
#define ST16(p, v) st16(p, v)
#define ROW(n) Row<n>
#define TO_ROW(n, p) Row<n>(p)
#define HEADS_WORDS(h, j) UNROLL(32) for (int j = 0; j < 32; j++) UNROLL(4) for (int h = 0; h < ATT_H; h++)      // the converted words need no registers for long
#define KIRA_PRAGMA(x) _Pragma(#x)
#define UNROLL(n) KIRA_PRAGMA(unroll)
#define EXPF exp_
#define SQRTF __builtin_sqrtf
#define RCPF(x) (1.0f / (x))
#define INFINITY_ __builtin_inff()
#define ATOMIC_INC(p) __nvvm_atom_add_gen_i((int *) (p), 1)
#define OPAQUE(x)
#define LOADED(v)

namespace cudak {
typedef unsigned v4a __attribute__((vector_size(16)));
typedef unsigned v2a __attribute__((vector_size(8)));
template <int A> DEV v4a ld16(const void * p) {
    if (A >= 16) return *(const v4a *) p;
    if (A == 8) { const v2a * q = (const v2a *) p, a = q[0], b = q[1]; const v4a r = {a[0], a[1], b[0], b[1]}; return r; }
    const v4a * q = (const v4a *) ((size_t) p & ~(size_t) 15), a = q[0], b = q[1];       // the two pieces that hold it
    const bool one = (size_t) p & 4, two = (size_t) p & 8;
    const unsigned c[5] = {two ? a[2] : a[0], two ? a[3] : a[1], two ? b[0] : a[2], two ? b[1] : a[3], two ? b[2] : b[0]};
    const v4a r = {one ? c[1] : c[0], one ? c[2] : c[1], one ? c[3] : c[2], one ? c[4] : c[3]};
    return r;
}
DEV void st16(void * p, v4a v) { *(v4a *) p = v; }
DEV float h2f(unsigned short h) { union { unsigned short u; __fp16 f; } c; c.u = h; return c.f; }
DEV unsigned short f2h(float f) { union { unsigned short u; __fp16 f; } c; c.f = f; return c.u; }
DEV int min_(int a, int b) { return a < b ? a : b; }
DEV unsigned PERM(unsigned hi, unsigned lo, unsigned sel) { const unsigned s = sel | sel >> 4; return __nvvm_prmt(lo, hi, (s & 0xff) | (s >> 8 & 0xff00)); }
DEV float exp_(float x) {   // as in the Cephes library; e^88 and e^-87 stand for all beyond them
    x = x > 88.0f ? 88.0f : x < -87.0f ? -87.0f : x;
    const float n = __builtin_floorf(x * 1.44269504088896341f + 0.5f), r = __builtin_fmaf(n, 2.12194440e-4f, __builtin_fmaf(n, -0.693359375f, x));
    float p = 1.9875691500e-4f;
    p = __builtin_fmaf(p, r, 1.3981999507e-3f);
    p = __builtin_fmaf(p, r, 8.3334519073e-3f);
    p = __builtin_fmaf(p, r, 4.1665795894e-2f);
    p = __builtin_fmaf(p, r, 1.6666665459e-1f);
    p = __builtin_fmaf(p, r, 5.0000001201e-1f);
    union { unsigned u; float f; } two;
    two.u = (unsigned) ((int) n + 127) << 23;
    return __builtin_fmaf(p, r * r, r + 1.0f) * two.f;
}
#if __CUDA_ARCH__ >= 700
DEV float of_lane(float v, int l) { return __nvvm_shfl_sync_idx_f32(~0u, v, l, 31); }      // what lane l of the warp has in v
DEV unsigned of_lane(unsigned v, int l) { return (unsigned) __nvvm_shfl_sync_idx_i32(~0u, (int) v, l, 31); }
#else
DEV float of_lane(float v, int l) { return __nvvm_shfl_idx_f32(v, l, 31); }
DEV unsigned of_lane(unsigned v, int l) { return (unsigned) __nvvm_shfl_idx_i32((int) v, l, 31); }
#endif
template <int N> struct Row {
    float v[N / 32];
    DEV Row() {}
    DEV Row(const float * p) { const int l = TID & 31; for (int k = 0; k < N / 32; k++) v[k] = p[32 * k + l]; }
    DEV float operator[](int i) const { return of_lane(v[i >> 5], i & 31); }
};
struct Word { unsigned w; float lo, hi; DEV operator unsigned() const { return w; } };       // a word, and the two fp16 in it
DEV float DOT2(Word a, unsigned b, float s) { return __builtin_fmaf(a.hi, h2f((unsigned short) (b >> 16)), __builtin_fmaf(a.lo, h2f((unsigned short) b), s)); }
struct Wide {   // n = 16 or 64
    unsigned v[2];
    float f[2][2];
    DEV Wide() {}
    DEV Wide(const unsigned * p, int n) {
        const int l = TID & 31;
        for (int k = 0; k < 2; k++) { v[k] = p[(l + 32 * k) & (n - 1)]; f[k][0] = h2f((unsigned short) v[k]); f[k][1] = h2f((unsigned short) (v[k] >> 16)); }
    }
    DEV Word operator[](int i) const {
        const int k = i >> 5, l = i & 31;
        const Word r = {of_lane(v[k], l), of_lane(f[k][0], l), of_lane(f[k][1], l)};
        return r;
    }
};
#include "kernels.inl"
#if __CUDA_ARCH__ >= 800
#include "kernels80.inl"
#endif

// Never called.  The compiler emits those instances of the templates that some code names, so this makes it emit all of dispatch.inl.
void instances(KernelId k, int type, bool il) {
#define KIRA_CHECK(c, ...) (void) (c)
#define UNPAREN(...) __VA_ARGS__
#define GO(K, A) (void) UNPAREN K
#include "dispatch.inl"
}
}  // namespace cudak
