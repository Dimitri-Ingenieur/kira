// SPDX-License-Identifier: Apache-2.0
// Shared helpers: logging, errors, time, env switches, half floats, aligned memory.
#pragma once
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdexcept>
#include <string>

typedef uint8_t  u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t  i32;
typedef int64_t  i64;

inline std::string strf(const char * fmt, ...) __attribute__((format(printf, 1, 2)));
inline std::string strf(const char * fmt, ...) {
    char b[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    return b;
}
#define KIRA_FAIL(...)      throw std::runtime_error(strf(__VA_ARGS__))
#define KIRA_CHECK(c, ...)  do { if (!(c)) KIRA_FAIL(__VA_ARGS__); } while (0)
#define KIRA_ASSERT(c)      do { if (!(c)) { fprintf(stderr, "%s:%d: assertion failed: %s\n", __FILE__, __LINE__, #c); abort(); } } while (0)
#define KIRA_LOG(...)       do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } while (0)

inline double now_s() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
inline i64 env_int(const char * name, i64 def) {
    const char * v = getenv(name);
    return v && *v ? atoll(v) : def;
}
inline double env_num(const char * name, double def) {
    const char * v = getenv(name);
    return v && *v ? atof(v) : def;
}
template <class T> inline T vmin(T a, T b) { return a < b ? a : b; }
template <class T> inline T vmax(T a, T b) { return a > b ? a : b; }
inline size_t round_up(size_t x, size_t a) { return (x + a - 1) / a * a; }

inline void cpu_relax() {                         // inside loops that wait for another thread
#if defined(__x86_64__)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ volatile("isb");
#else
    __asm__ volatile("" ::: "memory");
#endif
}

#if defined(__F16C__)
inline float f16_to_f32(u16 h) { return _cvtsh_ss(h); }
inline u16   f32_to_f16(float f) { return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT); }
#elif defined(__aarch64__)
inline float f16_to_f32(u16 h) { __fp16 f; memcpy(&f, &h, 2); return f; }
inline u16   f32_to_f16(float v) { const __fp16 f = (__fp16) v; u16 h; memcpy(&h, &f, 2); return h; }
#else
inline float f16_to_f32(u16 h) {
    const u32 s = (u32) (h & 0x8000) << 16, e = h >> 10 & 31, m = h & 1023;
    float f = (float) m * 0x1p-24f;               // zero and the smallest numbers
    u32 b;
    memcpy(&b, &f, 4);
    if (e) b = (e == 31 ? 255 : e + 112) << 23 | m << 13;
    if (e == 31 && m) b |= 0x400000;
    b |= s;
    memcpy(&f, &b, 4);
    return f;
}
inline u16 f32_to_f16(float v) {                  // rounds to the nearest, ties to even
    u32 b;
    memcpy(&b, &v, 4);
    const u32 s = b >> 16 & 0x8000;
    b &= 0x7fffffff;
    if (b > 0x7f800000) return (u16) (s | 0x7e00 | (b >> 13 & 0x3ff));
    if (b >= 0x477ff000) return (u16) (s | 0x7c00);
    if (b < 0x38800000) {                         // below 2^-14: the sum has the wanted unit of 2^-24
        float f;
        memcpy(&f, &b, 4);
        f += 0.5f;
        memcpy(&b, &f, 4);
        return (u16) (s | (b - 0x3f000000));
    }
    b -= 112u << 23;
    return (u16) (s | ((b + 0xfff + (b >> 13 & 1)) >> 13));
}
#endif
inline float bf16_to_f32(u16 h) {
    u32 b = (u32) h << 16;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

struct AlignedBuf {   // owning, 4096-byte aligned (O_DIRECT)
    u8 * p = nullptr;
    size_t n = 0;
    AlignedBuf() {}
    explicit AlignedBuf(size_t bytes) { resize(bytes); }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf & operator=(const AlignedBuf &) = delete;
    ~AlignedBuf() { free(p); }
    void resize(size_t bytes) {
        if (bytes <= n) return;
        free(p);
        p = nullptr;
        n = round_up(bytes, 4096);
        if (posix_memalign((void **) &p, 4096, n)) { p = nullptr; n = 0; KIRA_FAIL("out of memory (%zu bytes)", bytes); }
    }
    void clear() { free(p); p = nullptr; n = 0; }
};
