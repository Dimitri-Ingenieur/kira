// SPDX-License-Identifier: Apache-2.0
#include "selftest.h"
#include "cpu_moe.h"
#include "engine.h"
#include "quant.h"
#include "tiny.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <thread>
#include <unistd.h>

static const char * NAMES[KN_COUNT] = {"matvec", "gate_up", "down", "act", "hc_post", "hc_fin", "engram", "prep", "comp1", "comp2", "score", "topk", "attn_p", "attn_v", "deq", "gather", "gemm", "rope", "fill", "add", "rows", "embed", "vnorm", "vqkv", "vattn"};
static size_t args_size(KernelId k, int type, bool il) {
    size_t r = 0;
#define GO(K, A) r = sizeof(A)
#include "dispatch.inl"
#undef GO
    return r;
}

// Which words of 8 bytes in an argument block are addresses.  The others are numbers, or gaps with whatever stood there before:
// by chance they look like an address, so they must not be taken for one.
typedef std::vector<size_t> Words;
template <class A> static Words addresses() = delete;      // a struct without a list does not compile
#define AT(m) offsetof(T, m) / 8
#define ADDRESSES(A, ...) template <> Words addresses<A>() { typedef A T; return {__VA_ARGS__}; }
#define ADDRESSES_AND_JOBS(A, ...) template <> Words addresses<A>() { \
    typedef A T; \
    Words r = {__VA_ARGS__}; \
    for (size_t i = 0; i < KIRA_MAXJOB; i++) r.push_back(AT(job) + i * sizeof(Job) / 8 + offsetof(Job, base) / 8); \
    return r; \
}
ADDRESSES(MatvecArgs, AT(w), AT(x), AT(y), AT(rope))
ADDRESSES_AND_JOBS(GateUpArgs, AT(x), AT(a))
ADDRESSES_AND_JOBS(DownArgs, AT(a), AT(y))
ADDRESSES(ActArgs, AT(g), AT(u), AT(a))
ADDRESSES(HcPostArgs, AT(X), AT(a), AT(b), AT(c), AT(mix), AT(fn), AT(part))
ADDRESSES(HcFinArgs, AT(X), AT(part), AT(mix), AT(scale), AT(base), AT(pre), AT(norm), AT(cur), AT(cur_host))
ADDRESSES(EngramArgs, AT(X), AT(kv), AT(gate))
ADDRESSES(PrepArgs, AT(qr), AT(qr_norm), AT(kv), AT(kv_norm), AT(ring), AT(rope))
ADDRESSES(CompressArgs, AT(skv), AT(sgate), AT(norm), AT(latent), AT(ikey), AT(ik_norm), AT(comp), AT(rope))
ADDRESSES(ScoreArgs, AT(iq), AT(iw), AT(comp), AT(cand), AT(score))
ADDRESSES(TopkArgs, AT(score), AT(out), AT(cand))
ADDRESSES(AttnArgs, AT(q), AT(ring), AT(comp), AT(sel), AT(sinks), AT(p), AT(out), AT(rope))
ADDRESSES(DeqArgs, AT(w), AT(out))
ADDRESSES(GatherArgs, AT(x), AT(u), AT(out), AT(tok))
ADDRESSES(GemmArgs, AT(w), AT(w2), AT(x), AT(y), AT(y2), AT(tok), AT(tw))
ADDRESSES(RopeArgs, AT(q), AT(rope))
ADDRESSES(FillArgs, AT(p))
ADDRESSES(AddArgs, AT(y), AT(a), AT(b))
ADDRESSES(RowsArgs, AT(y), AT(x), AT(to), AT(from))
ADDRESSES(EmbedArgs, AT(e), AT(X))
ADDRESSES(VNormArgs, AT(x), AT(add), AT(bias), AT(w), AT(y))
ADDRESSES(VQkvArgs, AT(qkv), AT(bias), AT(rope), AT(q), AT(k), AT(v))
ADDRESSES(VAttnArgs, AT(q), AT(k), AT(v), AT(y))
#undef ADDRESSES_AND_JOBS
#undef ADDRESSES
#undef AT
static Words addresses(KernelId k, int type, bool il) {
    Words r;
#define GO(K, A) r = addresses<A>()
#include "dispatch.inl"
#undef GO
    return r;
}

// Every kernel runs on the GPU and once more on the CPU with the same inputs; all memory its arguments point to is
// compared afterwards.  The CPU works on copies ("twins") of all GPU buffers.
struct KStat { u64 runs = 0, words = 0, all = 0; double err = 0, t = 0; u64 bad = 0; };
typedef std::map<std::pair<int, int>, KStat> KStats;      // by kernel and type

// f(first, last) for parts of [0, n) on some threads
static void in_parts(size_t n, const std::function<void(size_t, size_t)> & f) {
    const size_t k = vmin<size_t>(8, n / (1u << 18) + 1);
    std::vector<std::thread> th;
    for (size_t i = 1; i < k; i++) th.emplace_back([&, i] { unpin_thread(); f(n * i / k, n * (i + 1) / k); });
    f(0, n / k);
    for (auto & t : th) t.join();
}

class CheckGpu : public Gpu {
    struct Block { u8 * p, * twin; size_t n; bool host; };
    std::unique_ptr<Gpu> real_, emu;
    std::map<u8 *, Block> blocks;
    u8 * back = nullptr;                          // page-locked, for reading results
    size_t back_n = 0;
    KStats & st;
    Block * find(const void * q) {
        auto i = blocks.upper_bound((u8 *) q);
        if (i == blocks.begin()) return nullptr;
        Block & b = (--i)->second;
        return (u8 *) q < b.p + b.n ? &b : nullptr;
    }
    void * add(size_t n, bool host) {
        Block b;
        b.n = n; b.host = host;
        b.p = (u8 *) (host ? real_->alloc_host(n) : real_->alloc(n));
        b.twin = (u8 *) emu->alloc(n);
        if (host) memcpy(b.p, b.twin, n); else { real_->copy(Q_MAIN, b.p, b.twin, n); real_->finish(Q_MAIN); }      // same start
        blocks[b.p] = b;
        return b.p;
    }
    void drop(void * p) {
        const auto i = blocks.find((u8 *) p);
        if (i == blocks.end()) return;
        emu->release(i->second.twin);
        if (i->second.host) real_->release_host(p); else real_->release(p);
        blocks.erase(i);
    }
    bool compare(const Block & b, const u8 * got, KernelId k, int type) {      // true: the same bits
        KStat & s = st[{(int) k, type}];
        const size_t n = b.n / 4;
        const u32 * x = (const u32 *) got, * y = (const u32 *) b.twin;
        s.all += n;
        std::atomic<bool> same{true};
        in_parts(n, [&](size_t p, size_t q) { if (memcmp(x + p, y + p, (q - p) * 4)) same = false; });
        if (same) return true;
        if (k == KN_TOPK) {                       // counts and row numbers; the order inside a row of the table is free
            s.bad += 1;
            return false;
        }
        double sq = 0;
        u64 cnt = 0;
        std::mutex mx;
        in_parts(n, [&](size_t p, size_t q) {
            double a = 0;
            u64 c = 0;
            for (size_t i = p; i < q; i++) if (x[i] != y[i]) { float f; memcpy(&f, &y[i], 4); if (std::isfinite(f)) { a += (double) f * f; c++; } }
            std::lock_guard<std::mutex> l(mx);
            sq += a; cnt += c;
        });
        const double rms = cnt ? sqrt(sq / (double) cnt) : 0;
        in_parts(n, [&](size_t p, size_t q) {
          KStat r;
          for (size_t i = p; i < q; i++) if (x[i] != y[i]) {
            float f, g;
            memcpy(&f, &x[i], 4); memcpy(&g, &y[i], 4);
            double e = std::isfinite(f) && std::isfinite(g) ? fabs((double) f - g) / vmax(vmax(fabs((double) g), rms), 1e-30) : 1e9;
            if (e > 1e-4) {                       // two half floats?
                double h = 0;
                for (int w = 0; w < 2; w++) {
                    const float u = f16_to_f32((u16) (x[i] >> (16 * w))), v = f16_to_f32((u16) (y[i] >> (16 * w)));
                    h = vmax(h, std::isfinite(u) && std::isfinite(v) ? fabs((double) u - v) / vmax(fabs((double) v), 0.05) : 1e9);
                }
                if (h < 3e-3) e = 0;              // one step of fp16
            }
            r.err = vmax(r.err, e);
            r.bad += e > 1e-3;
            r.words++;
          }
          std::lock_guard<std::mutex> l(mx);
          s.err = vmax(s.err, r.err); s.bad += r.bad; s.words += r.words;
        });
        return false;
    }
public:
    CheckGpu(std::unique_ptr<Gpu> r, KStats & s) : real_(std::move(r)), emu(Gpu::open_emu(0)), st(s) {}
    ~CheckGpu() override { while (!blocks.empty()) drop(blocks.begin()->first); real_->release_host(back); }
    std::string name() const override { return real_->name() + ", every kernel checked"; }
    bool real() const override { return real_->real(); }
    size_t mem_free() override { return real_->mem_free(); }
    int waves() const override { return real_->waves(); }
    bool tensor_cores() const override { return real_->tensor_cores(); }
    void * alloc(size_t n) override { return add(n, false); }
    void release(void * p) override { drop(p); }
    void * alloc_host(size_t n) override { return add(n, true); }
    void release_host(void * p) override { drop(p); }
    bool pin(void * p, size_t n) override { return real_->pin(p, n); }
    void unpin(void * p) override { real_->unpin(p); }
    void copy(Queue q, void * d, const void * s, size_t n) override {
        real_->copy(q, d, s, n);
        real_->finish(q);
        const Block * a = find(s), * b = find(d);
        if (b && !b->host) memcpy(b->twin + ((u8 *) d - b->p), a && !a->host ? a->twin + ((const u8 *) s - a->p) : (const u8 *) s, n);
    }
    u64 mark(Queue q) override { return real_->mark(q); }
    bool done(u64 e) override { return real_->done(e); }
    void hold(Queue q, u64 e) override { real_->hold(q, e); }
    void finish(Queue q) override { real_->finish(q); }
    void launch(KernelId k, int type, bool il, u32 groups, u32 lanes, const void * args) override {
        const size_t n = args_size(k, type, il);
        std::vector<u64> a(n / 8 + 1);
        memcpy(a.data(), args, n);
        std::vector<Block *> hit;
        for (size_t i : addresses(k, type, il)) if (Block * b = find((void *) a[i])) {
            if (std::find(hit.begin(), hit.end(), b) == hit.end()) hit.push_back(b);
            a[i] = (u64) (b->twin + ((u8 *) a[i] - b->p));
        }
        if (k == KN_GATEUP && il) {               // here off_up is the distance of two buffers
            const GateUpArgs & g = *(const GateUpArgs *) args;
            Block * b = find(g.job[0].base + g.off_up);
            KIRA_CHECK(b, "self test: the second matrix is missing");
            if (std::find(hit.begin(), hit.end(), b) == hit.end()) hit.push_back(b);
            GateUpArgs & h = *(GateUpArgs *) a.data();
            h.off_up = (size_t) (b->twin + (g.job[0].base + g.off_up - b->p) - h.job[0].base);
        }
        for (Block * b : hit) if (b->host) memcpy(b->twin, b->p, b->n);
        const double t0 = now_s();
        real_->on(at);
        real_->launch(k, type, il, groups, lanes, args);
        real_->finish(at);
#ifdef KIRA_FAULT                                   // tests of this test: spoil one number in a result
        if ((int) k == env_int("KIRA_FAULT", -1)) for (Block * b : hit) if (!b->host && b->n < 40000000 && b->n > 4096 && memcmp(b->p, b->twin, b->n)) { float * f = (float *) b->p; size_t i = 0; while (f[i] == ((float *) b->twin)[i]) i++; f[i] *= 1.01f; }
#endif
        KStat & s = st[{(int) k, type}];
        s.t += now_s() - t0;
        s.runs++;
        emu->launch(k, type, il, groups, lanes, a.data());
        for (Block * b : hit) {
            const u8 * got = b->p;
            if (!b->host) {
                if (back_n < b->n) { real_->release_host(back); back = (u8 *) real_->alloc_host(back_n = b->n); }
                real_->copy(Q_MAIN, back, b->p, b->n);
                real_->finish(Q_MAIN);
                got = back;
            }
            std::vector<u8> table;
            if (k == KN_TOPK && find(((const TopkArgs *) args)->out) == b) { table.assign(got, got + b->n); sort_rows(*b, (u8 *) got, *(const TopkArgs *) args); }
            const bool same = compare(*b, got, k, type);
            if (!table.empty()) memcpy(b->twin, table.data(), b->n);      // both sides go on with the same order of the rows
            else if (!same) in_parts(b->n, [&](size_t p, size_t q) { memcpy(b->twin + p, got + p, q - p); });      // errors must not add up
        }
    }
private:
    static void sort_rows(const Block & b, u8 * got, const TopkArgs & a) {
        const size_t o = (size_t) ((u8 *) a.out - b.p), row = (size_t) (1 + a.k) * 4;
        for (u8 * base : {got, b.twin}) for (size_t r = o; r + row <= b.n; r += row) {
            int * p = (int *) (base + r);
            if (p[0] < 0 || p[0] > a.k) break;    // behind the last token
            std::sort(p + 1, p + 1 + p[0]);
        }
    }
};

static PicturePtr test_picture(Pictures & all) {
    const int w = 246, h = 170;                   // 18 x 13 patches: the last row of tokens is not full
    std::vector<u8> rgb;
    for (int i = 0; i < w * h * 3; i++) rgb.push_back((u8) ((i % (3 * w) / 9 * 13 + i / (3 * w) * 5 + (i * 7919 >> 7) % 40) & 255));
    return all.add(w, h, rgb);
}
static std::vector<float> run_tiny(const std::string & file, std::function<std::unique_ptr<Gpu>()> open, const std::vector<int> & tok, const std::vector<int> & steps, double vram, double ram, int exact, std::string & note, std::vector<float> & seen) {
    EngineOptions o;
    o.model = file; o.ctx = 2048; o.ubatch = 256; o.verbose = false; o.open_gpu = std::move(open); o.io_threads = 6; o.exact = exact;
    o.store.vram_gb = vram; o.store.ram_gb = ram;
    PictureRules rules;                           // a picture stands among the first tokens
    rules.min_pixels = 0; rules.max_tokens = 64;
    o.vision = file + ".mmproj"; o.pictures = std::make_shared<Pictures>(rules);
    const PicturePtr pic = test_picture(*o.pictures);
    Engine e(o);
    // The vision encoder is judged by itself.  Its attention rounds to fp16, always; so that the rest can be compared without
    // any rounding, it goes on with the same made-up embeddings in all runs.
    e.see(*pic);
    seen = pic->rows;
    for (size_t i = 0; i < pic->rows.size(); i++) pic->rows[i] = (float) ((i * 2654435761u >> 7) % 2001) / 1000 - 1;
    std::vector<float> all;
    const size_t V = (size_t) e.hp().n_vocab;
    auto put = [&](const float * l, int n) { all.insert(all.end(), l, l + (size_t) n * V); };
    size_t i = 0;
    for (int n : steps) {
        if (i + (size_t) n > tok.size()) break;
        put(e.eval(&tok[i], n, true), n);
        i += (size_t) n;
    }
    note = e.experts().summary();
    return all;
}
static double worst(const std::vector<float> & a, const std::vector<float> & b, size_t V, double & median) {
    std::vector<double> e;
    for (size_t t = 0; t + V <= vmin(a.size(), b.size()); t += V) {
        double s = 0, d = 0;
        for (size_t i = 0; i < V; i++) { s += (double) a[t + i] * a[t + i]; d += ((double) a[t + i] - b[t + i]) * ((double) a[t + i] - b[t + i]); }
        const double x = sqrt(d / vmax(1e-30, s));
        e.push_back(std::isfinite(x) ? x : 1e9);
    }
    std::sort(e.begin(), e.end());
    median = e.empty() ? 1e9 : e[e.size() / 2];
    return e.empty() || a.size() != b.size() ? 1e9 : e.back();
}

static void measure(Gpu & g) {
    printf("\nHardware\n");
    const size_t N = (size_t) 256 << 20;
    void * dev = g.alloc(N), * dev2 = g.alloc(N), * host = g.alloc_host(N);
    memset(host, 1, N);
    auto timed = [&](int rep, const std::function<void()> & f) {
        f();
        g.finish(Q_MAIN); g.finish(Q_UP); g.finish(Q_DOWN);
        const double t = now_s();
        for (int i = 0; i < rep; i++) f();
        g.finish(Q_MAIN); g.finish(Q_UP); g.finish(Q_DOWN);
        return (now_s() - t) / rep;
    };
    printf("  copy to the GPU        %7.1f GB/s\n", (double) N / 1e9 / timed(4, [&] { g.copy(Q_UP, dev, host, N); }));
    printf("  copy from the GPU      %7.1f GB/s\n", (double) N / 1e9 / timed(4, [&] { g.copy(Q_DOWN, host, dev, N); }));
    {   // ordinary memory, page-locked afterwards, as the RAM store
        const size_t m = (size_t) 64 << 20;
        void * p = numa_alloc(m, -1);
        memset(p, 1, m);
        if (g.pin(p, m)) { printf("  copy from the store    %7.1f GB/s\n", (double) m / 1e9 / timed(8, [&] { g.copy(Q_UP, dev, p, m); })); g.unpin(p); }
        else printf("  page-locking ordinary memory failed: the CPU computes all experts in RAM\n");
        numa_release(p, m);
    }
    FillArgs f = {(float *) dev, 4096};
    double q = 0;
    (void) timed(200, [&] { g.run(KN_FILL, 1, 64, f); });          // the first start loads the kernel
    const double each = timed(1000, [&] { const double t = now_s(); g.run(KN_FILL, 1, 64, f); q += now_s() - t; });
    printf("  start of a kernel      %7.1f us, of that %.1f us on the CPU\n", each * 1e6, q / 1001 * 1e6);
    const double trip = timed(200, [&] { g.run(KN_FILL, 1, 64, f); g.wait(g.mark(Q_MAIN)); });
    printf("  kernel and event       %7.1f us\n", trip * 1e6);

    // one dense matrix of the real model: 32768 x 1280 (query projection)
    memset(host, 0, N);
    for (int ty : {VT_Q6_K, VT_Q8_0, VT_BF16}) {
        const size_t b = packed_dense_bytes(ty, 32768, 1280);
        MatvecArgs a = {};
        a.w = (const u8 *) dev; a.x = (const float *) dev2; a.y = (float *) dev2 + (1 << 20);
        a.panels = 512; a.nb = 5; a.rows = 32768; a.nw = 2; a.x_stride = 1280; a.y_stride = 32768; a.scale = 1;
        g.copy(Q_UP, dev, host, b); g.copy(Q_UP, dev2, host, 1 << 20);
        g.finish(Q_UP);
        const double t = timed(64, [&] { g.run(KN_MATVEC, 512, 128, a, ty, true); });
        printf("  matrix x vector %-6s  %7.0f GB/s (%.0f us for %.1f MB)\n", type_name(ty), (double) b / 1e9 / t, t * 1e6, (double) b / 1e6);
    }
    // one expert of the real model: 5120 -> 2304 -> 5120
    Pool pool(Topo::detect(), 0, g.real());
    CpuMoe cpu(pool, 10);
    std::vector<float> x(4 * 5120, 0.5f), y(4 * 5120);
    float * act = (float *) dev2 + (1 << 20), * yd = act + 24 * 2304;
    u32 * unp = nullptr;
    printf("  one expert, one token         GPU us    CPU us (%d threads)\n", pool.size());
    for (int ty : {VT_IQ2_XXS, VT_IQ2_XS, VT_IQ2_S, VT_IQ3_XXS, VT_IQ3_S, VT_MXFP4}) {
        const ExpertGeom geo = ExpertGeom::make(5120, 2304, ty, ty, ty, vmin(pool.n_nodes(), KIRA_MAXPART));
        constexpr int K = 6;
        if (geo.bytes() * K > N) continue;
        std::vector<u8 *> part((size_t) geo.parts);
        for (int p = 0; p < geo.parts; p++) { part[(size_t) p] = (u8 *) numa_alloc(geo.part_bytes * K, pool.n_nodes() > 1 ? p : -1); memset(part[(size_t) p], 0, geo.part_bytes * K); }
        g.copy(Q_UP, dev, host, geo.bytes() * K);
        g.finish(Q_UP);
        GateUpArgs a = {};
        DownArgs d = {};
        CpuJob j[K];
        const int tok[1] = {0};
        const float w[1] = {1};
        for (int i = 0; i < K; i++) {
            a.job[i] = d.job[i] = {(const u8 *) dev + (size_t) i * geo.bytes(), 0, 1.f};
            for (int p = 0; p < geo.parts; p++) j[i].part[p] = part[(size_t) p] + (size_t) i * geo.part_bytes;
            j[i].g = &geo; j[i].n_tok = 1; j[i].tok = tok; j[i].w = w;
        }
        a.off_up = geo.off_up; a.part_bytes = geo.part_bytes; a.panels = geo.ppf * geo.parts; a.ppp = geo.ppf; a.nb = geo.nb_in;
        a.x = (const float *) dev2; a.a = act; a.x_stride = 5120; a.a_stride = 2304; a.lim = 10; a.nw = g.waves_for(2 * K * a.panels, 8);
        d.first[1] = K; d.off_down = geo.off_down; d.part_bytes = geo.part_bytes; d.panels = geo.ppd * geo.parts; d.ppp = geo.ppd; d.nb = geo.nb_ff;
        d.a = act; d.y = yd; d.a_stride = 2304; d.y_stride = 5120; d.nw = g.waves_for(d.panels, 12);
        const double tg = timed(64, [&] { g.run(KN_GATEUP, (u32) (K * a.panels), (u32) (128 * a.nw), a, ty, false); g.run(KN_DOWN, (u32) d.panels, (u32) (64 * d.nw), d, ty, false); });
        double tc = 0;
        const auto once = [&] { const double t = now_s(); cpu.reserve(1, 5120); cpu.set_input(x.data(), 0, 1); cpu.run(j, K, y.data(), 0, 1); return now_s() - t; };
        for (const double t = now_s(); now_s() - t < 0.15;) (void) once();      // the cores need a moment to reach their clock
        for (int r = 0; r < 16; r++) tc += once() / 16;
        printf("    %-8s %6.2f MB       %9.1f %9.1f\n", type_name(ty), (double) geo.bytes() / 1e6, tg / K * 1e6, tc / K * 1e6);
        for (int p = 0; p < geo.parts; p++) numa_release(part[(size_t) p], geo.part_bytes * K);
    }
    {   // prompts: one of the matrices for many tokens
        unp = (u32 *) g.alloc((size_t) 5120 * 2304 / 1024 * 2304);
        float * xs = (float *) g.alloc((size_t) 1024 * 5120 * 4);
        u32 * xp = (u32 *) g.alloc((size_t) 1024 * 5120 * 2);
        DeqArgs d = {};
        d.w = (const u8 *) dev; d.out = unp; d.nb = 20;
        printf("  unpacking a matrix     %7.0f us\n", timed(32, [&] { g.run(KN_DEQ, 36 * 20, 64, d, VT_IQ2_XXS, false); }) * 1e6);
        for (int n : {64, 256, 1024}) {
            GatherArgs s = {};
            s.x = xs; s.out = xp; s.n_tok = n; s.cc = 320; s.x_stride = 5120;
            GemmArgs a = {};
            a.w = unp; a.x = xp; a.y = act; a.panels = 36; a.cc = a.x_cc = 320; a.n_tok = n; a.rows = a.y_stride = 2304; a.scale = 1;
            const double t1 = timed(32, [&] { g.gather(s); }), t2 = timed(16, [&] { g.gemm(a); });
            printf("  matrix x %4d vectors  %7.1f TFLOPS (inputs side by side %.0f us, product %.0f us)\n", n, 2.0 * 5120 * 2304 * n / t2 / 1e12, t1 * 1e6, t2 * 1e6);
        }
        g.release(xp);
        g.release(unp);
        g.release(xs);
    }
    pool.lead(false);
    g.release(dev); g.release(dev2); g.release_host(host);
}

int selftest(int device, bool emulate, const std::string & part) {
    KIRA_CHECK(part.empty() || part == "small" || part == "wide" || part == "speed", "selftest takes small, wide or speed, not '%s'", part.c_str());
    auto wanted = [&](const char * p) { return part.empty() || part == p; };
    const double begin = now_s();
    auto open = [=]() -> std::unique_ptr<Gpu> { return emulate ? Gpu::open_emu(0) : Gpu::open(device); };
    {
        std::unique_ptr<Gpu> g = open();
        printf("%s\n", g->name().c_str());
    }
    const char * tmp = getenv("TMPDIR");
    const std::string file = strf("%s/kira-selftest-%d.gguf", tmp && *tmp ? tmp : "/tmp", (int) getpid());
    struct Rm { std::string f; ~Rm() { unlink(f.c_str()); } } rm{file}, rm2{file + ".mmproj"};
    std::vector<int> tok;
    for (int i = 0; i < 170; i++) tok.push_back((i * 7919 + i * i * 31) % 300 + 3);
    {
        PictureRules rules;
        rules.min_pixels = 0; rules.max_tokens = 64;
        Pictures all(rules);
        const PicturePtr p = test_picture(all);
        KIRA_ASSERT(p->tokens() + 12 <= 60);
        for (int i = 0; i < p->tokens(); i++) tok[(size_t) (12 + i)] = p->id(i);
    }
    const size_t V = 320;
    // The whole model, three ways.  Without any rounding the result does not depend on where the experts lie.  An input that is
    // rounded to fp16 may fall on the other side of the edge when it differs in the last bit; the random weights of the test
    // models make such a difference several hundred times as large on its way through the layers.
    static const char * const way[3] = {", 8-bit CPU kernels", "", ", exact"};
    const double limit[3] = {0.3, 0.05, 1e-3};
    int bad = 0;
    KStats st;
    std::string note;
    double med;
    std::vector<float> ref[3], eye;               // by exactness, all by the CPU; eye: embeddings of the picture
    double blind = 0;                             // largest deviation of those in any run
    auto verdict = [&](const std::vector<float> & r, int exact, const char * what) {
        const double e = worst(ref[exact], r, V, med);
        const bool ok = med < limit[exact];
        bad += !ok;
        printf("  %s%s: typical deviation %.1e, largest %.1e  %-5s (%s)\n", what, way[exact], med, e, ok ? "ok" : "WRONG", note.c_str());
        fflush(stdout);
    };
    auto fast = [&](const std::vector<int> & steps, double vram, double ram, int exact) {
        std::vector<float> s;
        const std::vector<float> r = run_tiny(file, open, tok, steps, vram, ram, exact, note, s);
        blind = vmax(blind, worst(eye, s, eye.size(), med));
        verdict(r, exact, "at full speed");
    };
    auto pictures = [&] {
        const bool ok = blind < 1e-2;
        bad += !ok;
        printf("  the picture, all runs: largest deviation %.1e  %s\n", blind, ok ? "ok" : "WRONG");
        blind = 0;
    };
    auto checked = [&](const std::vector<int> & steps, double vram, double ram) {
        printf("  every kernel on the GPU and on the CPU with the same inputs; besides, the whole model on the CPU ...\n");
        fflush(stdout);
        std::vector<float> chk, s;
        std::exception_ptr err[2];
        std::vector<std::thread> alone;
        for (int i = 0; i < 2; i++) alone.emplace_back([&, i] {
            unpin_thread();
            std::string n;
            std::vector<float> s;
            try { ref[i + 1] = run_tiny(file, [] { return Gpu::open_emu(0); }, tok, steps, 1, 0, i + 1, n, s); if (i) eye.swap(s); } catch (...) { err[i] = std::current_exception(); }
        });
        try { chk = run_tiny(file, [&] { return std::unique_ptr<Gpu>(new CheckGpu(open(), st)); }, tok, steps, vram, ram, 1, note, s); } catch (...) { for (auto & t : alone) t.join(); throw; }
        for (auto & t : alone) t.join();
        for (auto & e : err) if (e) std::rethrow_exception(e);
        ref[0] = ref[1];
        blind = worst(eye, s, eye.size(), med);
        verdict(chk, 1, "kernel by kernel");
    };
    if (wanted("small")) {
        printf("Small random model, all formats\n");
        write_tiny(file, 1, TINY_SMALL);
        write_tiny_vision(file + ".mmproj", 1, TINY_SMALL);
        const std::vector<int> steps = {90, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 3, 2, 4, 1, 1, 1, 1, 1, 1, 30, 1, 1, 1, 1};
        checked(steps, 0.02, 1);
        for (int i = 0; i < 6; i++) fast(steps, i % 3 == 2 ? 1 : 0.02, i % 3 == 1 ? 0.03 : 1, i < 3 ? 2 : 1);
        fast(steps, 0.02, 1, 0);
        pictures();
    }
    if (wanted("wide")) {
        printf("Random model with the matrix sizes of DeepSeek V4.1 Flash\n");
        write_tiny(file, 1, TINY_WIDE);
        write_tiny_vision(file + ".mmproj", 1, TINY_WIDE);
        const std::vector<int> steps = {66, 1, 1, 1, 4, 3, 1, 1};
        checked(steps, 0.2, 0.5);
        for (int i = 0; i < 6; i++) fast(steps, i % 3 == 2 ? 0.6 : 0.2, i % 3 == 1 ? 0.12 : 0.5, i < 3 ? 2 : 1);
        fast(steps, 0.2, 0.5, 0);
        pictures();
    }
    if (!st.empty()) printf("\n  %-10s %-8s %7s %12s %11s\n", "kernel", "type", "runs", "deviation", "differing");
    for (auto & k : st) {
        const KStat & s = k.second;
        bad += s.bad != 0;
        printf("  %-10s %-8s %7llu %12.1e %10.4f%%  %s\n", NAMES[k.first.first], k.first.first == KN_GEMM ? strf("%d x 64", k.first.second).c_str() : k.first.second || k.first.first <= KN_DOWN || k.first.first == KN_DEQ ? type_name(k.first.second) : "", (unsigned long long) s.runs, s.err, 100 * (double) s.words / vmax(1.0, (double) s.all),
               s.bad ? "WRONG" : "ok");
    }
    if (wanted("speed")) {
        std::unique_ptr<Gpu> g = open();
        measure(*g);
    }
    printf("\n%s (%.0f s)\n", bad ? "SOMETHING IS WRONG - please keep this output" : "All checks passed.", now_s() - begin);
    return bad != 0;
}
