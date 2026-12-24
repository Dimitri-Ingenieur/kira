// SPDX-License-Identifier: Apache-2.0
#include "engine.h"
#include "quant.h"
#include <algorithm>
#include <cmath>

#ifdef KIRA_DUMP   // test builds: writes intermediate values in the format of tests/oracle.cpp
static int dump_batch = 0;
static void dump(Gpu & g, const char * name, int il, const float * p, int n0, int n1, int n2 = 1) {
    const char * dir = getenv("KIRA_DUMP_DIR");
    if (!dir) return;
    g.finish(Q_MAIN);
    FILE * f = fopen(strf("%s/%s-%d.%d.bin", dir, name, il, dump_batch).c_str(), "wb");
    if (!f) return;
    i32 h[5] = {0, n0, n1, n2, 1};
    fwrite(h, 4, 5, f);
    fwrite(p, 4, (size_t) n0 * (size_t) n1 * (size_t) n2, f);
    fclose(f);
}
#define DUMP(...) dump(*gpu, __VA_ARGS__)
#else
#define DUMP(...) do {} while (0)
#endif

Engine::Engine(const EngineOptions & o) : opt(o) {
    if (!opt.exact) opt.exact = env_int("KIRA_EXACT", 0) ? 2 : env_int("KIRA_CPU_EXACT", 0) ? 1 : 0;
    opt.store.exact = opt.exact;
    gguf.reset(new Gguf(o.model));
    // Reads go past the system's cache, so an old copy of the file in there is of no use.  Left alone it makes room page by
    // page, which slows the loading down.  Giving back 100 GB takes 10 seconds, about as long as the GPU runtime needs to start.
    std::thread cache([this] { if (gguf->direct_ok()) gguf->uncache(); });
    struct Join { std::thread & t; ~Join() { if (t.joinable()) t.join(); } } join{cache};
    if (o.open_gpu) gpu = o.open_gpu();
    else gpu = o.emulate ? Gpu::open_emu(0) : Gpu::open(o.device);
    // the GPU runtime starts its threads above, before this thread is pinned to a core
    io.reset(new IoPool(o.io_threads));
    const Topo topo = Topo::detect();
    pool.reset(new Pool(topo, o.threads, gpu->real()));
    if (o.verbose) KIRA_LOG("GPU: %s\nCPU: %d threads on %d NUMA node%s, %.1f GB RAM free", gpu->name().c_str(), pool->size(), pool->n_nodes(),
                          pool->n_nodes() > 1 ? "s" : "", (double) mem_available() / 1e9);
    double t0 = now_s();
    model.reset(new Model(*gguf, *gpu, *pool));
    const HParams & h = model->hp;
    if (o.verbose) KIRA_LOG("dense weights: %.2f GB in VRAM (%.1f s)", (double) model->gpu_bytes / 1e9, now_s() - t0);

    n_ctx = (int) vmin<i64>(o.ctx, h.ctx_train);
    ub = (int) round_up((size_t) vmax(64, vmin(o.ubatch, n_ctx)), 64);
    att_n = vmin(ub, 512);
    ring_n = (int) round_up((size_t) (ub + h.win), 256);
    const size_t D = (size_t) h.D, U = (size_t) ub, A = (size_t) att_n, Q = (size_t) (h.n_head * h.n_kv);
    if (!o.vision.empty()) {
        KIRA_ASSERT(o.pictures);
        t0 = now_s();
        vis.reset(new Vision(o.vision, *pool));
        KIRA_CHECK(vis->D_out == h.D, "the vision file belongs to another model: its embeddings have %d dimensions, not %d", vis->D_out, h.D);
        if (o.verbose) KIRA_LOG("vision encoder: %.2f GB in RAM (%.1f s)", (double) vis->bytes() / 1e9, now_s() - t0);
    }
    work_n = vmax(U * 4 * D * 4, vis ? vis->work(o.pictures->rules) : 0);
    X = dev<float>(work_n / 4);
    cur = dev<float>(U * D); att = dev<float>(U * D); sh = dev<float>(U * D); moe = dev<float>(U * D);
    part = dev<float>(U * 80 * 25);
    mixA = dev<float>(U * KIRA_MIX); mixF = dev<float>(U * KIRA_MIX);
    qr = dev<float>(U * (size_t) h.q_lora); kv0 = dev<float>(U * (size_t) h.n_kv);
    q = dev<float>(A * Q); v_att = dev<float>(A * Q);
    p_att = dev<float>(A * (size_t) h.n_head * (size_t) (h.win + h.topk));
    oa = dev<float>(A * (size_t) (h.o_groups * h.o_lora));
    sh_g = dev<float>(U * (size_t) h.n_ff); sh_u = dev<float>(U * (size_t) h.n_ff);
    ropeN = dev<float>(round_up(U * 64 * 3, KIRA_BRING / 4));
    ring = dev<u16>((size_t) h.n_layer * (size_t) ring_n * (size_t) h.n_kv);
    comp.assign((size_t) h.n_layer, nullptr); skv = std::vector<float *>((size_t) h.n_layer, nullptr); sgate = skv;
    bool any = false;
    for (int il = 0; il < h.n_layer; il++) if (h.kv_src[(size_t) il] == il) {
        any = true;
        comp[(size_t) il] = dev<u16>((size_t) (n_ctx / h.ratio[(size_t) il] + 1) * (size_t) (h.n_kv + h.n_ik));
        skv[(size_t) il] = dev<float>((size_t) ring_n * (size_t) h.n_kv);
        if (h.ratio[(size_t) il] > 1) sgate[(size_t) il] = dev<float>((size_t) ring_n * (size_t) h.n_kv);
    }
    if (any) {
        sel = dev<int>(U * (size_t) (1 + h.topk));
        iq = dev<float>(A * (size_t) (h.n_ih * h.n_ik)); iw = dev<float>(A * (size_t) h.n_ih);
        score_cap = vmax(16 << 20, n_ctx + 64);
        score = dev<float>((size_t) score_cap);
        latent = dev<float>(U * (size_t) h.n_kv); ikey = dev<float>(U * (size_t) h.n_ik);
        if (h.cand_src >= 0 && (n_ctx / h.ratio[(size_t) h.cand_src] + h.cand_bs - 1) / h.cand_bs > h.cand_k) cand = dev<int>(U * (size_t) (1 + h.cand_k));
    }
    unp_n = (size_t) 96 << 20;                    // room for the largest dense matrix in one piece
    unp = (u32 *) dev<u8>(unp_n);
    xp_n = vmax((size_t) 32 << 20, (size_t) 128 * (size_t) vmax(h.D, h.n_head * h.n_kv));
    xp = (u32 *) dev<u8>(xp_n);
    engram.reset(new Engram(*gguf, h, *pool));
    if (engram->cols()) {
        eng_x = dev<float>(round_up((size_t) 256 * (size_t) (engram->cols() * h.e_dim), KIRA_BRING / 4));
        eng_y = dev<float>((size_t) 256 * 5 * D);
        h_eng = host<float>((size_t) 256 * (size_t) (engram->cols() * h.e_dim) * 2 + KIRA_BRING / 4);
    }
    h_emb = host<float>(U * D); h_cur = host<float>(U * D); h_moe = host<float>(U * D);
    h_route = host<float>(U * (size_t) h.n_expert);
    h_next = host<float>(round_up((size_t) GUESS * (size_t) h.n_expert, KIRA_BRING / 4));
    h_rope = host<float>(round_up(U * 64 * 3, KIRA_BRING / 4));
    room_for_logits(1);
    r_id.resize(U * (size_t) h.n_used);
    r_w.resize(r_id.size());

    exp.reset(new Experts(*gguf, h, *gpu, *pool, *io, opt.store));
    exp->reserve_batch(ub);
    cache.join();
    (void) gpu->hold_memory();                    // before the experts come: looking through their pages takes seconds
    exp->load(o.verbose);
    clear();
}
Engine::~Engine() {
    if (exp) exp->save_usage();
    if (gpu) for (int i = 0; i < Q_COUNT; i++) { try { gpu->finish((Queue) i); } catch (...) {} }
    exp.reset();
    model.reset();
    for (void * p : owned) gpu->release(p);
    for (void * p : owned_h) gpu->release_host(p);
    if (h_logits) gpu->release_host(h_logits);
}
void Engine::clear() {
    talks.clear();
    restart();
}

// ---------------------------------------------------------------------------------------------------- helpers
void Engine::mul(const Dense & w, const float * x, int xs, float * y, int ys, int n, const Opt & o) {
    if (opt.exact > 1 && n > 12) {
        Opt p = o;
        for (int t = 0; t < n; t += 12) {
            if (o.rope) p.rope = o.rope + (size_t) t * 64;
            mul(w, x + (size_t) t * (size_t) xs, xs, y + (size_t) t * (size_t) ys, ys, vmin(12, n - t), p);
        }
        return;
    }
    if (n <= 12) {
        MatvecArgs a = {};
        a.w = (const u8 *) w.w; a.x = x; a.y = y;
        a.panels = w.panels; a.nb = w.nb; a.rows = w.rows;
        a.nw = vmax(gpu->waves_for(w.panels * n, vmin(12, w.nb)), vmin(2, w.nb));
        a.x_stride = xs; a.y_stride = ys;
        a.grp_panels = o.grp_panels; a.grp_cols = o.grp_cols;
        a.rope = o.rope; a.rope_mod = o.rope ? o.rope_mod : 0;
        a.scale = o.scale;
        gpu->run(KN_MATVEC, (u32) (w.panels * n), (u32) (64 * a.nw), a, w.type, true);
        return;
    }
    const int cc = 16 * w.nb, most = vmin(w.panels, (int) (unp_n / ((size_t) cc * 2304)));
    const int x_cc = o.grp_panels ? w.panels / o.grp_panels * (o.grp_cols / 16) : cc;
    const int step = vmin(n, (int) (xp_n / ((size_t) x_cc * 2048)) * 64);           // tokens whose inputs fit the buffer
    KIRA_ASSERT(step > 0 && o.grp_cols % 16 == 0);
    auto gather = [&](int t) {
        GatherArgs g = {};
        g.x = x + (size_t) t * (size_t) xs; g.out = xp; g.n_tok = vmin(step, n - t); g.cc = x_cc; g.x_stride = xs;
        gpu->gather(g);
    };
    if (step == n) gather(0);
    for (int p = 0; p < w.panels; p += most) for (int rest = 0; rest <= (w.type == VT_F32); rest++) {     // F32 (the router): two passes, no rounding
        const int np = vmin(most, w.panels - p);
        DeqArgs d = {};
        d.w = (const u8 *) w.w + (size_t) p * (size_t) w.nb * (size_t) pk_block(w.type); d.out = unp; d.nb = w.nb; d.rest = rest;
        gpu->run(KN_DEQ, (u32) (np * w.nb), 64, d, w.type, true);
        for (int t = 0; t < n; t += step) {
            if (step < n) gather(t);
            GemmArgs a = {};
            a.w = unp; a.x = xp; a.y = y + (size_t) t * (size_t) ys;
            a.panels = np; a.panel0 = p; a.cc = cc; a.n_tok = vmin(step, n - t); a.rows = w.rows;
            a.x_cc = x_cc; a.y_stride = ys;
            a.grp_panels = o.grp_panels; a.grp_cc = o.grp_cols / 16;
            a.scale = o.scale; a.add = rest;
            gpu->gemm(a);
        }
    }
    if (o.rope) {
        const int dim = 64 * o.rope_mod;
        RopeArgs r = {y, o.rope, w.rows / dim, dim, ys};
        gpu->run(KN_ROPE, (u32) n, (u32) vmin(1024, r.n_head * 32), r);
    }
}
void Engine::hcpost(int first, int n, const float * a, const float * b, const float * c, const float * mix, const HcWeights * next) {
    const HParams & h = hp();
    const size_t o = (size_t) first * (size_t) h.D;
    HcPostArgs p = {};
    p.X = X + 4 * o;
    p.a = a ? a + o : nullptr; p.b = b ? b + o : nullptr; p.c = c ? c + o : nullptr;
    p.mix = mix ? mix + (size_t) first * KIRA_MIX : nullptr;
    p.fn = next ? next->fn : nullptr;
    const int slots = h.D / 64;                   // 80 for the real model
    p.dpl = n <= 8 && slots <= 80 ? 1 : 5;
    while (slots % p.dpl || slots / p.dpl > 80) p.dpl++;
    p.ngrp = slots / p.dpl;
    p.part = part + (size_t) first * 80 * 25;
    p.D = h.D;
    // the partial sums of a token lie at [tok * ngrp]; keep both kernels at the same base
    p.part = part + (size_t) first * (size_t) p.ngrp * 25;
    hc_dpl1 = p.ngrp;
    gpu->run(KN_HCPOST, (u32) (n * p.ngrp), 64, p);
}
void Engine::hcfin(int first, int n, const HcWeights * w, float * mix, const float * pre, const float * norm, bool to_host) {
    const HParams & h = hp();
    const size_t o = (size_t) first * (size_t) h.D;
    HcFinArgs f = {};
    f.X = X + 4 * o;
    f.ngrp = hc_dpl1;
    if (w) { f.part = part + (size_t) first * (size_t) f.ngrp * 25; f.scale = w->scale; f.base = w->base; f.mix = mix + (size_t) first * KIRA_MIX; }
    f.pre = pre ? pre + (size_t) first * KIRA_MIX : nullptr;
    f.norm = norm;
    f.cur = cur + o;
    f.cur_host = to_host ? h_cur + o : nullptr;
    f.D = h.D; f.iters = h.sink_iters; f.hc_eps = h.hc_eps; f.rms_eps = h.eps;
    gpu->run(KN_HCFIN, (u32) n, 704, f);
}
void Engine::rope_tables(int pos0, int n) {
    const HParams & h = hp();
    // YaRN: slow dimensions are interpolated, fast ones keep their frequency
    auto corr = [&](double rot) { return h.n_rot * log((double) h.yarn_orig / (rot * 2 * M_PI)) / (2 * log(h.rope_base_c)); };
    const double lo = vmax(0.0, floor(corr(h.yarn_fast))), hi = vmin((double) h.n_rot - 1, ceil(corr(h.yarn_slow)));
    double fn[32], fc[32];
    for (int i = 0; i < 32; i++) {
        fn[i] = pow(h.rope_base, -2.0 * i / h.n_rot);
        const double f = pow(h.rope_base_c, -2.0 * i / h.n_rot), ramp = 1 - vmin(1.0, vmax(0.0, (i - lo) / vmax(0.001, hi - lo)));
        fc[i] = f / h.yarn_factor * (1 - ramp) + f * ramp;
    }
    for (int t = 0; t < n; t++) for (int i = 0; i < 32; i++) {
        const double a = (pos0 + t) * fn[i], b = (pos0 + t) * fc[i];
        const double c = 2.0 * (pos0 / 2 + t) * fc[i];                   // third table: first positions of the pairs from row pos0/2 on
        float * o = h_rope + (size_t) (t * 64 + 2 * i);
        o[0] = (float) cos(a); o[1] = (float) sin(a);
        o[n * 64] = (float) cos(b); o[n * 64 + 1] = (float) sin(b);
        o[2 * n * 64] = (float) cos(c); o[2 * n * 64 + 1] = (float) sin(c);
    }
    ropeC = ropeN + n * 64;
    ropeB = ropeC + n * 64;
    gpu->bring(ropeN, h_rope, (size_t) n * 64 * 4 * 3);
}
int Engine::need(int il, int end, bool all) const {
    const HParams & h = hp();
    if (all || il <= h.last_src) return 0;
    return vmax(0, end - 1 - (h.win - 1) * (h.n_layer - il));
}

// ---------------------------------------------------------------------------------------------------- attention
// rows [b, n) of qr -> selected compressed rows of these tokens in sel
void Engine::select_rows(int il, int b, int n) {
    const HParams & h = hp();
    const LayerWeights & l = model->layer[(size_t) il];
    const int src = h.kv_src[(size_t) il], r = h.ratio[(size_t) il], pos0 = (int) hist.size() - n;
    const int stride = h.n_kv + h.n_ik;
    auto vis = [&](int t) { return (pos0 + t + 1) / r; };
    TopkArgs k = {};
    k.k = h.topk; k.bs = 1; k.ratio = r;
    if (vis(n - 1) <= h.topk) {                   // everything fits: no scores needed
        k.out = sel + (size_t) b * (size_t) (1 + h.topk);
        k.n_rows = vis(n - 1); k.pos0 = pos0 + b;
        gpu->run(KN_TOPK, (u32) (n - b), 1024, k);
        if (il == h.cand_src) cand_on = false;
        return;
    }
    const bool make = il == h.cand_src && cand && (vis(n - 1) + h.cand_bs - 1) / h.cand_bs > h.cand_k;
    const bool use = il > h.cand_src && h.cand_src >= 0 && cand_on;
    if (il == h.cand_src) cand_on = make;
    for (int c = b; c < n;) {
        const int rows = use ? h.cand_k * h.cand_bs : vis(vmin(n, c + att_n) - 1);
        const int m = vmin(vmin(n - c, att_n), vmax(1, score_cap / vmax(1, rows)));
        Opt o;
        o.rope = ropeC + (size_t) c * 64; o.rope_mod = h.n_ik / 64;
        mul(l.idx_q, qr + (size_t) c * (size_t) h.q_lora, h.q_lora, iq, h.n_ih * h.n_ik, m, o);
        Opt w;
        w.scale = 1.0f / sqrtf((float) (h.n_ik * h.n_ih));
        mul(l.idx_w, cur + (size_t) c * (size_t) h.D, h.D, iw, h.n_ih, m, w);
        ScoreArgs s = {};
        s.iq = iq; s.iw = iw; s.comp = comp[(size_t) src]; s.score = score;
        s.cand = use ? cand + (size_t) c * (size_t) (1 + h.cand_k) : nullptr;
        s.n_ih = h.n_ih; s.n_ik = h.n_ik; s.stride = stride; s.key_off = h.n_kv;
        s.n_rows = use ? rows : vis(c + m - 1);
        s.cand_max = h.cand_k; s.cand_bs = h.cand_bs;
        s.iq_stride = h.n_ih * h.n_ik; s.iw_stride = h.n_ih; s.pos0 = pos0 + c; s.ratio = r;
        gpu->run(KN_SCORE, (u32) (m * ((s.n_rows + 63) / 64)), 64, s);
        DUMP("score", il, score, s.n_rows, m);
        k.score = score; k.n_rows = s.n_rows; k.pos0 = pos0 + c;
        if (make) {
            TopkArgs z = k;
            z.out = cand + (size_t) c * (size_t) (1 + h.cand_k);
            z.k = h.cand_k; z.bs = h.cand_bs;
            gpu->run(KN_TOPK, (u32) m, 1024, z);
        }
        k.out = sel + (size_t) c * (size_t) (1 + h.topk);
        k.cand = s.cand; k.cand_max = h.cand_k; k.cand_bs = h.cand_bs;
        gpu->run(KN_TOPK, (u32) m, 1024, k);
        c += m;
    }
}

// Tokens [a, n) of the batch write their key/value rows, tokens [b, n) get an output in att.
void Engine::attention(int il, int a, int b, int n) {
    const HParams & h = hp();
    const LayerWeights & l = model->layer[(size_t) il];
    const int pos0 = (int) hist.size() - n, r = h.ratio[(size_t) il];
    const size_t D = (size_t) h.D;
    const float * rope = r ? ropeC : ropeN;
    mul(l.wq_a, cur + (size_t) a * D, h.D, qr + (size_t) a * (size_t) h.q_lora, h.q_lora, n - a);
    mul(l.wkv, cur + (size_t) a * D, h.D, kv0 + (size_t) a * (size_t) h.n_kv, h.n_kv, n - a);
    PrepArgs p = {};
    p.qr = qr + (size_t) a * (size_t) h.q_lora; p.qr_norm = l.qa_norm; p.n_qr = p.qr_stride = h.q_lora;
    p.kv = kv0 + (size_t) a * (size_t) h.n_kv; p.kv_norm = l.kv_norm; p.n_kv = p.kv_stride = h.n_kv;
    p.ring = ring + (size_t) il * (size_t) ring_n * (size_t) h.n_kv; p.ring_n = ring_n;
    p.rope = rope + (size_t) a * 64; p.pos0 = pos0 + a; p.rms_eps = h.eps;
    gpu->run(KN_PREP, (u32) (n - a), 256, p);

    if (r && h.kv_src[(size_t) il] == il) {       // new compressed rows; source layers always see the whole batch
        KIRA_ASSERT(a == 0);
        for (int i = 0, m; i < n; i += m) {       // two pieces where the state rings begin anew
            const int at = (pos0 + i) % ring_n;
            m = vmin(n - i, ring_n - at);
            const size_t off = (size_t) at * (size_t) h.n_kv;
            mul(l.cmp_kv, cur + (size_t) i * D, h.D, skv[(size_t) il] + off, h.n_kv, m);
            if (r > 1) mul(l.cmp_gate, cur + (size_t) i * D, h.D, sgate[(size_t) il] + off, h.n_kv, m);
        }
        CompressArgs c = {};
        c.skv = skv[(size_t) il]; c.sgate = sgate[(size_t) il]; c.norm = l.cmp_norm; c.latent = latent; c.ikey = ikey; c.ik_norm = l.ik_norm;
        c.comp = comp[(size_t) il]; c.state_n = ring_n; c.ratio = r; c.n_kv = h.n_kv; c.n_ik = h.n_ik; c.rms_eps = h.eps;
        c.row0 = pos0 / r;
        c.rope = r == 1 ? ropeC : ropeB;
        const int m = (pos0 + n) / r - c.row0;    // rows completed by this batch
        if (m > 0) {
            gpu->run(KN_COMP1, (u32) m, (u32) h.n_kv, c);
            mul(l.idx_k, latent, h.n_kv, ikey, h.n_ik, m);
            gpu->run(KN_COMP2, (u32) m, 512, c);
        }
    }
    if (b == n) return;
    if (r && h.idx_src[(size_t) il] == il) {
        select_rows(il, b, n);
        DUMP("sel", il, (const float *) sel, 1 + h.topk, n);
        if (cand_on) DUMP("cand", il, (const float *) cand, 1 + h.cand_k, n);
    }

    for (int c = b; c < n; c += att_n) {
        const int m = vmin(att_n, n - c);
        Opt o;
        o.rope = rope + (size_t) c * 64; o.rope_mod = h.n_kv / 64;
        mul(l.wq_b, qr + (size_t) c * (size_t) h.q_lora, h.q_lora, q, h.n_head * h.n_kv, m, o);
        AttnArgs t = {};
        t.q = q; t.ring = p.ring; t.ring_n = ring_n; t.sinks = l.sinks; t.p = p_att; t.out = v_att; t.rope = rope + (size_t) c * 64;
        t.n_head = h.n_head; t.n_kv = h.n_kv; t.win = h.win; t.pos0 = pos0 + c;
        t.stride = h.n_kv + h.n_ik; t.sel_stride = 1 + h.topk;
        const int most = r ? vmin(h.topk, (pos0 + c + m) / r) : 0;        // selected rows of the last token
        t.kmax = h.win + most;
        if (most) { t.comp = comp[(size_t) h.kv_src[(size_t) il]]; t.sel = sel + (size_t) c * (size_t) t.sel_stride; }
        gpu->run(KN_ATTN_P, (u32) (m * h.n_head / 4), (u32) round_up((size_t) t.kmax, 64), t);
        gpu->run(KN_ATTN_V, (u32) (m * (h.n_head / 4) * (h.n_kv / 128)), 256, t);
        Opt g;
        g.grp_panels = l.wo_a.panels / h.o_groups; g.grp_cols = l.wo_a.cols;
        mul(l.wo_a, v_att, h.n_head * h.n_kv, oa, h.o_groups * h.o_lora, m, g);
        mul(l.wo_b, oa, h.o_groups * h.o_lora, att + (size_t) c * D, h.D, m);
    }
}

// ---------------------------------------------------------------------------------------------------- routing
static float prob(float x) { return sqrtf(x > 0 ? x + log1pf(expf(-x)) : log1pf(expf(x))); }      // the root of softplus
// The U best experts of a token from its router logits z, the best one first; w: their probabilities.
static void best_experts(const float * z, const float * bias, int E, int U, int * id, float * w) {
    // prob() between -16 and 16, to 1e-5 when interpolated: enough to see which few experts can be among the best
    static const std::vector<float> tab = [] { std::vector<float> t; for (int i = 0; i <= 1025; i++) t.push_back(prob((float) i / 32 - 16)); return t; }();
    float pr[1024], sc[1024], top[KIRA_MAXJOB];                       // top: the best scores, the lowest first
    int may[1024], m = 0;
    KIRA_ASSERT(E <= 1024 && U <= KIRA_MAXJOB);
    std::fill(top, top + U, -INFINITY);
    for (int e = 0; e < E; e++) {
        const float p = (z[e] + 16) * 32;
        const int i = (int) p;
        sc[e] = (fabsf(z[e]) < 16 ? tab[(size_t) i] + (p - (float) i) * (tab[(size_t) i + 1] - tab[(size_t) i]) : prob(z[e])) + bias[e];
        if (sc[e] > top[0]) { int u = 0; for (; u + 1 < U && top[u + 1] < sc[e]; u++) top[u] = top[u + 1]; top[u] = sc[e]; }
    }
    for (int e = 0; e < E; e++) if (!(sc[e] < top[0] - 1e-3f)) { may[m++] = e; pr[e] = prob(z[e]); sc[e] = pr[e] + bias[e]; }
    for (int u = 0; u < U; u++) {
        int b = may[0];
        for (int i = 1; i < m; i++) if (sc[may[i]] > sc[b]) b = may[i];
        id[u] = b;
        w[u] = pr[b];
        sc[b] = -INFINITY;
    }
}
void Engine::route(int il, int first, int n) {    // router logits in h_route -> experts and weights
    const HParams & h = hp();
    const LayerWeights & l = model->layer[(size_t) il];
    const int * tok = hist.data() + hist.size() - (size_t) (first + n) + first;      // the batch ends where the text ends
    const int E = h.n_expert, U = h.n_used;
    auto one = [&](int t) {
        float * w = &r_w[(size_t) (t * U)], sum = 0;
        best_experts(h_route + (size_t) (first + t) * (size_t) E, (tok[t] < 0 && !l.bias_vl.empty() ? l.bias_vl : l.bias).data(), E, U, &r_id[(size_t) (t * U)], w);
        for (int u = 0; u < U; u++) sum += w[u];
        const float f = h.w_norm && U > 1 ? h.w_scale / (sum + 1e-20f) : h.w_scale;
        for (int u = 0; u < U; u++) w[u] *= f;
    };
    if (n < 8) { for (int t = 0; t < n; t++) one(t); return; }
    std::atomic<int> next{0};
    pool->each([&](int) { for (int t; (t = next.fetch_add(4)) < n;) for (int i = t; i < vmin(t + 4, n); i++) one(i); });
}
// Prompts: which experts will layer il need for the tokens [first, n) of the batch?  Its router tells nine out of ten already from
// the input of the layer before.  A sample of the tokens is enough.  Returns the event behind it; guessed() has the answer then.
u64 Engine::guess(int il, int first, int n) {
    const HParams & h = hp();
    if (il >= h.n_layer || first >= n) return 0;
    guess_step = (n - first + GUESS - 1) / GUESS;
    guess_n = (n - first + guess_step - 1) / guess_step;
    guess_tok = hist.data() + hist.size() - (size_t) (n - first);
    mul(model->layer[(size_t) il].router, cur + (size_t) first * (size_t) h.D, h.D * guess_step, part, h.n_expert, guess_n);
    gpu->bring(h_next, part, (size_t) guess_n * (size_t) h.n_expert * 4);
    return gpu->mark(Q_MAIN);
}
std::vector<int> Engine::guessed(int il) {        // the most wanted first
    const HParams & h = hp();
    const LayerWeights & l = model->layer[(size_t) il];
    const size_t E = (size_t) h.n_expert;
    std::vector<int> cnt(E * (size_t) pool->size(), 0), v;
    std::atomic<int> next{0};
    pool->each([&](int id) {
        int e[KIRA_MAXJOB];
        float w[KIRA_MAXJOB];
        for (int t; (t = next.fetch_add(4)) < guess_n;) for (int i = t; i < vmin(t + 4, guess_n); i++) {
            best_experts(h_next + (size_t) i * E, (guess_tok[i * guess_step] < 0 && !l.bias_vl.empty() ? l.bias_vl : l.bias).data(), h.n_expert, h.n_used, e, w);
            for (int u = 0; u < h.n_used; u++) cnt[(size_t) id * E + (size_t) e[u]]++;
        }
    });
    for (size_t i = E; i < cnt.size(); i++) cnt[i % E] += cnt[i];
    for (int e = 0; e < h.n_expert; e++) if (cnt[(size_t) e]) v.push_back(e);
    std::sort(v.begin(), v.end(), [&](int a, int b) { return cnt[(size_t) a] > cnt[(size_t) b]; });
    return v;
}

// ---------------------------------------------------------------------------------------------------- forward pass
void Engine::room_for_logits(size_t rows) {
    if (rows <= logits_rows) return;
    gpu->finish(Q_MAIN);
    gpu->release_host(h_logits);
    h_logits = nullptr;                           // in case there is no memory for more
    logits_rows = 0;
    h_logits = (float *) gpu->alloc_host(rows * (size_t) hp().n_vocab * 4);
    logits_rows = rows;
}
void Engine::forward(int n, int end, bool all) {   // the last n tokens of hist; end = length of the text this call belongs to
    const HParams & h = hp();
    const int pos0 = (int) hist.size() - n;
    const size_t D = (size_t) h.D;
    const bool small = n * h.n_used <= KIRA_MAXJOB && n <= 4;
    rope_tables(pos0, n);
    embed(pos0, n);
    EmbedArgs em = {h_emb, X, h.D};
    if (!small) { gpu->copy(Q_MAIN, cur, h_emb, (size_t) n * D * 4); em.e = cur; }
    gpu->run(KN_EMBED, (u32) n, 1024, em);
    if (h.e_index[0] < 0) hcpost(0, n, nullptr, nullptr, nullptr, nullptr, &model->layer[0].hc_attn);

    int last_b = 0;
    for (int il = 0; il < h.n_layer; il++) {
        const LayerWeights & l = model->layer[(size_t) il];
        const int a = vmin(n, vmax(0, need(il, end, all) - pos0)), b = vmin(n, vmax(0, need(il + 1, end, all) - pos0));
        last_b = b;
        if (a == n) break;                        // nobody needs this layer or the ones above for these tokens
        if (h.e_index[(size_t) il] >= 0) {
            const int e = h.e_index[(size_t) il], cols = engram->cols() * h.e_dim;
            for (int c = a; c < n; c += 256) {
                const int m = vmin(256, n - c);
                const int * tok = &hist[(size_t) (pos0 + c)];
                if (std::all_of(tok, tok + m, [](int id) { return id < 0; })) continue;       // pictures get nothing from the tables
                const double t0 = now_s();
                float * hx = h_eng + (size_t) (e & 1) * 256 * (size_t) cols;
                if (c > a) gpu->finish(Q_MAIN);   // the staging buffer may still be read
                engram->get(e, c, m, hx);
                prof.engram += now_s() - t0;
                gpu->bring(eng_x, hx, (size_t) m * (size_t) cols * 4);
                mul(l.engram, eng_x, cols, eng_y, 5 * h.D, m);
                for (int i = 0, k; i < m; i = k) {
                    for (k = i; k < m && (tok[k] < 0) == (tok[i] < 0); k++) {}
                    if (tok[i] < 0) continue;
                    EngramArgs g = {X + (size_t) (c + i) * 4 * D, eng_y + (size_t) i * 5 * D, l.engram_gate, h.D, h.eps};
                    gpu->run(KN_ENGRAM, (u32) (k - i), 1024, g);
                }
            }
            hcpost(a, n - a, nullptr, nullptr, nullptr, nullptr, &l.hc_attn);
        }
        if (h.e_index[(size_t) il] >= 0) DUMP("engram_out", il, X, h.D, 4, n);
        hcfin(a, n - a, &l.hc_attn, mixA, il ? mixF : nullptr, l.attn_norm, false);
        DUMP("attn_norm", il, cur, h.D, n);
        attention(il, a, b, n);
        DUMP("qr_norm", il, qr, h.q_lora, n);
        DUMP("q", il, q, h.n_kv, h.n_head, n);
        DUMP("attn_derope", il, v_att, h.n_kv, h.n_head, n);
        DUMP("attn_out", il, att, h.D, n);
        if (b == n) continue;
        const int m = n - b;
        hcpost(b, m, att, nullptr, nullptr, mixA, &l.hc_ffn);
        DUMP("hc_attn_post", il, X, h.D, 4, n);
        hcfin(b, m, &l.hc_ffn, mixF, mixA, l.ffn_norm, small);
        DUMP("ffn_norm", il, cur, h.D, n);
        const size_t o = (size_t) b * D;
        mul(l.router, cur + o, h.D, small ? h_route + (size_t) b * (size_t) h.n_expert : part, h.n_expert, m);   // small: straight into host memory
        if (!small) gpu->copy(Q_MAIN, h_route + (size_t) b * (size_t) h.n_expert, part, (size_t) m * (size_t) h.n_expert * 4);
        const u64 ev = gpu->mark(Q_MAIN);
        // the shared expert does not need the routing
        if (l.sh_gate.type == l.sh_up.type && m <= 12) {
            GateUpArgs g = {};
            for (int t = 0; t < m; t++) g.job[t] = {(const u8 *) l.sh_gate.w, t, 1};
            g.off_up = (size_t) ((const u8 *) l.sh_up.w - (const u8 *) l.sh_gate.w);
            g.panels = g.ppp = l.sh_gate.panels; g.nb = l.sh_gate.nb;
            g.nw = gpu->waves_for(2 * m * g.panels, vmin(8, g.nb));
            g.x = cur + o; g.x_stride = h.D; g.a = sh_g; g.a_stride = h.n_ff; g.lim = h.clamp;
            gpu->run(KN_GATEUP, (u32) (m * g.panels), (u32) (128 * g.nw), g, l.sh_gate.type, true);
        } else {
            mul(l.sh_gate, cur + o, h.D, sh_g, h.n_ff, m);
            mul(l.sh_up, cur + o, h.D, sh_u, h.n_ff, m);
            ActArgs z = {sh_g, sh_u, sh_g, h.n_ff, h.n_ff, h.n_ff, h.clamp};
            gpu->run(KN_ACT, (u32) m, 256, z);
        }
        mul(l.sh_down, sh_g, h.n_ff, sh + o, h.D, m);
        const u64 ev_next = small ? 0 : guess(il + 1, vmin(n, vmax(0, need(il + 2, end, all) - pos0)), n);

        double t0 = now_s();
        if (small) gpu->wait(ev); else while (!gpu->done(ev)) { exp->feed(); cpu_relax(); }
        double t1 = now_s();
        prof.route_wait += t1 - t0;
        route(il, b, m);
        bool on_cpu = false, on_gpu = true;
        const Route r = {r_id.data(), r_w.data()};
        if (small) on_gpu = exp->few(il, m, cur + o, h_cur + o, r, moe + o, h_moe + o, on_cpu);
        else {
            exp->many(il, m, cur + o, h_cur, r, moe + o, h_moe);
            if (ev_next) { gpu->wait(ev_next); exp->ahead(il + 1, guessed(il + 1)); }
        }
        prof.few += now_s() - t1;
        DUMP("ffn_moe_logits", il, h_route, h.n_expert, n);
        DUMP("ffn_shexp", il, sh, h.D, n);
#ifdef KIRA_DUMP
        {
            gpu->finish(Q_MAIN);
            std::vector<float> z((size_t) n * D);
            for (size_t i = 0; i < z.size(); i++) z[i] = (on_gpu ? moe[i] : 0) + (on_cpu ? h_moe[i] : 0);
            DUMP("ffn_moe_out", il, z.data(), h.D, n);
        }
#endif
        const HcWeights * next = il + 1 < h.n_layer && h.e_index[(size_t) il + 1] < 0 ? &model->layer[(size_t) il + 1].hc_attn : nullptr;
        hcpost(b, m, sh, on_gpu ? moe : nullptr, on_cpu ? h_moe : nullptr, mixF, next);
        DUMP("l_out", il, X, h.D, 4, n);
        // h_moe is read by the kernel just queued; the next layer writes it only after its own routing event, which lies behind
    }
    if (last_b < n && need(h.n_layer, end, all) - pos0 < n) {
        const int m = n - last_b;
        room_for_logits((size_t) m);
        hcfin(last_b, m, nullptr, nullptr, mixF, model->output_norm, false);
        for (int c = 0; c < m; c += 64) {         // many tokens by way of X, which is free by now: the tensor cores write 8 bytes at a time, too few for host memory
            const int k = vmin(64, m - c);
            const size_t bytes = (size_t) k * (size_t) h.n_vocab * 4;
            float * out = h_logits + (size_t) c * (size_t) h.n_vocab;
            const bool direct = k <= 12 || bytes > work_n;
            mul(model->output, cur + (size_t) (last_b + c) * D, h.D, direct ? out : X, h.n_vocab, k);
            if (!direct) gpu->copy(Q_MAIN, out, X, bytes);
        }
    }
    gpu->finish(Q_MAIN);
#ifdef KIRA_DUMP
    dump_batch++;
#endif
    ring_hi = vmax(ring_hi, pos0 + n);
    ring_lo = vmax(ring_lo, ring_hi - ring_n);
}

void Engine::embed(int pos0, int n) {
    const size_t D = (size_t) hp().D;
    PicturePtr p;
    for (int i = 0, k; i < n; i = k) {
        const int * tok = &hist[(size_t) pos0];
        for (k = i + 1; k < n && tok[i] >= 0 && tok[k] >= 0; k++) {}
        if (tok[i] >= 0) { model->embed(tok + i, k - i, h_emb + (size_t) i * D); continue; }
        if (!p || p->serial != Picture::serial_of(tok[i])) p = opt.pictures->find(Picture::serial_of(tok[i]));
        KIRA_ASSERT(p && !p->rows.empty());
        memcpy(h_emb + (size_t) i * D, &p->rows[(size_t) Picture::index_of(tok[i]) * D], D * 4);
    }
}
// Makes sure that the embeddings of all pictures in these tokens are there.
bool Engine::look(const int * tok, int n, const std::function<bool()> & go_on) {
    std::vector<PicturePtr> need;
    for (int i = 0; i < n; i++) if (tok[i] < 0) {
        const int s = Picture::serial_of(tok[i]);
        if (!need.empty() && need.back()->serial == s) continue;
        KIRA_CHECK(vis, "the text holds a picture, but there is no vision encoder");
        PicturePtr p = opt.pictures->find(s);
        KIRA_CHECK(p && Picture::index_of(tok[i]) < p->tokens(), "a picture of the text is no longer there");
        need.push_back(p);
    }
    if (need.empty()) return true;
    const size_t most = (size_t) 256 << 20;       // of embeddings that wait for the same picture to come again
    size_t sum = 0;
    for (const PicturePtr & p : seen) sum += p->rows.size() * 4;
    while (sum > most) {
        sum -= seen.front()->rows.size() * 4;
        seen.front()->rows = std::vector<float>();
        seen.pop_front();
    }
    for (const PicturePtr & p : need) if (p->rows.empty()) {
        if (!go_on()) return false;
        const double t0 = now_s();
        see(*p);
        seen.push_back(p);
        prof.vision += now_s() - t0;
    }
    return true;
}

const float * Engine::eval(const int * tok, int n, bool all) {
    KIRA_CHECK(n > 0, "nothing to evaluate");
    KIRA_CHECK((int) hist.size() + n <= n_ctx, "the context of %d tokens is full (raise --ctx)", n_ctx);
    const HParams & h = hp();
    const double t0 = now_s();
    const u64 l0 = gpu->launches;
    const int start = (int) hist.size(), end = start + n;
    const bool batch = n * h.n_used > KIRA_MAXJOB || n > 4;
    KIRA_CHECK(reaches(end), "the window at position %d was not computed", start);
    // rows below this position are missing in the upper layers when the prompt is worked off without them
    const int from = need(h.n_layer - 1, end, all);
    if (from > full_from && from > start) full_from = from;
    std::vector<float> keep;
    for (int i = 0; i < n;) {
        const int m = vmin(n - i, batch ? ub : 4);
        if (!look(tok + i, m, [&] { return !on_progress || on_progress(i, n); })) return nullptr;
        if (engram->cols()) {                     // the rows of this batch, and those of the next while the GPU works on this one
            const int before = h.e_ngram - 1, k = vmin(n - i - m, batch ? ub : 4);
            std::vector<int> t((size_t) (before + m + k), -1);
            for (int j = 0; j < (int) t.size(); j++) { const int p = i - before + j; if (p >= 0) t[(size_t) j] = tok[p]; else if (start + p >= 0) t[(size_t) j] = hist[(size_t) (start + p)]; }
            engram->start(t.data(), start + i, m);
            if (k) engram->ahead(t.data() + m, start + i + m, k);
        }
        hist.insert(hist.end(), tok + i, tok + i + m);
        forward(m, end, all);
        if (all && m < n) keep.insert(keep.end(), h_logits, h_logits + (size_t) m * (size_t) h.n_vocab);
        i += m;
        if (i < n && on_progress && !on_progress(i, n)) return nullptr;
    }
    if (!keep.empty()) {
        room_for_logits((size_t) n);
        memcpy(h_logits, keep.data(), keep.size() * 4);
    }
    prof.total += now_s() - t0;
    prof.tokens += (u64) n;
    prof.launches += gpu->launches - l0;
    return h_logits;
}

// ---------------------------------------------------------------------------------------------------- going back
void Engine::drop(int n) {
    const int p = (int) hist.size() - n;
    KIRA_CHECK(n >= 0 && p >= 0, "cannot take back %d tokens", n);
    const int w = hp().win - 1;
    KIRA_CHECK(vmax(0, p - w) >= ring_lo, "tokens too far back to take back");
    KIRA_CHECK(vmax(0, p - w) >= full_from || full_from == 0, "the window at position %d was not computed", p);
    hist.resize((size_t) p);
}
void Engine::checkpoint(int back) {
    const HParams & h = hp();
    const int p = (int) hist.size() - back, n = vmin(p, h.win);
    if (p <= 0 || back > ub) return;
    for (const Snap & s : snaps) if (s.pos == p) return;
    exp->settle();
    gpu->finish(Q_MAIN);
    const size_t row = (size_t) h.n_kv * 2;
    Snap s;
    s.pos = p;
    s.full_from = full_from;
    s.rows.resize((size_t) h.n_layer * (size_t) n * row + (size_t) h.n_layer * 2 * (size_t) h.n_kv * 4);
    u8 * d = s.rows.data();
    for (int il = 0; il < h.n_layer; il++) for (int i = 0; i < n;) {       // rows p-n .. p-1, in at most two pieces
        const int at = (p - n + i) % ring_n, m = vmin(n - i, ring_n - at);
        gpu->copy(Q_MAIN, d, ring + ((size_t) il * (size_t) ring_n + (size_t) at) * (size_t) h.n_kv, (size_t) m * row);
        d += (size_t) m * row;
        i += m;
    }
    for (int il = 0; il < h.n_layer; il++) if (sgate[(size_t) il]) {       // half-finished pair
        const size_t o = (size_t) ((p - 1) % ring_n) * (size_t) h.n_kv;
        gpu->copy(Q_MAIN, d, skv[(size_t) il] + o, (size_t) h.n_kv * 4);
        gpu->copy(Q_MAIN, d + (size_t) h.n_kv * 4, sgate[(size_t) il] + o, (size_t) h.n_kv * 4);
        d += 2 * (size_t) h.n_kv * 4;
    }
    gpu->finish(Q_MAIN);
    if (snaps.size() >= 24) snaps.erase(snaps.begin() + 1);
    snaps.push_back(std::move(s));
    std::sort(snaps.begin(), snaps.end(), [](const Snap & a, const Snap & b) { return a.pos < b.pos; });
}
// Between the GPU and ordinary memory by way of a locked buffer: the runtime would lock each piece of more than 1 MB for its copy.
void Engine::carry(void * dst, const void * src, size_t n, bool up) {
    const size_t most = (size_t) ub * (size_t) hp().D * 4;
    gpu->finish(Q_MAIN);
    for (size_t o = 0; o < n; o += most) {
        const size_t m = vmin(most, n - o);
        const u8 * s = (const u8 *) src + o;
        if (up) memcpy(h_moe, s, m);
        gpu->copy(Q_MAIN, up ? (u8 *) dst + o : (u8 *) h_moe, up ? (const u8 *) h_moe : s, m);
        gpu->finish(Q_MAIN);
        if (!up) memcpy((u8 *) dst + o, h_moe, m);
    }
}
void Engine::park() {                             // another conversation is about to overwrite this one
    checkpoint();
    Talk t;
    t.hist = hist;
    for (size_t i = 0; i < snaps.size(); i++) if (!i || i + 3 >= snaps.size()) t.snaps.push_back(snaps[i]);     // the first: others may share the text up to there
    size_t n = 0;
    for (int il = 0; il < hp().n_layer; il++) n += comp_bytes(il, (int) hist.size());
    t.comp.resize(n);
    u8 * d = t.comp.data();
    for (int il = 0; il < hp().n_layer; il++) if (const size_t b = comp_bytes(il, (int) hist.size())) { carry(d, comp[(size_t) il], b, false); d += b; }
    talks.push_back(std::move(t));
    for (;;) {
        size_t all = 0;
        for (const Talk & x : talks) { all += x.comp.size(); for (const Snap & s : x.snaps) all += s.rows.size(); }
        if (all <= TALKS) break;
        talks.erase(talks.begin());
    }
}
int Engine::resume(const Talk & t, int c) {       // its first c tokens; the window comes with one of the snapshots
    restart();
    hist.assign(t.hist.begin(), t.hist.begin() + c);
    for (const Snap & s : t.snaps) if (s.pos <= c) snaps.push_back(s);
    const u8 * s = t.comp.data();
    for (int il = 0; il < hp().n_layer; il++) { if (const size_t b = comp_bytes(il, c)) carry(comp[(size_t) il], s, b, true); s += comp_bytes(il, (int) t.hist.size()); }
    return c;
}
int Engine::reuse(const std::vector<int> & prompt) {
    const HParams & h = hp();
    auto common = [&](const std::vector<int> & v) { int c = 0; while (c < (int) v.size() && c + 1 < (int) prompt.size() && v[(size_t) c] == prompt[(size_t) c]) c++; return c; };
    const int w = h.win - 1;
    // the upper layers have no rows before `from`; that does not matter to a prompt that ends late enough to skip them again
    auto whole = [&](int p, int from) { return from == 0 || p - w >= from || (int) prompt.size() >= from + h.win; };
    auto last = [&](const std::vector<Snap> & v, int c) { int b = -1; for (size_t i = 0; i < v.size(); i++) if (v[i].pos <= c && whole(v[i].pos, v[i].full_from)) b = (int) i; return b; };
    int c = common(hist), best = last(snaps, c);
    bool direct = (c == (int) hist.size() || (vmax(0, c - w) >= ring_lo && (c % 2 == 0 || c > half_from))) && whole(c, full_from);
    int from = direct ? c : best < 0 ? 0 : snaps[(size_t) best].pos, other = -1;
    for (size_t i = 0; i < talks.size(); i++) {   // does one that waits know more of the prompt?
        const int b = last(talks[i].snaps, common(talks[i].hist));
        if (b >= 0 && talks[i].snaps[(size_t) b].pos > from) { from = talks[i].snaps[(size_t) b].pos; other = (int) i; }
    }
    Talk t;
    if (other >= 0) { t = std::move(talks[(size_t) other]); talks.erase(talks.begin() + other); }
    if (!snaps.empty() && snaps.back().pos > (other < 0 ? c : 0)) { park(); best = last(snaps, c); }       // it may have dropped a snapshot
    if (other >= 0) {
        c = resume(t, common(t.hist));
        best = last(snaps, c);
        direct = false;
        if (t.snaps.back().pos > c) talks.push_back(std::move(t));       // the prompt leaves it before its end
    }
    if (!direct || c == 0) {
        if (best < 0) { restart(); return 0; }
        const Snap & s = snaps[(size_t) best];
        const int p = s.pos, n = vmin(p, h.win);
        const size_t row = (size_t) h.n_kv * 2;
        gpu->finish(Q_MAIN);
        const u8 * d = s.rows.data();
        for (int il = 0; il < h.n_layer; il++) for (int i = 0; i < n;) {
            const int at = (p - n + i) % ring_n, m = vmin(n - i, ring_n - at);
            gpu->copy(Q_MAIN, ring + ((size_t) il * (size_t) ring_n + (size_t) at) * (size_t) h.n_kv, d, (size_t) m * row);
            d += (size_t) m * row;
            i += m;
        }
        for (int il = 0; il < h.n_layer; il++) if (sgate[(size_t) il]) {
            const size_t o = (size_t) ((p - 1) % ring_n) * (size_t) h.n_kv;
            gpu->copy(Q_MAIN, skv[(size_t) il] + o, d, (size_t) h.n_kv * 4);
            gpu->copy(Q_MAIN, sgate[(size_t) il] + o, d + (size_t) h.n_kv * 4, (size_t) h.n_kv * 4);
            d += 2 * (size_t) h.n_kv * 4;
        }
        gpu->finish(Q_MAIN);
        hist.resize((size_t) p);
        full_from = vmax(s.full_from, vmax(0, p - h.win));
        ring_lo = vmax(0, p - w);                 // the oldest row was perhaps overwritten before the snapshot was taken
        half_from = p - 1;                        // a snapshot holds only the last of them
        ring_hi = p;
        c = p;
    }
    hist.resize((size_t) c);
    while (!snaps.empty() && snaps.back().pos > c) snaps.pop_back();
    return c;
}
