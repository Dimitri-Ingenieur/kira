// SPDX-License-Identifier: Apache-2.0
#include "model.h"
#include "quant.h"
#include <algorithm>
#include <exception>
#include <mutex>

void HParams::read(const Gguf & g) {
    KIRA_CHECK(g.arch == "deepseek41", "this engine runs DeepSeek V4.1 (deepseek41); the file holds '%s'", g.arch.c_str());
    auto N = [&](const char * k) { return (int) g.need_num(k); };
    n_layer = N(".block_count");
    D = N(".embedding_length");
    n_head = N(".attention.head_count");
    n_kv = N(".attention.key_length");
    n_rot = N(".rope.dimension_count");
    q_lora = N(".attention.q_lora_rank");
    o_lora = N(".attention.output_lora_rank");
    o_groups = N(".attention.output_group_count");
    n_ff = N(".expert_feed_forward_length");
    n_expert = N(".expert_count");
    n_used = N(".expert_used_count");
    n_shared = N(".expert_shared_count");
    win = N(".attention.sliding_window");
    n_ih = N(".attention.indexer.head_count");
    n_ik = N(".attention.indexer.key_length");
    topk = N(".attention.indexer.top_k");
    sink_iters = N(".hyper_connection.sinkhorn_iterations");
    hc_eps = (float) g.need_flt(".hyper_connection.epsilon");
    eps = (float) g.need_flt(".attention.layer_norm_rms_epsilon");
    w_scale = (float) g.need_flt(".expert_weights_scale");
    w_norm = g.num(".expert_weights_norm", 1) != 0;
    rope_base = g.flt(".rope.freq_base", 10000);
    rope_base_c = g.need_flt(".attention.compress_rope_freq_base");
    ctx_train = g.num(".context_length", 1 << 20);
    yarn_factor = g.flt(".rope.scaling.factor", 1);
    yarn_orig = g.num(".rope.scaling.original_context_length", ctx_train);
    yarn_fast = g.flt(".rope.scaling.yarn_beta_fast", 32);
    yarn_slow = g.flt(".rope.scaling.yarn_beta_slow", 1);
    KIRA_CHECK(N(".hyper_connection.count") == 4, "only 4 hyper-connection streams are supported");
    KIRA_CHECK(N(".expert_gating_func") == 4, "unexpected router function %d (sqrt-softplus expected)", N(".expert_gating_func"));
    KIRA_CHECK(g.num(".hash_layer_count", 0) == 0, "hash-routed layers are not supported");
    const GgufValue * c = g.get(".swiglu_clamp_exp"), * cs = g.get(".swiglu_clamp_shexp");
    KIRA_CHECK(c && c->size(), "metadata swiglu_clamp_exp is missing");
    clamp = (float) c->f();
    for (const GgufValue * v : {c, cs}) if (v) for (size_t i = 0; i < v->size() && (int) i < n_layer; i++)
        KIRA_CHECK((float) v->f(i) == clamp, "different SwiGLU limits per layer are not supported");
    KIRA_CHECK(clamp > 1e-6f, "a SwiGLU limit is expected");
    KIRA_CHECK(n_shared == 1, "%d shared experts are not supported", n_shared);
    KIRA_CHECK(D % 256 == 0 && n_ff % 256 == 0 && q_lora % 256 == 0 && n_kv % 128 == 0 && n_kv <= 512 && q_lora <= 1280 && n_rot == 64 &&
             n_ik == 128 && n_head % 4 == 0 && n_used <= 16 && topk + win <= 1024, "model dimensions outside the range of the GPU kernels");

    const GgufValue * r = g.get(".attention.compress_ratios"), * ks = g.get(".attention.kv_source_layers"), * is = g.get(".attention.indexer.source_layers");
    KIRA_CHECK(r && ks && is && (int) r->size() >= n_layer, "metadata of the compressed attention is missing");
    auto has = [](const GgufValue * v, int il) { for (size_t i = 0; i < v->size(); i++) if (v->i(i) == il) return true; return false; };
    int k = -1, x = -1;
    for (int il = 0; il < n_layer; il++) {
        ratio.push_back((int) r->i((size_t) il));
        if (has(ks, il)) k = il;
        if (has(is, il)) x = il;
        KIRA_CHECK(ratio[(size_t) il] >= 0 && ratio[(size_t) il] <= 2, "layer %d: compression ratio %d", il, ratio[(size_t) il]);
        kv_src.push_back(ratio[(size_t) il] ? k : -1);
        idx_src.push_back(ratio[(size_t) il] ? x : -1);
        if (ratio[(size_t) il]) {
            KIRA_CHECK(k >= 0 && x >= k && ratio[(size_t) k] == ratio[(size_t) il] && ratio[(size_t) x] == ratio[(size_t) il], "layer %d: no matching source layer", il);
            last_src = vmax(last_src, k);
        }
    }
    cand_src = (int) g.num(".attention.indexer.candidate_source_layer", -1);
    if (cand_src >= 0) {
        cand_k = N(".attention.indexer.candidate_top_k_blocks");
        cand_bs = N(".attention.indexer.candidate_block_size");
        KIRA_CHECK(cand_bs >= 1 && cand_bs <= 8 && cand_k * cand_bs >= topk, "candidate blocks of %d x %d", cand_k, cand_bs);
    }

    e_index.assign((size_t) n_layer, -1);
    if (const GgufValue * el = g.get(".ple.layers")) {
        for (size_t i = 0; i < el->size(); i++) { e_layers.push_back((int) el->i(i)); e_index[(size_t) el->i(i)] = (int) i; }
        e_ngram = N(".ple.ngram_size");
        e_heads = N(".ple.heads_per_ngram");
        e_dim = N(".embedding_length_per_layer_input");
        e_pad = N(".engram.pad_token_id");
        auto big = [&](const char * key) {
            const GgufValue * v = g.get(key);
            KIRA_CHECK(v, "metadata %s is missing", key);
            std::vector<u64> o;
            for (size_t i = 0; i < v->size(); i++) o.push_back(v->big.empty() ? (u64) v->num[i] : v->big[i]);
            return o;
        };
        e_mult = big(".ple.layer_multipliers");
        e_prime = big(".ple.head_vocab_sizes");
        e_off = big(".ple.head_offsets");
        for (u64 v : big(".engram.token_map")) e_map.push_back((int) v);
        const size_t nc = (size_t) ((e_ngram - 1) * e_heads);
        KIRA_CHECK(e_mult.size() == e_layers.size() * (size_t) e_ngram && e_prime.size() == e_layers.size() * nc && e_off.size() == e_prime.size() &&
                 (size_t) e_pad < e_map.size(), "the Engram metadata is inconsistent");
    }
}

// f(i) for i = 0, step, 2 step, ... below n on all workers.  A failed read must not end a worker, and with it the program: the
// exception goes to the caller.
template <class F> static void share(Pool & pool, int n, int step, F f) {
    std::atomic<int> next{0};
    std::mutex mx;
    std::exception_ptr err;
    pool.each([&](int) {
        try { for (int i; (i = next.fetch_add(step)) < n;) f(i); }
        catch (...) { std::lock_guard<std::mutex> l(mx); if (!err) err = std::current_exception(); next = n; }
    });
    if (err) std::rethrow_exception(err);
}

// ---------------------------------------------------------------------------------------------------- dense weights
void Model::push(void * dst, const void * src, size_t n) {
    if (!staging) { staging_n = 64 << 20; staging = gpu.alloc_host(staging_n); }
    for (size_t o = 0; o < n; o += staging_n) {
        const size_t c = vmin(n - o, staging_n), part = round_up(c / (size_t) pool.size() + 1, 4096);
        pool.each([&](int t) { const size_t a = (size_t) t * part; if (a < c) memcpy((u8 *) staging + a, (const u8 *) src + o + a, vmin(part, c - a)); });
        gpu.copy(Q_UP, (u8 *) dst + o, staging, c);
        gpu.wait(gpu.mark(Q_UP));
    }
}
Dense Model::load(const std::string & name, i64 rows, i64 cols, bool need) {
    Dense d;
    const GgufTensor * t = g.find(name);
    if (!t && !need) return d;
    KIRA_CHECK(t, "tensor %s is missing", name.c_str());
    KIRA_CHECK(t->ne[0] == cols && t->rows() == rows, "tensor %s: %lld x %lld, expected %lld x %lld", name.c_str(), (long long) t->rows(),
             (long long) t->ne[0], (long long) rows, (long long) cols);
    KIRA_CHECK(can_dequant(t->type), "tensor %s: type %s is not supported", name.c_str(), type_name(t->type));
    d.type = dense_target(t->type);
    d.rows = (int) rows;
    d.cols = (int) cols;
    d.panels = (int) ((rows + 63) / 64);
    d.nb = (int) (cols / 256);
    const size_t n = packed_dense_bytes(d.type, rows, cols), pb = n / (size_t) d.panels, rb = t->row_bytes();
    packed.resize(n);
    share(pool, d.panels, 4, [&](int p) {         // everybody reads: the SSD is fast only with several requests at a time
        thread_local AlignedBuf raw;
        const i64 r = (i64) p * 64, m = vmin<i64>(256, rows - r);
        pack_dense(t->type, d.type, g.read_direct(*t, (u64) r * rb, (u64) m * rb, raw), m, cols, packed.p + (size_t) p * pb);
    });
    d.w = gpu.alloc(n);
    owned.push_back(d.w);
    gpu_bytes += n;
    push(d.w, packed.p, n);
    return d;
}
float * Model::vec(const std::string & name, i64 n) {
    const GgufTensor & t = g.need(name);
    KIRA_CHECK(t.ne[0] * t.rows() == n, "tensor %s: %lld values, expected %lld", name.c_str(), (long long) (t.ne[0] * t.rows()), (long long) n);
    std::vector<u8> r(t.bytes);
    std::vector<float> v((size_t) n);
    g.read(t, 0, t.bytes, r.data());
    for (i64 i = 0; i < t.rows(); i++) dequant_row(t.type, r.data() + (size_t) i * t.row_bytes(), v.data() + i * t.ne[0], t.ne[0]);
    void * p = gpu.alloc((size_t) n * 4);
    owned.push_back(p);
    gpu_bytes += (size_t) n * 4;
    push(p, v.data(), (size_t) n * 4);
    return (float *) p;
}
HcWeights Model::hc(const std::string & pre) {
    HcWeights h;
    const GgufTensor & t = g.need(pre + "_fn.weight");
    const i64 W = 4 * (i64) hp.D;
    KIRA_CHECK(t.ne[0] == W && t.rows() == 24, "tensor %s_fn has an unexpected shape", pre.c_str());
    std::vector<u8> r(t.bytes);
    std::vector<float> f((size_t) W * 24), o((size_t) W * 24);
    g.read(t, 0, t.bytes, r.data());
    for (i64 i = 0; i < 24; i++) dequant_row(t.type, r.data() + (size_t) i * t.row_bytes(), &f[(size_t) (i * W)], W);
    for (i64 d = 0; d < W; d++) for (i64 i = 0; i < 24; i++) o[(size_t) (d * 24 + i)] = f[(size_t) (i * W + d)];   // [stream][dim][24]
    h.fn = (float *) gpu.alloc(o.size() * 4);
    owned.push_back(h.fn);
    gpu_bytes += o.size() * 4;
    push(h.fn, o.data(), o.size() * 4);
    h.scale = vec(pre + "_scale.weight", 3);
    h.base = vec(pre + "_base.weight", 24);
    return h;
}

Model::Model(Gguf & g_, Gpu & gpu_, Pool & pool_) : g(g_), gpu(gpu_), pool(pool_) {
    hp.read(g);
    const HParams & h = hp;
    emb = &g.need("token_embd.weight");
    hp.n_vocab = (int) emb->rows();
    KIRA_CHECK(emb->ne[0] == h.D && can_dequant(emb->type), "unexpected token embedding");
    output_norm = vec("output_norm.weight", h.D);
    output = load("output.weight", h.n_vocab, h.D);
    layer.resize((size_t) h.n_layer);
    const int nq = h.n_head * h.n_kv;
    for (int il = 0; il < h.n_layer; il++) {
        const std::string p = strf("blk.%d.", il);
        LayerWeights & l = layer[(size_t) il];
        l.attn_norm = vec(p + "attn_norm.weight", h.D);
        l.sinks = vec(p + "attn_sinks.weight", h.n_head);
        l.wq_a = load(p + "attn_q_a.weight", h.q_lora, h.D);
        l.qa_norm = vec(p + "attn_q_a_norm.weight", h.q_lora);
        l.wq_b = load(p + "attn_q_b.weight", nq, h.q_lora);
        l.wkv = load(p + "attn_kv.weight", h.n_kv, h.D);
        l.kv_norm = vec(p + "attn_kv_a_norm.weight", h.n_kv);
        l.wo_a = load(p + "attn_output_a.weight", h.o_groups * h.o_lora, nq / h.o_groups);
        l.wo_b = load(p + "attn_output_b.weight", h.D, h.o_groups * h.o_lora);
        l.hc_attn = hc(p + "hc_attn");
        l.hc_ffn = hc(p + "hc_ffn");
        if (h.kv_src[(size_t) il] == il) {
            l.cmp_kv = load(p + "attn_compressor_kv.weight", h.n_kv, h.D);
            l.cmp_norm = vec(p + "attn_compressor_norm.weight", h.n_kv);
            if (h.ratio[(size_t) il] > 1) l.cmp_gate = load(p + "attn_compressor_gate.weight", h.n_kv, h.D);
            l.idx_k = load(p + "indexer.attn_k.weight", h.n_ik, h.n_kv);
            l.ik_norm = vec(p + "indexer.k_norm.weight", h.n_ik);
        }
        if (h.idx_src[(size_t) il] == il) {
            l.idx_q = load(p + "indexer.attn_q_b.weight", h.n_ih * h.n_ik, h.q_lora);
            l.idx_w = load(p + "indexer.proj.weight", h.n_ih, h.D);
        }
        if (h.e_index[(size_t) il] >= 0) {
            l.engram = load(p + "engram_kv.weight", 5 * h.D, (h.e_ngram - 1) * h.e_heads * h.e_dim);
            l.engram_gate = vec(p + "engram_gate.weight", 4 * h.D);
        }
        l.router = load(p + "ffn_gate_inp.weight", h.n_expert, h.D);
        l.ffn_norm = vec(p + "ffn_norm.weight", h.D);
        l.sh_gate = load(p + "ffn_gate_shexp.weight", h.n_ff, h.D);
        l.sh_up = load(p + "ffn_up_shexp.weight", h.n_ff, h.D);
        l.sh_down = load(p + "ffn_down_shexp.weight", h.D, h.n_ff);
        const GgufTensor & b = g.need(p + "exp_probs_b.bias");
        KIRA_CHECK(b.ne[0] == h.n_expert && b.type == VT_F32, "unexpected routing bias in layer %d", il);
        l.bias.resize((size_t) h.n_expert);
        g.read(b, 0, b.bytes, l.bias.data());
        if (const GgufTensor * v = g.find(p + "exp_probs_b_vl.bias")) {
            KIRA_CHECK(v->ne[0] == h.n_expert && v->type == VT_F32, "unexpected routing bias for pictures in layer %d", il);
            l.bias_vl.resize((size_t) h.n_expert);
            g.read(*v, 0, v->bytes, l.bias_vl.data());
        }
    }
    gpu.release_host(staging);
    staging = nullptr;
    packed.clear();                               // memory that the experts can use
}
Model::~Model() {
    for (void * p : owned) gpu.release(p);
    if (staging) gpu.release_host(staging);
}
void Model::embed(const int * tok, int n, float * out) {
    const size_t rb = emb->row_bytes(), D = (size_t) hp.D;
    auto one = [&](int i) {
        thread_local std::vector<u8> r;
        r.resize(rb);
        KIRA_CHECK(tok[i] >= 0 && tok[i] < hp.n_vocab, "token %d is outside the vocabulary", tok[i]);
        g.read(*emb, (u64) tok[i] * rb, rb, r.data());
        dequant_row(emb->type, r.data(), out + (size_t) i * D, (i64) D);
    };
    if (n < 16) { for (int i = 0; i < n; i++) one(i); return; }
    for (int i = 0; i < n; i++) KIRA_CHECK(tok[i] >= 0 && tok[i] < hp.n_vocab, "token %d is outside the vocabulary", tok[i]);
    share(pool, n, 1, one);
}

// ---------------------------------------------------------------------------------------------------- n-gram memory
constexpr int EC_BITS = 16;      // cached rows
Engram::Engram(const Gguf & g_, const HParams & h, Pool & p) : g(g_), hp(h), pool(p), t(nullptr) {
    if (h.e_layers.empty()) return;
    t = &g.need("per_layer_token_embd.weight");
    n_cols = (h.e_ngram - 1) * h.e_heads;
    row_bytes = t->row_bytes();
    KIRA_CHECK(t->ne[0] == h.e_dim && can_dequant(t->type), "the Engram table has an unexpected shape or type (%s)", type_name(t->type));
    for (size_t c = 0; c < h.e_prime.size(); c++)
        KIRA_CHECK(h.e_prime[c] >= 2 && (i64) (h.e_off[c] + h.e_prime[c]) <= t->rows(), "the Engram table is too small");
    for (Batch & b : two) for (size_t e = 0; e < h.e_layers.size(); e++) b.grp.emplace_back(new IoPool::Group);
    tag.assign(1u << EC_BITS, 0xffffffffu);
    cache.resize(row_bytes << EC_BITS);
    pool.lead(false);                             // threads inherit the core of the one that starts them
    io.reset(new IoPool(96));                     // more do not make an SSD faster
    pool.lead(true);
}
static inline u32 ec_slot(u32 id, int bits = EC_BITS) { return (id * 2654435769u) >> (32 - bits); }

void Engram::retire(Batch & b) {                  // its reads end, and its rows move into the cache
    bool good = b.n > 0;                          // a failed read was the last call's error, not one of this call
    for (auto & q : b.grp) { IoPool::drain(*q); good &= !q->bad.exchange(false); }
    if (good) for (u32 i : b.miss) {
        const u32 s = ec_slot(b.ids[i]);
        tag[s] = b.ids[i];
        memcpy(&cache[s * row_bytes], &b.rows[i * row_bytes], row_bytes);
    }
    b.miss.clear();
    b.n = 0;
}
void Engram::start(const int * hist, i64 pos0, int n) {
    if (!n_cols) return;
    retire(two[now]);
    now ^= 1;
    Batch & b = two[now];
    bool good = true;                             // what failed ahead of time gets a second chance
    for (auto & q : b.grp) good &= !q->bad;
    if (good && b.n == n && b.pos0 == pos0 && std::equal(b.hist.begin(), b.hist.end(), hist)) return;      // on its way already
    retire(b);
    begin(b, hist, pos0, n, true);
}
void Engram::ahead(const int * hist, i64 pos0, int n) {
    if (!n_cols) return;
    retire(two[now ^ 1]);
    begin(two[now ^ 1], hist, pos0, n, false);
}
void Engram::begin(Batch & b, const int * hist, i64 pos0, int n, bool urgent) {
    const int ng = hp.e_ngram, nm = (int) hp.e_layers.size();
    b.pos0 = pos0;
    b.hist.assign(hist, hist + n + ng - 1);
    b.ids.resize((size_t) nm * (size_t) n * (size_t) n_cols);
    b.from.resize(b.ids.size());
    b.rows.resize(b.ids.size() * row_bytes);
    auto cid = [&](int tok) { return tok < 0 || tok >= (int) hp.e_map.size() ? -1 : hp.e_map[(size_t) tok]; };
    const u64 pad = (u64) hp.e_map[(size_t) hp.e_pad];
    size_t k = 0;
    for (int e = 0; e < nm; e++) for (int i = 0; i < n; i++) {
        const u64 * mult = &hp.e_mult[(size_t) (e * ng)];
        u64 v[16];
        bool blocked = false;                     // once a position is missing, all longer n-grams see padding
        for (int s = 0; s < ng; s++) {
            const int c = pos0 + i - s < 0 ? -1 : cid(hist[ng - 1 + i - s]);
            blocked |= c < 0;
            v[s] = blocked ? pad : (u64) c;
        }
        u64 roll = v[0] * mult[0];
        for (int o = 1; o < ng; o++) {
            roll ^= v[o] * mult[o];
            for (int h = 0; h < hp.e_heads; h++, k++) {
                const size_t col = (size_t) (e * n_cols + (o - 1) * hp.e_heads + h);
                b.ids[k] = (u32) (roll % hp.e_prime[col] + hp.e_off[col]);
            }
        }
    }
    size_t none = 0;
    constexpr int SEEN = 18;
    if (n > 4) seen.assign((size_t) 1 << SEEN, ~0u);
    for (u32 i = 0; i < b.ids.size(); i++) {
        b.from[i] = i;
        if (hist[ng - 1 + (int) (i / (size_t) n_cols) % n] < 0) { memset(&b.rows[i * row_bytes], 0, row_bytes); none++; continue; }
        const u32 s = ec_slot(b.ids[i]);
        if (tag[s] == b.ids[i]) { memcpy(&b.rows[i * row_bytes], &cache[s * row_bytes], row_bytes); continue; }
        if (n > 4) {
            u32 & j = seen[ec_slot(b.ids[i], SEEN)];
            if (j != ~0u && b.ids[j] == b.ids[i]) { b.from[i] = j; continue; }
            j = i;
        }
        b.miss.push_back(i);
    }
    rows_read += b.miss.size();
    rows_cached += b.ids.size() - b.miss.size() - none;
    // The rows of the first module are needed first: they are queued last, because urgent jobs overtake.  Of the others none does.
    const size_t mod = (size_t) n * (size_t) n_cols;
    for (int j = 0; j < nm; j++) {
        const int e = urgent ? nm - 1 - j : j;
        const size_t from = (size_t) (std::lower_bound(b.miss.begin(), b.miss.end(), (u32) ((size_t) e * mod)) - b.miss.begin());
        const size_t end = (size_t) (std::lower_bound(b.miss.begin(), b.miss.end(), (u32) ((size_t) (e + 1) * mod)) - b.miss.begin());
        const size_t cnt = end - from, per = n <= 4 ? vmax<size_t>(1, (cnt + (e ? 5 : 11)) / (e ? 6 : 12)) : vmin<size_t>(64, vmax<size_t>(1, cnt / ((size_t) io->size() * 4)));
        for (size_t a = from; a < end; a += per) {
            const size_t z = vmin(a + per, end);
            io->add(*b.grp[(size_t) e], [this, &b, a, z] {
                thread_local AlignedBuf buf;
                for (size_t i = a; i < z; i++)
                    memcpy(&b.rows[b.miss[i] * row_bytes], g.read_direct(*t, (u64) b.ids[b.miss[i]] * row_bytes, row_bytes, buf), row_bytes);
            }, urgent);
        }
    }
    b.n = n;                                      // complete
}
void Engram::get(int e, int first, int cnt, float * out) {
    const Batch & b = two[now];
    IoPool::wait(*b.grp[(size_t) e]);
    const size_t w = (size_t) n_cols, base = ((size_t) e * (size_t) b.n + (size_t) first) * w, dim = (size_t) hp.e_dim;
    auto one = [&](size_t k) { for (size_t i = k * w; i < (k + 1) * w; i++) dequant_row(t->type, &b.rows[b.from[base + i] * row_bytes], out + i * dim, hp.e_dim); };
    if (cnt < 8) { for (int k = 0; k < cnt; k++) one((size_t) k); return; }
    std::atomic<int> next{0};
    pool.each([&](int) { for (int k; (k = next.fetch_add(4)) < cnt;) for (int i = k; i < vmin(k + 4, cnt); i++) one((size_t) i); });
}
