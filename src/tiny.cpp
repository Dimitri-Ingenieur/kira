// SPDX-License-Identifier: Apache-2.0
#include "tiny.h"
#include "gguf.h"
#include "quant.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <unistd.h>
#include <vector>

namespace {
struct Rng {
    u64 s;
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s * 0x2545f4914f6cdd1dull; }
    double uni() { return (double) (next() >> 11) / 9007199254740992.0; }
    double normal() { return sqrt(-2 * log(1 - uni())) * cos(2 * M_PI * uni()); }
};
struct Out {
    std::string kv, info;
    u64 n_kv = 0, n_t = 0, off = 0;
    FILE * f_ = nullptr;                          // null: only the header is made, to know its size
    u64 base = 0;
    bool ok = true;
    template <class X> static void raw(std::string & s, const X & x) { s.append((const char *) &x, sizeof x); }
    static void str(std::string & s, const std::string & x) { raw(s, (u64) x.size()); s += x; }
    void key(const std::string & k, u32 type) { str(kv, k); raw(kv, type); n_kv++; }
    void u(const std::string & k, u32 v) { key(k, 4); raw(kv, v); }
    void f(const std::string & k, float v) { key(k, 6); raw(kv, v); }
    void b(const std::string & k, bool v) { key(k, 7); raw(kv, (u8) v); }
    void s(const std::string & k, const std::string & v) { key(k, 8); str(kv, v); }
    template <class X> void arr(const std::string & k, u32 type, const std::vector<X> & v) { key(k, 9); raw(kv, type); raw(kv, (u64) v.size()); for (auto & x : v) raw(kv, x); }
    void strs(const std::string & k, const std::vector<std::string> & v) { key(k, 9); raw(kv, (u32) 8); raw(kv, (u64) v.size()); for (auto & x : v) str(kv, x); }
    void tensor(const std::string & name, const std::vector<i64> & shape, int type, const std::vector<u8> & d, u64 n) {      // shape: rows first
        str(info, name);
        raw(info, (u32) shape.size());
        for (size_t i = shape.size(); i--;) raw(info, (u64) shape[i]);
        raw(info, (u32) type);
        raw(info, off);
        if (f_) ok = ok && !fseeko(f_, (off_t) (base + off), SEEK_SET) && fwrite(d.data(), 1, d.size(), f_) == d.size();       // n > d.size(): a hole
        off += round_up(n, 32);
        n_t++;
    }
    std::string head() const {
        std::string h("GGUF", 4);
        raw(h, (u32) 3); raw(h, n_t); raw(h, n_kv);
        h += kv + info;
        h.resize(round_up(h.size(), 32));
        return h;
    }
};
}  // namespace

// Any bits are valid blocks of the quantised formats as long as the scales are sane, so the weights are random bits.
static void make(Out & o, unsigned long long seed, TinyKind kind, bool f32) {
    Rng g{seed * 0x9e3779b97f4a7c15ull + 1};
    int D = 768, NFF = 512, NEXP = 16, FILLED = 16, NUSED = 3, NH = 8, HD = 256, QL = 256, OL = 128, OG = 4, IH = 24, NL = 12, EH = 2, WIN = 32, TOPK = 40, CANDK = 16, CANDB = 4, CANDSRC = 6;
    const int IHD = 128, NV = 320, NG = 4, EDIM = 256;
    std::vector<u32> kvsrc = {2, 4, 6}, idxsrc = {2, 4, 6, 8, 10}, el = {1, 5};
    std::vector<i32> ratio = {0, 0, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 0};
    if (kind != TINY_SMALL) {
        D = 5120; NFF = 2304; NEXP = 384; FILLED = 8; NUSED = 6; NH = 64; HD = 512; QL = 1280; OL = 1024; OG = 8; IH = 32; NL = 4; EH = 8; WIN = 128; CANDB = 8; CANDSRC = 2;
        TOPK = kind == TINY_WIDE ? 40 : 512;
        CANDK = kind == TINY_WIDE ? 8 : 64;
        kvsrc = {1, 2}; idxsrc = {1, 2, 3}; el = {1};
        ratio = {0, 2, 1, 1, 0};
    }
    auto rnd = [&](std::vector<i64> shape, int t, double rms) {
        i64 rows = 1;
        for (size_t i = 0; i + 1 < shape.size(); i++) rows *= shape[i];
        const i64 cols = shape.back(), bl = type_block(t), bs = type_bytes(t), n = rows * cols / bl;
        if (!o.f_) return std::vector<u8>((size_t) (n * bs));
        std::vector<u8> d((size_t) (n * bs + 8));
        if (t == VT_F32) for (i64 i = 0; i < n; i++) { const float v = (float) (g.normal() * rms); memcpy(&d[(size_t) i * 4], &v, 4); }
        else if (t == VT_BF16) for (i64 i = 0; i < n; i++) { const float v = (float) (g.normal() * rms); memcpy(&d[(size_t) i * 2], (const u8 *) &v + 2, 2); }
        else {
            for (size_t i = 0; i + 8 <= d.size(); i += 8) { const u64 x = g.next(); memcpy(&d[i], &x, 8); }
            for (i64 i = 0; i < n; i++) {
                u8 * p = &d[(size_t) (i * bs)];
                const double z = 0.6 + 0.8 * g.uni();
                auto h = [&](int at, double v) { const u16 x = f32_to_f16((float) v); memcpy(p + at, &x, 2); };
                if (t == VT_MXFP4) p[0] = (u8) (128 + lround(log2(rms / 6)) + (i64) (g.next() % 3) - 1);
                else if (t == VT_Q8_0) h(0, z * rms / 73);
                else if (t == VT_Q6_K) { for (int k = 192; k < 208; k++) p[k] = (u8) ((int) (int8_t) p[k] / 2); h(208, z * rms / (18.5 * 35)); }
                else if (t == VT_Q5_K) { h(0, z * rms / 500); h(2, z * rms / 40); }
                else h(0, z * rms / (t == VT_IQ3_XXS ? 37 * 9.2 * .5 : t == VT_IQ3_S ? 9.2 * 18 : 28 * 9.2 * .25));
            }
        }
        d.resize((size_t) (n * bs));
        return d;
    };
    auto unpack = [&](std::vector<u8> d, int & t) {
        if (!f32 || t == VT_F32) return d;
        const i64 n = (i64) d.size() / type_bytes(t) * type_block(t);
        std::vector<u8> r((size_t) n * 4);
        if (o.f_) dequant_row(t, d.data(), (float *) r.data(), n);
        t = VT_F32;
        return r;
    };
    auto put = [&](const std::string & name, std::vector<i64> shape, int t, double rms) { std::vector<u8> d = unpack(rnd(shape, t, rms), t); const u64 n = d.size(); o.tensor(name, shape, t, d, n); };
    auto put_exp = [&](const std::string & name, i64 rows, i64 cols, int t, double rms) {
        std::vector<u8> d = unpack(rnd({FILLED, rows, cols}, t, rms), t);
        const u64 n = d.size() / (u64) FILLED * (u64) NEXP;
        o.tensor(name, {NEXP, rows, cols}, t, d, n);
    };
    const int dense[4] = {VT_Q6_K, VT_Q8_0, VT_Q6_K, VT_BF16}, exps[6] = {VT_IQ2_XXS, VT_IQ2_XS, VT_IQ2_S, VT_IQ3_XXS, VT_IQ3_S, VT_MXFP4};
    put("token_embd.weight", {NV, D}, VT_Q8_0, 1);
    put("output_norm.weight", {D}, VT_F32, 1);
    put("output.weight", {NV, D}, VT_Q6_K, pow(D, -.5));
    std::vector<u64> primes, offs, mult;
    u64 sum = 0;
    for (u64 c = 201; primes.size() < el.size() * (NG - 1) * EH; c++) {
        bool p = true;
        for (u64 k = 2; k * k <= c; k++) p = p && c % k;
        if (p) { primes.push_back(c); offs.push_back(sum); sum += c; }
    }
    for (size_t i = 0; i < el.size() * NG; i++) mult.push_back((g.next() >> 20) * 2 + 1);
    put("per_layer_token_embd.weight", {(i64) sum, EDIM}, VT_Q5_K, .5);
    for (int il = 0; il < NL; il++) {
        const std::string p = strf("blk.%d.", il);
        const int dt = dense[il % 4], xt = exps[kind == TINY_SMALL ? il % 6 : (il * 5 + 2) % 6], xd = exps[(il + (il >= 6)) % 6], xu = il == 7 ? exps[(il + 2) % 6] : xt;
        auto has = [&](const std::vector<u32> & v) { for (u32 x : v) if ((int) x == il) return true; return false; };
        put(p + "attn_norm.weight", {D}, VT_F32, 1);
        put(p + "attn_sinks.weight", {NH}, VT_F32, 1);
        put(p + "attn_q_a.weight", {QL, D}, dt, pow(D, -.5));
        put(p + "attn_q_a_norm.weight", {QL}, VT_F32, 1);
        put(p + "attn_q_b.weight", {NH * HD, QL}, dt, 2.5 * pow(QL, -.5));
        put(p + "attn_kv.weight", {HD, D}, dt, pow(D, -.5));
        put(p + "attn_kv_a_norm.weight", {HD}, VT_F32, 1);
        put(p + "attn_output_a.weight", {OG * OL, NH * HD / OG}, dt, pow(NH * HD / OG, -.5));
        put(p + "attn_output_b.weight", {D, OG * OL}, il % 3 == 0 ? VT_Q8_0 : dt, pow(OG * OL, -.5));
        for (const char * s : {"attn", "ffn"}) {
            put(p + "hc_" + s + "_fn.weight", {24, 4 * D}, il % 2 ? VT_BF16 : VT_F32, .5 * pow(4 * D, -.5));
            put(p + "hc_" + s + "_base.weight", {24}, VT_F32, 1);
            put(p + "hc_" + s + "_scale.weight", {3}, VT_F32, 1);
        }
        if (has(kvsrc)) {
            put(p + "attn_compressor_kv.weight", {HD, D}, dt, pow(D, -.5));
            put(p + "attn_compressor_norm.weight", {HD}, VT_F32, 1);
            if (ratio[(size_t) il] > 1) put(p + "attn_compressor_gate.weight", {HD, D}, dt, pow(D, -.5));
            put(p + "indexer.attn_k.weight", {IHD, HD}, il == 4 ? VT_BF16 : VT_F32, pow(HD, -.5));
            put(p + "indexer.k_norm.weight", {IHD}, VT_F32, 1);
        }
        if (has(idxsrc)) {
            put(p + "indexer.attn_q_b.weight", {IH * IHD, QL}, dt, pow(QL, -.5));
            put(p + "indexer.proj.weight", {IH, D}, il != 8 ? dt : VT_BF16, 3 * pow(D, -.5));
        }
        if (has(el)) {
            put(p + "engram_kv.weight", {D * 5, EH * (NG - 1) * EDIM}, dt, pow(EH * (NG - 1) * EDIM, -.5));
            put(p + "engram_gate.weight", {4, D}, VT_F32, 1);
        }
        put(p + "ffn_gate_inp.weight", {NEXP, D}, VT_F32, pow(D, -.5));
        {
            std::vector<u8> d = rnd({NEXP}, VT_F32, .1);
            for (int e = FILLED; e < NEXP; e++) { const float v = -100; memcpy(&d[(size_t) e * 4], &v, 4); }      // never chosen
            o.tensor(p + "exp_probs_b.bias", {NEXP}, VT_F32, d, (u64) NEXP * 4);
            for (int e = 0; e < FILLED / 2; e++) std::swap_ranges(&d[(size_t) e * 4], &d[(size_t) e * 4] + 4, &d[(size_t) (FILLED - 1 - e) * 4]);
            o.tensor(p + "exp_probs_b_vl.bias", {NEXP}, VT_F32, d, (u64) NEXP * 4);
        }
        put(p + "ffn_norm.weight", {D}, VT_F32, 1);
        put_exp(p + "ffn_gate_exps.weight", NFF, D, xt, 2 * pow(D, -.5));
        put_exp(p + "ffn_up_exps.weight", NFF, D, xu, 2 * pow(D, -.5));
        put_exp(p + "ffn_down_exps.weight", D, NFF, xd, pow(NFF, -.5));
        put(p + "ffn_gate_shexp.weight", {NFF, D}, dt, 2 * pow(D, -.5));
        put(p + "ffn_up_shexp.weight", {NFF, D}, dt, 2 * pow(D, -.5));
        put(p + "ffn_down_shexp.weight", {D, NFF}, VT_Q6_K, pow(NFF, -.5));
    }
    const std::string A = "deepseek41.";
    o.s("general.architecture", "deepseek41");
    o.u(A + "block_count", NL); o.u(A + "context_length", 1 << 20); o.u(A + "embedding_length", D); o.u(A + "attention.head_count", NH);
    o.u(A + "attention.key_length", HD); o.f(A + "attention.layer_norm_rms_epsilon", 1e-20f); o.u(A + "attention.q_lora_rank", QL);
    o.u(A + "attention.sliding_window", (u32) WIN); o.u(A + "expert_count", NEXP); o.u(A + "expert_used_count", NUSED);
    o.u(A + "expert_feed_forward_length", NFF); o.u(A + "expert_shared_count", 1); o.f(A + "expert_weights_scale", 1.5f);
    o.b(A + "expert_weights_norm", true); o.u(A + "expert_gating_func", 4);
    o.arr(A + "swiglu_clamp_exp", 6, std::vector<float>((size_t) NL, 10)); o.arr(A + "swiglu_clamp_shexp", 6, std::vector<float>((size_t) NL, 10));
    o.u(A + "attention.indexer.head_count", IH); o.u(A + "attention.indexer.key_length", IHD); o.u(A + "attention.indexer.top_k", (u32) TOPK);
    o.u(A + "attention.output_group_count", OG); o.u(A + "attention.output_lora_rank", OL); o.arr(A + "attention.compress_ratios", 5, ratio);
    o.f(A + "attention.compress_rope_freq_base", 160000); o.u(A + "hyper_connection.count", 4); o.u(A + "hyper_connection.sinkhorn_iterations", 20);
    o.f(A + "hyper_connection.epsilon", 1e-6f); o.arr(A + "attention.kv_source_layers", 4, kvsrc); o.arr(A + "attention.indexer.source_layers", 4, idxsrc);
    o.key(A + "attention.indexer.candidate_source_layer", 5); Out::raw(o.kv, (i32) CANDSRC);
    o.u(A + "attention.indexer.candidate_top_k_blocks", (u32) CANDK); o.u(A + "attention.indexer.candidate_block_size", (u32) CANDB); o.u(A + "rope.dimension_count", 64); o.f(A + "rope.freq_base", 10000);
    o.f(A + "rope.scaling.factor", 16); o.u(A + "rope.scaling.original_context_length", 64); o.arr(A + "ple.layers", 4, el);
    o.u(A + "ple.ngram_size", NG); o.u(A + "ple.heads_per_ngram", EH); o.u(A + "embedding_length_per_layer_input", EDIM);
    o.arr(A + "ple.layer_multipliers", 10, mult); o.arr(A + "ple.head_offsets", 10, offs); o.arr(A + "ple.head_vocab_sizes", 10, primes);
    o.u(A + "engram.pad_token_id", 2);
    std::vector<i32> map;
    for (int i = 0; i < NV; i++) map.push_back((i32) (g.next() % (NV * 3 / 4)));
    o.arr(A + "engram.token_map", 5, map);
    // for llama.cpp, which computes the reference in the tests
    o.u(A + "feed_forward_length", (u32) NFF); o.u(A + "attention.head_count_kv", 1); o.u(A + "attention.value_length", (u32) HD); o.u(A + "hash_layer_count", 0);
    o.s(A + "rope.scaling.type", "yarn"); o.f(A + "rope.scaling.yarn_beta_fast", 32); o.f(A + "rope.scaling.yarn_beta_slow", 1);
    std::vector<std::string> tok = {"<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>", "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>", "<\xef\xbd\x9c\xe2\x96\x81pad\xe2\x96\x81\xef\xbd\x9c>"};
    std::vector<i32> kinds(3, 3);
    for (int b = 0, n = 256; b < 256; b++) {      // GPT-2's alphabet
        const int c = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : n++;
        tok.push_back(c < 128 ? std::string(1, (char) c) : std::string{(char) (0xc0 | c >> 6), (char) (0x80 | (c & 63))});
        kinds.push_back(1);
    }
    for (const char * s : {"<\xef\xbd\x9cUser\xef\xbd\x9c>", "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>", "<\xef\xbd\x9cSystem\xef\xbd\x9c>"}) { tok.push_back(s); kinds.push_back(3); }
    for (const char * s : {"<think>", "</think>"}) { tok.push_back(s); kinds.push_back(4); }
    while ((int) tok.size() < NV) { tok.push_back(strf("<placeholder %zu>", tok.size())); kinds.push_back(3); }
    const std::vector<std::string> merges = {"e r", "e n"};
    tok[(size_t) NV - 1] = "er"; kinds[(size_t) NV - 1] = 1; tok[(size_t) NV - 2] = "en"; kinds[(size_t) NV - 2] = 1;
    o.s("tokenizer.ggml.model", "gpt2"); o.s("tokenizer.ggml.pre", "deepseek-v3"); o.strs("tokenizer.ggml.tokens", tok); o.arr("tokenizer.ggml.token_type", 5, kinds);
    o.strs("tokenizer.ggml.merges", merges); o.u("tokenizer.ggml.bos_token_id", 0); o.u("tokenizer.ggml.eos_token_id", 1); o.u("tokenizer.ggml.padding_token_id", 2);
}
static void make_vision(Out & o, unsigned long long seed, TinyKind kind) {
    Rng g{seed * 0x9e3779b97f4a7c15ull + 77};
    const bool big = kind != TINY_SMALL;
    const int D = big ? 1024 : 256, FF = big ? 2816 : 512, NL = big ? 1 : 3, OUT = big ? 5120 : 768;
    o.s("general.architecture", "clip"); o.s("clip.projector_type", "deepseek41v");
    const std::string C = "clip.vision.";
    o.u(C + "patch_size", 14); o.u(C + "projector.scale_factor", 3); o.u(C + "image_min_pixels", 0); o.u(C + "embedding_length", (u32) D);
    o.u(C + "attention.head_count", (u32) (D / 64)); o.u(C + "feed_forward_length", (u32) FF); o.u(C + "block_count", (u32) NL); o.u(C + "projection_dim", (u32) OUT);
    o.f(C + "attention.layer_norm_epsilon", 1e-6f);
    auto put = [&](const std::string & name, const std::vector<i64> & shape, int type, double scale, double mean = 0) {
        i64 n = 1;
        for (i64 x : shape) n *= x;
        std::vector<u8> d;
        for (i64 i = 0; i < n; i++) {
            const float f = (float) (mean + scale * g.normal());
            const u16 h = f32_to_f16(f);
            d.insert(d.end(), type == VT_F16 ? (const u8 *) &h : (const u8 *) &f, (type == VT_F16 ? (const u8 *) &h : (const u8 *) &f) + (type == VT_F16 ? 2 : 4));
        }
        o.tensor(name, shape, type, d, d.size());
    };
    put("v.patch_embd.weight", {D, 3, 14, 14}, VT_F16, 0.05); put("v.patch_embd.bias", {D}, VT_F32, 0.1);
    for (int il = 0; il < NL; il++) {
        const std::string b = strf("v.blk.%d.", il);
        const int ty = il == 1 ? VT_F32 : VT_F16;
        put(b + "ln1.weight", {D}, VT_F32, 0.2, 1); put(b + "ln2.weight", {D}, VT_F32, 0.2, 1);
        put(b + "attn_qkv.weight", {3 * D, D}, ty, 1.5 * pow(D, -.5)); put(b + "attn_qkv.bias", {3 * D}, VT_F32, 0.1);
        put(b + "attn_out.weight", {D, D}, ty, pow(D, -.5)); put(b + "attn_out.bias", {D}, VT_F32, 0.1);
        put(b + "ffn_gate.weight", {FF, D}, ty, pow(D, -.5)); put(b + "ffn_up.weight", {FF, D}, ty, pow(D, -.5)); put(b + "ffn_down.weight", {D, FF}, ty, pow(FF, -.5));
    }
    put("v.post_ln.weight", {D}, VT_F32, 0.2, 1);
    put("mm.1.weight", {OUT, 9 * D}, VT_F16, pow(9 * D, -.5)); put("mm.1.bias", {OUT}, VT_F32, 0.1);
    put("mm.2.weight", {OUT, OUT}, VT_F16, pow(OUT, -.5)); put("mm.2.bias", {OUT}, VT_F32, 0.1);
    for (const char * n : {"v.token_embd.img_start", "v.token_embd.img_end", "v.image_newline"}) put(n, {OUT}, VT_F32, 1);
}
static void write_out(const std::string & path, const std::function<void(Out &)> & fill) {
    Out dry, o;
    fill(dry);
    o.base = dry.head().size();
    o.f_ = fopen(path.c_str(), "wb");
    KIRA_CHECK(o.f_, "cannot write %s", path.c_str());
    fill(o);
    const std::string h = o.head();
    bool ok = o.ok && h.size() == o.base && !fseeko(o.f_, 0, SEEK_SET) && fwrite(h.data(), 1, h.size(), o.f_) == h.size() && !fflush(o.f_) &&
              !ftruncate(fileno(o.f_), (off_t) (o.base + o.off));
    ok = fclose(o.f_) == 0 && ok;
    KIRA_CHECK(ok, "cannot write %s (disk full?)", path.c_str());
}
void write_tiny(const std::string & path, unsigned long long seed, TinyKind kind, bool f32) { write_out(path, [&](Out & o) { make(o, seed, kind, f32); }); }
void write_tiny_vision(const std::string & path, unsigned long long seed, TinyKind kind) { write_out(path, [&](Out & o) { make_vision(o, seed, kind); }); }
