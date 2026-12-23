// SPDX-License-Identifier: Apache-2.0
#include "vision.h"
#include "engine.h"
#include "quant.h"
#include <atomic>
#include <cmath>

PictureRules Vision::read_rules(const Gguf & g) {
    const GgufValue * t = g.get("clip.projector_type");
    const std::string kind = t && !t->str.empty() ? t->str[0] : g.arch;
    KIRA_CHECK(kind == "deepseek41v", "the vision file must be one for DeepSeek V4.1 (deepseek41v), this one is of the kind '%s'", kind.c_str());
    PictureRules r;
    r.patch = (int) g.need_num("clip.vision.patch_size");
    r.merge = (int) g.num("clip.vision.projector.scale_factor", 3);
    r.min_pixels = g.num("clip.vision.image_min_pixels", 544 * 544);
    KIRA_CHECK(r.patch > 0 && r.patch <= 16 && r.merge > 0 && r.merge <= 4, "unexpected patches of %d pixels, %d merged", r.patch, r.merge);
    return r;
}
Dense Vision::Part::dense(int i, u8 * base) const {
    const Mat & m = mat[(size_t) i];
    Dense d;
    d.w = base + m.at; d.type = m.type; d.rows = m.rows; d.cols = m.cols; d.panels = (m.rows + 63) / 64; d.nb = m.cols / 256;
    return d;
}
Vision::Vision(const std::string & file, Pool & pool) {
    const Gguf g(file);
    rules = read_rules(g);
    D = (int) g.need_num("clip.vision.embedding_length");
    heads = (int) g.need_num("clip.vision.attention.head_count");
    ff = (int) g.need_num("clip.vision.feed_forward_length");
    layers = (int) g.need_num("clip.vision.block_count");
    D_out = (int) g.need_num("clip.vision.projection_dim");
    eps = (float) g.flt("clip.vision.attention.layer_norm_epsilon", 1e-6);
    KIRA_CHECK(D == 64 * heads && D % 256 == 0 && D <= 1024 && ff > 0 && ff % 256 == 0 && D_out > 0 && D_out % 256 == 0 && D * rules.merge * rules.merge % 256 == 0 && layers > 0,
             "unexpected sizes of the vision encoder");

    struct Todo { const GgufTensor * t; Part * p; size_t at; i64 rows, cols, full; bool vec; };
    std::vector<Todo> todo;
    auto mat = [&](Part & p, const std::string & name, i64 rows, i64 cols) {
        const GgufTensor & t = g.need(name);
        KIRA_CHECK(t.ne[0] * t.rows() == rows * cols && can_dequant(t.type), "unexpected shape or type of %s", name.c_str());
        const i64 full = (i64) round_up((size_t) cols, 256);                 // the kernels want multiples of 256 columns
        const int ty = full == cols ? dense_target(t.type) : (int) VT_F32;
        todo.push_back({&t, &p, p.n, rows, cols, full, false});
        p.mat.push_back({p.n, ty, (int) rows, (int) full});
        p.n = round_up(p.n + packed_dense_bytes(ty, rows, full), 4096);
    };
    auto vec = [&](Part & p, const std::string & name, i64 n) {
        const GgufTensor & t = g.need(name);
        KIRA_CHECK(t.ne[0] * t.rows() == n && can_dequant(t.type), "unexpected shape or type of %s", name.c_str());
        todo.push_back({&t, &p, p.n, 1, n, n, true});
        p.vec.push_back(p.n);
        p.n = round_up(p.n + (size_t) n * 4, 4096);
    };
    const int in = 3 * rules.patch * rules.patch;
    mat(first, "v.patch_embd.weight", D, in);
    vec(first, "v.patch_embd.bias", D);
    layer.resize((size_t) layers);
    for (int il = 0; il < layers; il++) {
        Part & p = layer[(size_t) il];
        const std::string b = strf("v.blk.%d.", il);
        mat(p, b + "attn_qkv.weight", 3 * D, D); mat(p, b + "attn_out.weight", D, D);
        mat(p, b + "ffn_gate.weight", ff, D); mat(p, b + "ffn_up.weight", ff, D); mat(p, b + "ffn_down.weight", D, ff);
        vec(p, b + "ln1.weight", D); vec(p, b + "attn_qkv.bias", 3 * D); vec(p, b + "attn_out.bias", D); vec(p, b + "ln2.weight", D);
    }
    vec(last1, "v.post_ln.weight", D);
    mat(last1, "mm.1.weight", D_out, (i64) D * rules.merge * rules.merge);
    mat(last2, "mm.2.weight", D_out, D_out);
    Part own;                                     // vectors that the CPU uses
    vec(own, "mm.1.bias", D_out); vec(own, "mm.2.bias", D_out);
    vec(own, "v.token_embd.img_start", D_out); vec(own, "v.token_embd.img_end", D_out); vec(own, "v.image_newline", D_out);

    for (Part * p : {&first, &last1, &last2, &own}) p->data.resize(p->n);
    for (Part & p : layer) p.data.resize(p.n);
    std::atomic<size_t> next{0};
    std::mutex mx;
    std::exception_ptr err;
    pool.each([&](int) {
        try {
            for (size_t i; (i = next.fetch_add(1)) < todo.size();) {
                const Todo & x = todo[i];
                std::vector<u8> raw(x.t->bytes);
                g.read(*x.t, 0, raw.size(), raw.data());
                u8 * to = x.p->data.p + x.at;
                if (x.vec) { for (i64 r = 0, n = x.t->ne[0]; r < x.t->rows(); r++) dequant_row(x.t->type, &raw[(size_t) r * x.t->row_bytes()], (float *) to + r * n, n); continue; }
                if (x.full == x.cols) { pack_dense(x.t->type, dense_target(x.t->type), raw.data(), x.rows, x.cols, to); continue; }
                std::vector<float> wide((size_t) (x.rows * x.full), 0.0f), flat((size_t) (x.rows * x.cols));
                for (i64 r = 0, n = x.t->ne[0]; r < x.t->rows(); r++) dequant_row(x.t->type, &raw[(size_t) r * x.t->row_bytes()], &flat[(size_t) (r * n)], n);
                for (i64 r = 0; r < x.rows; r++) memcpy(&wide[(size_t) (r * x.full)], &flat[(size_t) (r * x.cols)], (size_t) x.cols * 4);
                pack_dense(VT_F32, VT_F32, (const u8 *) wide.data(), x.rows, x.full, to);
            }
        } catch (...) { std::lock_guard<std::mutex> l(mx); if (!err) err = std::current_exception(); next = todo.size(); }
    });
    if (err) std::rethrow_exception(err);
    auto take = [&](int i) { const float * f = own.floats(i, own.data.p); return std::vector<float>(f, f + D_out); };
    bias1 = take(0); bias2 = take(1); start = take(2); end = take(3); newline = take(4);
}
size_t Vision::bytes() const {
    size_t n = first.n + last1.n + last2.n;
    for (const Part & p : layer) n += p.n;
    return n;
}

namespace {
struct Area {                                     // hands out the GPU memory piece by piece
    u8 * base;
    size_t at = 0;
    template <class T> T * get(size_t n) { T * p = (T *) (base + at); at = round_up(at + n * sizeof(T), 4096); return p; }
};
struct Plan {                                     // the encoder: what lies where; then the two matrices
    float * x, * nx, * v, * att, * rope, * big, * act;
    u32 * q, * k;
    u8 * w;
    float * in, * out;
    u8 * w2;
    size_t n;
    Plan(const Vision & s, u8 * base, size_t N, size_t T) {
        const size_t D = (size_t) s.D, C = Vision::STEP, M = (size_t) (s.rules.merge * s.rules.merge);
        size_t most = s.first.n;
        for (const Vision::Part & p : s.layer) most = vmax(most, p.n);
        Area a{base};
        x = a.get<float>(N * D); nx = a.get<float>(N * vmax(D, round_up((size_t) (3 * s.rules.patch * s.rules.patch), 256))); att = a.get<float>(N * D);
        q = a.get<u32>(N * D / 2); k = a.get<u32>(N * D / 2); v = a.get<float>(N * D); rope = a.get<float>(N * 64);
        big = a.get<float>(C * (size_t) vmax(3 * s.D, 2 * s.ff));
        act = big + C * (size_t) s.ff;
        w = a.get<u8>(vmax(most, s.last1.vec.empty() ? 0 : (size_t) 4 * D));
        Area b{base};
        in = b.get<float>(T * vmax(D * M, (size_t) s.D_out)); out = b.get<float>(T * (size_t) s.D_out);
        w2 = b.get<u8>(vmax(s.last1.n, s.last2.n));
        n = vmax(a.at, b.at);
    }
};
}
size_t Vision::work(const PictureRules & r) const {
    return Plan(*this, nullptr, (size_t) (r.max_tokens * r.merge * r.merge), (size_t) r.max_tokens).n;
}

void Engine::see(Picture & pic) {
    const Vision & s = *vis;
    const int N = pic.pw * pic.ph, D = s.D, P = s.rules.patch, R = s.rules.merge, T = pic.w * pic.h, in = (int) round_up((size_t) (3 * P * P), 256);
    exp->settle();
    gpu->finish(Q_MAIN);
    const Plan p(s, (u8 *) X, (size_t) N, (size_t) T);
    KIRA_ASSERT(p.n <= work_n && (int) pic.rgb.size() == N * P * P * 3);
    auto up = [&](void * to, const void * from, size_t n) { carry(to, from, n, true); };
    auto each = [&](int n, const std::function<void(int)> & f) {
        std::atomic<int> next{0};
        pool->each([&](int) { for (int i; (i = next.fetch_add(1)) < n;) f(i); });
    };
    {   // patches [channel][y][x] with values from -1 to 1, rounded to BF16 as in training
        float value[256];
        for (int i = 0; i < 256; i++) {
            const float f = ((float) i / 255 - 0.5f) / 0.5f;
            u32 b;
            memcpy(&b, &f, 4);
            value[i] = bf16_to_f32((u16) ((b + 0x7fff + (b >> 16 & 1)) >> 16));
        }
        std::vector<float> z((size_t) N * (size_t) in, 0.0f), ro((size_t) N * 64);
        each(pic.ph, [&](int py) {
            for (int px = 0; px < pic.pw; px++) {
                float * o = &z[((size_t) py * (size_t) pic.pw + (size_t) px) * (size_t) in];
                for (int c = 0; c < 3; c++) for (int y = 0; y < P; y++) for (int x = 0; x < P; x++)
                    *o++ = value[pic.rgb[((size_t) (py * P + y) * (size_t) (pic.pw * P) + (size_t) (px * P + x)) * 3 + (size_t) c]];
                float * r = &ro[((size_t) py * (size_t) pic.pw + (size_t) px) * 64];
                for (int i = 0; i < 32; i++) {    // the first 16 angles tell the row, the others the column
                    const double a = (i < 16 ? py : px) / pow(10000.0, (i % 16) / 16.0);
                    r[2 * i] = (float) cos(a);
                    r[2 * i + 1] = (float) sin(a);
                }
            }
        });
        up(p.nx, z.data(), z.size() * 4);
        up(p.rope, ro.data(), ro.size() * 4);
        up(p.w, s.first.data.p, s.first.n);
        mul(s.first.dense(0, p.w), p.nx, in, p.x, D, N);
    }
    const float * add = nullptr, * bias = s.first.floats(0, p.w);
    auto norm = [&](const float * w, float * y) {
        VNormArgs a = {p.x, add, bias, w, y, D, s.eps};
        gpu->run(KN_VNORM, (u32) N, 64, a);
    };
    // the bias of the patches is still in the way of the first layer's weights: apply it alone
    norm(bias, p.nx);
    for (const Vision::Part & l : s.layer) {
        bias = nullptr;
        up(p.w, l.data.p, l.n);                   // waits for what still uses the last layer
        norm(l.floats(0, p.w), p.nx);
        const Dense qkv = l.dense(0, p.w), gate = l.dense(2, p.w), widen = l.dense(3, p.w), down = l.dense(4, p.w);
        for (int c = 0; c < N; c += Vision::STEP) {
            const int m = vmin((int) Vision::STEP, N - c);
            mul(qkv, p.nx + (size_t) c * (size_t) D, D, p.big, 3 * D, m);
            VQkvArgs a = {p.big, l.floats(1, p.w), p.rope, p.q, p.k, p.v, s.heads, N, c};
            gpu->run(KN_VQKV, (u32) m, 64, a);
        }
        VAttnArgs t = {p.q, p.k, p.v, p.att, s.heads, N};
        gpu->run(KN_VATTN, (u32) (s.heads * ((N + 63) / 64)), 64, t);
        mul(l.dense(1, p.w), p.att, D, p.nx, D, N);
        add = p.nx; bias = l.floats(2, p.w);
        norm(l.floats(3, p.w), p.nx);
        for (int c = 0; c < N; c += Vision::STEP) {
            const int m = vmin((int) Vision::STEP, N - c);
            const float * x = p.nx + (size_t) c * (size_t) D;
            mul(gate, x, D, p.big, s.ff, m);
            mul(widen, x, D, p.act, s.ff, m);
            ActArgs z = {p.big, p.act, p.big, s.ff, s.ff, s.ff, 1e30f};
            gpu->run(KN_ACT, (u32) m, 256, z);
            mul(down, p.big, s.ff, p.att + (size_t) c * (size_t) D, D, m);
        }
        add = p.att;
    }
    bias = nullptr;
    up(p.w, s.last1.data.p + s.last1.vec[0], (size_t) D * 4);
    norm((const float *) p.w, p.nx);
    std::vector<float> f((size_t) N * (size_t) D);
    carry(f.data(), p.nx, f.size() * 4, false);

    // R x R patches become one token; what is missing at the edges is zero.  Order: [dimension][y][x]
    const size_t E = (size_t) D * (size_t) (R * R), O = (size_t) s.D_out;
    std::vector<float> z((size_t) T * E, 0.0f), g((size_t) T * O);
    each(T, [&](int t) {
        for (int y = 0; y < R; y++) for (int x = 0; x < R; x++) {
            const int py = t / pic.w * R + y, px = t % pic.w * R + x;
            if (py >= pic.ph || px >= pic.pw) continue;
            const float * a = &f[((size_t) py * (size_t) pic.pw + (size_t) px) * (size_t) D];
            float * o = &z[(size_t) t * E + (size_t) (y * R + x)];
            for (int d = 0; d < D; d++) o[d * R * R] = a[d];
        }
    });
    up(p.in, z.data(), z.size() * 4);
    up(p.w2, s.last1.data.p, s.last1.n);
    mul(s.last1.dense(0, p.w2), p.in, (int) E, p.out, s.D_out, T);
    carry(g.data(), p.out, g.size() * 4, false);
    each(T, [&](int t) { for (size_t i = 0; i < O; i++) { float & v = g[(size_t) t * O + i]; v += s.bias1[i]; v *= 0.5f * erfcf(v * -0.70710678f); } });      // GELU
    up(p.in, g.data(), g.size() * 4);
    up(p.w2, s.last2.data.p, s.last2.n);
    mul(s.last2.dense(0, p.w2), p.in, s.D_out, p.out, s.D_out, T);
    carry(g.data(), p.out, g.size() * 4, false);

    std::vector<float> rows;
    rows.reserve((size_t) pic.tokens() * O);
    rows.insert(rows.end(), s.start.begin(), s.start.end());
    for (int y = 0, t = 0; y < pic.h; y++) {
        for (int x = 0; x < pic.w; x++, t++) for (size_t i = 0; i < O; i++) rows.push_back(g[(size_t) t * O + i] + s.bias2[i]);
        rows.insert(rows.end(), s.newline.begin(), s.newline.end());
    }
    rows.insert(rows.end(), s.end.begin(), s.end.end());
    pic.rows.swap(rows);
}
