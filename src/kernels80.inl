// SPDX-License-Identifier: Apache-2.0
// Kernels for NVIDIA cards from Ampere on; gpu_cuda_kernels.cpp includes them after kernels.inl.  Each does what its namesake there
// does (a_down: k_down), with the same arguments and the same results; CudaGpu::spread picks them.  The matrix products of prompts
// (a_gemm) run on the tensor cores, the others are for one token or a few:
//
// One token has far fewer groups there than a large card has multiprocessors, and most of these would have nothing to do.  So the
// work is cut smaller here, in up to three directions: a grid of (x, y, z) groups with (x, y, z) lanes.  Besides:
//  - no shuffles in the inner loops: they go through the one load/store unit of a multiprocessor just like loads, but bring
//    4 bytes instead of 16.  Each lane loads what it needs; from LDS, if the whole group needs it for many rows
//  - lanes next to each other read memory next to each other, so that a warp touches few lines of the cache
#define TIDY ((int) __nvvm_read_ptx_sreg_tid_y())
#define TIDZ ((int) __nvvm_read_ptx_sreg_tid_z())
#define GIDY ((int) __nvvm_read_ptx_sreg_ctaid_y())
#define GIDZ ((int) __nvvm_read_ptx_sreg_ctaid_z())
#define NX ((int) __nvvm_read_ptx_sreg_ntid_x())
#define NY ((int) __nvvm_read_ptx_sreg_ntid_y())
#define NZ ((int) __nvvm_read_ptx_sreg_ntid_z())
#define KERNEL3(n, g) __global__ __attribute__((launch_bounds(n, g)))      // most lanes; groups that shall fit into the registers
#define SHARED16 __shared__ __attribute__((aligned(16)))

typedef float v4f __attribute__((vector_size(16)));
DEV v4f ldf(const void * p) { return *(const v4f *) p; }

// ------------------------------------------------------------------------------------------------- matrix * vector
// group = (panel of a token or an expert, slice of its 64 rows), lanes = (rows of the slice, shares of the columns)
constexpr int NEAR_X = 5120;         // so many inputs fit into LDS

struct SinkFour {   // as SinkMv, for an x of which each lane loads four numbers at once
    const float * x;
    float acc, bs, gs;
    v4f c;
    DEV void init() { acc = bs = gs = 0; }
    DEV void q4(int j, uk w, float) { const v4f v = ldf(x + j); UNROLL(4) for (int k = 0; k < 4; k++) gs = fma_(s8f(w, k), v[k], gs); }
    DEV void end(float s) { bs = fma_(gs, s, bs); gs = 0; }
    DEV void begin(float) {}
    DEV void blk(float d) { acc = fma_(bs, d, acc); bs = 0; }
    DEV void f1(int j, float v) { if (!(j & 3)) c = ldf(x + j); acc = fma_(v, c[j & 3], acc); }
};
template <int TY, bool IL> DEV float row_sum(const u8k * pb, const float * x, int b0, int b1, int lane, const uk * L) {     // blocks b0 .. b1-1
    SinkFour s;
    s.init();
    for (int b = b0; b < b1; b++) { s.x = x + 256 * b; Dec<TY, IL>::run(pb + (size_t) b * pk_block(TY), lane, L, s); }
    return s.acc;
}
DEV void bring(float * X, const float * x, int n, int id) {      // n floats into LDS
    const int all = NX * NY;
    for (int i = 4 * id; i < n; i += 32 * all) {
        v4f v[8];
        UNROLL(8) for (int k = 0; k < 8; k++) { const int e = i + 4 * k * all; v[k] = ldf(x + (e < n ? e : i)); }
        UNROLL(8) for (int k = 0; k < 8; k++) { const int e = i + 4 * k * all; if (e < n) *(v4f *) (X + e) = v[k]; }
    }
    BARRIER();
}
DEV float part_sum(const float * part, int n) {                  // over the shares of a row
    float y = 0;
    for (int p = 0; p < n; p += 8) {
        float v[8];
        UNROLL(8) for (int k = 0; k < 8; k++) v[k] = part[(p + k < n ? p + k : p) * NX + TID];
        UNROLL(8) for (int k = 0; k < 8; k++) y += p + k < n ? v[k] : 0.0f;
    }
    return y;
}
template <int TY, bool IL> KERNEL(1024) void a_matvec(MatvecArgs a) {      // for whole matrices and without a rotation
    SHARED16 float X[NEAR_X];
    SHARED float part[1024];
    SHARED uk L[Tab<TY>::words];
    const int t = GID / a.panels, p = GID % a.panels, id = TIDY * NX + TID, lane = GIDY * NX + TID, r = p * 64 + lane;
    tab_init<TY>(L, id, NX * NY);
    bring(X, a.x + (size_t) (a.use_idx ? a.tok[t] : t) * a.x_stride, a.nb * 256, id);
    part[id] = row_sum<TY, IL>(a.w + (size_t) (p * a.nb) * pk_block(TY), X, a.nb * TIDY / NY, a.nb * (TIDY + 1) / NY, lane, L);
    BARRIER();
    if (TIDY) return;
    const float y = part_sum(part, NY);
    if (r < a.rows) a.y[(size_t) t * a.y_stride + r] = y * a.scale;
}
template <int TY, bool IL> KERNEL(1024) void a_gateup(GateUpArgs a) {      // for both matrices at once; half of the shares each
    SHARED16 float X[NEAR_X];
    SHARED float part[1024];
    SHARED uk L[Tab<TY>::words];
    const int j = GID / a.panels, p = GID % a.panels, id = TIDY * NX + TID, lane = GIDY * NX + TID, n = NY / 2, up = TIDY >= n, w = TIDY - up * n;
    tab_init<TY>(L, id, NX * NY);
    bring(X, a.x + (size_t) a.job[j].tok * a.x_stride, a.nb * 256, id);
    const u8k * pb = a.job[j].base + (size_t) (p / a.ppp) * a.part_bytes + (up ? a.off_up : a.off_gate) + (size_t) (p % a.ppp * a.nb) * pk_block(TY);
    part[id] = row_sum<TY, IL>(pb, X, a.nb * w / n, a.nb * (w + 1) / n, lane, L);
    BARRIER();
    if (TIDY) return;
    a.a[(size_t) j * a.a_stride + p * 64 + lane] = swiglu_(part_sum(part, n), part_sum(part + n * NX, n), a.lim);
}
template <int TY, bool IL> KERNEL(1024) void a_down(DownArgs a) {          // the inputs of all experts of a token are too many for LDS
    SHARED float part[1024];
    SHARED uk L[Tab<TY>::words];
    const int t = GID / a.panels, p = GID % a.panels, id = TIDY * NX + TID, lane = GIDY * NX + TID, n = (a.first[t + 1] - a.first[t]) * a.nb;
    tab_init<TY>(L, id, NX * NY);
    float acc = 0;
    for (int u = n * TIDY / NY; u < n * (TIDY + 1) / NY; u++) {
        const int j = a.first[t] + u / a.nb, b = u % a.nb;
        const u8k * pb = a.job[j].base + (size_t) (p / a.ppp) * a.part_bytes + a.off_down + (size_t) (p % a.ppp * a.nb) * pk_block(TY);
        acc = fma_(row_sum<TY, IL>(pb, a.a + (size_t) j * a.a_stride, b, b + 1, lane, L), a.job[j].w, acc);
    }
    part[id] = acc;
    BARRIER();
    if (TIDY) return;
    const float y = part_sum(part, NY);
    float * o = a.y + (size_t) a.row[t] * a.y_stride + p * 64 + lane;
    *o = a.add ? *o + y : y;
}

// ---------------------------------------------------------------------------------------------------------- attention
// The weights in two steps: first all scores, then their softmax in place.
// group = (keys, heads, token), lanes = (shares of the dimensions, keys, heads); a lane takes SC_K keys times SC_H heads and
// every NX-th piece of 8 dimensions.
constexpr int SC_K = 4, SC_H = 8, SC_R = SC_K * SC_H / 4;        // the last: results of a lane in fours; not more than NX
KERNEL3(256, 2) void a_scores(AttnArgs a) {
    SHARED16 v4f part[256 * SC_R];
    const int t = GIDZ, k0 = (GID * NY + TIDY) * SC_K, h0 = (GIDY * NZ + TIDZ) * SC_H, pos = a.pos0 + t, pr = pos % a.ring_n;
    const int * sel = a.sel ? a.sel + (size_t) t * a.sel_stride : nullptr;
    const hk * row[SC_K];
    int ns = 0, r[SC_K];
    bool on[SC_K];
    if (sel) ns = sel[0];
    UNROLL(4) for (int i = 0; i < SC_K; i++) {                   // read whether they count or not: so all these loads go out together
        const int k = k0 + i, e = pr - k;
        r[i] = e < 0 ? e + a.ring_n : e;
        if (sel && k >= a.win) r[i] = sel[min_(1 + k - a.win, a.sel_stride - 1)];
    }
    UNROLL(4) for (int i = 0; i < SC_K; i++) {
        const int k = k0 + i;
        on[i] = k < a.win ? pos >= k : k - a.win < ns;
        row[i] = (!on[i] ? a.ring : k < a.win ? a.ring + (size_t) r[i] * a.n_kv : a.comp + (size_t) r[i] * a.stride) + 8 * TID;       // any readable address for masked keys
    }
    float d[SC_K][SC_H];
    UNROLL(4) for (int i = 0; i < SC_K; i++) UNROLL(8) for (int h = 0; h < SC_H; h++) d[i][h] = 0;
    const float * q = a.q + ((size_t) t * a.n_head + h0) * a.n_kv + 8 * TID;
    for (int c = 0; c < a.n_kv; c += 8 * NX) {
        v4u v[SC_K];
        v4f w[SC_H][2];
        UNROLL(4) for (int i = 0; i < SC_K; i++) v[i] = ld4(row[i] + c);
        UNROLL(8) for (int h = 0; h < SC_H; h++) UNROLL(2) for (int e = 0; e < 2; e++) w[h][e] = ldf(q + h * a.n_kv + c + 4 * e);
        UNROLL(4) for (int j = 0; j < 4; j++) UNROLL(4) for (int i = 0; i < SC_K; i++) {
            const float x = h2f((hk) v[i][j]), y = h2f((hk) (v[i][j] >> 16));
            UNROLL(8) for (int h = 0; h < SC_H; h++) d[i][h] = fma_(y, w[h][j >> 1][2 * (j & 1) + 1], fma_(x, w[h][j >> 1][2 * (j & 1)], d[i][h]));
        }
    }
    v4f * tile = part + (TIDZ * NY + TIDY) * NX * SC_R;
    UNROLL(4) for (int i = 0; i < SC_K; i++) UNROLL(2) for (int g = 0; g < SC_H / 4; g++) tile[TID * SC_R + g * SC_K + i] = v4f{d[i][4 * g], d[i][4 * g + 1], d[i][4 * g + 2], d[i][4 * g + 3]};
    BARRIER();
    const int i = TID % SC_K, g = TID / SC_K;
    if (TID >= SC_R || k0 + i >= a.kmax) return;
    v4f s = {0, 0, 0, 0};
    for (int z = 0; z < NX; z += 8) {
        v4f u[8];
        UNROLL(8) for (int e = 0; e < 8; e++) u[e] = tile[(z + e) * SC_R + TID];
        UNROLL(8) for (int e = 0; e < 8; e++) s += u[e];
    }
    bool ok = false;
    UNROLL(4) for (int e = 0; e < SC_K; e++) if (e == i) ok = on[e];
    const float ks = 1.0f / SQRTF((float) a.n_kv);
    UNROLL(4) for (int h = 0; h < 4; h++) s[h] = ok ? s[h] * ks : -INFINITY_;
    ((v4f *) a.p)[((size_t) t * (a.n_head / 4) + h0 / 4 + g) * a.kmax + k0 + i] = s;
}
constexpr int SM_N = 128, SM_K = 8;                              // lanes, and keys of each
template <bool SUM> DEV v4f of_all(v4f * S, v4f v) {             // sum or maximum over the lanes
    auto join = [](v4f * r, int n) { v4f x = r[0]; UNROLL(16) for (int e = 1; e < n; e++) UNROLL(4) for (int h = 0; h < 4; h++) x[h] = SUM ? x[h] + r[e][h] : fmax_(x[h], r[e][h]); return x; };
    v4f r[16];
    S[TID] = v;
    BARRIER();
    if (TID < SM_N / 8) { UNROLL(8) for (int e = 0; e < 8; e++) r[e] = S[TID * 8 + e]; S[SM_N + TID] = join(r, 8); }
    BARRIER();
    UNROLL(16) for (int e = 0; e < SM_N / 8; e++) r[e] = S[SM_N + e];
    return join(r, SM_N / 8);
}
KERNEL3(SM_N, 8) void a_softmax(AttnArgs a) {                    // group = (four heads, token)
    SHARED16 v4f S[SM_N + SM_N / 8];
    v4f * p = (v4f *) a.p + ((size_t) GIDY * (a.n_head / 4) + GID) * a.kmax;
    const v4f sink = ldf(a.sinks + 4 * GID);
    v4f v[SM_K], m = sink, s = {0, 0, 0, 0};
    UNROLL(8) for (int i = 0; i < SM_K; i++) { const int k = TID + SM_N * i; v[i] = ldf(p + (k < a.kmax ? k : 0)); }
    UNROLL(8) for (int i = 0; i < SM_K; i++) UNROLL(4) for (int h = 0; h < 4; h++) m[h] = fmax_(m[h], v[i][h]);
    m = of_all<false>(S, m);
    UNROLL(8) for (int i = 0; i < SM_K; i++) UNROLL(4) for (int h = 0; h < 4; h++) {
        const float e = EXPF(v[i][h] - m[h]);
        v[i][h] = v[i][h] == -INFINITY_ ? 0.0f : e;
        s[h] += TID + SM_N * i < a.kmax ? v[i][h] : 0.0f;
    }
    UNROLL(4) for (int h = 0; h < 4; h++) { const float e = EXPF(sink[h] - m[h]); s[h] += TID ? 0.0f : e; }
    BARRIER();
    s = of_all<true>(S, s);
    UNROLL(4) for (int h = 0; h < 4; h++) s[h] = 1.0f / s[h];
    UNROLL(8) for (int i = 0; i < SM_K; i++) { const int k = TID + SM_N * i; if (k < a.kmax) p[k] = v[i] * s; }
}
// group = (dimensions, heads, token), lanes = (dimensions, keys, heads); a lane takes 8 dimensions of VL_H heads and every NY-th key
constexpr int VL_H = 8, VL_K = 4;                                // the last: keys of a step
DEV int key_row(const AttnArgs & a, const int * sel, int pr, int nw, int i) { const int b = pr - i; return i < nw ? (b < 0 ? b + a.ring_n : b) : sel[1 + i - nw]; }
DEV void put_dims(const AttnArgs & a, int t, int h, int d, v4f o) {
    const int back = d - (a.n_kv - 64);                          // undo the rotation of the last 64 dimensions
    if (back >= 0) { const v4f r = ldf(a.rope + (size_t) t * 64 + back); o = v4f{o[0] * r[0] + o[1] * r[1], o[1] * r[0] - o[0] * r[1], o[2] * r[2] + o[3] * r[3], o[3] * r[2] - o[2] * r[3]}; }
    *(v4f *) (a.out + ((size_t) t * a.n_head + h) * a.n_kv + d) = o;
}
KERNEL3(256, 1) void a_values(AttnArgs a) {
    SHARED16 v4f part[128 * 2 * VL_H];                           // with NY = 1 the lanes have nothing to add up
    const int t = GIDZ, d0 = (GID * NX + TID) * 8, h0 = (GIDY * NZ + TIDZ) * VL_H, pos = a.pos0 + t, pr = pos % a.ring_n;
    const int * sel = a.sel ? a.sel + (size_t) t * a.sel_stride : nullptr;
    const int nw = pos + 1 < a.win ? pos + 1 : a.win, n = nw + (sel ? sel[0] : 0);
    const v4f * p = (const v4f *) a.p + ((size_t) t * (a.n_head / 4) + h0 / 4) * a.kmax;
    float s[VL_H][8];
    UNROLL(8) for (int h = 0; h < VL_H; h++) UNROLL(8) for (int j = 0; j < 8; j++) s[h][j] = 0;
    int r[VL_K];                                                 // rows of the next keys, asked for a step ahead: so a step waits for the memory once, not twice
    UNROLL(4) for (int z = 0; z < VL_K; z++) r[z] = key_row(a, sel, pr, nw, min_(TIDY + z * NY, n - 1));
    for (int i = TIDY; i < n; i += VL_K * NY) {
        v4u v[VL_K];
        v4f w[VL_K][VL_H / 4];
        UNROLL(4) for (int z = 0; z < VL_K; z++) {
            const int e = min_(i + z * NY, n - 1), k = e < nw ? e : a.win + e - nw;
            v[z] = ld4((e < nw ? a.ring + (size_t) r[z] * a.n_kv : a.comp + (size_t) r[z] * a.stride) + d0);
            UNROLL(2) for (int g = 0; g < VL_H / 4; g++) w[z][g] = ldf(p + g * a.kmax + k);
        }
        UNROLL(4) for (int z = 0; z < VL_K; z++) r[z] = key_row(a, sel, pr, nw, min_(i + (VL_K + z) * NY, n - 1));
        UNROLL(4) for (int z = 0; z < VL_K; z++) {
            const bool ok = i + z * NY < n;
            UNROLL(2) for (int g = 0; g < VL_H / 4; g++) UNROLL(4) for (int h = 0; h < 4; h++) w[z][g][h] = ok ? w[z][g][h] : 0.0f;
            UNROLL(4) for (int j = 0; j < 4; j++) {
                const float x = h2f((hk) v[z][j]), y = h2f((hk) (v[z][j] >> 16));
                UNROLL(8) for (int h = 0; h < VL_H; h++) { s[h][2 * j] = fma_(x, w[z][h >> 2][h & 3], s[h][2 * j]); s[h][2 * j + 1] = fma_(y, w[z][h >> 2][h & 3], s[h][2 * j + 1]); }
            }
        }
    }
#define OF4(h, q) v4f{s[h][4 * (q)], s[h][4 * (q) + 1], s[h][4 * (q) + 2], s[h][4 * (q) + 3]}
    if (NY == 1) {
        UNROLL(8) for (int h = 0; h < VL_H; h++) UNROLL(2) for (int q = 0; q < 2; q++) put_dims(a, t, h0 + h, d0 + 4 * q, OF4(h, q));
        return;
    }
    v4f * tile = part + (TIDZ * NX + TID) * NY * 2 * VL_H;
    UNROLL(8) for (int h = 0; h < VL_H; h++) UNROLL(2) for (int q = 0; q < 2; q++) tile[TIDY * 2 * VL_H + 2 * h + q] = OF4(h, q);
#undef OF4
    BARRIER();
    if (TIDY >= 2 * VL_H) return;
    v4f o = {0, 0, 0, 0};
    for (int z = 0; z < NY; z += 8) {
        v4f u[8];
        UNROLL(8) for (int e = 0; e < 8; e++) u[e] = tile[(z + e) * 2 * VL_H + TIDY];
        UNROLL(8) for (int e = 0; e < 8; e++) o += u[e];
    }
    put_dims(a, t, h0 + TIDY / 2, d0 + 4 * (TIDY & 1), o);
}

// ------------------------------------------------------------------------------------------------- hyper-connections
// group = (four dimensions for each of HF_N lanes, token); the last group of a token computes the mix.  The norm needs the squares
// of all dimensions, and every group adds them all up by itself: that is quicker than to wait for the sums of the others.
constexpr int HF_N = 128;
KERNEL3(HF_N, 1) void a_hcfin(HcFinArgs a) {
    SHARED float S[HF_N];
    const int t = GIDY, D = a.D, n = D / 4;
#define RCPA __nvvm_rcp_approx_ftz_f        // 1/x to the last bit; the IEEE division took most of the time of the mix
    if (GID == (n + HF_N - 1) / HF_N) {
        if (!a.part) return;
        const float * p = a.part + (size_t) t * a.ngrp * 25;
        const int g = TID / 25 * 16;                             // lane = (one of the 25 sums, 16 of the up to 80 slices)
        float v[25], M[25], C[16], s = 0;                        // C[dst + 4 src]
        UNROLL(16) for (int k = 0; k < 16; k++) v[k] = p[(g + k < a.ngrp ? g + k : 0) * 25 + TID % 25];
        UNROLL(16) for (int k = 0; k < 16; k++) s += g + k < a.ngrp ? v[k] : 0.0f;
        S[TID] = s;
        BARRIER();
        if (TID) return;
        UNROLL(25) for (int i = 0; i < 25; i++) M[i] = S[i];
        UNROLL(4) for (int k = 1; k < 5; k++) { UNROLL(25) for (int i = 0; i < 25; i++) v[i] = S[25 * k + i]; UNROLL(25) for (int i = 0; i < 25; i++) M[i] += v[i]; }
        const float inv = 1.0f / SQRTF(M[24] / (float) (4 * D) + a.rms_eps);
        UNROLL(8) for (int i = 0; i < 8; i++) {
            const float e = RCPA(1.0f + EXPF(-(M[i] * inv * a.scale[i >> 2] + a.base[i])));
            M[i] = i < 4 ? e + a.hc_eps : 2.0f * e;
        }
        UNROLL(4) for (int c = 0; c < 4; c++) {
            float mx = -3.0e38f, sum = 0;
            UNROLL(4) for (int o = 0; o < 4; o++) { const int i = o + 4 * c; C[i] = M[8 + i] * inv * a.scale[2] + a.base[8 + i]; mx = fmax_(mx, C[i]); }
            UNROLL(4) for (int o = 0; o < 4; o++) { C[o + 4 * c] = EXPF(C[o + 4 * c] - mx); sum += C[o + 4 * c]; }
            const float r = RCPA(sum);
            UNROLL(4) for (int o = 0; o < 4; o++) C[o + 4 * c] = C[o + 4 * c] * r + a.hc_eps;
        }
        for (int it = 0; it < a.iters; it++) {
            float r[4];
            if (it) {
                UNROLL(4) for (int c = 0; c < 4; c++) r[c] = RCPA((C[4 * c] + C[4 * c + 1]) + (C[4 * c + 2] + C[4 * c + 3]) + a.hc_eps);
                UNROLL(16) for (int i = 0; i < 16; i++) C[i] *= r[i >> 2];
            }
            UNROLL(4) for (int o = 0; o < 4; o++) r[o] = RCPA((C[o] + C[o + 4]) + (C[o + 8] + C[o + 12]) + a.hc_eps);
            UNROLL(16) for (int i = 0; i < 16; i++) C[i] *= r[i & 3];
        }
#undef RCPA
        UNROLL(24) for (int i = 0; i < 24; i++) a.mix[(size_t) t * KIRA_MIX + i] = i < 8 ? M[i] : C[i - 8];
        return;
    }
    const v4f * X = (const v4f *) (a.X + (size_t) t * 4 * D);
    v4f w = {1, 0, 0, 0}, own = {0, 0, 0, 0};
    if (a.pre) w = ldf(a.pre + (size_t) t * KIRA_MIX);
    float q = 0, u[HF_N / 32];
    for (int b = 0; b * HF_N < n; b += 5) {
        v4f x[5][4];
        UNROLL(5) for (int e = 0; e < 5; e++) UNROLL(4) for (int s = 0; s < 4; s++) { const int i = (b + e) * HF_N + TID; x[e][s] = ldf(X + s * n + (i < n ? i : 0)); }
        UNROLL(5) for (int e = 0; e < 5; e++) {
            const v4f c = x[e][0] * w[0] + x[e][1] * w[1] + x[e][2] * w[2] + x[e][3] * w[3];
            if ((b + e) * HF_N + TID < n) UNROLL(4) for (int k = 0; k < 4; k++) q = fma_(c[k], c[k], q);
            if (b + e == GID) own = c;
        }
    }
    UNROLL(5) for (int k = 16; k; k >>= 1) q += of_lane(q, (TID & 31) ^ k);
    if (!(TID & 31)) S[TID >> 5] = q;
    BARRIER();
    UNROLL(4) for (int k = 0; k < HF_N / 32; k++) u[k] = S[k];
    q = 0;
    UNROLL(4) for (int k = 0; k < HF_N / 32; k++) q += u[k];
    const int i = GID * HF_N + TID;
    if (i >= n) return;
    const v4f r = own * (1.0f / SQRTF(q / (float) D + a.rms_eps)) * ldf(a.norm + 4 * i);
    ((v4f *) (a.cur + (size_t) t * D))[i] = r;
    if (a.cur_host) ((v4f *) (a.cur_host + (size_t) t * D))[i] = r;
}

// ---------------------------------------------------------------------------------------------------- matrix * matrix
// The tensor cores multiply 16 rows x 16 columns of weights with 16 columns x 8 tokens of inputs at once, all 32 lanes of a warp
// together: lane 4 g + l brings four columns of two rows (w0, w1) and of one token (x), and gets the products of its rows with two of
// the tokens, 2 l and 2 l + 1.  Which rows, columns and tokens these are is free, as long as the lanes agree.
struct Quad { float v[4]; };                              // [row][token]
DEV Quad mma(v2a w0, v2a w1, v2a x) {
    Quad d;
    __asm__("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
            : "=f"(d.v[0]), "=f"(d.v[1]), "=f"(d.v[2]), "=f"(d.v[3])
            : "r"(w0[0]), "r"(w1[0]), "r"(w0[1]), "r"(w1[1]), "r"(x[0]), "r"(x[1]), "f"(0.0f));
    return d;
}
// Group = 64 rows x 16 * TG tokens, TG = 1, 2, 4, 8 or 16.  16 warps: TT parts of the tokens times C parts of the columns, piece by
// piece in turn; the sums of the C warps meet in shared memory.
template <int TG> KERNEL3(512, 1) void a_gemm(GemmArgs a) {
    constexpr int TW = TG < 8 ? 16 : 32, TT = 16 * TG / TW, C = 16 / TT, M = TW / 8;       // TW tokens per warp
    SHARED v4a L[16][4][32];
    const int lane = TID & 31, l = lane & 3, g = lane >> 2, wv = TID >> 5, tt = wv % TT;
    const int one = a.panels * ((a.n_tok + 16 * TG - 1) / (16 * TG));
    const bool second = GID >= one;
    const int gid = second ? GID - one : GID, panel = gid % a.panels, t0 = gid / a.panels * 16 * TG + tt * TW;
    const int c1 = a.grp_panels ? (a.panel0 + panel) / a.grp_panels * a.grp_cc : 0;
    const uk * w = (second ? a.w2 : a.w) + (size_t) panel * a.cc * UNP;
    const uk * x = a.x + ((size_t) (t0 / 64) * a.x_cc + c1) * 512 + 256 * (l >> 1) + 4 * (t0 % 64 + g) + 2 * (l & 1);
    float s[M][4][4];
    UNROLL(4) for (int m = 0; m < M; m++) UNROLL(4) for (int k = 0; k < 4; k++) UNROLL(4) for (int i = 0; i < 4; i++) s[m][k][i] = 0;
    if (t0 < a.n_tok) for (int c = wv / TT; c < a.cc; c += C) {
        const uk * q = w + (size_t) c * UNP;
        v2a z[M], v[8], f[4];
        UNROLL(4) for (int m = 0; m < M; m++) z[m] = *(const v2a *) (x + (size_t) c * 512 + 32 * m);
        UNROLL(8) for (int r = 0; r < 8; r++) v[r] = *(const v2a *) (q + 128 * (r >> 1) + 32 * (g >> 1) + 16 * (l >> 1) + 4 * (2 * (g & 1) + (r & 1)) + 2 * (l & 1));
        UNROLL(4) for (int k = 0; k < 4; k++) f[k] = *(const v2a *) (q + 512 + 16 * k + 2 * g);
        UNROLL(4) for (int m = 0; m < M; m++) UNROLL(4) for (int k = 0; k < 4; k++) {
            const Quad d = mma(v[2 * k], v[2 * k + 1], z[m]);
            UNROLL(4) for (int i = 0; i < 4; i++) s[m][k][i] = fma_(d.v[i], as_f(f[k][i >> 1]), s[m][k][i]);
        }
    }
    UNROLL(4) for (int m = 0; m < M; m++) {
        if (m) BARRIER();
        UNROLL(4) for (int k = 0; k < 4; k++) L[wv][k][lane] = *(const v4a *) s[m][k];
        BARRIER();
        UNROLL(4) for (int k = 0; k < 4; k++) if (k % C == wv / TT) {
            float y[4] = {0, 0, 0, 0};
            UNROLL(16) for (int p = tt; p < 16; p += TT) { const v4a b = L[p][k][lane]; UNROLL(4) for (int i = 0; i < 4; i++) y[i] += as_f(b[i]); }
            UNROLL(2) for (int t = 0; t < 2; t++) {
                const int slot = t0 + 8 * m + 2 * l + t, row = (a.panel0 + panel) * 64 + 16 * k + 2 * g;
                if (slot >= a.n_tok) continue;
                const float n = a.tw ? a.tw[slot] * a.scale : a.scale;
                float * o = (second ? a.y2 : a.y) + (size_t) (a.y_slot || !a.tok ? slot : a.tok[slot]) * a.y_stride + row;
                UNROLL(2) for (int r = 0; r < 2; r++) if (row + r < a.rows) o[r] = a.add ? o[r] + y[2 * r + t] * n : y[2 * r + t] * n;
            }
        }
    }
}

#define DENSE(TY)  template KERNEL(1024) void a_matvec<TY, true>(MatvecArgs); template KERNEL(1024) void a_gateup<TY, true>(GateUpArgs);
#define EXPERT(TY) template KERNEL(1024) void a_gateup<TY, false>(GateUpArgs); template KERNEL(1024) void a_down<TY, false>(DownArgs);
DENSE(VT_Q6_K) DENSE(VT_Q8_0) DENSE(VT_BF16) DENSE(VT_F16) DENSE(VT_F32)
EXPERT(VT_IQ2_XXS) EXPERT(VT_IQ2_XS) EXPERT(VT_IQ2_S) EXPERT(VT_IQ3_XXS) EXPERT(VT_IQ3_S) EXPERT(VT_MXFP4)
template KERNEL3(512, 1) void a_gemm<1>(GemmArgs); template KERNEL3(512, 1) void a_gemm<2>(GemmArgs); template KERNEL3(512, 1) void a_gemm<4>(GemmArgs);
template KERNEL3(512, 1) void a_gemm<8>(GemmArgs); template KERNEL3(512, 1) void a_gemm<16>(GemmArgs);
