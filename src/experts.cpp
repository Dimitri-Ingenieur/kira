// SPDX-License-Identifier: Apache-2.0
#include "experts.h"
#include "quant.h"
#include <algorithm>
#include <cmath>
#include <deque>
#include <mutex>
#include <unistd.h>

static const char * kExp[3] = {"gate", "up", "down"};
static const GgufTensor & exp_tensor(const Gguf & g, int il, int m) { return g.need(strf("blk.%d.ffn_%s_exps.weight", il, kExp[m])); }

Experts::Experts(Gguf & g_, const HParams & h, Gpu & gp, Pool & pl, IoPool & i, const StoreOptions & o)
    : g(g_), hp(h), gpu(gp), pool(pl), io(i), opt(o), cpu(pl, h.clamp) {
    cpu.exact = opt.exact > 0;
    for (int il = 0; il < h.n_layer; il++) {
        int ty[3];
        for (int m = 0; m < 3; m++) {
            const GgufTensor & t = exp_tensor(g, il, m);
            const i64 c = m == 2 ? h.n_ff : h.D, r = m == 2 ? h.D : h.n_ff;
            KIRA_CHECK(t.ne[0] == c && t.ne[1] == r && t.ne[2] == h.n_expert, "tensor %s has an unexpected shape", t.name.c_str());
            ty[m] = t.type;
        }
        int c = -1;
        for (size_t k = 0; k < cls.size(); k++)
            if (cls[k].geo.ty_gate == ty[0] && cls[k].geo.ty_up == ty[1] && cls[k].geo.ty_down == ty[2]) c = (int) k;
        if (c < 0) {
            c = (int) cls.size();
            cls.emplace_back();
            cls.back().geo = ExpertGeom::make(h.D, h.n_ff, ty[0], ty[1], ty[2], (int) env_int("KIRA_PARTS", vmin(pool.n_nodes(), KIRA_MAXPART)));
            cls.back().stride = round_up(cls.back().geo.part_bytes, 16384);      // so 128 slots fill large pages, see lock_ram()
            max_bytes = vmax(max_bytes, cls.back().geo.bytes());
        }
        cls[(size_t) c].layers.push_back(il);
        cls_of.push_back(c);
    }
    max_bytes = round_up(max_bytes, 4096);
    loc.resize((size_t) (h.n_layer * h.n_expert));
    use.resize(loc.size());
    pinned_step.assign(loc.size(), 0);
    if (opt.stage <= 0) opt.stage = (int) vmin<size_t>(64, vmax<size_t>(10, gpu.mem_free() / 100 / max_bytes));
    stage = (u8 *) gpu.alloc((size_t) opt.stage * max_bytes);
    stage_ev.assign((size_t) opt.stage, 0);
    stage_busy.assign((size_t) opt.stage, false);
    bounce = (u8 *) gpu.alloc_host((size_t) (opt.bounce + SWAPS) * max_bytes);
    n_lanes = (int) vmin<i64>(KIRA_LANES, vmax<i64>(1, env_int("KIRA_LANES", gpu.tensor_cores() ? 2 : KIRA_LANES)));
    few_most = opt.exact > 1 ? 1 << 30 : (int) env_int("KIRA_FEW", gpu.tensor_cores() ? 4 : 24);
    for (int i = 0; i < n_lanes; i++) {
        lane[i].q = (Queue) (Q_MAIN + i);
        lane[i].act = (float *) gpu.alloc((size_t) KIRA_MAXJOB * (size_t) h.n_ff * 4);
        lane[i].act2 = (float *) gpu.alloc((size_t) KIRA_MAXJOB * (size_t) h.n_ff * 4);
    }
    if (FILE * f = opt.usage_file.empty() ? nullptr : fopen(opt.usage_file.c_str(), "rb")) {
        i32 hd[3];
        std::vector<float> v(loc.size());
        if (fread(hd, 4, 3, f) == 3 && hd[0] == 0x31555056 && hd[1] == h.n_layer && hd[2] == h.n_expert && fread(v.data(), 4, v.size(), f) == v.size())
            for (size_t k = 0; k < v.size(); k++) use[k].slow = std::isfinite(v[k]) && v[k] >= 0 ? v[k] : 0;
        fclose(f);
    }
}
Experts::~Experts() {
    try { IoPool::wait(cold); settle(); gpu.finish(Q_UP); } catch (...) {}
    for (Swap & s : sw) IoPool::drain(s.io);
    for (auto & p : pins) gpu.unpin(p.first);
    for (auto & c : cls) {
        gpu.release(c.dev);
        for (int p = 0; p < KIRA_MAXPART; p++) numa_release(c.host[p], (size_t) c.n_ram * c.stride);
    }
    for (void * p : {(void *) stage, (void *) idx_dev, (void *) w_dev}) gpu.release(p);
    for (Lane & w : lane) for (void * p : {(void *) w.act, (void *) w.act2, (void *) w.unp, (void *) w.xp, (void *) w.ag, (void *) w.au, (void *) w.y}) gpu.release(p);
    for (void * p : {(void *) bounce, (void *) idx_host, (void *) w_host, (void *) rows_host}) gpu.release_host(p);
}

// ---------------------------------------------------------------------------------------------------- usage
// Which experts the next tokens need shows in the last hundred tokens (the text at hand) and in the last thousands (the user's
// habits).  Both count as uses per token, the recent ones more.  The numbers come from replaying recorded conversations.
static const float kSlow = 3000, kQuick = (float) env_num("KIRA_QUICK", 120), kRecent = (float) env_num("KIRA_RECENT", 4) * kSlow / kQuick;      // tokens after which a use counts half; weight
static float faded(float tokens, float half) { return exp2f(-tokens / half); }
static float spread(int n, float half) { return (1 - faded((float) n, half)) * half / ((float) n * 0.6931f); }      // the uses of a prompt fade as if its tokens had come one by one
float Experts::value(int k) const { const Use & u = use[(size_t) k]; const float d = (float) (now - u.at); return u.slow * faded(d, kSlow) + kRecent * u.quick * faded(d, kQuick); }
void Experts::touch(int k, float slow, float quick) {
    Use & u = use[(size_t) k];
    const float d = (float) (now - u.at);
    u = {u.slow * faded(d, kSlow) + slow, u.quick * faded(d, kQuick) + quick, now};
}
void Experts::save_usage() const {
    if (opt.usage_file.empty() || !now) return;
    const std::string tmp = opt.usage_file + ".tmp";
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) return;
    i32 hd[3] = {0x31555056, hp.n_layer, hp.n_expert};
    std::vector<float> v(loc.size());
    for (size_t k = 0; k < v.size(); k++) v[k] = use[k].slow * faded((float) (now - use[k].at), kSlow);
    const bool ok = fwrite(hd, 4, 3, f) == 3 && fwrite(v.data(), 4, v.size(), f) == v.size();
    if (fclose(f) == 0 && ok) rename(tmp.c_str(), opt.usage_file.c_str());
}

// ---------------------------------------------------------------------------------------------------- disk
void Experts::read_piece(int il, int e, int m, int p0, int p1, u8 * const * part) const {
    thread_local AlignedBuf buf;
    const ExpertGeom & q = cls[(size_t) cls_of[(size_t) il]].geo;
    const GgufTensor & t = exp_tensor(g, il, m);
    const u64 rb = t.row_bytes(), eb = t.bytes / (u64) hp.n_expert;
    const u8 * src = g.read_direct(t, (u64) e * eb + (u64) p0 * 64 * rb, (u64) (p1 - p0) * 64 * rb, buf);
    const int nb = m == 2 ? q.nb_ff : q.nb_in, ppp = m == 2 ? q.ppd : q.ppf;
    const size_t off = m == 0 ? 0 : m == 1 ? q.off_up : q.off_down, pb = (size_t) nb * (size_t) pk_block(t.type);
    for (int p = p0; p < p1; p++) pack_expert_panel(t.type, src + (u64) (p - p0) * 64 * rb, nb, part[p / ppp] + off + (size_t) (p % ppp) * pb);
}
void Experts::read_expert(int il, int e, u8 * const * part, IoPool::Group & grp, bool urgent) {
    struct P { u8 * p[KIRA_MAXPART]; } pp;
    for (int i = 0; i < KIRA_MAXPART; i++) pp.p[i] = i < cls[(size_t) cls_of[(size_t) il]].geo.parts ? part[i] : nullptr;
    for (int m = 0; m < 3; m++) {
        const GgufTensor & t = exp_tensor(g, il, m);
        const int n = (int) (t.ne[1] / 64), chunk = vmax(1, (int) (1200000 / (64 * t.row_bytes())));
        for (int a = 0; a < n; a += chunk) io.add(grp, [=] { read_piece(il, e, m, a, vmin(a + chunk, n), pp.p); }, urgent);
    }
}
void Experts::read_raw(int il, int e, std::vector<float> & gate, std::vector<float> & up, std::vector<float> & down) {
    std::vector<float> * o[3] = {&gate, &up, &down};
    for (int m = 0; m < 3; m++) {
        const GgufTensor & t = exp_tensor(g, il, m);
        const u64 eb = t.bytes / (u64) hp.n_expert, rb = t.row_bytes();
        std::vector<u8> r(eb);
        g.read(t, (u64) e * eb, eb, r.data());
        o[m]->resize((size_t) (t.ne[0] * t.ne[1]));
        for (i64 i = 0; i < t.ne[1]; i++) dequant_row(t.type, r.data() + (u64) i * rb, o[m]->data() + i * t.ne[0], t.ne[0]);
    }
}

void Experts::load(bool verbose) {
    const int total = (int) loc.size();
    double all = 0, spare = 0;
    for (int k = 0; k < total; k++) all += (double) cls[(size_t) cls_of[(size_t) (k / hp.n_expert)]].geo.bytes();
    for (auto & c : cls) spare += SPARE * (double) c.geo.bytes();
    const double vb = opt.vram_gb >= 0 ? opt.vram_gb * 1e9 : vmax(0.0, (double) gpu.mem_free() - opt.vram_keep_gb * 1e9 - spare);
    std::vector<int> ord((size_t) total);
    std::vector<float> val((size_t) total);
    for (int k = 0; k < total; k++) { ord[(size_t) k] = k; val[(size_t) k] = value(k) / (float) cls[(size_t) cls_of[(size_t) (k / hp.n_expert)]].geo.bytes(); }
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {     // most used first; without statistics evenly over the layers
        if (val[(size_t) a] != val[(size_t) b]) return val[(size_t) a] > val[(size_t) b];
        const int ea = a % hp.n_expert, eb = b % hp.n_expert;
        return ea != eb ? ea < eb : a < b;
    });
    std::vector<int> v, r;
    double uv = 0, ur = 0;
    size_t i = 0;
    for (; i < ord.size(); i++) {
        const Class & c = cls[(size_t) cls_of[(size_t) (ord[i] / hp.n_expert)]];
        if (uv + (double) c.geo.bytes() > vb) break;
        uv += (double) c.geo.bytes();
        v.push_back(ord[i]);
    }
    const double have = (double) mem_available() - (gpu.in_ram() ? uv : 0), own = 0.3e9;      // own: what the engine still allocates itself; page tables take 0.4 % of the store
    const double rb = opt.ram_gb >= 0 ? opt.ram_gb * 1e9 : vmax(0.0, (have - own - opt.ram_keep_gb * 1e9) / 1.004);
    for (; i < ord.size(); i++) {
        const Class & c = cls[(size_t) cls_of[(size_t) (ord[i] / hp.n_expert)]];
        const double n = (double) (c.stride * (size_t) c.geo.parts);
        if (ur + n > rb) break;
        ur += n;
        r.push_back(ord[i]);
    }
    if (opt.ram_gb >= 0) {
        const double most = vmax(0.0, (have - own - 2e9) / 1.004);
        KIRA_CHECK(ur <= most, "--ram-gb %.0f is too much: %.0f GB of RAM are available, so %.0f is the most that is safe", opt.ram_gb, floor(have / 1e9), floor(most / 1e9));
    }
    for (int k : v) { Class & c = cls[(size_t) cls_of[(size_t) (k / hp.n_expert)]]; loc[(size_t) k] = {VRAM, c.n_vram++, nullptr}; c.in_vram.push_back(k); }
    for (int k : r) { Class & c = cls[(size_t) cls_of[(size_t) (k / hp.n_expert)]]; loc[(size_t) k] = {RAM, c.n_ram++, nullptr}; c.in_ram.push_back(k); }
    if (verbose) KIRA_LOG("experts: %d in %.1f GB; VRAM %zu (%.1f GB), RAM %zu (%.1f GB), disk %zu", total, all / 1e9, v.size(), uv / 1e9, r.size(), ur / 1e9, (size_t) total - v.size() - r.size());
    const double tight = ur - (double) mem_free();
    if (verbose && tight > 10e9) KIRA_LOG("  The system must first give up %.0f GB of other files it has cached, which makes loading slow.\n"
                                        "  This before the start avoids it: sudo sysctl vm.drop_caches=1", tight / 1e9);
    vram_used = (size_t) uv;
    ram_used = (size_t) ur;
    for (auto & c : cls) {
        if (c.n_vram && c.n_ram && opt.swap) for (int s = 0; s < SPARE; s++) { c.spare.push_back({c.n_vram + s, 0}); c.in_vram.push_back(-1); }
        if (c.n_vram) c.dev = (u8 *) gpu.alloc(c.in_vram.size() * c.geo.bytes());
        for (int s = 0; s < c.n_vram; s++) loc[(size_t) c.in_vram[(size_t) s]].dev = c.dev + (size_t) s * c.geo.bytes();
        for (int p = 0; c.n_ram && p < c.geo.parts; p++) {
            c.host[p] = (u8 *) numa_alloc((size_t) c.n_ram * c.stride, pool.n_nodes() > 1 ? p : -1);
            KIRA_CHECK(c.host[p], "cannot reserve %.1f GB of RAM", (double) ((size_t) c.n_ram * c.stride) / 1e9);
        }
    }
    // The memory of the store comes from the system while the experts for the VRAM are on their way, in the order in which it will be filled.
    struct Piece { size_t c, at; };
    std::vector<Piece> piece;
    std::vector<size_t> needs;                                   // [r] so many pieces must be there before the expert is read
    const size_t step = vmax((size_t) 64 << 20, huge_page());
    std::vector<size_t> end(cls.size(), 0);
    for (int k : r) {
        const size_t ci = (size_t) cls_of[(size_t) (k / hp.n_expert)];
        for (; end[ci] < (size_t) (loc[(size_t) k].slot + 1) * cls[ci].stride; end[ci] += step) piece.push_back({ci, end[ci]});
        needs.push_back(piece.size());
    }
    HugePages mem[KIRA_MAXPART];
    std::atomic<size_t> taken{0};
    std::atomic<bool> stop{false}, hurry{false};
    struct Join { std::thread t; std::atomic<bool> & stop; ~Join() { stop = true; if (t.joinable()) t.join(); } } memory{std::thread([&] {
        unpin_thread();
        if (tight > -2e9 && uv > ur / 2) make_room((size_t) ur);
        for (size_t i = 0; i < piece.size() && !stop; taken = ++i) {
            const Class & c = cls[piece[i].c];
            for (int p = 0; p < c.geo.parts; p++) mem[p].take(c.host[p] + piece[i].at, vmin(step, (size_t) c.n_ram * c.stride - piece[i].at), pool.n_nodes() > 1 ? p : -1, hurry);
        }
    }), stop};
    const double t0 = now_s();
    double seen = t0, done = 0;
    struct Drain { std::vector<IoPool::Group> & g; ~Drain() { for (auto & q : g) IoPool::drain(q); } };      // on errors, too
    auto show = [&](bool end) {
        if (!verbose || (!end && now_s() - seen < 5)) return;
        seen = now_s();
        KIRA_LOG("  loaded %.1f of %.1f GB (%.2f GB/s)", done / 1e9, (uv + ur) / 1e9, done / 1e9 / (seen - t0));
    };
    {   // VRAM: disk -> pinned slot -> GPU
        std::vector<IoPool::Group> gr((size_t) opt.bounce);
        Drain drain{gr};
        std::vector<int> what((size_t) opt.bounce, -1);
        std::vector<u64> ev((size_t) opt.bounce, 0);
        size_t nx = 0, fin = 0;
        while (fin < v.size()) {
            bool moved = false;
            for (int b = 0; b < opt.bounce; b++) {
                const size_t B = (size_t) b;
                if (what[B] >= 0 && !gr[B].open.load()) {
                    IoPool::check(gr[B]);
                    const Class & c = cls[(size_t) cls_of[(size_t) (what[B] / hp.n_expert)]];
                    u8 * part[KIRA_MAXPART];
                    bounce_parts(c, b, part);
                    upload(c, part, (u8 *) loc[(size_t) what[B]].dev);
                    ev[B] = gpu.mark(Q_UP);
                    done += (double) c.geo.bytes();
                    what[B] = -1;
                    fin++;
                    moved = true;
                }
                if (what[B] < 0 && nx < v.size() && (!ev[B] || gpu.done(ev[B]))) {
                    const int k = v[nx++];
                    u8 * part[KIRA_MAXPART];
                    bounce_parts(cls[(size_t) cls_of[(size_t) (k / hp.n_expert)]], b, part);
                    what[B] = k;
                    read_expert(k / hp.n_expert, k % hp.n_expert, part, gr[B], false);
                    moved = true;
                }
            }
            show(false);
            if (!moved) { timespec t = {0, 100000}; nanosleep(&t, nullptr); }
        }
        gpu.finish(Q_UP);
    }
    std::string locked;
    hurry = true;
    {   // RAM, the most valued experts first; another thread page-locks what is there
        std::vector<IoPool::Group> gr(r.size());
        Drain drain{gr};
        std::vector<std::atomic<int>> there(cls.size());         // so many slots of a class are filled
        std::exception_ptr err;
        Join lock{std::thread([&] {
            while (taken < piece.size() && !stop) { timespec t = {0, 1000000}; nanosleep(&t, nullptr); }
            try { locked = lock_ram(there, stop); } catch (...) { err = std::current_exception(); }
        }), stop};
        for (size_t nx = 0, fin = 0; fin < r.size();) {
            for (; nx < r.size() && nx < fin + 2 * (size_t) io.size() && taken >= needs[nx]; nx++) {
                const int k = r[nx];
                const Class & c = cls[(size_t) cls_of[(size_t) (k / hp.n_expert)]];
                u8 * part[KIRA_MAXPART];
                host_parts(c, loc[(size_t) k].slot, part);
                read_expert(k / hp.n_expert, k % hp.n_expert, part, gr[nx], false);
            }
            const size_t before = fin;
            for (; fin < nx && !gr[fin].open.load(std::memory_order_acquire); fin++) {
                IoPool::check(gr[fin]);
                const size_t ci = (size_t) cls_of[(size_t) (r[fin] / hp.n_expert)];
                there[ci].store(loc[(size_t) r[fin]].slot + 1, std::memory_order_release);
                done += (double) (cls[ci].stride * (size_t) cls[ci].geo.parts);
            }
            show(false);
            if (fin == before) { timespec t = {0, 200000}; nanosleep(&t, nullptr); }
        }
        show(true);
        memory.t.join();
        size_t small = 0;
        for (auto & m : mem) small += m.small;
        if (verbose && small) KIRA_LOG("  %.1f GB of the RAM store lie on small pages, Linux could not make more large ones", (double) small / 1e9);
        lock.t.join();
        if (err) std::rethrow_exception(err);
    }
    if (verbose && ur > 0) KIRA_LOG("%s", locked.c_str());
    for (auto & c : cls) if (c.n_ram && c.locked[0]) {
        u8 * part[KIRA_MAXPART];
        host_parts(c, 0, part);
        double t = 0;
        for (int s = 0; s < opt.stage; s++) {
            upload(c, part, stage + (size_t) s * max_bytes);
            if (!s) { gpu.finish(Q_UP); t = now_s(); }               // the first one only wakes the GPU up
        }
        gpu.finish(Q_UP);
        bw_up = (opt.stage - 1) * (double) c.geo.bytes() / (now_s() - t);
        if (verbose) KIRA_LOG("  the way to the GPU: %.1f GB/s", bw_up / 1e9);
        break;
    }
}
// Registers the RAM store with the GPU in pieces of up to 4 GB, the most used slots first, so that it can be read at full
// speed.  Behind an IOMMU that takes more: only what it maps with large pages arrives at 40 GB/s, the rest at 22.  For that a piece
// has to begin where a large page does, and it must be smaller than 4 GiB, because the driver of NVIDIA maps so much at a time, less
// one small page.  The kernel may allow only part of it; the other slots then take a detour through a page-locked buffer.  Slots on
// small pages do so, too: Linux moves such pages when it tidies up, and that stops the GPU (see pool.h).  Waits until the slots
// are filled, for before that they have no pages.  Returns what is worth telling.
// Pages that lie where Linux wants to keep blocks movable (CMA) go elsewhere before they are locked, all those of a piece at once.  If
// these are more than a sixteenth of all pages in use and no large ones are free, the kernel waits for itself and never returns.  So
// the whole store must be there first, and a piece is a small part of it.
std::string Experts::lock_ram(const std::vector<std::atomic<int>> & there, const std::atomic<bool> & stop) {
    double got = 0, want = 0;
    for (auto & c : cls) { c.locked.assign((size_t) c.n_ram, 0); want += (double) c.n_ram * (double) c.stride * c.geo.parts; }
    const size_t lim = gpu.pin_limit(), room = lim > ((size_t) 2 << 30) ? lim - ((size_t) 2 << 30) : 0;     // 2 GB for others
    const double piece = vmin(env_int("KIRA_PIN_PIECE_MB", 4094) * 1048576.0, want / 24);
    bool more = env_int("KIRA_PIN", 1) != 0, refused = false;
    std::vector<int> at(cls.size(), 0);                                         // next slot of each class
    while (more) {
        more = false;
        for (size_t ci = 0; ci < cls.size(); ci++) {
            Class & c = cls[ci];
            auto steady = [&](int s) {
                while (there[ci].load(std::memory_order_acquire) <= s) { if (stop) return false; timespec t = {0, 1000000}; nanosleep(&t, nullptr); }
                for (int p = 0; p < c.geo.parts; p++) if (huge_bytes(c.host[p] + (size_t) s * c.stride, c.stride) < c.stride) return false;
                return true;
            };
            const double slot = (double) c.stride * c.geo.parts;
            int per = vmax(1, (int) (vmin(piece, (double) room - got) / slot));
            int & next = at[ci];
            while (!refused && next < c.n_ram && !steady(next)) next++;
            const int a = next;
            int whole = 512;                                                    // so many slots fill large pages
            while (whole > 1 && (size_t) (whole / 2) * c.stride % ((size_t) 2 << 20) == 0) whole /= 2;
            if (a % whole) per = vmin(per, whole - a % whole); else if (per > whole) per -= per % whole;
            while (!refused && next < c.n_ram && next < a + per && (next == a || steady(next))) next++;
            const int n = next - a;
            if (n <= 0 || refused) continue;
            const size_t len = (size_t) n * c.stride;                       // whole slots: a copy must not cross two pieces
            if (got + n * slot > (double) room) { refused = true; continue; }
            int p = 0;
            while (p < c.geo.parts && gpu.pin(c.host[p] + (size_t) a * c.stride, len)) p++;
            if (p < c.geo.parts) {                                          // full: give the last piece back as well
                while (p--) gpu.unpin(c.host[p] + (size_t) a * c.stride);
                refused = true;
                continue;
            }
            for (p = 0; p < c.geo.parts; p++) pins.push_back({c.host[p] + (size_t) a * c.stride, len});
            for (int s = a; s < a + n; s++) c.locked[(size_t) s] = 1;
            got += n * slot;
            more = true;
        }
    }
    std::string say = strf("  page-locked for the GPU: %.1f of %.1f GB", got / 1e9, want / 1e9);
    if (refused) say += strf("\n  The kernel lets the GPU map only this much RAM; the rest takes a detour through a buffer (slower prompts).\n"
                             "  To lock all of it, boot with ttm.pages_limit=%llu (older kernels: amdgpu.gttsize=%llu).",
                             (unsigned long long) sysconf(_SC_PHYS_PAGES), (unsigned long long) sysconf(_SC_PHYS_PAGES) / 256);
    return say;
}
void Experts::host_copy(const Class & c, u8 * const * dst, u8 * const * src, IoPool::Group & grp, bool urgent) {
    const size_t piece = (size_t) 1536 << 10;
    for (int p = 0; p < c.geo.parts; p++) for (size_t o = 0; o < c.geo.part_bytes; o += piece) {
        u8 * d = dst[p] + o;
        const u8 * s = src[p] + o;
        const size_t n = vmin(piece, c.geo.part_bytes - o);
        io.add(grp, [=] { memcpy(d, s, n); }, urgent);
    }
}

// ---------------------------------------------------------------------------------------------------- moving experts
void Experts::upload(const Class & c, u8 * const * part, u8 * dev) {
    for (int p = 0; p < c.geo.parts; p++) gpu.copy(Q_UP, dev + (size_t) p * c.geo.part_bytes, part[p], c.geo.part_bytes);
}
int Experts::free_stage() {
    for (int s = 0; s < opt.stage; s++)
        if (!stage_busy[(size_t) s] && (!stage_ev[(size_t) s] || gpu.done(stage_ev[(size_t) s]))) return s;
    return -1;
}
int Experts::victim(Class & c, u64 st_) {
    int best = -1;
    float bv = 0;
    for (int s = 0; s < c.n_ram; s++) {
        const int k = c.in_ram[(size_t) s];
        if (pinned_step[(size_t) k] == st_ || moving(k)) continue;
        const float v = value(k);
        if (best < 0 || v < bv) { best = s; bv = v; }
    }
    return best;
}
void Experts::fetch(int il, int e, u64 st_) {
    Class & c = cls[(size_t) cls_of[(size_t) il]];
    const int s = victim(c, st_), k = key(il, e);
    if (s < 0) return;                            // stays on disk; the caller goes through a bounce slot
    Loc & old = loc[(size_t) c.in_ram[(size_t) s]];
    if (old.kind == RAM && old.slot == s) old = Loc();       // after an error a slot may name an expert that lives elsewhere
    c.in_ram[(size_t) s] = k;
    loc[(size_t) k] = {RAM, s, nullptr};
    fetched.push_back(k);
    u8 * part[KIRA_MAXPART];
    host_parts(c, s, part);
    read_expert(il, e, part, cold, true);
}
void Experts::undo_reads() {                      // slots that were not filled must not pass for their experts
    IoPool::drain(cold);
    for (int k : fetched) loc[(size_t) k] = Loc();
    fetched.clear();
    cold.bad = false;
}
int Experts::worst(Class & c) {
    if (c.worst < 0 || now - c.worst_at > 16 || moving(c.worst) || loc[(size_t) c.worst].kind != VRAM || value(c.worst) > c.worst_v) {      // or it was used since
        c.worst = -1;
        for (int k : c.in_vram) if (k >= 0) {
            const float v = value(k);
            if ((c.worst < 0 || v < c.worst_v) && !moving(k)) { c.worst = k; c.worst_v = v; }
        }
        c.worst_at = now;
    }
    return c.worst;
}
bool Experts::worth(int a) {
    if (loc[(size_t) a].kind != RAM || moving(a)) return false;
    const int b = worst(cls[(size_t) cls_of[(size_t) (a / hp.n_expert)]]);
    return b >= 0 && value(a) >= 1.25f * value(b);
}
Experts::Swap * Experts::begin_swap(int a) {
    Class & c = cls[(size_t) cls_of[(size_t) (a / hp.n_expert)]];
    Swap * s = nullptr;
    for (Swap & x : sw) if (x.phase == IDLE) s = &x;
    if (!s || c.spare.empty() || (c.spare.front().second && !gpu.done(c.spare.front().second))) return nullptr;
    s->a = a; s->b = worst(c); s->slot = c.spare.front().first; s->ram_slot = loc[(size_t) a].slot;
    c.spare.pop_front();
    s->dev = c.dev + (size_t) s->slot * c.geo.bytes();
    s->locked = c.locked[(size_t) s->ram_slot] != 0;
    u8 * part[KIRA_MAXPART], * buf[KIRA_MAXPART];
    host_parts(c, s->ram_slot, part);
    if (s->locked) {
        upload(c, part, s->dev);
        s->ev = gpu.mark(Q_UP);
        s->phase = A_UP;
    } else {
        bounce_parts(c, opt.bounce + (int) (s - sw), buf);
        host_copy(c, buf, part, s->io, false);
        s->phase = A_BUF;
    }
    return s;
}
void Experts::go_on() {
    for (Swap & s : sw) {
        if (s.phase == IDLE || (s.phase == A_BUF || s.phase == B_BUF ? s.io.open.load(std::memory_order_acquire) != 0 : !gpu.done(s.ev))) continue;
        Class & c = cls[(size_t) cls_of[(size_t) (s.a / hp.n_expert)]];
        Loc & a = loc[(size_t) s.a], & b = loc[(size_t) s.b];
        u8 * part[KIRA_MAXPART], * buf[KIRA_MAXPART];
        host_parts(c, s.ram_slot, part);
        bounce_parts(c, opt.bounce + (int) (&s - sw), buf);
        if (s.phase == A_BUF) {
            upload(c, buf, s.dev);
            s.ev = gpu.mark(Q_UP);
            s.phase = A_UP;
        } else if (s.phase == A_UP) {             // a is there; its place in RAM can take b
            a = {VRAM, s.slot, s.dev};
            c.in_vram[(size_t) s.slot] = s.a;
            for (int p = 0; p < c.geo.parts; p++) gpu.copy(Q_DOWN, (s.locked ? part : buf)[p], b.dev + (size_t) p * c.geo.part_bytes, c.geo.part_bytes);
            s.ev = gpu.mark(Q_DOWN);
            s.phase = B_DOWN;
        } else if (s.phase == B_DOWN && !s.locked) {
            host_copy(c, part, buf, s.io, false);
            s.phase = B_BUF;
        } else {                                  // b is in RAM; its place in VRAM is free when the kernels are done that still read it
            c.in_vram[(size_t) b.slot] = -1;
            c.spare.push_back({b.slot, gpu.mark(Q_MAIN)});
            b = {RAM, s.ram_slot, nullptr};
            c.in_ram[(size_t) s.ram_slot] = s.b;
            s.phase = IDLE;
            st.swaps++;
        }
    }
}
void Experts::want(std::vector<int> v) {
    std::sort(v.begin(), v.end(), [&](int a, int b) { return value(a) < value(b); });
    wish.insert(wish.end(), v.begin(), v.end());
    if (wish.size() > 500) wish.erase(wish.begin(), wish.end() - 500);
}
void Experts::swap_some(int most) {
    for (const Swap & s : sw) most -= s.phase != IDLE;
    for (; !wish.empty() && most > 0; wish.pop_back()) if (worth(wish.back())) { if (!begin_swap(wish.back())) break; most--; }
}
void Experts::settle() {
    for (Swap & s : sw) while (s.phase != IDLE) {
        if (s.phase == A_BUF || s.phase == B_BUF) IoPool::wait(s.io); else gpu.wait(s.ev);
        go_on();
    }
}

// ---------------------------------------------------------------------------------------------------- computing
void Experts::gpu_few(Lane & w, const Class & c, const Job * jobs, int nj, const int * first, const int * row, int nt, const float * x, float * y, bool add) {
    const ExpertGeom & q = c.geo;
    GateUpArgs a = {};
    for (int i = 0; i < nj; i++) a.job[i] = jobs[i];
    a.off_gate = 0; a.off_up = q.off_up; a.part_bytes = q.part_bytes;
    a.panels = q.ppf * q.parts; a.ppp = q.ppf; a.nb = q.nb_in;
    a.x = x; a.a = w.act; a.x_stride = hp.D; a.a_stride = hp.n_ff; a.lim = hp.clamp;
    a.nw = gpu.waves_for(2 * nj * a.panels, vmin(8, a.nb));
    const u32 gr = (u32) (nj * a.panels), ln = (u32) (128 * a.nw);
    if (nj) {
        if (q.ty_gate == q.ty_up) gpu.run(KN_GATEUP, gr, ln, a, q.ty_gate, false);
        else {
            a.mode = 1;
            gpu.run(KN_GATEUP, gr, ln, a, q.ty_gate, false);
            a.mode = 2;
            a.a = w.act2;
            gpu.run(KN_GATEUP, gr, ln, a, q.ty_up, false);
            ActArgs z = {w.act, w.act2, w.act, hp.n_ff, hp.n_ff, hp.n_ff, hp.clamp};
            gpu.run(KN_ACT, (u32) nj, 256, z);
        }
    }
    DownArgs d = {};
    for (int i = 0; i < nj; i++) d.job[i] = jobs[i];
    for (int t = 0; t < nt; t++) { d.first[t] = first[t]; d.row[t] = row[t]; }
    d.first[nt] = nj;
    d.off_down = q.off_down; d.part_bytes = q.part_bytes;
    d.panels = q.ppd * q.parts; d.ppp = q.ppd; d.nb = q.nb_ff;
    d.a = w.act; d.y = y; d.a_stride = hp.n_ff; d.y_stride = hp.D; d.add = add;
    d.nw = gpu.waves_for(nt * d.panels, 12);
    gpu.run(KN_DOWN, (u32) (nt * d.panels), (u32) (64 * d.nw), d, q.ty_down, false);
}

bool Experts::few(int il, int n, const float * x_dev, const float * x_host, Route r, float * y_dev, float * y_host, bool & used_cpu) {
    struct Ent { int k; int n; int tok[KIRA_MAXJOB]; float w[KIRA_MAXJOB]; };
    Class & c = cls[(size_t) cls_of[(size_t) il]];
    if (!fetched.empty() || cold.bad.load()) undo_reads();   // the last call ended with an error
    if (!guests.empty() || !to_send.empty()) part_with_guests();
    if (il == 0) now += (u32) n;
    step++;
    KIRA_ASSERT(n * hp.n_used <= KIRA_MAXJOB);
    Ent en[KIRA_MAXJOB];
    int ne = 0;
    for (int t = 0; t < n; t++) for (int u = 0; u < hp.n_used; u++) {
        const int k = key(il, r.id[t * hp.n_used + u]);
        int i = 0;
        while (i < ne && en[i].k != k) i++;
        if (i == ne) { en[ne].k = k; en[ne++].n = 0; }
        en[i].tok[en[i].n] = t;
        en[i].w[en[i].n++] = r.w[t * hp.n_used + u];
    }
    for (int i = 0; i < ne; i++) { pinned_step[(size_t) en[i].k] = step; touch(en[i].k, (float) en[i].n, (float) en[i].n); }

    // disk: start reading at once, into RAM slots that nobody needs now
    std::vector<int> on_disk, in_ram;
    for (int i = 0; i < ne; i++) if (loc[(size_t) en[i].k].kind == DISK) { on_disk.push_back(i); fetch(il, en[i].k % hp.n_expert, step); }

    // VRAM
    auto launch = [&](const std::vector<int> & list, bool add) {
        Job jobs[KIRA_MAXJOB];
        int first[KIRA_MAXJOB + 1], row[KIRA_MAXJOB], nj = 0;
        for (int t = 0; t < n; t++) {
            first[t] = nj;
            row[t] = t;
            for (int i : list) for (int z = 0; z < en[i].n; z++) if (en[i].tok[z] == t) jobs[nj++] = {loc[(size_t) en[i].k].dev, t, en[i].w[z]};
        }
        gpu_few(lane[0], c, jobs, nj, first, row, n, x_dev, y_dev, add);
    };
    std::vector<int> here;
    for (int i = 0; i < ne; i++) {
        const Loc & l = loc[(size_t) en[i].k];
        if (l.kind == VRAM) here.push_back(i);
        else if (std::find(on_disk.begin(), on_disk.end(), i) == on_disk.end()) in_ram.push_back(i);
    }
    st.vram += here.size(); st.ram += in_ram.size(); st.disk += on_disk.size();
    bool any = false;
    if (!here.empty()) { launch(here, false); any = true; }

    // RAM: hand some to the GPU if the copy is faster than the cores
    if (opt.stream && c.cpu_s > 0 && in_ram.size() > 1) {
        const double tu = (double) c.geo.bytes() / (0.5 * bw_up) + 100e-6;       // half: the cores read the same RAM meanwhile
        size_t best = 0, able = 0;
        auto can = [&](int i) { return c.locked[(size_t) loc[(size_t) en[i].k].slot] && !moving(en[i].k); };
        for (int i : in_ram) able += can(i);
        double bt = c.cpu_s * (double) in_ram.size();
        for (size_t k = 1; k < in_ram.size() && k <= able; k++) { const double t = vmax(c.cpu_s * (double) (in_ram.size() - k), tu * (double) k); if (t < 0.93 * bt) { bt = t; best = k; } }
        if (best) std::sort(in_ram.begin(), in_ram.end(), [&](int a, int b) {      // the most valued ones go, and may stay there
            const bool ca = can(a), cb = can(b);
            return ca != cb ? ca < cb : value(en[a].k) < value(en[b].k);
        });
        for (; best; best--) {
            const int i = in_ram.back(), k = en[i].k, s = free_stage();
            const Swap * const w = worth(k) ? begin_swap(k) : nullptr;
            if (!w && s < 0) break;
            in_ram.pop_back();
            u8 * const dev = w ? w->dev : stage + (size_t) s * max_bytes, * part[KIRA_MAXPART];
            host_parts(c, loc[(size_t) k].slot, part);
            if (!w) upload(c, part, dev);
            gpu.hold(Q_MAIN, w ? w->ev : gpu.mark(Q_UP));
            const Loc keep = loc[(size_t) k];
            loc[(size_t) k].dev = dev;
            launch({i}, any);
            loc[(size_t) k] = keep;
            if (!w) stage_ev[(size_t) s] = gpu.mark(Q_MAIN);
            any = true;
            st.streamed++;
        }
    }

    // the cores
    used_cpu = false;
    CpuJob jobs[KIRA_MAXJOB];
    if (!in_ram.empty() || !on_disk.empty()) { cpu.reserve(n, hp.D); cpu.set_input(x_host, 0, n); }
    auto cores = [&](const std::vector<int> & list, bool zero) {
        int nj = 0;
        for (int i : list) {
            CpuJob & j = jobs[nj++];
            u8 * part[KIRA_MAXPART];
            host_parts(c, loc[(size_t) en[i].k].slot, part);
            for (int p = 0; p < c.geo.parts; p++) j.part[p] = part[p];
            j.g = &c.geo; j.n_tok = en[i].n; j.tok = en[i].tok; j.w = en[i].w;
        }
        cpu.run(jobs, nj, y_host, 0, zero ? n : 0);
    };
    if (!in_ram.empty()) {
        const double t0 = now_s();
        cores(in_ram, true);
        const double dt = now_s() - t0;
        double ev = 0;
        for (int i : in_ram) ev += 1 + 0.35 * (en[i].n - 1);
        c.cpu_s = c.cpu_s > 0 ? 0.95 * c.cpu_s + 0.05 * dt / ev : dt / ev;
        st.t_cpu += dt;
        used_cpu = true;
    }
    if (!on_disk.empty()) {
        const double t0 = now_s();
        std::vector<int> ok, left;
        for (int i : on_disk) (loc[(size_t) en[i].k].kind == RAM ? ok : left).push_back(i);
        IoPool::wait(cold);
        fetched.clear();
        const double t1 = now_s();
        st.t_disk += t1 - t0;
        if (!ok.empty()) { cores(ok, !used_cpu); used_cpu = true; }
        for (size_t a = 0; a < left.size(); a += (size_t) opt.bounce) {      // no room in RAM: straight from a bounce slot
            const int nj = (int) vmin(left.size() - a, (size_t) opt.bounce);
            for (int b = 0; b < nj; b++) {
                const Ent & x = en[left[a + (size_t) b]];
                u8 * part[KIRA_MAXPART];
                bounce_parts(c, b, part);
                for (int p = 0; p < c.geo.parts; p++) jobs[b].part[p] = part[p];
                jobs[b].g = &c.geo; jobs[b].n_tok = x.n; jobs[b].tok = x.tok; jobs[b].w = x.w;
                read_expert(il, x.k % hp.n_expert, part, cold, true);
            }
            IoPool::wait(cold);
            cpu.run(jobs, nj, y_host, 0, used_cpu ? 0 : n);
            used_cpu = true;
        }
        st.t_cpu += now_s() - t1;
    }
    // A copy takes RAM bandwidth that the cores need.  So one goes at a time, and it starts now that they are done: then it is
    // through when the next layer needs them.  Only where the way to the GPU is slow two go side by side.
    std::vector<int> v;
    if (prompt_seen) {                            // what the prompt used much and is not in VRAM yet
        prompt_seen = false;
        wish.clear();
        for (int k = 0; k < (int) loc.size(); k++) if (worth(k)) v.push_back(k);
        want(v);
        v.clear();
    }
    for (int i : in_ram) v.push_back(en[i].k);
    want(v);
    go_on();
    swap_some(bw_up > 20e9 ? 1 : 2);
    return any;
}

void Experts::reserve_batch(int n) {
    if (n <= batch_n) return;
    for (void * p : {(void *) idx_dev, (void *) w_dev}) gpu.release(p);
    for (void * p : {(void *) idx_host, (void *) w_host, (void *) rows_host}) gpu.release_host(p);
    batch_n = n;
    const size_t most = round_up((size_t) vmin(n, MANY), 64), wide = round_up((size_t) vmax(hp.D, hp.n_ff), 256);
    for (int i = 0; i < n_lanes; i++) {
        Lane & w = lane[i];
        for (void * p : {(void *) w.unp, (void *) w.xp, (void *) w.ag, (void *) w.au, (void *) w.y}) gpu.release(p);
        w.unp = (u32 *) gpu.alloc(2 * round_up((size_t) hp.D, 64) * round_up((size_t) hp.n_ff, 64) / 1024 * 2304);     // two matrices
        w.xp = (u32 *) gpu.alloc(most * wide * 2);
        w.ag = (float *) gpu.alloc(most * (size_t) hp.n_ff * 4);
        w.au = (float *) gpu.alloc(most * (size_t) hp.n_ff * 4);
        w.y = i == 0 ? nullptr : (float *) gpu.alloc((size_t) n * (size_t) hp.D * 4);
    }
    const size_t m = round_up((size_t) n * (size_t) hp.n_used * 4, KIRA_BRING);
    idx_dev = (int *) gpu.alloc(m);
    w_dev = (float *) gpu.alloc(m);
    idx_host = (int *) gpu.alloc_host(m);
    w_host = (float *) gpu.alloc_host(m);
    rows_host = (int *) gpu.alloc_host((size_t) n * 4);
}

void Experts::gpu_many(Lane & w, const Class & c, const u8 * base, int first, int cnt, const float * x, float * y) {
    const ExpertGeom & q = c.geo;
    if (cnt <= few_most) {                             // work on the packed weights directly
        for (int a = 0; a < cnt; a += KIRA_MAXJOB) {
            const int n = vmin(KIRA_MAXJOB, cnt - a);
            Job j[KIRA_MAXJOB];
            int f[KIRA_MAXJOB + 1], row[KIRA_MAXJOB];
            for (int i = 0; i < n; i++) { const int k = first + a + i; j[i] = {base, idx_host[k], w_host[k]}; f[i] = i; row[i] = idx_host[k]; }
            gpu_few(w, c, j, n, f, row, n, x, y, true);
        }
        return;
    }
    if (cnt > MANY) {                             // more than the buffers hold
        gpu_many(w, c, base, first, MANY, x, y);
        gpu_many(w, c, base, first + MANY, cnt - MANY, x, y);
        return;
    }
    const int pf = q.ppf * q.parts, pd = q.ppd * q.parts, n1 = pf * q.nb_in;
    u32 * unp = w.unp, * xp = w.xp, * up = (u32 *) ((u8 *) unp + (size_t) (n1 * 16) * 2304);
    GatherArgs s = {};
    s.x = x; s.out = xp; s.tok = idx_dev + first; s.n_tok = cnt; s.cc = 16 * q.nb_in; s.x_stride = hp.D;
    gpu.gather(s);
    DeqArgs d = {};
    d.w = base; d.out = unp; d.nb = q.nb_in; d.ppp = q.ppf; d.part_bytes = q.part_bytes;
    if (q.ty_gate == q.ty_up) {
        d.one = n1; d.next = q.off_up;
        gpu.run(KN_DEQ, (u32) (2 * n1), 64, d, q.ty_gate, false);
    } else {
        gpu.run(KN_DEQ, (u32) n1, 64, d, q.ty_gate, false);
        d.w = base + q.off_up; d.out = up;
        gpu.run(KN_DEQ, (u32) n1, 64, d, q.ty_up, false);
    }
    GemmArgs a = {};
    a.w = unp; a.w2 = up; a.x = xp; a.y = w.ag; a.y2 = w.au;
    a.panels = pf; a.cc = a.x_cc = 16 * q.nb_in; a.n_tok = cnt; a.rows = a.y_stride = hp.n_ff; a.scale = 1; a.y_slot = 1;
    gpu.gemm(a, n_lanes);
    s = GatherArgs();                             // with the activation
    s.x = w.ag; s.u = w.au; s.out = xp; s.n_tok = cnt; s.cc = 16 * q.nb_ff; s.x_stride = hp.n_ff; s.lim = hp.clamp;
    gpu.gather(s);
    d = DeqArgs();
    d.w = base + q.off_down; d.out = unp; d.nb = q.nb_ff; d.ppp = q.ppd; d.part_bytes = q.part_bytes;
    gpu.run(KN_DEQ, (u32) (pd * q.nb_ff), 64, d, q.ty_down, false);
    a = GemmArgs();
    a.w = unp; a.x = xp; a.y = y; a.tok = idx_dev + first; a.tw = w_dev + first;
    a.panels = pd; a.cc = a.x_cc = 16 * q.nb_ff; a.n_tok = cnt; a.rows = a.y_stride = hp.D; a.scale = 1; a.add = 1;
    gpu.gemm(a, n_lanes);
}

void Experts::part_with_guests() {
    for (const Guest & x : guests) { stage_ev[(size_t) x.slot] = x.ev; stage_busy[(size_t) x.slot] = false; }
    guests.clear();
    to_send.clear();
}
void Experts::ahead(int il, const std::vector<int> & e) {
    part_with_guests();
    guest_il = il;
    if (opt.stream) for (size_t i = e.size(); i--;) to_send.push_back(key(il, e[i]));
    feed();
}
void Experts::feed() {
    if (to_send.empty()) return;
    int open = 0;                                 // so many are on their way; no more than needed, for the routing may show others that are more urgent
    while (open < 3 && open < (int) guests.size() && !gpu.done(guests[guests.size() - 1 - (size_t) open].ev)) open++;
    for (int s; open < 3 && !to_send.empty() && (s = free_stage()) >= 0;) {
        const int k = to_send.back();
        to_send.pop_back();
        const Class & c = cls[(size_t) cls_of[(size_t) guest_il]];
        const Loc & l = loc[(size_t) k];
        if (l.kind != RAM || !c.locked[(size_t) l.slot] || moving(k)) continue;
        u8 * part[KIRA_MAXPART];
        host_parts(c, l.slot, part);
        upload(c, part, stage + (size_t) s * max_bytes);
        stage_busy[(size_t) s] = true;
        guests.push_back({k, s, gpu.mark(Q_UP)});
        open++;
    }
}

void Experts::many(int il, int n, const float * x_dev, float * x_host, Route r, float * y_dev, float * y_host) {
    Class & c = cls[(size_t) cls_of[(size_t) il]];
    KIRA_ASSERT(n <= batch_n);
    if (!fetched.empty() || cold.bad.load()) undo_reads();   // the last call ended with an error
    const int U = hp.n_used, E = hp.n_expert;
    settle();
    prompt_seen = true;
    const float slow = spread(n, kSlow), quick = spread(n, kQuick);
    if (il == 0) now += (u32) n;
    step++;
    std::vector<int> first((size_t) E + 1, 0), cnt((size_t) E, 0);
    for (int i = 0; i < n * U; i++) cnt[(size_t) r.id[i]]++;
    for (int e = 0; e < E; e++) first[(size_t) e + 1] = first[(size_t) e] + cnt[(size_t) e];
    std::vector<int> at(first.begin(), first.end() - 1);
    for (int t = 0; t < n; t++) for (int u = 0; u < U; u++) {
        const int i = at[(size_t) r.id[t * U + u]]++;
        idx_host[i] = t;
        w_host[i] = r.w[t * U + u];
    }
    gpu.bring(idx_dev, idx_host, (size_t) (n * U) * 4);
    gpu.bring(w_dev, w_host, (size_t) (n * U) * 4);
    FillArgs z = {y_dev, (size_t) n * (size_t) hp.D};
    gpu.run(KN_FILL, (u32) ((z.n + 4095) / 4096), 64, z);

    struct Work { int e; const u8 * dev; int slot; u64 ev; };     // slot: in the stage, or -1
    std::vector<Work> coming;                     // on the way to the GPU
    std::deque<Work> ready;                       // arrived
    std::vector<bool> sent((size_t) E, false);
    if (guest_il == il) for (size_t i = 0; i < guests.size();) {
        const Guest x = guests[i];
        const int e = x.k % E;
        if (!cnt[(size_t) e]) { i++; continue; }
        coming.push_back({e, stage + (size_t) x.slot * max_bytes, x.slot, x.ev});
        sent[(size_t) e] = true;
        guests.erase(guests.begin() + (long) i);
    }
    part_with_guests();
    std::vector<int> v, ram, disk;
    for (int e = 0; e < E; e++) if (cnt[(size_t) e]) {
        const int k = key(il, e);
        touch(k, slow * (float) cnt[(size_t) e], quick * (float) cnt[(size_t) e]);
        const Kind kd = loc[(size_t) k].kind;
        if (!sent[(size_t) e]) (kd == VRAM ? v : kd == RAM ? ram : disk).push_back(e);
    }
    st.vram += v.size(); st.ram += ram.size() + coming.size(); st.disk += disk.size(); st.streamed += coming.size();
    // The GPU's queues, the way to the GPU and the cores work side by side.  The GPU computes what has arrived, and in the
    // meantime what lies in VRAM; of the experts in RAM it takes those with the most tokens, the cores those with the fewest.
    auto by_tokens = [&](int a, int b) { return cnt[(size_t) a] > cnt[(size_t) b]; };
    std::sort(v.begin(), v.end(), by_tokens);
    std::sort(ram.begin(), ram.end(), by_tokens);
    auto gpu_s = [&](int e) { const double t = cnt[(size_t) e]; return gpu_f * vmin(45e-6 * t, 550e-6 + 4.3e-6 * t); };      // starting values;
    auto cpu_s = [&](int e) { return cpu_f * 140e-6 * (1 + cnt[(size_t) e]); };                                             // gpu_f and cpu_f adapt them
    std::mutex mx;
    int lo = 0, hi = (int) ram.size();            // what is left of ram
    double cpu_left = 0, gpu_left = 0;            // seconds for that, and for what the GPU has to do anyway
    for (int e : ram) cpu_left += cpu_s(e);
    for (int e : v) gpu_left += gpu_s(e);
    for (const Work & k : coming) gpu_left += gpu_s(k.e);
    // The cores need the inputs of a few tokens only: these rows go to the host, in the order in which the cores will want them.
    std::vector<int> row_of((size_t) n, -1), row((size_t) (n * U)), upto(ram.size());      // row: idx_host in rows; upto: rows that are needed for ram[i] and those behind it
    int n_rows = 0;
    for (size_t i = ram.size(); i--; upto[i] = n_rows) for (int j = first[(size_t) ram[i]]; j < first[(size_t) ram[i] + 1]; j++) {
        int & t = row_of[(size_t) idx_host[j]];
        if (t < 0) { t = n_rows; rows_host[n_rows++] = idx_host[j]; }
        row[(size_t) j] = t;
    }
    constexpr int PIECE = 256;
    std::deque<u64> row_ev;                       // one event for each piece
    gpu.on(Q_SIDE2);
    for (int a = 0; a < n_rows; a += PIECE) {
        gpu.rows(x_host + (size_t) a * (size_t) hp.D, nullptr, x_dev, rows_host + a, vmin(PIECE, n_rows - a), hp.D);
        row_ev.push_back(gpu.mark(Q_SIDE2));
    }
    gpu.on(Q_MAIN);
    std::atomic<int> arrived{0};                  // so many rows
    int seen = 0;                                 // and the cores have taken so many
    std::string err;
    double cpu_time = 0, cpu_plan = 0;
    auto compute = [&] {
        pool.lead(true);
        try {
            double t0 = 0;
            cpu.reserve(n_rows, hp.D);
            for (;;) {
                CpuJob j[8];
                int nj = 0, tk = 0, need = 0;
                {
                    std::lock_guard<std::mutex> l(mx);
                    while (nj < 8 && tk < 48 && hi > lo) {
                        const int e = ram[(size_t) --hi];
                        u8 * part[KIRA_MAXPART];
                        host_parts(c, loc[(size_t) key(il, e)].slot, part);
                        for (int p = 0; p < c.geo.parts; p++) j[nj].part[p] = part[p];
                        j[nj].g = &c.geo; j[nj].n_tok = cnt[(size_t) e]; j[nj].tok = &row[(size_t) first[(size_t) e]]; j[nj].w = w_host + first[(size_t) e];
                        need = upto[(size_t) hi];
                        tk += cnt[(size_t) e];
                        nj++;
                        cpu_left -= cpu_s(e);
                        cpu_plan += cpu_s(e);
                    }
                }
                if (!nj) break;
                while (arrived.load(std::memory_order_acquire) < need) cpu_relax();
                if (t0 == 0) t0 = now_s();
                cpu.set_input(x_host, seen, need);
                cpu.run(j, nj, y_host, seen, need);
                seen = need;
            }
            if (t0 > 0) cpu_time = now_s() - t0;  // the GPU may have taken all of them
        } catch (const std::exception & e) {
            err = e.what();
            std::lock_guard<std::mutex> l(mx);
            lo = hi;                              // nobody will compute the rest, so the loop below must not wait for it
        }
    };

    size_t vi = 0, di = 0;
    std::vector<IoPool::Group> gr((size_t) opt.bounce);
    std::vector<int> what((size_t) opt.bounce, -1);
    std::vector<u64> bev((size_t) opt.bounce, 0);
    const u64 begin = gpu.mark(Q_MAIN);
    for (Lane & w : lane) { w.used = false; w.pending = 0; w.open.clear(); }
    double busy_from = 0, busy_cost = 0, meas_t = 0, meas_cost = 0;       // how fast the GPU is while all lanes have work
    auto start = [&](Lane & w, const Work & k) {
        struct On { Gpu & g; On(Gpu & gp, Queue q) : g(gp) { g.on(q); } ~On() { g.on(Q_MAIN); } } on(gpu, w.q);
        if (!w.used && w.y) {                     // each lane adds up its own experts; the sums come together at the end
            gpu.hold(w.q, begin);
            z.p = w.y;
            gpu.run(KN_FILL, (u32) ((z.n + 4095) / 4096), 64, z);
        }
        w.used = true;
        gpu_many(w, c, k.dev, first[(size_t) k.e], cnt[(size_t) k.e], x_dev, w.y ? w.y : y_dev);
        w.open.push_back({gpu.mark(w.q), gpu_s(k.e)});
        w.pending += gpu_s(k.e);
        if (k.slot >= 0) { stage_ev[(size_t) k.slot] = w.open.back().first; stage_busy[(size_t) k.slot] = false; }
    };
    auto send = [&](int s, u8 * const * part, int e) {            // starts the way to the GPU
        u8 * dev = stage + (size_t) s * max_bytes;
        stage_busy[(size_t) s] = true;
        coming.push_back({e, dev, s, 0});
        upload(c, part, dev);
        st.streamed++;
        return coming.back().ev = gpu.mark(Q_UP);
    };
    auto take = [&](bool locked) {                // the next expert in RAM if it lies in memory of this kind and the GPU has it done before the cores
        std::lock_guard<std::mutex> l(mx);
        if (!opt.stream || lo >= hi) return -1;
        const int e = ram[(size_t) lo];
        if ((c.locked[(size_t) loc[(size_t) key(il, e)].slot] != 0) != locked) return -1;
        const double way = (double) c.geo.bytes() / bw_up * (double) (coming.size() + 1);
        if (vmax(gpu_left, way) + 2 * gpu_s(e) > cpu_left) return -1;
        lo++;
        cpu_left -= cpu_s(e);
        gpu_left += gpu_s(e);
        return e;
    };
    std::thread cores;
    pool.lead(false);                             // that thread leads the CPU workers now, this one feeds the GPU
    try {
        if (hi) cores = std::thread(compute);
        for (;;) {
            bool moved = false, all_busy = true, on_way = false;
            while (!row_ev.empty() && gpu.done(row_ev.front())) { row_ev.pop_front(); arrived.store(row_ev.empty() ? n_rows : arrived.load() + PIECE, std::memory_order_release); }
            for (size_t i = 0; i < coming.size();) {
                if (!gpu.done(coming[i].ev)) { i++; continue; }
                ready.push_back(coming[i]);
                coming.erase(coming.begin() + (long) i);
                moved = true;
            }
            for (int i = 0; i < n_lanes; i++) {   // short queues, so that an expert that arrives does not wait long
                Lane & w = lane[i];
                while (!w.open.empty() && gpu.done(w.open.front().first)) {
                    const double s = w.open.front().second;
                    w.pending -= s; gpu_left -= s; busy_cost += s;
                    w.open.pop_front();
                }
                all_busy &= !w.open.empty();
                while (w.open.size() < 2 || (w.pending < 300e-6 && w.open.size() < 8)) {
                    if (!ready.empty()) { start(w, ready.front()); ready.pop_front(); }
                    else if (vi < v.size()) { const int e = v[vi++]; start(w, {e, loc[(size_t) key(il, e)].dev, -1, 0}); }
                    else break;
                    moved = true;
                }
            }
            const double t = now_s();
            if (!all_busy && busy_from > 0) { meas_t += t - busy_from; meas_cost += busy_cost; }
            if (!all_busy || busy_from == 0) { busy_from = all_busy ? t : 0; busy_cost = 0; }
            for (int b = 0; b < opt.bounce; b++) {
                const size_t B = (size_t) b;
                u8 * part[KIRA_MAXPART], * src[KIRA_MAXPART];
                bounce_parts(c, b, part);
                if (what[B] >= 0 && !gr[B].open.load(std::memory_order_acquire)) {
                    IoPool::check(gr[B]);
                    const int s = free_stage();
                    if (s >= 0) { bev[B] = send(s, part, what[B]); what[B] = -1; moved = true; }
                }
                if (what[B] < 0 && (!bev[B] || gpu.done(bev[B]))) {
                    if (di < disk.size()) {
                        const int e = what[B] = disk[di++];
                        gpu_left += gpu_s(e);
                        read_expert(il, e, part, gr[B], false);
                    } else if ((what[B] = take(false)) >= 0) {    // not page-locked: through the buffer
                        host_parts(c, loc[(size_t) key(il, what[B])].slot, src);
                        host_copy(c, part, src, gr[B], false);
                    }
                    moved |= what[B] >= 0;
                }
                on_way |= what[B] >= 0;
            }
            for (int s; coming.size() < 4 && (s = free_stage()) >= 0;) {
                const int e = take(true);
                if (e < 0) break;
                u8 * part[KIRA_MAXPART];
                host_parts(c, loc[(size_t) key(il, e)].slot, part);
                send(s, part, e);
                moved = true;
            }
            bool rest;
            { std::lock_guard<std::mutex> l(mx); rest = opt.stream && lo < hi; }
            if (!rest && !on_way && di == disk.size() && vi == v.size() && coming.empty() && ready.empty() && row_ev.empty()) break;
            if (!moved && row_ev.empty()) { timespec q = {0, 30000}; nanosleep(&q, nullptr); }
        }
    } catch (...) {
        { std::lock_guard<std::mutex> l(mx); lo = hi; }
        arrived = n_rows;                         // nobody shall wait for them any more
        if (cores.joinable()) cores.join();
        for (auto & q : gr) while (q.open.load()) cpu_relax();
        for (const Work & k : coming) { stage_ev[(size_t) k.slot] = k.ev; stage_busy[(size_t) k.slot] = false; }
        for (const Work & k : ready) stage_busy[(size_t) k.slot] = false;
        pool.lead(true);
        throw;
    }
    const double t0 = now_s();
    if (cores.joinable()) cores.join();
    pool.lead(true);
    if (!err.empty()) KIRA_FAIL("%s", err.c_str());
    // what the next layers can expect
    if (meas_t > 3e-3 && meas_cost > 0) gpu_f *= 0.8 + 0.2 * vmin(5.0, vmax(0.2, meas_t / meas_cost));
    if (cpu_plan > 3e-3) cpu_f *= 0.8 + 0.2 * vmin(5.0, vmax(0.2, cpu_time / cpu_plan));
    AddArgs sum = {y_dev, nullptr, nullptr, z.n};
    for (Lane & w : lane) if (w.y && w.used) { gpu.hold(Q_MAIN, gpu.mark(w.q)); (sum.a ? sum.b : sum.a) = w.y; }
    if (sum.a) gpu.run(KN_ADD, (u32) ((sum.n + 4095) / 4096), 64, sum);
    if (seen) gpu.rows(y_dev, rows_host, y_host, nullptr, seen, hp.D, true);       // straight from host memory, which the cores write again only after the next routing
    st.t_gpu_wait += now_s() - t0;
    st.t_cpu += cpu_time;
}

std::string Experts::summary() const {
    const double t = (double) (st.vram + st.ram + st.disk);
    return t > 0 ? strf("experts from VRAM %.1f%%, RAM %.1f%%, disk %.2f%%; %llu streamed, %llu swaps", 100 * (double) st.vram / t, 100 * (double) st.ram / t,
                        100 * (double) st.disk / t, (unsigned long long) st.streamed, (unsigned long long) st.swaps) : std::string("no experts yet");
}
