// SPDX-License-Identifier: Apache-2.0
// The routed experts: where each one lives (VRAM, RAM, disk), how they move, and how a layer's experts are computed.
//
// Every expert is in exactly one place, so VRAM and RAM add up.  Experts in VRAM are computed there, experts in RAM on
// the CPU cores (or streamed to the GPU when many tokens need them), experts on disk are read when they are needed and
// then take the place of the least valued expert in RAM.  Swaps in the background keep the most valued ones in VRAM.
#pragma once
#include "cpu_moe.h"
#include "gguf.h"
#include "gpu.h"
#include "iopool.h"
#include "model.h"
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <vector>

struct StoreOptions {
    double vram_gb = -1, ram_gb = -1;             // -1 = what is free
    double vram_keep_gb = 0.7, ram_keep_gb = 8;   // left alone when the sizes are automatic
    std::string usage_file;
    int stage = 0;                                // VRAM slots for experts on their way; 0 = as many as go well with the memory
    int bounce = 8;                               // host slots for experts read from disk
    bool swap = true, stream = true;
    int exact = 0;                                // see EngineOptions
};
struct Route { const int * id; const float * w; };          // [n][n_used]

struct StoreStats {
    u64 vram = 0, ram = 0, disk = 0, streamed = 0, swaps = 0;         // expert evaluations by place
    double t_cpu = 0, t_disk = 0, t_gpu_wait = 0;
};

class Experts {
public:
    Experts(Gguf & g, const HParams & hp, Gpu & gpu, Pool & pool, IoPool & io, const StoreOptions & o);
    ~Experts();
    void load(bool verbose);
    // Computes the experts of layer il for n tokens.  x: normed inputs on the GPU and on the host, rows of D floats.
    // Results: sum over the GPU experts in y_dev (returns true if there were any), over the CPU experts in y_host (cpu).
    // Up to 4 tokens; the GPU work is queued, the CPU work is finished on return.
    bool few(int il, int n, const float * x_dev, const float * x_host, Route r, float * y_dev, float * y_host, bool & cpu);
    // The same for many tokens; all results are added up in y_dev.  x_host and y_host: room for the rows that the cores work on.
    void many(int il, int n, const float * x_dev, float * x_host, Route r, float * y_dev, float * y_host);
    // While the GPU computes the attention of a prompt, the RAM and the way to the GPU have nothing to do.  So experts that layer il
    // will probably need go ahead then, the most wanted first; feed() keeps the way busy with them.
    void ahead(int il, const std::vector<int> & e);
    void feed();
    void settle();                                // finishes the running swaps
    void save_usage() const;
    void reserve_batch(int n);                    // buffers for many()
    size_t vram_bytes() const { return vram_used; }
    size_t ram_bytes() const { return ram_used; }
    std::string summary() const;
    StoreStats st;
    int n_lanes = KIRA_LANES;                       // how many experts of a prompt the GPU computes at the same time
    int few_most;                                 // up to so many tokens an expert is faster without unpacking it (measured)
    // for comparisons: the raw matrices of one expert
    void read_raw(int il, int e, std::vector<float> & gate, std::vector<float> & up, std::vector<float> & down);
private:
    enum Kind : u8 { DISK, RAM, VRAM, LOADING };
    struct Loc { Kind kind = DISK; int slot = -1; const u8 * dev = nullptr; };       // dev: address in VRAM (slot or stage)
    struct Class {
        ExpertGeom geo;
        std::vector<int> layers;
        int n_vram = 0, n_ram = 0;
        u8 * dev = nullptr;                       // [in_vram.size()][bytes]
        u8 * host[KIRA_MAXPART] = {};               // [n_ram][part stride], one region per part
        size_t stride = 0;                        // part stride in RAM
        std::vector<int> in_ram, in_vram;         // slot -> expert key, -1 = none
        std::deque<std::pair<int, u64>> spare;    // free slots in VRAM and the events behind the last kernels that read them
        std::vector<u8> locked;                   // [n_ram] the slot is page-locked, the GPU can read it directly
        int worst = -1;                           // least valued expert in VRAM (key), looked up now and then
        float worst_v = 0;                        // its value then
        u32 worst_at = 0;
        double cpu_s = 0;                         // measured seconds per expert and token on the CPU
    };
    struct Use { float slow = 0, quick = 0; u32 at = 0; };      // uses, which fade with the tokens since then

    int key(int il, int e) const { return il * hp.n_expert + e; }
    float value(int k) const;                     // how much an expert will probably be needed
    void touch(int k, float slow, float quick);
    void read_expert(int il, int e, u8 * const * part, IoPool::Group & g, bool urgent);
    void read_piece(int il, int e, int m, int p0, int p1, u8 * const * part) const;
    void host_parts(const Class & c, int slot, u8 ** part) const { for (int p = 0; p < c.geo.parts; p++) part[p] = c.host[p] + (size_t) slot * c.stride; }
    void bounce_parts(const Class & c, int b, u8 ** part) const { for (int p = 0; p < c.geo.parts; p++) part[p] = bounce + (size_t) b * max_bytes + (size_t) p * c.geo.part_bytes; }
    int victim(Class & c, u64 step);              // RAM slot of the least used expert that this step does not need
    void fetch(int il, int e, u64 step);          // disk -> RAM slot, asynchronous
    void undo_reads();                            // after an error
    void upload(const Class & c, u8 * const * part, u8 * dev);
    std::string lock_ram(const std::vector<std::atomic<int>> & there, const std::atomic<bool> & stop);
    void host_copy(const Class & c, u8 * const * dst, u8 * const * src, IoPool::Group & g, bool urgent);     // by the I/O threads
    // a: expert on its way into a spare slot in VRAM, b: the one that then takes its place in RAM and leaves a spare slot
    enum Phase { IDLE, A_BUF, A_UP, B_DOWN, B_BUF };
    struct Swap { Phase phase = IDLE; int a = -1, b = -1, slot = -1, ram_slot = -1; u8 * dev = nullptr; bool locked = true; u64 ev = 0; IoPool::Group io; };
    static constexpr int SWAPS = 4, SPARE = 2;    // spare slots of a class: one can be on its way while the kernels finish with the other
    bool moving(int k) const { for (const Swap & s : sw) if (s.phase != IDLE && (s.a == k || s.b == k)) return true; return false; }
    int worst(Class & c);
    bool worth(int a);                            // should a swap bring it into VRAM?
    Swap * begin_swap(int a);                     // nullptr: not now
    void go_on();
    void want(std::vector<int> v);                // these are the next that may be worth a swap
    void swap_some(int most);                     // starts swaps until so many are under way
    // Prompts keep several queues of the GPU busy, each with one expert at a time: one alone leaves many cores idle.
    struct Lane {
        Queue q = Q_MAIN;
        float * act = nullptr, * act2 = nullptr;  // [KIRA_MAXJOB][n_ff]
        u32 * unp = nullptr;                      // unpacked weights of the expert at work
        u32 * xp = nullptr;                       // its inputs, see KN_GATHER
        float * ag = nullptr, * au = nullptr;
        float * y = nullptr;                      // sum of its experts; the first lane uses the caller's buffer
        bool used = false;                        // in the present layer
        std::deque<std::pair<u64, double>> open;  // events behind its experts and the seconds these take
        double pending = 0;
    };
    void gpu_few(Lane & w, const Class & c, const Job * jobs, int nj, const int * first, const int * row, int nt, const float * x, float * y, bool add);
    void gpu_many(Lane & w, const Class & c, const u8 * base, int first, int cnt, const float * x, float * y);
    int free_stage();
    struct Guest { int k, slot; u64 ev; };        // an expert that was sent ahead, its place in the stage, event behind the copy
    void part_with_guests();                      // those that nobody needs

    Gguf & g;
    const HParams & hp;
    Gpu & gpu;
    Pool & pool;
    IoPool & io;
    StoreOptions opt;
    CpuMoe cpu;
    std::vector<Class> cls;
    std::vector<int> cls_of;                      // [layer]
    std::vector<Loc> loc;                         // [key]
    std::vector<Use> use;                         // [key]
    std::vector<u64> pinned_step;                 // [key] step that needs the expert now
    u32 now = 0;                                  // tokens seen
    u64 step = 0;
    size_t max_bytes = 0, vram_used = 0, ram_used = 0;
    std::vector<std::pair<void *, size_t>> pins;
    u8 * stage = nullptr;                         // [opt.stage][max_bytes]
    std::vector<u64> stage_ev;                    // main-queue event after the last use of a stage slot
    std::vector<bool> stage_busy;
    u8 * bounce = nullptr;                        // [opt.bounce + SWAPS][max_bytes], page-locked; the last ones belong to the swaps
    Lane lane[KIRA_LANES];
    // many()
    int batch_n = 0;
    static constexpr int MANY = 1024;             // tokens per round
    int * idx_host = nullptr, * idx_dev = nullptr;
    float * w_host = nullptr, * w_dev = nullptr;
    int * rows_host = nullptr;                    // [batch_n] the tokens of the rows in x_host and y_host
    int guest_il = -1;                            // layer of the guests
    std::vector<int> to_send;                     // keys of further ones, the next at the end
    std::vector<Guest> guests;
    IoPool::Group cold;
    std::vector<int> fetched;                     // experts (keys) whose RAM slots are being filled
    double bw_up = 11e9;                          // bytes per second from the RAM store to the GPU, load() measures it
    double gpu_f = 1, cpu_f = 1;                  // how long experts take here, compared with the formulas in many()
    Swap sw[SWAPS];
    std::vector<int> wish;                        // experts that were computed from RAM and may be worth a swap, the next at the end
    bool prompt_seen = false;
};
