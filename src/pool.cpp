// SPDX-License-Identifier: Apache-2.0
#include "pool.h"
#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <linux/fs.h>
#include <linux/futex.h>
#include <linux/io_uring.h>
#include <sched.h>
#include <set>
#include <spawn.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>

static std::string slurp(const std::string & p) {
    FILE * f = fopen(p.c_str(), "r");
    if (!f) return "";
    char b[4096];
    size_t r = fread(b, 1, sizeof b - 1, f);
    fclose(f);
    b[r] = 0;
    return b;
}
static std::vector<int> parse_list(const std::string & s) {   // "0-5,12-17"
    std::vector<int> v;
    const char * p = s.c_str();
    while (*p) {
        char * e;
        long a = strtol(p, &e, 10), b = a;
        if (e == p) break;
        if (*e == '-') { p = e + 1; b = strtol(p, &e, 10); }
        for (long i = a; i <= b; i++) v.push_back((int) i);
        p = *e == ',' ? e + 1 : e;
        if (*p == '\n') break;
    }
    return v;
}

Topo Topo::detect() {
    cpu_set_t set;
    CPU_ZERO(&set);
    sched_getaffinity(0, sizeof set, &set);
    Topo t;
    std::set<int> seen;
    auto take = [&](const std::vector<int> & list) {
        std::vector<int> cores;
        for (int c : list) {
            if (c >= CPU_SETSIZE || !CPU_ISSET(c, &set) || seen.count(c)) continue;
            for (int s : parse_list(slurp(strf("/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c)))) seen.insert(s);
            seen.insert(c);
            cores.push_back(c);
        }
        if (!cores.empty()) t.cpus.push_back(cores);
    };
    for (int nd = 0; nd < 64; nd++) {
        const std::string l = slurp(strf("/sys/devices/system/node/node%d/cpulist", nd));
        if (!l.empty()) take(parse_list(l));
    }
    if (t.cpus.empty()) {
        std::vector<int> all;
        for (int c = 0; c < CPU_SETSIZE; c++) if (CPU_ISSET(c, &set)) all.push_back(c);
        take(all);
    }
    KIRA_CHECK(!t.cpus.empty(), "no usable CPU found");
    return t;
}

static cpu_set_t all_cpus = [] { cpu_set_t s; CPU_ZERO(&s); sched_getaffinity(0, sizeof s, &s); return s; }();
void unpin_thread() { sched_setaffinity(0, sizeof all_cpus, &all_cpus); }
void Pool::lead(bool on) const {
    if (cpu.empty()) return;
    if (on) pin_to_cpu(cpu[0]); else unpin_thread();
}
void pin_to_cpu(int c) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(c, &s);
    sched_setaffinity(0, sizeof s, &s);
}

Pool::Pool(const Topo & topo, int want, bool pin) : spin_ns(env_int("KIRA_SPIN_US", 3000) * 1000) {
    // deal the threads out to the nodes in turn, so that a smaller number stays balanced
    size_t total = 0;
    for (auto & c : topo.cpus) total += c.size();
    n = want > 0 ? want : (int) total;
    std::vector<std::vector<int>> per(topo.cpus.size());
    for (size_t i = 0, k = 0; (int) i < n; k++) {
        const size_t nd = k % topo.cpus.size(), c = per[nd].size();
        if (c >= topo.cpus[nd].size() && (int) i < (int) vmin<size_t>(total, (size_t) n)) {
            bool room = false;
            for (size_t j = 0; j < per.size(); j++) room |= per[j].size() < topo.cpus[j].size();
            if (room) continue;
        }
        per[nd].push_back(topo.cpus[nd][c % topo.cpus[nd].size()]);
        i++;
    }
    used_nodes = 0;
    for (size_t nd = 0; nd < per.size(); nd++) {
        if (!per[nd].empty()) used_nodes++;
        for (int c : per[nd]) { nodes.push_back((int) nd); cpu.push_back(c); }
    }
    if (!pin || (size_t) n > total) cpu.clear();
    if (!cpu.empty()) pin_to_cpu(cpu[0]);
    for (int i = 1; i < n; i++) threads.emplace_back(&Pool::worker, this, i);
}
Pool::~Pool() {
    stop = true;
    gen.fetch_add(1);
    syscall(SYS_futex, (u32 *) &gen, FUTEX_WAKE_PRIVATE, 1 << 30, nullptr, nullptr, 0);
    for (auto & t : threads) t.join();
    if (!cpu.empty()) unpin_thread();             // or the next pool of this process would find a single core
}
void Pool::worker(int tid) {
    if (!cpu.empty()) pin_to_cpu(cpu[(size_t) tid]);
    u32 seen = 0;
    for (;;) {
        timespec t0;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int k = 0; gen.load(std::memory_order_acquire) == seen; k++) {
            cpu_relax();
            if ((k & 255) == 255) {
                timespec t;
                clock_gettime(CLOCK_MONOTONIC, &t);
                if ((t.tv_sec - t0.tv_sec) * 1000000000ll + (t.tv_nsec - t0.tv_nsec) > spin_ns) {
                    sleepers.fetch_add(1);
                    while (gen.load() == seen) syscall(SYS_futex, (u32 *) &gen, FUTEX_WAIT_PRIVATE, seen, nullptr, nullptr, 0);
                    sleepers.fetch_sub(1);
                    break;
                }
            }
        }
        seen++;
        if (stop) return;
        fn(arg, tid);
        left.fetch_sub(1, std::memory_order_release);
    }
}
void Pool::run(Fn f, void * a) {
    if (n == 1) { f(a, 0); return; }
    fn = f;
    arg = a;
    left.store(n - 1, std::memory_order_relaxed);
    gen.fetch_add(1);
    if (sleepers.load()) syscall(SYS_futex, (u32 *) &gen, FUTEX_WAKE_PRIVATE, 1 << 30, nullptr, nullptr, 0);
    f(a, 0);
    while (left.load(std::memory_order_acquire)) cpu_relax();
}

size_t huge_page() {
    static const size_t n = strtoull(slurp("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size").c_str(), nullptr, 10);
    return n ? n : (size_t) 2 << 20;
}
void * numa_alloc(size_t bytes, int node) {
    bytes = round_up(bytes, 2u << 20);
    const size_t H = bytes < huge_page() ? (size_t) 2 << 20 : huge_page();
    u8 * raw = (u8 *) mmap(nullptr, bytes + H, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (raw == MAP_FAILED) return nullptr;
    u8 * p = (u8 *) round_up((size_t) raw, H);
    if (p > raw) munmap(raw, (size_t) (p - raw));
    if (raw + H > p) munmap(p + bytes, (size_t) (raw + H - p));
    madvise(p, bytes, MADV_HUGEPAGE);
    if (node >= 0) {
        unsigned long mask = 1ul << node;
        syscall(SYS_mbind, p, bytes, 1 /* MPOL_PREFERRED */, &mask, 64ul, 0u);   // preferred: spill over instead of failing
    }
    return p;
}
void numa_release(void * p, size_t bytes) { if (p) munmap(p, round_up(bytes, 2u << 20)); }
void HugePages::take(void * p, size_t bytes, int node, bool hurry) {
    const size_t H = huge_page(), page = (size_t) sysconf(_SC_PAGESIZE);
    const double end = now_s() + (double) bytes / (hurry ? 2.5e9 : 2.5e8);       // usual are 10 GB/s, with small pages 4
    size_t o = 0;
    if (hurry && wait) wait--;
    else {
        for (; o < bytes && now_s() < end; o += H) {
            u8 * q = (u8 *) p + o, last = 0;
            *(volatile u8 *) q = 0;
            int at = node;
            if (node >= 0) syscall(SYS_get_mempolicy, &at, nullptr, 0ul, q, 3ul /* MPOL_F_NODE | MPOL_F_ADDR */);
            if (at != node) { madvise(q, vmin(H, bytes - o), MADV_DONTNEED); break; }    // small ones of the own node are better
            if (mincore(q + H - page, page, &last) || !(last & 1)) small += vmin(H, bytes - o);
        }
        skip = o < bytes ? vmin(2 * skip + 1, 1023) : 0;
        wait = skip;
    }
    if (o >= bytes) return;
    madvise((u8 *) p + o, bytes - o, MADV_NOHUGEPAGE);
    small += bytes - o;
}
void make_room(size_t bytes) {
    void * const m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) return;
    madvise(m, bytes, MADV_NOHUGEPAGE);
    std::atomic<size_t> next{0};
    auto touch = [&] {
        const size_t page = (size_t) sysconf(_SC_PAGESIZE), piece = (size_t) 16 << 20;
        for (size_t o; (o = next.fetch_add(piece)) < bytes;) for (size_t i = o; i < vmin(o + piece, bytes); i += page) ((volatile u8 *) m)[i] = 0;
    };
    std::vector<std::thread> t;
    t.reserve(7);
    try { while (t.size() < 7) t.emplace_back(touch); } catch (const std::system_error &) {}      // fewer do it, too
    touch();
    for (auto & x : t) x.join();
    munmap(m, bytes);
}

size_t huge_bytes(const void * p, size_t bytes) {
#ifdef PAGEMAP_SCAN
    const int fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return bytes;
    std::vector<page_region> v(1024);
    pm_scan_arg a = {};
    a.size = sizeof a;
    a.start = (u64) p; a.end = (u64) p + bytes;
    a.vec = (u64) v.data(); a.vec_len = v.size();
    a.category_mask = a.return_mask = PAGE_IS_HUGE;
    size_t sum = 0;
    while (a.start < a.end) {
        const long r = ioctl(fd, PAGEMAP_SCAN, &a);
        if (r < 0) { sum = bytes; break; }                       // Linux before 6.7
        for (long i = 0; i < r; i++) sum += (size_t) (v[(size_t) i].end - v[(size_t) i].start);
        if (a.walk_end <= a.start) break;
        a.start = a.walk_end;
    }
    close(fd);
    return sum;
#else
    (void) p;
    return bytes;
#endif
}

static bool no_swap() {
    const std::string swaps = slurp("/proc/swaps"), s = slurp("/proc/self/cgroup");
    if (std::count(swaps.begin(), swaps.end(), '\n') < 2) return true;                 // there is none
    const size_t i = s.find("0::");
    return i != std::string::npos && slurp("/sys/fs/cgroup" + s.substr(i + 3, s.find('\n', i) - i - 3) + "/memory.swap.max") == "0\n";
}
bool keep_in_place() {
    (void) syscall(SYS_set_mempolicy, 4 /* MPOL_LOCAL: as without a policy, but looked after by nobody */, nullptr, 0);
    if (no_swap()) return true;
    const std::string pid = std::to_string(getpid()), name = "kira-" + pid + ".scope";
    const char * arg[] = {"busctl", "--user", "--timeout=5", "call", "org.freedesktop.systemd1", "/org/freedesktop/systemd1", "org.freedesktop.systemd1.Manager",
                          "StartTransientUnit", "ssa(sv)a(sa(sv))", name.c_str(), "fail", "2", "PIDs", "au", "1", pid.c_str(), "MemorySwapMax", "t", "0", "0", nullptr};
    posix_spawn_file_actions_t quiet;
    posix_spawn_file_actions_init(&quiet);
    for (int fd : {0, 1, 2}) posix_spawn_file_actions_addopen(&quiet, fd, "/dev/null", O_RDWR, 0);
    pid_t child = 0;
    int status = -1;
    const bool started = posix_spawnp(&child, arg[0], &quiet, nullptr, const_cast<char * const *>(arg), environ) == 0;
    posix_spawn_file_actions_destroy(&quiet);
    if (!started) return false;
    while (waitpid(child, &status, 0) < 0 && errno == EINTR) {}
    for (int i = 0; status == 0 && i < 200 && !no_swap(); i++) { timespec t = {0, 10000000}; nanosleep(&t, nullptr); }     // systemd answers before it is done
    return no_swap();
}
// Buffers registered with an io_uring are pinned for good; other ways (mlock, the driver's own registration) let them move.
size_t hold_pages(const std::vector<std::pair<void *, size_t>> & areas) {
    std::vector<iovec> v;
    for (auto & a : areas) for (size_t o = 0; o < a.second && v.size() < 16000; o += (size_t) 1 << 30) v.push_back({(u8 *) a.first + o, vmin(a.second - o, (size_t) 1 << 30)});
    if (v.empty()) return 0;
    io_uring_params p = {};
    const int fd = (int) syscall(SYS_io_uring_setup, 1, &p);                             // stays open
    if (fd < 0) return 0;
    (void) fcntl(fd, F_SETFD, FD_CLOEXEC);
    size_t held = 0;
    if (syscall(SYS_io_uring_register, fd, IORING_REGISTER_BUFFERS, v.data(), (unsigned) v.size()) == 0) { for (auto & x : v) held += x.iov_len; return held; }
    close(fd);                                                                           // one bad area or the limit for locked memory spoils them all
    if (v.size() == 1) return 0;
    std::vector<std::pair<void *, size_t>> h[2];
    for (size_t i = 0; i < v.size(); i++) h[i >= v.size() / 2].push_back({v[i].iov_base, v[i].iov_len});
    return hold_pages(h[0]) + hold_pages(h[1]);
}
std::vector<std::pair<void *, size_t>> gpu_areas(size_t most) {      // the driver keeps such areas out of child processes ("dc")
    std::vector<std::pair<void *, size_t>> v;
    FILE * f = fopen("/proc/self/smaps", "r");
    if (!f) return v;
    char l[512];
    unsigned long long a = 0, b = 0, ino = 1, x, y, i;
    size_t rss = 0;
    while (fgets(l, sizeof l, f)) {
        char mode[8];
        if (sscanf(l, "%llx-%llx %7s %*s %*s %llu", &x, &y, mode, &i) == 4) { a = x; b = y; ino = mode[0] == 'r' && mode[1] == 'w' ? i : 1; rss = 0; }
        else if (!strncmp(l, "Rss:", 4)) rss = (size_t) atoll(l + 4) << 10;
        else if (!strncmp(l, "VmFlags:", 8) && !ino && rss && b - a <= most && strstr(l, " dc") && !strstr(l, " pf") && !strstr(l, " io")) v.push_back({(void *) a, (size_t) (b - a)});
    }
    fclose(f);
    return v;
}

static u64 meminfo(const char * key) {
    const std::string s = slurp("/proc/meminfo");
    const size_t i = s.find(key);
    return i == std::string::npos ? 0 : strtoull(s.c_str() + i + strlen(key), nullptr, 10) * 1024;
}
u64 mem_free() { return meminfo("MemFree:"); }
u64 mem_available() {
    u64 av = meminfo("MemAvailable:");
    const std::string mx = slurp("/sys/fs/cgroup/memory.max"), cur = slurp("/sys/fs/cgroup/memory.current");
    if (!mx.empty() && mx[0] != 'm' && !cur.empty()) {
        const u64 m = strtoull(mx.c_str(), nullptr, 10), c = strtoull(cur.c_str(), nullptr, 10);
        av = vmin(av, m > c ? m - c : 0);
    }
    return av;
}
