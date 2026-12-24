// SPDX-License-Identifier: Apache-2.0
// Threads for blocking file reads.
#pragma once
#include "common.h"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

class IoPool {
public:
    struct Group {                                // counts the open jobs that belong together
        std::atomic<int> open{0};
        std::atomic<bool> bad{false};
        std::string error;
    };
    // n threads, or fewer where a user, a service or a container may not have so many.  Some places stay free then: loading, the cores
    // of a prompt and the connections of the server need threads later on.
    explicit IoPool(int n) {
        constexpr int OTHERS = 16;
        std::atomic<bool> go{false};
        std::vector<std::thread> place;           // these keep the places until the readers are there
        place.reserve((size_t) OTHERS);
        th.reserve((size_t) n);
        try {
            for (int i = 0; i < OTHERS; i++) place.emplace_back([&go] { while (!go) { timespec t = {0, 50000}; nanosleep(&t, nullptr); } });
            for (int i = 0; i < n; i++) th.emplace_back([this] { work(); });
        } catch (const std::system_error &) {}
        go = true;
        for (auto & t : place) t.join();
        if (th.empty()) th.emplace_back([this] { work(); });
    }
    ~IoPool() {
        { std::lock_guard<std::mutex> l(m); stop = true; }
        cv.notify_all();
        for (auto & t : th) t.join();
    }
    void add(Group & g, std::function<void()> f, bool urgent = false) {
        g.open.fetch_add(1);
        { std::lock_guard<std::mutex> l(m); if (urgent) q.emplace_front(&g, std::move(f)); else q.emplace_back(&g, std::move(f)); }
        cv.notify_one();
    }
    static void check(Group & g) { if (g.bad.load()) KIRA_FAIL("%s", g.error.c_str()); }
    static void drain(Group & g) {                // waits and leaves errors to the caller
        for (int k = 0; g.open.load(std::memory_order_acquire); k++) {
            if (k < 2000) cpu_relax();
            else { timespec t = {0, 20000}; nanosleep(&t, nullptr); }
        }
    }
    static void wait(Group & g) { drain(g); check(g); }
    int size() const { return (int) th.size(); }
private:
    void work() {
        for (;;) {
            std::pair<Group *, std::function<void()>> j;
            {
                std::unique_lock<std::mutex> l(m);
                cv.wait(l, [this] { return stop || !q.empty(); });
                if (q.empty()) return;
                j = std::move(q.front());
                q.pop_front();
            }
            try { j.second(); } catch (const std::exception & e) {
                std::lock_guard<std::mutex> l(m);
                if (!j.first->bad) { j.first->error = e.what(); j.first->bad = true; }
            }
            j.second = nullptr;
            j.first->open.fetch_sub(1, std::memory_order_release);
        }
    }
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::pair<Group *, std::function<void()>>> q;
    std::vector<std::thread> th;
    bool stop = false;
};
