// SPDX-License-Identifier: Apache-2.0
#include "writer.h"

int Guesser::look(u64 key, const std::unordered_map<u64, int> & m, int least) {
    const auto f = m.find(key);
    if (f == m.end()) return 0;
    const int p = f->second, n = (int) text.size();
    int l = 0;
    while (l < 32 && l < p && text[(size_t) (p - 1 - l)] == text[(size_t) (n - 1 - l)]) l++;
    if (l < least) return 0;                      // another text with the same key
    at = p;
    return l;
}
void Guesser::add(int id) {
    const int n = (int) text.size();
    if (at >= 0) {
        const bool ok = text[(size_t) at] == id;
        double & o = odds_[kind(len)];
        if (score) o += ((ok ? 1 : 0) - o) * 0.06;
        if (ok) { at++; len++; } else at = -1;
    }
    text.push_back(id);
    if (n < 1) return;
    auto t = [&](int back) { return (u64) (u32) text[(size_t) (n - back)]; };
    const u64 k2 = t(1) << 32 | t(0), k4 = n < 3 ? 0 : k2 * 0x9e3779b97f4a7c15ull ^ (t(3) << 32 | t(2)) * 0xc2b2ae3d27d4eb4full;
    if (at < 0) {
        len = n < 3 ? 0 : look(k4, four, 4);
        if (!len) len = look(k2, two, 2);
    }
    two[k2] = n + 1;
    if (n >= 3) four[k4] = n + 1;
}
int Guesser::guess(int * out, double * odds) const {
    if (at < 0) return 0;
    int k = 0;
    for (; k < MOST && at + k < (int) text.size() && text[(size_t) (at + k)] >= 0; k++) { out[k] = text[(size_t) (at + k)]; odds[k] = odds_[kind(len + k)]; }
    return k;
}

Writer::Writer(Engine & en, const SampleOptions & o, const std::vector<int> & prompt, const float * logits, bool guess)
    : e(en), s(o, en.hp().n_vocab), on(guess), z(logits) {
    if (!on) return;
    g.taught(false);
    for (int id : prompt) g.add(id);
    g.taught(true);
}
Writer::~Writer() { try { finish(); } catch (const std::exception &) {} }
int Writer::pick() {
    const int id = s.pick(z, made);
    made.push_back(id);
    return id;
}
void Writer::finish() {
    const int left = n - i;
    n = i = 0;
    if (left) { wrong += (u64) left; e.drop(left); }
}
void Writer::go_on() {
    const int id = made.back();
    const size_t V = (size_t) e.hp().n_vocab;
    if (on) g.add(id);
    if (i < n && ahead[i] == id) { i++; right++; z += V; return; }
    finish();
    int k = 0;
    if (on) {
        double odds[Guesser::MOST], all = 1, sum = 1, best = 1;
        const int most = vmin(g.guess(ahead, odds), e.ctx() - e.n_past() - 1);
        for (int j = 0; j < most; j++) {          // tokens per time, compared with a pass without guesses
            sum += all *= odds[j];
            if (sum / cost[j + 1] > best * 1.03) { best = sum / cost[j + 1]; k = j + 1; }
        }
    }
    int in[Guesser::MOST + 1] = {id};
    std::copy(ahead, ahead + k, in + 1);
    const double t0 = now_s();
    z = e.eval(in, k + 1, k > 0);
    double & t = sec[k];
    const double d = now_s() - t0;
    t = t > 0 ? t + (vmin(d, 3 * t) - t) * 0.05 : d;           // a pass that waited for the disk does not count in full
    if (k && sec[0] > 0) cost[k] += (vmin(4.0, vmax(1.1, t / sec[0])) - cost[k]) * 0.1;
    n = k;
    i = 0;
    passes++;
}
