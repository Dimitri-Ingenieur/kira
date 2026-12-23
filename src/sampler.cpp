// SPDX-License-Identifier: Apache-2.0
#include "sampler.h"
#include <algorithm>
#include <cmath>

Sampler::Sampler(const SampleOptions & s, int nv) : o(s), n(nv), rng(s.seed ? s.seed : ((u64) std::random_device{}() << 32) ^ std::random_device{}()) {}

int Sampler::pick(const float * z, const std::vector<int> & made) {
    if (o.presence != 0 || o.frequency != 0 || o.repeat != 1 || !o.bias.empty()) {
        l.assign(z, z + n);
        const size_t from = made.size() > (size_t) o.repeat_last ? made.size() - (size_t) o.repeat_last : 0;
        cnt.assign((size_t) n, 0);
        for (size_t i = from; i < made.size(); i++) {
            const size_t t = (size_t) made[i];
            if (!cnt[t]++) {
                l[t] -= o.presence;
                if (o.repeat != 1) l[t] = l[t] > 0 ? l[t] / o.repeat : l[t] * o.repeat;
            }
            l[t] -= o.frequency;
        }
        for (auto & b : o.bias) if (b.first >= 0 && b.first < n) l[(size_t) b.first] += b.second;
        z = l.data();
    }
    float top = -INFINITY;
    int best = 0;
    for (int i = 0; i < n; i += 64) {             // the largest value, a few cache lines at a time
        float m = -INFINITY;
        const int e = vmin(n, i + 64);
        for (int k = i; k < e; k++) m = z[k] > m ? z[k] : m;
        if (m > top) { top = m; for (best = i; z[best] != m; best++) {} }
    }
    KIRA_CHECK(std::isfinite(top), "the model returned no usable numbers (NaN or infinity)");
    if (o.temp <= 0 || o.top_k == 1) return best;
    // everything below exp(-30) of the best has no weight; min_p raises that bound
    const float floor_ = top - o.temp * (o.min_p > 0 ? vmin(30.f, -logf(o.min_p)) : 30.f);
    c.clear();
    for (int i = 0; i < n; i++) if (z[i] >= floor_) c.emplace_back(z[i], i);
    const bool order = o.top_p < 1 || (o.top_k > 0 && (size_t) o.top_k < c.size());
    if (order) {
        std::sort(c.begin(), c.end(), [](const std::pair<float, int> & a, const std::pair<float, int> & b) { return a.first > b.first; });
        if (o.top_k > 0 && (size_t) o.top_k < c.size()) c.resize((size_t) o.top_k);
    }
    double sum = 0;
    for (auto & p : c) { p.first = expf((p.first - top) / o.temp); sum += (double) p.first; }
    if (o.top_p < 1) {
        double s = 0;
        size_t k = 0;
        while (k < c.size() && s < (double) o.top_p * sum) s += (double) c[k++].first;
        c.resize(vmax<size_t>(1, k));
        sum = s;
    }
    double r = std::uniform_real_distribution<double>(0, sum)(rng);
    for (auto & p : c) { r -= (double) p.first; if (r <= 0) return p.second; }
    return c.back().second;
}
