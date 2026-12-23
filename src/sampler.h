// SPDX-License-Identifier: Apache-2.0
// Picks the next token from the logits.
#pragma once
#include "common.h"
#include <random>
#include <utility>
#include <vector>

struct SampleOptions {
    float temp = 1, top_p = 1, min_p = 0;
    int top_k = 0;                                // 0 = off
    float presence = 0, frequency = 0, repeat = 1;
    int repeat_last = 256;                        // how many generated tokens the penalties look at
    u64 seed = 0;                                 // 0 = random
    std::vector<std::pair<int, float>> bias;
};
class Sampler {
public:
    Sampler(const SampleOptions & o, int n_vocab);
    int pick(const float * logits, const std::vector<int> & made);        // made: tokens generated so far
private:
    SampleOptions o;
    int n;
    std::mt19937_64 rng;
    std::vector<float> l;
    std::vector<std::pair<float, int>> c;
    std::vector<int> cnt;
};
