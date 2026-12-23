// SPDX-License-Identifier: Apache-2.0
// Writes an answer token by token.  Where the text repeats itself (code that is edited, quotations, lists), the next tokens
// are guessed from an earlier occurrence of the last ones and computed together with the known one in a single pass.  The
// sampler still picks every token from the model's own logits, a wrong guess is taken back: the answer stays the model's.
#pragma once
#include "engine.h"
#include "sampler.h"
#include <unordered_map>

// Guesses how a text goes on.  It keeps score of all its guesses, also of those nobody computed, so it knows what they are worth.
class Guesser {
public:
    static constexpr int MOST = 3;                // guesses per pass
    void add(int id);
    int  guess(int * out, double * odds) const;   // up to MOST tokens and how likely each is right if those before it are
    void taught(bool on) { score = on; }          // off: text that nobody guesses, such as the prompt
private:
    static int kind(int len) { return len < 3 ? 0 : len < 4 ? 1 : len < 6 ? 2 : len < 10 ? 3 : len < 20 ? 4 : 5; }
    int  look(u64 key, const std::unordered_map<u64, int> & m, int least);
    std::vector<int> text;
    std::unordered_map<u64, int> two, four;       // the last tokens -> position behind them
    int at = -1, len = 0;                         // the text before `at` ends like the whole text, in so many tokens
    bool score = true;
    double odds_[6] = {0.15, 0.25, 0.4, 0.55, 0.7, 0.85};
};

class Writer {
public:
    Writer(Engine & e, const SampleOptions & o, const std::vector<int> & prompt, const float * logits, bool guess);
    ~Writer();
    int  pick();                                  // the next token
    const float * logits() const { return z; }    // where it comes from
    void go_on();                                 // computes what follows the token picked last
    int  last() const { return n; }               // guesses in the last pass
    void finish();                                // takes back what was computed ahead; afterwards the engine holds the text and no more
    std::vector<int> made;                        // picked tokens for which go_on() was called, and the last one
    u64 passes = 0, right = 0, wrong = 0;         // computed guesses
private:
    Engine & e;
    Sampler s;
    Guesser g;
    const bool on;
    const float * z;                              // logits behind the last token
    int ahead[Guesser::MOST], n = 0, i = 0;       // tokens computed ahead, how many of them are used up
    double cost[Guesser::MOST + 1] = {1, 1.5, 2.05, 2.6};      // of a pass with so many guesses, compared with none; adapts
    double sec[Guesser::MOST + 1] = {};           // measured
};
