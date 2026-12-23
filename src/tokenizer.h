// SPDX-License-Identifier: Apache-2.0
// Byte-level BPE with the text splitting of DeepSeek V3/V4 ("deepseek-v3"), read from the GGUF metadata.
#pragma once
#include "gguf.h"
#include <string>
#include <unordered_map>
#include <vector>

class Tokenizer {
public:
    explicit Tokenizer(const Gguf & g);
    // `special` recognises control tokens such as <｜User｜> in the text; leave it off for text of others.
    // Tokens like <think> that are part of normal output are recognised either way.
    void encode(const std::string & text, bool special, std::vector<int> & out) const;
    std::vector<int> encode(const std::string & text, bool special) const { std::vector<int> v; encode(text, special, v); return v; }
    void plain(const std::string & text, std::vector<int> & out) const { plain(text.data(), text.size(), out); }     // no special tokens at all
    int  special_at(const std::string & text, size_t i, bool control = true) const;        // the special token that starts at byte i, or -1
    const std::string & bytes(int id) const { return text_[(size_t) id]; }     // raw bytes of a token
    std::string decode(const std::vector<int> & ids) const;
    bool control(int id) const { return kind_[(size_t) id] == 3; }             // never shown to the user
    int  find(const std::string & text) const;                                 // id of a token by its bytes, -1 = none
    int  size() const { return (int) text_.size(); }
    int  bos = -1, eos = -1, pad = -1;
    static std::vector<std::string> split(const std::string & text);           // the pieces BPE works on
private:
    void bpe(const u8 * s, size_t n, std::vector<int> & out) const;
    void plain(const char * s, size_t n, std::vector<int> & out) const;
    std::vector<std::string> text_;
    std::vector<u8> kind_;
    std::unordered_map<std::string, int> id_;
    struct Merge { u64 key; int rank, id; };
    std::vector<Merge> table_;                                                 // open addressing, size is a power of two
    u64 mask_ = 0;
    int byte_[256];
    std::vector<int> special_[256];                                            // control and user tokens by first byte, longest first
    const Merge * merge(int l, int r) const;
};
// length in bytes of the longest prefix of s that does not end inside a UTF-8 sequence
size_t utf8_complete(const std::string & s);
