// SPDX-License-Identifier: Apache-2.0
// Reader for (split) GGUF files: metadata, tensor table, positioned reads.
#pragma once
#include "common.h"
#include "layout.h"
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

struct GgufValue {
    int type = 0;                  // GGUF value type of the value or of the array's elements
    bool is_array = false;
    std::vector<double> num;       // numbers and booleans up to 32 bit and floats
    std::vector<u64> big;          // 64-bit integers, exact
    std::vector<std::string> str;
    size_t size() const { return !str.empty() ? str.size() : !big.empty() ? big.size() : num.size(); }
    double f(size_t i = 0) const { return !big.empty() ? (double) (i64) big[i] : num[i]; }
    i64    i(size_t i = 0) const { return !big.empty() ? (i64) big[i] : (i64) num[i]; }
};

struct GgufTensor {
    std::string name;
    int type = 0;
    i64 ne[4] = {1, 1, 1, 1};      // ne[0] = row length
    int file = 0;
    u64 off = 0;                   // absolute offset in its file
    u64 bytes = 0;
    i64 rows() const { return ne[1] * ne[2] * ne[3]; }
    u64 row_bytes() const { return bytes / (u64) rows(); }
};

struct Gguf {
    struct File { std::string path; int fd = -1; int fd_direct = -1; u64 size = 0; };
    std::vector<File> files;
    std::map<std::string, GgufValue> kv;
    std::vector<GgufTensor> tensors;
    std::unordered_map<std::string, int> index;
    std::string arch;

    explicit Gguf(const std::string & first);
    ~Gguf();
    Gguf(const Gguf &) = delete;

    const GgufTensor * find(const std::string & name) const;
    const GgufTensor & need(const std::string & name) const;
    const GgufValue * get(const std::string & key) const;         // "x.y" or, with a leading dot, "<arch>.x.y"
    i64 num(const std::string & key, i64 def) const;
    double flt(const std::string & key, double def) const;
    i64 need_num(const std::string & key) const;
    double need_flt(const std::string & key) const;

    // buffered read of [off, off+len) inside the tensor
    void read(const GgufTensor & t, u64 off, u64 len, void * dst) const;
    // unbuffered read into an aligned buffer; returns the address of the first wanted byte
    const u8 * read_direct(const GgufTensor & t, u64 off, u64 len, AlignedBuf & buf) const;
    bool direct_ok() const { return direct; }
    void uncache() const;         // gives back what the system has cached of the files

private:
    bool direct = false;
    void parse(const std::string & path, bool first);
};

const char * type_name(int t);
int type_block(int t);        // weights per block, 0 = unknown type
int type_bytes(int t);        // bytes per block
