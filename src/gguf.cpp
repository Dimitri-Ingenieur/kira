// SPDX-License-Identifier: Apache-2.0
#include "gguf.h"
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

struct TypeInfo { int id; const char * name; int block, bytes; };
static const TypeInfo kTypes[] = {
    {0, "F32", 1, 4},          {1, "F16", 1, 2},          {8, "Q8_0", 32, 34},       {12, "Q4_K", 256, 144},
    {13, "Q5_K", 256, 176},    {14, "Q6_K", 256, 210},    {16, "IQ2_XXS", 256, 66},  {17, "IQ2_XS", 256, 74},
    {18, "IQ3_XXS", 256, 98},  {21, "IQ3_S", 256, 110},   {22, "IQ2_S", 256, 82},    {26, "I32", 1, 4},
    {30, "BF16", 1, 2},        {39, "MXFP4", 32, 17},
    // known sizes only, so that other files at least parse
    {2, "Q4_0", 32, 18},       {3, "Q4_1", 32, 20},       {6, "Q5_0", 32, 22},       {7, "Q5_1", 32, 24},
    {10, "Q2_K", 256, 84},     {11, "Q3_K", 256, 110},    {19, "IQ1_S", 256, 50},    {20, "IQ4_NL", 32, 18},
    {23, "IQ4_XS", 256, 136},  {24, "I8", 1, 1},          {25, "I16", 1, 2},         {27, "I64", 1, 8},
    {28, "F64", 1, 8},         {29, "IQ1_M", 256, 56},
};
static const TypeInfo * tinfo(int t) {
    for (auto & x : kTypes) if (x.id == t) return &x;
    return nullptr;
}
const char * type_name(int t) { auto * i = tinfo(t); return i ? i->name : "?"; }
int type_block(int t) { auto * i = tinfo(t); return i ? i->block : 0; }
int type_bytes(int t) { auto * i = tinfo(t); return i ? i->bytes : 0; }

namespace {
struct Cursor {   // buffered forward reader with bounds checks
    FILE * f; u64 pos = 0, size; std::string path;
    Cursor(const std::string & p, u64 sz) : f(fopen(p.c_str(), "rb")), size(sz), path(p) {
        KIRA_CHECK(f, "%s: %s", p.c_str(), strerror(errno));
        setvbuf(f, nullptr, _IOFBF, 1 << 20);
    }
    ~Cursor() { if (f) fclose(f); }
    void raw(void * d, size_t n) {
        KIRA_CHECK(pos + n <= size && fread(d, 1, n, f) == n, "%s: file ends inside the GGUF header (download complete?)", path.c_str());
        pos += n;
    }
    template <class T> T get() { T v; raw(&v, sizeof v); return v; }
    std::string str() {
        u64 n = get<u64>();
        KIRA_CHECK(n <= size - pos, "%s: bad string length in the GGUF header", path.c_str());
        std::string s(n, 0);
        if (n) raw(&s[0], n);
        return s;
    }
};
void scalar(Cursor & c, int t, GgufValue & v) {
    switch (t) {
        case 0: v.num.push_back(c.get<u8>()); break;
        case 1: v.num.push_back(c.get<int8_t>()); break;
        case 2: v.num.push_back(c.get<u16>()); break;
        case 3: v.num.push_back(c.get<int16_t>()); break;
        case 4: v.num.push_back(c.get<u32>()); break;
        case 5: v.num.push_back(c.get<i32>()); break;
        case 6: v.num.push_back(c.get<float>()); break;
        case 7: v.num.push_back(c.get<u8>() != 0); break;
        case 8: v.str.push_back(c.str()); break;
        case 10: case 11: v.big.push_back(c.get<u64>()); break;
        case 12: v.num.push_back(c.get<double>()); break;
        default: KIRA_FAIL("%s: unknown GGUF value type %d", c.path.c_str(), t);
    }
}
}  // namespace

void Gguf::parse(const std::string & path, bool first) {
    File fl;
    fl.path = path;
    fl.fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    KIRA_CHECK(fl.fd >= 0, "%s: %s", path.c_str(), strerror(errno));
    struct stat st;
    fstat(fl.fd, &st);
    fl.size = (u64) st.st_size;
    fl.fd_direct = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    files.push_back(fl);
    const int fi = (int) files.size() - 1;

    Cursor c(path, fl.size);
    KIRA_CHECK(c.get<u32>() == 0x46554747, "%s: not a GGUF file", path.c_str());
    u32 ver = c.get<u32>();
    KIRA_CHECK(ver == 2 || ver == 3, "%s: GGUF version %u is not supported", path.c_str(), ver);
    const u64 nt = c.get<u64>(), nk = c.get<u64>();
    u64 align = 32;
    for (u64 i = 0; i < nk; i++) {
        std::string k = c.str();
        GgufValue v;
        int t = (int) c.get<u32>();
        if (t == 9) {
            v.is_array = true;
            v.type = (int) c.get<u32>();
            u64 n = c.get<u64>();
            KIRA_CHECK(n <= fl.size, "%s: bad array length for %s", path.c_str(), k.c_str());
            for (u64 j = 0; j < n; j++) scalar(c, v.type, v);
        } else {
            v.type = t;
            scalar(c, t, v);
        }
        if (k == "general.alignment") align = (u64) v.i();
        if (first || !kv.count(k)) kv[k] = std::move(v);
    }
    const size_t t0 = tensors.size();
    for (u64 i = 0; i < nt; i++) {
        GgufTensor t;
        t.name = c.str();
        u32 nd = c.get<u32>();
        KIRA_CHECK(nd >= 1 && nd <= 4, "%s: tensor %s has %u dimensions", path.c_str(), t.name.c_str(), nd);
        for (u32 d = 0; d < nd; d++) t.ne[d] = (i64) c.get<u64>();
        t.type = (int) c.get<u32>();
        t.off = c.get<u64>();
        t.file = fi;
        KIRA_CHECK(type_block(t.type), "tensor %s: unknown type id %d", t.name.c_str(), t.type);
        KIRA_CHECK(t.ne[0] % type_block(t.type) == 0, "tensor %s: row length %lld does not fit type %s", t.name.c_str(),
                 (long long) t.ne[0], type_name(t.type));
        t.bytes = (u64) (t.ne[0] / type_block(t.type)) * type_bytes(t.type) * (u64) t.rows();
        tensors.push_back(t);
    }
    const u64 data = round_up(c.pos, align);
    for (size_t i = t0; i < tensors.size(); i++) {
        GgufTensor & t = tensors[i];
        t.off += data;
        KIRA_CHECK(t.off + t.bytes <= fl.size, "%s: tensor %s lies outside the file (download incomplete?)", path.c_str(), t.name.c_str());
        KIRA_CHECK(index.emplace(t.name, (int) i).second, "tensor %s appears twice", t.name.c_str());
    }
}

Gguf::Gguf(const std::string & first) {
    parse(first, true);
    const i64 n_split = num("split.count", 1);
    if (n_split > 1) {
        char tail[64];
        snprintf(tail, sizeof tail, "-%05d-of-%05d.gguf", 1, (int) n_split);
        const size_t tl = strlen(tail);
        KIRA_CHECK(first.size() > tl && first.compare(first.size() - tl, tl, tail) == 0,
                 "%s belongs to a model in %lld parts: give the first part (*%s)", first.c_str(), (long long) n_split, tail);
        const std::string stem = first.substr(0, first.size() - tl);
        for (int i = 2; i <= n_split; i++) {
            snprintf(tail, sizeof tail, "-%05d-of-%05d.gguf", i, (int) n_split);
            parse(stem + tail, false);
        }
        const i64 want = num("split.tensors.count", 0);
        KIRA_CHECK(!want || want == (i64) tensors.size(), "the parts hold %zu tensors, the header promises %lld", tensors.size(), (long long) want);
    }
    direct = true;
    for (auto & f : files) direct &= f.fd_direct >= 0;
    if (direct) {   // some file systems accept the flag and then refuse the read
        AlignedBuf b(4096);
        direct = pread(files[0].fd_direct, b.p, 4096, 0) > 0;
    }
    if (const GgufValue * a = get("general.architecture")) arch = a->str.empty() ? "" : a->str[0];
}

Gguf::~Gguf() {
    for (auto & f : files) {
        if (f.fd >= 0) close(f.fd);
        if (f.fd_direct >= 0) close(f.fd_direct);
    }
}

void Gguf::uncache() const {
    for (auto & f : files) (void) posix_fadvise(f.fd, 0, 0, POSIX_FADV_DONTNEED);
}

const GgufTensor * Gguf::find(const std::string & name) const {
    auto it = index.find(name);
    return it == index.end() ? nullptr : &tensors[(size_t) it->second];
}
const GgufTensor & Gguf::need(const std::string & name) const {
    const GgufTensor * t = find(name);
    KIRA_CHECK(t, "tensor %s is missing", name.c_str());
    return *t;
}
const GgufValue * Gguf::get(const std::string & key) const {
    auto it = kv.find(!key.empty() && key[0] == '.' ? arch + key : key);
    return it == kv.end() ? nullptr : &it->second;
}
i64 Gguf::num(const std::string & key, i64 def) const { auto * v = get(key); return v && v->size() && v->str.empty() ? v->i() : def; }
double Gguf::flt(const std::string & key, double def) const { auto * v = get(key); return v && v->size() && v->str.empty() ? v->f() : def; }
i64 Gguf::need_num(const std::string & key) const {
    auto * v = get(key);
    KIRA_CHECK(v && v->size() && v->str.empty(), "metadata %s is missing", key.c_str());
    return v->i();
}
double Gguf::need_flt(const std::string & key) const {
    auto * v = get(key);
    KIRA_CHECK(v && v->size() && v->str.empty(), "metadata %s is missing", key.c_str());
    return v->f();
}

static void pread_all(int fd, void * dst, u64 len, u64 off, const char * path) {
    u8 * d = (u8 *) dst;
    while (len) {
        ssize_t r = pread(fd, d, vmin<u64>(len, 1ull << 30), (off_t) off);
        if (r < 0 && errno == EINTR) continue;
        KIRA_CHECK(r > 0, "%s: read error at %llu: %s", path, (unsigned long long) off, r ? strerror(errno) : "end of file");
        d += r; off += (u64) r; len -= (u64) r;
    }
}
void Gguf::read(const GgufTensor & t, u64 off, u64 len, void * dst) const {
    KIRA_CHECK(off + len <= t.bytes, "read outside tensor %s", t.name.c_str());
    pread_all(files[(size_t) t.file].fd, dst, len, t.off + off, files[(size_t) t.file].path.c_str());
}
const u8 * Gguf::read_direct(const GgufTensor & t, u64 off, u64 len, AlignedBuf & buf) const {
    KIRA_CHECK(off + len <= t.bytes, "read outside tensor %s", t.name.c_str());
    const File & f = files[(size_t) t.file];
    const u64 a = t.off + off, a0 = a & ~4095ull, a1 = round_up(a + len, 4096);
    buf.resize(a1 - a0);
    if (!direct) {
        pread_all(f.fd, buf.p + (a - a0), len, a, f.path.c_str());
        return buf.p + (a - a0);
    }
    u64 got = 0;
    while (a0 + got < vmin(a1, f.size)) {   // the last block of the file may be short
        ssize_t r = pread(f.fd_direct, buf.p + got, a1 - a0 - got, (off_t) (a0 + got));
        if (r < 0 && errno == EINTR) continue;
        KIRA_CHECK(r > 0, "%s: direct read error at %llu: %s", f.path.c_str(), (unsigned long long) (a0 + got), r ? strerror(errno) : "end of file");
        got += (u64) r;
        if (got & 4095) break;
    }
    KIRA_CHECK(got >= a - a0 + len, "%s: short read", f.path.c_str());
    return buf.p + (a - a0);
}
