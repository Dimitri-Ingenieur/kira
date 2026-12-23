// SPDX-License-Identifier: Apache-2.0
#include "tokenizer.h"
#include "unicode_tables.h"
#include <algorithm>
#include <queue>

enum { C_OTHER, C_L, C_M, C_N, C_P, C_S };

static int cls(u32 cp) {
    static const std::vector<u8> low = [] {      // the first 64K code points directly
        std::vector<u8> t(65536);
        size_t r = 0;
        const size_t n = sizeof unicode_runs / sizeof *unicode_runs;
        for (u32 c = 0; c < 65536; c++) { while (r + 1 < n && unicode_runs[r + 1] >> 3 <= c) r++; t[c] = unicode_runs[r] & 7; }
        return t;
    }();
    if (cp < 65536) return low[cp];
    const u32 * e = std::upper_bound(unicode_runs, unicode_runs + sizeof unicode_runs / sizeof *unicode_runs, cp << 3 | 7);
    return e[-1] & 7;
}
static bool space(u32 c) {
    return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) ||
           c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}
static bool cjk(u32 c) { return (c >= 0x4e00 && c <= 0x9fa5) || (c >= 0x3040 && c <= 0x30ff); }
static bool alpha(u32 c) { return (c | 32) >= 'a' && (c | 32) <= 'z'; }
static bool ascii_punct(u32 c) { return c > 32 && c < 127 && !alpha(c) && !(c >= '0' && c <= '9'); }
static bool nl(u32 c) { return c == '\r' || c == '\n'; }

// ---------------------------------------------------------------------------------------------------- splitting
struct Text {                                     // code points with their byte offsets
    std::vector<u32> cp, at;
    Text(const char * s, size_t n) {
        cp.reserve(n); at.reserve(n + 1);
        for (size_t i = 0; i < n;) {
            const u8 a = (u8) s[i];
            size_t l = a < 0x80 ? 1 : a >= 0xc2 && a < 0xe0 ? 2 : a >= 0xe0 && a < 0xf0 ? 3 : a >= 0xf0 && a < 0xf5 ? 4 : 0;
            u32 c = l == 1 ? a : l == 2 ? a & 31u : l == 3 ? a & 15u : a & 7u;
            for (size_t k = 1; k < l; k++) {
                if (i + k >= n || ((u8) s[i + k] & 0xc0) != 0x80) { l = 0; break; }
                c = c << 6 | ((u8) s[i + k] & 63u);
            }
            if (!l) { l = 1; c = 0xfffd; }        // invalid byte: kept as it is, treated like the replacement character
            cp.push_back(c); at.push_back((u32) i);
            i += l;
        }
        at.push_back((u32) n);
    }
};
// one piece of the last pattern in [i, e); 0 = nothing matches here
static size_t match(const std::vector<u32> & c, size_t i, size_t e) {
    size_t j = i;
    // [!-/:-@[-`{-~][A-Za-z]+
    if (ascii_punct(c[i])) {
        for (j = i + 1; j < e && alpha(c[j]); j++) {}
        if (j > i + 1) return j - i;
    }
    // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    auto lm = [&](size_t k) { const int t = cls(c[k]); return t == C_L || t == C_M; };
    auto ps = [&](size_t k) { const int t = cls(c[k]); return t == C_P || t == C_S; };
    const int t0 = cls(c[i]);
    j = i;
    if (!nl(c[i]) && t0 != C_L && t0 != C_P && t0 != C_S && i + 1 < e && lm(i + 1)) j = i + 1;
    if (j > i || lm(i)) {
        while (j < e && lm(j)) j++;
        return j - i;
    }
    // <space>?[\p{P}\p{S}]+[\r\n]*
    j = i + (c[i] == ' ');
    if (j < e && ps(j)) {
        while (j < e && ps(j)) j++;
        while (j < e && nl(c[j])) j++;
        return j - i;
    }
    if (!space(c[i])) return 0;
    size_t last = 0;                              // behind the last line break of this run of white space
    for (j = i; j < e && space(c[j]); j++) if (nl(c[j])) last = j + 1;
    if (last) return last - i;                    // \s*[\r\n]+
    return j == e || j - i == 1 ? j - i : j - i - 1;      // \s+(?!\S) | \s+
}
template <class F> static void pieces(const Text & t, F && emit) {       // emit(first, last) in code points
    const std::vector<u32> & c = t.cp;
    for (size_t i = 0; i < c.size();) {
        size_t j = i;
        if (cls(c[i]) == C_N) {                   // \p{N}{1,3}
            while (j < c.size() && j < i + 3 && cls(c[j]) == C_N) j++;
            emit(i, j);
        } else if (cjk(c[i])) {                   // a run of Han, Hiragana, Katakana; the last pattern still applies inside
            while (j < c.size() && cjk(c[j])) j++;
        } else while (j < c.size() && cls(c[j]) != C_N && !cjk(c[j])) j++;
        if (cls(c[i]) != C_N) {
            size_t open = i;                      // start of characters no pattern takes
            for (size_t k = i; k < j;) {
                const size_t m = match(c, k, j);
                if (!m) { k++; continue; }
                if (open < k) emit(open, k);
                emit(k, k + m);
                open = k += m;
            }
            if (open < j) emit(open, j);
        }
        i = j;
    }
}
std::vector<std::string> Tokenizer::split(const std::string & s) {
    const Text t(s.data(), s.size());
    std::vector<std::string> out;
    pieces(t, [&](size_t a, size_t b) { out.push_back(s.substr(t.at[a], t.at[b] - t.at[a])); });
    return out;
}

// ---------------------------------------------------------------------------------------------------- vocabulary
// GPT-2 writes every byte as a printable character: 33-126, 161-172 and 174-255 as themselves, the other 68 as U+0100 onwards
static std::string from_gpt2(const std::string & s) {
    static const std::vector<int> back = [] {
        std::vector<int> t(256 + 68, -1);
        int n = 256;
        for (int b = 0; b < 256; b++) {
            const bool self = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            t[(size_t) (self ? b : n++)] = b;
        }
        return t;
    }();
    std::string o;
    const Text t(s.data(), s.size());
    for (size_t i = 0; i < t.cp.size(); i++) {
        const int b = t.cp[i] < back.size() ? back[t.cp[i]] : -1;
        if (b < 0) o.append(s, t.at[i], t.at[i + 1] - t.at[i]); else o += (char) b;
    }
    return o;
}
Tokenizer::Tokenizer(const Gguf & g) {
    const GgufValue * tok = g.get("tokenizer.ggml.tokens"), * kind = g.get("tokenizer.ggml.token_type"), * mer = g.get("tokenizer.ggml.merges");
    const GgufValue * mod = g.get("tokenizer.ggml.model"), * pre = g.get("tokenizer.ggml.pre");
    KIRA_CHECK(tok && mer && mod && pre && !tok->str.empty() && !mod->str.empty() && !pre->str.empty(), "the file has no tokenizer");
    // two names for the same splitting rules; GGUF files carry either
    KIRA_CHECK(mod->str[0] == "gpt2" && (pre->str[0] == "deepseek-v3" || pre->str[0] == "joyai-llm"), "tokenizer %s/%s is not supported (expected gpt2 with deepseek-v3 or joyai-llm)", mod->str[0].c_str(), pre->str[0].c_str());
    const size_t n = tok->str.size();
    text_.resize(n);
    kind_.assign(n, 1);
    id_.reserve(n * 2);
    for (size_t i = 0; i < n; i++) {
        if (kind && i < kind->size()) kind_[i] = (u8) kind->i(i);
        const bool raw = kind_[i] == 3 || kind_[i] == 4 || kind_[i] == 2;
        text_[i] = raw ? tok->str[i] : from_gpt2(tok->str[i]);
        id_.emplace(text_[i], (int) i);
        if ((kind_[i] == 3 || kind_[i] == 4) && !text_[i].empty()) special_[(u8) text_[i][0]].push_back((int) i);
    }
    for (auto & v : special_) std::sort(v.begin(), v.end(), [&](int a, int b) { return text_[(size_t) a].size() > text_[(size_t) b].size(); });
    for (int b = 0; b < 256; b++) byte_[b] = find(std::string(1, (char) b));
    size_t cap = 64;
    while (cap < mer->str.size() * 2) cap *= 2;
    table_.assign(cap, Merge{~0ull, 0, 0});
    mask_ = cap - 1;
    for (size_t i = 0; i < mer->str.size(); i++) {
        const std::string & s = mer->str[i];
        const size_t p = s.find(' ', 1);
        KIRA_CHECK(p != std::string::npos, "bad merge rule %zu", i);
        const std::string a = from_gpt2(s.substr(0, p)), b = from_gpt2(s.substr(p + 1));
        const int l = find(a), r = find(b), m = find(a + b);
        if (l < 0 || r < 0 || m < 0) continue;    // can never lead to a token
        const u64 key = (u64) (u32) l << 32 | (u32) r;
        size_t h = (size_t) ((key * 0x9e3779b97f4a7c15ull) >> 20) & mask_;
        while (table_[h].key != ~0ull && table_[h].key != key) h = (h + 1) & mask_;
        if (table_[h].key == ~0ull) table_[h] = {key, (int) i, m};
    }
    auto id = [&](const char * k) { const GgufValue * v = g.get(k); return v ? (int) v->i() : -1; };
    bos = id("tokenizer.ggml.bos_token_id"); eos = id("tokenizer.ggml.eos_token_id"); pad = id("tokenizer.ggml.padding_token_id");
}
int Tokenizer::find(const std::string & t) const {
    const auto i = id_.find(t);
    return i == id_.end() ? -1 : i->second;
}
const Tokenizer::Merge * Tokenizer::merge(int l, int r) const {
    const u64 key = (u64) (u32) l << 32 | (u32) r;
    for (size_t h = (size_t) ((key * 0x9e3779b97f4a7c15ull) >> 20) & mask_;; h = (h + 1) & mask_) {
        if (table_[h].key == key) return &table_[h];
        if (table_[h].key == ~0ull) return nullptr;
    }
}
std::string Tokenizer::decode(const std::vector<int> & ids) const {
    std::string s;
    for (int i : ids) s += bytes(i);
    return s;
}

// ---------------------------------------------------------------------------------------------------- encoding
void Tokenizer::bpe(const u8 * s, size_t n, std::vector<int> & out) const {
    int small[64];
    if (n <= 64) {                                // short pieces: look for the best pair again after every merge
        size_t m = 0;
        for (size_t i = 0; i < n; i++) if (byte_[s[i]] >= 0) small[m++] = byte_[s[i]];
        while (m > 1) {
            const Merge * best = nullptr;
            size_t at = 0;
            for (size_t i = 0; i + 1 < m; i++) {
                const Merge * x = merge(small[i], small[i + 1]);
                if (x && (!best || x->rank < best->rank)) { best = x; at = i; }
            }
            if (!best) break;
            small[at] = best->id;
            memmove(small + at + 1, small + at + 2, (m - at - 2) * sizeof(int));
            m--;
        }
        out.insert(out.end(), small, small + m);
        return;
    }
    struct Sym { int id, prev, next; };
    struct Pair { int rank, left, l, r, id; };
    struct Later { bool operator()(const Pair & a, const Pair & b) const { return a.rank != b.rank ? a.rank > b.rank : a.left > b.left; } };
    std::vector<Sym> y;
    y.reserve(n);
    for (size_t i = 0; i < n; i++) if (byte_[s[i]] >= 0) { const int k = (int) y.size(); y.push_back({byte_[s[i]], k - 1, k + 1}); }
    if (y.empty()) return;
    y.back().next = -1;
    std::priority_queue<Pair, std::vector<Pair>, Later> q;
    auto add = [&](int a) {
        if (a < 0 || y[(size_t) a].next < 0) return;
        const int l = y[(size_t) a].id, r = y[(size_t) y[(size_t) a].next].id;
        if (const Merge * x = merge(l, r)) q.push({x->rank, a, l, r, x->id});
    };
    for (int i = 0; i + 1 < (int) y.size(); i++) add(i);
    while (!q.empty()) {
        const Pair p = q.top();
        q.pop();
        Sym & a = y[(size_t) p.left];
        if (a.id != p.l || a.next < 0 || y[(size_t) a.next].id != p.r) continue;      // out of date
        Sym & b = y[(size_t) a.next];
        a.id = p.id;
        b.id = -1;
        a.next = b.next;
        if (b.next >= 0) y[(size_t) b.next].prev = p.left;
        add(a.prev);
        add(p.left);
    }
    for (int i = 0; i >= 0; i = y[(size_t) i].next) out.push_back(y[(size_t) i].id);
}
void Tokenizer::plain(const char * s, size_t n, std::vector<int> & out) const {
    const Text t(s, n);
    pieces(t, [&](size_t a, size_t b) { bpe((const u8 *) s + t.at[a], t.at[b] - t.at[a], out); });
}
int Tokenizer::special_at(const std::string & s, size_t i, bool control) const {
    for (int id : special_[(u8) s[i]]) {
        const std::string & t = text_[(size_t) id];
        if ((kind_[(size_t) id] != 3 || control) && s.compare(i, t.size(), t) == 0) return id;
    }
    return -1;
}
void Tokenizer::encode(const std::string & s, bool special, std::vector<int> & out) const {
    size_t from = 0;
    for (size_t i = 0; i < s.size();) {
        const int hit = special_at(s, i, special);
        if (hit < 0) { i++; continue; }
        if (i > from) plain(s.data() + from, i - from, out);
        out.push_back(hit);
        from = i += text_[(size_t) hit].size();
    }
    if (from < s.size()) plain(s.data() + from, s.size() - from, out);
}
size_t utf8_complete(const std::string & s) {
    const size_t n = s.size();
    for (size_t k = 1; k <= 3 && k <= n; k++) {
        const u8 c = (u8) s[n - k];
        if ((c & 0xc0) == 0x80) continue;         // continuation byte
        const size_t need = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 1;
        return need > k ? n - k : n;
    }
    return n;
}
