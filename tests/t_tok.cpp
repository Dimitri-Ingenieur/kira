// SPDX-License-Identifier: Apache-2.0
// t_tok VOCAB.gguf [files...]
// Compares text splitting and token ids with llama.cpp on random strings and on files.  Links against libllama.
#include "../src/tokenizer.h"
#include "llama.h"
#include "llama-vocab.h"
#include "llama-vocab-regex.h"
#include <fstream>
#include <random>
#include <sstream>
static std::string show(const std::string & s) { std::string o; for (u8 c : s) o += c >= 32 && c < 127 ? std::string(1, (char) c) : strf("\\x%02x", c); return o; }
int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: t_tok MODEL\n"); return 2; }
    llama_log_set([](ggml_log_level l, const char * s, void *) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(s, stderr); }, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 2;
    const llama_vocab * v = llama_model_get_vocab(m);
    const auto pre = llama_vocab_get_bpe_pre(LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM);
    Gguf g(argv[1]);
    Tokenizer t(g);
    size_t n_split = 0, n_ids = 0, bad_split = 0, bad_ids = 0, tokens = 0, bytes = 0;
    auto check = [&](const std::string & s, bool special, bool valid) {
        bytes += s.size();
        if (valid) {
            n_split++;
            if (llama_vocab_regex_split(s, pre.regexes, false) != Tokenizer::split(s) && bad_split++ < 5) {
                printf("split differs: %s\n  llama.cpp:", show(s).c_str());
                for (auto & p : llama_vocab_regex_split(s, pre.regexes, false)) printf(" [%s]", show(p).c_str());
                printf("\n  here:     ");
                for (auto & p : Tokenizer::split(s)) printf(" [%s]", show(p).c_str());
                printf("\n");
            }
        }
        std::vector<llama_token> a(s.size() + 16);
        a.resize((size_t) vmax(0, llama_tokenize(v, s.data(), (int) s.size(), a.data(), (int) a.size(), false, special)));
        const std::vector<int> b = t.encode(s, special);
        n_ids++;
        tokens += b.size();
        if (!std::equal(a.begin(), a.end(), b.begin(), b.end()) && bad_ids++ < 5) {
            printf("ids differ (%zu, %zu) for %s\n", a.size(), b.size(), show(s.substr(0, 300)).c_str());
            size_t i = 0;
            while (i < a.size() && i < b.size() && a[i] == b[i]) i++;
            for (size_t k = i; k < i + 4; k++) printf("  %zu: %s | %s\n", k, k < a.size() ? show(t.bytes(a[k])).c_str() : "-", k < b.size() ? show(t.bytes(b[k])).c_str() : "-");
        }
        if (valid && !special && t.decode(b) != s) { static int c = 0; if (c++ < 5) printf("decoding does not give the text back: %s\n", show(s).c_str()); }
    };
    std::mt19937 r(7);
    const std::vector<std::string> bits = {" ", "  ", "\n", "\n\n", "\r\n", "\t", "a", "The", "the", "hello", "World", "ing", "'s", "'", "\"", "1", "12", "1234567", "3.14", ".", ",", "!", "?", "(", ")", "{", "}", "[", "]", "<", ">", "</", "/", "\\",
        "=", "==", "+", "-", "--", "_", "|", "~", "$", "%", "&", "*", "#", "@", "`", "^", ";", ":", "ä", "ö", "ü", "ß", "Ä", "é", "e\u0301", "\u0308", "привет", "мир", "Ж", "中文", "漢字", "ひらがな", "カタカナ", "한국어", "ー", "・", "\u3000", "\u00a0", "\u2003", "\u2028", "\u0085",
        "×", "€", "½", "²", "Ⅳ", "٣", "अ", "\u0940", "ท", "\u0e35", "😀", "👩‍👩‍👧", "\u200d", "\u200b", "\ufeff", "…", "–", "“", "”", "，", "。", "\u0001", "\u007f", "𝒳", "𠀀", "\U0001f1e9", "龦", "龥", "\u303f", "\u3040", "\u30ff", "\u3100", "def f(x):\n    return x\n", "#include <a>\n", "ｆｕｌｌ", "０１", "ˈ", "ʰ"};
    for (int i = 0; i < 60000; i++) {
        std::string s;
        for (int k = (int) (r() % 14) + 1; k; k--) s += bits[r() % bits.size()];
        check(s, false, true);
    }
    for (int i = 0; i < 60000; i++) {             // any code points
        std::string s;
        for (int k = (int) (r() % 12) + 1; k; k--) {
            u32 c = r() % 4 ? r() % 0x3200 : r() % 2 ? r() % 0x20000 : r() % 0x110000;
            if (c >= 0xd800 && c < 0xe000) c = 65;
            if (r() % 5 == 0) c = 32;
            if (c < 0x80) s += (char) (c ? c : 1); else if (c < 0x800) { s += (char) (0xc0 | c >> 6); s += (char) (0x80 | (c & 63)); }
            else if (c < 0x10000) { s += (char) (0xe0 | c >> 12); s += (char) (0x80 | (c >> 6 & 63)); s += (char) (0x80 | (c & 63)); }
            else { s += (char) (0xf0 | c >> 18); s += (char) (0x80 | (c >> 12 & 63)); s += (char) (0x80 | (c >> 6 & 63)); s += (char) (0x80 | (c & 63)); }
        }
        check(s, false, true);
    }
    for (int i = 0; i < 300; i++) {               // long pieces
        std::string s;
        const std::string x = bits[r() % bits.size()], y = bits[r() % bits.size()];
        for (int k = (int) (r() % 400) + 30; k; k--) s += r() % 9 ? x : y;
        check(s, false, true);
    }
    std::vector<std::string> sp;
    for (int i = 0; i < t.size() && sp.size() < 40; i++) if (t.control(i)) sp.push_back(t.bytes(i));
    sp.insert(sp.end(), {"<", "<｜", "｜>", "<think>", "</think>", "<｜User"});
    for (int i = 0; i < 20000; i++) {
        std::string s;
        for (int k = (int) (r() % 9) + 1; k; k--) s += r() % 2 ? sp[r() % sp.size()] : bits[r() % bits.size()];
        check(s, i & 1, true);
    }
    for (int i = 2; i < argc; i++) {
        std::ifstream f(argv[i], std::ios::binary);
        std::stringstream ss; ss << f.rdbuf();
        check(ss.str(), false, true);
    }
    printf("%zu texts split, %zu different; %zu texts encoded (%.1f MB, %zu tokens), %zu different\n", n_split, bad_split, n_ids, (double) bytes / 1e6, tokens, bad_ids);
    std::string big;
    for (int i = 2; i < argc; i++) { std::ifstream f(argv[i], std::ios::binary); std::stringstream ss; ss << f.rdbuf(); big += ss.str(); }
    if (!big.empty()) { const double t0 = now_s(); const size_t n = t.encode(big, false).size(); const double d = now_s() - t0; printf("speed: %.1f MB/s, %.2f million tokens/s\n", (double) big.size() / d / 1e6, (double) n / d / 1e6); }
    { std::string a(400000, 'a'); const double t0 = now_s(); const size_t n = t.encode(a, false).size(); printf("one word of 400,000 letters: %zu tokens in %.2f s\n", n, now_s() - t0); }
    return bad_split || bad_ids;
}
