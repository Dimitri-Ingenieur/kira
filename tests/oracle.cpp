// SPDX-License-Identifier: Apache-2.0
// Reference logits from llama.cpp (CPU).  Links against libllama; only used for testing.
//   oracle MODEL TOKENS.txt OUT.bin [n_ubatch] [dump-prefix,dump-prefix,... DUMPDIR]
//   oracle MODEL --tok FILE            tokenises FILE (parse_special) and prints the ids
// OUT.bin: int32 n_tokens, int32 n_vocab, float32[n_tokens][n_vocab]
#include "llama.h"
#include "ggml-backend.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct Dump { std::vector<std::string> names; std::string dir; int batch = 0; };

static bool eval_cb(ggml_tensor * t, bool ask, void * ud) {
    Dump * d = (Dump *) ud;
    bool want = false;
    for (auto & n : d->names) want |= std::string(t->name) == n || (n.back() == '*' && !strncmp(t->name, n.c_str(), n.size() - 1));
    if (ask) return want;
    if (!want) return true;
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    std::string fn = d->dir + "/" + t->name + "." + std::to_string(d->batch) + ".bin";
    for (auto & c : fn) if (c == ' ') c = '_';
    FILE * f = fopen(fn.c_str(), "wb");
    if (!f) return true;
    int32_t hdr[5] = {(int32_t) t->type, (int32_t) t->ne[0], (int32_t) t->ne[1], (int32_t) t->ne[2], (int32_t) t->ne[3]};
    fwrite(hdr, 4, 5, f);
    // write rows in logical order, whatever the strides are
    const size_t es = ggml_element_size(t);
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
        for (int64_t i1 = 0; i1 < t->ne[1]; i1++) for (int64_t i0 = 0; i0 < t->ne[0]; i0++)
            fwrite(buf.data() + i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1] + i0*t->nb[0], es, 1, f);
    fclose(f);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) return 1;
    llama_log_set([](ggml_log_level l, const char * s, void *) { if (l >= GGML_LOG_LEVEL_WARN) fputs(s, stderr); }, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    const bool tok = !strcmp(argv[2], "--tok");
    mp.vocab_only = tok;
    mp.use_extra_bufts = false;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 2;
    const llama_vocab * v = llama_model_get_vocab(m);
    if (tok) {
        std::ifstream f(argv[3], std::ios::binary);
        std::stringstream ss; ss << f.rdbuf();
        std::string s = ss.str();
        std::vector<llama_token> ids(s.size() + 16);
        int n = llama_tokenize(v, s.data(), (int) s.size(), ids.data(), (int) ids.size(), false, true);
        for (int i = 0; i < n; i++) printf("%d ", ids[i]);
        printf("\n");
        return 0;
    }
    std::vector<llama_token> toks;
    { std::ifstream f(argv[2]); int t; while (f >> t) toks.push_back(t); }
    const int nub = argc > 4 ? atoi(argv[4]) : 512;
    Dump d;
    if (argc > 6) { std::stringstream ss(argv[5]); std::string x; while (std::getline(ss, x, ',')) d.names.push_back(x); d.dir = argv[6]; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) toks.size() + 64;
    cp.n_batch = nub; cp.n_ubatch = nub; cp.n_threads = cp.n_threads_batch = 2; cp.n_seq_max = 1;
    if (const char * fa = getenv("FA")) cp.flash_attn_type = atoi(fa) ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (getenv("KF32")) cp.type_k = cp.type_v = GGML_TYPE_F32;
    if (!d.names.empty()) { cp.cb_eval = eval_cb; cp.cb_eval_user_data = &d; }
    llama_context * c = llama_init_from_model(m, cp);
    if (!c) return 3;
    const int nv = llama_vocab_n_tokens(v);
    FILE * out = fopen(argv[3], "wb");
    int32_t hdr[2] = {(int32_t) toks.size(), nv};
    fwrite(hdr, 4, 2, out);
    for (size_t p = 0; p < toks.size(); p += nub) {
        int n = (int) std::min(toks.size() - p, (size_t) nub);
        llama_batch b = llama_batch_init(n, 0, 1);
        b.n_tokens = n;
        for (int i = 0; i < n; i++) { b.token[i] = toks[p + i]; b.pos[i] = (int) p + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
        if (llama_decode(c, b)) { fprintf(stderr, "decode failed at %zu\n", p); return 4; }
        for (int i = 0; i < n; i++) fwrite(llama_get_logits_ith(c, i), 4, nv, out);
        llama_batch_free(b);
        d.batch++;
    }
    fclose(out);
    return 0;
}
