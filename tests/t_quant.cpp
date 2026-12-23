// SPDX-License-Identifier: Apache-2.0
// checks the loader and every block decoder against the F32 twin of the tiny model
#include "../src/gguf.h"
#include "../src/quant.h"
#include <cmath>
#include <map>
int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: t_quant MODEL MODEL_AS_F32      (tests/mkwide.cpp writes such models)\n"); return 2; }
    Gguf q(argv[1]), f(argv[2]);
    std::map<int, std::pair<double, int>> worst;
    for (auto & t : q.tensors) {
        const GgufTensor & u = f.need(t.name);
        KIRA_CHECK(u.type == VT_F32 && u.ne[0] == t.ne[0] && u.rows() == t.rows(), "shape of %s", t.name.c_str());
        std::vector<u8> a(t.bytes); std::vector<float> b(u.bytes / 4), y((size_t) t.ne[0]);
        q.read(t, 0, t.bytes, a.data()); f.read(u, 0, u.bytes, b.data());
        AlignedBuf ab; const u8 * d = q.read_direct(t, t.bytes / 3, t.bytes / 5, ab);
        KIRA_CHECK(!memcmp(d, a.data() + t.bytes / 3, t.bytes / 5), "direct read of %s differs", t.name.c_str());
        double e = 0;
        for (i64 r = 0; r < t.rows(); r++) {
            dequant_row(t.type, a.data() + (size_t) r * t.row_bytes(), y.data(), t.ne[0]);
            for (i64 i = 0; i < t.ne[0]; i++) e = vmax(e, (double) fabsf(y[(size_t) i] - b[(size_t) (r * t.ne[0] + i)]));
        }
        auto & w = worst[t.type]; w.first = vmax(w.first, e); w.second++;
    }
    bool bad = false;
    for (auto & w : worst) { bad |= w.second.first != 0; printf("%-8s %3d tensors, largest difference %.3g\n", type_name(w.first), w.second.second, w.second.first); }
    printf("arch %s, %zu files, %zu tensors, direct I/O %d\n", q.arch.c_str(), q.files.size(), q.tensors.size(), (int) q.direct_ok());
    return bad;
}
