// SPDX-License-Identifier: Apache-2.0
// Embeddings of a picture by the real vision encoder, for comparison with DeepSeek's inference/vision.py:
//   mkwide wide.gguf wide; t_vision wide.gguf mmproj.gguf picture out.f32 [emulate]
#include "../src/engine.h"

int main(int argc, char ** argv) {
    KIRA_CHECK(argc > 4, "t_vision wide.gguf mmproj.gguf picture out.f32");
    EngineOptions o;
    o.model = argv[1]; o.vision = argv[2]; o.ctx = 4096; o.ubatch = 4096; o.emulate = argc > 5;
    o.store.vram_gb = 1; o.store.ram_gb = 1;
    o.pictures = std::make_shared<Pictures>(Vision::read_rules(Gguf(argv[2])));
    Json b = Json::object();
    b.set("type", "image_url").set("image_url", argv[3]);
    const PicturePtr p = o.pictures->add(picture_file(b, true));
    Engine e(o);
    std::vector<int> v = {0};
    for (int i = 0; i < p->tokens(); i++) v.push_back(p->id(i));
    v.push_back(3);
    for (int round = 0; round < 3; round++) {
        p->rows.clear();
        const double t = e.prof.vision;
        e.clear();
        e.eval(v.data(), (int) v.size());
        printf("%d x %d patches, %d tokens: %.3f s\n", p->pw, p->ph, p->tokens(), e.prof.vision - t);
    }
    FILE * f = fopen(argv[4], "wb");
    KIRA_CHECK(f && fwrite(p->rows.data(), 4, p->rows.size(), f) == p->rows.size() && !fclose(f), "cannot write %s", argv[4]);
    return 0;
}
