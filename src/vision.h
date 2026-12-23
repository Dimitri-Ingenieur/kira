// SPDX-License-Identifier: Apache-2.0
// The vision encoder of DeepSeek V4.1 (the "mmproj" file): a transformer over the patches of a picture, then two matrices that
// make one token out of 3 x 3 patches.  Its weights stay in RAM and go to the GPU a layer at a time, when a picture comes, into
// memory that the language model needs only during its own passes.  So pictures take no VRAM away from the experts.
#pragma once
#include "gguf.h"
#include "gpu.h"
#include "model.h"
#include "picture.h"
#include "pool.h"
#include <deque>
#include <string>
#include <vector>

struct Vision {
    struct Part {                                 // weights that go to the GPU together
        struct Mat { size_t at = 0; int type = 0, rows = 0, cols = 0; };
        std::vector<Mat> mat;
        std::vector<size_t> vec;                  // offsets of vectors of floats
        size_t n = 0;
        AlignedBuf data;
        Dense dense(int i, u8 * base) const;
        const float * floats(int i, u8 * base) const { return (const float *) (base + vec[(size_t) i]); }
    };
    int D = 0, heads = 0, ff = 0, layers = 0, D_out = 0;
    float eps = 1e-6f;
    PictureRules rules;
    Part first, last1, last2;                     // patches -> D; the two matrices behind the encoder
    std::deque<Part> layer;
    std::vector<float> bias1, bias2, start, end, newline;      // for the CPU: of the two matrices, and embeddings around the tokens

    Vision(const std::string & file, Pool & pool);
    static PictureRules read_rules(const Gguf & g);      // an exception if the file is of another kind
    size_t bytes() const;
    size_t work(const PictureRules & r) const;    // GPU memory for the largest picture
    static constexpr int STEP = 1024;             // patches per matrix product with large results
};
