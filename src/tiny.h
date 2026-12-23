// SPDX-License-Identifier: Apache-2.0
// Writes random DeepSeek V4.1 models with a mix of all supported weight formats, for tests.
#pragma once
#include <string>
enum TinyKind {
    TINY_SMALL,          // 12 small layers, every format and path, 150 MB
    TINY_WIDE,           // 4 layers with the matrix sizes of the real model, 1 GB; only 8 of the 384 experts hold data
    TINY_WIDE_LONG,      // the same, 512 selected rows as in the real model, for tests with more than 512 tokens
};
void write_tiny(const std::string & path, unsigned long long seed, TinyKind kind = TINY_SMALL, bool f32 = false);      // f32: the same values unpacked
void write_tiny_vision(const std::string & path, unsigned long long seed, TinyKind kind = TINY_SMALL);      // a vision encoder for it
