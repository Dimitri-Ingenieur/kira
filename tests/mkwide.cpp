// SPDX-License-Identifier: Apache-2.0
// mkwide OUT.gguf [small|wide|long] [f32]
#include "../src/tiny.h"
#include <cstdio>
#include <cstring>
int main(int argc, char ** argv) { if (argc < 2) { fprintf(stderr, "usage: mkwide OUT.gguf [small|wide|long] [f32]\n"); return 2; } try { write_tiny(argv[1], 1, argc > 2 && !strcmp(argv[2], "wide") ? TINY_WIDE : argc > 2 && !strcmp(argv[2], "long") ? TINY_WIDE_LONG : TINY_SMALL, argc > 3); } catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 1; } }
