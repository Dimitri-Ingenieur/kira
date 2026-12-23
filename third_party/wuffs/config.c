/* SPDX-License-Identifier: Apache-2.0 */
/* Builds the decoders that kira offers; src/picture.cpp calls them by way of stbi_load_from_memory. */
#define STBI_NO_STDIO
#define WUFFS_CONFIG__ENABLE_DROP_IN_REPLACEMENT__STB
#define WUFFS_CONFIG__MODULES
#define WUFFS_CONFIG__MODULE__BASE
#define WUFFS_CONFIG__MODULE__ADLER32
#define WUFFS_CONFIG__MODULE__BMP
#define WUFFS_CONFIG__MODULE__CRC32
#define WUFFS_CONFIG__MODULE__DEFLATE
#define WUFFS_CONFIG__MODULE__GIF
#define WUFFS_CONFIG__MODULE__JPEG
#define WUFFS_CONFIG__MODULE__LZW
#define WUFFS_CONFIG__MODULE__PNG
#define WUFFS_CONFIG__MODULE__ZLIB
#define WUFFS_IMPLEMENTATION
#include "wuffs-v0.4.c"
