// SPDX-License-Identifier: Apache-2.0
// CPU kernels for the packed expert formats (layout.h); simd.h is what they are made of.
#pragma once
#include "common.h"

// int8 activations with one scale per 256 values
void act_quantize(const float * x, int n, int8_t * q, float * s);

// out[t][r] = sum over the row r of a panel (64 rows, nb blocks) times activation t; T = 1..4
typedef void (*PanelFn)(const u8 * panel, int nb, const int8_t * const * xq, const float * const * xs, float * const * out);
PanelFn panel_fn(int type, int T);

// y = silu(min(g, lim)) * clamp(u, -lim, lim)
void swiglu_clamp(const float * g, const float * u, float lim, int n, float * y);
