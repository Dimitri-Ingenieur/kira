// SPDX-License-Identifier: Apache-2.0
// Checks the GPU kernels on the machine at hand against the same kernels run on the CPU, then measures the hardware.
#pragma once
#include <string>
int selftest(int device, bool emulate, const std::string & part);   // part: small, wide, speed or empty for all      // emulate: the CPU plays the GPU as well (tests the test)
