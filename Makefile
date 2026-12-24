# SPDX-License-Identifier: Apache-2.0
#
# make                        builds ./kira for the graphics cards and the CPU of this machine
# make GPU="gfx906 gfx1100"   for these AMD cards instead of those found here; GPU=none: without AMD
# make CUDA=no                without NVIDIA; CUDA=yes: with it, even if this machine has no such card
# make ARCH=x86-64-v3         for another CPU than this one (-march of the compiler)
# make emu                    builds ./kira-emu, which runs the GPU kernels on the CPU: slow, for tests without a card
# make check                  builds and runs the quick tests, which need neither a card nor a model
# make ROCM=/path             another ROCm (needed for AMD only)
# make CUDACXX=clang++-18     another clang (needed for NVIDIA only; the CUDA SDK is not needed)
ROCM    ?= /opt/rocm
HIPCXX  ?= $(ROCM)/llvm/bin/clang++
CXX     ?= g++
CC      ?= cc
ARCH    ?= native
OPT     ?= -O2 -g

# what is in this machine
ifeq ($(origin GPU),undefined)
GPU     := $(or $(sort $(filter-out gfx000,$(shell $(ROCM)/bin/rocm_agent_enumerator 2>/dev/null))),none)
endif
ifeq ($(origin CUDA),undefined)
CUDA    := $(if $(shell nvidia-smi -L 2>/dev/null | grep GPU),yes,no)
endif
ifeq ($(origin CUDACXX),undefined)
CUDACXX := $(or $(firstword $(foreach c,clang++ clang++-21 clang++-20 clang++-19 clang++-18 clang++-17 clang++-16,$(if $(shell $(c) --print-targets 2>/dev/null | grep nvptx64),$(c)))),clang++)
endif

FLAGS   := -std=c++17 -Wall -Wextra $(OPT) -march=$(ARCH)
LIBS    := -lpthread -ldl
SRC     := $(filter-out src/gpu_hip.cpp src/gpu_cuda.cpp src/gpu_cuda_kernels.cpp,$(wildcard src/*.cpp))
OBJ     := $(SRC:src/%.cpp=build/%.o) build/wuffs.o
EMU     := $(SRC:src/%.cpp=build/emu/%.o) build/wuffs.o
WITH    :=
ifneq ($(GPU),none)
WITH    += -DKIRA_HIP
OBJ     += build/gpu_hip.o
LIBS    += -L$(ROCM)/lib -Wl,-rpath,$(ROCM)/lib -lamdhip64
endif
ifeq ($(CUDA),yes)
WITH    += -DKIRA_CUDA
OBJ     += build/gpu_cuda.o
endif

kira: $(OBJ)
	$(CXX) -o $@ $^ $(LIBS)
	@echo "kira is built for AMD: $(GPU); NVIDIA: $(CUDA); CPU: $(ARCH)"

# ---- AMD
HIPFLAGS := -x hip -fPIE $(GPU:%=--offload-arch=%) --rocm-path=$(ROCM) -I$(ROCM)/include -D__HIP_PLATFORM_AMD__ -DKIRA_HIP_TARGETS='"$(GPU)"' -std=c++17 -O3 -march=$(ARCH) -Wall -Wno-unused-parameter $(HIPEXTRA)
build/gpu_hip.o: src/gpu_hip.cpp build/config
	@test -x "$$(command -v $(HIPCXX))" || { echo "No HIP compiler at $(HIPCXX). Is ROCm installed? (make ROCM=/path/to/rocm, or GPU=none to build without AMD)"; exit 1; }
	$(HIPCXX) $(HIPFLAGS) $(WITH) -MMD -MP -c $< -o $@

# ---- NVIDIA: PTX, which the driver translates for the card when kira starts
# Twice: for all cards, and for those from Ampere on (sm_80), whose tensor cores multiply matrices.
CUDAARCH ?= sm_60
build/kernels.ptx: PTXARCH := $(CUDAARCH)
build/kernels80.ptx: PTXARCH := sm_80 --cuda-feature=+ptx70
build/kernels.ptx build/kernels80.ptx: src/gpu_cuda_kernels.cpp build/config
	@$(CUDACXX) --print-targets 2>/dev/null | grep -q nvptx64 || { echo "$(CUDACXX) is not a clang that knows NVIDIA cards. Is clang installed? (make CUDACXX=/path/to/clang++, or CUDA=no to build without NVIDIA)"; exit 1; }
	$(CUDACXX) -x cuda --cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=$(PTXARCH) -std=c++17 -O3 -Wall -MMD -MP -MF $(@:.ptx=.d) -MT $@ -S $< -o $@
build/gpu_cuda.o: src/gpu_cuda.cpp build/kernels.ptx build/kernels80.ptx build/config
	$(CXX) $(FLAGS) $(WITH) -MMD -MP -c $< -o $@

# ---- everything else
build/cpu_kernels.o build/emu/cpu_kernels.o: FLAGS += -O3
build/%.o: src/%.cpp build/config
	$(CXX) $(FLAGS) $(WITH) -MMD -MP -c $< -o $@
build/wuffs.o: third_party/wuffs/config.c third_party/wuffs/wuffs-v0.4.c build/config
	$(CC) -O2 -w -c $< -o $@
emu: kira-emu
kira-emu: $(EMU)
	$(CXX) -o $@ $^ -lpthread -ldl
build/emu/%.o: src/%.cpp build/config
	$(CXX) $(FLAGS) -MMD -MP -c $< -o $@

# ---- tests
TESTS   := t_cpu t_quant t_moe t_chat t_anthropic t_picture
build/tests/%: tests/%.cpp $(filter-out build/emu/main.o,$(EMU)) build/config
	@mkdir -p build/tests
	$(CXX) $(FLAGS) -o $@ $< $(filter-out build/emu/main.o,$(EMU)) -lpthread -ldl
check: $(TESTS:%=build/tests/%) build/tests/mkwide
	build/tests/mkwide build/tests/small.gguf small
	build/tests/mkwide build/tests/small-f32.gguf small f32
	build/tests/t_cpu
	build/tests/t_quant build/tests/small.gguf build/tests/small-f32.gguf
	build/tests/t_moe build/tests/small.gguf
	build/tests/t_chat build/tests/small.gguf parse
	build/tests/t_anthropic build/tests/small.gguf
	build/tests/t_picture build/tests/small.gguf

# changes when the settings do, so that nothing stays behind that was built with others
CONFIG  := $(FLAGS) $(WITH) | $(GPU) $(HIPEXTRA) | $(CUDA) $(CUDAARCH) | $(CXX) $(HIPCXX) $(CUDACXX)
build/config: Makefile FORCE
	@mkdir -p build/emu
	@echo '$(CONFIG)' | cmp -s - $@ || echo '$(CONFIG)' > $@
help:
	@sed -n '/^#/!q; s/^# make/make/p' Makefile
clean:
	rm -rf build kira kira-emu
FORCE:
.PHONY: emu check clean help FORCE
-include $(wildcard build/*.d build/emu/*.d)
