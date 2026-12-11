NVCC ?= nvcc
HOST_CXX ?= g++-11
ARCH ?= sm_75
PYTHON ?= python3
NVCCFLAGS ?= -O2 -std=c++17
COMMON := -ccbin $(HOST_CXX) -arch=$(ARCH) $(NVCCFLAGS) -Isrc
FINAL_DEFS := -DBATCHED_HEADS -DHYBRID_SOFTMAX -DIN_PLACE_SOFTMAX \
    -DGEMM_TILE_M=64 -DGEMM_TILE_N=64 -DGEMM_TILE_K=16 \
    -DGEMM_R_M=8 -DGEMM_R_N=4 -DGEMM_PAD_A=0 -DGEMM_PAD_B=2 -DGEMM_SPLIT_K=4 \
    -DQK_TILE_M=64 -DQK_TILE_N=64 -DQK_TILE_K=16 \
    -DQK_R_M=4 -DQK_R_N=4 -DQK_PAD_A=0 -DQK_PAD_B=2
SRC := src/mha.cu src/attention.cu src/matmul.cu src/softmax.cu
HEADERS := $(wildcard src/*.cuh)
B := benchmarks
BUILD := build

.PHONY: all native naive library validate clean
all: native library
native: $(BUILD)/bench_mha
naive: $(BUILD)/bench_naive
library: $(BUILD)/libmha.so

$(BUILD):
	mkdir -p $@

$(BUILD)/bench_mha: $(SRC) $(HEADERS) $(B)/bench_mha.cu Makefile | $(BUILD)
	$(NVCC) $(COMMON) $(FINAL_DEFS) $(SRC) $(B)/bench_mha.cu -o $@

$(BUILD)/bench_naive: $(B)/naive_mha.cu $(B)/bench_mha.cu $(HEADERS) Makefile | $(BUILD)
	$(NVCC) $(COMMON) $(B)/naive_mha.cu $(B)/bench_mha.cu -o $@

$(BUILD)/libmha.so: $(SRC) $(HEADERS) $(B)/s34_bridge.cu Makefile | $(BUILD)
	$(NVCC) $(COMMON) $(FINAL_DEFS) -shared -Xcompiler -fPIC $(SRC) $(B)/s34_bridge.cu -lcublas -o $@

validate: library
	$(PYTHON) $(B)/bench_workspace_s34.py 129 264 8 1 --lib $(BUILD)/libmha.so --validate-only

clean:
	rm -rf $(BUILD)
