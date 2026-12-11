# CUDA Multi-Head Attention

15-418/618 Fall 2026 Final Project  
Dominik Djajadi

## Overview

A CUDA C++ implementation of the forward pass of dense multi-head attention (MHA) in FP32. This project investigates how workload dimensions, operand reuse, memory traffic, and GPU work distribution influence performance on an NVIDIA RTX 2080.

The implementation incorporates shared memory tiling, register blocking, Split-K parallelism, software pipelining, vectorized memory accesses, adaptive PV tiling, workload-dependent softmax, and persistent workspace reuse.

## Repository Structure

- `src/` — CUDA implementation and header files.
- `benchmarks/` — Benchmark drivers, reference implementations, and correctness validation.
- `Makefile` — Build configuration for the final implementation.
- `package_submission.sh` — Source code packaging script.

## Requirements

- NVIDIA GPU with CUDA support
- CUDA Toolkit 11.7
- GCC 11
- Python 3 and CUDA-enabled PyTorch for library comparisons
- cuBLAS

The implementation was developed and evaluated on an NVIDIA RTX 2080 (compute capability 7.5).

## Building

From the project root, run:

```bash
make
```

The default build configuration enables workload-dependent softmax and in-place softmax, targeting the final configuration described in the report.

## Running Benchmarks

Run the native CUDA benchmark:

```bash
./build/bench_mha 1024 256 8 30
```

Compare against hybrid cuBLAS and unfused PyTorch:

```bash
python3 benchmarks/bench_workspace_s34.py 1024 256 8 60 --lib build/libmha.so
```

Compare against PyTorch SDPA:

```bash
python3 benchmarks/bench_sdpa.py 1024 256 8 60 --lib build/libmha.so --group persistent
```

Run correctness validation:

```bash
make validate
```

The benchmark arguments specify the sequence length, embedding dimension, number of attention heads, and number of timed repetitions, respectively.

Additional benchmark instructions and workload configurations are provided in `benchmarks/`.

## Results

The final implementation achieves up to a 10.65× speedup over naive CUDA. Its performance relative to optimized libraries depends on workload dimensions, with projection throughput and quadratic attention intermediate traffic constituting the primary remaining limitations.

## Project Website

https://dominikdjajadi.github.io/cuda-mha-15418-site/

## AI Assistance

AI was used for the final submission, i.e. generating the Makefile, as well as the benchmark commmands, as I moved the timing code from an untracked... very messy folder into an organized format with it. 

The project website contains the proposal, milestone, and final report.