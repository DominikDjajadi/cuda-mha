# Benchmarks

These files accompany the CUDA MHA implementation in `../src/`. Run the commands from the project root.

## Requirements

- Linux, NVIDIA GPU and driver, CUDA toolkit with cuBLAS (original CUDA 11.7, RTX 2080 / SM 7.5).
- GCC/G++ 11 (override `HOST_CXX` in make if necessary).
- CUDA-enabled PyTorch for Python comparisons (SDPA experiment used PyTorch 2.5.1+cu121). Use a PyTorch installation compatible with the GPU and driver.

## Build and quick checks

```sh
make
make validate
./build/bench_mha 1024 256 8 30
python3 benchmarks/bench_workspace_s34.py 1024 256 8 60 --lib build/libmha.so
python3 benchmarks/bench_sdpa.py 1024 256 8 60 --lib build/libmha.so --group persistent
```

The Makefile enables the final in-place and hybrid softmax configuration, with no register cap or fast-math. It expects the four CUDA implementation files and their headers in `src/`. Native timing includes workspace allocation and deallocation; Python timing compares allocated and/or reused workspaces against unfused PyTorch. The Python scripts also perform elementwise correctness checks, including repeated inputs, zero inputs, and NaN-prefilled output buffers. SDPA reports the selected PyTorch backend; verify it is the memory-efficient backend when reproducing the reported experiment.

## Full benchmark suites

```sh
bash benchmarks/run_benchmarks.sh library
bash benchmarks/run_benchmarks.sh sdpa
bash benchmarks/run_benchmarks.sh native
```

Workload lists are recovered from the final archived timing filenames. The library suite includes 37 shapes (the largest is run in separate allocation modes), the native suite 11, and the SDPA suite 10. Logs go to `benchmark_results/`. The full suites may be expensive; use the quick checks first.

## Files and provenance

- `bench_mha.cu`: original native benchmark driver.
- `s34_bridge.cu`: original cuBLAS/Python bridge, with includes adjusted for `src/`.
- `bench_workspace_s34.py`: original final library timing and validation driver.
- `bench_sdpa.py`: original supplementary SDPA comparison driver.
- `naive_mha.cu`: **reconstructed**, not an exact historical snapshot. It reuses archived naive GEMM, warp softmax, scaling, and pack/unpack kernels, with sequential head execution and allocation-inclusive timing. Replace with your exact original baseline if available; its timing need not match the reported historical binary.
- `run_benchmarks.sh`, workload lists, and root Makefile: newly assembled reproduction helpers.

These files reproduce the main final comparisons in design, not every intermediate optimization experiment. CUDA compilation and GPU tests are required on the target machine after integrating with the cleaned source tree. The packaging pass did not rerun GPU tests. AI-assisted benchmark/support code should be attributed in accordance with the course policy.
