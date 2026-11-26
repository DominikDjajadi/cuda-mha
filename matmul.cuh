#include <cstdio>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cuda.h>
#include <cmath>

__global__ void matmul_kernel(
    const float* A, const float* B, float* C,
    int N, int M, int K
);

__global__ void transpose_kernel(
    const float* A, float* B, int N, int M
);

__global__ void matmul_transpose_kernel(
    const float* A, const float* B, float* C,
    int N, int M, int K
);

__global__ void batched_matmul_kernel(
    const float* A, const float* B, float* C,
    int N, int M, int K
);

__global__ void batched_matmul_transpose_kernel(
    const float* A, const float* B, float* C,
    int N, int M, int K
);