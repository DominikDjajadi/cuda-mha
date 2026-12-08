#pragma once
#include <cstdio>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cuda.h>
#include <cmath>

#ifndef GEMM_TILE_K
#define GEMM_TILE_K 16
#endif

#ifndef GEMM_TILE_M
#define GEMM_TILE_M 32
#endif

#ifndef GEMM_TILE_N
#define GEMM_TILE_N 32
#endif

#ifndef GEMM_R_N
#define GEMM_R_N 2
#endif

#ifndef GEMM_R_M
#define GEMM_R_M 2
#endif

#ifndef GEMM_PAD_A
#define GEMM_PAD_A 0
#endif

#ifndef GEMM_PAD_B
#define GEMM_PAD_B 0
#endif

#ifndef GEMM_SPLIT_K
#define GEMM_SPLIT_K 1
#endif

#ifndef QK_TILE_M
#define QK_TILE_M 64
#endif

#ifndef QK_TILE_N
#define QK_TILE_N 64
#endif

#ifndef QK_TILE_K
#define QK_TILE_K 16
#endif

#ifndef QK_R_M
#define QK_R_M 4
#endif

#ifndef QK_R_N
#define QK_R_N 4
#endif

#ifndef QK_PAD_A
#define QK_PAD_A GEMM_PAD_A
#endif

#ifndef QK_PAD_B
#define QK_PAD_B GEMM_PAD_B
#endif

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

template <
    bool TRANSPOSE_B,
    int TILE_M,
    int TILE_N,
    int TILE_K,
    int R_N = 1,
    int R_M = 1,
    int SPLIT_K = 1,
    int PAD_A = GEMM_PAD_A,
    int PAD_B = GEMM_PAD_B
>
__global__ void tiled_batched_matmul_kernel(
    const float* A,
    const float* B,
    float* C,
    int N, int M, int K
);