#pragma once
#include <cstdio>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cuda.h>
#include <cmath>

__global__ void naive_softmax_kernel(
    const float* A, float* B, int N
);

__global__ void softmax_kernel(
    const float* A, float* B, int N
);

__global__ void batched_softmax_kernel(
    const float* A, float* B, int N, int H, float scalar
);

template <int BLOCK_THREADS, int ITEMS_PER_THREAD>
__global__ void register_batched_softmax_kernel(
    const float* A, float* B, int N, int H, float scalar
);

__global__ void online_softmax_kernel(
    const float* A, float* B, int N, int H, float scalar
);