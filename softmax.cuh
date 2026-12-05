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