#pragma once
#include "matmul.cuh"
#include "softmax.cuh"
#include <cstdio>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cuda.h>
#include <cmath>

void attention_forward(
    const float* Q, const float* K, const float* V, 
    float* output, int N, int K_dim
);

void batched_attention_forward(
    const float* Q, const float* K, const float* V, 
    float* output, int N, int K_dim, int H,
    float* QK, float* softmax_output
);