#pragma once
#include "matmul.cuh"
#include "softmax.cuh"
#include "attention.cuh"
#include <cstdio>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cuda.h>
#include <cmath>
#include "cuda_utils.cuh"

struct MHAWorkspace {

    float* storage = nullptr;

    float* Q = nullptr;
    float* K = nullptr;
    float* V = nullptr;

    float* Q_packed = nullptr;
    float* K_packed = nullptr;
    float* V_packed = nullptr;

    float* scores = nullptr;
    float* probs = nullptr;
    float* headOut = nullptr;
    float* concat = nullptr;

    int N = 0;
    int D = 0;
    int H = 0;
};

void MHA_forward(
    const float* X, const float* WQ, const float* WK, 
    const float* WV, const float* WO, float* output, int N, int D, int H
);

void MHA_forward(
    const float* X, const float* WQ, const float* WK, 
    const float* WV, const float* WO, float* output, int N, int D, int H, MHAWorkspace& ws
);

void allocate_workspace(
    MHAWorkspace& ws, int N, int D, int H
);

void free_workspace(MHAWorkspace& ws);