#include "matmul.cuh"
#include "softmax.cuh"
#include "attention.cuh"
#include <cstdio>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cuda.h>
#include <cmath>

/*
Rearrange [N, D] -> [H, N, D/H]
*/
__global__ void pack(const float* input, float* output, int N, int D, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * D) {
        int n = idx / D;
        int d = idx % D;
        int h = d / (D / H);
        int d_h = d % (D / H);
        output[h * N * (D / H) + n * (D / H) + d_h]
            = input[n * D + d];
    }
}

/*
Rearrange [H, N, D/H] -> [N, D]
*/
__global__ void unpack(const float* input, float* output, int N, int D, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * D) {
        int n = idx / D;
        int d = idx % D;
        int h = d / (D / H);
        int d_h = d % (D / H);
        output[n * D + d] = input[h * N * (D / H) + n * (D / H) + d_h];
    }
}

void MHA_forward(
    const float* X, const float* WQ, const float* WK, 
    const float* WV, const float* WO, float* output, int N, int D, int H
) {

    if (N <= 0 || D <= 0 || H <= 0 || D % H != 0) {
        fprintf(stderr, "Invalid MHA dimensions\n");
        return;
    }
    // Allocate memory for Q, K, V
    float* Q;
    float* K;
    float* V;
    cudaMalloc(&Q, N * D * sizeof(float));
    cudaMalloc(&K, N * D * sizeof(float));
    cudaMalloc(&V, N * D * sizeof(float));

    dim3 blockSize(16, 16);

    dim3 gridSize(
        (D + blockSize.x - 1) / blockSize.x,
        (N + blockSize.y - 1) / blockSize.y
    );

    // Compute Q = X * WQ
    matmul_kernel<<<gridSize, blockSize>>>(X, WQ, Q, N, D, D);

    // Compute K = X * WK
    matmul_kernel<<<gridSize, blockSize>>>(X, WK, K, N, D, D);

    // Compute V = X * WV
    matmul_kernel<<<gridSize, blockSize>>>(X, WV, V, N, D, D);

    int d_h = D / H; // Dimension of each head

    //pack into seperate heads
    float* Q_packed;
    float* K_packed;
    float* V_packed;
    cudaMalloc(&Q_packed, H * N * d_h * sizeof(float));
    cudaMalloc(&K_packed, H * N * d_h * sizeof(float));
    cudaMalloc(&V_packed, H * N * d_h * sizeof(float));

    int numElements = N * D;
    int numBlocks = (numElements + blockSize.x - 1) / blockSize.x;
    pack<<<numBlocks, blockSize.x>>>(Q, Q_packed, N, D, H);
    pack<<<numBlocks, blockSize.x>>>(K, K_packed, N, D, H);
    pack<<<numBlocks, blockSize.x>>>(V, V_packed, N, D, H);

    // Compute attention for each head
    float* output_packed;
    cudaMalloc(&output_packed, H * N * d_h * sizeof(float));
    for (int h = 0; h < H; ++h) {
        float* Q_h = Q_packed + h * N * d_h;
        float* K_h = K_packed + h * N * d_h;
        float* V_h = V_packed + h * N * d_h;
        float* output_h = output_packed + h * N * d_h;
        attention_forward(Q_h, K_h, V_h, output_h, N, d_h);
    }

    // Unpack the output
    float* output_unpacked;
    cudaMalloc(&output_unpacked, N * D * sizeof(float));
    unpack<<<numBlocks, blockSize.x>>>(output_packed, output_unpacked, N, D, H);

    // Compute final output = output_unpacked * WO
    matmul_kernel<<<gridSize, blockSize>>>(output_unpacked, WO, output, N, D, D);

    // Free allocated memory
    cudaFree(Q);
    cudaFree(K);
    cudaFree(V);
    cudaFree(Q_packed);
    cudaFree(K_packed);
    cudaFree(V_packed);
    cudaFree(output_packed);
    cudaFree(output_unpacked);
}