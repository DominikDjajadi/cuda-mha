#include "matmul.cuh"
#include "softmax.cuh"
#include <cstdio>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cuda.h>
#include <cmath>
#include "cuda_utils.cuh"

#define NUM_THREADS 256

template <
    int TM,
    int TN,
    int TK,
    int RN,
    int RM,
    int SK,
    int PA = GEMM_PAD_A,
    int PB = GEMM_PAD_B
>
void launch_pv(
    const float* P,
    const float* V,
    float* output,
    int N,
    int d_h,
    int H
) {
    dim3 blockSize(
        TN / RN,
        TM / RM
    );

    dim3 outGrid(
        (d_h + TN - 1) / TN,
        (N + TM - 1) / TM,
        H * SK
    );

    if constexpr (SK > 1) {
        cudaMemset(
            output, 0,
            static_cast<size_t>(H) * N * d_h * sizeof(float)
        );
    }

    tiled_batched_matmul_kernel<
        false, TM, TN, TK,
        RN, RM, SK, PA, PB
    ><<<outGrid, blockSize>>>(
        P, V, output, N, N, d_h
    );
}

__global__ void scale_kernel(float* A, float scale, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        A[idx] *= scale;
    }
}

void attention_forward(const float* Q, const float* K, const float* V, float* output, int N, int K_dim) {
    // Step 1: Compute QK^T
    float* QK;
    CUDA_CHECK(cudaMalloc(&QK, N * N * sizeof(float)));
    dim3 blockSize(GEMM_TILE_M, GEMM_TILE_N);
    dim3 scoreGrid((N + blockSize.x - 1) / blockSize.x, (N + blockSize.y - 1) / blockSize.y);
    dim3 outGrid((K_dim + blockSize.x - 1) / blockSize.x, (N + blockSize.y - 1) / blockSize.y);
    matmul_transpose_kernel<<<scoreGrid, blockSize>>>(Q, K, QK, N, K_dim, N);

    // Step 2: Scale by sqrt(M)
    float scale = 1.0f / sqrtf(static_cast<float>(K_dim));
    int numElements = N * N;
    int numBlocks = (numElements + NUM_THREADS - 1) / NUM_THREADS;
    scale_kernel<<<numBlocks, NUM_THREADS>>>(QK, scale, numElements);

    // Step 3: Apply softmax
    float* softmax_output;
    CUDA_CHECK(cudaMalloc(&softmax_output, static_cast<size_t>(N) * N * sizeof(float)));
    int threadsPerBlock = 256;
    int warpsPerBlock = threadsPerBlock / 32;
    int blocks = (N + warpsPerBlock - 1) / warpsPerBlock;

    softmax_kernel<<<blocks, threadsPerBlock>>>(
        QK, softmax_output, N
    );
    // Step 4: Compute softmax(QK^T)V
    matmul_kernel<<<outGrid, blockSize>>>(softmax_output, V, output, N, N, K_dim);

    // Free temporary memory
    cudaFree(QK);
    cudaFree(softmax_output);
}

//Makes use of the batched matmul and softmax kernels to compute attention for multiple heads in parallel
void batched_attention_forward(
    const float* Q, const float* K, const float* V,
    float* output, int N, int K_dim, int H
) {
    // Step 1: Compute QK^T
    float* QK;
    CUDA_CHECK(cudaMalloc(&QK, static_cast<size_t>(H) * N * N * sizeof(float)));
    dim3 blockSize((GEMM_TILE_N + GEMM_R_N - 1) / GEMM_R_N, (GEMM_TILE_M + GEMM_R_M - 1) / GEMM_R_M);
    dim3 scoreGrid(
        (N + GEMM_TILE_N - 1) / GEMM_TILE_N,
        (N + GEMM_TILE_M - 1) / GEMM_TILE_M,
        H
    );

    dim3 outGrid(
        (K_dim + GEMM_TILE_N - 1) / GEMM_TILE_N,
        (N + GEMM_TILE_M - 1) / GEMM_TILE_M,
        H * GEMM_SPLIT_K
    );
    tiled_batched_matmul_kernel<true, 
        GEMM_TILE_M, GEMM_TILE_N, GEMM_TILE_K,
        GEMM_R_N, GEMM_R_M, 1 // No need for SPLIT_K here... enough blocks get launched as is
    ><<<scoreGrid, blockSize>>>(
        Q, K, QK, N, K_dim, N
    );

    // Step 2: Scale by sqrt(M)
    float scale = 1.0f / sqrtf(static_cast<float>(K_dim));
    // int numElements = H * N * N;
    // int numBlocks = (numElements + NUM_THREADS - 1) / NUM_THREADS;
    // scale_kernel<<<numBlocks, NUM_THREADS>>>(QK, scale, numElements);

    // Step 3: Apply softmax
    float* softmax_output;
    CUDA_CHECK(cudaMalloc(&softmax_output, static_cast<size_t>(H) * N * N * sizeof(float)));
    int threadsPerBlock = 256;
    int warpsPerBlock = threadsPerBlock / 32;
    int blocks = (H * N + warpsPerBlock - 1) / warpsPerBlock;

    
    #ifndef IN_PLACE_SOFTMAX
    CUDA_CHECK(cudaMalloc(&softmax_output, static_cast<size_t>(H) * N * N * sizeof(float)));
    #else
    softmax_output = QK;
    #endif
    #ifndef HYBRID_SOFTMAX
    batched_softmax_kernel<<<blocks, threadsPerBlock>>>(
        QK, softmax_output, N, H, scale
    );
    #else
    if (N < 512 || N > 4096) {
        online_softmax_kernel<<<blocks, threadsPerBlock>>>(
            QK, softmax_output, N, H, scale
        );
    } else if (N == 512) {
        register_batched_softmax_kernel<256, 2>
            <<<H * N, threadsPerBlock>>>(QK, softmax_output, N, H, scale);
    } else if (N <= 1024) {
        register_batched_softmax_kernel<256, 4>
            <<<H * N, threadsPerBlock>>>(QK, softmax_output, N, H, scale);
    } else if (N <= 2048) {
        register_batched_softmax_kernel<256, 8>
            <<<H * N, threadsPerBlock>>>(QK, softmax_output, N, H, scale);
    } else if (N <= 4096) {
        register_batched_softmax_kernel<256, 16>
            <<<H * N, threadsPerBlock>>>(QK, softmax_output, N, H, scale);
    } 
    #endif


    // Step 4: Compute softmax(QK^T)V
    constexpr int SK = GEMM_SPLIT_K;

    if (K_dim <= 4) {
        launch_pv<64, 4, 16, 1, 4, SK, 1, 0>(
            softmax_output, V, output, N, K_dim, H
        );
    } else if (K_dim <= 8) {
        launch_pv<64, 8, 16, 1, 4, SK, 1, 0>(
            softmax_output, V, output, N, K_dim, H
        );
    } else if (K_dim <= 16) {
        launch_pv<64, 16, 16, 1, 4, SK, 0, 0>(
            softmax_output, V, output, N, K_dim, H
        );
    } else if (K_dim <= 32) {
        launch_pv<64, 32, 16, 2, 4, SK, 0, 2>(
            softmax_output, V, output, N, K_dim, H
        );
    } else {
        launch_pv<
            GEMM_TILE_M, GEMM_TILE_N, GEMM_TILE_K,
            GEMM_R_N, GEMM_R_M, SK
        >(
            softmax_output, V, output, N, K_dim, H
        );
    }

    // Free temporary memory
    #ifndef IN_PLACE_SOFTMAX
    cudaFree(softmax_output);
    #endif
    cudaFree(QK);
}