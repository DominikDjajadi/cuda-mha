#include "matmul.cuh"
#include "softmax.cuh"
#include "attention.cuh"
#include <cstdio>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cuda.h>
#include <cmath>
#include "cuda_utils.cuh"
#include "mha.cuh"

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

void allocate_workspace(
    MHAWorkspace& ws, int N, int D, int H
) {

    if (N <= 0 || D <= 0 || H <= 0 || D % H != 0) {
        fprintf(stderr, "Invalid workspace dimensions\n");
        std::abort();
    }

    if (ws.storage != nullptr) {
        fprintf(stderr, "Workspace already allocated\n");
        std::abort();
    }

    size_t matrixSize = (size_t)N * D;
    size_t scoreSize = (size_t)H * N * N;

    #ifdef IN_PLACE_SOFTMAX
    size_t totalSize = 8 * matrixSize + scoreSize;
    #else
    size_t totalSize = 8 * matrixSize + 2 * scoreSize;
    #endif

    CUDA_CHECK(cudaMalloc(
        &ws.storage, totalSize * sizeof(float)
    ));

    float* ptr = ws.storage;

    ws.Q = ptr;
    ptr += matrixSize;

    ws.K = ptr;
    ptr += matrixSize;

    ws.V = ptr;
    ptr += matrixSize;

    ws.Q_packed = ptr;
    ptr += matrixSize;

    ws.K_packed = ptr;
    ptr += matrixSize;

    ws.V_packed = ptr;
    ptr += matrixSize;

    ws.headOut = ptr;
    ptr += matrixSize;

    ws.concat = ptr;
    ptr += matrixSize;

    ws.scores = ptr;
    ptr += scoreSize;

    #ifdef IN_PLACE_SOFTMAX
    ws.probs = ws.scores;
    #else
    ws.probs = ptr;
    #endif

    ws.N = N;
    ws.D = D;
    ws.H = H;
}

void free_workspace(MHAWorkspace& ws) {
    CUDA_CHECK(cudaFree(ws.storage));
    ws = MHAWorkspace{};
}

void MHA_forward(
    const float* X, const float* WQ, const float* WK, 
    const float* WV, const float* WO, float* output, int N, int D, int H, MHAWorkspace& ws
) {

    if (ws.storage == nullptr ||
        ws.N != N || ws.D != D || ws.H != H) {
        fprintf(stderr, "Incompatible MHA workspace\n");
        std::abort();
    }

    if (N <= 0 || D <= 0 || H <= 0 || D % H != 0) {
        fprintf(stderr, "Invalid MHA dimensions\n");
        return;
    }
    // Allocate memory for Q, K, V
    float* Q = ws.Q;
    float* K = ws.K;
    float* V = ws.V;

    dim3 blockSize((GEMM_TILE_N + GEMM_R_N - 1) / GEMM_R_N, (GEMM_TILE_M + GEMM_R_M - 1) / GEMM_R_M);

    dim3 gridSize(
        (D + GEMM_TILE_N - 1) / GEMM_TILE_N,
        (N + GEMM_TILE_M - 1) / GEMM_TILE_M,
        GEMM_SPLIT_K * 1 // For batched matmul, we can use the third dimension for batching. Here, we have only one batch, so it's 1.
    );
    
    if constexpr(GEMM_SPLIT_K > 1) {
        // If we are splitting K, we need to zero out the output before accumulation
        cudaMemset(Q, 0, static_cast<size_t>(N) * D * sizeof(float));
        cudaMemset(K, 0, static_cast<size_t>(N) * D * sizeof(float));
        cudaMemset(V, 0, static_cast<size_t>(N) * D * sizeof(float));
    }

    // Compute Q = X * WQ
    tiled_batched_matmul_kernel<
        false, 
        GEMM_TILE_M, GEMM_TILE_N, GEMM_TILE_K, 
        GEMM_R_N, GEMM_R_M, GEMM_SPLIT_K
    ><<<gridSize, blockSize>>>(
        X, WQ, Q, N, D, D
    );

    // Compute K = X * WK
    tiled_batched_matmul_kernel<
        false, 
        GEMM_TILE_M, GEMM_TILE_N, GEMM_TILE_K, 
        GEMM_R_N, GEMM_R_M, GEMM_SPLIT_K
    ><<<gridSize, blockSize>>>(
        X, WK, K, N, D, D
    );

    // Compute V = X * WV
    tiled_batched_matmul_kernel<
        false, 
        GEMM_TILE_M, GEMM_TILE_N, GEMM_TILE_K, 
        GEMM_R_N, GEMM_R_M, GEMM_SPLIT_K
    ><<<gridSize, blockSize>>>(
        X, WV, V, N, D, D
    );

    int d_h = D / H; // Dimension of each head

    //pack into seperate heads
    float* Q_packed = ws.Q_packed;
    float* K_packed = ws.K_packed;
    float* V_packed = ws.V_packed;

    int numElements = N * D;
    constexpr int PACK_THREADS = 256;
    int numBlocks = (numElements + PACK_THREADS - 1) / PACK_THREADS;

    pack<<<numBlocks, PACK_THREADS>>>(Q, Q_packed, N, D, H);
    pack<<<numBlocks, PACK_THREADS>>>(K, K_packed, N, D, H);
    pack<<<numBlocks, PACK_THREADS>>>(V, V_packed, N, D, H);

    // Compute attention for each head
    float* output_packed = ws.headOut;
    
    //#ifdef BATCHED_HEADS
    batched_attention_forward(
        Q_packed, K_packed, V_packed,
        output_packed, N, d_h, H,
        ws.scores, ws.probs
    );
    // #else
    //     for (int h = 0; h < H; ++h) {
    //         attention_forward(
    //             Q_packed + h * N * d_h,
    //             K_packed + h * N * d_h,
    //             V_packed + h * N * d_h,
    //             output_packed + h * N * d_h,
    //             N, d_h
    //         );
    //     }
    // #endif

    // Unpack the output
    float* output_unpacked = ws.concat;
    unpack<<<numBlocks, PACK_THREADS>>>(output_packed, output_unpacked, N, D, H);

    // Compute final output = output_unpacked * WO

    if constexpr(GEMM_SPLIT_K > 1) {
        // If we are splitting K, we need to zero out the output before accumulation
        cudaMemset(output, 0, static_cast<size_t>(N) * D * sizeof(float));
    }

    tiled_batched_matmul_kernel<
        false, 
        GEMM_TILE_M, GEMM_TILE_N, GEMM_TILE_K,
        GEMM_R_N, GEMM_R_M, GEMM_SPLIT_K
    ><<<gridSize, blockSize>>>(
        output_unpacked, WO, output, N, D, D
    );
}

void MHA_forward(
    const float* X, const float* WQ, const float* WK, 
    const float* WV, const float* WO, float* output, int N, int D, int H
) {
    MHAWorkspace ws;
    allocate_workspace(ws, N, D, H);
    MHA_forward(X, WQ, WK, WV, WO, output, N, D, H, ws);
    free_workspace(ws);
}