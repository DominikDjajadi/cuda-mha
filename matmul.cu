#include <cstdio>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cuda.h>

/*
Matrix multiplication kernel

We assume A = N x M, B = M x K, C = N x K
*/
__global__ void matmul_kernel(const float* A, const float* B, float* C, int N, int M, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < K) {
        float sum = 0.0f;
        for (int off = 0; off < M; off++) {
            sum += A[row * M + off] * B[off * K + col];
        }
        C[row * K + col] = sum;
    }
}

__global__ void transpose_kernel (const float* A, float* B, int N, int M) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < M) {
        B[col * N + row] = A[row * M + col];
    }
}


/*
Matrix multiplication AB^T, where A = N x M, B = K x M, C = N x K
*/
__global__ void matmul_transpose_kernel(const float* A, const float* B, float* C, int N, int M, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < K) {
        float sum = 0.0f;
        for (int off = 0; off < M; off++) {
            sum += A[row * M + off] * B[col * M + off];
        }
        C[row * K + col] = sum;
    }
}

__global__ void batched_matmul_kernel(const float* A, const float* B, float* C, int N, int M, int K) {
    int batch = blockIdx.z;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < K) {
        float sum = 0.0f;
        for (int off = 0; off < M; off++) {
            sum += A[batch * N * M + row * M + off] * B[batch * M * K + off * K + col];
        }
        C[batch * N * K + row * K + col] = sum;
    }
}

/*
For our head-level parallelism,
we assume A = B = C = batch x N x M, and we compute C[i] = A[i] * B[i]^T for each i in [0, batch)
*/
__global__ void batched_matmul_transpose_kernel(
    const float* A, const float* B, float* C, int N, int M, int K
) {
    int batch = blockIdx.z;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < K) {
        float sum = 0.0f;
        for (int off = 0; off < M; off++) {
            sum += A[batch * N * M + row * M + off] * B[batch * K * M + col * M + off];
        }
        C[batch * N * K + row * K + col] = sum;
    }
}