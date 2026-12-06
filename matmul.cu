#include <cstdio>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cuda.h>
#include "matmul.cuh"

/*
Matrix multiplication kernel

We assume A = N x M, B = M x K, C = N x K
*/
__global__ void matmul_kernel(const float* A, const float* B, float* C, int N, int M, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < K) {
        float sum = 0.0f;
        for (int off = 0; off < M; ++off) {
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
        for (int off = 0; off < M; ++off) {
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
        for (int off = 0; off < M; ++off) {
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
        for (int off = 0; off < M; ++off) {
            sum += A[batch * N * M + row * M + off] * B[batch * K * M + col * M + off];
        }
        C[batch * N * K + row * K + col] = sum;
    }
}


/*
Templating, where:

TRANSPOSE_B means whether we calculate AB or AB^T

Note: For OUR PROGRAM's sake, we assume that blockDim.x = TILE_N / R_N, where
R_N is the register tile dimension (To be implemented).
This allows us to simplify (TILE_K + blockDim.x - 1) into a compile-time constant. Yes this took me 3 hours to figure out.

Also note: A is M * K, B is K * N, C is M * N
Therefore, M is numRows, K is reducDim, N is numCols
*/
template <
    bool TRANSPOSE_B,
    int TILE_M,
    int TILE_N,
    int TILE_K,
    int R_N,
    int R_M
>
__global__ void tiled_batched_matmul_kernel(
    const float* A, const float* B, float* C, int numRows, int reducDim, int numCols
) {
    __shared__ float tileA[TILE_M][TILE_K];
    __shared__ float tileB[TILE_K][TILE_N];

    int batch = blockIdx.z;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    int blockX = TILE_N / R_N; //Equivalent blockDim.x
    int blockY = TILE_M / R_M; //Equivalent blockDim.y

    float sum[R_N][R_M] = {0.0f};
    // Calculate the number of reductions needed in each dimension
    int numReducsX = (TILE_K + blockX - 1) / blockX;
    int numReducsY = (TILE_K + blockY - 1) / blockY;

    for (int t = 0; t < (reducDim + TILE_K - 1) / TILE_K; ++t) {

        for (int reduc = 0; reduc < numReducsX; ++reduc) {
            int k_loc = reduc * blockX + threadIdx.x;
            int aCol = t * TILE_K + k_loc;
            if (k_loc >= TILE_K) {
                continue;
            }
            if (row < numRows && aCol < reducDim) {
                tileA[threadIdx.y][k_loc] = A[batch * numRows * reducDim + row * reducDim + aCol];
            } else {
                tileA[threadIdx.y][k_loc] = 0.0f;
            }
        }

        if constexpr (TRANSPOSE_B) {
            for (int reduc = 0; reduc < numReducsX; ++reduc) {
                int k_loc = reduc * blockX + threadIdx.x;
                int bRow = blockIdx.x * TILE_N + threadIdx.y;
                int bCol = t * TILE_K + k_loc;

                if (k_loc >= TILE_K) {
                    continue;
                }

                if (bRow < numCols && bCol < reducDim) {
                    tileB[k_loc][threadIdx.y] =
                        B[batch * numCols * reducDim + bRow * reducDim + bCol];
                } else {
                    tileB[k_loc][threadIdx.y] = 0.0f;
                }
            }
        } else {
            for (int reduc = 0; reduc < numReducsY; ++reduc) {
                int k_loc = reduc * blockY + threadIdx.y;
                int bRow = t * TILE_K + k_loc;
                int bCol = col;

                if (k_loc >= TILE_K) {
                    continue;
                }

                if (bRow < reducDim && bCol < numCols) {
                    tileB[k_loc][threadIdx.x] = B[batch * reducDim * numCols + bRow * numCols + bCol];
                } else {
                    tileB[k_loc][threadIdx.x] = 0.0f;
                }
            }
        }

        __syncthreads();

        for (int i = 0; i < TILE_K; ++i) {
            sum[0][0] += tileA[threadIdx.y][i] * tileB[i][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < numRows && col < numCols) {
        C[batch * numRows * numCols
        + row * numCols + col] = sum[0][0];
    }
}    

template __global__ void tiled_batched_matmul_kernel<false, 16, 16, 16>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 16, 16, 16>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<false, 16, 16, 32>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 16, 16, 32>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<false, 32, 32, 16>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 32, 32, 16>(
    const float*, const float*, float*, int, int, int
);