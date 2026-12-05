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

*/
template <
    bool TRANSPOSE_B,
    int TILE_M,
    int TILE_N,
    int TILE_K
>
__global__ void tiled_batched_matmul_kernel(
    const float* A, const float* B, float* C, int N, int M, int K
) {
    __shared__ float tileA[TILE_M][TILE_K];
    __shared__ float tileB[TILE_K][TILE_N];

    int batch = blockIdx.z;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    int numReducsX = (TILE_K + blockDim.x - 1) / blockDim.x;
    int numReducsY = (TILE_K + blockDim.y - 1) / blockDim.y;

    for (int t = 0; t < (M + TILE_K - 1) / TILE_K; ++t) {

        for (int reduc = 0; reduc < numReducsX; ++reduc) {
            int k_loc = reduc * blockDim.x + threadIdx.x;
            int aCol = t * TILE_K + k_loc;
            if (k_loc >= TILE_K) {
                continue;
            }
            if (row < N && aCol < M) {
                tileA[threadIdx.y][k_loc] = A[batch * N * M + row * M + aCol];
            } else {
                tileA[threadIdx.y][k_loc] = 0.0f;
            }
        }

        if constexpr (TRANSPOSE_B) {
            for (int reduc = 0; reduc < numReducsX; ++reduc) {
                int k_loc = reduc * blockDim.x + threadIdx.x;
                int bRow = blockIdx.x * TILE_N + threadIdx.y;
                int bCol = t * TILE_K + k_loc;

                if (k_loc >= TILE_K) {
                    continue;
                }

                if (bRow < K && bCol < M) {
                    tileB[k_loc][threadIdx.y] =
                        B[batch * K * M + bRow * M + bCol];
                } else {
                    tileB[k_loc][threadIdx.y] = 0.0f;
                }
            }
        } else {
            for (int reduc = 0; reduc < numReducsY; ++reduc) {
                int k_loc = reduc * blockDim.y + threadIdx.y;
                int bRow = t * TILE_K + k_loc;
                int bCol = col;

                if (k_loc >= TILE_K) {
                    continue;
                }

                if (bRow < M && bCol < K) {
                    tileB[k_loc][threadIdx.x] = B[batch * M * K + bRow * K + bCol];
                } else {
                    tileB[k_loc][threadIdx.x] = 0.0f;
                }
            }
        }

        __syncthreads();

        for (int i = 0; i < TILE_K; ++i) {
            sum += tileA[threadIdx.y][i] * tileB[i][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < N && col < K) {
        C[batch * N * K + row * K + col] = sum;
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