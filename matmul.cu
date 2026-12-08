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
    int R_M,
    int SPLIT_K,
    int PAD_A,
    int PAD_B
>
__global__ void tiled_batched_matmul_kernel(
    const float* A, const float* B, float* C, int numRows, int reducDim, int numCols
) {
    __shared__ float tileA[TILE_M][TILE_K + PAD_A];
    __shared__ float tileB[TILE_K][TILE_N + PAD_B];

    // Calculate the batch index and split index for this block. Note for SPLIT_K = 1, blockIdx.z = batch
    int batch = blockIdx.z / SPLIT_K;
    int split = blockIdx.z % SPLIT_K;

    // Row and column of the output matrix C that this thread will compute
    int row = blockIdx.y * TILE_M + threadIdx.y;
    int col = blockIdx.x * TILE_N + threadIdx.x;

    int blockX = TILE_N / R_N; //Equivalent blockDim.x
    int blockY = TILE_M / R_M; //Equivalent blockDim.y

    float sum[R_N][R_M] = {0.0f};
    // Calculate the number of reductions needed in each dimension
    int numReducsX = (TILE_K + blockX - 1) / blockX;
    int numReducsY = (TILE_K + blockY - 1) / blockY;

    int L = (reducDim + TILE_K -1 ) / TILE_K; //Number of tiles in the reduction dimension
    int t_start = (split * L + SPLIT_K - 1) / SPLIT_K; //Starting tile index for this block
    int t_end = ((split + 1) * L + SPLIT_K - 1) / SPLIT_K; //Ending tile index for this block

    if (t_start >= t_end) {
        return; //This block has no work to do
    }

    for (int t = t_start; t < t_end; ++t) {

        //Cooperatively load A
        for (int r = 0; r < R_M; ++r) {
            for (int reduc = 0; reduc < numReducsX; ++reduc) {
                int k_loc = reduc * blockX + threadIdx.x;
                int r_loc = r * blockY + threadIdx.y;
                int aRow = row + blockY * r;
                int aCol = t * TILE_K + k_loc;
                if (k_loc >= TILE_K) {
                    continue;
                }
                if (r_loc >= TILE_M) {
                    continue;
                }
                if (aRow < numRows && aCol < reducDim) {
                    tileA[r_loc][k_loc] = A[batch * numRows * reducDim + aRow * reducDim + aCol];
                } else {
                    tileA[r_loc][k_loc] = 0.0f;
                }
            }
        }

        //Cooperatively load B
        if constexpr (TRANSPOSE_B) {
            //B^T loading
            for (int c = 0; c < (TILE_N + blockY - 1) / blockY; ++c) {
                for (int reduc = 0; reduc < numReducsX; ++reduc) {
                    int k_loc = reduc * blockX + threadIdx.x;
                    int n_loc = c * blockY + threadIdx.y;
                    int bRow = blockIdx.x * TILE_N + n_loc;
                    int bCol = t * TILE_K + k_loc;

                    if (k_loc >= TILE_K) {
                        continue;
                    }
                    if (n_loc >= TILE_N) {
                        continue;
                    }

                    if (bRow < numCols && bCol < reducDim) {
                        tileB[k_loc][n_loc] =
                            B[batch * numCols * reducDim + bRow * reducDim + bCol];
                    } else {
                        tileB[k_loc][n_loc] = 0.0f;
                    }
                }
            }
        } else {
            //B loading
            for (int reduc = 0; reduc < numReducsY; ++reduc) {
                for (int c = 0; c < R_N; ++c) {
                    int k_loc = reduc * blockY + threadIdx.y;
                    int n_loc = c * blockX + threadIdx.x;
                    int bRow = t * TILE_K + k_loc;
                    int bCol = col + blockX * c;

                    if (k_loc >= TILE_K) {
                        continue;
                    }
                    if (n_loc >= TILE_N) {
                        continue;
                    }

                    if (bRow < reducDim && bCol < numCols) {
                        tileB[k_loc][n_loc] = B[batch * reducDim * numCols + bRow * numCols + bCol];
                    } else {
                        tileB[k_loc][n_loc] = 0.0f;
                    }
                }
            }
        }

        __syncthreads();

        for (int i = 0; i < TILE_K; ++i) {
            float aReg[R_M] = {0.0f};
            float bReg[R_N] = {0.0f};

            #pragma unroll
            for (int r = 0; r < R_M; ++r) {
                if (row + r * blockY < numRows) {
                    aReg[r] = tileA[threadIdx.y + r * blockY][i];
                }
            }

            #pragma unroll
            for (int r = 0; r < R_N; ++r) {
                if (col + r * blockX < numCols) {
                    bReg[r] = tileB[i][threadIdx.x + r * blockX];
                }
            }

            #pragma unroll
            for (int i = 0; i < R_M; ++i) {
                #pragma unroll
                for (int j = 0; j < R_N; ++j) {
                    sum[j][i] += aReg[i] * bReg[j];
                }
            }
        }

        __syncthreads();
    }

    // We use #pragma unroll in order to encourage the compiler to unroll the loops and optimize register usage
    // s.t. we use registers instead of local memory
    #pragma unroll
    for (int i = 0; i < R_M; ++i) {
        int outRow = row + i * blockY;
        #pragma unroll
        for (int j = 0; j < R_N; ++j) {
            int outCol = col + j * blockX;
            if (row + i * blockY < numRows && col + j * blockX < numCols) {
                if constexpr(SPLIT_K == 1) {
                    C[batch * numRows * numCols + outRow * numCols + outCol] = sum[j][i];
                } else {
                    // We have multiple blocks contributing to the same output element,
                    // so we need to use atomicAdd to avoid race conditions.
                    atomicAdd(&C[batch * numRows * numCols + outRow * numCols + outCol], sum[j][i]);
                }
            }
        }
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

template __global__ void tiled_batched_matmul_kernel<false, 32, 32, 16, 2, 2>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 32, 32, 16, 2, 2>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<false, 16, 16, 16, 2, 2>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 16, 16, 16, 2, 2>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<false, 32, 32, 16, 4, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 32, 32, 16, 4, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<false, 32, 32, 16, 2, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 32, 32, 16, 2, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<false, 32, 32, 16, 4, 2>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 32, 32, 16, 4, 2>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<false, 64, 32, 16, 4, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 64, 32, 16, 4, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<false, 32, 64, 16, 4, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 32, 64, 16, 4, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<false, 64, 64, 16, 4, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 64, 64, 16, 4, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<false, 64, 64, 8, 4, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 64, 64, 8, 4, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<false, 64, 64, 32, 4, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 64, 64, 32, 4, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<false, 64, 64, 64, 4, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 64, 64, 64, 4, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<false, 64, 64, 16, 4, 4, 2>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 64, 64, 16, 4, 4, 2>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<false, 64, 64, 16, 4, 4, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 64, 64, 16, 4, 4, 4>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<false, 64, 64, 16, 4, 4, 8>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<true, 64, 64, 16, 4, 4, 8>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<
    false, 64, 4, 16, 1, 4, GEMM_SPLIT_K, 1, 0
>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<
    false, 64, 8, 16, 1, 4, GEMM_SPLIT_K, 1, 0
>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<
    false, 64, 16, 16, 1, 4, GEMM_SPLIT_K, 0, 0
>(
    const float*, const float*, float*, int, int, int
);

template __global__ void tiled_batched_matmul_kernel<
    false, 64, 32, 16, 2, 4, GEMM_SPLIT_K, 0, 2
>(
    const float*, const float*, float*, int, int, int
);