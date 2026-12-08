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


// Helper function to vectorize loading data
template <int R>
__device__ __forceinline__ void load_registers(
    const float* src, float (&dst)[R]
) {
    if constexpr (R % 4 == 0) {
        #pragma unroll
        for (int r = 0; r < R; r += 4) {
            float4 v = *reinterpret_cast<const float4*>(src + r);

            dst[r]     = v.x;
            dst[r + 1] = v.y;
            dst[r + 2] = v.z;
            dst[r + 3] = v.w;
        }
    } else if constexpr (R % 2 == 0) {
        #pragma unroll
        for (int r = 0; r < R; r += 2) {
            float2 v = *reinterpret_cast<const float2*>(src + r);

            dst[r]     = v.x;
            dst[r + 1] = v.y;
        }
    } else {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            dst[r] = src[r];
        }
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
    // Shared memory must be aligned to 16 bytes for float4 loads/stores
    constexpr int ALIGNED_A =
        ((TILE_M + PAD_A + 3) / 4) * 4;

    constexpr int STRIDE_A =
        ALIGNED_A + (ALIGNED_A % 32 == 0 ? 4 : 0);
    constexpr int STRIDE_B = ((TILE_N + PAD_B + 3) / 4) * 4;

    // Shared memory for tiles of A and B
    __shared__ __align__(16)
    float tileA[TILE_K][STRIDE_A];

    __shared__ __align__(16)
    float tileB[TILE_K][STRIDE_B];

    // Calculate the batch index and split index for this block. Note for SPLIT_K = 1, blockIdx.z = batch
    int batch = blockIdx.z / SPLIT_K;
    int split = blockIdx.z % SPLIT_K;

    // Row and column of the output matrix C that this thread will compute
    int row = blockIdx.y * TILE_M + threadIdx.y;
    int col = blockIdx.x * TILE_N + threadIdx.x;

    constexpr int blockX = TILE_N / R_N; //Equivalent blockDim.x
    constexpr int blockY = TILE_M / R_M; //Equivalent blockDim.y

    float sum[R_N][R_M] = {0.0f};

    int L = (reducDim + TILE_K -1 ) / TILE_K; //Number of tiles in the reduction dimension
    int t_start = (split * L + SPLIT_K - 1) / SPLIT_K; //Starting tile index for this block
    int t_end = ((split + 1) * L + SPLIT_K - 1) / SPLIT_K; //Ending tile index for this block

    if (t_start >= t_end) {
        return; //This block has no work to do
    }

    constexpr int numReducsX = (TILE_K + blockX - 1) / blockX;
    constexpr int numReducsY = (TILE_K + blockY - 1) / blockY;
    constexpr int numColsY = (TILE_N + blockY - 1) / blockY;

    float nextA[R_M][numReducsX];

    float nextB[
        TRANSPOSE_B ? numColsY : R_N
    ][
        TRANSPOSE_B ? numReducsX : numReducsY
    ];

    //Loading from global -> shared (PROLOGUE)
    //Cooperatively load A
    for (int r = 0; r < R_M; ++r) {
        for (int reduc = 0; reduc < numReducsX; ++reduc) {

            int k_loc = reduc * blockX + threadIdx.x;
            int r_loc = r * blockY + threadIdx.y;
            int r_phys = threadIdx.y * R_M + r;

            int aRow = row + blockY * r;
            int aCol = t_start * TILE_K + k_loc;

            if (k_loc >= TILE_K) {
                continue;
            }
            if (r_loc >= TILE_M) {
                continue;
            }
            if (aRow < numRows && aCol < reducDim) {
                tileA[k_loc][r_phys] = A[batch * numRows * reducDim + aRow * reducDim + aCol];
            } else {
                tileA[k_loc][r_phys] = 0.0f;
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
                int n_phys = (n_loc % blockX) * R_N + n_loc / blockX;

                int bRow = blockIdx.x * TILE_N + n_loc;
                int bCol = t_start * TILE_K + k_loc;

                if (k_loc >= TILE_K) {
                    continue;
                }
                if (n_loc >= TILE_N) {
                    continue;
                }

                if (bRow < numCols && bCol < reducDim) {
                    tileB[k_loc][n_phys] =
                        B[batch * numCols * reducDim + bRow * reducDim + bCol];
                } else {
                    tileB[k_loc][n_phys] = 0.0f;
                }
            }
        }
    } else {
        //B loading
        for (int reduc = 0; reduc < numReducsY; ++reduc) {
            for (int c = 0; c < R_N; ++c) {
                int k_loc = reduc * blockY + threadIdx.y;
                int n_loc = c * blockX + threadIdx.x;
                int n_phys = threadIdx.x * R_N + c;
            
                int bRow = t_start * TILE_K + k_loc;
                int bCol = col + blockX * c;

                if (k_loc >= TILE_K) {
                    continue;
                }
                if (n_loc >= TILE_N) {
                    continue;
                }

                if (bRow < reducDim && bCol < numCols) {
                    tileB[k_loc][n_phys] = B[batch * reducDim * numCols + bRow * numCols + bCol];
                } else {
                    tileB[k_loc][n_phys] = 0.0f;
                }
            }
        }
    }

    __syncthreads();

    for (int t = t_start; t < t_end; ++t) {

        // Prefetch next tiles from global memory -> registers
        if (t + 1 < t_end) {
            // Prefetch A
            #pragma unroll
            for (int r = 0; r < R_M; ++r) {
                #pragma unroll
                for (int c = 0; c < numReducsX; ++c) {
                    int k_loc = c * blockX + threadIdx.x;
                    int aRow = row + r * blockY;
                    int aCol = (t + 1) * TILE_K + k_loc;

                    if (k_loc < TILE_K) {
                        nextA[r][c] =
                            (aRow < numRows && aCol < reducDim)
                            ? A[(size_t)batch * numRows * reducDim
                                + (size_t)aRow * reducDim + aCol]
                            : 0.0f;
                    }
                }
            }

            if constexpr (TRANSPOSE_B) {
                // Prefetch B^T
                #pragma unroll
                for (int c = 0; c < numColsY; ++c) {
                    #pragma unroll
                    for (int r = 0; r < numReducsX; ++r) {
                        int k_loc = r * blockX + threadIdx.x;
                        int n_loc = c * blockY + threadIdx.y;

                        int bRow = blockIdx.x * TILE_N + n_loc;
                        int bCol = (t + 1) * TILE_K + k_loc;

                        if (k_loc < TILE_K && n_loc < TILE_N) {
                            nextB[c][r] =
                                (bRow < numCols && bCol < reducDim)
                                ? B[(size_t)batch * numCols * reducDim
                                    + (size_t)bRow * reducDim + bCol]
                                : 0.0f;
                        }
                    }
                }
            } else {
                // Prefetch B
                #pragma unroll
                for (int r = 0; r < numReducsY; ++r) {
                    #pragma unroll
                    for (int c = 0; c < R_N; ++c) {
                        int k_loc = r * blockY + threadIdx.y;
                        int n_loc = c * blockX + threadIdx.x;

                        int bRow = (t + 1) * TILE_K + k_loc;
                        int bCol = col + c * blockX;

                        if (k_loc < TILE_K && n_loc < TILE_N) {
                            nextB[c][r] =
                                (bRow < reducDim && bCol < numCols)
                                ? B[(size_t)batch * reducDim * numCols
                                    + (size_t)bRow * numCols + bCol]
                                : 0.0f;
                        }
                    }
                }
            }
        }

        for (int i = 0; i < TILE_K; ++i) {
            float aReg[R_M];
            float bReg[R_N];

            load_registers<R_M>(
                &tileA[i][threadIdx.y * R_M], aReg
            );

            load_registers<R_N>(
                &tileB[i][threadIdx.x * R_N], bReg
            );

            #pragma unroll
            for (int r = 0; r < R_M; ++r) {
                #pragma unroll
                for (int c = 0; c < R_N; ++c) {
                    sum[c][r] += aReg[r] * bReg[c];
                }
            }
        }

        __syncthreads();

        // Prefetched registers -> shared 
        if (t + 1 < t_end) {
            // Load nextA into shared memory
            #pragma unroll
            for (int r = 0; r < R_M; ++r) {
                #pragma unroll
                for (int c = 0; c < numReducsX; ++c) {
                    int k_loc = c * blockX + threadIdx.x;
                    int n_phys = threadIdx.y * R_M + r;

                    if (k_loc < TILE_K) {
                        tileA[k_loc][n_phys] = nextA[r][c];
                    }
                }
            }

            if constexpr (TRANSPOSE_B) {
                #pragma unroll
                for (int c = 0; c < numColsY; ++c) {
                    #pragma unroll
                    for (int r = 0; r < numReducsX; ++r) {
                        int k_loc = r * blockX + threadIdx.x;
                        int n_loc = c * blockY + threadIdx.y;

                        int n_phys = (n_loc % blockX) * R_N + n_loc / blockX;

                        if (k_loc < TILE_K && n_loc < TILE_N) {
                            tileB[k_loc][n_phys] = nextB[c][r];
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int r = 0; r < numReducsY; ++r) {
                    #pragma unroll
                    for (int c = 0; c < R_N; ++c) {
                        int k_loc = r * blockY + threadIdx.y;
                        int n_loc = c * blockX + threadIdx.x;   
                        int n_phys = (n_loc % blockX) * R_N + c;

                        if (k_loc < TILE_K && n_loc < TILE_N) {
                            tileB[k_loc][n_phys] = nextB[c][r];
                        }
                    }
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

#define INSTANTIATE_GEMM(...)                               \
    template __global__ void tiled_batched_matmul_kernel<   \
        __VA_ARGS__                                         \
    >(const float*, const float*, float*, int, int, int);

#define INSTANTIATE_GEMM_BOTH(...) \
    INSTANTIATE_GEMM(false, __VA_ARGS__) \
    INSTANTIATE_GEMM(true, __VA_ARGS__)

// Parameter order:
// TRANSPOSE_B, TM, TN, TK, RN, RM, SK, PA, PB

// Basic tiled GEMM
INSTANTIATE_GEMM_BOTH(16, 16, 16)
INSTANTIATE_GEMM_BOTH(16, 16, 32)
INSTANTIATE_GEMM_BOTH(32, 32, 16)

// Register blocking
INSTANTIATE_GEMM_BOTH(32, 32, 16, 2, 2)
INSTANTIATE_GEMM_BOTH(16, 16, 16, 2, 2)
INSTANTIATE_GEMM_BOTH(32, 32, 16, 4, 4)
INSTANTIATE_GEMM_BOTH(32, 32, 16, 2, 4)
INSTANTIATE_GEMM_BOTH(32, 32, 16, 4, 2)

// Output tile dimensions
INSTANTIATE_GEMM_BOTH(64, 32, 16, 4, 4)
INSTANTIATE_GEMM_BOTH(32, 64, 16, 4, 4)

// Reduction tile dimensions
INSTANTIATE_GEMM_BOTH(64, 64,  8, 4, 4)
INSTANTIATE_GEMM_BOTH(64, 64, 16, 4, 4)
INSTANTIATE_GEMM_BOTH(64, 64, 32, 4, 4)
INSTANTIATE_GEMM_BOTH(64, 64, 64, 4, 4)

// Split-K
INSTANTIATE_GEMM_BOTH(64, 64, 16, 4, 4, 2)
INSTANTIATE_GEMM_BOTH(64, 64, 16, 4, 4, 4)
INSTANTIATE_GEMM_BOTH(64, 64, 16, 4, 4, 8)

// Adaptive PV configurations
INSTANTIATE_GEMM(false, 64,  4, 16, 1, 4, GEMM_SPLIT_K, 1, 0)
INSTANTIATE_GEMM(false, 64,  8, 16, 1, 4, GEMM_SPLIT_K, 1, 0)
INSTANTIATE_GEMM(false, 64, 16, 16, 1, 4, GEMM_SPLIT_K, 0, 0)
INSTANTIATE_GEMM(false, 64, 32, 16, 2, 4, GEMM_SPLIT_K, 0, 2)

// QK register blocking experiments

// RM=4, RN=4
INSTANTIATE_GEMM(true, 64, 64, 32, 4, 4, 1, 16, 2)

// RM=4, RN=8
INSTANTIATE_GEMM(true, 64, 64, 16, 8, 4, 1, 8, 4)
INSTANTIATE_GEMM(true, 64, 64, 32, 8, 4, 1, 8, 4)

// RM=8, RN=4
INSTANTIATE_GEMM(true, 64, 64, 16, 4, 8, 1, 0, 2)
INSTANTIATE_GEMM(true, 64, 64, 32, 4, 8, 1, 16, 2)

// RM=8, RN=8
INSTANTIATE_GEMM(true, 64, 64, 16, 8, 8, 1, 8, 4)
INSTANTIATE_GEMM(true, 64, 64, 32, 8, 8, 1, 8, 4)


// Large-D projection GEMM experiments
// TRANSPOSE_B, TM, TN, TK, RN, RM, SK, PA, PB

// 64x64 output tiles, varying register blocking
INSTANTIATE_GEMM(false, 64, 64, 16, 8, 4, GEMM_SPLIT_K, 0, 2)
INSTANTIATE_GEMM(false, 64, 64, 16, 4, 8, GEMM_SPLIT_K, 0, 2)
INSTANTIATE_GEMM(false, 64, 64, 16, 8, 8, GEMM_SPLIT_K, 0, 2)

// Larger output tiles
INSTANTIATE_GEMM(false, 128, 64, 16, 4, 8, GEMM_SPLIT_K, 0, 2)
INSTANTIATE_GEMM(false, 128, 64, 16, 8, 8, GEMM_SPLIT_K, 0, 2)
INSTANTIATE_GEMM(false, 64, 128, 16, 8, 8, GEMM_SPLIT_K, 0, 2)


/* FINAL  SUBMISSIONS

// Standard projection and wide PV
INSTANTIATE_GEMM(false, 64, 64, 16, 4, 4, GEMM_SPLIT_K, 0, 2)

// Large-D projection
INSTANTIATE_GEMM(false, 64, 64, 16, 4, 8, GEMM_SPLIT_K, 0, 2)

// QK^T
INSTANTIATE_GEMM(true, 64, 64, 16, 4, 4, 1, 0, 2)

// Adaptive PV
INSTANTIATE_GEMM(false, 64,  4, 16, 1, 4, GEMM_SPLIT_K, 1, 0)
INSTANTIATE_GEMM(false, 64,  8, 16, 1, 4, GEMM_SPLIT_K, 1, 0)
INSTANTIATE_GEMM(false, 64, 16, 16, 1, 4, GEMM_SPLIT_K, 0, 0)
INSTANTIATE_GEMM(false, 64, 32, 16, 2, 4, GEMM_SPLIT_K, 0, 2)
*/

#undef INSTANTIATE_GEMM_BOTH
#undef INSTANTIATE_GEMM