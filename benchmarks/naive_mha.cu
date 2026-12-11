// Reconstructed naive baseline from the archived original kernels.
// One thread per GEMM element, sequential heads, warp-level softmax,
// separate scaling and probability buffers, allocation-inclusive execution.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "cuda_utils.cuh"

#define NUM_THREADS 256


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

__global__ void softmax_kernel(const float* A, float* B, int N) {
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;

    int numWarpsPerBlock = blockDim.x / 32;
    int row = blockIdx.x * numWarpsPerBlock + warp;

    if (row < N) {
        float max_val = -INFINITY;
        for (int col = lane; col < N; col += 32) {
            max_val = fmaxf(max_val, A[row * N + col]);
        }

        // Tree-style reduction within each warp (essentially each row)
        for (int offset = 16; offset > 0; offset /= 2) {
            float other = __shfl_down_sync(0xffffffff, max_val, offset);
            if (other > max_val) {
                max_val = other;
            }
        }

        float row_max = __shfl_sync(0xffffffff, max_val, 0);

        float local_sum_exp = 0.0f;
        for (int col = lane; col < N; col += 32) {
            local_sum_exp += expf(A[row * N + col] - row_max);
        }

        for (int offset = 16; offset > 0; offset /= 2) {
            local_sum_exp += __shfl_down_sync(0xffffffff, local_sum_exp, offset);
        }
        float sum_exp = __shfl_sync(0xffffffff, local_sum_exp, 0);

        for (int col = lane; col < N; col += 32) {
            B[row * N + col] = expf(A[row * N + col] - row_max) / sum_exp;
        }
    }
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
    CUDA_CHECK(cudaMalloc(&QK, static_cast<size_t>(N) * N * sizeof(float)));
    dim3 blockSize(16, 16);
    dim3 scoreGrid((N + blockSize.x - 1) / blockSize.x, (N + blockSize.y - 1) / blockSize.y);
    dim3 outGrid((K_dim + blockSize.x - 1) / blockSize.x, (N + blockSize.y - 1) / blockSize.y);
    matmul_transpose_kernel<<<scoreGrid, blockSize>>>(Q, K, QK, N, K_dim, N);

    // Step 2: Scale by 1/sqrt(K_dim)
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

// Standalone implementation for the native timing driver; do not link with src/mha.cu.
void MHA_forward(const float* X, const float* WQ, const float* WK,
                 const float* WV, const float* WO, float* output,
                 int N, int D, int H) {
    if (N <= 0 || D <= 0 || H <= 0 || D % H != 0) {
        fprintf(stderr, "Invalid MHA dimensions\n");
        std::abort();
    }
    const int dh = D / H;
    const size_t bytes = static_cast<size_t>(N) * D * sizeof(float);
    float *Q, *K, *V, *Q_packed, *K_packed, *V_packed, *headOut, *concat;
    float** buffers[] = {&Q, &K, &V, &Q_packed, &K_packed, &V_packed, &headOut, &concat};
    for (auto ptr : buffers) {
        CUDA_CHECK(cudaMalloc(ptr, bytes));
    }
    const dim3 block(16, 16);
    const dim3 grid((D + 15) / 16, (N + 15) / 16);
    const int packBlocks = (N * D + 255) / 256;
    matmul_kernel<<<grid, block>>>(X, WQ, Q, N, D, D);
    matmul_kernel<<<grid, block>>>(X, WK, K, N, D, D);
    matmul_kernel<<<grid, block>>>(X, WV, V, N, D, D);
    pack<<<packBlocks, 256>>>(Q, Q_packed, N, D, H);
    pack<<<packBlocks, 256>>>(K, K_packed, N, D, H);
    pack<<<packBlocks, 256>>>(V, V_packed, N, D, H);
    for (int h = 0; h < H; ++h) {
        const size_t offset = static_cast<size_t>(h) * N * dh;
        attention_forward(Q_packed + offset, K_packed + offset,
                          V_packed + offset, headOut + offset, N, dh);
    }
    unpack<<<packBlocks, 256>>>(headOut, concat, N, D, H);
    matmul_kernel<<<grid, block>>>(concat, WO, output, N, D, D);
    CUDA_CHECK(cudaGetLastError());
    for (auto ptr : buffers) {
        CUDA_CHECK(cudaFree(*ptr));
    }
}
