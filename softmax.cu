#include <cstdio>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cuda.h>
#include <cmath>

/* 
Naive softmax: One thread per row
A is N x N, output (B) is N x N
*/
__global__ void naive_softmax_kernel(const float* A, float* B, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N) {
        float max_val = A[row * N];
        for (int col = 1; col < N; ++col) {
            float val = A[row * N + col];
            if (val > max_val) {
                max_val = val;
            }
        }

        float sum_exp = 0.0f;
        for (int col = 0; col < N; ++col) {
            sum_exp += expf(A[row * N + col] - max_val);
        }

        for (int col = 0; col < N; ++col) {
            B[row * N + col] = expf(A[row * N + col] - max_val) / sum_exp;
        }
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

__global__ void batched_softmax_kernel(const float* A, float* B, int N, int H, float scalar) {
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;

    int numWarpsPerBlock = blockDim.x / 32;
    int row = blockIdx.x * numWarpsPerBlock + warp;

    if (row < N * H) {
        //note that max(ax) = a max(x) for a > 0, so we can scale the max value by the scalar afterwards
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
            local_sum_exp += expf(scalar * (A[row * N + col] - row_max));
        }

        for (int offset = 16; offset > 0; offset /= 2) {
            local_sum_exp += __shfl_down_sync(0xffffffff, local_sum_exp, offset);
        }
        float sum_exp = __shfl_sync(0xffffffff, local_sum_exp, 0);

        for (int col = lane; col < N; col += 32) {
            B[row * N + col] = expf(scalar * (A[row * N + col] - row_max)) / sum_exp;
        }
    }
}