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

template <int BLOCK_THREADS, int ITEMS_PER_THREAD>
__global__ void register_batched_softmax_kernel(
    const float* A, float* B, int N, int H, float scalar
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;

    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid / 32;
    int lane = tid % 32;

    if (row >= N * H) {
        return;
    }

    __shared__ float warp_max[NUM_WARPS];
    __shared__ float warp_sum[NUM_WARPS];

    __shared__ float row_max;
    __shared__ float row_sum;

    float values[ITEMS_PER_THREAD];
    float local_max = -INFINITY;

    // Step 1: Load input into registers and find thread maximum
    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        int col = tid + i * BLOCK_THREADS;

        if (col < N) {
            values[i] = A[row * N + col];
        } else {
            values[i] = -INFINITY;
        }

        local_max = fmaxf(local_max, values[i]);
    }

    // Step 2: Find warp maximum
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        local_max = fmaxf(
            local_max,
            __shfl_down_sync(0xffffffff, local_max, offset)
        );
    }

    if (lane == 0) {
        warp_max[warp] = local_max;
    }

    __syncthreads();

    // Step 3: First warp reduces across warp maxima
    if (warp == 0) {
        float max_val = (lane < NUM_WARPS)
            ? warp_max[lane]
            : -INFINITY;

        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            max_val = fmaxf(
                max_val,
                __shfl_down_sync(0xffffffff, max_val, offset)
            );
        }

        if (lane == 0) {
            row_max = max_val;
        }
    }

    __syncthreads();

    // Step 4: Compute exponentials in registers
    float local_sum = 0.0f;

    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        int col = tid + i * BLOCK_THREADS;

        values[i] = (col < N)
            ? expf(scalar * (values[i] - row_max))
            : 0.0f;

        local_sum += values[i];
    }

    // Step 5: Find warp sum
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        local_sum += __shfl_down_sync(
            0xffffffff, local_sum, offset
        );
    }

    if (lane == 0) {
        warp_sum[warp] = local_sum;
    }

    __syncthreads();

    // Step 6: First warp reduces across warp sums
    if (warp == 0) {
        float sum_val = (lane < NUM_WARPS)
            ? warp_sum[lane]
            : 0.0f;

        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            sum_val += __shfl_down_sync(
                0xffffffff, sum_val, offset
            );
        }

        if (lane == 0) {
            row_sum = sum_val;
        }
    }

    __syncthreads();

    // Step 7: Normalize and write back in place
    float inv_sum = 1.0f / row_sum;

    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        int col = tid + i * BLOCK_THREADS;

        if (col < N) {
            B[row * N + col] = values[i] * inv_sum;
        }
    }
}

__global__ void online_softmax_kernel(
    const float* A, float* B, int N, int H, float scalar
) {
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;

    float currMax = -INFINITY;
    float currSum = 0.0f;

    int numWarpsPerBlock = blockDim.x / 32;
    int row = blockIdx.x * numWarpsPerBlock + warp;

    if (row < N * H) {
        for (int col = lane; col < N; col += 32) {
            float val = A[row * N + col];
            float newMax = fmaxf(currMax, val);
            currSum = currSum * expf(scalar * (currMax - newMax)) + expf(scalar * (val - newMax));
            currMax = newMax;
        }

        for (int offset = 16; offset > 0; offset /= 2) {
            float otherMax = __shfl_down_sync(0xffffffff, currMax, offset);
            float otherSum = __shfl_down_sync(0xffffffff, currSum, offset);
            if (otherSum == 0.0f) {
                continue;
            } else if (currSum == 0.0f) {
                currMax = otherMax;
                currSum = otherSum;
            } else {
                float newMax = fmaxf(currMax, otherMax);
                currSum = expf(scalar * (currMax - newMax)) * currSum + expf(scalar * (otherMax - newMax)) * otherSum;
                currMax = newMax;
            }

        }

        float row_max = __shfl_sync(0xffffffff, currMax, 0);
        float row_sum = __shfl_sync(0xffffffff, currSum, 0);

        for (int col = lane; col < N; col += 32) {
            B[row * N + col] = expf(scalar * (A[row * N + col] - row_max)) / row_sum;
        }
    }
}

template __global__ void register_batched_softmax_kernel<256, 1>(
    const float* A, float* B, int N, int H, float scalar
);

template __global__ void register_batched_softmax_kernel<256, 2>(
    const float* A, float* B, int N, int H, float scalar
);

template __global__ void register_batched_softmax_kernel<256, 4>(
    const float* A, float* B, int N, int H, float scalar
);

template __global__ void register_batched_softmax_kernel<256, 8>(
    const float* A, float* B, int N, int H, float scalar
);

template __global__ void register_batched_softmax_kernel<256, 16>(
    const float* A, float* B, int N, int H, float scalar
);