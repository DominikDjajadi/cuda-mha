
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Your kernel, implemented in softmax.cu
__global__ void softmax_kernel(
    const float* A, float* B, int N
);

#define CUDA_CHECK(call) do {                                  \
    cudaError_t err = (call);                                 \
    if (err != cudaSuccess) {                                 \
        fprintf(stderr, "CUDA error: %s (%s:%d)\n",           \
                cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(EXIT_FAILURE);                                   \
    }                                                         \
} while (0)

// CPU reference using double precision for intermediate math.
void cpu_softmax(const float* A, float* B, int N) {
    for (int row = 0; row < N; ++row) {
        double max_val = A[row * N];

        for (int col = 1; col < N; ++col) {
            max_val = std::max(
                max_val, double(A[row * N + col])
            );
        }

        double sum = 0.0;
        for (int col = 0; col < N; ++col) {
            sum += std::exp(A[row * N + col] - max_val);
        }

        for (int col = 0; col < N; ++col) {
            B[row * N + col] = static_cast<float>(
                std::exp(A[row * N + col] - max_val) / sum
            );
        }
    }
}

bool test_softmax(int N) {
    size_t count = size_t(N) * N;
    size_t bytes = count * sizeof(float);

    std::vector<float> input(count);
    std::vector<float> expected(count);
    std::vector<float> actual(count);

    // Different types of rows to test numerical stability.
    for (int row = 0; row < N; ++row) {
        for (int col = 0; col < N; ++col) {
            float value = 0.0f;

            switch (row % 4) {
                case 0:
                    // Uniform row
                    value = 0.0f;
                    break;
                case 1:
                    // Large positive scores
                    value = 1000.0f + (col % 7);
                    break;
                case 2:
                    // Large negative scores
                    value = -1000.0f + (col % 7);
                    break;
                case 3:
                    // Mixed scores
                    value = ((row * 17 + col * 13) % 23 - 11)
                            * 0.2f;
                    break;
            }

            input[row * N + col] = value;
        }
    }

    cpu_softmax(input.data(), expected.data(), N);

    float *dA = nullptr, *dB = nullptr;

    CUDA_CHECK(cudaMalloc((void**)&dA, bytes));
    CUDA_CHECK(cudaMalloc((void**)&dB, bytes));

    CUDA_CHECK(cudaMemcpy(
        dA, input.data(), bytes, cudaMemcpyHostToDevice
    ));

    int threadsPerBlock = 256;
    int warpsPerBlock = threadsPerBlock / 32;
    int blocks = (N + warpsPerBlock - 1) / warpsPerBlock;

    softmax_kernel<<<blocks, threadsPerBlock>>>(dA, dB, N);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        actual.data(), dB, bytes, cudaMemcpyDeviceToHost
    ));

    double max_error = 0.0;
    double max_row_sum_error = 0.0;
    size_t mismatches = 0;

    for (int row = 0; row < N; ++row) {
        double row_sum = 0.0;

        for (int col = 0; col < N; ++col) {
            size_t idx = size_t(row) * N + col;

            double error = std::abs(
                double(expected[idx]) - double(actual[idx])
            );

            max_error = std::max(max_error, error);
            row_sum += actual[idx];

            if (!std::isfinite(actual[idx]) ||
                actual[idx] < 0.0f ||
                error > 1e-5) {
                ++mismatches;
            }
        }

        max_row_sum_error = std::max(
            max_row_sum_error,
            std::abs(row_sum - 1.0)
        );
    }

    bool passed = mismatches == 0 &&
                  max_row_sum_error < 1e-4;

    printf(
        "N=%-5d  %-5s  max_error=%.3e  "
        "max_row_sum_error=%.3e  mismatches=%zu\n",
        N,
        passed ? "PASS" : "FAIL",
        max_error,
        max_row_sum_error,
        mismatches
    );

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));

    return passed;
}

int main() {
    const int sizes[] = {1, 3, 17, 128, 129, 512, 1024};

    bool all_passed = true;

    for (int N : sizes) {
        if (!test_softmax(N)) {
            all_passed = false;
        }
    }

    printf("\nOverall: %s\n",
           all_passed ? "PASS" : "FAIL");

    return all_passed ? 0 : 1;
}
