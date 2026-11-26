#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Kernel implemented in matmul.cu
__global__ void matmul_kernel(const float* A, const float* B, float* C,
                              int N, int M, int K);

#define CUDA_CHECK(call) do {                                        \
    cudaError_t err = (call);                                       \
    if (err != cudaSuccess) {                                       \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n",           \
                     __FILE__, __LINE__, cudaGetErrorString(err));  \
        std::exit(EXIT_FAILURE);                                    \
    }                                                               \
} while (0)

// Naive, single-threaded CPU matrix multiplication.
void cpu_matmul(const float* A, const float* B, float* C,
                int N, int M, int K) {
    for (int row = 0; row < N; ++row) {
        for (int col = 0; col < K; ++col) {
            float sum = 0.0f;
            for (int off = 0; off < M; ++off) {
                sum += A[row * M + off] * B[off * K + col];
            }
            C[row * K + col] = sum;
        }
    }
}

int main(int argc, char** argv) {
    const int N = argc == 4 ? std::atoi(argv[1]) : 128;
    const int M = argc == 4 ? std::atoi(argv[2]) : 128;
    const int K = argc == 4 ? std::atoi(argv[3]) : 128;

    if ((argc != 1 && argc != 4) || N <= 0 || M <= 0 || K <= 0) {
        std::fprintf(stderr, "Usage: %s [N M K]\n", argv[0]);
        return 1;
    }

    // CPU matrices
    std::vector<float> A(size_t(N) * M);
    std::vector<float> B(size_t(M) * K);
    std::vector<float> cpu_out(size_t(N) * K);
    std::vector<float> gpu_out(size_t(N) * K);

    // Deterministic inputs
    for (size_t i = 0; i < A.size(); ++i)
        A[i] = (int(i % 23) - 11) * 0.02f;

    for (size_t i = 0; i < B.size(); ++i)
        B[i] = (int(i % 19) - 9) * 0.03f;

    // CPU benchmark
    auto cpu_start = std::chrono::steady_clock::now();

    cpu_matmul(A.data(), B.data(), cpu_out.data(), N, M, K);

    auto cpu_stop = std::chrono::steady_clock::now();

    double cpu_ms = std::chrono::duration<double, std::milli>(
        cpu_stop - cpu_start
    ).count();

    // GPU allocations
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;

    CUDA_CHECK(cudaMalloc((void**)&dA, A.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&dB, B.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&dC, gpu_out.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(
        dA, A.data(), A.size() * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        dB, B.data(), B.size() * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    // Launch configuration
    dim3 block(16, 16);
    dim3 grid(
        (K + block.x - 1) / block.x,
        (N + block.y - 1) / block.y
    );

    // GPU warmup
    matmul_kernel<<<grid, block>>>(dA, dB, dC, N, M, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // GPU benchmark
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    constexpr int repetitions = 50;

    CUDA_CHECK(cudaEventRecord(start));

    for (int rep = 0; rep < repetitions; ++rep) {
        matmul_kernel<<<grid, block>>>(dA, dB, dC, N, M, K);
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float gpu_total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_total_ms, start, stop));

    // Retrieve result
    CUDA_CHECK(cudaMemcpy(
        gpu_out.data(), dC, gpu_out.size() * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    // Correctness check
    double max_abs_error = 0.0;
    size_t mismatches = 0;

    for (size_t i = 0; i < gpu_out.size(); ++i) {
        double error = std::abs(
            double(cpu_out[i]) - double(gpu_out[i])
        );

        max_abs_error = std::max(max_abs_error, error);

        if (!std::isfinite(gpu_out[i]) ||
            error > 1e-4 + 1e-3 * std::abs(double(cpu_out[i]))) {
            ++mismatches;
        }
    }

    // Results
    std::printf("A: %dx%d, B: %dx%d, C: %dx%d\n",
                N, M, M, K, N, K);

    std::printf("CPU time:             %.4f ms\n", cpu_ms);
    std::printf("GPU kernel (avg %d):  %.4f ms\n",
                repetitions, gpu_total_ms / repetitions);

    std::printf("Max absolute error:   %.7g\n", max_abs_error);
    std::printf("Mismatched elements:  %zu / %zu\n",
                mismatches, gpu_out.size());

    // Cleanup
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));

    return mismatches == 0 ? 0 : 2;
}