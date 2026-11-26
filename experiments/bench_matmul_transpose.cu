#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

// These are YOUR kernels, implemented in matmul.cu.
__global__ void matmul_kernel(
    const float* A, const float* B, float* C,
    int N, int M, int K
);

__global__ void transpose_kernel(
    const float* A, float* B, int N, int M
);

__global__ void matmul_transpose_kernel(
    const float* A, const float* B, float* C,
    int N, int M, int K
);

#define CUDA_CHECK(call) do {                                  \
    cudaError_t err = (call);                                 \
    if (err != cudaSuccess) {                                 \
        fprintf(stderr, "CUDA error: %s (%s:%d)\n",           \
                cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(EXIT_FAILURE);                                   \
    }                                                         \
} while (0)

// Independent CPU correctness reference for A * B^T.
void cpu_reference(
    const float* A, const float* B, float* C,
    int N, int M, int K
) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < K; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < M; ++k) {
                sum += A[i * M + k] * B[j * M + k];
            }
            C[i * K + j] = sum;
        }
    }
}

// Warm up the GPU, then time repeated launches with CUDA events.
// Does not include allocation or CPU/GPU transfers.
template <typename F>
float benchmark(F launch, int repetitions = 100) {
    for (int i = 0; i < 5; ++i) {
        launch();
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < repetitions; ++i) {
        launch();
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return elapsed / repetitions;
}

void check_result(
    const char* label,
    const std::vector<float>& expected,
    const std::vector<float>& actual
) {
    double max_error = 0.0;
    size_t mismatches = 0;

    for (size_t i = 0; i < expected.size(); ++i) {
        double error = std::abs(
            double(expected[i]) - double(actual[i])
        );

        max_error = std::max(max_error, error);

        double tolerance =
            1e-4 + 1e-3 * std::abs(double(expected[i]));

        if (!std::isfinite(actual[i]) || error > tolerance) {
            ++mismatches;
        }
    }

    printf("%-18s max error: %.8g, mismatches: %zu\n",
           label, max_error, mismatches);

    if (mismatches != 0) {
        fprintf(stderr, "Correctness check failed!\n");
        exit(EXIT_FAILURE);
    }
}

int main(int argc, char** argv) {
    if (argc != 4) {
        fprintf(stderr, "Usage: %s N M K\n", argv[0]);
        return 1;
    }

    const int N = atoi(argv[1]);
    const int M = atoi(argv[2]);
    const int K = atoi(argv[3]);

    if (N <= 0 || M <= 0 || K <= 0) {
        fprintf(stderr, "Dimensions must be positive.\n");
        return 1;
    }

    // A: N x M
    // B: K x M
    // B_transposed: M x K
    // C: N x K

    std::vector<float> A(size_t(N) * M);
    std::vector<float> B(size_t(K) * M);
    std::vector<float> expected(size_t(N) * K);
    std::vector<float> actual(size_t(N) * K);

    // Deterministic input values.
    for (size_t i = 0; i < A.size(); ++i) {
        A[i] = (int(i % 31) - 15) * 0.02f;
    }

    for (size_t i = 0; i < B.size(); ++i) {
        B[i] = (int(i % 37) - 18) * 0.03f;
    }

    cpu_reference(A.data(), B.data(), expected.data(), N, M, K);

    float *dA = nullptr;
    float *dB = nullptr;
    float *dBT = nullptr;
    float *dC = nullptr;

    CUDA_CHECK(cudaMalloc((void**)&dA, A.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&dB, B.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&dBT, B.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&dC, actual.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(
        dA, A.data(), A.size() * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        dB, B.data(), B.size() * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    dim3 block(16, 16);

    // Output C has shape N x K.
    dim3 matmulGrid(
        (K + block.x - 1) / block.x,
        (N + block.y - 1) / block.y
    );

    // Transpose input B has shape K x M.
    dim3 transposeGrid(
        (M + block.x - 1) / block.x,
        (K + block.y - 1) / block.y
    );

    // Approach 1: Direct AB^T.
    auto direct = [&]() {
        matmul_transpose_kernel<<<matmulGrid, block>>>(
            dA, dB, dC, N, M, K
        );
    };

    // Approach 2: Explicit transpose, then ordinary AB.
    auto transpose = [&]() {
        transpose_kernel<<<transposeGrid, block>>>(
            dB, dBT, K, M
        );
    };

    auto multiply = [&]() {
        matmul_kernel<<<matmulGrid, block>>>(
            dA, dBT, dC, N, M, K
        );
    };

    auto two_pass = [&]() {
        transpose();
        multiply();
    };

    // Verify both approaches.
    direct();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        actual.data(), dC, actual.size() * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    printf("A: %dx%d, B: %dx%d, C: %dx%d\n",
           N, M, K, M, N, K);

    check_result("Direct AB^T", expected, actual);

    two_pass();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        actual.data(), dC, actual.size() * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    check_result("Transpose + AB", expected, actual);

    // Benchmark.
    float direct_ms = benchmark(direct);
    float transpose_ms = benchmark(transpose);
    float multiply_ms = benchmark(multiply);
    float two_pass_ms = benchmark(two_pass);

    printf("\nGPU timings (average, 100 repetitions):\n");
    printf("Direct AB^T:          %.5f ms\n", direct_ms);
    printf("Transpose only:       %.5f ms\n", transpose_ms);
    printf("Ordinary AB only:     %.5f ms\n", multiply_ms);
    printf("Transpose + AB:       %.5f ms\n", two_pass_ms);
    printf("Direct / Two-pass:    %.3fx\n",
           direct_ms / two_pass_ms);

    printf("\nNote: timings exclude allocations and transfers.\n");

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dBT));
    CUDA_CHECK(cudaFree(dC));

    return 0;
}