
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

// Implemented in your MHA source file.
void MHA_forward(
    const float* X,
    const float* WQ,
    const float* WK,
    const float* WV,
    const float* WO,
    float* output,
    int N, int D, int H
);

#define CUDA_CHECK(call) do {                                  \
    cudaError_t err = (call);                                 \
    if (err != cudaSuccess) {                                 \
        fprintf(stderr, "CUDA error: %s (%s:%d)\n",           \
                cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(EXIT_FAILURE);                                   \
    }                                                         \
} while (0)

// CPU matrix multiplication using double intermediates.
void cpu_matmul(
    const std::vector<float>& A,
    const std::vector<float>& B,
    std::vector<float>& C,
    int rows, int inner, int cols
) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            double sum = 0.0;

            for (int k = 0; k < inner; ++k) {
                sum += double(A[i * inner + k]) *
                       double(B[k * cols + j]);
            }

            C[i * cols + j] = float(sum);
        }
    }
}

// Complete CPU MHA reference.
// Does not explicitly pack or unpack heads.
void cpu_mha(
    const std::vector<float>& X,
    const std::vector<float>& WQ,
    const std::vector<float>& WK,
    const std::vector<float>& WV,
    const std::vector<float>& WO,
    std::vector<float>& Y,
    int N, int D, int H
) {
    const int dh = D / H;

    std::vector<float> Q(N * D);
    std::vector<float> K(N * D);
    std::vector<float> V(N * D);
    std::vector<float> combined(N * D);

    // Q, K, V projections
    cpu_matmul(X, WQ, Q, N, D, D);
    cpu_matmul(X, WK, K, N, D, D);
    cpu_matmul(X, WV, V, N, D, D);

    std::vector<double> scores(N);
    const double scale = 1.0 / std::sqrt(double(dh));

    // Attention for each head.
    for (int h = 0; h < H; ++h) {
        for (int i = 0; i < N; ++i) {

            // Compute Q_h K_h^T for query token i.
            for (int j = 0; j < N; ++j) {
                double dot = 0.0;

                for (int c = 0; c < dh; ++c) {
                    int feature = h * dh + c;

                    dot += double(Q[i * D + feature]) *
                           double(K[j * D + feature]);
                }

                scores[j] = dot * scale;
            }

            // Numerically stable softmax.
            double maximum = *std::max_element(
                scores.begin(), scores.end()
            );

            double denominator = 0.0;

            for (int j = 0; j < N; ++j) {
                scores[j] = std::exp(scores[j] - maximum);
                denominator += scores[j];
            }

            // Weighted sum of V for this head.
            for (int c = 0; c < dh; ++c) {
                double result = 0.0;
                int feature = h * dh + c;

                for (int j = 0; j < N; ++j) {
                    double probability =
                        scores[j] / denominator;

                    result += probability *
                              double(V[j * D + feature]);
                }

                // Directly store in token-major order.
                combined[i * D + feature] = float(result);
            }
        }
    }

    // Final output projection.
    cpu_matmul(combined, WO, Y, N, D, D);
}

bool run_test(int N, int D, int H) {
    const size_t dataCount = size_t(N) * D;
    const size_t weightCount = size_t(D) * D;

    std::vector<float> X(dataCount);
    std::vector<float> WQ(weightCount);
    std::vector<float> WK(weightCount);
    std::vector<float> WV(weightCount);
    std::vector<float> WO(weightCount);

    std::vector<float> expected(dataCount);
    std::vector<float> actual(dataCount);

    // Deterministic random inputs and distinct weights.
    std::mt19937 rng(12345 + N * 97 + D * 13 + H);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    auto fill = [&](std::vector<float>& v) {
        for (float& x : v) {
            x = dist(rng);
        }
    };

    fill(X);
    fill(WQ);
    fill(WK);
    fill(WV);
    fill(WO);

    cpu_mha(X, WQ, WK, WV, WO, expected, N, D, H);

    float *dX = nullptr;
    float *dWQ = nullptr;
    float *dWK = nullptr;
    float *dWV = nullptr;
    float *dWO = nullptr;
    float *dY = nullptr;

    const size_t dataBytes = dataCount * sizeof(float);
    const size_t weightBytes = weightCount * sizeof(float);

    CUDA_CHECK(cudaMalloc(&dX, dataBytes));
    CUDA_CHECK(cudaMalloc(&dWQ, weightBytes));
    CUDA_CHECK(cudaMalloc(&dWK, weightBytes));
    CUDA_CHECK(cudaMalloc(&dWV, weightBytes));
    CUDA_CHECK(cudaMalloc(&dWO, weightBytes));
    CUDA_CHECK(cudaMalloc(&dY, dataBytes));

    CUDA_CHECK(cudaMemcpy(
        dX, X.data(), dataBytes, cudaMemcpyHostToDevice
    ));
    CUDA_CHECK(cudaMemcpy(
        dWQ, WQ.data(), weightBytes, cudaMemcpyHostToDevice
    ));
    CUDA_CHECK(cudaMemcpy(
        dWK, WK.data(), weightBytes, cudaMemcpyHostToDevice
    ));
    CUDA_CHECK(cudaMemcpy(
        dWV, WV.data(), weightBytes, cudaMemcpyHostToDevice
    ));
    CUDA_CHECK(cudaMemcpy(
        dWO, WO.data(), weightBytes, cudaMemcpyHostToDevice
    ));

    // Detect output elements that were never written.
    std::vector<float> sentinel(
        dataCount, std::numeric_limits<float>::quiet_NaN()
    );

    CUDA_CHECK(cudaMemcpy(
        dY, sentinel.data(), dataBytes, cudaMemcpyHostToDevice
    ));

    // Execute your CUDA implementation.
    MHA_forward(dX, dWQ, dWK, dWV, dWO, dY, N, D, H);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        actual.data(), dY, dataBytes, cudaMemcpyDeviceToHost
    ));

    // Compare against the CPU reference.
    size_t mismatches = 0;
    double maxError = 0.0;

    for (size_t i = 0; i < dataCount; ++i) {
        double error = std::abs(
            double(actual[i]) - double(expected[i])
        );

        if (std::isfinite(error)) {
            maxError = std::max(maxError, error);
        }

        double tolerance =
            2e-4 + 1e-3 * std::abs(double(expected[i]));

        if (!std::isfinite(actual[i]) || error > tolerance) {
            if (mismatches < 5) {
                printf(
                    "  Mismatch at (%zu,%zu): "
                    "expected=%g, actual=%g\n",
                    i / D, i % D,
                    expected[i], actual[i]
                );
            }
            ++mismatches;
        }
    }

    bool passed = mismatches == 0;

    printf(
        "N=%-4d D=%-4d H=%-3d  %-5s  "
        "max_error=%.3e  mismatches=%zu/%zu\n",
        N, D, H,
        passed ? "PASS" : "FAIL",
        maxError, mismatches, dataCount
    );

    CUDA_CHECK(cudaFree(dX));
    CUDA_CHECK(cudaFree(dWQ));
    CUDA_CHECK(cudaFree(dWK));
    CUDA_CHECK(cudaFree(dWV));
    CUDA_CHECK(cudaFree(dWO));
    CUDA_CHECK(cudaFree(dY));

    return passed;
}

int main() {
    const int cases[][3] = {
        {1,   4,  1},
        {3,   4,  2},
        {5,   6,  3},
        {7,   8,  8},
        {17,  8,  2},
        {33, 16,  4},
        {64, 32,  8},
        {129, 64, 4}
    };

    bool allPassed = true;

    for (const auto& test : cases) {
        if (!run_test(test[0], test[1], test[2])) {
            allPassed = false;
        }
    }

    printf("\nOverall: %s\n",
           allPassed ? "PASS" : "FAIL");

    return allPassed ? 0 : 1;
}
