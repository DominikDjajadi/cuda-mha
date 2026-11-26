
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

// Your function in attention.cu
void attention_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* output,
    int N,
    int K_dim
);

#define CUDA_CHECK(call) do {                                  \
    cudaError_t err = (call);                                 \
    if (err != cudaSuccess) {                                 \
        fprintf(stderr, "CUDA error: %s (%s:%d)\n",           \
                cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(EXIT_FAILURE);                                   \
    }                                                         \
} while (0)

// Independent CPU reference using double-precision math.
// Q, K, V each have shape N x d.
// Output has shape N x d.
void cpu_attention(
    const std::vector<float>& Q,
    const std::vector<float>& K,
    const std::vector<float>& V,
    std::vector<float>& output,
    int N,
    int d
) {
    double scale = 1.0 / std::sqrt(double(d));
    std::vector<double> scores(N);

    for (int i = 0; i < N; ++i) {
        // Compute scaled attention scores for query i.
        for (int j = 0; j < N; ++j) {
            double dot = 0.0;

            for (int k = 0; k < d; ++k) {
                dot += double(Q[i * d + k]) *
                       double(K[j * d + k]);
            }

            scores[j] = dot * scale;
        }

        // Stable softmax over the scores.
        double max_score = *std::max_element(
            scores.begin(), scores.end()
        );

        double denominator = 0.0;

        for (int j = 0; j < N; ++j) {
            scores[j] = std::exp(scores[j] - max_score);
            denominator += scores[j];
        }

        // Weighted sum of value vectors.
        for (int k = 0; k < d; ++k) {
            double result = 0.0;

            for (int j = 0; j < N; ++j) {
                double probability = scores[j] / denominator;
                result += probability * double(V[j * d + k]);
            }

            output[i * d + k] = float(result);
        }
    }
}

bool test_attention(int N, int d) {
    const size_t count = size_t(N) * d;
    const size_t bytes = count * sizeof(float);

    std::vector<float> Q(count);
    std::vector<float> K(count);
    std::vector<float> V(count);
    std::vector<float> expected(count);
    std::vector<float> actual(count);

    // Reproducible input tensors.
    for (size_t i = 0; i < count; ++i) {
        Q[i] = (int(i % 31) - 15) * 0.07f;
        K[i] = (int((i * 7) % 37) - 18) * 0.05f;
        V[i] = (int((i * 11) % 41) - 20) * 0.04f;
    }

    cpu_attention(Q, K, V, expected, N, d);

    float *dQ = nullptr;
    float *dK = nullptr;
    float *dV = nullptr;
    float *dO = nullptr;

    CUDA_CHECK(cudaMalloc(&dQ, bytes));
    CUDA_CHECK(cudaMalloc(&dK, bytes));
    CUDA_CHECK(cudaMalloc(&dV, bytes));
    CUDA_CHECK(cudaMalloc(&dO, bytes));

    CUDA_CHECK(cudaMemcpy(
        dQ, Q.data(), bytes, cudaMemcpyHostToDevice
    ));
    CUDA_CHECK(cudaMemcpy(
        dK, K.data(), bytes, cudaMemcpyHostToDevice
    ));
    CUDA_CHECK(cudaMemcpy(
        dV, V.data(), bytes, cudaMemcpyHostToDevice
    ));

    // Initialize output to NaN to detect unwritten elements.
    std::vector<float> sentinel(
        count, std::numeric_limits<float>::quiet_NaN()
    );

    CUDA_CHECK(cudaMemcpy(
        dO, sentinel.data(), bytes, cudaMemcpyHostToDevice
    ));

    // Execute YOUR attention implementation.
    attention_forward(dQ, dK, dV, dO, N, d);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        actual.data(), dO, bytes, cudaMemcpyDeviceToHost
    ));

    double max_error = 0.0;
    size_t mismatches = 0;

    for (size_t i = 0; i < count; ++i) {
        double error = std::abs(
            double(expected[i]) - double(actual[i])
        );

        if (std::isfinite(error)) {
            max_error = std::max(max_error, error);
        }

        double tolerance =
            1e-4 + 1e-3 * std::abs(double(expected[i]));

        if (!std::isfinite(actual[i]) || error > tolerance) {
            ++mismatches;
        }
    }

    bool passed = mismatches == 0;

    printf(
        "N=%-4d d=%-4d  %-5s  "
        "max_error=%.3e  mismatches=%zu/%zu\n",
        N, d,
        passed ? "PASS" : "FAIL",
        max_error, mismatches, count
    );

    CUDA_CHECK(cudaFree(dQ));
    CUDA_CHECK(cudaFree(dK));
    CUDA_CHECK(cudaFree(dV));
    CUDA_CHECK(cudaFree(dO));

    return passed;
}

int main() {
    const int cases[][2] = {
        {1, 1},
        {3, 5},
        {8, 17},
        {17, 8},
        {33, 16},
        {64, 8},
        {129, 64}
    };

    bool all_passed = true;

    for (const auto& test : cases) {
        if (!test_attention(test[0], test[1])) {
            all_passed = false;
        }
    }

    printf("\nOverall: %s\n",
           all_passed ? "PASS" : "FAIL");

    return all_passed ? 0 : 1;
}
