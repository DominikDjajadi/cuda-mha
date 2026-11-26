
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

// Your implementation in mha.cu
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

using Clock = std::chrono::steady_clock;

void benchmark(int N, int D, int H, int repetitions) {
    if (N <= 0 || D <= 0 || H <= 0 || D % H != 0) {
        fprintf(stderr, "Invalid dimensions\n");
        exit(EXIT_FAILURE);
    }

    size_t inputCount = size_t(N) * D;
    size_t weightCount = size_t(D) * D;

    size_t inputBytes = inputCount * sizeof(float);
    size_t weightBytes = weightCount * sizeof(float);

    std::vector<float> X(inputCount);
    std::vector<float> WQ(weightCount);
    std::vector<float> WK(weightCount);
    std::vector<float> WV(weightCount);
    std::vector<float> WO(weightCount);

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // Generate repeatable inputs and weights.
    for (float& x : X)
        x = dist(rng);

    // Scale weights to avoid very large projected values.
    float weightScale = 1.0f / std::sqrt(float(D));

    auto fillWeights = [&](std::vector<float>& weights) {
        for (float& w : weights)
            w = dist(rng) * weightScale;
    };

    fillWeights(WQ);
    fillWeights(WK);
    fillWeights(WV);
    fillWeights(WO);

    float *dX = nullptr;
    float *dWQ = nullptr;
    float *dWK = nullptr;
    float *dWV = nullptr;
    float *dWO = nullptr;
    float *dY = nullptr;

    CUDA_CHECK(cudaMalloc(&dX, inputBytes));
    CUDA_CHECK(cudaMalloc(&dWQ, weightBytes));
    CUDA_CHECK(cudaMalloc(&dWK, weightBytes));
    CUDA_CHECK(cudaMalloc(&dWV, weightBytes));
    CUDA_CHECK(cudaMalloc(&dWO, weightBytes));
    CUDA_CHECK(cudaMalloc(&dY, inputBytes));

    CUDA_CHECK(cudaMemcpy(dX, X.data(), inputBytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dWQ, WQ.data(), weightBytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dWK, WK.data(), weightBytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dWV, WV.data(), weightBytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dWO, WO.data(), weightBytes,
                          cudaMemcpyHostToDevice));

    auto forward = [&]() {
        MHA_forward(
            dX, dWQ, dWK, dWV, dWO, dY, N, D, H
        );

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    // Warm up GPU before timing.
    for (int i = 0; i < 5; ++i)
        forward();

    std::vector<double> timings;
    timings.reserve(repetitions);

    for (int rep = 0; rep < repetitions; ++rep) {
        auto start = Clock::now();

        forward();

        auto stop = Clock::now();

        double elapsedMs =
            std::chrono::duration<double, std::milli>(
                stop - start
            ).count();

        timings.push_back(elapsedMs);
    }

    std::sort(timings.begin(), timings.end());

    double minMs = timings.front();
    double maxMs = timings.back();

    double medianMs;

    if (repetitions % 2 == 0) {
        medianMs = (
            timings[repetitions / 2 - 1] +
            timings[repetitions / 2]
        ) / 2.0;
    } else {
        medianMs = timings[repetitions / 2];
    }

    printf("\nMHA: N=%d, D=%d, H=%d, dh=%d\n",
           N, D, H, D / H);

    printf("Repetitions:  %d\n", repetitions);
    printf("Minimum:      %.4f ms\n", minMs);
    printf("Median:       %.4f ms\n", medianMs);
    printf("Maximum:      %.4f ms\n", maxMs);

    CUDA_CHECK(cudaFree(dX));
    CUDA_CHECK(cudaFree(dWQ));
    CUDA_CHECK(cudaFree(dWK));
    CUDA_CHECK(cudaFree(dWV));
    CUDA_CHECK(cudaFree(dWO));
    CUDA_CHECK(cudaFree(dY));
}

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        fprintf(stderr,
                "Usage: %s N D H [repetitions]\n",
                argv[0]);
        return 1;
    }

    int N = atoi(argv[1]);
    int D = atoi(argv[2]);
    int H = atoi(argv[3]);
    int repetitions = argc == 5 ? atoi(argv[4]) : 20;

    if (repetitions <= 0) {
        fprintf(stderr, "Repetitions must be positive\n");
        return 1;
    }

    benchmark(N, D, H, repetitions);
    return 0;
}
