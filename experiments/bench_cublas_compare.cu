// Compare your CUDA MHA implementation against an FP32 cuBLAS-GEMM MHA reference.
// Updated for the fused scaling/softmax interface. Compile and run on GHC
// with CUDA 11.7/cuBLAS to validate against the current implementation.
// Usage: ./experiments/bench_cublas_compare N D H [repetitions]
// Examples: 512 256 8; 2048 512 8; 2048 512 16
//
// Reference: cuBLAS for ALL six matrix multiplications (four projections,
// batched QK^T and batched PV); your existing fused
// batched_softmax_kernel for identical normalization; independent simple
// pack/unpack kernels. Both pathways include temporary allocation/free
// time. Handle creation and host/device input copies are NOT timed.

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t e_ = (call); \
    if (e_ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t s_ = (call); \
    if (s_ != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: status %d\n", __FILE__, __LINE__, (int)s_); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

// Your project's existing forward pass and utility kernels.
// If their signatures differ in your code, adjust these declarations.
void MHA_forward(const float* X, const float* WQ, const float* WK,
                 const float* WV, const float* WO, float* output,
                 int N, int D, int H);
#include "../softmax.cuh"

// Reference-only layout transformations (NOT replacements for your kernels).
// From [N,D] to [H,N,D/H].
__global__ void ref_pack(const float* src, float* dst, int N, int D, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int count = N * D;
    if (idx >= count) return;
    int dh = D / H;
    int n = idx / D;
    int d = idx % D;
    int h = d / dh;
    int c = d % dh;
    dst[h * N * dh + n * dh + c] = src[idx];
}

// From [H,N,D/H] back to [N,D].
__global__ void ref_unpack(const float* src, float* dst, int N, int D, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int count = N * D;
    if (idx >= count) return;
    int dh = D / H;
    int n = idx / D;
    int d = idx % D;
    int h = d / dh;
    int c = d % dh;
    dst[idx] = src[h * N * dh + n * dh + c];
}

struct Temp {
    float *Q=nullptr, *K=nullptr, *V=nullptr;
    float *Qp=nullptr, *Kp=nullptr, *Vp=nullptr;
    float *scores=nullptr, *probs=nullptr;
    float *headOut=nullptr, *concat=nullptr;

    Temp(int N, int D, int H) {
        size_t nd = (size_t)N * D * sizeof(float);
        size_t hnn = (size_t)H * N * N * sizeof(float);
        CUDA_CHECK(cudaMalloc((void**)&Q, nd));
        CUDA_CHECK(cudaMalloc((void**)&K, nd));
        CUDA_CHECK(cudaMalloc((void**)&V, nd));
        CUDA_CHECK(cudaMalloc((void**)&Qp, nd));
        CUDA_CHECK(cudaMalloc((void**)&Kp, nd));
        CUDA_CHECK(cudaMalloc((void**)&Vp, nd));
        CUDA_CHECK(cudaMalloc((void**)&scores, hnn));
        CUDA_CHECK(cudaMalloc((void**)&probs, hnn));
        CUDA_CHECK(cudaMalloc((void**)&headOut, nd));
        CUDA_CHECK(cudaMalloc((void**)&concat, nd));
    }
    ~Temp() {
        cudaFree(Q); cudaFree(K); cudaFree(V);
        cudaFree(Qp); cudaFree(Kp); cudaFree(Vp);
        cudaFree(scores); cudaFree(probs);
        cudaFree(headOut); cudaFree(concat);
    }
    Temp(const Temp&) = delete;
    Temp& operator=(const Temp&) = delete;
};

// Row-major MHA using FP32 cuBLAS GEMMs. cuBLAS expects column-major
// matrices, so each GEMM computes the equivalent transposed product.
void cublas_mha_forward(cublasHandle_t handle,
                        const float* X, const float* WQ, const float* WK,
                        const float* WV, const float* WO, float* output,
                        int N, int D, int H) {
    const int dh = D / H;
    const float one = 1.f, zero = 0.f;
    Temp w(N, D, H);

    // Row-major [N,D] * [D,D] -> [N,D].
    // C(row-major) = X * W, equivalent column-major C^T = W^T * X^T.
    // Reinterpreting row-major memory as column-major transposes both operands.
    auto project = [&](const float* input, const float* weights, float* dst) {
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                D, N, D, &one,
                                weights, D, input, D, &zero, dst, D));
    };
    project(X, WQ, w.Q);
    project(X, WK, w.K);
    project(X, WV, w.V);

    int blocks = ((size_t)N * D + 255) / 256;
    ref_pack<<<blocks, 256>>>(w.Q, w.Qp, N, D, H);
    ref_pack<<<blocks, 256>>>(w.K, w.Kp, N, D, H);
    ref_pack<<<blocks, 256>>>(w.V, w.Vp, N, D, H);

    // Row-major [N,dh] * [N,dh]^T -> [N,N], independently for H heads.
    // Column-major equivalent: scores^T = K * Q^T.
    CUBLAS_CHECK(cublasSgemmStridedBatched(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N, N, dh, &one,
        w.Kp, dh, (long long)N * dh,
        w.Qp, dh, (long long)N * dh,
        &zero, w.scores, N, (long long)N * N, H));

    // Apply 1/sqrt(dh) inside the shared fused softmax kernel, exactly once.
    const int warps_per_block = 8;
    batched_softmax_kernel<<<(H * N + warps_per_block - 1) / warps_per_block, 256>>>(
        w.scores, w.probs, N, H, 1.0f / sqrtf((float)dh));

    // Row-major [N,N] * [N,dh] -> [N,dh], independently for H heads.
    // Column-major equivalent: out^T = V^T * probs^T.
    CUBLAS_CHECK(cublasSgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_N,
        dh, N, N, &one,
        w.Vp, dh, (long long)N * dh,
        w.probs, N, (long long)N * N,
        &zero, w.headOut, dh, (long long)N * dh, H));

    ref_unpack<<<blocks, 256>>>(w.headOut, w.concat, N, D, H);
    project(w.concat, WO, output);
    CUDA_CHECK(cudaGetLastError());
}

struct Stats { double min_ms, med_ms, max_ms; };

Stats summarize(std::vector<double> times) {
    std::sort(times.begin(), times.end());
    size_t n = times.size();
    double med = n % 2 ? times[n/2] : (times[n/2-1]+times[n/2])/2.0;
    return {times.front(), med, times.back()};
}

template <typename F>
double time_one(F&& f) {
    CUDA_CHECK(cudaDeviceSynchronize());
    auto start = std::chrono::steady_clock::now();
    f();
    CUDA_CHECK(cudaDeviceSynchronize());
    auto stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(stop-start).count();
}

int main(int argc, char** argv) {
    if (argc < 4 || argc > 5) {
        fprintf(stderr, "Usage: %s N D H [repetitions]\n", argv[0]);
        return 1;
    }
    int N = atoi(argv[1]), D = atoi(argv[2]), H = atoi(argv[3]);
    int reps = argc == 5 ? atoi(argv[4]) : 20;
    if (N <= 0 || D <= 0 || H <= 0 || D % H || reps <= 0) {
        fprintf(stderr, "Need N,D,H,reps > 0 and D divisible by H\n");
        return 1;
    }
    printf("MHA comparison: N=%d D=%d H=%d dh=%d reps=%d\n",
           N, D, H, D/H, reps);

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> w_dist(-0.2f, 0.2f);
    std::vector<float> x((size_t)N*D), wq((size_t)D*D), wk((size_t)D*D),
                       wv((size_t)D*D), wo((size_t)D*D);
    for (auto& v : x) v = x_dist(rng);
    for (auto& v : wq) v = w_dist(rng);
    for (auto& v : wk) v = w_dist(rng);
    for (auto& v : wv) v = w_dist(rng);
    for (auto& v : wo) v = w_dist(rng);

    float *dx, *dwq, *dwk, *dwv, *dwo, *out_custom, *out_blas;
    size_t in_bytes = (size_t)N*D*sizeof(float);
    size_t w_bytes = (size_t)D*D*sizeof(float);
    CUDA_CHECK(cudaMalloc((void**)&dx,in_bytes));
    CUDA_CHECK(cudaMalloc((void**)&dwq,w_bytes));
    CUDA_CHECK(cudaMalloc((void**)&dwk,w_bytes));
    CUDA_CHECK(cudaMalloc((void**)&dwv,w_bytes));
    CUDA_CHECK(cudaMalloc((void**)&dwo,w_bytes));
    CUDA_CHECK(cudaMalloc((void**)&out_custom,in_bytes));
    CUDA_CHECK(cudaMalloc((void**)&out_blas,in_bytes));
    CUDA_CHECK(cudaMemcpy(dx,x.data(),in_bytes,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwq,wq.data(),w_bytes,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwk,wk.data(),w_bytes,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwv,wv.data(),w_bytes,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwo,wo.data(),w_bytes,cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));

    auto custom = [&] {
        MHA_forward(dx, dwq, dwk, dwv, dwo, out_custom, N, D, H);
    };
    auto blas = [&] {
        cublas_mha_forward(handle, dx, dwq, dwk, dwv, dwo,
                           out_blas, N, D, H);
    };

    // Correctness comparison (not timed). Same input buffers and same
    // fused scale/softmax kernel; matrix multiplies use different algorithms.
    custom();
    blas();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> a((size_t)N*D), b((size_t)N*D);
    CUDA_CHECK(cudaMemcpy(a.data(), out_custom, in_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), out_blas, in_bytes, cudaMemcpyDeviceToHost));
    double max_abs=0, max_rel=0;
    size_t bad=0;
    for (size_t i=0; i<a.size(); ++i) {
        double diff = fabs((double)a[i]-(double)b[i]);
        max_abs = std::max(max_abs, diff);
        double denom = std::max(1e-6, std::max(fabs((double)a[i]), fabs((double)b[i])));
        max_rel = std::max(max_rel, diff / denom);
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) ||
            diff > 1e-3 + 1e-2 * denom) ++bad;
    }
    printf("Correctness vs cuBLAS reference: max_abs=%.6g, max_rel=%.6g, failures=%zu/%zu\n",
           max_abs, max_rel, bad, a.size());
    if (bad) {
        fprintf(stderr, "ERROR: correctness check failed; benchmarks skipped.\n");
        return 2;
    }

    for (int i=0; i<4; ++i) { custom(); blas(); }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> tc, tb;
    for (int i=0; i<reps; ++i) {
        // Alternate order to reduce drift from GPU clocks / thermal behavior.
        if (i % 2 == 0) {
            tc.push_back(time_one(custom));
            tb.push_back(time_one(blas));
        } else {
            tb.push_back(time_one(blas));
            tc.push_back(time_one(custom));
        }
    }
    Stats c=summarize(tc), g=summarize(tb);
    printf("Your CUDA MHA: min %.4f ms | median %.4f ms | max %.4f ms\n",
           c.min_ms, c.med_ms, c.max_ms);
    printf("cuBLAS GEMM MHA: min %.4f ms | median %.4f ms | max %.4f ms\n",
           g.min_ms, g.med_ms, g.max_ms);
    printf("cuBLAS speedup over custom (custom / cuBLAS): %.3fx\n", c.med_ms/g.med_ms);
    printf("Custom speedup over cuBLAS (cuBLAS / custom): %.3fx\n", g.med_ms/c.med_ms);
    printf("Note: includes each implementation's allocations/frees; excludes HtoD/D2H and cuBLAS handle creation.\n");
    printf("      Reference uses independent pack/unpack kernels with 256 threads/block.\n");
    printf("      This is NOT an optimized fused-attention/FlashAttention benchmark.\n");

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dwq));
    CUDA_CHECK(cudaFree(dwk)); CUDA_CHECK(cudaFree(dwv));
    CUDA_CHECK(cudaFree(dwo)); CUDA_CHECK(cudaFree(out_custom));
    CUDA_CHECK(cudaFree(out_blas));
    return 0;
}
