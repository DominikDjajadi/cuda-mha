// Session 34 benchmark adapter only. No production kernel changes.
#include "mha.cuh"
#include "softmax.cuh"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

namespace {
void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
        std::abort();
    }
}
void bk(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLAS: %d\n", int(e));
        std::abort();
    }
}
cublasHandle_t handle = nullptr;

__global__ void s34_ref_pack(const float* src, float* dst, int N, int D, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;
    int dh = D / H, n = idx / D, d = idx % D;
    dst[(d / dh) * N * dh + n * dh + d % dh] = src[idx];
}
__global__ void s34_ref_unpack(const float* src, float* dst, int N, int D, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;
    int dh = D / H, n = idx / D, d = idx % D;
    dst[idx] = src[(d / dh) * N * dh + n * dh + d % dh];
}

// Reference benchmark: same six cuBLAS GEMMs and independent layout
// transformations as bench_cublas_matched.cu. Only storage lifetime changes.
void hybrid(const float* X, const float* WQ, const float* WK,
            const float* WV, const float* WO, float* Y,
            int N, int D, int H, MHAWorkspace& w) {
    if (!handle || !w.storage || w.N != N || w.D != D || w.H != H) std::abort();
    const int dh = D / H;
    const float one = 1.f, zero = 0.f;
    auto project = [&](const float* input, const float* weight, float* dst) {
        bk(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                       D, N, D, &one, weight, D, input, D, &zero, dst, D));
    };
    project(X, WQ, w.Q);
    project(X, WK, w.K);
    project(X, WV, w.V);
    int blocks = (size_t(N)*D + 255) / 256;
    s34_ref_pack<<<blocks,256>>>(w.Q,w.Q_packed,N,D,H);
    s34_ref_pack<<<blocks,256>>>(w.K,w.K_packed,N,D,H);
    s34_ref_pack<<<blocks,256>>>(w.V,w.V_packed,N,D,H);
    bk(cublasSgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N,
         N,N,dh,&one,w.K_packed,dh,(long long)N*dh,
         w.Q_packed,dh,(long long)N*dh,&zero,w.scores,N,(long long)N*N,H));
    float scale = 1.f / sqrtf(float(dh));
    int softmaxBlocks = (H*N + 7)/8;
#ifdef HYBRID_SOFTMAX
    if (N < 512 || N > 4096)
        online_softmax_kernel<<<softmaxBlocks,256>>>(w.scores,w.probs,N,H,scale);
    else if (N == 512)
        register_batched_softmax_kernel<256,2><<<H*N,256>>>(w.scores,w.probs,N,H,scale);
    else if (N <= 1024)
        register_batched_softmax_kernel<256,4><<<H*N,256>>>(w.scores,w.probs,N,H,scale);
    else if (N <= 2048)
        register_batched_softmax_kernel<256,8><<<H*N,256>>>(w.scores,w.probs,N,H,scale);
    else
        register_batched_softmax_kernel<256,16><<<H*N,256>>>(w.scores,w.probs,N,H,scale);
#else
    batched_softmax_kernel<<<softmaxBlocks,256>>>(w.scores,w.probs,N,H,scale);
#endif
    bk(cublasSgemmStridedBatched(handle,CUBLAS_OP_N,CUBLAS_OP_N,
         dh,N,N,&one,w.V_packed,dh,(long long)N*dh,
         w.probs,N,(long long)N*N,&zero,w.headOut,dh,(long long)N*dh,H));
    s34_ref_unpack<<<blocks,256>>>(w.headOut,w.concat,N,D,H);
    project(w.concat,WO,Y);
    ck(cudaGetLastError());
}
}
extern "C" int s34_init() {
    bk(cublasCreate(&handle));
    bk(cublasSetMathMode(handle,CUBLAS_DEFAULT_MATH));
    return 0;
}
extern "C" int s34_close() {
    ck(cudaDeviceSynchronize());
    bk(cublasDestroy(handle));
    handle = nullptr;
    return 0;
}
extern "C" void* s34_create(int N,int D,int H) {
    auto* w = new MHAWorkspace{};
    allocate_workspace(*w,N,D,H);
    return w;
}
extern "C" int s34_destroy(void* ws) {
    auto* w = static_cast<MHAWorkspace*>(ws);
    ck(cudaDeviceSynchronize());
    free_workspace(*w);
    delete w;
    return 0;
}
// mode 0 = custom allocated; 1 = custom persistent;
//      2 = hybrid allocated; 3 = hybrid persistent.
extern "C" int s34_run(int mode, const float* X,const float* WQ,const float* WK,
    const float* WV,const float* WO,float* Y,int N,int D,int H,void* ws) {
    switch(mode) {
    case 0: MHA_forward(X,WQ,WK,WV,WO,Y,N,D,H); break;
    case 1:
        if (!ws) return int(cudaErrorInvalidValue);
        MHA_forward(X,WQ,WK,WV,WO,Y,N,D,H,*static_cast<MHAWorkspace*>(ws)); break;
    case 2: {
        MHAWorkspace w{};
        allocate_workspace(w,N,D,H);
        hybrid(X,WQ,WK,WV,WO,Y,N,D,H,w);
        free_workspace(w);
        break;
    }
    case 3:
        if (!ws) return int(cudaErrorInvalidValue);
        hybrid(X,WQ,WK,WV,WO,Y,N,D,H,*static_cast<MHAWorkspace*>(ws)); break;
    default: return int(cudaErrorInvalidValue);
    }
    return int(cudaGetLastError());
}
