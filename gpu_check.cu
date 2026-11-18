#include <cstdio>
#include <cuda_runtime.h>

int main() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);

    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n",
                cudaGetErrorString(err));
        return 1;
    }

    printf("Available CUDA devices: %d\n", count);
    return 0;
}