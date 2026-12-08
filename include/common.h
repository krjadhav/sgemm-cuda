#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t _err = (expr);                                             \
        if (_err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                        \
                    cudaGetErrorString(_err), __FILE__, __LINE__);             \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

struct GemmShape {
    int M;
    int N;
    int K;
};

// Row-major C = A @ B, A: MxK, B: KxN, C: MxN.
using KernelFn = void (*)(const float *A, const float *B, float *C,
                          GemmShape shape, cudaStream_t stream);

struct KernelEntry {
    int id;
    const char *name;
    KernelFn fn;
};

const KernelEntry *kernel_table(int *count);
