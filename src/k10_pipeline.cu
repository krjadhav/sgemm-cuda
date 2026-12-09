#include "kernels.h"
#include "warp_tile.cuh"

using namespace warp_tile;

__global__ void sgemm_k10(const float *A, const float *B, float *C, GemmShape s) {
    extern __shared__ Stage stages[];
    int row = blockIdx.y * BM, col = blockIdx.x * BN;
    Loads loads;
    Tile tile;
    loads.fetch(A, B, s, row, col, 0);
    loads.publish(stages[0]);
    __syncthreads();
    int current = 0;
    for (int k = BK; k < s.K; k += BK) {
        loads.fetch(A, B, s, row, col, k);
        tile.compute(stages[current]);
        current ^= 1;
        loads.publish(stages[current]);
        __syncthreads();
    }
    tile.compute(stages[current]);
    tile.store(C, row, col, s.M, s.N);
}

void launch_k10(const float *A, const float *B, float *C, GemmShape s, cudaStream_t stream) {
    if (s.K % 4 || s.N % 4) return launch_k5(A, B, C, s, stream);
    constexpr int bytes = 2 * sizeof(Stage);
    CUDA_CHECK(cudaFuncSetAttribute(sgemm_k10, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    dim3 grid((s.N + BN - 1) / BN, (s.M + BM - 1) / BM);
    sgemm_k10<<<grid, threads, bytes, stream>>>(A, B, C, s);
}
