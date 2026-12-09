#include "kernels.h"
#include "warp_tile.cuh"

using namespace warp_tile;

__global__ void sgemm_k9(const float *A, const float *B, float *C, GemmShape s) {
    __shared__ Stage stage;
    int row = blockIdx.y * BM, col = blockIdx.x * BN;
    Tile tile;
    Loads loads;
    for (int k = 0; k < s.K; k += BK) {
        loads.fetch(A, B, s, row, col, k);
        loads.publish(stage);
        __syncthreads();
        tile.compute(stage);
        __syncthreads();
    }
    tile.store(C, row, col, s.M, s.N);
}

void launch_k9(const float *A, const float *B, float *C, GemmShape s, cudaStream_t stream) {
    if (s.K % 4 || s.N % 4) return launch_k5(A, B, C, s, stream);
    dim3 grid((s.N + BN - 1) / BN, (s.M + BM - 1) / BM);
    sgemm_k9<<<grid, threads, 0, stream>>>(A, B, C, s);
}
