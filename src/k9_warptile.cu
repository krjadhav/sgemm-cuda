#include "kernels.h"
#include "warp_tile.cuh"

using namespace warp_tile;

static thread_local int swizzle = 1;
void set_k9_swizzle(int factor) { swizzle = factor; }

__global__ void sgemm_k9(const float *A, const float *B, float *C, GemmShape s, int factor) {
    __shared__ Stage stage;
    int linear = blockIdx.y * gridDim.x + blockIdx.x;
    int group = linear / (factor * gridDim.x);
    int height = min(factor, int(gridDim.y) - group * factor);
    int local = linear - group * factor * gridDim.x;
    int row = (group * factor + local % height) * BM, col = local / height * BN;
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
    sgemm_k9<<<grid, threads, 0, stream>>>(A, B, C, s, swizzle);
}
