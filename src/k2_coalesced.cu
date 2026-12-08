#include "common.h"

// K2: coalesced GMEM access. Thread x maps to output columns so that C
// stores and B loads within a warp are contiguous; A loads broadcast.
__global__ void sgemm_k2_coalesced(int M, int N, int K,
                                   const float *__restrict__ A,
                                   const float *__restrict__ B,
                                   float *__restrict__ C) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = acc;
    }
}

void launch_k2(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream) {
    dim3 block(32, 32);
    dim3 grid((shape.N + block.x - 1) / block.x,
              (shape.M + block.y - 1) / block.y);
    sgemm_k2_coalesced<<<grid, block, 0, stream>>>(shape.M, shape.N, shape.K,
                                                   A, B, C);
}
