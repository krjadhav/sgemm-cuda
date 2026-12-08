#include "common.h"

// K1: naive. One thread per output element. Thread x maps to rows, so
// global loads of B and stores of C are strided (uncoalesced).
__global__ void sgemm_k1_naive(int M, int N, int K, const float *__restrict__ A,
                               const float *__restrict__ B,
                               float *__restrict__ C) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = acc;
    }
}

void launch_k1(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream) {
    dim3 block(32, 32);
    dim3 grid((shape.M + block.x - 1) / block.x,
              (shape.N + block.y - 1) / block.y);
    sgemm_k1_naive<<<grid, block, 0, stream>>>(shape.M, shape.N, shape.K, A, B,
                                               C);
}
