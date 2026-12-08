#include "common.h"

// K5: 2D register blocktiling. Each thread computes a TM x TN microtile of
// C, keeping a TM+TN strip of A/B values in registers per inner step.
template <int BM, int BN, int BK, int TM, int TN>
__global__ void sgemm_k5_2dtile(int M, int N, int K,
                                const float *__restrict__ A,
                                const float *__restrict__ B,
                                float *__restrict__ C) {
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    const int tid = threadIdx.x;
    const int nthreads = (BM / TM) * (BN / TN);

    const int rowBase = blockIdx.y * BM;
    const int colBase = blockIdx.x * BN;

    const int threadRow = tid / (BN / TN);
    const int threadCol = tid % (BN / TN);

    float acc[TM][TN] = {};

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int off = tid; off < BM * BK; off += nthreads) {
            int r = off / BK, c = off % BK;
            As[off] = (rowBase + r < M && k0 + c < K)
                          ? A[(rowBase + r) * K + k0 + c]
                          : 0.0f;
        }
        for (int off = tid; off < BK * BN; off += nthreads) {
            int r = off / BN, c = off % BN;
            Bs[off] = (k0 + r < K && colBase + c < N)
                          ? B[(k0 + r) * N + colBase + c]
                          : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float regA[TM], regB[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i)
                regA[i] = As[(threadRow * TM + i) * BK + kk];
#pragma unroll
            for (int j = 0; j < TN; ++j)
                regB[j] = Bs[kk * BN + threadCol * TN + j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += regA[i] * regB[j];
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        int row = rowBase + threadRow * TM + i;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            int col = colBase + threadCol * TN + j;
            if (row < M && col < N) C[row * N + col] = acc[i][j];
        }
    }
}

void launch_k5(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream) {
    constexpr int BM = 128, BN = 128, BK = 16, TM = 8, TN = 8;
    dim3 block((BM / TM) * (BN / TN));
    dim3 grid((shape.N + BN - 1) / BN, (shape.M + BM - 1) / BM);
    sgemm_k5_2dtile<BM, BN, BK, TM, TN><<<grid, block, 0, stream>>>(
        shape.M, shape.N, shape.K, A, B, C);
}
