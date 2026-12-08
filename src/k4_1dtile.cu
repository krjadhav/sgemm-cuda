#include "common.h"

// K4: 1D register blocktiling. Each thread computes TM consecutive rows of
// one column in the block's C tile, reusing a B value TM times from
// registers.
template <int BM, int BN, int BK, int TM>
__global__ void sgemm_k4_1dtile(int M, int N, int K,
                                const float *__restrict__ A,
                                const float *__restrict__ B,
                                float *__restrict__ C) {
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    const int tid = threadIdx.x;
    const int nthreads = BM * BN / TM;

    const int rowBase = blockIdx.y * BM;
    const int colBase = blockIdx.x * BN;

    const int threadRow = tid / BN;        // 0 .. BM/TM-1
    const int threadCol = tid % BN;        // 0 .. BN-1

    float acc[TM] = {0.0f};

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load tiles (scalar, uncoalesced for As; fixed in K6).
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
            float b = Bs[kk * BN + threadCol];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                acc[i] += As[(threadRow * TM + i) * BK + kk] * b;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        int row = rowBase + threadRow * TM + i;
        int col = colBase + threadCol;
        if (row < M && col < N) C[row * N + col] = acc[i];
    }
}

void launch_k4(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream) {
    constexpr int BM = 64, BN = 64, BK = 8, TM = 8;
    dim3 block(BM * BN / TM);
    dim3 grid((shape.N + BN - 1) / BN, (shape.M + BM - 1) / BM);
    sgemm_k4_1dtile<BM, BN, BK, TM><<<grid, block, 0, stream>>>(
        shape.M, shape.N, shape.K, A, B, C);
}
