#include "common.h"

// K3: shared-memory tiling. Each block computes a BM x BN tile of C,
// staging BM x BK and BK x BN tiles of A and B through shared memory.
template <int BM, int BN, int BK>
__global__ void sgemm_k3_smem(int M, int N, int K, const float *__restrict__ A,
                              const float *__restrict__ B,
                              float *__restrict__ C) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    int tid = threadIdx.x;
    int nthreads = BM * BN;  // block is (BN, BM)

    int row = blockIdx.y * BM + tid / BN;
    int col = blockIdx.x * BN + tid % BN;

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += BK) {
        int aRow = row, aCol = k0 + tid % BK;
        int bRow = k0 + tid / BN, bCol = col;
        As[tid / BN][tid % BK] =
            (aRow < M && aCol < K) ? A[aRow * K + aCol] : 0.0f;
        Bs[tid / BN][tid % BN] =
            (bRow < K && bCol < N) ? B[bRow * N + bCol] : 0.0f;
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            acc += As[tid / BN][kk] * Bs[kk][tid % BN];
        }
        __syncthreads();
    }

    if (row < M && col < N) C[row * N + col] = acc;
    (void)nthreads;
}

void launch_k3(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream) {
    constexpr int BM = 32, BN = 32, BK = 32;
    dim3 block(BN, BM);
    dim3 grid((shape.N + BN - 1) / BN, (shape.M + BM - 1) / BM);
    sgemm_k3_smem<BM, BN, BK><<<grid, block, 0, stream>>>(shape.M, shape.N,
                                                          shape.K, A, B, C);
}
