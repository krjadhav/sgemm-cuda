#include "common.h"
#include "kernels.h"

// K9: warptiling. Work is partitioned block -> warp -> thread:
//   block tile  BM x BN x BK
//   warp tile   WM x WN   (warps arranged (BM/WM) x (BN/WN))
//   thread tile 8 rows x 8 cols, the columns split into two 4-wide groups
//               at stride WN/2 so shared-memory reads stay conflict-free.
// Each warp's 32 threads are arranged 8 (rows) x 4 (cols); with a 64x32
// warp tile each thread owns 8 rows and 2 x 4 columns per k-step, i.e. 8x8
// accumulators in registers.
template <int BM, int BN, int BK, int WM, int WN>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32)
    sgemm_k9_warptile(int M, int N, int K, const float *__restrict__ A,
                      const float *__restrict__ B, float *__restrict__ C) {
    constexpr int TM = 8, TN = 8;
    constexpr int nWarps = (BM / WM) * (BN / WN);
    constexpr int nthreads = nWarps * 32;

    __shared__ float As[BK * BM];  // transposed: As[k][row]
    __shared__ float Bs[BK * BN];

    const int tid = threadIdx.x;
    const int rowBase = blockIdx.y * BM;
    const int colBase = blockIdx.x * BN;

    const int warpId = tid / 32;
    const int laneId = tid % 32;
    const int warpRow = warpId / (BN / WN);
    const int warpCol = warpId % (BN / WN);
    // Within a warp: 8 thread-rows x 4 thread-cols.
    const int tRow = laneId / 4;  // 0..7
    const int tCol = laneId % 4;  // 0..3

    const int warpRowBase = warpRow * WM;
    const int warpColBase = warpCol * WN;

    // acc[chunk][row][col]; chunk selects the column group at stride WN/2.
    float acc[2][TM][TN / 2] = {};

    constexpr int aLoads = BM * BK / 4 / nthreads;
    constexpr int bLoads = BK * BN / 4 / nthreads;

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int l = 0; l < aLoads; ++l) {
            int off = (tid + l * nthreads) * 4;
            int r = off / BK, c = off % BK;
            float4 v = {0.f, 0.f, 0.f, 0.f};
            if (rowBase + r < M && k0 + c < K) {
                v = *reinterpret_cast<const float4 *>(&A[(rowBase + r) * K +
                                                          k0 + c]);
            }
            As[c * BM + r] = v.x;
            As[(c + 1) * BM + r] = v.y;
            As[(c + 2) * BM + r] = v.z;
            As[(c + 3) * BM + r] = v.w;
        }
#pragma unroll
        for (int l = 0; l < bLoads; ++l) {
            int off = (tid + l * nthreads) * 4;
            int r = off / BN, c = off % BN;
            float4 v = {0.f, 0.f, 0.f, 0.f};
            if (k0 + r < K && colBase + c < N) {
                v = *reinterpret_cast<const float4 *>(&B[(k0 + r) * N +
                                                          colBase + c]);
            }
            *reinterpret_cast<float4 *>(&Bs[off]) = v;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float regA[TM], regB[2][TN / 2];
#pragma unroll
            for (int i = 0; i < TM; i += 4) {
                float4 a = *reinterpret_cast<const float4 *>(
                    &As[kk * BM + warpRowBase + tRow * TM + i]);
                regA[i] = a.x;
                regA[i + 1] = a.y;
                regA[i + 2] = a.z;
                regA[i + 3] = a.w;
            }
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                float4 b = *reinterpret_cast<const float4 *>(
                    &Bs[kk * BN + warpColBase + g * (WN / 2) + tCol * (TN / 2)]);
                regB[g][0] = b.x;
                regB[g][1] = b.y;
                regB[g][2] = b.z;
                regB[g][3] = b.w;
            }
#pragma unroll
            for (int g = 0; g < 2; ++g)
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int j = 0; j < TN / 2; ++j)
                        acc[g][i][j] += regA[i] * regB[g][j];
        }
        __syncthreads();
    }

    // Epilogue: chunk g covers columns [g*WN/2, g*WN/2 + 16) of the warp
    // tile, 4 per thread.
#pragma unroll
    for (int g = 0; g < 2; ++g) {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            int row = rowBase + warpRowBase + tRow * TM + i;
            int col = colBase + warpColBase + g * (WN / 2) + tCol * 4;
            if (row < M && col < N) {
                *reinterpret_cast<float4 *>(&C[row * N + col]) =
                    make_float4(acc[g][i][0], acc[g][i][1], acc[g][i][2],
                                acc[g][i][3]);
            }
        }
    }
}

void launch_k9(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream) {
    if (shape.K % 4 != 0 || shape.N % 4 != 0) {
        launch_k5(A, B, C, shape, stream);
        return;
    }
    constexpr int BM = 128, BN = 128, BK = 32, WM = 64, WN = 32;
    dim3 block((BM / WM) * (BN / WN) * 32);
    dim3 grid((shape.N + BN - 1) / BN, (shape.M + BM - 1) / BM);
    sgemm_k9_warptile<BM, BN, BK, WM, WN><<<grid, block, 0, stream>>>(
        shape.M, shape.N, shape.K, A, B, C);
}
