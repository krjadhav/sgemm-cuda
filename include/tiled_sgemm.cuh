#pragma once

#include "common.h"

// Bank-conflict-free tiled SGEMM (used by K7 and K8).
//
// Same structure as K6 (float4 transfers, transposed As) but each thread's
// 8x8 microtile is split into two 4-wide groups at stride BM/2 (rows) and
// BN/2 (columns). Within a warp, the 16 thread-columns then touch 32
// distinct shared-memory banks per phase instead of colliding 2-way, which
// removes the bank conflicts of the contiguous TN=8 layout.
template <int BM, int BN, int BK>
__global__ void sgemm_tiled_strided(int M, int N, int K,
                                    const float *__restrict__ A,
                                    const float *__restrict__ B,
                                    float *__restrict__ C) {
    static_assert(BM % 16 == 0 && BN % 16 == 0 && BK % 4 == 0,
                  "tile sizes must keep float4 alignment");
    constexpr int TM = 8, TN = 8;
    constexpr int nthreads = (BM / TM) * (BN / TN);

    __shared__ float As[BK * BM];  // transposed: As[k][row]
    __shared__ float Bs[BK * BN];

    const int tid = threadIdx.x;
    const int rowBase = blockIdx.y * BM;
    const int colBase = blockIdx.x * BN;

    const int threadRow = tid / (BN / TN);
    const int threadCol = tid % (BN / TN);

    float acc[TM][TN] = {};

    constexpr int aLoads = BM * BK / 4 / nthreads;
    constexpr int bLoads = BK * BN / 4 / nthreads;
    static_assert(aLoads >= 1 && bLoads >= 1, "tile too small for block");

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
            float regA[TM], regB[TN];
            // Two 4-row groups at stride BM/2; two 4-col groups at BN/2.
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                float4 a = *reinterpret_cast<const float4 *>(
                    &As[kk * BM + g * (BM / 2) + threadRow * 4]);
                regA[g * 4 + 0] = a.x;
                regA[g * 4 + 1] = a.y;
                regA[g * 4 + 2] = a.z;
                regA[g * 4 + 3] = a.w;
                float4 b = *reinterpret_cast<const float4 *>(
                    &Bs[kk * BN + g * (BN / 2) + threadCol * 4]);
                regB[g * 4 + 0] = b.x;
                regB[g * 4 + 1] = b.y;
                regB[g * 4 + 2] = b.z;
                regB[g * 4 + 3] = b.w;
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += regA[i] * regB[j];
        }
        __syncthreads();
    }

#pragma unroll
    for (int g = 0; g < 2; ++g) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int row = rowBase + g * (BM / 2) + threadRow * 4 + i;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int col = colBase + h * (BN / 2) + threadCol * 4;
                if (row < M && col < N) {
                    *reinterpret_cast<float4 *>(&C[row * N + col]) =
                        make_float4(acc[g * 4 + i][h * 4 + 0],
                                    acc[g * 4 + i][h * 4 + 1],
                                    acc[g * 4 + i][h * 4 + 2],
                                    acc[g * 4 + i][h * 4 + 3]);
                }
            }
        }
    }
}

// Launch helper shared by K7/K8. Requires K % 4 == 0 and N % 4 == 0 for the
// float4 path; callers must check and fall back otherwise.
template <int BM, int BN, int BK>
inline void launch_tiled_strided(const float *A, const float *B, float *C,
                                 GemmShape shape, cudaStream_t stream) {
    constexpr int nthreads = (BM / 8) * (BN / 8);
    dim3 block(nthreads);
    dim3 grid((shape.N + BN - 1) / BN, (shape.M + BM - 1) / BM);
    sgemm_tiled_strided<BM, BN, BK><<<grid, block, 0, stream>>>(
        shape.M, shape.N, shape.K, A, B, C);
}
