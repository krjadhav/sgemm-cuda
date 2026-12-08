#include "common.h"
#include "kernels.h"

// K6: vectorized GMEM<->SMEM transfers with float4 and an As tile stored
// transposed ([BK][BM]) so inner-loop A reads are unit-stride in SMEM.
// Requires K % 4 == 0 and N % 4 == 0; otherwise falls back to K5.
template <int BM, int BN, int BK, int TM, int TN>
__global__ void sgemm_k6_vec(int M, int N, int K, const float *__restrict__ A,
                             const float *__restrict__ B,
                             float *__restrict__ C) {
    __shared__ float As[BK * BM];  // transposed: As[k][row]
    __shared__ float Bs[BK * BN];

    const int tid = threadIdx.x;
    const int nthreads = (BM / TM) * (BN / TN);

    const int rowBase = blockIdx.y * BM;
    const int colBase = blockIdx.x * BN;

    const int threadRow = tid / (BN / TN);
    const int threadCol = tid % (BN / TN);

    float acc[TM][TN] = {};

    // Number of float4 loads per thread.
    const int aLoads = BM * BK / 4 / nthreads;
    const int bLoads = BK * BN / 4 / nthreads;

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int l = 0; l < aLoads; ++l) {
            int off = (tid + l * nthreads) * 4;  // index into BM*BK tile
            int r = off / BK, c = off % BK;
            float4 v = {0.f, 0.f, 0.f, 0.f};
            if (rowBase + r < M && k0 + c < K) {
                v = *reinterpret_cast<const float4 *>(&A[(rowBase + r) * K +
                                                          k0 + c]);
            }
            // Scatter into transposed As.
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
#pragma unroll
            for (int i = 0; i < TM; i += 4) {
                float4 v = *reinterpret_cast<const float4 *>(
                    &As[kk * BM + threadRow * TM + i]);
                regA[i] = v.x;
                regA[i + 1] = v.y;
                regA[i + 2] = v.z;
                regA[i + 3] = v.w;
            }
#pragma unroll
            for (int j = 0; j < TN; j += 4) {
                float4 v = *reinterpret_cast<const float4 *>(
                    &Bs[kk * BN + threadCol * TN + j]);
                regB[j] = v.x;
                regB[j + 1] = v.y;
                regB[j + 2] = v.z;
                regB[j + 3] = v.w;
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
    for (int i = 0; i < TM; ++i) {
        int row = rowBase + threadRow * TM + i;
#pragma unroll
        for (int j = 0; j < TN; j += 4) {
            int col = colBase + threadCol * TN + j;
            if (row < M && col < N) {
                *reinterpret_cast<float4 *>(&C[row * N + col]) =
                    make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2],
                                acc[i][j + 3]);
            }
        }
    }
}

void launch_k6(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream) {
    if (shape.K % 4 != 0 || shape.N % 4 != 0) {
        launch_k5(A, B, C, shape, stream);
        return;
    }
    constexpr int BM = 128, BN = 128, BK = 16, TM = 8, TN = 8;
    dim3 block((BM / TM) * (BN / TN));
    dim3 grid((shape.N + BN - 1) / BN, (shape.M + BM - 1) / BM);
    sgemm_k6_vec<BM, BN, BK, TM, TN><<<grid, block, 0, stream>>>(
        shape.M, shape.N, shape.K, A, B, C);
}
