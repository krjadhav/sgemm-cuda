#pragma once
#include "common.h"

namespace warp_tile {
constexpr int BM = 128, BN = 128, BK = 32, threads = 256;
constexpr int vectors = BM * BK / (4 * threads);

struct alignas(16) Stage {
    float a[BK][BM], b[BK][BN];
};

struct Loads {
    float4 a[vectors], b[vectors];
    __device__ void fetch(const float *A, const float *B, GemmShape s,
                          int row, int col, int k) {
#pragma unroll
        for (int i = 0; i < vectors; ++i) {
            int off = (threadIdx.x + i * threads) * 4;
            int ar = row + off / BK, ak = k + off % BK;
            int bk = k + off / BN, bc = col + off % BN;
            a[i] = ar < s.M && ak < s.K
                ? *reinterpret_cast<const float4 *>(A + ar*s.K + ak)
                : make_float4(0,0,0,0);
            b[i] = bk < s.K && bc < s.N
                ? *reinterpret_cast<const float4 *>(B + bk*s.N + bc)
                : make_float4(0,0,0,0);
        }
    }
    __device__ void publish(Stage &stage) const {
#pragma unroll
        for (int i = 0; i < vectors; ++i) {
            int off = (threadIdx.x + i * threads) * 4;
            int r = off / BK, k = off % BK;
            stage.a[k][r] = a[i].x;
            stage.a[k+1][r] = a[i].y;
            stage.a[k+2][r] = a[i].z;
            stage.a[k+3][r] = a[i].w;
            *reinterpret_cast<float4 *>(&stage.b[off / BN][off % BN]) = b[i];
        }
    }
};

struct Tile {
    float acc[2][8][4] = {};
    const int row = (threadIdx.x / 128) * 64 + (threadIdx.x % 32 / 4) * 8;
    const int col = (threadIdx.x / 32 % 4) * 32 + (threadIdx.x % 4) * 4;

    __device__ void compute(const Stage &stage) {
#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int g = 0; g < 2; ++g)
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[g][i][j] += stage.a[k][row+i] * stage.b[k][col+16*g+j];
        }
    }
    __device__ void store(float *C, int r, int c, int M, int N) const {
#pragma unroll
        for (int g = 0; g < 2; ++g)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int y = r + row + i, x = c + col + 16*g;
                if (y < M && x < N)
                    *reinterpret_cast<float4 *>(C + y*N+x) =
                        make_float4(acc[g][i][0], acc[g][i][1], acc[g][i][2], acc[g][i][3]);
            }
    }
};
}
