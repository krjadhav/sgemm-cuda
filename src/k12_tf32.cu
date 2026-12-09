#include "kernels.h"

namespace {
#if __CUDA_ARCH__ >= 800
template<int N>
__device__ void split(const unsigned (&raw)[N], unsigned (&part)[3][N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
        float residual = __uint_as_float(raw[i]);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(part[j][i]) : "f"(residual));
            residual = __fsub_rn(residual, __uint_as_float(part[j][i]));
        }
    }
}

__device__ void mma(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

__global__ void tc_kernel(const float *A, const float *B, float *C, GemmShape s) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) float a[16][8], bt[8][8];
    int lane = threadIdx.x, row = blockIdx.y*16, col = blockIdx.x*8;
    float sum[4] = {};
    for (int k = 0; k < s.K; k += 8) {
        for (int i = lane; i < 128; i += 32) {
            int r = row + i/8, kk = k + i%8;
            a[i/8][i%8] = r < s.M && kk < s.K ? A[r*s.K+kk] : 0;
        }
        for (int i = lane; i < 64; i += 32) {
            int kk = k + i/8, c = col + i%8;
            bt[i%8][i/8] = kk < s.K && c < s.N ? B[kk*s.N+c] : 0;
        }
        __syncwarp();
        // Each aligned 16-byte row is four whole FP32 words. ldmatrix.b16
        // transports their bits unchanged, one 32-bit word per lane.
        unsigned addrA = __cvta_generic_to_shared(&a[lane%16][4*(lane/16)]);
        unsigned addrB = __cvta_generic_to_shared(&bt[lane%8][4*((lane/8)%2)]);
        unsigned rawA[4], rawB[2];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(rawA[0]), "=r"(rawA[1]), "=r"(rawA[2]), "=r"(rawA[3])
                     : "r"(addrA) : "memory");
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(rawB[0]), "=r"(rawB[1]) : "r"(addrB) : "memory");
        __syncwarp();
        unsigned ap[3][4], bp[3][2];
        split(rawA, ap);
        split(rawB, bp);
        float correction[4] = {}, leading[4] = {};
        mma(correction, ap[2], bp[0]);
        mma(correction, ap[1], bp[1]);
        mma(correction, ap[0], bp[2]);
        mma(correction, ap[1], bp[0]);
        mma(correction, ap[0], bp[1]);
        mma(leading, ap[0], bp[0]);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            sum[i] = __fadd_rn(sum[i], __fadd_rn(leading[i], correction[i]));
    }
    for (int i = 0; i < 4; ++i) {
        int r = row + lane/4 + 8*(i/2), c = col + 2*(lane%4) + i%2;
        if (r < s.M && c < s.N) C[r*s.N+c] = sum[i];
    }
#endif
}
}

bool k12_uses_tensor_cores() {
    cudaFuncAttributes attr;
    CUDA_CHECK(cudaFuncGetAttributes(&attr, tc_kernel));
    return attr.binaryVersion >= 80 && attr.ptxVersion >= 80;
}

void launch_k12(const float *A, const float *B, float *C, GemmShape s, cudaStream_t stream) {
    if (!k12_uses_tensor_cores()) return launch_k10(A, B, C, s, stream);
    tc_kernel<<<dim3((s.N+7)/8, (s.M+15)/16), 32, 0, stream>>>(A, B, C, s);
}
