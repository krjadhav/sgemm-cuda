#include "cpu_ref.h"

#ifdef _OPENMP
#include <omp.h>
#endif

void cpu_sgemm_ref(const float *A, const float *B, float *C, int M, int N,
                   int K) {
    const int BK = 64;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            C[i * N + j] = 0.0f;
        }
        for (int kk = 0; kk < K; kk += BK) {
            int kend = (kk + BK < K) ? kk + BK : K;
            for (int k = kk; k < kend; ++k) {
                float a = A[i * K + k];
                for (int j = 0; j < N; ++j) {
                    C[i * N + j] += a * B[k * N + j];
                }
            }
        }
    }
}

void cpu_sgemm_ref_sampled(const float *A, const float *B, float *out,
                           const long long *indices, int num_samples, int M,
                           int N, int K) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int s = 0; s < num_samples; ++s) {
        long long idx = indices[s];
        int i = (int)(idx / N);
        int j = (int)(idx % N);
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[i * K + k] * B[k * N + j];
        }
        out[s] = acc;
    }
    (void)M;
}
