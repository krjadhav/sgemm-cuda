#pragma once

// Row-major C = A @ B. A: MxK, B: KxN, C: MxN.
void cpu_sgemm_ref(const float *A, const float *B, float *C, int M, int N,
                   int K);

// Fills `out` (size num_samples) with reference values for the given
// row-major indices into an MxN output matrix. Used to validate large
// problems where a full CPU reference is too slow.
void cpu_sgemm_ref_sampled(const float *A, const float *B, float *out,
                           const long long *indices, int num_samples, int M,
                           int N, int K);
