// Benchmark harness: runs one kernel, validates against a reference,
// reports GFLOPS.
//
//   sgemm_bench --kernel N --size M [--m M --n N --k K] --iters I
//               [--csv] [--no-check] [--validate-strict]
//
// Validation uses cuBLAS when the binary was built with it, otherwise a
// CPU reference (full for small problems, sampled for large ones).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <random>
#include <vector>

#include "common.h"
#include "cpu_ref.h"
#include "kernels.h"

#ifdef SGEMM_USE_CUBLAS
#include <cublas_v2.h>
#endif

#ifdef SGEMM_USE_CUBLAS
static cublasHandle_t baseline;
static void blas_check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS status %d\n", int(status));
        exit(EXIT_FAILURE);
    }
}

static void launch_baseline(const float *A, const float *B, float *C, GemmShape s,
                            cudaStream_t) {
    const float alpha = 1, beta = 0;
    blas_check(cublasSgemm(baseline, CUBLAS_OP_N, CUBLAS_OP_N, s.N, s.M, s.K,
                           &alpha, B, s.N, A, s.K, &beta, C, s.N));
}
#endif

static const KernelEntry kKernels[] = {
    #ifdef SGEMM_USE_CUBLAS
    {0, "cublas_fp32", launch_baseline},
#endif
    {1, "naive", launch_k1},
    {2, "coalesced", launch_k2},
    {3, "smem_blocking", launch_k3},
    {4, "blocktile_1d", launch_k4},
    {5, "blocktile_2d", launch_k5},
    {6, "vectorized", launch_k6},
    {7, "bank_conflict_free", launch_k7},
    {8, "autotuned", launch_k8},
    {9, "warp_tiling", launch_k9},
    {10, "double_buffer", launch_k10},
    {11, "stream_k", launch_k11},
    {12, "tc_tf32_fp32", launch_k12},
};

static void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s --kernel N --size S [--m M --n N --k K] --iters I "
            "[--csv] [--no-check] [--validate-strict] [--errors PATH]\n"
            "           [--swizzle F]\n",
            prog);
}

static void fill_random(std::vector<float> &v, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto &x : v) x = dist(gen);
}

// Reference C = A @ B into `ref` (row-major, size M*N).
static bool compute_reference(const float *A, const float *B, float *ref,
                              GemmShape s, const float *d_A, const float *d_B,
                              bool full) {
#ifdef SGEMM_USE_CUBLAS
    cublasHandle_t handle;
    if (cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS) {
        if (cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS)
            std::exit(EXIT_FAILURE);
        float *d_ref = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ref, sizeof(float) * s.M * s.N));
        CUDA_CHECK(cudaMemset(d_ref, 0, sizeof(float) * s.M * s.N));
        const float alpha = 1.0f, beta = 0.0f;
        // Row-major C = A@B  <=>  col-major C^T = B^T A^T.
        cublasStatus_t st =
            cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, s.N, s.M, s.K, &alpha,
                        d_B, s.N, d_A, s.K, &beta, d_ref, s.N);
        if (st == CUBLAS_STATUS_SUCCESS) {
            CUDA_CHECK(cudaMemcpy(ref, d_ref, sizeof(float) * s.M * s.N,
                                  cudaMemcpyDeviceToHost));
            cudaFree(d_ref);
            cublasDestroy(handle);
            return true;
        }
        cudaFree(d_ref);
        cublasDestroy(handle);
    }
#endif
    if (full) {
        cpu_sgemm_ref(A, B, ref, s.M, s.N, s.K);
        return true;
    }
    return false;
}

static double relative_error(double err, float reference) {
    if (err == 0) return 0;
    return reference == 0 ? INFINITY : err / std::fabs(double(reference));
}

int main(int argc, char **argv) {
    int kernel_id = -1;
    long long size = -1, M = -1, N = -1, K = -1;
    int iters = 10, swizzle = 1;
    const char *errors_path = nullptr;
    bool csv = false, check = true, strict = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char *name) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", name);
                exit(EXIT_FAILURE);
            }
            return argv[++i];
        };
        if (a == "--kernel") kernel_id = atoi(next("--kernel"));
        else if (a == "--size") size = atoll(next("--size"));
        else if (a == "--m") M = atoll(next("--m"));
        else if (a == "--n") N = atoll(next("--n"));
        else if (a == "--k") K = atoll(next("--k"));
        else if (a == "--iters") iters = atoi(next("--iters"));
        else if (a == "--csv") csv = true;
        else if (a == "--errors") errors_path = next("--errors");
        else if (a == "--swizzle") swizzle = atoi(next("--swizzle"));
        else if (a == "--validate-strict") strict = true;
        else if (a == "--no-check") check = false;
        else { usage(argv[0]); return EXIT_FAILURE; }
    }

    if (size > 0) { M = N = K = size; }
    if (swizzle < 1 || swizzle > 8 || (swizzle != 1 && kernel_id != 9) ||
        (errors_path && (!check || kernel_id != 12)) || (strict && (!check || kernel_id != 12)) || iters <= 0 || kernel_id < 0 || M <= 0 || N <= 0 || K <= 0) {
        usage(argv[0]);
        return EXIT_FAILURE;
    }

    const KernelEntry *entry = nullptr;
    for (const auto &e : kKernels) {
        if (e.id == kernel_id) entry = &e;
    }
    if (!entry) {
        fprintf(stderr, "unknown kernel id %d\n", kernel_id);
        return EXIT_FAILURE;
    }

    bool fallback = kernel_id == 12 && !k12_uses_tensor_cores();
    if (strict && fallback) {
        fprintf(stderr, "Strict K12 validation requires an SM80+ build and GPU.\n");
        return EXIT_FAILURE;
    }
    const char *name = fallback ? "k10_fallback" : entry->name;
    GemmShape s{(int)M, (int)N, (int)K};
    size_t bytesA = sizeof(float) * (size_t)s.M * s.K;
    size_t bytesB = sizeof(float) * (size_t)s.K * s.N;
    size_t bytesC = sizeof(float) * (size_t)s.M * s.N;

    std::vector<float> h_A(bytesA / 4), h_B(bytesB / 4), h_C(bytesC / 4, 0.0f);
    fill_random(h_A, 42);
    fill_random(h_B, 43);

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytesA));
    CUDA_CHECK(cudaMalloc(&d_B, bytesB));
    CUDA_CHECK(cudaMalloc(&d_C, bytesC));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytesB, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_C, 0, bytesC));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    if (kernel_id == 9) set_k9_swizzle(swizzle);
#ifdef SGEMM_USE_CUBLAS
    if (kernel_id == 0) {
        blas_check(cublasCreate(&baseline));
        blas_check(cublasSetStream(baseline, stream));
        blas_check(cublasSetMathMode(baseline, CUBLAS_PEDANTIC_MATH));
    }
#endif
    bool passed = true;
    // Correctness.
    double max_abs = 0.0, max_rel = 0.0;
    bool checked = false;
    if (check) {
        entry->fn(d_A, d_B, d_C, s, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaGetLastError());

        std::vector<float> h_out(bytesC / 4);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_C, bytesC, cudaMemcpyDeviceToHost));

        if (errors_path && !fallback) {
            // Sample a reproducible set of sequential, round-to-nearest FP32 FMA dots.
            FILE *out = fopen(errors_path, "w");
            if (!out) { perror(errors_path); return EXIT_FAILURE; }
            fprintf(out, "index,output,fp32_fma,abs_error\n");
            std::mt19937_64 rng(7);
            std::uniform_int_distribution<size_t> index(0, h_out.size()-1);
            for (int t = 0; t < 4096; ++t) {
                size_t pos = index(rng), r = pos/s.N, c = pos%s.N;
                float value = 0;
                for (int k = 0; k < s.K; ++k)
                    value = std::fma(h_A[r*s.K+k], h_B[size_t(k)*s.N+c], value);
                fprintf(out, "%zu,%.9g,%.9g,%.9g\n", pos, h_out[pos], value,
                        std::fabs(double(h_out[pos])-value));
            }
            if (fclose(out)) { perror(errors_path); return EXIT_FAILURE; }
        }
        // Full reference for problems up to ~2048^3 without cuBLAS;
        // sampled reference otherwise.
        bool full_ok = true;
#ifdef SGEMM_USE_CUBLAS
        full_ok = true;
#else
        full_ok = ((double)s.M * s.N * s.K <= 8.0e9);
#endif
        std::vector<float> ref;
        if (full_ok) {
            ref.resize(bytesC / 4);
            checked = compute_reference(h_A.data(), h_B.data(), ref.data(), s,
                                        d_A, d_B, true);
            if (checked) {
                for (size_t i = 0; i < ref.size(); ++i) {
                    double err = std::fabs((double)h_out[i] - ref[i]);
                    if (!std::isfinite(err)) err = INFINITY;
                    double rel = relative_error(err, ref[i]);
                    max_abs = std::max(max_abs, err);
                    max_rel = std::max(max_rel, rel);
                }
            }
        } else {
            const int n_samples = 4096;
            std::vector<long long> idx(n_samples);
            std::mt19937_64 gen(7);
            std::uniform_int_distribution<long long> dist(
                0, (long long)s.M * s.N - 1);
            for (auto &x : idx) x = dist(gen);
            std::vector<float> ref_s(n_samples);
            cpu_sgemm_ref_sampled(h_A.data(), h_B.data(), ref_s.data(),
                                  idx.data(), n_samples, s.M, s.N, s.K);
            checked = true;
            for (int t = 0; t < n_samples; ++t) {
                double err = std::fabs((double)h_out[idx[t]] - ref_s[t]);
                if (!std::isfinite(err)) err = INFINITY;
                double rel = relative_error(err, ref_s[t]);
                max_abs = std::max(max_abs, err);
                max_rel = std::max(max_rel, rel);
            }
        }
        if (max_rel > (strict ? 1e-5 : 1e-2)) {
            fprintf(stderr,
                    "FAIL kernel=%d M=%d N=%d K=%d max_abs=%.6g max_rel=%.6g\n",
                    kernel_id, s.M, s.N, s.K, max_abs, max_rel);
            passed = false;
        }
    }

    // Warmup.
    for (int i = 0; i < 3; ++i) entry->fn(d_A, d_B, d_C, s, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0, stream));
    for (int i = 0; i < iters; ++i) entry->fn(d_A, d_B, d_C, s, stream);
    CUDA_CHECK(cudaEventRecord(t1, stream));
    CUDA_CHECK(cudaEventSynchronize(t1));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    double sec = ms / 1000.0 / iters;
    double gflops = 2.0 * s.M * s.N * s.K / sec / 1e9;

    if (csv) {
        printf("%d,%s,%d,%d,%d,%d,%.4f,%.2f,%d,%.9g,%.9g\n", kernel_id,
               name, s.M, s.N, s.K, iters, sec * 1e3, gflops,
               checked ? 1 : 0, max_abs, max_rel);
    } else {
        printf("kernel %2d (%-16s) M=%d N=%d K=%d  %8.3f ms  %9.2f GFLOP/s",
               kernel_id, name, s.M, s.N, s.K, sec * 1e3, gflops);
        if (checked) printf("  max_abs=%.3g max_rel=%.3g", max_abs, max_rel);
        printf("\n");
    }

    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
#ifdef SGEMM_USE_CUBLAS
    if (kernel_id == 0) blas_check(cublasDestroy(baseline));
#endif
    cudaStreamDestroy(stream);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    return passed ? 0 : 2;
}
