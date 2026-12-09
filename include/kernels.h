#pragma once

#include "common.h"

void launch_k1(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream);
void launch_k2(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream);
void launch_k3(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream);
void launch_k4(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream);
void launch_k5(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream);
void launch_k6(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream);
void launch_k7(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream);
void launch_k8(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream);
void launch_k9(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream);
void launch_k10(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream);
void launch_k11(const float *A, const float *B, float *C, GemmShape shape,
                cudaStream_t stream);
bool k12_uses_tensor_cores();
void launch_k12(const float *A, const float *B, float *C, GemmShape shape,
                cudaStream_t stream);
void set_k9_swizzle(int factor);
