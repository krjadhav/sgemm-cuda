#include "common.h"
#include "kernels.h"
#include "tiled_sgemm.cuh"

// K7: bank-conflict elimination on top of K6. The thread microtile is split
// into two 4-wide groups strided by BM/2 and BN/2 so warp-wide shared-memory
// reads hit distinct banks (see tiled_sgemm.cuh).
void launch_k7(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream) {
    if (shape.K % 4 != 0 || shape.N % 4 != 0) {
        launch_k5(A, B, C, shape, stream);
        return;
    }
    launch_tiled_strided<128, 128, 16>(A, B, C, shape, stream);
}
