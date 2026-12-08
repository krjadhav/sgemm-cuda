#include <map>
#include <tuple>

#include "common.h"
#include "kernels.h"
#include "tiled_sgemm.cuh"

// K8: autotuned tile sizes. On first sight of a shape, each candidate
// configuration is timed on the live problem and the fastest is cached for
// subsequent calls. This measures the *actual* optimum on the current GPU
// rather than relying on a hard-coded configuration.

namespace {

using LaunchFn = void (*)(const float *, const float *, float *, GemmShape,
                          cudaStream_t);

struct Candidate {
    const char *name;
    LaunchFn fn;
};

template <int BM, int BN, int BK>
void launch_cfg(const float *A, const float *B, float *C, GemmShape shape,
                cudaStream_t stream) {
    launch_tiled_strided<BM, BN, BK>(A, B, C, shape, stream);
}

const Candidate kCandidates[] = {
    {"128x128x16", launch_cfg<128, 128, 16>},
    {"128x128x32", launch_cfg<128, 128, 32>},
    {"128x128x8", launch_cfg<128, 128, 8>},
    {"128x64x16", launch_cfg<128, 64, 16>},
    {"64x128x16", launch_cfg<64, 128, 16>},
    {"64x64x16", launch_cfg<64, 64, 16>},
    {"64x64x32", launch_cfg<64, 64, 32>},
    {"256x128x16", launch_cfg<256, 128, 16>},
};

using Key = std::tuple<int, int, int>;
std::map<Key, int> g_best;

int tune(const float *A, const float *B, float *C, GemmShape shape,
         cudaStream_t stream) {
    constexpr int kTuneIters = 3;
    int best = 0;
    float bestMs = 1e30f;
    for (int c = 0; c < (int)(sizeof(kCandidates) / sizeof(kCandidates[0]));
         ++c) {
        // Warmup + timing on the live buffers.
        kCandidates[c].fn(A, B, C, shape, stream);
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        cudaEventRecord(t0, stream);
        for (int i = 0; i < kTuneIters; ++i)
            kCandidates[c].fn(A, B, C, shape, stream);
        cudaEventRecord(t1, stream);
        cudaEventSynchronize(t1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, t0, t1);
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
        if (ms < bestMs) {
            bestMs = ms;
            best = c;
        }
    }
    return best;
}

}  // namespace

void launch_k8(const float *A, const float *B, float *C, GemmShape shape,
               cudaStream_t stream) {
    if (shape.K % 4 != 0 || shape.N % 4 != 0) {
        launch_k5(A, B, C, shape, stream);
        return;
    }
    Key key{shape.M, shape.N, shape.K};
    auto it = g_best.find(key);
    if (it == g_best.end()) {
        it = g_best.emplace(key, tune(A, B, C, shape, stream)).first;
        fprintf(stderr, "[k8 autotune] M=%d N=%d K=%d -> %s\n", shape.M,
                shape.N, shape.K, kCandidates[it->second].name);
    }
    kCandidates[it->second].fn(A, B, C, shape, stream);
}
