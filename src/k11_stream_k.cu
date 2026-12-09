#include "kernels.h"
#include "warp_tile.cuh"
#include <map>
#include <tuple>

namespace {
using namespace warp_tile;
using Index = long long;

// Partition the flattened (tile, K-stage) space into contiguous intervals.
// Only the first and last tiles of an interval can need workspace.
__global__ void stream_k(const float *A, const float *B, float *C, GemmShape s,
                         int cols, int depth, Index units, float *partial, int *flags) {
    __shared__ Stage stage;
    Index pos = units * blockIdx.x / gridDim.x;
    Index end = units * (blockIdx.x + 1) / gridDim.x;
    while (pos < end) {
        int id = pos / depth, first = pos % depth;
        int count = min(Index(depth - first), end - pos);
        int row = id / cols * BM, col = id % cols * BN;
        Tile tile;
        Loads loads;
        for (int k = first; k < first + count; ++k) {
            loads.fetch(A, B, s, row, col, k * BK);
            loads.publish(stage);
            __syncthreads();
            tile.compute(stage);
            __syncthreads();
        }
        if (count == depth) {
            tile.store(C, row, col, s.M, s.N);
        } else {
            int slot = 2 * blockIdx.x + (first == 0);
            tile.store(partial + size_t(slot)*BM*BN, 0, 0, BM, BN);
            if (threadIdx.x == 0) atomicAdd(flags + id, 1);
        }
        pos += count;
    }
}

// The stream orders this pass after every producer, without an inter-CTA spin.
__global__ void fixup(float *C, GemmShape s, int cols, int depth, Index units,
                      int workers, const float *partial, const int *flags) {
    int id = blockIdx.x, pieces = flags[id];
    if (!pieces) return;
    Index start = Index(id) * depth;
    int owner = ((start + 1) * workers - 1) / units;
    for (int off = threadIdx.x; off < BM*BN; off += blockDim.x) {
        int row = id / cols * BM + off / BN, col = id % cols * BN + off % BN;
        if (row >= s.M || col >= s.N) continue;
        float sum = 0;
        for (int i = 0; i < pieces; ++i) {
            int slot = 2*(owner+i) + (i == 0);
            sum += partial[size_t(slot)*BM*BN + off];
        }
        C[row*s.N + col] = sum;
    }
}

struct Workspace {
    float *partial = nullptr;
    int *flags = nullptr;
    int workers;
    ~Workspace() {
        if (partial) cudaFree(partial);
        if (flags) cudaFree(flags);
    }
};
}

void launch_k11(const float *A, const float *B, float *C, GemmShape s, cudaStream_t stream) {
    using namespace warp_tile;
    if (s.K % 4 || s.N % 4) return launch_k5(A, B, C, s, stream);
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    int cols = (s.N+BN-1)/BN, tiles = cols*((s.M+BM-1)/BM);
    int depth = (s.K+BK-1)/BK;
    Index units = Index(tiles)*depth;
    using Key = std::tuple<int, cudaStream_t, int, int, int>;
    thread_local std::map<Key, Workspace> cache;
    auto &w = cache[{dev, stream, s.M, s.N, s.K}];
    if (!w.flags) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        int resident;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, stream_k, threads, 0));
        if (!resident) return launch_k9(A, B, C, s, stream);
        w.workers = std::min<Index>(units, prop.multiProcessorCount);
        CUDA_CHECK(cudaMalloc(&w.partial, size_t(2)*w.workers*BM*BN*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&w.flags, tiles*sizeof(int)));
    }
    CUDA_CHECK(cudaMemsetAsync(w.flags, 0, tiles*sizeof(int), stream));
    stream_k<<<w.workers, threads, 0, stream>>>(A,B,C,s,cols,depth,units,w.partial,w.flags);
    fixup<<<tiles, threads, 0, stream>>>(C,s,cols,depth,units,w.workers,w.partial,w.flags);
}
