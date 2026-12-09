# sgemm-cuda

Twelve CUDA kernels that multiply two FP32 matrices, each one fixing the bottleneck
of the last: from a naive dot-product loop to a tensor-core kernel that emulates
FP32 accuracy while beating the FP32 SIMT ceiling. The point is not to replace
cuBLAS. The point is to learn exactly which hardware behaviors decide GEMM
performance — coalescing, shared-memory reuse, register blocking, occupancy,
scheduling — and to push one step past the usual stopping point.

> **Benchmarks are pending a GPU run.** This repo was developed on a machine
> without an NVIDIA GPU. Every kernel compiles for SM80/86/89 in CI, correctness
> logic and Stream-K fixup ownership are verified host-side, but no GFLOPS
> numbers below are measured yet. Run the full sweep yourself in one click:
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](notebooks/run_on_colab.ipynb)

## Results (pending GPU run)

Target hardware: A6000-class (GA102, 84 SMs, 38.7 TFLOP/s FP32 SIMT,
~150 TFLOP/s TF32 tensor cores, 768 GB/s GMEM). Numbers land here after the
sweep; the plot panels in `results/` currently render as "pending user GPU run".

| Kernel | Name | GFLOP/s @4092³ | vs cuBLAS FP32 |
|--------|------|----------------|----------------|
| 0 | cuBLAS FP32 (baseline) | pending | 100% |
| 1 | naive | pending | — |
| 2 | coalesced GMEM | pending | — |
| 3 | shared-memory tiling | pending | — |
| 4 | 1D register blocktile | pending | — |
| 5 | 2D register blocktile | pending | — |
| 6 | float4 + transposed As | pending | — |
| 7 | bank-conflict-free microtile | pending | — |
| 8 | runtime autotuned | pending | — |
| 9 | warp tiling (+ L2 swizzle) | pending | — |
| 10 | double-buffered pipeline | pending | — |
| 11 | Stream-K scheduling | pending | — |
| 12 | TF32 tensor-core FP32 emulation | pending | — |

Expected ceilings, for context: a SIMT SGEMM on this GPU cannot exceed
38.7 TFLOP/s, and cuBLAS FP32 lands a bit below that. K12's six TF32 MMAs per
K-step cap it at ~150/6 ≈ 25 TFLOP/s — above SIMT peak on A100 (19.5), below it
on GA102. Which side of that crossover a given GPU falls on is one of the
things the sweep measures.

## The shape of the problem

SGEMM computes `C = α·A·B + β·C` on row-major FP32 matrices. For
M=N=K=4092:

- FLOPs: `2·4092³ ≈ 137 GFLOP`
- Minimum GMEM traffic: `3 × 4092² × 4B ≈ 201 MB` read, 67 MB written
- At 38.7 TFLOP/s and 768 GB/s: ~3.5 ms of math vs ~0.35 ms of minimum traffic

So a good SGEMM is compute-bound, but only if it keeps GMEM traffic anywhere
near the minimum. The naive kernel below misses that by three orders of
magnitude, and every kernel after it closes part of the gap.

## K1: Naive — one thread per output element

Each thread owns one entry of C and loops over the full K dot product. No
synchronization needed; nothing shared either.

```cuda
__global__ void sgemm_k1(const float *A, const float *B, float *C, Gemm s) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= s.M || col >= s.N) return;
    float sum = 0.f;
    for (int k = 0; k < s.K; ++k)
        sum += A[row * s.K + k] * B[k * s.N + col];
    C[row * s.N + col] = sum;
}
```

Threads in a warp walk down a column of B with stride N: every load lands in a
different 32-byte sector, so a warp of 32 loads pulls 32 cache lines where 4
would do. Worst-case traffic is ~`2·4092³` floats ≈ 548 GB per multiplication —
about 2700× the minimum. K1 is memory-bound by construction.

## K2: Coalesced GMEM access

Swap the thread mapping so `threadIdx.x` runs along columns of C. Within a
warp, stores to C and loads of B become contiguous (coalesced into few cache
lines), and loads of A broadcast — every thread in a row reads the same A
value. Same math, same FLOP count, several times faster, purely from access
pattern.

## K3: Shared-memory tiling

Give each block a BM×BN slab of C and stage BM×BK / BK×BN tiles of A and B
through shared memory (SMEM). Each GMEM value now gets reused BN (or BM) times
from SMEM instead of once from GMEM. Arithmetic intensity jumps from ~1 FLOP/byte
toward ~BM or ~BN FLOP/byte, which moves the kernel from the bandwidth roof
toward the compute roof.

## K4: 1D register blocktile

SMEM is still too slow to hit peak FLOP/s. Let each thread compute TM
consecutive rows of one C column, holding a strip of A values in registers so
each loaded value feeds TM FMAs. Register reuse stacks on top of SMEM reuse.

## K5: 2D register blocktile

Extend to a TM×TN microtile per thread: each inner step keeps a TM-strip of A
and a TN-strip of B in registers and issues TM×TN FMAs per pair of loads.
K5 is also the workhorse fallback for every later kernel when a shape is
unaligned (K % 4 ≠ 0 or N % 4 ≠ 0).

## K6: Vectorized loads and a transposed As

Two changes on top of K5:

- GMEM↔SMEM transfers move `float4` (16 bytes per thread per instruction),
  cutting instruction count and improving sector utilization.
- The A tile is stored transposed in SMEM as `As[BK][BM]`, so the inner-loop
  A reads become unit-stride instead of strided-by-BM.

Requires K % 4 == 0 and N % 4 == 0; otherwise falls back to K5.

## K7: Bank-conflict-free microtile

SMEM reads now dominate. A warp reading a row of As or Bs hits the same few
banks on every lane, serializing the load into N-way conflicts. K7 splits each
thread's microtile into two 4-wide groups strided by BM/2 and BN/2, so a
warp-wide SMEM read spreads across all 32 banks (see `include/tiled_sgemm.cuh`).

## K8: Runtime autotuning

Instead of hard-coding BM/BN/BK/TM/TN, K8 times every candidate configuration
on the live problem the first time it sees a shape, then caches the winner.
The optimum varies by GPU and shape; this measures the actual optimum on the
current device rather than inheriting someone else's.

## K9: Warp tiling

The block is 256 threads, but they are no longer interchangeable. One CTA
covers a 128×128 output slab per K-step (BK=32), split into eight 64×32 warp
tiles; each warp tile is 32 thread microtiles of 8×8. Scheduling work at warp
granularity keeps every lane's register strip hot and cuts SMEM traffic per
FMA further.

![Tile hierarchy: one 128x128 CTA tile = 8 warp tiles of 64x32 = 32 thread microtiles of 8x8](assets/diagrams/tile_hierarchy.png)

K9 also takes a `--swizzle F` flag (F ∈ {1,2,4,8}) that remaps CTA order to
mortar-style L2-friendly traversal; `scripts/run_colab.sh` profiles the L2
sector hit rate per factor with `ncu` when available.

## K10: Double-buffered pipeline

K10 overlaps GMEM loads with math using two 32 KiB SMEM stages plus a register
prefetch: while the current stage feeds the FMA loop, the next stage streams
in. The two stages require opting into dynamic shared memory
(`cudaFuncAttributeMaxDynamicSharedMemorySize`). The K5 fallback still covers
unaligned shapes.

## K11: Stream-K scheduling (novel contribution)

Classic data-parallel tiling assigns whole output tiles to SMs. When the tile
count is not a multiple of the SM count, the last wave runs nearly empty — on
a 32×32-tile problem with 84 SMs, wave 13 runs at a fraction of occupancy.
That sawtooth is wave quantization, and it costs real throughput at exactly the
sizes deep-learning shapes tend to hit.

Stream-K flattens the (tile, K-stage) space into work units and hands every SM
one contiguous interval, so all SMs finish within one unit of each other. Tiles
that span an interval boundary are written as partials to a workspace; a
separate lightweight fixup kernel — ordered after the producers by the CUDA
stream, with no inter-CTA spinning — adds the partials into C. Arrival flags
are L2-coherent `atomicAdd`s on global memory.

![Stream-K vs data-parallel: contiguous K-stage ranges per SM remove the wave-quantization sawtooth](assets/diagrams/stream_k_wave.png)

So far, fixup ownership is verified host-side: split-tile enumeration for
1–33 tiles with up to 32 workers matches hand-computed expectations. The
crossover curve (Stream-K vs K10 across sizes and aspect ratios) is what the
pending sweep measures.

## K12: FP32 accuracy on tensor cores (novel contribution)

Here is the gap the optimization ladder never closes: `cublasSgemm` runs on the
FP32 SIMT pipes. The tensor cores — 4–8× the FP32 throughput on the same die —
sit unused because they speak TF32, which carries only 10 mantissa bits
instead of 23.

K12 splits every FP32 operand into three TF32 chunks with
`cvt.rna.tf32.f32` (round-to-nearest-away) and rebuilds the product from
tensor-core MMAs into an FP32 accumulator:

```cuda
__device__ void mma(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
```

Six pairwise products per K-step (big·big, big·mid, mid·big, big·small,
mid·mid, small·big); the three smallest cross terms sit below FP32 ULP and are
dropped. SMEM→register movement uses `ldmatrix`. On SM < 80 the kernel falls
back to K10 and reports itself as `k10_fallback`.

![3xTF32: FP32 accuracy from TF32 tensor cores — split each operand, keep the three largest cross products, drop the rest](assets/diagrams/tf32x3_split.png)

The trade to measure: six MMAs per MAC put the TF32 ceiling at 1/6 of peak —
~26 TFLOP/s on A100, where SIMT FP32 tops out at 19.5. Emulated FP32 can beat
native FP32 SIMT while matching its accuracy (target: max relative error
≤ 1e-5, checked with `--validate-strict`, with `--errors PATH` dumping
per-element deltas against sequential FP32 FMA for the histogram plot). On
GPUs with a larger FP32:TF32 ratio the crossover flips, which is why the
sweep reports accuracy and throughput together.

## Validation

Every kernel is checked against a reference before timing: cuBLAS with
`CUBLAS_PEDANTIC_MATH` when built with cuBLAS, otherwise a CPU reference
(full check up to ~2048³, 4096 sampled dot products beyond that). Default
pass threshold is max relative error ≤ 1e-2; K12's strict gate is 1e-5.
Failed rows are still timed and marked in the plots (crosses / hatching), so a
numerical failure never hides a performance regression.

## Reproduce

```bash
# Build (ARCH = compute capability * 10; default 80)
make ARCH=80                # or: cmake -B build -DCMAKE_CUDA_ARCHITECTURES=80 && cmake --build build

# One measurement
./build/sgemm_bench --kernel 11 --size 4092 --iters 50

# Full sweep K1..K12 (+cuBLAS if linked) over sizes {128..8192}, plots
scripts/bench.sh && python3 scripts/plot.py
```

Or zero-setup on Colab (T4 or A100): open
[`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb), select a GPU
runtime, run all cells. It builds for the detected GPU, sweeps, profiles the
K9 L2 swizzles, and downloads `results/` with every plot filled in.

## Repository layout

```
benchmark/bench.cu     harness: --kernel N --size M --iters I [--csv] [--no-check]
include/               shared tile machinery (tiled_sgemm.cuh, warp_tile.cuh)
src/k1_naive.cu ... src/k12_tf32.cu   one file per kernel
scripts/bench.sh       sweep → results/bench.csv
scripts/plot.py        bench.csv → perf/accuracy/wave/headline/histogram/l2 plots
scripts/gen_diagrams.py  the figures in assets/diagrams/
scripts/run_colab.sh   build + sweep + ncu L2 profiling (used by the notebook)
results/               bench.csv + plots (pending first GPU run)
```

CI (`.github/workflows/compile.yml`) compile-checks every translation unit for
SM80/86/89 on each push.
