"""Redrawn schematics for the SGEMM-CUDA writeup (all original artwork).

Outputs SVG + PNG into assets/diagrams/:
  tile_hierarchy  - CTA/warp/thread tiling for K9 (BM=BN=128, BK=32)
  stream_k_wave   - classic data-parallel wave quantization vs Stream-K
  tf32x3_split    - 3xTF32 big/small split and the three kept MMA products
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path("assets/diagrams")
OUT.mkdir(parents=True, exist_ok=True)

C_BLOCK = "#dbeafe"
C_WARP = "#bfdbfe"
C_THREAD = "#93c5fd"
C_IDLE = "#e5e7eb"
C_EDGE = "#1e3a5f"


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def tile_hierarchy():
    fig, (ax, az) = plt.subplots(1, 2, figsize=(10, 4.6),
                                 gridspec_kw={"width_ratios": [1, 1]})

    # Left: one 128x128 CTA tile = 8 warp tiles (2 along M, 4 along N).
    bm = bn = 128
    warp_m, warp_n = 64, 32
    for i in range(bm // warp_m):
        for j in range(bn // warp_n):
            ax.add_patch(Rectangle((j * warp_n, bm - (i + 1) * warp_m),
                                   warp_n, warp_m, facecolor=C_WARP,
                                   edgecolor=C_EDGE, lw=1.2))
            ax.text(j * warp_n + warp_n / 2, bm - i * warp_m - warp_m / 2,
                    f"W{i * 4 + j}", ha="center", va="center", fontsize=9)
    ax.add_patch(Rectangle((0, 0), bn, bm, fill=False, edgecolor=C_EDGE, lw=2.5))
    ax.set_title("CTA tile 128×128 (K9: BM=128, BN=128, BK=32)", fontsize=11)
    ax.set_xlabel("N")
    ax.set_ylabel("M")
    ax.set_xlim(-8, bn + 8)
    ax.set_ylim(-8, bm + 8)
    ax.set_aspect("equal")
    ax.text(bn + 4, bm / 2, "8 warp tiles\n64×32 each\n(8 warps =\n256 threads)",
            fontsize=9, va="center")
    ax.tick_params(labelbottom=False, labelleft=False)

    # Right: one 64x32 warp tile = 32 thread microtiles 8x8 (8 along M, 4 along N).
    tm = tn = 8
    for i in range(warp_m // tm):
        for j in range(warp_n // tn):
            az.add_patch(Rectangle((j * tn, warp_m - (i + 1) * tm), tn, tm,
                                   facecolor=C_THREAD, edgecolor=C_EDGE, lw=0.6))
    az.add_patch(Rectangle((0, 0), warp_n, warp_m, fill=False,
                           edgecolor=C_EDGE, lw=2))
    az.set_title("Warp tile 64×32 = 32 thread microtiles 8×8", fontsize=11)
    az.set_xlabel("N")
    az.set_ylabel("M")
    az.set_xlim(-4, warp_n + 4)
    az.set_ylim(-4, warp_m + 4)
    az.set_aspect("equal")
    az.text(warp_n / 2, -3, "one lane owns TM×TN = 8×8 outputs\n"
                            "(4 per inner micro-step, float4 store)",
            ha="center", fontsize=9)
    az.tick_params(labelbottom=False, labelleft=False)

    fig.suptitle("Tile hierarchy: one CTA covers a 128×128 output slab per K-step",
                 y=1.02, fontsize=12)
    save(fig, "tile_hierarchy")


def stream_k_wave():
    fig = plt.figure(figsize=(10, 7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])
    classic = fig.add_subplot(gs[0, 0])
    sk = fig.add_subplot(gs[0, 1])
    util = fig.add_subplot(gs[1, :])

    workers, tiles = 4, 13
    # Classic: tiles dealt round-robin by whole tile; tail wave mostly idle.
    for t in range(tiles):
        w, slot = t % workers, t // workers
        classic.add_patch(Rectangle((slot, workers - 1 - w), 0.9, 0.9,
                                    facecolor=C_WARP, edgecolor=C_EDGE))
        classic.text(slot + 0.45, workers - 1 - w + 0.45, str(t),
                     ha="center", va="center", fontsize=8)
    for w in range(1, workers):
        for slot in range(tiles // workers + 1):
            if not (slot * workers + (workers - 1 - w) < tiles):
                classic.add_patch(Rectangle((slot, workers - 1 - w), 0.9, 0.9,
                                            facecolor=C_IDLE, edgecolor="none"))
    classic.set_title("Data-parallel: 13 tiles on 4 SMs\n"
                      "tail wave runs at 1/4 occupancy", fontsize=10)
    classic.set_xlabel("time →")
    classic.set_ylabel("SM")
    classic.set_xlim(0, tiles // workers + 1)
    classic.set_ylim(0, workers)
    classic.set_yticks([w + 0.5 for w in range(workers)],
                       [f"SM{w}" for w in range(workers - 1, -1, -1)])

    # Stream-K: the flattened (tile × k-stage) space is cut into 4 equal
    # contiguous intervals; boundary tiles are split across SMs and reduced.
    stages = 4
    units = tiles * stages
    for w in range(workers):
        start = units * w // workers
        end = units * (w + 1) // workers
        for u in range(start, end):
            t, k = u // stages, u % stages
            sk.add_patch(Rectangle((u - start, workers - 1 - w), 0.96, 0.9,
                                   facecolor=C_WARP if 0 < k < stages - 1 else "#f59e0b",
                                   edgecolor=C_EDGE, lw=0.4))
        sk.text((end - start) / 2, workers - 1 - w + 0.45, f"SM{w}",
                ha="center", va="center", fontsize=8)
    sk.set_title("Stream-K: contiguous k-stage ranges per SM\n"
                 "orange = split tiles, fixed up once at the end", fontsize=10)
    sk.set_xlabel("work units (tile × k-stage) →")
    sk.set_ylabel("SM")
    sk.set_xlim(0, units // workers + 1)
    sk.set_ylim(0, workers)
    sk.set_yticks([w + 0.5 for w in range(workers)],
                  [f"SM{w}" for w in range(workers - 1, -1, -1)])

    # Utilization vs tile count: sawtooth vs flat.
    xs = list(range(1, 17))
    classic_u = [t / (-(-t // workers)) / workers for t in xs]
    util.plot(xs, [1.0] * len(xs), ".-", color="#059669", label="Stream-K")
    util.plot(xs, classic_u, ".-", color="#dc2626", label="data-parallel")
    for n in range(workers, 17, workers):
        util.axvline(n, color="gray", lw=0.5, ls=":")
    util.set_ylim(0, 1.15)
    util.set_xlabel("output tiles (fixed SM count)")
    util.set_ylabel("SM utilization")
    util.legend(loc="lower right", fontsize=9)
    util.set_title("Wave quantization: the sawtooth Stream-K removes", fontsize=11)

    fig.tight_layout()
    save(fig, "stream_k_wave")


def bit_strip(ax, y, label, fields, colors):
    x = 0
    for width, color in zip(fields, colors):
        for _ in range(width):
            ax.add_patch(Rectangle((x, y), 0.96, 0.9, facecolor=color,
                                   edgecolor=C_EDGE, lw=0.5))
            x += 1
    ax.text(-1.2, y + 0.45, label, ha="right", va="center", fontsize=10,
            family="monospace")


def tf32x3_split():
    fig = plt.figure(figsize=(10, 6.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.15])
    bits = fig.add_subplot(gs[0])
    mma = fig.add_subplot(gs[1])

    s_c, e_c, m_fp32, m_tf32, pad = "#f87171", "#fbbf24", "#60a5fa", "#34d399", "#e5e7eb"
    # FP32: 1 | 8 | 23
    bit_strip(bits, 2, "FP32 a:", [1, 8, 23], [s_c, e_c, m_fp32])
    # TF32 big chunk: 1 | 8 | 10 ; residual small keeps the remaining mantissa
    bit_strip(bits, 0.6, "TF32 a_big:", [1, 8, 10, 13], [s_c, e_c, m_tf32, pad])
    bit_strip(bits, -0.8, "TF32 a_small = tf32(a − a_big):", [1, 8, 10, 13],
              [s_c, e_c, m_tf32, pad])
    bits.text(11, 3.4, "split with cvt.rna.tf32.f32 (round-to-nearest-away)",
              fontsize=9, ha="center")
    bits.set_xlim(-16, 34)
    bits.set_ylim(-1.6, 4)
    bits.axis("off")

    # Product expansion: keep 3 of 4 cross terms; a_small·b_small is ~2^-22 of
    # the product — below FP32 ULP — so it is dropped.
    terms = [
        ("A_big · B_big", True, (0.0, 0.62)),
        ("A_big · B_small", True, (0.38, 0.62)),
        ("A_small · B_big", True, (0.76, 0.62)),
        ("A_small · B_small  ≈ 2⁻²² · |ab| — dropped", False, (0.38, 0.14)),
    ]
    for label, keep, (x, y) in terms:
        mma.add_patch(Rectangle((x, y), 0.30, 0.20,
                                facecolor=C_WARP if keep else C_IDLE,
                                edgecolor=C_EDGE, lw=1.2))
        mma.text(x + 0.15, y + 0.10, label, ha="center", va="center", fontsize=10,
                 family="monospace",
                 color=C_EDGE if keep else "#9ca3af")
        if keep:
            mma.annotate("", xy=(0.90, 0.47), xytext=(x + 0.15, y),
                         arrowprops=dict(arrowstyle="->", color=C_EDGE))
        else:
            mma.plot([x + 0.02, x + 0.28], [y + 0.10, y + 0.10], color="#dc2626",
                     lw=1.5)
    mma.add_patch(Rectangle((0.80, 0.36), 0.19, 0.22, facecolor="#fde68a",
                            edgecolor=C_EDGE, lw=1.5))
    mma.text(0.895, 0.47, "FP32\naccum\n(mma.sync\nm16n8k8)", ha="center",
             va="center", fontsize=8)
    mma.text(0.5, 0.97, "3 tensor-core MMAs replace 1 FP32 FMA — "
                        "this is the whole 3xTF32 trick", ha="center", fontsize=11)
    mma.set_xlim(0, 1)
    mma.set_ylim(0, 1)
    mma.axis("off")

    fig.suptitle("3xTF32: FP32 accuracy from TF32 tensor cores (Ootomo & Yokota 2022)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "tf32x3_split")


if __name__ == "__main__":
    tile_hierarchy()
    stream_k_wave()
    tf32x3_split()
    print(f"wrote {sorted(p.name for p in OUT.iterdir())}")
