"""Plot measured sweeps. Header-only input produces explicitly pending panels."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    if not path.exists():
        return []
    with path.open() as source:
        return list(csv.DictReader(source))


def draw(kind, rows, results):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    titles = dict(perf="SGEMM throughput", accuracy="Maximum elementwise relative error",
                  wave="Classic and Stream-K scheduling", headline="Throughput at 4092³",
                  histogram="K12 vs sequential FP32 FMA at 4092³", l2="K9 L2 hit rate at 4092³")
    ax.set_title(titles[kind], loc="left")
    if kind in ("perf", "accuracy", "wave"):
        for name in dict.fromkeys(r["name"] for r in rows):
            group = sorted((r for r in rows if r["name"] == name), key=lambda r: int(r["m"]))
            if kind == "wave" and group[0]["kernel"] not in ("10", "11"):
                continue
            x = [int(r["m"]) for r in group]
            y = [float(r["max_rel" if kind == "accuracy" else "gflops"]) for r in group]
            line, = ax.plot(x, y, ".-", label=name)
            for size, val, row in zip(x, y, group):
                if row["status"] == "fail":
                    ax.scatter(size, val, marker="x", color=line.get_color())
        ax.set(xlabel="Square matrix dimension", ylabel="Max relative error" if kind == "accuracy" else "GFLOP/s")
        ax.set_xscale("log", base=2)
        if kind == "accuracy":
            ax.set_yscale("symlog", linthresh=1e-7)
        if ax.lines:
            ax.legend(fontsize=7, ncol=2)
            fig.text(.01, .01, "× indicates failed validation", fontsize=8)
    elif kind == "headline":
        for row in rows:
            if row["m"] == "4092" and row["kernel"] in ("0", "10", "11", "12"):
                ax.bar(row["name"], float(row["gflops"]), hatch="//" if row["status"] == "fail" else None)
        ax.set_ylabel("GFLOP/s  (hatched = failed validation)")
    elif kind == "histogram":
        samples = read(results / "k12-errors.csv")
        if samples and any(r["name"] == "tc_tf32_fp32" for r in rows):
            ax.hist([float(s["abs_error"]) for s in samples], bins=50)
        ax.set(xlabel="Absolute error", ylabel="Sample count")
    else:
        for row in read(results / "l2.csv"):
            ax.bar(int(row["factor"]), float(row["hit_rate"]))
        ax.set(xlabel="Swizzle factor", ylabel="L2 sector hit rate (%)", xticks=[1, 2, 4, 8])
    if not ax.has_data():
        ax.text(.5, .5, "pending user GPU run", transform=ax.transAxes, ha="center")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(rect=(0, .04, 1, 1))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blog", action="store_true")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--assets", type=Path, default=Path("assets/plots"))
    args = parser.parse_args()
    rows = read(args.results / "bench.csv")
    args.results.mkdir(parents=True, exist_ok=True)
    for theme in (["light", "dark"] if args.blog else ["light"]):
        with plt.style.context("default" if theme == "light" else "dark_background"):
            for kind in ("perf", "accuracy", "wave", "headline", "histogram", "l2"):
                fig = draw(kind, rows, args.results)
                if theme == "light":
                    fig.savefig(args.results / f"{kind}.png", dpi=150)
                if args.blog:
                    args.assets.mkdir(parents=True, exist_ok=True)
                    fig.savefig(args.assets / f"{kind}-{theme}.png", dpi=300)
                plt.close(fig)


if __name__ == "__main__":
    main()
