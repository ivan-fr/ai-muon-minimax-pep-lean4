#!/usr/bin/env python3
"""
Generate publication-grade Figure 5 (`paper/figures/fig5_blackwell_gpu.pdf`)
from real NVIDIA RTX PRO 6000 Blackwell (`sm_120`, PyTorch 2.8.0+cu129)
benchmark JSON files under `data/`.
"""

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def aggregate_3seed_curve(runs_dict: dict, schedule: str, lr: float, seeds: list):
    steps = [100, 200, 300, 400, 500]
    by_step = {s: [] for s in steps}
    for seed in seeds:
        key = f"{schedule}|lr={lr:.3f}|seed={seed}"
        for pt in runs_dict[key]["val_history"]:
            by_step[pt["step"]].append(pt["val_loss"])
    means = [float(np.mean(by_step[s])) for s in steps]
    stds = [float(np.std(by_step[s], ddof=1)) for s in steps]
    return steps, means, stds


def main() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    res_gpu = json.loads((root / "data" / "gpu_rtx_pro_6000_results.json").read_text(encoding="utf-8"))
    res_fw_frob = json.loads((root / "data" / "gpu_rtx_pro_6000_fineweb_warm_pi.json").read_text(encoding="utf-8"))
    res_3s = json.loads((root / "data" / "fineweb_3seed_matched_lr_results.json").read_text(encoding="utf-8"))
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.0,
        "axes.labelsize": 9.4,
        "axes.titlesize": 9.6,
        "legend.fontsize": 6.9,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 8.0,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.05))

    # Panel (a): 2048x2048 Real Blackwell Power-Iteration vs Frobenius Polar Error (log scale)
    pi_methods = res_gpu["benchmark_b_power_iter"]["methods"]
    labels = [
        "PE 1.01\n(2-PI)",
        "R3 / R6\n(2-PI)",
        "PE 1.01\n(Frob)",
        "KJ 5\n(2-PI)",
        "Ours R5\n(2-PI)",
    ]
    vals = [
        1.60,
        1.60,
        pi_methods["PolarExpress_101 (Frob norm)"]["median_op_err"],
        pi_methods["KellerJordan_5 (2-step PI)"]["median_op_err"],
        pi_methods["Ours R5_e2_10pct (2-step PI)"]["median_op_err"],
    ]
    colors = ["#d62728", "#e377c2", "#ff7f0e", "#7f7f7f", "#1f77b4"]
    hatches = ["///", "///", "", "", ""]
    bars = ax1.bar(labels, vals, color=colors, edgecolor="black", lw=0.75)
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)

    ax1.set_yscale("log")
    ax1.set_xlim(-0.55, 4.72)
    ax1.set_ylim(0.008, 4.6)
    ax1.text(bars[0].get_x() + bars[0].get_width() / 2, 1.85, "100%\nBLOWUP",
             ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#b01010")
    ax1.text(bars[1].get_x() + bars[1].get_width() / 2, 1.85, "100%\nBLOWUP",
             ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#8b1a50")
    ax1.text(bars[2].get_x() + bars[2].get_width() / 2, vals[2] * 1.15, f"{vals[2]:.4f}",
             ha="center", va="bottom", fontsize=7.8)
    ax1.text(bars[3].get_x() + bars[3].get_width() / 2, vals[3] * 1.15, f"{vals[3]:.4f}",
             ha="center", va="bottom", fontsize=7.8)
    ax1.text(bars[4].get_x() + bars[4].get_width() / 2, vals[4] * 1.28,
             f"{vals[4]:.4f}\n(34.8x vs KJ 2-PI;\n38.9x vs PE Frob)", ha="center", va="bottom",
             fontsize=6.4, fontweight="bold", color="#104e8b")
    ax1.set_ylabel("Median $\\|UU^\\top - I\\|_2$ (log scale)")
    ax1.set_title("(a) Blackwell 2048x2048 BF16 (2-Step PI vs. Frob)")

    # Panel (b): Controlled 3-Seed Matched-LR FineWeb-10B (Blk4 4-PI, 1.05x) + Frob refs
    seeds = res_3s["seeds"]
    s_r5_17 = res_3s["summary"]["lr_0.017"]
    s_r5_20 = res_3s["summary"]["lr_0.020"]

    # Frob baselines (single-seed ref, lr=0.030)
    frob_curves = [
        (res_fw_frob["runs"]["PolarExpress 1.01 (Frob, ref)"]["val_history"],
         "PE 1.01 (Frob, lr=0.030): 5.2622", "#ff7f0e", ":", 1.5, "^"),
        (res_fw_frob["runs"]["KellerJordan 5 (Frob, ref)"]["val_history"],
         "KJ 5 (Frob, lr=0.030): 5.2011", "#8c564b", "-.", 1.5, "v"),
    ]
    for hist, lbl, col, ls, lw, mk in frob_curves:
        xs = [h["step"] for h in hist]
        ys = [h["val_loss"] for h in hist]
        ax2.plot(xs, ys, label=lbl, color=col, ls=ls, lw=lw, marker=mk, markersize=4.0)

    # 3-seed matched-LR Blk4 4-PI 1.05x curves (mean +/- std error bars)
    matched_specs = [
        ("R5_e2_10pct_5", 0.020,
         f"R5 (Blk4 4-PI, lr=0.020, 3s): {s_r5_20['R5_mean']:.4f} +/- {s_r5_20['R5_std']:.4f}",
         "#2ca02c", "--", 1.7, "D"),
        ("KellerJordan_5", 0.020,
         f"KJ 5 (Blk4 4-PI, lr=0.020, 3s): {s_r5_20['KJ_mean']:.4f} +/- {s_r5_20['KJ_std']:.4f}",
         "#9467bd", "--", 1.6, "s"),
        ("KellerJordan_5", 0.017,
         f"KJ 5 (Blk4 4-PI, lr=0.017, 3s): {s_r5_17['KJ_mean']:.4f} +/- {s_r5_17['KJ_std']:.4f}",
         "#555555", "-", 1.7, "s"),
        ("R5_e2_10pct_5", 0.017,
         f"R5 (Blk4 4-PI, lr=0.017, 3s): {s_r5_17['R5_mean']:.4f} +/- {s_r5_17['R5_std']:.4f}",
         "#1f77b4", "-", 2.0, "o"),
    ]
    for sname, lr_val, lbl, col, ls, lw, mk in matched_specs:
        xs, means, stds = aggregate_3seed_curve(res_3s["runs"], sname, lr_val, seeds)
        ax2.errorbar(xs, means, yerr=stds, label=lbl, color=col, ls=ls, lw=lw,
                     marker=mk, markersize=4.1, capsize=2.2, elinewidth=0.9)

    # Mark archived Blk4 4-PI 1.05x blowups (PE @ 26, R3 @ 113, R6 @ 117)
    ax2.scatter([26], [6.43], marker="X", s=64, color="#d62728", zorder=6,
                label="PE 1.01 (Blk4 4-PI, lr=0.017): BLOWUP @ 26")
    ax2.annotate("PE 1.01\nBLOWUP @ 26", xy=(26, 6.43), xytext=(62, 6.42),
                 fontsize=6.8, fontweight="bold", color="#b01010",
                 arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9))

    ax2.set_xlabel("FineWeb-10B step $k$ (16.38M GPT-2 tokens)")
    ax2.set_ylabel("Validation cross-entropy loss (nats)")
    ax2.set_title("(b) Blackwell 162.2M GPT-2: 3-Seed Matched-LR FineWeb-10B")
    ax2.set_xlim(0, 525)
    ax2.set_ylim(5.05, 6.56)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    out_pdf = fig_dir / "fig5_blackwell_gpu.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated upgraded {out_pdf}")


if __name__ == "__main__":
    main()
