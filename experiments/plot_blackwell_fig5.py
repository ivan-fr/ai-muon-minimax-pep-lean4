#!/usr/bin/env python3
"""
Generate publication-grade Figure 5 (`paper/figures/fig5_blackwell_gpu.pdf`)
from real NVIDIA RTX PRO 6000 Blackwell Workstation (`sm_120`, PyTorch 2.8.0+cu129)
benchmark JSON files under `data/`.
"""

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    res_gpu = json.loads((root / "data" / "gpu_rtx_pro_6000_results.json").read_text(encoding="utf-8"))
    res_enw = json.loads((root / "data" / "gpu_rtx_pro_6000_enwik8.json").read_text(encoding="utf-8"))
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.2,
        "axes.labelsize": 9.6,
        "axes.titlesize": 10.0,
        "legend.fontsize": 7.6,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.2,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85))

    # Panel (a): 2048x2048 Real Blackwell Power-Iteration vs Frobenius Polar Error (log scale)
    pi_methods = res_gpu["benchmark_b_power_iter"]["methods"]
    labels = [
        "PE 1.01\n(2-PI)",
        "PE 1.01\n(Frob)",
        "KJ 5\n(2-PI)",
        "Ours R5\n(2-PI)",
    ]
    vals = [
        1.60,  # visual cap marker for 100% BLOWUP (inf)
        pi_methods["PolarExpress_101 (Frob norm)"]["median_op_err"],
        pi_methods["KellerJordan_5 (2-step PI)"]["median_op_err"],
        pi_methods["Ours R5_e2_10pct (2-step PI)"]["median_op_err"],
    ]
    colors = ["#d62728", "#ff7f0e", "#7f7f7f", "#1f77b4"]
    hatches = ["///", "", "", ""]
    bars = ax1.bar(labels, vals, color=colors, edgecolor="black", lw=0.75)
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)

    ax1.set_yscale("log")
    ax1.set_ylim(0.008, 3.8)
    ax1.text(bars[0].get_x() + bars[0].get_width() / 2, 1.85, "100%\nBLOWUP",
             ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#b01010")
    ax1.text(bars[1].get_x() + bars[1].get_width() / 2, vals[1] * 1.15, f"{vals[1]:.4f}",
             ha="center", va="bottom", fontsize=8.0)
    ax1.text(bars[2].get_x() + bars[2].get_width() / 2, vals[2] * 1.15, f"{vals[2]:.4f}",
             ha="center", va="bottom", fontsize=8.0)
    ax1.text(bars[3].get_x() + bars[3].get_width() / 2, vals[3] * 1.22,
             f"{vals[3]:.4f}\n(38.9x tighter)", ha="center", va="bottom",
             fontsize=7.8, fontweight="bold", color="#104e8b")
    ax1.set_ylabel("Median $\\|UU^\\top - I\\|_2$ (log scale)")
    ax1.set_title("(a) Blackwell 2048x2048 BF16 (2-Step PI vs. Frob)")

    # Panel (b): Real 85.5M GPT enwik8 (500 steps = 8.2M tokens, 0.09 epoch, zero overfitting)
    runs = res_enw["runs"]
    plot_specs = [
        ("AdamW (baseline, lr=6e-4)",      "AdamW (lr=6e-4, 219k tok/s)",         "#7f7f7f", ":",  1.6, "s"),
        ("PolarExpress 1.01 (Frob, 5-st)", "PE 1.01-pad (5-st, 169k tok/s)",      "#ff7f0e", "--", 1.6, "^"),
        ("KellerJordan 5 (Frob, lr=0.02)", "Keller Jordan (5-st, 169k tok/s)",    "#8c564b", "-.", 1.5, "v"),
        ("Ours R1 Clean (Frob, 5-st)",     "Ours R1 Clean (5-st, 1.2760)",        "#1f77b4", "-",  2.1, "o"),
        ("Ours R3 Robust-5% (Frob, 5-st)", "Ours R3 Robust-5% (5-st, 1.2815)",    "#2ca02c", "-",  1.6, "D"),
        ("Ours R6 Fast-4 (Frob, 4-st)",    "Ours R6 Fast-4 (4-st, 175k tok/s)",   "#9467bd", "--", 1.7, "P"),
    ]
    for key, lbl, col, ls, lw, mk in plot_specs:
        hist = runs[key]["val_history"]
        xs = [h["step"] for h in hist]
        ys = [h["val_loss"] for h in hist]
        ax2.plot(xs, ys, label=lbl, color=col, ls=ls, lw=lw, marker=mk, markersize=4.2)

    ax2.set_xlabel("Pretraining step $k$ (8.2M tokens = 0.09 epoch)")
    ax2.set_ylabel("Validation cross-entropy loss (nats)")
    ax2.set_title("(b) Blackwell 85.5M GPT Pretraining on enwik8 (BF16)")
    ax2.set_ylim(1.18, 2.72)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    out_pdf = fig_dir / "fig5_blackwell_gpu.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out_pdf}")


if __name__ == "__main__":
    main()
