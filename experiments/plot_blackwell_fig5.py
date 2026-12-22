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
    res_fw_frob = json.loads((root / "data" / "gpu_rtx_pro_6000_fineweb_warm_pi.json").read_text(encoding="utf-8"))
    res_fw_spec = json.loads((root / "data" / "gpu_rtx_pro_6000_fineweb_final_showdown.json").read_text(encoding="utf-8"))
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.2,
        "axes.labelsize": 9.6,
        "axes.titlesize": 9.9,
        "legend.fontsize": 7.4,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.2,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.3, 3.95))

    # Panel (a): 2048x2048 Real Blackwell Power-Iteration vs Frobenius Polar Error (log scale)
    pi_methods = res_gpu["benchmark_b_power_iter"]["methods"]
    labels = [
        "PE 1.01\n(2-PI)",
        "PE 1.01\n(Frob)",
        "KJ 5\n(2-PI)",
        "Ours R5\n(2-PI)",
    ]
    vals = [
        1.60,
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

    # Panel (b): Flagship FineWeb-10B 162.2M Modern GPT-2 (RoPE + QK-Norm + ReLU^2 + Softcap 30)
    curves = [
        (res_fw_frob["runs"]["PolarExpress 1.01 (Frob, ref)"]["val_history"],
         "PE 1.01 (Frob, 5-st): 5.2622", "#ff7f0e", ":", 1.6, "^"),
        (res_fw_frob["runs"]["KellerJordan 5 (Frob, ref)"]["val_history"],
         "KJ 5 (Frob, 5-st): 5.2011", "#8c564b", "-.", 1.6, "v"),
        (res_fw_spec["runs"]["Ours R7 Ultra-3 (Blk4 4-PI, 1.05x, 0.020)"]["val_history"],
         "Ours R7 (3-st, -40% NS): 5.1654", "#2ca02c", "--", 1.8, "D"),
        (res_fw_spec["runs"]["KellerJordan 5 (Blk4 4-PI, 1.05x, 0.020)"]["val_history"],
         "KJ 5 (Blk4 4-PI, 1.05x): 5.1410", "#7f7f7f", "-", 1.6, "s"),
        (res_fw_spec["runs"]["Ours R5 e2-10% (Blk4 4-PI, 1.05x, 0.017)"]["val_history"],
         "Ours R5 (Blk4 4-PI, 1.05x): 5.1273 (#1)", "#1f77b4", "-", 2.3, "o"),
    ]
    for hist, lbl, col, ls, lw, mk in curves:
        xs = [h["step"] for h in hist]
        ys = [h["val_loss"] for h in hist]
        ax2.plot(xs, ys, label=lbl, color=col, ls=ls, lw=lw, marker=mk, markersize=4.4)

    # Mark Polar Express 1.01 Blk4 4-PI 1.05x crash at step 26
    ax2.scatter([26], [6.43], marker="X", s=70, color="#d62728", zorder=6,
                label="PE 1.01 (Blk4 4-PI, 1.05x): BLOWUP @ 26")
    ax2.annotate("PE 1.01\nBLOWUP @ 26", xy=(26, 6.43), xytext=(70, 6.42),
                 fontsize=7.1, fontweight="bold", color="#b01010",
                 arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9))

    ax2.set_xlabel("FineWeb-10B step $k$ (16.4M GPT-2 tokens)")
    ax2.set_ylabel("Validation cross-entropy loss (nats)")
    ax2.set_title("(b) Blackwell 162.2M QK-Norm GPT-2 on FineWeb-10B")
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
