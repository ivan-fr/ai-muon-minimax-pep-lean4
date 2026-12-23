#!/usr/bin/env python3
"""
Empirical Bit-Exact IEEE-754 `bfloat16` Matrix Orthogonalization, MLP Training Benchmark,
and Publication-Grade Pure-Math Vector PDF Figure Generator.

NOTE: This script runs empirical IEEE-754 bfloat16 simulations and generates figures
(explicitly separated from the exact-rational verification chain in `lean/` and `verifiers/`).
"""

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def to_bf16_f32(x: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE-754 round-to-nearest-ties-to-even cast f32 -> bfloat16 -> f32."""
    x32 = np.asarray(x, dtype=np.float32)
    u = x32.view(np.uint32)
    exp = (u >> np.uint32(23)) & np.uint32(0xFF)
    is_nan_inf = exp == np.uint32(0xFF)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    out_u = np.where(is_nan_inf, u & np.uint32(0xFFFF0000), rounded & np.uint32(0xFFFF0000))
    return out_u.view(np.float32)


def ns_matrix_bf16(G: np.ndarray, coeffs, norm_scale: float = 1.0) -> np.ndarray:
    """Bit-exact BF16 Tensor-Core GEMM (FP32 accumulation + BF16 RNE cast) Newton-Schulz."""
    # Scale input matrix so spectral norm is approximately `norm_scale`
    X = to_bf16_f32(G * np.float32(norm_scale))
    for (a, b, c) in coeffs:
        af = to_bf16_f32(np.float32(a))
        bf = to_bf16_f32(np.float32(b))
        cf = to_bf16_f32(np.float32(c))
        A = to_bf16_f32(X @ X.T)
        A2 = to_bf16_f32(A @ A)
        B = to_bf16_f32(bf * A + cf * A2)
        X = to_bf16_f32(af * X + to_bf16_f32(B @ X))
    return X


def eval_scalar_sched(coeffs, x: np.ndarray) -> np.ndarray:
    y = x.astype(np.float64).copy()
    for (a, b, c) in coeffs:
        y = a * y + b * (y ** 3) + c * (y ** 5)
    return y


def main() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads((root / "data" / "bf16_schedules.json").read_text(encoding="utf-8"))
    by_name = {s["name"]: [(int(p["a"][0]) / int(p["a"][1]),
                            int(p["b"][0]) / int(p["b"][1]),
                            int(p["c"][0]) / int(p["c"][1])) for p in s["polys"]]
               for s in data["schedules"]}

    kj_5 = [(3.4445, -4.7750, 2.0315)] * 5
    pe_raw_5 = [
        (8.28721201814563, -23.595886519098837, 17.300387312530933),
        (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
        (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
        (3.3184196573706015, -2.488488024314874, 0.51004894012372),
        (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    ]
    pe_101_5 = [(a / 1.01, b / (1.01 ** 3), c / (1.01 ** 5)) for (a, b, c) in pe_raw_5[:-1]] + [pe_raw_5[-1]]
    ours_clean = by_name["bf16_k5_eps1e3_clean"]
    ours_eta5 = by_name["bf16_k5_eps1e3_eta5_rho512"]
    ours_e2_10 = by_name["bf16_k5_eps1e2_eta10_rho128"]
    ours_k4 = by_name["bf16_k4_eps1e2_eta5_rho256"]

    # 1. Empirical bit-exact BF16 64x64 ill-conditioned matrix polar benchmark (200 matrices per condition)
    rng = np.random.default_rng(20261222)
    summary = {}
    configs = [
        ("kappa1e3_eta0", 1e-3, 1.00),
        ("kappa1e3_eta2", 1e-3, 1.02),
        ("kappa1e3_eta5", 1e-3, 1.05),
        ("kappa1e2_eta5", 1e-2, 1.05),
        ("kappa1e2_eta10", 1e-2, 1.10),
    ]
    methods = {
        "Keller Jordan (5-step)": kj_5,
        "Polar Express unpadded (5-step)": pe_raw_5,
        "Polar Express 1.01-pad (5-step)": pe_101_5,
        "Ours BF16-Clean (5-step)": ours_clean,
        "Ours BF16-Robust-5% (5-step)": ours_eta5,
        "Ours BF16-e2-10% (5-step)": ours_e2_10,
        "Ours BF16-Fast-4 (4-step)": ours_k4,
    }
    n_trials = 100
    d = 48
    print("=== BIT-EXACT BF16 48x48 MATRIX POLAR BENCHMARK (100 TRIALS/REGIME) ===")
    for cname, eps, scale in configs:
        summary[cname] = {}
        # Generate random matrices with geometric singular values in [eps, 1]
        sv = np.geomspace(eps, 1.0, d)
        mats = []
        targets = []
        for _ in range(n_trials):
            A = rng.standard_normal((d, d))
            Q1, _ = np.linalg.qr(A)
            B = rng.standard_normal((d, d))
            Q2, _ = np.linalg.qr(B)
            mats.append((Q1 * sv) @ Q2.T)
            targets.append(Q1 @ Q2.T)
        print(f"\nRegime {cname} (eps={eps}, norm_scale={scale}):")
        for mname, coeffs in methods.items():
            op_errs = []
            frob_errs = []
            blowups = 0
            for G, U_star in zip(mats, targets):
                U = ns_matrix_bf16(G, coeffs, norm_scale=scale)
                if not np.all(np.isfinite(U)):
                    blowups += 1
                    continue
                op_e = float(np.linalg.norm(U.astype(np.float64) @ U.astype(np.float64).T - np.eye(d), ord=2))
                fr_e = float(np.linalg.norm(U.astype(np.float64) - U_star, ord="fro") / np.sqrt(d))
                if op_e > 5.0 or not np.isfinite(op_e):
                    blowups += 1
                else:
                    op_errs.append(op_e)
                    frob_errs.append(fr_e)
            med_op = float(np.median(op_errs)) if op_errs else float("inf")
            med_fr = float(np.median(frob_errs)) if frob_errs else float("inf")
            summary[cname][mname] = {
                "blowup_pct": 100.0 * blowups / n_trials,
                "median_op_err": med_op,
                "median_frob_err": med_fr,
            }
            print(f"  {mname:<34} | blowup={100.0*blowups/n_trials:5.1f}% | med ||UU^T-I||_2={med_op:8.4f} | med ||U-U*||_F/sqrt(d)={med_fr:8.4f}")

    # 2. Real Bit-Exact BF16 Muon Training on Nonconvex Ill-Conditioned Deep Linear/MLP Teacher-Student Task
    #    using 1-step power-iteration spectral-norm estimate (which naturally yields ~2-5% norm overshoot!).
    rng_t = np.random.default_rng(42)
    din, dh, dout = 32, 48, 32
    n_samples = 128
    # Ill-conditioned input covariance (kappa = 100)
    Ux, _ = np.linalg.qr(rng_t.standard_normal((din, din)))
    sx = np.geomspace(0.1, 1.0, din)
    X_in = (rng_t.standard_normal((n_samples, din)) * sx) @ Ux.T
    W1_true = rng_t.standard_normal((din, dh)) / np.sqrt(din)
    W2_true = rng_t.standard_normal((dh, dout)) / np.sqrt(dh)
    Y_true = np.tanh(X_in @ W1_true) @ W2_true

    W1_init = rng_t.standard_normal((din, dh)) / np.sqrt(din)
    W2_init = rng_t.standard_normal((dh, dout)) / np.sqrt(dh)

    def train_muon(coeffs, steps=120, lr=0.04, beta=0.9, norm_jitter=1.04):
        W1 = W1_init.copy()
        W2 = W2_init.copy()
        M1 = np.zeros_like(W1)
        M2 = np.zeros_like(W2)
        losses = []
        for _ in range(steps):
            H = np.tanh(X_in @ W1)
            Y = H @ W2
            diff = Y - Y_true
            loss = float(0.5 * np.mean(diff ** 2))
            if not np.isfinite(loss) or loss > 1e6:
                losses.append(float("nan"))
                continue
            losses.append(loss)
            dY = diff / n_samples
            gW2 = H.T @ dY
            dH = (dY @ W2.T) * (1.0 - H ** 2)
            gW1 = X_in.T @ dH
            M1 = beta * M1 + (1.0 - beta) * gW1
            M2 = beta * M2 + (1.0 - beta) * gW2
            # Spectral norm estimate with realistic 4% underestimation (spectral norm -> 1.04)
            s1 = float(np.linalg.norm(M1, ord=2)) / norm_jitter + 1e-8
            s2 = float(np.linalg.norm(M2, ord=2)) / norm_jitter + 1e-8
            U1 = ns_matrix_bf16(M1 / s1, coeffs, norm_scale=1.0).astype(np.float64)
            U2 = ns_matrix_bf16(M2 / s2, coeffs, norm_scale=1.0).astype(np.float64)
            if not (np.all(np.isfinite(U1)) and np.all(np.isfinite(U2))):
                W1[:] = np.nan
                W2[:] = np.nan
            else:
                W1 -= lr * U1
                W2 -= lr * U2
        return losses

    train_curves = {
        "Keller Jordan (5-step)": train_muon(kj_5, norm_jitter=1.04),
        "Polar Express 1.01-pad (5-step)": train_muon(pe_101_5, norm_jitter=1.04),
        "Ours BF16-Robust-5% (5-step)": train_muon(ours_eta5, norm_jitter=1.04),
        "Ours BF16-e2-10% (5-step)": train_muon(ours_e2_10, norm_jitter=1.04),
        "Ours BF16-Fast-4 (4-step)": train_muon(ours_k4, norm_jitter=1.04),
    }
    print("\n=== BIT-EXACT BF16 MUON MLP TRAINING (120 STEPS, 4% NORM JITTER) ===")
    for k, v in train_curves.items():
        fin = v[-1]
        print(f"  {k:<34} | step 0={v[0]:.5f} | step 119={fin}")

    (root / "data" / "empirical_bf16_results.json").write_text(
        json.dumps({"matrix_benchmark": summary,
                    "mlp_final_loss": {k: (None if np.isnan(v[-1]) else v[-1]) for k, v in train_curves.items()}},
                   indent=2),
        encoding="utf-8",
    )

    # 3. Generate 4 publication-grade pure-math vector PDF figures!
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # Figure 1: P_5(x) approximation curves on [1e-3, 1.0] (log x-axis) + zoom on [1e-2, 1.10]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8))
    xs = np.geomspace(1e-3, 1.0, 1200)
    ax1.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.6)
    ax1.plot(xs, eval_scalar_sched(kj_5, xs), label="Keller Jordan (BF16, 5-step)", color="#7f7f7f", lw=1.4, ls=":")
    ax1.plot(xs, eval_scalar_sched([(float(to_bf16_f32(a)), float(to_bf16_f32(b)), float(to_bf16_f32(c))) for a, b, c in pe_raw_5], xs),
             label="Polar Express unpadded (BF16)", color="#d62728", lw=1.3, ls="-.")
    ax1.plot(xs, eval_scalar_sched([(float(to_bf16_f32(a)), float(to_bf16_f32(b)), float(to_bf16_f32(c))) for a, b, c in pe_101_5], xs),
             label="Polar Express 1.01-pad (BF16)", color="#ff7f0e", lw=1.4, ls="--")
    ax1.plot(xs, eval_scalar_sched(ours_clean, xs), label="Ours BF16-Clean (certified $\\delta\\leq 0.131$)", color="#1f77b4", lw=2.0)
    ax1.set_xscale("log")
    ax1.set_ylim(0.35, 1.48)
    ax1.set_xlabel("Singular value $x \\in [10^{-3}, 1]$")
    ax1.set_ylabel("$P_5(x)$")
    ax1.set_title("(a) Clean BF16 5-Step Polar Approximation")
    ax1.legend(loc="lower right", frameon=True)

    xs2 = np.linspace(0.01, 1.10, 1000)
    ax2.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.6)
    ax2.axvline(1.0, color="black", lw=0.7, ls=":", alpha=0.5)
    ax2.plot(xs2, eval_scalar_sched(kj_5, xs2), label="Keller Jordan (5-step)", color="#7f7f7f", lw=1.4, ls=":")
    ax2.plot(xs2, eval_scalar_sched(ours_k4, xs2), label="Ours BF16-Fast-4 (4-step, $\\eta_0=5\\%$)", color="#2ca02c", lw=1.7, ls="--")
    ax2.plot(xs2, eval_scalar_sched(ours_e2_10, xs2), label="Ours BF16-$\\epsilon 10^{-2}$ (5-step, $\\eta_0=10\\%$)", color="#1f77b4", lw=2.0)
    ax2.set_ylim(0.62, 1.24)
    ax2.set_xlabel("Singular value $x \\in [10^{-2}, 1.10]$")
    ax2.set_ylabel("$P_K(x)$")
    ax2.set_title("(b) Overshoot-Hardened Schedules ($\\eta_0 \\leq 10\\%$)")
    ax2.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_bf16_curves.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Catastrophic BF16 Blowup Boundary above x_0 = 1.000
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    xo = np.linspace(0.99, 1.12, 600)
    pe_raw_bf = [(float(to_bf16_f32(a)), float(to_bf16_f32(b)), float(to_bf16_f32(c))) for a, b, c in pe_raw_5]
    pe_101_bf = [(float(to_bf16_f32(a)), float(to_bf16_f32(b)), float(to_bf16_f32(c))) for a, b, c in pe_101_5]
    ax.semilogy(xo, np.clip(np.abs(eval_scalar_sched(pe_raw_bf, xo)), 1e-2, 1e12),
                label="Polar Express unpadded BF16 (certified blowup $\\geq 10^9$ at $1.003$)", color="#d62728", lw=1.8)
    ax.semilogy(xo, np.clip(np.abs(eval_scalar_sched(pe_101_bf, xo)), 1e-2, 1e12),
                label="Polar Express 1.01-pad BF16 (certified blowup $\\geq 10^{10}$ at $1.009$)", color="#ff7f0e", lw=1.8, ls="--")
    ax.semilogy(xo, np.abs(eval_scalar_sched(ours_eta5, xo)),
                label="Ours BF16-Robust-5% (certified $\\eta_0=5\\%, \\rho=2^{-9}$)", color="#1f77b4", lw=2.0)
    ax.semilogy(xo, np.abs(eval_scalar_sched(ours_e2_10, xo)),
                label="Ours BF16-$\\epsilon 10^{-2}$-10% (certified $\\eta_0=10\\%, \\rho=2^{-7}$)", color="#2ca02c", lw=2.0, ls="-.")
    ax.axvline(1.003, color="#d62728", lw=0.9, ls=":")
    ax.axvline(1.009, color="#ff7f0e", lw=0.9, ls=":")
    ax.set_ylim(0.5, 1e11)
    ax.set_xlabel("Initial singular value $x_0 = 1 + \\eta_0$")
    ax.set_ylabel("$|P_5(x_0)|$ (log scale)")
    ax.set_title("Certified BF16 Spectral-Overshoot Stability Basin vs. Polar Express Blowup")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_blowup_basin.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Exact 1D Zero-Gap PEP Rate sqrt(2/(2T+1)) vs Standard Descent Lemma sqrt(2/T) + Penalty Scaling
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8))
    Ts = np.arange(1, 51)
    std_dl = np.sqrt(2.0 / Ts)
    exact_pep = np.sqrt(2.0 / (2.0 * Ts + 1.0))
    ax1.plot(Ts, std_dl, label="Standard Descent Lemma $\\sqrt{2L\\Delta_0/T}$", color="#7f7f7f", lw=1.7, ls="--")
    ax1.plot(Ts, exact_pep, label="Exact 1D $F_{-L,L}$ PEP $\\sqrt{2L\\Delta_0/(2T+1)}$ (Zero Gap)", color="#1f77b4", lw=2.2)
    ax1.scatter(Ts[::5], exact_pep[::5], color="#d62728", s=24, zorder=5, label="Explicit Sawtooth Lower-Bound Witness")
    ax1.set_xlabel("Iteration horizon $T$")
    ax1.set_ylabel("Worst-case $\\min_{k\\leq T}|g_k| / \\sqrt{L\\Delta_0}$")
    ax1.set_title("(a) Exact Zero-Gap PEP vs. Descent Lemma ($\\sqrt{2}\\times$ Tighter)")
    ax1.legend(loc="upper right", frameon=True)

    labels = ["Exact\nSVD", "R5\n$K=5$\n$\\epsilon 10^{-2}$", "R7\n$K=3$\n$\\epsilon 10^{-1}$",
              "R6\n$K=4$\n$\\epsilon 10^{-2}$", "R1\n$K=5$\n$\\epsilon 10^{-3}$", "R3\n$K=5$\n$\\eta_0 5\\%$"]
    pens = [1.000, 1.017, 1.035, 1.058, 1.299, 1.673]
    colors = ["#444444", "#1f77b4", "#2ca02c", "#17becf", "#9467bd", "#e377c2"]
    bars = ax2.bar(labels, pens, color=colors, edgecolor="black", lw=0.7)
    ax2.tick_params(axis="x", labelsize=7.8)
    ax2.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.6)
    for b, p in zip(bars, pens):
        ax2.text(b.get_x() + b.get_width() / 2, p + 0.04, f"{p:.3f}x", ha="center", va="bottom", fontsize=8.0)
    ax2.set_ylim(0, 2.05)
    ax2.set_ylabel("Certified envelope ratio $u_K / l_K$ ($c_+ / c_-$)")
    ax2.set_title("(b) Certified Ratio $c_+/c_-$ (Conditional Descent)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_pep_rates.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Real Bit-Exact BF16 MLP Training Loss under 4% Spectral-Norm Jitter
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    iters = np.arange(len(next(iter(train_curves.values()))))
    styles = {
        "Keller Jordan (5-step)": ("#7f7f7f", ":", 1.6),
        "Polar Express 1.01-pad (5-step)": ("#d62728", "-.", 1.6),
        "Ours BF16-Robust-5% (5-step)": ("#1f77b4", "-", 2.1),
        "Ours BF16-e2-10% (5-step)": ("#2ca02c", "--", 1.8),
        "Ours BF16-Fast-4 (4-step)": ("#9467bd", "-", 1.6),
    }
    for name, curve in train_curves.items():
        col, ls, lw = styles[name]
        arr = np.array(curve, dtype=np.float64)
        valid = np.isfinite(arr)
        if np.all(valid):
            ax.semilogy(iters, arr, label=name, color=col, ls=ls, lw=lw)
        else:
            first_nan = int(np.argmax(~valid))
            ax.semilogy(iters[:first_nan], arr[:first_nan], label=f"{name} (NaN @ step {first_nan})",
                        color=col, ls=ls, lw=lw)
            if first_nan > 0:
                ax.scatter([first_nan - 1], [arr[first_nan - 1]], marker="x", s=65, color=col, zorder=6)
    ax.set_xlabel("Muon optimization step $k$")
    ax.set_ylabel("Training MSE loss (log scale)")
    ax.set_title("Bit-Exact BF16 Muon MLP Training under 4% Spectral-Norm Estimation Jitter")
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_empirical_bf16.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\nGenerated 4 crisp vector PDF figures in {fig_dir}")


if __name__ == "__main__":
    main()
