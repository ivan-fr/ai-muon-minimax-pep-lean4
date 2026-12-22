# Pure-Kernel Lean 4 Certification of Exact `bfloat16` Newton–Schulz Schedules, Polar Express Blowup Counterexamples, and Nonconvex PEP Bounds for Muon (v1.3.0)

**Author:** Ivan Bešević (Independent Researcher)  
**Release:** `v1.3.0` (December 22, 2026)  
**License:** MIT

This repository provides a standalone, zero-Mathlib **Lean 4.37.0** formalization (`MuonCert`, **168/168 public theorems** axiom-audited), three independent **zero-float exact-rational verifiers** (Python stdlib, strict ISO C99 `-std=c99 -pedantic -Werror` with zero compiler extensions, pure-stdlib Julia), an adversarial **10/10 negative tamper test suite**, bit-exact CPU and **real NVIDIA RTX PRO 6000 Blackwell Workstation (`sm_120`, 95 GB VRAM, PyTorch 2.8.0+cu129)** GPU benchmarks, and the accompanying AMS LaTeX manuscript.

---

## Headline Formally Certified Results (`lean/MuonCert/`)

1. **Pure-Algebraic Global Minimax Optimality of Odd Cubics (`cans_cubic_global_minimax_exact`):**
   Universal proof over any `OrderedField K` (zero real analysis, zero IVT) via the exact discriminant identity `4(a^2+ab+b^2)^3 - 27 a^2 b^2 (a+b)^2 = (a-b)^2 (2(a+b)^2 + ab)^2 > 0`.
2. **Universal Single-Step Odd-Quintic Chebyshev–Vandermonde Lower Bounds (`quintic_chebyshev_lower_bound`, `checkQuinticChebyshevLB_sound`):**
   - On `[1/100, 1]`: no odd quintic over any `OrderedField K` achieves uniform error `< 91739/100000` (`0.91739`, `quintic_minimax_lb_1e2`).
   - On `[1/1000, 1]`: no odd quintic over any `OrderedField K` achieves uniform error `< 99135/100000` (`0.99135`, `quintic_minimax_lb_1e3`).
   - Additive-noise sign-flip barrier (`additive_noise_sign_flip_barrier`).
3. **Eight Hardware-Exact IEEE-754 `bfloat16` Certified Schedules (`all_eight_schedules_bf16_hardware_exact`, `cert_bf16_*`):**
   Every coefficient is a verified finite IEEE-754 `bfloat16` dyadic rational (`bf16DecodeValid_sound`, zero hardware rounding loss), universally enclosed over continuous `x₀ ∈ [ε, 1 + η₀]` and adversarial per-step additive noise `|ξ_t| ≤ ρ`:

   | ID | `(K, ε, η₀, ρ)` | Certified Envelope `[l_K, u_K]` | Cert. PEP `c_+/c_-` |
   |---|---|---|---|
   | R1 | `(5, 10⁻³, 0%, 0)` | `[8693/10000, 1411/1250]` (`[0.8693, 1.1288]`) | `≤ 1.299` |
   | R2 | `(5, 10⁻³, 2%, 2⁻⁹)` | `[477/625, 3057/2500]` (`[0.7632, 1.2228]`) | `≤ 1.603` |
   | R3 | `(5, 10⁻³, 5%, 2⁻⁹)` | `[7471/10000, 12497/10000]` (`[0.7471, 1.2497]`) | `≤ 1.673` |
   | R4 | `(5, 10⁻³, 10%, 2⁻⁹)` | `[73/100, 12581/10000]` (`[0.7300, 1.2581]`) | `≤ 1.724` |
   | R5 | `(5, 10⁻², 10%, 2⁻⁷)` | `[9917/10000, 2521/2500]` (`[0.9917, 1.0084]`) | `≤ 1.017` |
   | R6 | `(4, 10⁻², 5%, 2⁻⁸)` | `[4859/5000, 257/250]` (`[0.9718, 1.0280]`) | `≤ 1.058` |
   | R7 | `(3, 10⁻¹, 10%, 2⁻⁶)` | `[983/1000, 1017/1000]` (`[0.9830, 1.0170]`) | `≤ 1.035` |
   | R8 | `(6, 10⁻⁴, 5%, 2⁻¹²)` | `[1851/5000, 1573/1000]` (`[0.3702, 1.5730]`) | `≤ 4.250` |

   *(Plus certified global `[0, 1 + η₀]` zero-blowup theorems for R1, R3, and R5.)*
4. **Universal Ray-Blowup Counterexamples for `bfloat16`-Rounded Polar Express (`arXiv:2505.16932`):**
   Even with `ρ = 0`:
   - Unpadded BF16 Polar Express (`polar_express_unpadded_bf16_ray_blowup`): `∀ x ≥ 1003/1000`, `P_5(x) ≥ 10^9`.
   - `1.01`-padded BF16 Polar Express (`polar_express_pad101_bf16_ray_blowup`): `∀ x ≥ 1009/1000`, `P_5(x) ≥ 10^10`.
   - BF16 Keller Jordan alignment deficit (`keller_jordan_bf16_low_alignment_1e3`): `P_5^{KJ}(1/1000) ≤ 298/625 = 0.4768`.
5. **Nonconvex Spectral-Smoothness PEP & Exact Zero-Gap 1D $C^{1,1}_L$ ($F_{-L,L}$) Theorem (`lean/MuonCert/NonconvexPEP.lean`):**
   - Universal quadratic tail-leakage (`quadratic_tail_leakage_universal`) and SVD nuclear-norm alignment (`svd_alignment_condition_bounded`, `svd_alignment_arbitrary_spectrum`).
   - Inexact Muon (`inexact_muon_optimal_stepsize_rate`) and EMA Momentum-Muon (`momentum_muon_lyapunov_descent`) nonconvex trajectory bounds over inhabited structures (`inexactMuonTrajectory_inhabited`, `momentumMuonTrajectory_inhabited`).
   - Pure-kernel global $C^{1,1}_L$ function model (`SmoothFunction1D K`), deriving Taylor–Hendrickx–Glineur's full $F_{-L,L}$ interpolation inequality WITH `+(g(x) - g(y))^2 / (4 L)` (`smooth1d_thg_interp`) and `g(x)^2 / (2 L) ≤ f(x) - f_*` (`smooth1d_with_lb`).
   - Exact zero-gap 1D $C^{1,1}_L$ PEP bound `min_{0 ≤ k ≤ T} |g(x_k)| ≤ sqrt(2 L Δ_0 / (2T + 1))` (`smooth1d_signgd_zero_gap_pep_upper`, `oned_signgd_zero_gap_pep_upper`) matched by an **explicit globally $C^{1,1}_L$ piecewise-quadratic sawtooth spline function** `fn : SmoothFunction1D K` with attained global minimum (`fn.f x_* = 0`) and `fn.f(x_k) = fn.g(x_k) = 0` for all `k > T` (`smooth1d_signgd_zero_gap_real_function_lower`, `oned_signgd_zero_gap_sawtooth_lower`).

---

## Independent Verification Commands

### 1. Lean 4.37.0 Pure-Kernel Build & 168/168 Axiom Audit
```bash
cd lean
lake build MuonCert MuonCert.Audit
lake env lean MuonCert/Audit.lean
```

### 2. Python Zero-Float Exact-Rational Verifier & Negative Tamper Suite
```bash
python3 verifiers/python/verify_muon_certs.py --ast-zero-float --check-paper
python3 verifiers/python/test_negative_tamper.py
```

### 3. Strict ISO C99 (`-std=c99 -pedantic -Werror`, Zero Compiler Extensions) Zero-Float Verifier
```bash
clang -std=c99 -pedantic -pedantic-errors -O2 -Wall -Wextra -Werror verifiers/c99/verify_muon_certs.c -o /tmp/verify_muon_certs_c99
/tmp/verify_muon_certs_c99
```

### 4. Pure-Stdlib Julia Zero-Float Verifier
```bash
julia verifiers/julia/verify_muon_certs.jl
```

### 5. Empirical Bit-Exact `bfloat16` CPU & NVIDIA Blackwell GPU Benchmarks + Vector PDF Figures
*(Explicitly separated from the exact-rational formal verification chain above; CPU script requires `numpy` + `matplotlib`, GPU script requires CUDA PyTorch.)*
```bash
python3 experiments/eval_bf16_empirical.py
python3 experiments/eval_pytorch_muon_gpu.py --gpt-steps 350 --batch-size 64 --out data/gpu_rtx_pro_6000_results.json
python3 experiments/plot_blackwell_fig5.py
```

**Recorded Hardware Validation (NVIDIA RTX PRO 6000 Blackwell Workstation, `sm_120`, 95 GB VRAM, PyTorch 2.8.0+cu129):**
- **`1024×1024` exact Lean 4 threshold (`scale = 1.009`):** `PolarExpress_raw_5` & `PolarExpress_101_5` both suffer **100% blowup (`inf`)**; `R3_Robust5_5` achieves **0% blowup** (`0.5660` vs Keller Jordan `0.8398`). At clean `scale = 1.000`, `R1_Clean_5` (`0.4185`) beats `PolarExpress_101_5` (`0.4500`).
- **`4096×4096` CUDA-Event Tensor-Core timing (~338 TFLOP/s BF16):** `R6_Fast4` (`4.914 ms`) delivers **`1.241×`** and `R7_Ultra3` (`3.691 ms`) delivers **`1.652×`** real GPU speedup over 5-step Polar Express (`6.097 ms`).
- **`2048×2048` 2-step Power Iteration (overshoot `1.094`–`1.138`):** `PolarExpress_101 (2-PI)` suffers **100% blowup**, while `R5_e2_10pct (2-PI)` achieves **0% blowup** and `0.0162` median error (**`38.9×`** tighter than Frobenius Polar Express `0.6303` and **`34.8×`** tighter than Keller Jordan `0.5644`).
- **Exploratory single-seed 85.5M-Parameter 12-Layer GPT Pretraining on `enwik8` (500 steps = 8.2M tokens = 0.09 epoch, zero overfitting):** `R1_Clean` (`1.2760` / `1.841 bpb`) edges `PolarExpress_101` (`1.2790` / `1.845 bpb`) and beats `AdamW` (`1.5708` / `2.266 bpb`), `R3_Robust5` leads at steps 100 & 200 (`1.6169`), and 4-step `R6_Fast4` runs `+3.6%` faster end-to-end (`175,373 tok/s`).
- **Exploratory single-seed 162.2M-Parameter Modern GPT-2 (`modded-nanogpt` style: RoPE + QK-Norm + ReLU² + Softcap 30 + `torch.compile`) on Pinned Official FineWeb-10B (`kjj0/fineweb10B-gpt2`, immutable commit `889765ea1f903759787add96995d81171b632d0c`, exact shard SHA-256 verified in `experiments/eval_fineweb_qknorm_gpt.py`, 500 steps = 16.38M tokens; small loss margins between stable schedules are exploratory pending multi-seed replication):**
  - **`Ours R5 (Blk4 4-PI, 1.05×)` trains cleanly with 0% blowup across 24,000 matrix updates and lowest observed validation loss `5.1273`** (vs. `KellerJordan 5 (Blk4 4-PI, 1.05×)` `5.1410`, `KellerJordan 5 (Frob)` `5.2011`, `PolarExpress 1.01 (Frob)` `5.2622`, and `AdamW` `6.4221`).
  - **`PolarExpress 1.01 (Blk4 4-PI, 1.05×)` still hits `NS_BLOWUP` at step 26 (`L14, ov = 1.0488`)** even with an extra `1.05×` safety divisor on top of its `1.01` scaling.
  - **3-step `Ours R7 Ultra-3` (–40% NS GEMMs) completes stably at `5.1654`** (0% blowup), ahead of both 5-step Frobenius baselines (`KJ 5.2011` and `PE 5.2622`) in this run.

### 6. Manuscript Compilation
```bash
tectonic paper/Muon_Minimax_BF16_PEP_Lean4.tex
```

---

## Repository Layout

- `lean/` — Zero-Mathlib Lean 4.37.0 formalization (`OrderedField`, `OddPolyBernstein`, `ChebyshevMinimax`, `BF16Certificates`, `NonconvexPEP`, `Audit`)
- `data/` — Certified `bfloat16` schedules (`bf16_schedules.json`), CPU empirical results (`empirical_bf16_results.json`), NVIDIA RTX PRO 6000 Blackwell GPU results (`gpu_rtx_pro_6000_*.json`), and SHA-256 checksums (`SHA256SUMS.txt`)
- `verifiers/python/` — AST-audited zero-float Python verifier & 10-test negative tamper suite
- `verifiers/c99/` — Strict ISO C99 (`-std=c99 -pedantic -Werror`) 256-bit zero-float verifier (zero compiler extensions)
- `verifiers/julia/` — Pure-stdlib Julia `Rational{BigInt}` zero-float verifier
- `experiments/` — Bit-exact CPU & CUDA PyTorch `bfloat16` empirical scripts (`eval_bf16_empirical.py`, `eval_pytorch_muon_gpu.py`, `eval_fineweb_qknorm_gpt.py`, `plot_blackwell_fig5.py`)
- `paper/` — AMS LaTeX manuscript (`Muon_Minimax_BF16_PEP_Lean4.tex`, `.pdf`) and 5 vector PDF figures (`paper/figures/`)
