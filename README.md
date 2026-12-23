# Pure-Kernel Lean 4 Certification of Exact `bfloat16` Newton–Schulz Schedules, Polar Express Blowup Counterexamples, and Conditional Nonconvex / Exact 1D PEP Bounds for Muon (v1.3.1)

**Author:** Ivan Bešević (Independent Researcher)  
**Release:** `v1.3.1` (December 23, 2026)  
**License:** MIT

This repository provides a standalone, zero-Mathlib **Lean 4.37.0** formalization (`MuonCert`, **168/168 public theorems** axiom-audited — explicitly **76 Muon/PEP/BF16/Chebyshev/Bernstein domain theorems** + **92 generic `OrderedField`/`QRat` algebraic foundation lemmas**), three independent **zero-float exact-rational verifiers** (Python stdlib, strict ISO C99 `-std=c99 -pedantic -Werror` with zero compiler extensions, pure-stdlib Julia), an adversarial **10/10 negative tamper test suite**, bit-exact CPU and **real NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 95 GB VRAM, PyTorch 2.8.0+cu129)** GPU benchmarks (including full exploratory FineWeb-10B failure logs and a controlled **3-seed matched-LR** comparison), and the accompanying AMS LaTeX manuscript.

---

## Headline Formally Certified Results (`lean/MuonCert/`)

*Theorem breakdown (168/168 audited public theorems, exact declared-vs-audited set equality enforced in CI): 16 `BF16Certificates` + 7 `ChebyshevMinimax` + 14 `OddPolyBernstein` + 39 `NonconvexPEP` = **76 domain theorems**, plus **92 generic `OrderedField`/`QRat` foundation lemmas**.*

1. **Pure-Algebraic Global Minimax Optimality of Odd Cubics (`cans_cubic_global_minimax_exact`):**
   Universal proof over any `OrderedField K` (zero real analysis, zero IVT) via the exact discriminant identity `4(a^2+ab+b^2)^3 - 27 a^2 b^2 (a+b)^2 = (a-b)^2 (2(a+b)^2 + ab)^2 > 0`.
2. **Universal Single-Step Odd-Quintic Chebyshev–Vandermonde Lower Bounds (`quintic_chebyshev_lower_bound`, `checkQuinticChebyshevLB_sound`):**
   - On `[1/100, 1]`: no odd quintic over any `OrderedField K` achieves uniform error `< 91739/100000` (`0.91739`, `quintic_minimax_lb_1e2`).
   - On `[1/1000, 1]`: no odd quintic over any `OrderedField K` achieves uniform error `< 99135/100000` (`0.99135`, `quintic_minimax_lb_1e3`).
   - Additive-noise sign-flip barrier (`additive_noise_sign_flip_barrier`).
3. **Eight Hardware-Exact IEEE-754 `bfloat16` Certified Schedules (`all_eight_schedules_bf16_hardware_exact`, `cert_bf16_*`):**
   Every coefficient is a verified finite IEEE-754 `bfloat16` dyadic rational (`bf16DecodeValid_sound`, zero hardware rounding loss), universally enclosed over continuous `x₀ ∈ [ε, 1 + η₀]` and adversarial per-step additive noise `|ξ_t| ≤ ρ`:

   | ID | `(K, ε, η₀, ρ)` | Certified Envelope `[l_K, u_K]` | Cert. Ratio `u_K/l_K` (`c_+/c_-`) |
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
4. **Universal Estimator-Overshoot Boundary Counterexamples for `bfloat16`-Rounded Polar Express (`arXiv:2505.16932`):**
   Characterizes a **robustness boundary under estimator-based spectral normalization** (where an approximate spectral-norm estimator leaves `σ_max(X₀) > 1.003` or `1.009`), **not** a defect of Polar Express under its published Frobenius normalization (where `σ_max(X₀) ≤ ‖X₀‖_F = 1` holds by construction and `PE 1.01 (Frob)` trains cleanly at `5.2622` on FineWeb-10B and `1.2790` on `enwik8`). Even with `ρ = 0`:
   - Unpadded BF16 Polar Express (`polar_express_unpadded_bf16_ray_blowup`): `∀ x ≥ 1003/1000`, `P_5(x) ≥ 10^9`.
   - `1.01`-padded BF16 Polar Express (`polar_express_pad101_bf16_ray_blowup`): `∀ x ≥ 1009/1000`, `P_5(x) ≥ 10^10`.
   - BF16 Keller Jordan alignment deficit (`keller_jordan_bf16_low_alignment_1e3`): `P_5^{KJ}(1/1000) ≤ 298/625 = 0.4768`.
5. **Conditional Nonconvex Descent Bounds & Exact Zero-Gap 1D $C^{1,1}_L$ ($F_{-L,L}$) PEP Theorem (`lean/MuonCert/NonconvexPEP.lean`):**
   - Universal quadratic tail-leakage (`quadratic_tail_leakage_universal`) and SVD nuclear-norm alignment (`svd_alignment_condition_bounded`, `svd_alignment_arbitrary_spectrum`).
   - **Conditional nonconvex trajectory bounds (explicit scope):** `InexactMuonTrajectory` (`inexact_muon_descent_telescope`, `inexact_muon_optimal_stepsize_rate`) and `MomentumMuonTrajectory` (`momentum_muon_lyapunov_descent`) are **conditional on the assumed per-step descent inequality** (`descent` field — plus `residual_rec` for momentum — with abstract constants `c_-`, `c_+ > 0`). Their non-vacuity inhabitants (`inexactMuonTrajectory_inhabited`, `momentumMuonTrajectory_inhabited`) are the trivial stationary trajectory `g = 0` (`e = 0`). Lean proves the telescoping / Lyapunov consequences given `descent` and separately certifies the rational scalar ratios `u_K / l_K`; Lean does **not** derive that real matrix Muon or the BF16 polynomial schedules satisfy `descent`.
   - **Only tight (zero-gap) PEP result — 1D scalar $C^{1,1}_L$ ($F_{-L,L}$) sign-GD:** Pure-kernel global $C^{1,1}_L$ function model (`SmoothFunction1D K`) deriving Taylor–Hendrickx–Glineur's full $F_{-L,L}$ interpolation inequality WITH `+(g(x) - g(y))^2 / (4 L)` (`smooth1d_thg_interp`) and `g(x)^2 / (2 L) ≤ f(x) - f_*` (`smooth1d_with_lb`), yielding the exact zero-gap 1D bound `min_{0 ≤ k ≤ T} |g(x_k)| ≤ sqrt(2 L Δ_0 / (2T + 1))` (`smooth1d_signgd_zero_gap_pep_upper`, `oned_signgd_zero_gap_pep_upper`) matched by an **explicit globally $C^{1,1}_L$ piecewise-quadratic sawtooth spline function** `fn : SmoothFunction1D K` with attained global minimum (`fn.f x_* = 0`) and `fn.f(x_k) = fn.g(x_k) = 0` for all `k > T` (`smooth1d_signgd_zero_gap_real_function_lower`, `oned_signgd_zero_gap_sawtooth_lower`).

---

## Independent Verification Commands

### 1. Lean 4.37.0 Pure-Kernel Build & 168/168 Axiom Audit (76 Domain + 92 `OrderedField`/`QRat`)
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
*(Explicitly separated from the exact-rational formal verification chain above; CPU script requires `numpy` + `matplotlib`, GPU scripts require CUDA PyTorch.)*
```bash
python3 experiments/eval_bf16_empirical.py
python3 experiments/eval_pytorch_muon_gpu.py --gpt-steps 350 --batch-size 64 --out data/gpu_rtx_pro_6000_results.json
python3 experiments/eval_fineweb_3seed_matched_lr.py --steps 500 --seeds 20261223,20261224,20261225 --lrs 0.017,0.020 --out data/fineweb_3seed_matched_lr_results.json
python3 experiments/plot_blackwell_fig5.py
```

---

## Recorded Hardware Validation (NVIDIA RTX PRO 6000 Blackwell, `sm_120`, PyTorch 2.8.0+cu129)

### A. Matrix Polar Orthogonalization & Kernel Timing (`data/gpu_rtx_pro_6000_results.json`)
- **`1024×1024` certified `+0.9%` overshoot boundary (`scale = 1.009`):** Evaluated directly at the Lean-certified robustness boundary (`Theorem 4.2`), `PolarExpress_raw_5` & `PolarExpress_101_5` both suffer **100% blowup (`inf`)**; `R3_Robust5_5` achieves **0% blowup** (`0.5660` vs. Keller Jordan `0.8398`). At clean `scale = 1.000` (where Frobenius normalization guarantees `σ_max ≤ 1`), `PolarExpress_101_5` has **0% blowup** (`0.4500`), `R1_Clean_5` reaches `0.4185`, and `KellerJordan_5` reaches `0.8434`.
- **`4096×4096` CUDA-Event Tensor-Core timing (~338 TFLOP/s BF16):** `R6_Fast4` (`4.914 ms`) delivers **`1.241×`** and `R7_Ultra3` (`3.691 ms`) delivers **`1.652×`** real GPU kernel speedup over 5-step Polar Express (`6.097 ms`).
- **`2048×2048` 2-step Power Iteration vs. Frobenius (overshoot `1.094`–`1.138`, median `1.113`):** Because empirical 2-step PI overshoots exceed `+5%`, **`PolarExpress_101 (2-PI)`**, **`R3 (2-PI)`**, and **`R6 (2-PI)`** all suffer **100% blowup**. Only `R5_e2_10pct (2-PI)` (`0.0162`) and `KellerJordan_5 (2-PI)` (`0.5644`) survive with **0% blowup**. Note carefully that the **`38.9×` tighter** ratio (`0.0162` vs. `PolarExpress_101 (Frob)` `0.6303`) compares `R5` under **power-iteration normalization** against `PE` under **Frobenius normalization**, so the gap vs. Frobenius `PE` stems primarily from the normalizer (Frobenius shrinks small singular values) rather than the polynomial alone; at **matched 2-step PI**, `R5` (`0.0162`) is **`34.8×`** tighter than `KellerJordan_5 (2-PI)` (`0.5644`).

### B. Exploratory 85.5M GPT on `enwik8` and `TinyShakespeare` (`data/gpu_rtx_pro_6000_enwik8.json`, `gpu_rtx_pro_6000_results.json`, `gpu_rtx_pro_6000_gpt_warm_pi.json`)
- **`enwik8` (500 steps = 8.2M tokens = 0.09 epoch, zero overfitting, Frob `lr=0.02`):**
  - **`KellerJordan 5 (Frob)` achieves the lowest validation loss: `1.2695` (`1.831 bpb`, `169,330 tok/s`)**, beating `R1 Clean` (`1.2760` / `1.841 bpb`, `169,025 tok/s`), `PolarExpress 1.01` (`1.2790` / `1.845 bpb`, `169,349 tok/s`), `R3 Robust-5%` (`1.2815` / `1.849 bpb`, `168,943 tok/s`; leads early at steps 100 & 200), `R6 Fast-4` (`1.2926` / `1.865 bpb`), and `AdamW (lr=6e-4)` (`1.5708` / `2.266 bpb`, `219,093 tok/s`).
  - 4-step **`R6 Fast-4` runs `+3.6%` faster end-to-end (`175,373 tok/s`), at a validation-loss cost of `+0.017` nats vs. R1 (`+0.023` nats vs. KJ, `+0.014` nats vs. PE)**.
- **`TinyShakespeare` (85.5M GPT, Frob `lr=0.02`):**
  - 350 steps (`gpu_rtx_pro_6000_results.json`): **`KellerJordan` (`1.5643`, best pre-overfit `1.5349` @ step 290)** beats `R1` (`1.5790`, best `1.5432`), `PE 1.01` (`1.5831`, best `1.5468`), and `AdamW` (`1.7597`).
  - 400 steps (`gpu_rtx_pro_6000_gpt_warm_pi.json`): Frob final losses `R7` `1.5675`, `R6` `1.5869` (best pre-overfit `1.5439`), `AdamW` `1.6121`, `KJ` `1.6310` (best `1.5463`), `R1` `1.6464` (best `1.5457`), `PE 1.01` `1.6559` (best `1.5590`); Warm 1-PI diverges for `KJ` (step 23), `R3` (step 19), `R5` (step 22), `R6` (step 20), `R7` (step 72) and stalls for `PE 1.01` (`5.5312`).
- **Universal 2-PI divergence across every schedule:** Every 2-PI GPT run diverges regardless of polynomial schedule — on `TinyShakespeare` (350 steps), `PE 1.01` hits `NaN` at step `0` and `R3`/`R5`/`R6` all hit `NaN` at step `1`; on `enwik8` (Warm 2-PI, `lr=0.005`), all five schedules hit `NaN` at steps `30`–`40` (`PE` 30, `R6` 34, `R3` 37, `R5` 39, `KJ` 40). Certified polynomial overshoot robustness does **not** rescue the unnormalised/under-estimated 2-PI regime.

### C. 162.2M Modern GPT-2 on Pinned `FineWeb-10B`: Full Exploratory Sweep (Including All Failures) & Controlled 3-Seed Matched-LR Benchmark
*(Pinned `kjj0/fineweb10B-gpt2` immutable commit `889765ea1f903759787add96995d81171b632d0c`, exact shard SHA-256 verified, 500 steps = 16.38M tokens per run.)*

#### 1. Complete Disclosure of Archived Exploratory Normalizer Sweeps & Forking Paths
Real GPT gradient trajectories frequently produced transient spectral overshoots (`1.11`–`1.89`) exceeding the certified `+5%`/`+10%` basins of R3–R7. Uncertified `KellerJordan 5` survived both `Blk4 3-PI` and `Blk4 4-PI + 1.05×` where certified schedules failed, and the exploratory sweep over normalizers (`Warm 1-PI → Warm 3-PI → Blk4 3-PI → Blk4 4-PI + 1.05×`) stopped at the first configuration where `R5` and `R7` completed cleanly:

| Archived Sweep (`data/gpu_rtx_pro_6000_fineweb_*.json`) | LR | PE 1.01 | Keller Jordan 5 | Ours R3 | Ours R5 | Ours R6 | Ours R7 |
|---|---|---|---|---|---|---|---|
| Frobenius eager (`fineweb_qknorm.json`; `AdamW lr=1.5e-3`: `6.4221`, `R1`: `5.2739`) | `0.030` | `5.2647` | `5.2114` | — | — | `5.3000` | `5.3838` |
| Frobenius compiled ref (`fineweb_warm_pi.json`) | `0.030` | `5.2622` | `5.2011` | — | — | — | — |
| Warm 1-PI eager (`fineweb_qknorm.json`) | `0.020` | fail @ 1 | fail @ 1 | fail @ 1 | fail @ 1 | fail @ 1 | fail @ 1 |
| Warm 1-PI compiled (`fineweb_warm_pi.json`) | `0.020` | @ 2 (`1.026`) | @ 36 (`1.435`) | @ 19 (`1.126`) | @ 21 (`1.261`) | @ 2 (`1.070`) | @ 21 (`1.167`) |
| Warm 3-PI (`fineweb_warm3pi.json`) | `0.020` | @ 2 (`1.026`) | @ 35 (`2.325`) | @ 18 (`1.182`) | @ 28 (`1.893`) | @ 2 (`1.069`) | @ 40 (`1.242`) |
| Warm 3-PI (`fineweb_warm3pi.json`) | `0.030` | — | — | — | @ 24 (`1.297`) | — | @ 24 (`1.205`) |
| Blk4 3-PI (`fineweb_block_pi.json`) | `0.020` | @ 2 (`1.026`) | **`5.1423`** (survived) | @ 23 (`1.116`) | @ 56 (`1.237`) | @ 2 (`1.069`) | @ 107 (`1.156`) |
| Blk4 3-PI (`fineweb_block_pi.json`) | `0.030` | — | — | — | @ 172 (`1.243`) | — | — |
| Blk4 4-PI + `1.05×` (`fineweb_final_showdown.json`, **unmatched LRs**) | `0.017`/`0.020` | @ 26 (`1.049`, `lr=0.017`) | `5.1410` (`lr=0.020`) | @ 113 (`1.175`, `lr=0.017`) | `5.1273` (`lr=0.017`) | @ 117 (`1.133`, `lr=0.017`) | `5.1654` (`lr=0.020`) |

- **Unmatched-LR & normalizer-attribution caveat:** In the archived single-seed `Blk4 4-PI + 1.05×` table, `R5` used `lr=0.017` (`5.1273`) while `KellerJordan` used `lr=0.020` (`5.1410`), so `0.0137` nats is not a controlled comparison. The dominant `~0.06` nat gain (`5.20 → 5.14`) comes from switching from Frobenius normalization to `Blk4-PI` spectral normalization — a gain Keller Jordan equally gets (`5.2011 → 5.1410`).

#### 2. Controlled 3-Seed Matched-LR Comparison: `Ours R5` vs. `Keller-Jordan` (`data/fineweb_3seed_matched_lr_results.json`)
To resolve the unmatched learning rates and single-seed limitation of the archived showdown above, we ran a controlled **3-seed paired matched-LR benchmark** (`experiments/eval_fineweb_3seed_matched_lr.py`, `data/fineweb_3seed_matched_lr_results.json`) on an NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120`, 95.0 GB VRAM, PyTorch `2.8.0+cu129`), comparing `Ours R5` and `KellerJordan 5` under **identical `Blk4 4-PI + 1.05×` normalization**, identical per-seed initial weights, identical per-seed disjoint 16.38M-token FineWeb-10B slices (verified SHA-256), and **equal learning rates** (`lr = 0.017` and `lr = 0.020`) across seeds `20261223`, `20261224`, `20261225` (12/12 runs completed with 0% blowups; `ov_med = 0.9524`, `ov_max ≤ 1.1008`):

| Matched LR | Schedule (`Blk4 4-PI, 1.05×`) | Seed `20261223` | Seed `20261224` | Seed `20261225` | Mean ± Std (3 seeds) | Paired `R5 − KJ` (Mean ± Std) |
|---|---|---|---|---|---|---|
| `lr = 0.017` | `Ours R5` (5-step) | `5.1259` | `5.1263` | `5.1248` | `5.1257 ± 0.0008` | `-0.0055 ± 0.0041` |
| `lr = 0.017` | `KellerJordan 5` (5-step) | `5.1337` | `5.1271` | `5.1327` | `5.1312 ± 0.0036` | — |
| `lr = 0.020` | `KellerJordan 5` (5-step) | `5.1409` | `5.1425` | `5.1506` | `5.1447 ± 0.0052` | `+0.0054 ± 0.0040` |
| `lr = 0.020` | `Ours R5` (5-step) | `5.1499` | `5.1487` | `5.1517` | `5.1501 ± 0.0015` | — |

**Honest takeaway:** Both schedules improve substantially at `lr = 0.017` relative to `lr = 0.020` (`-0.0135` nats for KJ; `-0.0244` nats for R5), confirming that the archived single-seed `0.0137`-nat gap (`R5@0.017` `5.1273` vs. `KJ@0.020` `5.1410`) was **predominantly a learning-rate effect**. At matched learning rates, `R5` and `KellerJordan` are near-parity within `±0.0055` nats (`R5` edges `KJ` by `-0.0055 ± 0.0041` at `lr = 0.017`, while `KJ` edges `R5` by `+0.0054 ± 0.0040` at `lr = 0.020`; `R5` shows smaller across-seed dispersion `0.0008`/`0.0015` vs. `0.0036`/`0.0052`), and the dominant `~0.06`–`0.07` nat improvement over Frobenius Muon (`5.20 → 5.13`) comes from the `Blk4 4-PI + 1.05×` spectral normalizer shared by both schedules.

---

### 6. Manuscript Compilation
```bash
tectonic -X compile paper/Muon_Minimax_BF16_PEP_Lean4.tex
```

---

## Repository Layout

- `lean/` — Zero-Mathlib Lean 4.37.0 formalization (`OrderedField`, `OddPolyBernstein`, `ChebyshevMinimax`, `BF16Certificates`, `NonconvexPEP`, `Audit`)
- `data/` — Certified `bfloat16` schedules (`bf16_schedules.json`), CPU empirical results (`empirical_bf16_results.json`), NVIDIA RTX PRO 6000 Blackwell GPU results (`gpu_rtx_pro_6000_*.json`, `fineweb_3seed_matched_lr_results.json`), and SHA-256 checksums (`SHA256SUMS.txt`)
- `verifiers/python/` — AST-audited zero-float Python verifier & 10-test negative tamper suite
- `verifiers/c99/` — Strict ISO C99 (`-std=c99 -pedantic -Werror`) 256-bit zero-float verifier (zero compiler extensions)
- `verifiers/julia/` — Pure-stdlib Julia `Rational{BigInt}` zero-float verifier
- `experiments/` — Bit-exact CPU & CUDA PyTorch `bfloat16` empirical scripts (`eval_bf16_empirical.py`, `eval_pytorch_muon_gpu.py`, `eval_fineweb_qknorm_gpt.py`, `eval_fineweb_3seed_matched_lr.py`, `plot_blackwell_fig5.py`)
- `paper/` — AMS LaTeX manuscript (`Muon_Minimax_BF16_PEP_Lean4.tex`, `.pdf`) and 5 vector PDF figures (`paper/figures/`)
