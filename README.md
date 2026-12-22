# Pure-Kernel Lean 4 Certification of Exact `bfloat16` Newton–Schulz Schedules, Polar Express Blowup Counterexamples, and Nonconvex PEP Bounds for Muon (v1.0.0)

**Author:** Ivan Bešević (Independent Researcher)  
**Release:** `v1.0.0` (December 22, 2026)  
**License:** MIT

This repository provides a standalone, zero-Mathlib **Lean 4.37.0** formalization (`MuonCert`, **157/157 public theorems** axiom-audited), three independent **zero-float exact-rational verifiers** (Python stdlib, strict C99 `-Werror`, pure-stdlib Julia), an adversarial **9/9 negative tamper test suite**, bit-exact empirical IEEE-754 `bfloat16` benchmarks, and the accompanying AMS LaTeX manuscript.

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
5. **Nonconvex Spectral-Smoothness PEP & Exact Zero-Gap 1D $F_{-L,L}$ Theorem (`lean/MuonCert/NonconvexPEP.lean`):**
   - Universal quadratic tail-leakage (`quadratic_tail_leakage_universal`) and SVD nuclear-norm alignment (`svd_alignment_condition_bounded`, `svd_alignment_arbitrary_spectrum`).
   - Inexact Muon (`inexact_muon_optimal_stepsize_rate`) and EMA Momentum-Muon (`momentum_muon_lyapunov_descent`) nonconvex trajectory bounds over inhabited structures (`inexactMuonTrajectory_inhabited`, `momentumMuonTrajectory_inhabited`).
   - Exact zero-gap 1D $F_{-L,L}$ PEP bound `min_{0 ≤ k ≤ T} |g_k| ≤ sqrt(2 L Δ_0 / (2T + 1))` (`oned_signgd_zero_gap_pep_upper`) matched by an explicit trajectory witness for every `T ≥ 0` (`oned_signgd_zero_gap_sawtooth_lower`).

---

## Independent Verification Commands

### 1. Lean 4.37.0 Pure-Kernel Build & 157/157 Axiom Audit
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

### 3. Strict C99 (`-Werror`) Zero-Float Verifier
```bash
clang -std=c99 -O2 -Wall -Wextra -Werror verifiers/c99/verify_muon_certs.c -o /tmp/verify_muon_certs_c99
/tmp/verify_muon_certs_c99
```

### 4. Pure-Stdlib Julia Zero-Float Verifier
```bash
julia verifiers/julia/verify_muon_certs.jl
```

### 5. Empirical Bit-Exact `bfloat16` Matrix & MLP Benchmarks + Vector PDF Figures
*(Explicitly separated from the exact-rational formal verification chain above; requires `numpy` and `matplotlib`.)*
```bash
python3 experiments/eval_bf16_empirical.py
```

### 6. Manuscript Compilation
```bash
tectonic paper/Muon_Minimax_BF16_PEP_Lean4.tex
```

---

## Repository Layout

- `lean/` — Zero-Mathlib Lean 4.37.0 formalization (`OrderedField`, `OddPolyBernstein`, `ChebyshevMinimax`, `BF16Certificates`, `NonconvexPEP`, `Audit`)
- `data/` — Certified `bfloat16` schedules (`bf16_schedules.json`), empirical results (`empirical_bf16_results.json`), and SHA-256 checksums (`SHA256SUMS.txt`)
- `verifiers/python/` — AST-audited zero-float Python verifier & 9-test negative tamper suite
- `verifiers/c99/` — Strict C99 `-Werror` `__int128` zero-float verifier
- `verifiers/julia/` — Pure-stdlib Julia `Rational{BigInt}` zero-float verifier
- `experiments/` — Bit-exact IEEE-754 `bfloat16` matrix/MLP empirical evaluation & PDF figure generator
- `paper/` — AMS LaTeX manuscript (`Muon_Minimax_BF16_PEP_Lean4.tex`, `.pdf`) and 4 vector PDF figures (`paper/figures/`)
