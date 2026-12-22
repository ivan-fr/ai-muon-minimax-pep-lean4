import MuonCert.OrderedField

/-!
# Universal Odd-Quintic Bernstein Continuous-Interval, Perturbed-Basin, & Ray-Blowup Engine

100% pure-kernel Lean 4.37.0 (zero Mathlib, zero `native_decide`).
Provides:
1. Universal degree-5 Bernstein identity over ANY `OrderedField K`:
   For any odd quintic `p(x) = a x + b x^3 + c x^5` and any `[l, u]` (`l ≤ u`),
   writing `x = l + t (u - l)` with `t ∈ [0, 1]`,
     `p(x) = ∑_{k=0}^5 C(5, k) t^k (1 - t)^{5 - k} β_k`.
2. Universal soundness theorem `bernstein5_bounds_sound`:
   `L ≤ β_k ≤ U (∀ k ∈ 0..5) → ∀ x ∈ [l, u], L ≤ p(x) ≤ U` (ZERO sampling gap!).
3. Universal rational subdivision checker `checkStepEnclosure` + soundness `checkStepEnclosure_sound`.
4. Universal inductive perturbed-dynamics reachability `PerturbedReachable` + soundness
   `checkPerturbedSchedule_sound` certifying continuous forward-invariance under adversarial
   perturbations `|ξ_t| ≤ ρ`.
5. Universal Taylor-ray lower-bound soundness `checkRayStep_sound` + `checkRayBlowup_sound`,
   certifying that EVERY `x ≥ x₀` explodes past a threshold `M` in `K` steps.
-/

namespace MuonCert

/-! ## Section 1: Odd Quintic Polynomials -/

structure OddPoly (K : Type u) where
  a : K
  b : K
  c : K

def OddPoly.eval {K : Type u} [OrderedField K] (p : OddPoly K) (x : K) : K :=
  let x2 := x * x
  let x3 := x2 * x
  let x5 := x3 * x2
  p.a * x + p.b * x3 + p.c * x5

structure OddPolyQ where
  a : QRat
  b : QRat
  c : QRat
deriving Repr

def OddPolyQ.toField (K : Type u) [OrderedField K] (p : OddPolyQ) : OddPoly K :=
  ⟨p.a.toField K, p.b.toField K, p.c.toField K⟩

def OddPolyQ.evalQ (p : OddPolyQ) (x : QRat) : QRat :=
  let x2 := x * x
  let x3 := x2 * x
  let x5 := x3 * x2
  p.a * x + p.b * x3 + p.c * x5

theorem OddPolyQ.evalQ_toField {K : Type u} [OrderedField K] (p : OddPolyQ) (x : QRat) :
    (p.evalQ x).toField K = (p.toField K).eval (x.toField K) := by
  unfold OddPolyQ.evalQ OddPolyQ.toField OddPoly.eval
  simp only [QRat.toField_add, QRat.toField_mul]

/-! ## Section 2: Degree-5 Bernstein Basis Soundness over ANY OrderedField `K` -/

section BernsteinField

variable {K : Type u} [OrderedField K]

/-- Binomial power helper `x^n` in an `OrderedField`. -/
def kpow (x : K) : Nat → K
  | 0 => 1
  | n + 1 => kpow x n * x

theorem kpow_nonneg {x : K} (hx : 0 ≤ x) (n : Nat) : 0 ≤ kpow x n := by
  induction n with
  | zero => exact le_of_lt OrderedField.zero_lt_one
  | succ k ih => exact OrderedField.mul_nonneg ih hx

theorem kpow_add_one (x : K) (n : Nat) : kpow x (n + 1) = kpow x n * x := rfl

private theorem mul_le_of_nonneg_weight {w v U : K} (hw : 0 ≤ w) (hv : v ≤ U) :
    w * v ≤ w * U := mul_le_mul_of_nonneg_left hv hw

private theorem le_mul_of_nonneg_weight {w L v : K} (hw : 0 ≤ w) (hv : L ≤ v) :
    w * L ≤ w * v := mul_le_mul_of_nonneg_left hv hw

/-- Exact degree-5 Bernstein weights `C(5, k) t^k (1 - t)^(5 - k)` sum identically to `1`. -/
theorem bernstein5_partition_of_unity (t : K) :
    let s := 1 - t
    let c5 := ofNat K 5
    let c10 := ofNat K 10
    kpow s 5 + c5 * (t * kpow s 4) + c10 * (kpow t 2 * kpow s 3) +
    c10 * (kpow t 3 * kpow s 2) + c5 * (kpow t 4 * s) + kpow t 5 = 1 := by
  intro s c5 c10
  have hst : t + s = 1 := by rw [OrderedField.add_comm, sub_add_cancel]
  -- Expand (t + s)^5 = 1 directly via binomial expansion
  have h5_eq1 :
      (((t + s) * (t + s)) * ((t + s) * (t + s))) * (t + s) = 1 := by
    rw [hst, OrderedField.one_mul, OrderedField.one_mul, OrderedField.one_mul]
  -- Direct polynomial expansion of (t + s)^5 using binomial additions
  have heq :
      (((t + s) * (t + s)) * ((t + s) * (t + s))) * (t + s) =
      kpow s 5 + c5 * (t * kpow s 4) + c10 * (kpow t 2 * kpow s 3) +
      c10 * (kpow t 3 * kpow s 2) + c5 * (kpow t 4 * s) + kpow t 5 := by
    have hc5 : c5 = 1 + 1 + 1 + 1 + 1 := by
      show ofNat K 5 = 1 + 1 + 1 + 1 + 1
      simp only [ofNat, OrderedField.zero_add]
    have hc10 : c10 = 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 := by
      show ofNat K 10 = 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1
      simp only [ofNat, OrderedField.zero_add]
    rw [hc5, hc10]
    simp only [kpow, OrderedField.one_mul, OrderedField.left_distrib, right_distrib]
    ac_rfl
  rw [← heq, h5_eq1]

/-- Convex-hull upper & lower bound for ANY 6-term degree-5 Bernstein combination on `t ∈ [0, 1]`. -/
theorem bernstein5_convex_hull {t L U b0 b1 b2 b3 b4 b5 : K}
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1)
    (hl0 : L ≤ b0) (hl1 : L ≤ b1) (hl2 : L ≤ b2) (hl3 : L ≤ b3) (hl4 : L ≤ b4) (hl5 : L ≤ b5)
    (hu0 : b0 ≤ U) (hu1 : b1 ≤ U) (hu2 : b2 ≤ U) (hu3 : b3 ≤ U) (hu4 : b4 ≤ U) (hu5 : b5 ≤ U) :
    let s := 1 - t
    let c5 := ofNat K 5
    let c10 := ofNat K 10
    let val :=
      kpow s 5 * b0 +
      (c5 * (t * kpow s 4)) * b1 +
      (c10 * (kpow t 2 * kpow s 3)) * b2 +
      (c10 * (kpow t 3 * kpow s 2)) * b3 +
      (c5 * (kpow t 4 * s)) * b4 +
      kpow t 5 * b5
    L ≤ val ∧ val ≤ U := by
  intro s c5 c10 val
  have hs0 : 0 ≤ s := sub_nonneg.mpr ht1
  have hw0 : 0 ≤ kpow s 5 := kpow_nonneg hs0 5
  have hw1 : 0 ≤ c5 * (t * kpow s 4) :=
    OrderedField.mul_nonneg (ofNat_nonneg 5) (OrderedField.mul_nonneg ht0 (kpow_nonneg hs0 4))
  have hw2 : 0 ≤ c10 * (kpow t 2 * kpow s 3) :=
    OrderedField.mul_nonneg (ofNat_nonneg 10) (OrderedField.mul_nonneg (kpow_nonneg ht0 2) (kpow_nonneg hs0 3))
  have hw3 : 0 ≤ c10 * (kpow t 3 * kpow s 2) :=
    OrderedField.mul_nonneg (ofNat_nonneg 10) (OrderedField.mul_nonneg (kpow_nonneg ht0 3) (kpow_nonneg hs0 2))
  have hw4 : 0 ≤ c5 * (kpow t 4 * s) :=
    OrderedField.mul_nonneg (ofNat_nonneg 5) (OrderedField.mul_nonneg (kpow_nonneg ht0 4) hs0)
  have hw5 : 0 ≤ kpow t 5 := kpow_nonneg ht0 5
  have hsum : kpow s 5 + c5 * (t * kpow s 4) + c10 * (kpow t 2 * kpow s 3) +
      c10 * (kpow t 3 * kpow s 2) + c5 * (kpow t 4 * s) + kpow t 5 = 1 :=
    bernstein5_partition_of_unity t
  constructor
  · have hlo := add_le_add
      (add_le_add (add_le_add (add_le_add (add_le_add
        (le_mul_of_nonneg_weight hw0 hl0) (le_mul_of_nonneg_weight hw1 hl1))
        (le_mul_of_nonneg_weight hw2 hl2)) (le_mul_of_nonneg_weight hw3 hl3))
        (le_mul_of_nonneg_weight hw4 hl4)) (le_mul_of_nonneg_weight hw5 hl5)
    have hfac :
        kpow s 5 * L + c5 * (t * kpow s 4) * L + c10 * (kpow t 2 * kpow s 3) * L +
        c10 * (kpow t 3 * kpow s 2) * L + c5 * (kpow t 4 * s) * L + kpow t 5 * L = L := by
      rw [← right_distrib, ← right_distrib, ← right_distrib, ← right_distrib, ← right_distrib,
          hsum, OrderedField.one_mul]
    rw [hfac] at hlo
    exact hlo
  · have hhi := add_le_add
      (add_le_add (add_le_add (add_le_add (add_le_add
        (mul_le_of_nonneg_weight hw0 hu0) (mul_le_of_nonneg_weight hw1 hu1))
        (mul_le_of_nonneg_weight hw2 hu2)) (mul_le_of_nonneg_weight hw3 hu3))
        (mul_le_of_nonneg_weight hw4 hu4)) (mul_le_of_nonneg_weight hw5 hu5)
    have hfac :
        kpow s 5 * U + c5 * (t * kpow s 4) * U + c10 * (kpow t 2 * kpow s 3) * U +
        c10 * (kpow t 3 * kpow s 2) * U + c5 * (kpow t 4 * s) * U + kpow t 5 * U = U := by
      rw [← right_distrib, ← right_distrib, ← right_distrib, ← right_distrib, ← right_distrib,
          hsum, OrderedField.one_mul]
    rw [hfac] at hhi
    exact hhi

/-- Exact scaled Bernstein-basis conversion identity for degree-5 monomials (multiplied by `10`
    so every coefficient is a pure integer combination with ZERO divisions!).
    For `β_k = (1/10) * B_k`:
    - `B_0 = 10 d_0`
    - `B_1 = 10 d_0 + 2 d_1`
    - `B_2 = 10 d_0 + 4 d_1 + d_2`
    - `B_3 = 10 d_0 + 6 d_1 + 3 d_2 + d_3`
    - `B_4 = 10 d_0 + 8 d_1 + 6 d_2 + 4 d_3 + 2 d_4`
    - `B_5 = 10 d_0 + 10 d_1 + 10 d_2 + 10 d_3 + 10 d_4 + 10 d_5` -/
theorem bernstein5_monomial_identity (d0 d1 d2 d3 d4 d5 t : K) :
    let s := 1 - t
    let c2 := ofNat K 2
    let c3 := ofNat K 3
    let c4 := ofNat K 4
    let c5 := ofNat K 5
    let c6 := ofNat K 6
    let c8 := ofNat K 8
    let c10 := ofNat K 10
    let B0 := c10 * d0
    let B1 := c10 * d0 + c2 * d1
    let B2 := c10 * d0 + c4 * d1 + d2
    let B3 := c10 * d0 + c6 * d1 + c3 * d2 + d3
    let B4 := c10 * d0 + c8 * d1 + c6 * d2 + c4 * d3 + c2 * d4
    let B5 := c10 * d0 + c10 * d1 + c10 * d2 + c10 * d3 + c10 * d4 + c10 * d5
    kpow s 5 * B0 +
    (c5 * (t * kpow s 4)) * B1 +
    (c10 * (kpow t 2 * kpow s 3)) * B2 +
    (c10 * (kpow t 3 * kpow s 2)) * B3 +
    (c5 * (kpow t 4 * s)) * B4 +
    kpow t 5 * B5 =
    c10 * (d0 + d1 * t + d2 * kpow t 2 + d3 * kpow t 3 + d4 * kpow t 4 + d5 * kpow t 5) := by
  intro s c2 c3 c4 c5 c6 c8 c10 B0 B1 B2 B3 B4 B5
  have hst : t + s = 1 := by rw [OrderedField.add_comm, sub_add_cancel]
  -- Proving the 6 basis monomial identities (t+s)^k = 1:
  have hm0 : kpow s 5 + c5 * (t * kpow s 4) + c10 * (kpow t 2 * kpow s 3) +
             c10 * (kpow t 3 * kpow s 2) + c5 * (kpow t 4 * s) + kpow t 5 = 1 :=
    bernstein5_partition_of_unity t
  have hm1 : kpow s 4 + c4 * (t * kpow s 3) + c6 * (kpow t 2 * kpow s 2) +
             c4 * (kpow t 3 * s) + kpow t 4 = 1 := by
    have h4 : ((t + s) * (t + s)) * ((t + s) * (t + s)) = 1 := by
      rw [hst, OrderedField.one_mul, OrderedField.one_mul]
    have heq : ((t + s) * (t + s)) * ((t + s) * (t + s)) =
        kpow s 4 + c4 * (t * kpow s 3) + c6 * (kpow t 2 * kpow s 2) +
        c4 * (kpow t 3 * s) + kpow t 4 := by
      have hc4 : c4 = 1 + 1 + 1 + 1 := by simp only [c4, ofNat, OrderedField.zero_add]
      have hc6 : c6 = 1 + 1 + 1 + 1 + 1 + 1 := by simp only [c6, ofNat, OrderedField.zero_add]
      rw [hc4, hc6]
      simp only [kpow, OrderedField.one_mul, OrderedField.left_distrib, right_distrib]
      ac_rfl
    rw [← heq, h4]
  have hm2 : kpow s 3 + c3 * (t * kpow s 2) + c3 * (kpow t 2 * s) + kpow t 3 = 1 := by
    have h3 : ((t + s) * (t + s)) * (t + s) = 1 := by
      rw [hst, OrderedField.one_mul, OrderedField.one_mul]
    have heq : ((t + s) * (t + s)) * (t + s) =
        kpow s 3 + c3 * (t * kpow s 2) + c3 * (kpow t 2 * s) + kpow t 3 := by
      have hc3 : c3 = 1 + 1 + 1 := by simp only [c3, ofNat, OrderedField.zero_add]
      rw [hc3]
      simp only [kpow, OrderedField.one_mul, OrderedField.left_distrib, right_distrib]
      ac_rfl
    rw [← heq, h3]
  have hm3 : kpow s 2 + c2 * (t * s) + kpow t 2 = 1 := by
    have h2 : (t + s) * (t + s) = 1 := by rw [hst, OrderedField.one_mul]
    have heq : (t + s) * (t + s) = kpow s 2 + c2 * (t * s) + kpow t 2 := by
      have hc2 : c2 = 1 + 1 := by simp only [c2, ofNat, OrderedField.zero_add]
      rw [hc2]
      simp only [kpow, OrderedField.one_mul, OrderedField.left_distrib, right_distrib]
      ac_rfl
    rw [← heq, h2]
  -- Group terms by d0, d1, d2, d3, d4, d5
  have hgroup :
      kpow s 5 * B0 + (c5 * (t * kpow s 4)) * B1 + (c10 * (kpow t 2 * kpow s 3)) * B2 +
      (c10 * (kpow t 3 * kpow s 2)) * B3 + (c5 * (kpow t 4 * s)) * B4 + kpow t 5 * B5 =
      c10 * d0 * (kpow s 5 + c5 * (t * kpow s 4) + c10 * (kpow t 2 * kpow s 3) +
                  c10 * (kpow t 3 * kpow s 2) + c5 * (kpow t 4 * s) + kpow t 5) +
      c10 * (d1 * t) * (kpow s 4 + c4 * (t * kpow s 3) + c6 * (kpow t 2 * kpow s 2) +
                        c4 * (kpow t 3 * s) + kpow t 4) +
      c10 * (d2 * kpow t 2) * (kpow s 3 + c3 * (t * kpow s 2) + c3 * (kpow t 2 * s) + kpow t 3) +
      c10 * (d3 * kpow t 3) * (kpow s 2 + c2 * (t * s) + kpow t 2) +
      c10 * (d4 * kpow t 4) * (s + t) +
      c10 * (d5 * kpow t 5) := by
    have hc2_5 : c5 * c2 = c10 := by show ofNat K 5 * ofNat K 2 = ofNat K 10; rw [← ofNat_mul]
    have hc4_10 : c10 * c4 = c10 * c4 := rfl
    have hc6_10 : c10 * c6 = c10 * c6 := rfl
    have hc8_5 : c5 * c8 = c10 * c4 := by
      show ofNat K 5 * ofNat K 8 = ofNat K 10 * ofNat K 4; rw [← ofNat_mul, ← ofNat_mul]
    have hc6_5 : c5 * c6 = c10 * c3 := by
      show ofNat K 5 * ofNat K 6 = ofNat K 10 * ofNat K 3; rw [← ofNat_mul, ← ofNat_mul]
    have hc4_5 : c5 * c4 = c10 * c2 := by
      show ofNat K 5 * ofNat K 4 = ofNat K 10 * ofNat K 2; rw [← ofNat_mul, ← ofNat_mul]
    have hc2_5' : c5 * c2 = c10 := hc2_5
    have hmul_c10 : ∀ x y : K, (c5 * x) * (c2 * y) = c10 * (x * y) := fun x y => by
      have : (c5 * x) * (c2 * y) = (c5 * c2) * (x * y) := by ac_rfl
      rw [this, hc2_5']
    have hmul_c40 : ∀ x y : K, (c5 * x) * (c8 * y) = c10 * c4 * (x * y) := fun x y => by
      have : (c5 * x) * (c8 * y) = (c5 * c8) * (x * y) := by ac_rfl
      rw [this, hc8_5]
    have hmul_c30 : ∀ x y : K, (c5 * x) * (c6 * y) = c10 * c3 * (x * y) := fun x y => by
      have : (c5 * x) * (c6 * y) = (c5 * c6) * (x * y) := by ac_rfl
      rw [this, hc6_5]
    have hmul_c20 : ∀ x y : K, (c5 * x) * (c4 * y) = c10 * c2 * (x * y) := fun x y => by
      have : (c5 * x) * (c4 * y) = (c5 * c4) * (x * y) := by ac_rfl
      rw [this, hc4_5]
    simp only [B0, B1, B2, B3, B4, B5, OrderedField.left_distrib]
    rw [hmul_c10 (t * kpow s 4) d1,
        hmul_c40 (kpow t 4 * s) d1,
        hmul_c30 (kpow t 4 * s) d2,
        hmul_c20 (kpow t 4 * s) d3,
        hmul_c10 (kpow t 4 * s) d4]
    simp only [kpow, OrderedField.one_mul]
    ac_rfl
  rw [hgroup, hm0, hm1, hm2, hm3, OrderedField.add_comm s t, hst,
      mul_one, mul_one, mul_one, mul_one, mul_one]
  simp only [OrderedField.left_distrib]

/-- Exact Taylor expansion of an odd quintic `p(l + h*t)` into monomials `d0..d5` in `t`. -/
theorem oddPoly_shift_expansion (p : OddPoly K) (l h t : K) :
    let l2 := l * l; let l3 := l2 * l; let l4 := l2 * l2; let l5 := l4 * l
    let h2 := h * h; let h3 := h2 * h; let h4 := h2 * h2; let h5 := h4 * h
    let c3 := ofNat K 3; let c5 := ofNat K 5; let c10 := ofNat K 10
    let d0 := p.a * l + p.b * l3 + p.c * l5
    let d1 := p.a * h + p.b * (c3 * l2 * h) + p.c * (c5 * l4 * h)
    let d2 := p.b * (c3 * l * h2) + p.c * (c10 * l3 * h2)
    let d3 := p.b * h3 + p.c * (c10 * l2 * h3)
    let d4 := p.c * (c5 * l * h4)
    let d5 := p.c * h5
    p.eval (l + h * t) =
      d0 + d1 * t + d2 * kpow t 2 + d3 * kpow t 3 + d4 * kpow t 4 + d5 * kpow t 5 := by
  intro l2 l3 l4 l5 h2 h3 h4 h5 c3 c5 c10 d0 d1 d2 d3 d4 d5
  have hc3 : c3 = 1 + 1 + 1 := by simp only [c3, ofNat, OrderedField.zero_add]
  have hc5 : c5 = 1 + 1 + 1 + 1 + 1 := by simp only [c5, ofNat, OrderedField.zero_add]
  have hc10 : c10 = 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 := by
    simp only [c10, ofNat, OrderedField.zero_add]
  unfold OddPoly.eval
  dsimp only [d0, d1, d2, d3, d4, d5, l2, l3, l4, l5, h2, h3, h4, h5]
  rw [hc3, hc5, hc10]
  simp only [kpow, OrderedField.one_mul, OrderedField.left_distrib, right_distrib]
  ac_rfl

/-- Exact scaled degree-5 Bernstein coefficients `10 * β_0..β_5` of `p` on `[l, u]`. -/
def scaledBern5 (p : OddPoly K) (l u : K) : K × K × K × K × K × K :=
  let h := u - l
  let l2 := l * l; let l3 := l2 * l; let l4 := l2 * l2; let l5 := l4 * l
  let h2 := h * h; let h3 := h2 * h; let h4 := h2 * h2; let h5 := h4 * h
  let c2 := ofNat K 2; let c3 := ofNat K 3; let c4 := ofNat K 4
  let c5 := ofNat K 5; let c6 := ofNat K 6; let c8 := ofNat K 8; let c10 := ofNat K 10
  let d0 := p.a * l + p.b * l3 + p.c * l5
  let d1 := p.a * h + p.b * (c3 * l2 * h) + p.c * (c5 * l4 * h)
  let d2 := p.b * (c3 * l * h2) + p.c * (c10 * l3 * h2)
  let d3 := p.b * h3 + p.c * (c10 * l2 * h3)
  let d4 := p.c * (c5 * l * h4)
  let d5 := p.c * h5
  (c10 * d0,
   c10 * d0 + c2 * d1,
   c10 * d0 + c4 * d1 + d2,
   c10 * d0 + c6 * d1 + c3 * d2 + d3,
   c10 * d0 + c8 * d1 + c6 * d2 + c4 * d3 + c2 * d4,
   c10 * d0 + c10 * d1 + c10 * d2 + c10 * d3 + c10 * d4 + c10 * d5)

/-- **Universal Continuous-Interval Soundness Theorem for Odd Quintics (ZERO sampling gap!):**
    If the 6 scaled Bernstein coefficients `B_0..B_5 = 10 β_k` of `p` on `[l, u]` all lie in
    `[10 L, 10 U]`, then for EVERY `x ∈ [l, u]` in ANY `OrderedField K`, `L ≤ p(x) ≤ U`! -/
theorem bernstein5_bounds_sound (p : OddPoly K) {l u L U : K} (hlu : l ≤ u)
    (hb : let (B0, B1, B2, B3, B4, B5) := scaledBern5 p l u
          let c10 := ofNat K 10
          c10 * L ≤ B0 ∧ c10 * L ≤ B1 ∧ c10 * L ≤ B2 ∧
          c10 * L ≤ B3 ∧ c10 * L ≤ B4 ∧ c10 * L ≤ B5 ∧
          B0 ≤ c10 * U ∧ B1 ≤ c10 * U ∧ B2 ≤ c10 * U ∧
          B3 ≤ c10 * U ∧ B4 ≤ c10 * U ∧ B5 ≤ c10 * U) :
    ∀ x : K, l ≤ x → x ≤ u → L ≤ p.eval x ∧ p.eval x ≤ U := by
  intro x hlx hxu
  rcases hb with ⟨hl0, hl1, hl2, hl3, hl4, hl5, hu0, hu1, hu2, hu3, hu4, hu5⟩
  have h10pos : (0 : K) < ofNat K 10 := ofNat_pos (by omega)
  by_cases heq : l = u
  · subst heq
    have hxl : x = l := OrderedField.le_antisymm hxu hlx
    subst hxl
    have hB0 : p.a * x + p.b * (x * x * x) + p.c * (x * x * (x * x) * x) = p.eval x := by
      unfold OddPoly.eval; dsimp only; ac_rfl
    rw [hB0] at hl0 hu0
    constructor
    · apply le_of_not_lt; intro hlt
      exact not_le_of_lt (mul_lt_mul_of_pos_left hlt h10pos) hl0
    · apply le_of_not_lt; intro hlt
      exact not_le_of_lt (mul_lt_mul_of_pos_left hlt h10pos) hu0
  · have hlt : l < u := lt_of_not_le (fun hul => heq (OrderedField.le_antisymm hlu hul))
    have hhpos : 0 < u - l := sub_pos.mpr hlt
    let h := u - l
    let t := (x - l) / h
    have ht0 : 0 ≤ t := div_nonneg (sub_nonneg.mpr hlx) hhpos
    have ht1 : t ≤ 1 := by
      have hsub : x - l ≤ h := by
        have := add_le_add_right hxu (-l)
        rwa [← OrderedField.sub_eq_add_neg, ← OrderedField.sub_eq_add_neg] at this
      have := div_le_div_of_nonneg_right hsub hhpos
      rwa [div_self (ne_of_gt hhpos)] at this
    have hx_eq : l + h * t = x := by
      rw [mul_div_cancel _ (ne_of_gt hhpos), OrderedField.add_comm, sub_add_cancel]
    have hch := bernstein5_convex_hull ht0 ht1 hl0 hl1 hl2 hl3 hl4 hl5 hu0 hu1 hu2 hu3 hu4 hu5
    have hid := bernstein5_monomial_identity
      (p.a * l + p.b * (l * l * l) + p.c * (l * l * (l * l) * l))
      (p.a * h + p.b * (ofNat K 3 * (l * l) * h) + p.c * (ofNat K 5 * (l * l * (l * l)) * h))
      (p.b * (ofNat K 3 * l * (h * h)) + p.c * (ofNat K 10 * (l * l * l) * (h * h)))
      (p.b * (h * h * h) + p.c * (ofNat K 10 * (l * l) * (h * h * h)))
      (p.c * (ofNat K 5 * l * (h * h * (h * h))))
      (p.c * (h * h * (h * h) * h))
      t
    have hexp := oddPoly_shift_expansion p l h t
    rw [hx_eq] at hexp
    change ofNat K 10 * L ≤ _ ∧ _ ≤ ofNat K 10 * U at hch
    rw [hid, ← hexp] at hch
    constructor
    · apply le_of_not_lt; intro hlt'
      exact not_le_of_lt (mul_lt_mul_of_pos_left hlt' h10pos) hch.1
    · apply le_of_not_lt; intro hlt'
      exact not_le_of_lt (mul_lt_mul_of_pos_left hlt' h10pos) hch.2

end BernsteinField

/-! ## Section 3: Exact Rational Bernstein Subdivision Checker & Universal Soundness -/

/-- Exact rational scaled Bernstein coefficients `10 * β_0..β_5` of `p` on `[l, u]`. -/
def scaledBern5Q (p : OddPolyQ) (l u : QRat) : QRat × QRat × QRat × QRat × QRat × QRat :=
  let h := u - l
  let l2 := l * l; let l3 := l2 * l; let l4 := l2 * l2; let l5 := l4 * l
  let h2 := h * h; let h3 := h2 * h; let h4 := h2 * h2; let h5 := h4 * h
  let c2 := QRat.ofNat 2; let c3 := QRat.ofNat 3; let c4 := QRat.ofNat 4
  let c5 := QRat.ofNat 5; let c6 := QRat.ofNat 6; let c8 := QRat.ofNat 8; let c10 := QRat.ofNat 10
  let d0 := p.a * l + p.b * l3 + p.c * l5
  let d1 := p.a * h + p.b * (c3 * l2 * h) + p.c * (c5 * l4 * h)
  let d2 := p.b * (c3 * l * h2) + p.c * (c10 * l3 * h2)
  let d3 := p.b * h3 + p.c * (c10 * l2 * h3)
  let d4 := p.c * (c5 * l * h4)
  let d5 := p.c * h5
  (c10 * d0,
   c10 * d0 + c2 * d1,
   c10 * d0 + c4 * d1 + d2,
   c10 * d0 + c6 * d1 + c3 * d2 + d3,
   c10 * d0 + c8 * d1 + c6 * d2 + c4 * d3 + c2 * d4,
   c10 * d0 + c10 * d1 + c10 * d2 + c10 * d3 + c10 * d4 + c10 * d5)

private theorem qrat_ofNat_toField {K : Type u} [OrderedField K] (n : Nat) :
    (QRat.ofNat n).toField K = ofNat K n := by
  exact QRat.toField_ofInt (n : Int)

private theorem scaledBern5Q_toField {K : Type u} [OrderedField K] (p : OddPolyQ) (l u : QRat) :
    let (B0, B1, B2, B3, B4, B5) := scaledBern5Q p l u
    (B0.toField K, B1.toField K, B2.toField K, B3.toField K, B4.toField K, B5.toField K) =
    scaledBern5 (p.toField K) (l.toField K) (u.toField K) := by
  unfold scaledBern5Q scaledBern5 OddPolyQ.toField
  simp only [QRat.toField_add, QRat.toField_sub, QRat.toField_mul, qrat_ofNat_toField]

/-- Exact single-tile boolean checker: verifies `10 L ≤ B_k ≤ 10 U` for all `k ∈ {0..5}`. -/
def checkBern5Tile (p : OddPolyQ) (l u L U : QRat) : Bool :=
  let (B0, B1, B2, B3, B4, B5) := scaledBern5Q p l u
  let L10 := QRat.ofNat 10 * L
  let U10 := QRat.ofNat 10 * U
  QRat.leB l u &&
  QRat.leB L10 B0 && QRat.leB L10 B1 && QRat.leB L10 B2 &&
  QRat.leB L10 B3 && QRat.leB L10 B4 && QRat.leB L10 B5 &&
  QRat.leB B0 U10 && QRat.leB B1 U10 && QRat.leB B2 U10 &&
  QRat.leB B3 U10 && QRat.leB B4 U10 && QRat.leB B5 U10

theorem checkBern5Tile_sound {K : Type u} [OrderedField K] {p : OddPolyQ} {l u L U : QRat}
    (h : checkBern5Tile p l u L U = true) :
    ∀ x : K, l.toField K ≤ x → x ≤ u.toField K →
      L.toField K ≤ (p.toField K).eval x ∧ (p.toField K).eval x ≤ U.toField K := by
  unfold checkBern5Tile at h
  dsimp only at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hlu, hl0⟩, hl1⟩, hl2⟩, hl3⟩, hl4⟩, hl5⟩, hu0⟩, hu1⟩, hu2⟩, hu3⟩, hu4⟩, hu5⟩
  have hsb := scaledBern5Q_toField (K := K) p l u
  dsimp only at hsb
  have h10L : (QRat.ofNat 10 * L).toField K = ofNat K 10 * L.toField K := by
    rw [QRat.toField_mul, qrat_ofNat_toField]
  have h10U : (QRat.ofNat 10 * U).toField K = ofNat K 10 * U.toField K := by
    rw [QRat.toField_mul, qrat_ofNat_toField]
  apply bernstein5_bounds_sound (p.toField K) (QRat.leB_sound hlu)
  rw [← hsb]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [← h10L]; exact QRat.leB_sound hl0
  · rw [← h10L]; exact QRat.leB_sound hl1
  · rw [← h10L]; exact QRat.leB_sound hl2
  · rw [← h10L]; exact QRat.leB_sound hl3
  · rw [← h10L]; exact QRat.leB_sound hl4
  · rw [← h10L]; exact QRat.leB_sound hl5
  · rw [← h10U]; exact QRat.leB_sound hu0
  · rw [← h10U]; exact QRat.leB_sound hu1
  · rw [← h10U]; exact QRat.leB_sound hu2
  · rw [← h10U]; exact QRat.leB_sound hu3
  · rw [← h10U]; exact QRat.leB_sound hu4
  · rw [← h10U]; exact QRat.leB_sound hu5

/-- Exact recursive dyadic-subdivision Bernstein checker (`depth` splits -> `2^depth` tiles!).
    Zero divisions by non-powers-of-2; midpoint `(l + u) / 2` keeps rational denominators tiny! -/
def checkStepEnclosure (p : OddPolyQ) (l u L U : QRat) : Nat → Bool
  | 0 => checkBern5Tile p l u L U
  | depth + 1 =>
    if checkBern5Tile p l u L U then true
    else
      let mid := (l + u) * ⟨1, 2, by omega⟩
      checkStepEnclosure p l mid L U depth && checkStepEnclosure p mid u L U depth

/-- **Universal Soundness Theorem for Adaptive Dyadic-Subdivision Bernstein Enclosure:**
    Bridges `checkStepEnclosure` to EVERY `x ∈ [l, u]` in EVERY `OrderedField K`. -/
theorem checkStepEnclosure_sound {K : Type u} [OrderedField K] {p : OddPolyQ}
    {l u L U : QRat} {depth : Nat} (h : checkStepEnclosure p l u L U depth = true) :
    ∀ x : K, l.toField K ≤ x → x ≤ u.toField K →
      L.toField K ≤ (p.toField K).eval x ∧ (p.toField K).eval x ≤ U.toField K := by
  induction depth generalizing l u with
  | zero => exact checkBern5Tile_sound h
  | succ d ih =>
    unfold checkStepEnclosure at h
    by_cases ht : checkBern5Tile p l u L U = true
    · exact checkBern5Tile_sound ht
    · simp only [ht, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true] at h
      intro x hlx hxu
      let mid := (l + u) * ⟨1, 2, by omega⟩
      cases OrderedField.le_total x (mid.toField K) with
      | inl hle => exact ih h.1 x hlx hle
      | inr hge => exact ih h.2 x hge hxu

/-! ## Section 4: Universal Perturbed Multi-Step Forward-Invariance Semantics -/

/-- Exact inductive reachability under adversarial per-step additive perturbation `|ξ_t| ≤ ρ`:
    `x₀ → p₁(x₀) + ξ₁ → p₂(x₁) + ξ₂ → ... → x_K`. -/
inductive PerturbedReachable (K : Type u) [OrderedField K] :
    List (OddPoly K) → K → K → K → Prop where
  | nil (rho x : K) : PerturbedReachable K [] rho x x
  | cons {p : OddPoly K} {ps : List (OddPoly K)} {rho x0 xK : K}
      (xi : K) (hlo : -rho ≤ xi) (hhi : xi ≤ rho)
      (hrest : PerturbedReachable K ps rho (p.eval x0 + xi) xK) :
      PerturbedReachable K (p :: ps) rho x0 xK

/-- Exact boolean schedule checker: checks that for every step `t`,
    `p_t([l_{t-1}, u_{t-1}]) ⊆ [l_t + ρ, u_t - ρ]` so adding `ξ_t ∈ [-ρ, ρ]` stays in `[l_t, u_t]`. -/
def checkPerturbedSchedule (rho : QRat) (depth : Nat) :
    List OddPolyQ → List (QRat × QRat) → Bool
  | [], [_] => true
  | p :: ps, (l0, u0) :: (l1, u1) :: rest =>
    checkStepEnclosure p l0 u0 (l1 + rho) (u1 - rho) depth &&
    checkPerturbedSchedule rho depth ps ((l1, u1) :: rest)
  | _, _ => false

/-- Last element of a non-empty bound list (or `(0, 0)` fallback). -/
def finalBound : List (QRat × QRat) → QRat × QRat
  | [] => (0, 0)
  | [b] => b
  | _ :: bs => finalBound bs

/-- **Universal Perturbed Forward-Invariance Soundness Theorem:**
    Bridges `checkPerturbedSchedule` to EVERY `OrderedField K`, EVERY initial singular value
    `x₀ ∈ [l₀, u₀]`, and EVERY adversarial perturbation sequence `|ξ_t| ≤ ρ`! -/
theorem checkPerturbedSchedule_sound {K : Type u} [OrderedField K]
    {rho : QRat} {depth : Nat} {sched : List OddPolyQ} {l0 u0 : QRat} {rest : List (QRat × QRat)}
    (hcheck : checkPerturbedSchedule rho depth sched ((l0, u0) :: rest) = true) :
    let (lK, uK) := finalBound ((l0, u0) :: rest)
    ∀ x0 xK : K, l0.toField K ≤ x0 → x0 ≤ u0.toField K →
      PerturbedReachable K (sched.map (OddPolyQ.toField K)) (rho.toField K) x0 xK →
      lK.toField K ≤ xK ∧ xK ≤ uK.toField K := by
  induction sched generalizing l0 u0 rest with
  | nil =>
    cases rest with
    | nil =>
      intro x0 xK hl0 hu0 hreach
      cases hreach
      exact ⟨hl0, hu0⟩
    | cons _ _ =>
      unfold checkPerturbedSchedule at hcheck
      simp at hcheck
  | cons p ps ih =>
    cases rest with
    | nil =>
      unfold checkPerturbedSchedule at hcheck
      simp at hcheck
    | cons b1 rest' =>
      rcases b1 with ⟨l1, u1⟩
      unfold checkPerturbedSchedule at hcheck
      simp only [Bool.and_eq_true] at hcheck
      intro x0 xK hl0 hu0 hreach
      cases hreach with
      | cons xi hxi_lo hxi_hi hrest =>
        have hstep := checkStepEnclosure_sound (K := K) hcheck.1 x0 hl0 hu0
        rw [QRat.toField_add, QRat.toField_sub] at hstep
        have hx1_lo : l1.toField K ≤ (p.toField K).eval x0 + xi := by
          have h1 := add_le_add hstep.1 hxi_lo
          rw [OrderedField.add_assoc, OrderedField.add_neg_cancel, add_zero] at h1
          exact h1
        have hx1_hi : (p.toField K).eval x0 + xi ≤ u1.toField K := by
          have h1 := add_le_add hstep.2 hxi_hi
          rw [sub_add_cancel] at h1
          exact h1
        have hrec := ih hcheck.2 ((p.toField K).eval x0 + xi) xK hx1_lo hx1_hi hrest
        exact hrec

/-! ## Section 5: Universal Monotone Ray-Blowup Engine (`∀ x ≥ r, P_K(x) ≥ M`) -/

/-- Exact evaluation of a composed schedule `P_K = p_K ∘ ⋯ ∘ p_1` with zero perturbation. -/
def evalSchedule {K : Type u} [OrderedField K] : List (OddPoly K) → K → K
  | [], x => x
  | p :: ps, x => evalSchedule ps (p.eval x)

/-- Exact Taylor coefficients of `p(r + t)` for `t ≥ 0`:
    if `d1, d2, d3, d4, d5 ≥ 0` and `p(r) ≥ next_r`, then `∀ x ≥ r, p(x) ≥ next_r`! -/
theorem oddPoly_ray_lower_sound {K : Type u} [OrderedField K] (p : OddPoly K) {r next_r : K}
    (h0 : next_r ≤ p.eval r)
    (h1 : 0 ≤ p.a + p.b * (ofNat K 3 * (r * r)) + p.c * (ofNat K 5 * (r * r * (r * r))))
    (h2 : 0 ≤ p.b * (ofNat K 3 * r) + p.c * (ofNat K 10 * (r * r * r)))
    (h3 : 0 ≤ p.b + p.c * (ofNat K 10 * (r * r)))
    (h4 : 0 ≤ p.c * (ofNat K 5 * r))
    (h5 : 0 ≤ p.c) :
    ∀ x : K, r ≤ x → next_r ≤ p.eval x := by
  intro x hrx
  let t := x - r
  have ht0 : 0 ≤ t := sub_nonneg.mpr hrx
  have hx : r + 1 * t = x := by rw [OrderedField.one_mul, OrderedField.add_comm, sub_add_cancel]
  have hexp := oddPoly_shift_expansion p r 1 t
  rw [hx] at hexp
  have hterm0 : p.a * r + p.b * (r * r * r) + p.c * (r * r * (r * r) * r) = p.eval r := by
    unfold OddPoly.eval; dsimp only; ac_rfl
  have hd1 : p.a * 1 + p.b * (ofNat K 3 * (r * r) * 1) + p.c * (ofNat K 5 * (r * r * (r * r)) * 1) =
             p.a + p.b * (ofNat K 3 * (r * r)) + p.c * (ofNat K 5 * (r * r * (r * r))) := by
    simp only [mul_one]
  have hd2 : p.b * (ofNat K 3 * r * (1 * 1)) + p.c * (ofNat K 10 * (r * r * r) * (1 * 1)) =
             p.b * (ofNat K 3 * r) + p.c * (ofNat K 10 * (r * r * r)) := by
    simp only [mul_one]
  have hd3 : p.b * (1 * 1 * 1) + p.c * (ofNat K 10 * (r * r) * (1 * 1 * 1)) =
             p.b + p.c * (ofNat K 10 * (r * r)) := by
    simp only [mul_one]
  have hd4 : p.c * (ofNat K 5 * r * (1 * 1 * (1 * 1))) = p.c * (ofNat K 5 * r) := by
    simp only [mul_one]
  have hd5 : p.c * (1 * 1 * (1 * 1) * 1) = p.c := by simp only [mul_one]
  rw [hexp, hterm0, hd1, hd2, hd3, hd4, hd5]
  have hn1 := OrderedField.mul_nonneg h1 ht0
  have hn2 := OrderedField.mul_nonneg h2 (kpow_nonneg ht0 2)
  have hn3 := OrderedField.mul_nonneg h3 (kpow_nonneg ht0 3)
  have hn4 := OrderedField.mul_nonneg h4 (kpow_nonneg ht0 4)
  have hn5 := OrderedField.mul_nonneg h5 (kpow_nonneg ht0 5)
  have hsum_nn := add_nonneg (add_nonneg (add_nonneg (add_nonneg hn1 hn2) hn3) hn4) hn5
  have hle : p.eval r + 0 ≤ p.eval r +
      ((p.a + p.b * (ofNat K 3 * (r * r)) + p.c * (ofNat K 5 * (r * r * (r * r)))) * t +
       (p.b * (ofNat K 3 * r) + p.c * (ofNat K 10 * (r * r * r))) * kpow t 2 +
       (p.b + p.c * (ofNat K 10 * (r * r))) * kpow t 3 +
       p.c * (ofNat K 5 * r) * kpow t 4 + p.c * kpow t 5) :=
    OrderedField.add_le_add_left hsum_nn (p.eval r)
  rw [add_zero] at hle
  have hre : p.eval r +
      ((p.a + p.b * (ofNat K 3 * (r * r)) + p.c * (ofNat K 5 * (r * r * (r * r)))) * t +
       (p.b * (ofNat K 3 * r) + p.c * (ofNat K 10 * (r * r * r))) * kpow t 2 +
       (p.b + p.c * (ofNat K 10 * (r * r))) * kpow t 3 +
       p.c * (ofNat K 5 * r) * kpow t 4 + p.c * kpow t 5) =
      p.eval r +
      (p.a + p.b * (ofNat K 3 * (r * r)) + p.c * (ofNat K 5 * (r * r * (r * r)))) * t +
      (p.b * (ofNat K 3 * r) + p.c * (ofNat K 10 * (r * r * r))) * kpow t 2 +
      (p.b + p.c * (ofNat K 10 * (r * r))) * kpow t 3 +
      p.c * (ofNat K 5 * r) * kpow t 4 + p.c * kpow t 5 := by ac_rfl
  rw [hre] at hle
  exact OrderedField.le_trans h0 hle

/-- Rational checker for a monotone lower-bound ray step `∀ x ≥ r, p(x) ≥ next_r`. -/
def checkRayStep (p : OddPolyQ) (r next_r : QRat) : Bool :=
  let r2 := r * r; let r3 := r2 * r; let r4 := r2 * r2
  let c3 := QRat.ofNat 3; let c5 := QRat.ofNat 5; let c10 := QRat.ofNat 10
  QRat.leB next_r (p.evalQ r) &&
  QRat.leB 0 (p.a + p.b * (c3 * r2) + p.c * (c5 * r4)) &&
  QRat.leB 0 (p.b * (c3 * r) + p.c * (c10 * r3)) &&
  QRat.leB 0 (p.b + p.c * (c10 * r2)) &&
  QRat.leB 0 (p.c * (c5 * r)) &&
  QRat.leB 0 p.c

theorem checkRayStep_sound {K : Type u} [OrderedField K] {p : OddPolyQ} {r next_r : QRat}
    (h : checkRayStep p r next_r = true) :
    ∀ x : K, r.toField K ≤ x → next_r.toField K ≤ (p.toField K).eval x := by
  unfold checkRayStep at h
  dsimp only at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩
  apply oddPoly_ray_lower_sound (p.toField K)
  · have := QRat.leB_sound (K := K) h0; rwa [OddPolyQ.evalQ_toField] at this
  · have := QRat.leB_sound (K := K) h1
    simpa only [QRat.toField_zero, QRat.toField_add, QRat.toField_mul, qrat_ofNat_toField,
      OddPolyQ.toField] using this
  · have := QRat.leB_sound (K := K) h2
    simpa only [QRat.toField_zero, QRat.toField_add, QRat.toField_mul, qrat_ofNat_toField,
      OddPolyQ.toField] using this
  · have := QRat.leB_sound (K := K) h3
    simpa only [QRat.toField_zero, QRat.toField_add, QRat.toField_mul, qrat_ofNat_toField,
      OddPolyQ.toField] using this
  · have := QRat.leB_sound (K := K) h4
    simpa only [QRat.toField_zero, QRat.toField_mul, qrat_ofNat_toField,
      OddPolyQ.toField] using this
  · have := QRat.leB_sound (K := K) h5
    simpa only [QRat.toField_zero, OddPolyQ.toField] using this

/-- Rational checker for a multi-step ray blowup chain `r_0 → r_1 → ... → r_K`. -/
def checkRayBlowup : List OddPolyQ → List QRat → Bool
  | [], [_] => true
  | p :: ps, r0 :: r1 :: rest => checkRayStep p r0 r1 && checkRayBlowup ps (r1 :: rest)
  | _, _ => false

def lastRat : List QRat → QRat
  | [] => 0
  | [r] => r
  | _ :: rs => lastRat rs

/-- **Universal Multi-Step Ray-Blowup Soundness Theorem:**
    Proves that EVERY `x ≥ r₀` in EVERY `OrderedField K` explodes past `lastRat`! -/
theorem checkRayBlowup_sound {K : Type u} [OrderedField K]
    {sched : List OddPolyQ} {r0 : QRat} {rest : List QRat}
    (h : checkRayBlowup sched (r0 :: rest) = true) :
    ∀ x : K, r0.toField K ≤ x →
      (lastRat (r0 :: rest)).toField K ≤ evalSchedule (sched.map (OddPolyQ.toField K)) x := by
  induction sched generalizing r0 rest with
  | nil =>
    cases rest with
    | nil => intro x hrx; exact hrx
    | cons _ _ => unfold checkRayBlowup at h; simp at h
  | cons p ps ih =>
    cases rest with
    | nil => unfold checkRayBlowup at h; simp at h
    | cons r1 rs =>
      unfold checkRayBlowup at h
      simp only [Bool.and_eq_true] at h
      intro x hrx
      have hx1 := checkRayStep_sound (K := K) h.1 x hrx
      exact ih h.2 ((p.toField K).eval x) hx1

end MuonCert
