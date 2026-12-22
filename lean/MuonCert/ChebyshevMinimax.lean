import MuonCert.OddPolyBernstein

/-!
# Universal Odd-Cubic Global Minimax Optimality & Odd-Quintic Chebyshev Lower Bounds

100% pure-kernel Lean 4.37.0 (zero Mathlib, zero analysis, zero IVT, zero `sorry`).
Provides:
1. **Exact Global Minimax Optimality of Odd Cubics (`cans_cubic_global_minimax_exact`):**
   For ANY `0 < a < b` and ANY `e > 0` with `3 e^2 = a^2 + a*b + b^2` in ANY `OrderedField K`:
   - Exact algebraic discriminant factorization (`cans_cubic_disc_identity`),
   - Exact continuous enclosure `∀ x ∈ [a, b], 1 - δ ≤ p*(x) ≤ 1 + δ`,
   - Universal global minimax optimality: for EVERY odd cubic `q(x) = c_1 x + c_3 x^3` over `K`,
     if `∀ x ∈ [a, b], 1 - M ≤ q(x) ≤ 1 + M`, then `δ ≤ M`!
2. **Universal Odd-Quintic Chebyshev–Vandermonde Lower Bound (`quintic_chebyshev_lower_bound`,
   `checkQuinticChebyshevLB_sound`):**
   Universal lower bound over EVERY odd quintic `q` in ANY `OrderedField K`, plus concrete
   certified universal lower bounds `quintic_minimax_lb_1e2` (`≥ 0.91739`) and
   `quintic_minimax_lb_1e3` (`≥ 0.99135`).
3. **Additive-Noise Sign-Flip Impossibility Barrier (`additive_noise_sign_flip_barrier`).**
-/

namespace MuonCert

section AlgHelpers

variable {K : Type u} [OrderedField K]

private theorem sub_eq_sub_of_add_eq {a b c d : K} (h : a + d = c + b) : a - b = c - d := by
  apply add_right_cancel (c := b + d)
  have hL : (a - b) + (b + d) = a + d := by
    rw [OrderedField.sub_eq_add_neg]
    have hre : a + -b + (b + d) = a + d + (-b + b) := by ac_rfl
    rw [hre, neg_add_cancel, add_zero]
  have hR : (c - d) + (b + d) = c + b := by
    rw [OrderedField.sub_eq_add_neg]
    have hre : c + -d + (b + d) = c + b + (-d + d) := by ac_rfl
    rw [hre, neg_add_cancel, add_zero]
  rw [hL, hR, h]

private theorem eq_sub_of_add_eq {a b c : K} (h : a + c = b) : a = b - c := by
  have h1 := sub_eq_sub_of_add_eq (a := a) (b := 0) (c := b) (d := c) (by rw [add_zero]; exact h)
  rwa [sub_zero] at h1

private theorem sub_eq_zero_of_eq {a b : K} (h : a = b) : a - b = 0 := by rw [h, sub_self]

private theorem neg_sub_eq (a b : K) : -(a - b) = b - a := by
  apply neg_eq_of_add_eq_zero
  rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg]
  have hre : a + -b + (b + -a) = (a + -a) + (-b + b) := by ac_rfl
  rw [hre, OrderedField.add_neg_cancel, neg_add_cancel, add_zero]

private theorem sub_lt_sub_right {a b : K} (h : a < b) (c : K) : a - c < b - c := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg]
  exact add_lt_add_right h (-c)

private theorem sub_lt_sub_left {a b : K} (h : a < b) (c : K) : c - b < c - a := by
  have hpos : 0 < b - a := sub_pos.mpr h
  have hdiff : (c - a) - (c - b) = b - a := by
    rw [OrderedField.sub_eq_add_neg, neg_sub_eq, OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg]
    have hre : c + -a + (b + -c) = b + -a + (c + -c) := by ac_rfl
    rw [hre, OrderedField.add_neg_cancel, add_zero, ← OrderedField.sub_eq_add_neg]
  exact sub_pos.mp (hdiff ▸ hpos)

end AlgHelpers

section CubicGlobalMinimax

variable {K : Type u} [OrderedField K]

/-- Pure-algebraic discriminant factorization proving `2 e^3 > a b (a + b)` whenever `0 < a < b`
    and `3 e^2 = a^2 + a*b + b^2`. Proved cleanly with zero negation cancellations! -/
theorem cans_cubic_disc_identity (a b : K) :
    let q := a * a + a * b + b * b
    let s := a + b
    let p := a * b
    ofNat K 4 * (q * q * q) - ofNat K 27 * (p * p * (s * s)) =
    (a - b) * (a - b) * ((ofNat K 2 * (s * s) + p) * (ofNat K 2 * (s * s) + p)) := by
  intro q s p
  let S := s * s
  let W := ofNat K 2 * S + p
  have hq : q + p = S := by
    show a * a + a * b + b * b + a * b = (a + b) * (a + b)
    simp only [OrderedField.left_distrib, right_distrib]; ac_rfl
  have hab2 : (a - b) * (a - b) + ofNat K 4 * p = S := by
    have h4 : ofNat K 4 = 1 + 1 + 1 + 1 := by simp only [ofNat, OrderedField.zero_add]
    have hdiff : (a - b) * (a - b) = (a * a + b * b) - ofNat K 2 * p := by
      apply eq_sub_of_add_eq
      have h2 : ofNat K 2 = 1 + 1 := by simp only [ofNat, OrderedField.zero_add]
      have hsq : (a - b) * (a - b) + ofNat K 2 * (a * b) = a * a + b * b := by
        rw [h2, OrderedField.sub_eq_add_neg, OrderedField.left_distrib, right_distrib, right_distrib,
            mul_neg, neg_mul, neg_mul_neg, right_distrib, OrderedField.one_mul]
        have hba : b * a = a * b := OrderedField.mul_comm b a
        rw [hba]
        have hre : a * a + -(a * b) + (-(a * b) + b * b) + (a * b + a * b) =
                   a * a + b * b + ((-(a * b) + a * b) + (-(a * b) + a * b)) := by ac_rfl
        rw [hre, neg_add_cancel, add_zero, add_zero]
      exact hsq
    rw [hdiff]
    have hadd : (a * a + b * b - ofNat K 2 * p) + ofNat K 4 * p = a * a + b * b + ofNat K 2 * p := by
      have h42 : ofNat K 4 = ofNat K 2 + ofNat K 2 := by rw [← ofNat_add]
      rw [h42, right_distrib, ← OrderedField.add_assoc, sub_add_cancel]
    rw [hadd]
    have h2 : ofNat K 2 = 1 + 1 := by simp only [ofNat, OrderedField.zero_add]
    rw [h2]; show a * a + b * b + (1 + 1) * (a * b) = (a + b) * (a + b)
    simp only [OrderedField.left_distrib, right_distrib, OrderedField.one_mul]; ac_rfl
  -- Reduce to pure positive identity: 4 q^3 + 4 p W^2 = S W^2 + 27 p^2 S, substituting S = q + p!
  have hpos_id : ofNat K 4 * (q * q * q) + ofNat K 4 * p * (W * W) =
                 S * (W * W) + ofNat K 27 * (p * p * S) := by
    have hW : W = ofNat K 2 * q + ofNat K 3 * p := by
      show ofNat K 2 * S + p = ofNat K 2 * q + ofNat K 3 * p
      rw [← hq, OrderedField.left_distrib, OrderedField.add_assoc]
      have h21 : ofNat K 2 * p + p = ofNat K 3 * p := by
        have h3 : ofNat K 3 = ofNat K 2 + 1 := rfl
        rw [h3, right_distrib, OrderedField.one_mul]
      rw [h21]
    rw [hW, ← hq]
    have h2 : ofNat K 2 = 1 + 1 := by simp only [ofNat, OrderedField.zero_add]
    have h3 : ofNat K 3 = 1 + 1 + 1 := by simp only [ofNat, OrderedField.zero_add]
    have h4 : ofNat K 4 = 1 + 1 + 1 + 1 := by simp only [ofNat, OrderedField.zero_add]
    have h27 : ofNat K 27 = ofNat K 9 * ofNat K 3 := by rw [← ofNat_mul]
    have h9 : ofNat K 9 = ofNat K 3 * ofNat K 3 := by rw [← ofNat_mul]
    -- Expand cleanly by grouping powers of (q, p):
    -- LHS = 4 q^3 + 4 p (4 q^2 + 12 q p + 9 p^2) = 4 q^3 + 16 q^2 p + 48 q p^2 + 36 p^3
    -- RHS = (q + p)(4 q^2 + 12 q p + 9 p^2) + 27 p^2 (q + p)
    --     = 4 q^3 + 16 q^2 p + (9 + 12 + 27) q p^2 + (9 + 27) p^3 = 4 q^3 + 16 q^2 p + 48 q p^2 + 36 p^3!
    have hW2 : (ofNat K 2 * q + ofNat K 3 * p) * (ofNat K 2 * q + ofNat K 3 * p) =
               ofNat K 4 * (q * q) + ofNat K 12 * (q * p) + ofNat K 9 * (p * p) := by
      have h4_22 : ofNat K 4 = ofNat K 2 * ofNat K 2 := by rw [← ofNat_mul]
      have h12_23 : ofNat K 12 = ofNat K 2 * ofNat K 3 + ofNat K 3 * ofNat K 2 := by
        rw [← ofNat_mul, ← ofNat_mul, ← ofNat_add]
      rw [h4_22, h12_23, h9]
      have hL1 : (ofNat K 2 * q + ofNat K 3 * p) * (ofNat K 2 * q + ofNat K 3 * p) =
                 ofNat K 2 * q * (ofNat K 2 * q) + ofNat K 2 * q * (ofNat K 3 * p) +
                 (ofNat K 3 * p * (ofNat K 2 * q) + ofNat K 3 * p * (ofNat K 3 * p)) := by
        rw [OrderedField.left_distrib, right_distrib, right_distrib]; ac_rfl
      have hR1 : ofNat K 2 * ofNat K 2 * (q * q) + (ofNat K 2 * ofNat K 3 + ofNat K 3 * ofNat K 2) * (q * p) +
                 ofNat K 3 * ofNat K 3 * (p * p) =
                 ofNat K 2 * ofNat K 2 * (q * q) + (ofNat K 2 * ofNat K 3 * (q * p) + ofNat K 3 * ofNat K 2 * (q * p)) +
                 ofNat K 3 * ofNat K 3 * (p * p) := by
        rw [right_distrib (ofNat K 2 * ofNat K 3) (ofNat K 3 * ofNat K 2) (q * p)]
      rw [hL1, hR1]; ac_rfl
    rw [hW2]
    have hL : ofNat K 4 * (q * q * q) + ofNat K 4 * p * (ofNat K 4 * (q * q) + ofNat K 12 * (q * p) + ofNat K 9 * (p * p)) =
              ofNat K 4 * (q * q * q) + ofNat K 16 * (q * q * p) + ofNat K 48 * (q * p * p) + ofNat K 36 * (p * p * p) := by
      have c16 : ofNat K 4 * ofNat K 4 = ofNat K 16 := (ofNat_mul 4 4).symm
      have c48 : ofNat K 4 * ofNat K 12 = ofNat K 48 := (ofNat_mul 4 12).symm
      have c36 : ofNat K 4 * ofNat K 9 = ofNat K 36 := (ofNat_mul 4 9).symm
      simp only [OrderedField.left_distrib]
      have t1 : ofNat K 4 * p * (ofNat K 4 * (q * q)) = (ofNat K 4 * ofNat K 4) * (q * q * p) := by ac_rfl
      have t2 : ofNat K 4 * p * (ofNat K 12 * (q * p)) = (ofNat K 4 * ofNat K 12) * (q * p * p) := by ac_rfl
      have t3 : ofNat K 4 * p * (ofNat K 9 * (p * p)) = (ofNat K 4 * ofNat K 9) * (p * p * p) := by ac_rfl
      rw [t1, t2, t3, c16, c48, c36]; ac_rfl
    have hR : (q + p) * (ofNat K 4 * (q * q) + ofNat K 12 * (q * p) + ofNat K 9 * (p * p)) +
              ofNat K 27 * (p * p * (q + p)) =
              ofNat K 4 * (q * q * q) + ofNat K 16 * (q * q * p) + ofNat K 48 * (q * p * p) + ofNat K 36 * (p * p * p) := by
      have c16 : ofNat K 12 + ofNat K 4 = ofNat K 16 := (ofNat_add 12 4).symm
      have c48 : ofNat K 9 + ofNat K 12 + ofNat K 27 = ofNat K 48 := by rw [← ofNat_add, ← ofNat_add]
      have c36 : ofNat K 9 + ofNat K 27 = ofNat K 36 := (ofNat_add 9 27).symm
      rw [← c16, ← c48, ← c36]
      simp only [OrderedField.left_distrib, right_distrib]; ac_rfl
    rw [hL, hR]
  -- Now derive the exact target from hpos_id and hab2!
  have htarget : ofNat K 4 * (q * q * q) = (a - b) * (a - b) * (W * W) + ofNat K 27 * (p * p * S) := by
    apply add_right_cancel (c := ofNat K 4 * p * (W * W))
    rw [hpos_id]
    have hfac : (a - b) * (a - b) * (W * W) + ofNat K 27 * (p * p * S) + ofNat K 4 * p * (W * W) =
                ((a - b) * (a - b) + ofNat K 4 * p) * (W * W) + ofNat K 27 * (p * p * S) := by
      rw [right_distrib ((a - b) * (a - b)) (ofNat K 4 * p) (W * W)]; ac_rfl
    rw [hfac, hab2]
  rw [htarget, add_sub_cancel]

/-- **Universal Global Minimax Optimality Theorem for Odd Cubics (CANS / Chebyshev-3):**
    For ANY `0 < a < b` and ANY `e > 0` satisfying `3 e^2 = a^2 + a*b + b^2` in ANY
    `OrderedField K`:
    1. `0 < δ < 1` and `a < e < b`.
    2. Continuous minimax enclosure: `∀ x ∈ [a, b], 1 - δ ≤ p*(x) ≤ 1 + δ`.
    3. **Global Minimax Optimality:** For EVERY odd cubic `q(x) = c1 x + c3 x^3` over `K`
       and EVERY `M : K`, if `∀ x ∈ [a, b], 1 - M ≤ q(x) ≤ 1 + M`, then **`δ ≤ M`**! -/
theorem cans_cubic_global_minimax_exact {a b e : K}
    (ha : 0 < a) (hab : a < b) (he : 0 < e)
    (he2 : ofNat K 3 * (e * e) = a * a + a * b + b * b) :
    let e3 := e * e * e
    let ab_s := a * b * (a + b)
    let denom := ofNat K 2 * e3 + ab_s
    let alpha := ofNat K 6 * (e * e) / denom
    let beta := -(alpha / (ofNat K 3 * (e * e)))
    let delta := (ofNat K 2 * e3 - ab_s) / denom
    let pstar : K → K := fun x => alpha * x + beta * (x * x * x)
    (0 < delta ∧ delta < 1 ∧ a < e ∧ e < b) ∧
    (∀ x : K, a ≤ x → x ≤ b → 1 - delta ≤ pstar x ∧ pstar x ≤ 1 + delta) ∧
    (∀ c1 c3 M : K,
      (∀ x : K, a ≤ x → x ≤ b → 1 - M ≤ c1 * x + c3 * (x * x * x) ∧ c1 * x + c3 * (x * x * x) ≤ 1 + M) →
      delta ≤ M) := by
  intro e3 ab_s denom alpha beta delta pstar
  have hb : 0 < b := lt_trans ha hab
  have hab_s_pos : 0 < ab_s := OrderedField.mul_pos (OrderedField.mul_pos ha hb) (add_pos ha hb)
  have he2_pos : 0 < e * e := OrderedField.mul_pos he he
  have he3_pos : 0 < e3 := OrderedField.mul_pos he2_pos he
  have h2pos : (0 : K) < ofNat K 2 := ofNat_pos (by omega)
  have h3pos : (0 : K) < ofNat K 3 := ofNat_pos (by omega)
  have h6pos : (0 : K) < ofNat K 6 := ofNat_pos (by omega)
  have h3e2_pos : 0 < ofNat K 3 * (e * e) := OrderedField.mul_pos h3pos he2_pos
  have hdenom_pos : 0 < denom := add_pos (OrderedField.mul_pos h2pos he3_pos) hab_s_pos
  have hdenom_ne : denom ≠ 0 := ne_of_gt hdenom_pos
  have h3e2_ne : ofNat K 3 * (e * e) ≠ 0 := ne_of_gt h3e2_pos
  -- Step 1: a < e < b
  have hae : a < e := by
    apply lt_of_not_le; intro hea
    have hle1 : e * e ≤ a * a :=
      OrderedField.le_trans (mul_le_mul_of_nonneg_left hea (le_of_lt he))
                            (mul_le_mul_of_nonneg_right hea (le_of_lt ha))
    have hlt1 : a * a < a * b := mul_lt_mul_of_pos_left hab ha
    have hlt2 : a * a < b * b := lt_trans hlt1 (mul_lt_mul_of_pos_right hab hb)
    have h3a : ofNat K 3 * (a * a) < a * a + a * b + b * b := by
      have h3def : ofNat K 3 * (a * a) = a * a + a * a + a * a := by
        show (0 + 1 + 1 + 1) * (a * a) = _; simp only [OrderedField.zero_add, right_distrib, OrderedField.one_mul]
      rw [h3def]
      exact lt_trans (add_lt_add_right (add_lt_add_left hlt1 (a * a)) (a * a))
                     (add_lt_add_left hlt2 (a * a + a * b))
    have h3e := mul_le_mul_of_nonneg_left hle1 (le_of_lt h3pos)
    rw [he2] at h3e
    exact not_le_of_lt h3a h3e
  have heb : e < b := by
    apply lt_of_not_le; intro hbe
    have hle1 : b * b ≤ e * e :=
      OrderedField.le_trans (mul_le_mul_of_nonneg_left hbe (le_of_lt hb))
                            (mul_le_mul_of_nonneg_right hbe (le_of_lt he))
    have hlt1 : a * b < b * b := mul_lt_mul_of_pos_right hab hb
    have hlt2 : a * a < b * b := lt_trans (mul_lt_mul_of_pos_left hab ha) hlt1
    have h3b : a * a + a * b + b * b < ofNat K 3 * (b * b) := by
      have h3def : ofNat K 3 * (b * b) = b * b + b * b + b * b := by
        show (0 + 1 + 1 + 1) * (b * b) = _; simp only [OrderedField.zero_add, right_distrib, OrderedField.one_mul]
      rw [h3def]
      exact lt_trans (add_lt_add_right (add_lt_add_right hlt2 (a * b)) (b * b))
                     (add_lt_add_right (add_lt_add_left hlt1 (b * b)) (b * b))
    have h3e := mul_le_mul_of_nonneg_left hle1 (le_of_lt h3pos)
    rw [he2] at h3e
    exact not_le_of_lt h3b h3e
  -- Step 2: 2 e^3 > a b (a + b) via cans_cubic_disc_identity
  have h2e3_gt : ab_s < ofNat K 2 * e3 := by
    have hdisc := cans_cubic_disc_identity a b
    dsimp only at hdisc
    have h27 : ofNat K 27 * ((ofNat K 2 * e3) * (ofNat K 2 * e3) - ab_s * ab_s) =
               ofNat K 4 * ((a * a + a * b + b * b) * (a * a + a * b + b * b) * (a * a + a * b + b * b)) -
               ofNat K 27 * (a * b * (a * b) * ((a + b) * (a + b))) := by
      rw [← he2]
      have hc27 : ofNat K 27 = ofNat K 3 * ofNat K 3 * ofNat K 3 := by rw [← ofNat_mul, ← ofNat_mul]
      have hc4 : ofNat K 4 = ofNat K 2 * ofNat K 2 := by rw [← ofNat_mul]
      rw [left_distrib_sub, hc4, hc27]
      have h1 : (ofNat K 3 * ofNat K 3 * ofNat K 3) * (ofNat K 2 * e3 * (ofNat K 2 * e3)) =
                (ofNat K 2 * ofNat K 2) * (ofNat K 3 * (e * e) * (ofNat K 3 * (e * e)) * (ofNat K 3 * (e * e))) := by
        show (ofNat K 3 * ofNat K 3 * ofNat K 3) * (ofNat K 2 * (e * e * e) * (ofNat K 2 * (e * e * e))) = _; ac_rfl
      have h2 : ab_s * ab_s = a * b * (a * b) * ((a + b) * (a + b)) := by
        show (a * b * (a + b)) * (a * b * (a + b)) = _; ac_rfl
      rw [h1, h2]
    have hdiff_pos : 0 < (a - b) * (a - b) * ((ofNat K 2 * ((a + b) * (a + b)) + a * b) *
                                               (ofNat K 2 * ((a + b) * (a + b)) + a * b)) := by
      have hne : a - b ≠ 0 := fun h => by
        have h1 := sub_pos.mpr hab
        have h2 : b - a = -(a - b) := (neg_sub_eq a b).symm
        rw [h2, h, neg_zero] at h1; exact lt_irrefl 0 h1
      have hpos2 : 0 < ofNat K 2 * ((a + b) * (a + b)) + a * b :=
        add_pos (OrderedField.mul_pos h2pos (OrderedField.mul_pos (add_pos ha hb) (add_pos ha hb)))
                (OrderedField.mul_pos ha hb)
      exact OrderedField.mul_pos (sq_pos_of_ne_zero hne) (OrderedField.mul_pos hpos2 hpos2)
    rw [← hdisc, ← h27] at hdiff_pos
    have h27pos : (0 : K) < ofNat K 27 := ofNat_pos (by omega)
    have hsq_pos : 0 < (ofNat K 2 * e3) * (ofNat K 2 * e3) - ab_s * ab_s := by
      apply lt_of_not_le; intro hle
      have := mul_le_mul_of_nonneg_left hle (le_of_lt h27pos)
      rw [mul_zero] at this; exact not_le_of_lt hdiff_pos this
    have hfac : (ofNat K 2 * e3 - ab_s) * (ofNat K 2 * e3 + ab_s) =
                (ofNat K 2 * e3) * (ofNat K 2 * e3) - ab_s * ab_s := by
      apply eq_sub_of_add_eq
      rw [right_distrib_sub, OrderedField.left_distrib, OrderedField.left_distrib]
      have hba : ab_s * (ofNat K 2 * e3) = (ofNat K 2 * e3) * ab_s := OrderedField.mul_comm _ _
      rw [hba, OrderedField.sub_eq_add_neg, neg_add]
      have hre :
          ofNat K 2 * e3 * (ofNat K 2 * e3) + ofNat K 2 * e3 * ab_s +
          (-(ofNat K 2 * e3 * ab_s) + -(ab_s * ab_s)) + ab_s * ab_s =
          ofNat K 2 * e3 * (ofNat K 2 * e3) +
          ((ofNat K 2 * e3 * ab_s + -(ofNat K 2 * e3 * ab_s)) + (-(ab_s * ab_s) + ab_s * ab_s)) := by ac_rfl
      rw [hre, OrderedField.add_neg_cancel, neg_add_cancel, add_zero, add_zero]
    rw [← hfac] at hsq_pos
    apply sub_pos.mp; apply lt_of_not_le; intro hle
    have := mul_le_mul_of_nonneg_right hle (le_of_lt hdenom_pos)
    rw [zero_mul] at this; exact not_le_of_lt hsq_pos this
  -- Step 3: 0 < δ < 1
  have hdelta_pos : 0 < delta := div_pos (sub_pos.mpr h2e3_gt) hdenom_pos
  have hdelta_lt1 : delta < 1 := by
    have hnum_lt : ofNat K 2 * e3 - ab_s < denom := by
      have h2ab : 0 < ab_s + ab_s := add_pos hab_s_pos hab_s_pos
      have hdiff : denom - (ofNat K 2 * e3 - ab_s) = ab_s + ab_s := by
        symm; apply eq_sub_of_add_eq
        show ab_s + ab_s + (ofNat K 2 * e3 - ab_s) = ofNat K 2 * e3 + ab_s
        rw [OrderedField.sub_eq_add_neg]
        have hre : ab_s + ab_s + (ofNat K 2 * e3 + -ab_s) =
                   ofNat K 2 * e3 + ab_s + (ab_s + -ab_s) := by ac_rfl
        rw [hre, OrderedField.add_neg_cancel, add_zero]
      exact sub_pos.mp (hdiff ▸ h2ab)
    have hpos_div : 0 < (denom - (ofNat K 2 * e3 - ab_s)) / denom := div_pos (sub_pos.mpr hnum_lt) hdenom_pos
    have heq : (denom - (ofNat K 2 * e3 - ab_s)) / denom = 1 - delta := by
      rw [← div_sub_div_same _ _ hdenom_ne, div_self hdenom_ne]
    rw [heq] at hpos_div
    exact sub_pos.mp hpos_div
  -- Step 4: Exact equioscillation factorizations
  have hscale_eq : alpha / (ofNat K 3 * (e * e)) = ofNat K 2 / denom := by
    apply mul_right_cancel h3e2_ne; rw [div_mul_cancel _ h3e2_ne]
    apply mul_right_cancel hdenom_ne
    have hL : alpha * denom = ofNat K 6 * (e * e) := div_mul_cancel _ hdenom_ne
    have hR : ofNat K 2 / denom * (ofNat K 3 * (e * e)) * denom = ofNat K 6 * (e * e) := by
      have hre : ofNat K 2 / denom * (ofNat K 3 * (e * e)) * denom =
                 (ofNat K 2 / denom * denom) * (ofNat K 3 * (e * e)) := by ac_rfl
      rw [hre, div_mul_cancel _ hdenom_ne, ← OrderedField.mul_assoc, ← ofNat_mul]
    rw [hL, hR]
  have h1mdelta : 1 - delta = ofNat K 2 / denom * ab_s := by
    apply mul_right_cancel hdenom_ne
    rw [right_distrib_sub, OrderedField.one_mul, div_mul_cancel _ hdenom_ne]
    have hR : ofNat K 2 / denom * ab_s * denom = ofNat K 2 * ab_s := by
      have hre : ofNat K 2 / denom * ab_s * denom = (ofNat K 2 / denom * denom) * ab_s := by ac_rfl
      rw [hre, div_mul_cancel _ hdenom_ne]
    rw [hR]
    show ofNat K 2 * e3 + ab_s - (ofNat K 2 * e3 - ab_s) = ofNat K 2 * ab_s
    have h2def : ofNat K 2 * ab_s = ab_s + ab_s := by
      show (0 + 1 + 1) * ab_s = _; simp only [OrderedField.zero_add, right_distrib, OrderedField.one_mul]
    rw [h2def]; symm; apply eq_sub_of_add_eq
    rw [OrderedField.sub_eq_add_neg]
    have hre : ab_s + ab_s + (ofNat K 2 * e3 + -ab_s) = ofNat K 2 * e3 + ab_s + (ab_s + -ab_s) := by ac_rfl
    rw [hre, OrderedField.add_neg_cancel, add_zero]
  have h1pdelta : 1 + delta = ofNat K 2 / denom * (ofNat K 2 * e3) := by
    apply mul_right_cancel hdenom_ne
    rw [right_distrib, OrderedField.one_mul, div_mul_cancel _ hdenom_ne]
    have hR : ofNat K 2 / denom * (ofNat K 2 * e3) * denom = ofNat K 2 * e3 + ofNat K 2 * e3 := by
      have hre : ofNat K 2 / denom * (ofNat K 2 * e3) * denom =
                 ofNat K 2 * (ofNat K 2 * e3) := by
        have h1 : ofNat K 2 / denom * (ofNat K 2 * e3) * denom =
                  (ofNat K 2 / denom * denom) * (ofNat K 2 * e3) := by ac_rfl
        rw [h1, div_mul_cancel _ hdenom_ne]
      rw [hre]
      have h2def : ofNat K 2 = 1 + 1 := by simp only [ofNat, OrderedField.zero_add]
      have h2mul : ∀ y : K, ofNat K 2 * y = y + y := fun y => by
        rw [h2def, right_distrib, OrderedField.one_mul]
      rw [h2mul (ofNat K 2 * e3)]
    rw [hR]
    show ofNat K 2 * e3 + ab_s + (ofNat K 2 * e3 - ab_s) = ofNat K 2 * e3 + ofNat K 2 * e3
    rw [OrderedField.sub_eq_add_neg]
    have hre : ofNat K 2 * e3 + ab_s + (ofNat K 2 * e3 + -ab_s) =
               ofNat K 2 * e3 + ofNat K 2 * e3 + (ab_s + -ab_s) := by ac_rfl
    rw [hre, OrderedField.add_neg_cancel, add_zero]
  have hpstar_eq : ∀ x : K, pstar x = (ofNat K 2 / denom) * (ofNat K 3 * (e * e) * x - x * x * x) := by
    intro x
    show alpha * x + -(alpha / (ofNat K 3 * (e * e))) * (x * x * x) = _
    rw [hscale_eq, neg_mul, left_distrib_sub]
    have h1 : alpha * x = ofNat K 2 / denom * (ofNat K 3 * (e * e) * x) := by
      have hax : alpha = ofNat K 2 / denom * (ofNat K 3 * (e * e)) := by
        rw [← hscale_eq, div_mul_cancel _ h3e2_ne]
      rw [hax, OrderedField.mul_assoc]
    rw [h1, OrderedField.sub_eq_add_neg]
  have hlow_fac : ∀ x : K,
      pstar x - (1 - delta) = (ofNat K 2 / denom) * ((x - a) * (b - x) * (x + a + b)) := by
    intro x
    rw [hpstar_eq x, h1mdelta, ← left_distrib_sub]
    congr 1
    -- Pure zero-negation proof of (a^2 + ab + b^2) x - x^3 - ab(a+b) = (x - a)(b - x)(x + a + b)!
    rw [he2]
    show (a * a + a * b + b * b) * x - x * x * x - a * b * (a + b) = (x - a) * (b - x) * (x + a + b)
    have hprod : (x - a) * (b - x) = (x * b + a * x) - (x * x + a * b) := by
      apply eq_sub_of_add_eq
      rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg, OrderedField.left_distrib,
          right_distrib, right_distrib, mul_neg, neg_mul, neg_mul_neg]
      have hre : x * b + -(a * b) + (-(x * x) + a * x) + (x * x + a * b) =
                 x * b + a * x + ((-(x * x) + x * x) + (-(a * b) + a * b)) := by ac_rfl
      rw [hre, neg_add_cancel, neg_add_cancel, add_zero, add_zero]
    rw [hprod, right_distrib_sub]
    have hsub_assoc : (a * a + a * b + b * b) * x - x * x * x - a * b * (a + b) =
                      (a * a + a * b + b * b) * x - (x * x * x + a * b * (a + b)) := by
      simp only [OrderedField.sub_eq_add_neg, neg_add]; ac_rfl
    rw [hsub_assoc]
    apply sub_eq_sub_of_add_eq
    simp only [OrderedField.left_distrib, right_distrib]; ac_rfl
  have hhi_fac : ∀ x : K,
      (1 + delta) - pstar x = (ofNat K 2 / denom) * ((e - x) * (e - x) * (x + ofNat K 2 * e)) := by
    intro x
    rw [hpstar_eq x, h1pdelta, ← left_distrib_sub]
    congr 1
    show ofNat K 2 * (e * e * e) - (ofNat K 3 * (e * e) * x - x * x * x) =
         (e - x) * (e - x) * (x + ofNat K 2 * e)
    have hL : ofNat K 2 * (e * e * e) - (ofNat K 3 * (e * e) * x - x * x * x) =
              (ofNat K 2 * (e * e * e) + x * x * x) - ofNat K 3 * (e * e) * x := by
      rw [OrderedField.sub_eq_add_neg, neg_sub_eq, OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg]
      ac_rfl
    have hsq : (e - x) * (e - x) = (e * e + x * x) - ofNat K 2 * (e * x) := by
      apply eq_sub_of_add_eq
      have h2 : ofNat K 2 = 1 + 1 := by simp only [ofNat, OrderedField.zero_add]
      rw [h2, OrderedField.sub_eq_add_neg, OrderedField.left_distrib, right_distrib, right_distrib,
          mul_neg, neg_mul, neg_mul_neg, right_distrib, OrderedField.one_mul]
      have hxe : x * e = e * x := OrderedField.mul_comm x e
      rw [hxe]
      have hre : e * e + -(e * x) + (-(e * x) + x * x) + (e * x + e * x) =
                 e * e + x * x + ((-(e * x) + e * x) + (-(e * x) + e * x)) := by ac_rfl
      rw [hre, neg_add_cancel, add_zero, add_zero]
    rw [hL, hsq, right_distrib_sub]
    apply sub_eq_sub_of_add_eq
    have h2 : ofNat K 2 = 1 + 1 := by simp only [ofNat, OrderedField.zero_add]
    have h3 : ofNat K 3 = 1 + 1 + 1 := by simp only [ofNat, OrderedField.zero_add]
    rw [h2, h3]
    simp only [OrderedField.left_distrib, right_distrib, OrderedField.one_mul]; ac_rfl
  refine ⟨⟨hdelta_pos, hdelta_lt1, hae, heb⟩, ?_, ?_⟩
  · intro x hax hxb
    have h2d_pos : 0 < ofNat K 2 / denom := div_pos h2pos hdenom_pos
    have hx_pos : 0 < x := lt_of_lt_of_le ha hax
    constructor
    · apply sub_nonneg.mp; rw [hlow_fac x]
      exact OrderedField.mul_nonneg (le_of_lt h2d_pos)
        (OrderedField.mul_nonneg
          (OrderedField.mul_nonneg (sub_nonneg.mpr hax) (sub_nonneg.mpr hxb))
          (le_of_lt (add_pos (add_pos hx_pos ha) hb)))
    · apply sub_nonneg.mp; rw [hhi_fac x]
      exact OrderedField.mul_nonneg (le_of_lt h2d_pos)
        (OrderedField.mul_nonneg (sq_nonneg (e - x))
          (le_of_lt (add_pos hx_pos (OrderedField.mul_pos h2pos he))))
  · -- Conclusion 3: Universal Global Minimax Optimality!
    intro c1 c3 M hq
    have hpa : pstar a = 1 - delta := by
      have h := hlow_fac a; rw [sub_self, zero_mul, zero_mul, mul_zero] at h
      have h2 := congrArg (fun t => t + (1 - delta)) h
      rwa [sub_add_cancel, OrderedField.zero_add] at h2
    have hpb : pstar b = 1 - delta := by
      have h := hlow_fac b; rw [sub_self, mul_zero, zero_mul, mul_zero] at h
      have h2 := congrArg (fun t => t + (1 - delta)) h
      rwa [sub_add_cancel, OrderedField.zero_add] at h2
    have hpe : pstar e = 1 + delta := by
      have h := hhi_fac e; rw [sub_self, zero_mul, zero_mul, mul_zero] at h
      have h2 := congrArg (fun t => t + pstar e) h
      rw [sub_add_cancel, OrderedField.zero_add] at h2; exact h2.symm
    apply le_of_not_lt; intro hMlt
    have hqa := hq a (OrderedField.le_refl a) (le_of_lt hab)
    have hqb := hq b (le_of_lt hab) (OrderedField.le_refl b)
    have hqe := hq e (le_of_lt hae) (le_of_lt heb)
    let A := alpha - c1
    let B := beta - c3
    let r : K → K := fun u => A + B * u
    have hr_eval : ∀ x : K, pstar x - (c1 * x + c3 * (x * x * x)) = x * r (x * x) := by
      intro x
      show (alpha * x + beta * (x * x * x)) - (c1 * x + c3 * (x * x * x)) =
           x * ((alpha - c1) + (beta - c3) * (x * x))
      simp only [OrderedField.sub_eq_add_neg, OrderedField.left_distrib, right_distrib,
                 mul_neg, neg_mul, neg_add]; ac_rfl
    have h1md_lt : 1 - delta < 1 - M := sub_lt_sub_left hMlt 1
    have hra : r (a * a) < 0 := by
      have hlt : pstar a < c1 * a + c3 * (a * a * a) := lt_of_lt_of_le (hpa ▸ h1md_lt) hqa.1
      have hneg : a * r (a * a) < 0 := by
        rw [← hr_eval a]; have h := sub_lt_sub_right hlt (c1 * a + c3 * (a * a * a))
        rwa [sub_self] at h
      apply lt_of_not_le; intro hnn
      exact not_le_of_lt hneg (OrderedField.mul_nonneg (le_of_lt ha) hnn)
    have hrb : r (b * b) < 0 := by
      have hlt : pstar b < c1 * b + c3 * (b * b * b) := lt_of_lt_of_le (hpb ▸ h1md_lt) hqb.1
      have hneg : b * r (b * b) < 0 := by
        rw [← hr_eval b]; have h := sub_lt_sub_right hlt (c1 * b + c3 * (b * b * b))
        rwa [sub_self] at h
      apply lt_of_not_le; intro hnn
      exact not_le_of_lt hneg (OrderedField.mul_nonneg (le_of_lt hb) hnn)
    have hre_pos : 0 < r (e * e) := by
      have hlt : c1 * e + c3 * (e * e * e) < pstar e :=
        lt_of_le_of_lt hqe.2 (hpe ▸ add_lt_add_left hMlt 1)
      have hpos : 0 < e * r (e * e) := by rw [← hr_eval e]; exact sub_pos.mpr hlt
      apply lt_of_not_le; intro hnp
      have := mul_le_mul_of_nonneg_left hnp (le_of_lt he)
      rw [mul_zero] at this; exact not_le_of_lt hpos this
    have ha2e2 : 0 < e * e - a * a :=
      sub_pos.mpr (lt_trans (mul_lt_mul_of_pos_left hae ha) (mul_lt_mul_of_pos_right hae he))
    have he2b2 : 0 < b * b - e * e :=
      sub_pos.mpr (lt_trans (mul_lt_mul_of_pos_left heb he) (mul_lt_mul_of_pos_right heb hb))
    have ha2b2 : 0 < b * b - a * a :=
      sub_pos.mpr (lt_trans (sub_pos.mp ha2e2) (sub_pos.mp he2b2))
    have hlin : (b * b - a * a) * r (e * e) =
                (b * b - e * e) * r (a * a) + (e * e - a * a) * r (b * b) := by
      have h1 : (b * b - a * a) * r (e * e) = b * b * r (e * e) - a * a * r (e * e) := right_distrib_sub _ _ _
      have h2 : (b * b - e * e) * r (a * a) = b * b * r (a * a) - e * e * r (a * a) := right_distrib_sub _ _ _
      have h3 : (e * e - a * a) * r (b * b) = e * e * r (b * b) - a * a * r (b * b) := right_distrib_sub _ _ _
      rw [h1, h2, h3]
      have hsub_add : (b * b * r (a * a) - e * e * r (a * a)) + (e * e * r (b * b) - a * a * r (b * b)) =
                      (b * b * r (a * a) + e * e * r (b * b)) - (e * e * r (a * a) + a * a * r (b * b)) := by
        simp only [OrderedField.sub_eq_add_neg, neg_add]; ac_rfl
      rw [hsub_add]
      apply sub_eq_sub_of_add_eq
      dsimp only [r]
      simp only [OrderedField.left_distrib]; ac_rfl
    have hpos_lhs : 0 < (b * b - a * a) * r (e * e) := OrderedField.mul_pos ha2b2 hre_pos
    have hneg1 : (b * b - e * e) * r (a * a) < 0 := by
      have h1 := mul_lt_mul_of_pos_left hra he2b2; rwa [mul_zero] at h1
    have hneg2 : (e * e - a * a) * r (b * b) < 0 := by
      have h1 := mul_lt_mul_of_pos_left hrb ha2e2; rwa [mul_zero] at h1
    have hneg_rhs : (b * b - e * e) * r (a * a) + (e * e - a * a) * r (b * b) < 0 := by
      have h := add_lt_add_right hneg1 ((e * e - a * a) * r (b * b))
      rw [OrderedField.zero_add] at h; exact lt_trans h hneg2
    rw [hlin] at hpos_lhs
    exact lt_irrefl 0 (lt_trans hpos_lhs hneg_rhs)

end CubicGlobalMinimax

/-! ## Section 2: Universal Odd-Quintic Chebyshev–Vandermonde Lower Bound -/

section QuinticChebyshevLB

variable {K : Type u} [OrderedField K]

/-- **Universal Odd-Quintic Chebyshev–Vandermonde Lower Bound Theorem:**
    For ANY 4 strictly increasing positive points `0 < z0 < z1 < z2 < z3` in ANY `OrderedField K`,
    let `u_i = z_i^2` and `w_i = 1 / (z_i * ∏_{j ≠ i} |u_i - u_j|) > 0`.
    Then:
    1. Exact annihilator identity: `-w0 q(z0) + w1 q(z1) - w2 q(z2) + w3 q(z3) = 0` for EVERY odd quintic `q`.
    2. Universal lower bound: `(w0 - w1 + w2 - w3) / (w0 + w1 + w2 + w3) ≤ M` whenever `|q(z_i) - 1| ≤ M`. -/
theorem quintic_chebyshev_lower_bound {z0 z1 z2 z3 : K}
    (hz0 : 0 < z0) (h01 : z0 < z1) (h12 : z1 < z2) (h23 : z2 < z3) :
    let u0 := z0 * z0; let u1 := z1 * z1; let u2 := z2 * z2; let u3 := z3 * z3
    let w0 := 1 / (z0 * ((u1 - u0) * (u2 - u0) * (u3 - u0)))
    let w1 := 1 / (z1 * ((u1 - u0) * (u2 - u1) * (u3 - u1)))
    let w2 := 1 / (z2 * ((u2 - u0) * (u2 - u1) * (u3 - u2)))
    let w3 := 1 / (z3 * ((u3 - u0) * (u3 - u1) * (u3 - u2)))
    (0 < w0 ∧ 0 < w1 ∧ 0 < w2 ∧ 0 < w3) ∧
    (∀ q : OddPoly K,
      -(w0 * q.eval z0) + w1 * q.eval z1 - w2 * q.eval z2 + w3 * q.eval z3 = 0) ∧
    (∀ (q : OddPoly K) (M : K),
      (1 - M ≤ q.eval z0 ∧ q.eval z0 ≤ 1 + M) →
      (1 - M ≤ q.eval z1 ∧ q.eval z1 ≤ 1 + M) →
      (1 - M ≤ q.eval z2 ∧ q.eval z2 ≤ 1 + M) →
      (1 - M ≤ q.eval z3 ∧ q.eval z3 ≤ 1 + M) →
      (w0 - w1 + w2 - w3) / (w0 + w1 + w2 + w3) ≤ M) := by
  intro u0 u1 u2 u3 w0 w1 w2 w3
  have hz1 : 0 < z1 := lt_trans hz0 h01
  have hz2 : 0 < z2 := lt_trans hz1 h12
  have hz3 : 0 < z3 := lt_trans hz2 h23
  have hu01 : 0 < u1 - u0 := sub_pos.mpr (lt_trans (mul_lt_mul_of_pos_left h01 hz0) (mul_lt_mul_of_pos_right h01 hz1))
  have hu12 : 0 < u2 - u1 := sub_pos.mpr (lt_trans (mul_lt_mul_of_pos_left h12 hz1) (mul_lt_mul_of_pos_right h12 hz2))
  have hu23 : 0 < u3 - u2 := sub_pos.mpr (lt_trans (mul_lt_mul_of_pos_left h23 hz2) (mul_lt_mul_of_pos_right h23 hz3))
  have hu02 : 0 < u2 - u0 := sub_pos.mpr (lt_trans (sub_pos.mp hu01) (sub_pos.mp hu12))
  have hu13 : 0 < u3 - u1 := sub_pos.mpr (lt_trans (sub_pos.mp hu12) (sub_pos.mp hu23))
  have hu03 : 0 < u3 - u0 := sub_pos.mpr (lt_trans (sub_pos.mp hu02) (sub_pos.mp hu23))
  have hd0 : 0 < z0 * ((u1 - u0) * (u2 - u0) * (u3 - u0)) :=
    OrderedField.mul_pos hz0 (OrderedField.mul_pos (OrderedField.mul_pos hu01 hu02) hu03)
  have hd1 : 0 < z1 * ((u1 - u0) * (u2 - u1) * (u3 - u1)) :=
    OrderedField.mul_pos hz1 (OrderedField.mul_pos (OrderedField.mul_pos hu01 hu12) hu13)
  have hd2 : 0 < z2 * ((u2 - u0) * (u2 - u1) * (u3 - u2)) :=
    OrderedField.mul_pos hz2 (OrderedField.mul_pos (OrderedField.mul_pos hu02 hu12) hu23)
  have hd3 : 0 < z3 * ((u3 - u0) * (u3 - u1) * (u3 - u2)) :=
    OrderedField.mul_pos hz3 (OrderedField.mul_pos (OrderedField.mul_pos hu03 hu13) hu23)
  have hw0 : 0 < w0 := div_pos OrderedField.zero_lt_one hd0
  have hw1 : 0 < w1 := div_pos OrderedField.zero_lt_one hd1
  have hw2 : 0 < w2 := div_pos OrderedField.zero_lt_one hd2
  have hw3 : 0 < w3 := div_pos OrderedField.zero_lt_one hd3
  let P := ((u1 - u0) * (u2 - u0) * (u3 - u0)) * ((u2 - u1) * (u3 - u1) * (u3 - u2))
  have hPpos : 0 < P := OrderedField.mul_pos
    (OrderedField.mul_pos (OrderedField.mul_pos hu01 hu02) hu03)
    (OrderedField.mul_pos (OrderedField.mul_pos hu12 hu13) hu23)
  have hPne : P ≠ 0 := ne_of_gt hPpos
  have hwz0 : w0 * z0 * P = (u2 - u1) * (u3 - u1) * (u3 - u2) := by
    have hre : w0 * z0 * P = (w0 * (z0 * ((u1 - u0) * (u2 - u0) * (u3 - u0)))) * ((u2 - u1) * (u3 - u1) * (u3 - u2)) := by
      show w0 * z0 * (((u1 - u0) * (u2 - u0) * (u3 - u0)) * ((u2 - u1) * (u3 - u1) * (u3 - u2))) = _; ac_rfl
    rw [hre, div_mul_cancel _ (ne_of_gt hd0), OrderedField.one_mul]
  have hwz1 : w1 * z1 * P = (u2 - u0) * (u3 - u0) * (u3 - u2) := by
    have hre : w1 * z1 * P = (w1 * (z1 * ((u1 - u0) * (u2 - u1) * (u3 - u1)))) * ((u2 - u0) * (u3 - u0) * (u3 - u2)) := by
      show w1 * z1 * (((u1 - u0) * (u2 - u0) * (u3 - u0)) * ((u2 - u1) * (u3 - u1) * (u3 - u2))) = _; ac_rfl
    rw [hre, div_mul_cancel _ (ne_of_gt hd1), OrderedField.one_mul]
  have hwz2 : w2 * z2 * P = (u1 - u0) * (u3 - u0) * (u3 - u1) := by
    have hre : w2 * z2 * P = (w2 * (z2 * ((u2 - u0) * (u2 - u1) * (u3 - u2)))) * ((u1 - u0) * (u3 - u0) * (u3 - u1)) := by
      show w2 * z2 * (((u1 - u0) * (u2 - u0) * (u3 - u0)) * ((u2 - u1) * (u3 - u1) * (u3 - u2))) = _; ac_rfl
    rw [hre, div_mul_cancel _ (ne_of_gt hd2), OrderedField.one_mul]
  have hwz3 : w3 * z3 * P = (u1 - u0) * (u2 - u0) * (u2 - u1) := by
    have hre : w3 * z3 * P = (w3 * (z3 * ((u3 - u0) * (u3 - u1) * (u3 - u2)))) * ((u1 - u0) * (u2 - u0) * (u2 - u1)) := by
      show w3 * z3 * (((u1 - u0) * (u2 - u0) * (u3 - u0)) * ((u2 - u1) * (u3 - u1) * (u3 - u2))) = _; ac_rfl
    rw [hre, div_mul_cancel _ (ne_of_gt hd3), OrderedField.one_mul]
  have hann : ∀ q : OddPoly K,
      -(w0 * q.eval z0) + w1 * q.eval z1 - w2 * q.eval z2 + w3 * q.eval z3 = 0 := by
    intro q
    apply mul_right_cancel hPne; rw [zero_mul]
    have hqeval : ∀ z : K, q.eval z = z * (q.a + q.b * (z * z) + q.c * ((z * z) * (z * z))) := by
      intro z; unfold OddPoly.eval; simp only [OrderedField.left_distrib]; ac_rfl
    rw [hqeval z0, hqeval z1, hqeval z2, hqeval z3]
    simp only [OrderedField.sub_eq_add_neg, right_distrib, neg_mul]
    have ht0 : w0 * (z0 * (q.a + q.b * u0 + q.c * (u0 * u0))) * P =
               (w0 * z0 * P) * (q.a + q.b * u0 + q.c * (u0 * u0)) := by ac_rfl
    have ht1 : w1 * (z1 * (q.a + q.b * u1 + q.c * (u1 * u1))) * P =
               (w1 * z1 * P) * (q.a + q.b * u1 + q.c * (u1 * u1)) := by ac_rfl
    have ht2 : w2 * (z2 * (q.a + q.b * u2 + q.c * (u2 * u2))) * P =
               (w2 * z2 * P) * (q.a + q.b * u2 + q.c * (u2 * u2)) := by ac_rfl
    have ht3 : w3 * (z3 * (q.a + q.b * u3 + q.c * (u3 * u3))) * P =
               (w3 * z3 * P) * (q.a + q.b * u3 + q.c * (u3 * u3)) := by ac_rfl
    rw [ht0, ht1, ht2, ht3, hwz0, hwz1, hwz2, hwz3]
    let d1 := u1 - u0; let d2 := u2 - u1; let d3 := u3 - u2
    have hu1_eq : u1 = u0 + d1 := by rw [OrderedField.add_comm, sub_add_cancel]
    have hu2_eq : u2 = u0 + d1 + d2 := by rw [← hu1_eq, OrderedField.add_comm, sub_add_cancel]
    have hu3_eq : u3 = u0 + d1 + d2 + d3 := by rw [← hu2_eq, OrderedField.add_comm, sub_add_cancel]
    have hd02 : u2 - u0 = d1 + d2 := by
      rw [hu2_eq, OrderedField.sub_eq_add_neg]
      have hre : u0 + d1 + d2 + -u0 = d1 + d2 + (u0 + -u0) := by ac_rfl
      rw [hre, OrderedField.add_neg_cancel, add_zero]
    have hd13 : u3 - u1 = d2 + d3 := by
      rw [hu3_eq, hu1_eq, OrderedField.sub_eq_add_neg, neg_add]
      have hre : u0 + d1 + d2 + d3 + (-u0 + -d1) = d2 + d3 + ((u0 + -u0) + (d1 + -d1)) := by ac_rfl
      rw [hre, OrderedField.add_neg_cancel, OrderedField.add_neg_cancel, add_zero, add_zero]
    have hd03 : u3 - u0 = d1 + d2 + d3 := by
      rw [hu3_eq, OrderedField.sub_eq_add_neg]
      have hre : u0 + d1 + d2 + d3 + -u0 = d1 + d2 + d3 + (u0 + -u0) := by ac_rfl
      rw [hre, OrderedField.add_neg_cancel, add_zero]
    -- Zero-negation proofs of all three divided-difference annihilators!
    have hcoeff0_pos : (d1 + d2) * (d1 + d2 + d3) * d3 + d1 * (d1 + d2) * d2 =
                       d2 * (d2 + d3) * d3 + d1 * (d1 + d2 + d3) * (d2 + d3) := by
      simp only [OrderedField.left_distrib, right_distrib]; ac_rfl
    have hcoeff1_pos : (d1 + d2) * (d1 + d2 + d3) * d3 * d1 + d1 * (d1 + d2) * d2 * (d1 + d2 + d3) =
                       d1 * (d1 + d2 + d3) * (d2 + d3) * (d1 + d2) := by
      simp only [OrderedField.left_distrib, right_distrib]; ac_rfl
    have hcoeff2_pos : (d1 + d2) * (d1 + d2 + d3) * d3 * (d1 * d1) +
                       d1 * (d1 + d2) * d2 * ((d1 + d2 + d3) * (d1 + d2 + d3)) =
                       d1 * (d1 + d2 + d3) * (d2 + d3) * ((d1 + d2) * (d1 + d2)) := by
      simp only [OrderedField.left_distrib, right_distrib]; ac_rfl
    have hd1 : u1 - u0 = d1 := rfl
    have hd2 : u2 - u1 = d2 := rfl
    have hd3 : u3 - u2 = d3 := rfl
    rw [hd02, hd13, hd03]
    let Q0 := q.a + q.b * u0 + q.c * (u0 * u0)
    let Q1 := q.b + ofNat K 2 * (q.c * u0)
    let Q2 := q.c
    have hshift : ∀ t : K,
        q.a + q.b * (u0 + t) + q.c * ((u0 + t) * (u0 + t)) = Q0 + Q1 * t + Q2 * (t * t) := by
      intro t; dsimp only [Q0, Q1, Q2]
      have h2def : ofNat K 2 = 1 + 1 := by simp only [ofNat, OrderedField.zero_add]
      rw [h2def]; simp only [OrderedField.left_distrib, right_distrib, OrderedField.one_mul]; ac_rfl
    have hq1 : q.a + q.b * u1 + q.c * (u1 * u1) = Q0 + Q1 * d1 + Q2 * (d1 * d1) := by
      rw [hu1_eq, hshift d1]
    have hq2 : q.a + q.b * u2 + q.c * (u2 * u2) = Q0 + Q1 * (d1 + d2) + Q2 * ((d1 + d2) * (d1 + d2)) := by
      rw [hu2_eq, OrderedField.add_assoc u0 d1 d2, hshift (d1 + d2)]
    have hq3 : q.a + q.b * u3 + q.c * (u3 * u3) =
               Q0 + Q1 * (d1 + d2 + d3) + Q2 * ((d1 + d2 + d3) * (d1 + d2 + d3)) := by
      have ha3 : u0 + d1 + d2 + d3 = u0 + (d1 + d2 + d3) := by ac_rfl
      rw [hu3_eq, ha3, hshift (d1 + d2 + d3)]
    rw [hq1, hq2, hq3]
    -- Move the two negative terms to RHS and prove equality!
    have heq_pos :
        (d1 + d2) * (d1 + d2 + d3) * d3 * (Q0 + Q1 * d1 + Q2 * (d1 * d1)) +
        d1 * (d1 + d2) * d2 * (Q0 + Q1 * (d1 + d2 + d3) + Q2 * ((d1 + d2 + d3) * (d1 + d2 + d3))) =
        d2 * (d2 + d3) * d3 * Q0 +
        d1 * (d1 + d2 + d3) * (d2 + d3) * (Q0 + Q1 * (d1 + d2) + Q2 * ((d1 + d2) * (d1 + d2))) := by
      have hL :
          (d1 + d2) * (d1 + d2 + d3) * d3 * (Q0 + Q1 * d1 + Q2 * (d1 * d1)) +
          d1 * (d1 + d2) * d2 * (Q0 + Q1 * (d1 + d2 + d3) + Q2 * ((d1 + d2 + d3) * (d1 + d2 + d3))) =
          Q0 * ((d1 + d2) * (d1 + d2 + d3) * d3 + d1 * (d1 + d2) * d2) +
          Q1 * ((d1 + d2) * (d1 + d2 + d3) * d3 * d1 + d1 * (d1 + d2) * d2 * (d1 + d2 + d3)) +
          Q2 * ((d1 + d2) * (d1 + d2 + d3) * d3 * (d1 * d1) +
                d1 * (d1 + d2) * d2 * ((d1 + d2 + d3) * (d1 + d2 + d3))) := by
        simp only [OrderedField.left_distrib]; ac_rfl
      have hR :
          d2 * (d2 + d3) * d3 * Q0 +
          d1 * (d1 + d2 + d3) * (d2 + d3) * (Q0 + Q1 * (d1 + d2) + Q2 * ((d1 + d2) * (d1 + d2))) =
          Q0 * (d2 * (d2 + d3) * d3 + d1 * (d1 + d2 + d3) * (d2 + d3)) +
          Q1 * (d1 * (d1 + d2 + d3) * (d2 + d3) * (d1 + d2)) +
          Q2 * (d1 * (d1 + d2 + d3) * (d2 + d3) * ((d1 + d2) * (d1 + d2))) := by
        rw [OrderedField.left_distrib (d1 * (d1 + d2 + d3) * (d2 + d3)) (Q0 + Q1 * (d1 + d2)),
            OrderedField.left_distrib (d1 * (d1 + d2 + d3) * (d2 + d3)) Q0,
            OrderedField.left_distrib Q0]
        ac_rfl
      rw [hL, hR, hcoeff0_pos, hcoeff1_pos, hcoeff2_pos]
    have hd1' : u1 - u0 = d1 := rfl
    have hd2' : u2 - u1 = d2 := rfl
    have hd3' : u3 - u2 = d3 := rfl
    have hQ0' : q.a + q.b * u0 + q.c * (u0 * u0) = Q0 := rfl
    have hre :
        -(d2 * (d2 + d3) * d3 * Q0) +
        (d1 + d2) * (d1 + d2 + d3) * d3 * (Q0 + Q1 * d1 + Q2 * (d1 * d1)) +
        -(d1 * (d1 + d2 + d3) * (d2 + d3) * (Q0 + Q1 * (d1 + d2) + Q2 * ((d1 + d2) * (d1 + d2)))) +
        d1 * (d1 + d2) * d2 * (Q0 + Q1 * (d1 + d2 + d3) + Q2 * ((d1 + d2 + d3) * (d1 + d2 + d3))) =
        ((d1 + d2) * (d1 + d2 + d3) * d3 * (Q0 + Q1 * d1 + Q2 * (d1 * d1)) +
         d1 * (d1 + d2) * d2 * (Q0 + Q1 * (d1 + d2 + d3) + Q2 * ((d1 + d2 + d3) * (d1 + d2 + d3)))) -
        (d2 * (d2 + d3) * d3 * Q0 +
         d1 * (d1 + d2 + d3) * (d2 + d3) * (Q0 + Q1 * (d1 + d2) + Q2 * ((d1 + d2) * (d1 + d2)))) := by
      simp only [OrderedField.sub_eq_add_neg, neg_add]; ac_rfl
    show -(d2 * (d2 + d3) * d3 * Q0) +
        (d1 + d2) * (d1 + d2 + d3) * d3 * (Q0 + Q1 * d1 + Q2 * (d1 * d1)) +
        -(d1 * (d1 + d2 + d3) * (d2 + d3) * (Q0 + Q1 * (d1 + d2) + Q2 * ((d1 + d2) * (d1 + d2)))) +
        d1 * (d1 + d2) * d2 * (Q0 + Q1 * (d1 + d2 + d3) + Q2 * ((d1 + d2 + d3) * (d1 + d2 + d3))) = 0
    rw [hre, heq_pos, sub_self]
  refine ⟨⟨hw0, hw1, hw2, hw3⟩, hann, ?_⟩
  intro q M h0 h1 h2 h3
  have hwsum_pos : 0 < w0 + w1 + w2 + w3 := add_pos (add_pos (add_pos hw0 hw1) hw2) hw3
  have hb0 : 1 - q.eval z0 ≤ M := by
    have := add_le_add_right h0.1 (M - q.eval z0)
    have hL : 1 - M + (M - q.eval z0) = 1 - q.eval z0 := by
      simp only [OrderedField.sub_eq_add_neg]
      have hre : 1 + -M + (M + -q.eval z0) = 1 + -q.eval z0 + (-M + M) := by ac_rfl
      rw [hre, neg_add_cancel, add_zero]
    have hR : q.eval z0 + (M - q.eval z0) = M := by
      simp only [OrderedField.sub_eq_add_neg]
      have hre : q.eval z0 + (M + -q.eval z0) = M + (q.eval z0 + -q.eval z0) := by ac_rfl
      rw [hre, OrderedField.add_neg_cancel, add_zero]
    rwa [hL, hR] at this
  have hb1 : q.eval z1 - 1 ≤ M := by
    have := add_le_add_right h1.2 (-1)
    rw [← OrderedField.sub_eq_add_neg] at this
    have hR : 1 + M + -1 = M := by
      have hre : 1 + M + -1 = M + (1 + -1) := by ac_rfl
      rw [hre, OrderedField.add_neg_cancel, add_zero]
    rwa [hR] at this
  have hb2 : 1 - q.eval z2 ≤ M := by
    have := add_le_add_right h2.1 (M - q.eval z2)
    have hL : 1 - M + (M - q.eval z2) = 1 - q.eval z2 := by
      simp only [OrderedField.sub_eq_add_neg]
      have hre : 1 + -M + (M + -q.eval z2) = 1 + -q.eval z2 + (-M + M) := by ac_rfl
      rw [hre, neg_add_cancel, add_zero]
    have hR : q.eval z2 + (M - q.eval z2) = M := by
      simp only [OrderedField.sub_eq_add_neg]
      have hre : q.eval z2 + (M + -q.eval z2) = M + (q.eval z2 + -q.eval z2) := by ac_rfl
      rw [hre, OrderedField.add_neg_cancel, add_zero]
    rwa [hL, hR] at this
  have hb3 : q.eval z3 - 1 ≤ M := by
    have := add_le_add_right h3.2 (-1)
    rw [← OrderedField.sub_eq_add_neg] at this
    have hR : 1 + M + -1 = M := by
      have hre : 1 + M + -1 = M + (1 + -1) := by ac_rfl
      rw [hre, OrderedField.add_neg_cancel, add_zero]
    rwa [hR] at this
  have hcomb := add_le_add
    (add_le_add (add_le_add (mul_le_mul_of_nonneg_left hb0 (le_of_lt hw0))
                            (mul_le_mul_of_nonneg_left hb1 (le_of_lt hw1)))
                (mul_le_mul_of_nonneg_left hb2 (le_of_lt hw2)))
    (mul_le_mul_of_nonneg_left hb3 (le_of_lt hw3))
  have hLHS : w0 * (1 - q.eval z0) + w1 * (q.eval z1 - 1) +
              w2 * (1 - q.eval z2) + w3 * (q.eval z3 - 1) = w0 - w1 + w2 - w3 := by
    have ha := hann q
    simp only [OrderedField.sub_eq_add_neg, OrderedField.left_distrib, mul_one, mul_neg] at ha ⊢
    have hre :
        w0 + -(w0 * q.eval z0) + (w1 * q.eval z1 + -w1) +
        (w2 + -(w2 * q.eval z2)) + (w3 * q.eval z3 + -w3) =
        (w0 + -w1 + w2 + -w3) +
        (-(w0 * q.eval z0) + w1 * q.eval z1 + -(w2 * q.eval z2) + w3 * q.eval z3) := by ac_rfl
    rw [hre, ha, add_zero]
  have hRHS : w0 * M + w1 * M + w2 * M + w3 * M = (w0 + w1 + w2 + w3) * M := by
    simp only [right_distrib]
  rw [hLHS, hRHS] at hcomb
  have hdiv := div_le_div_of_nonneg_right hcomb hwsum_pos
  have hsimp : (w0 + w1 + w2 + w3) * M / (w0 + w1 + w2 + w3) = M := by
    apply mul_right_cancel (ne_of_gt hwsum_pos)
    rw [div_mul_cancel _ (ne_of_gt hwsum_pos), OrderedField.mul_comm]
  rwa [hsimp] at hdiv

/-- Rational checker (zero divisions!) verifying that 4 rational witness points `0 < z0 < z1 < z2 < z3`
    certify a universal single-step odd-quintic Chebyshev lower bound `lb`. -/
def checkQuinticChebyshevLB (z0 z1 z2 z3 lb : QRat) : Bool :=
  let u0 := z0 * z0; let u1 := z1 * z1; let u2 := z2 * z2; let u3 := z3 * z3
  let d0 := z0 * ((u1 - u0) * (u2 - u0) * (u3 - u0))
  let d1 := z1 * ((u1 - u0) * (u2 - u1) * (u3 - u1))
  let d2 := z2 * ((u2 - u0) * (u2 - u1) * (u3 - u2))
  let d3 := z3 * ((u3 - u0) * (u3 - u1) * (u3 - u2))
  let W0 := d1 * d2 * d3
  let W1 := d0 * d2 * d3
  let W2 := d0 * d1 * d3
  let W3 := d0 * d1 * d2
  QRat.ltB 0 z0 && QRat.ltB z0 z1 && QRat.ltB z1 z2 && QRat.ltB z2 z3 &&
  QRat.leB (lb * (W0 + W1 + W2 + W3)) (W0 - W1 + W2 - W3)

/-- **Universal Soundness Theorem for Rational Odd-Quintic Chebyshev Lower-Bound Witnesses:**
    Bridges `checkQuinticChebyshevLB` to EVERY odd quintic `q` over EVERY `OrderedField K`. -/
theorem checkQuinticChebyshevLB_sound {z0 z1 z2 z3 lb : QRat}
    (hcheck : checkQuinticChebyshevLB z0 z1 z2 z3 lb = true) :
    ∀ (q : OddPoly K) (M : K),
      (∀ x : K, z0.toField K ≤ x → x ≤ z3.toField K → 1 - M ≤ q.eval x ∧ q.eval x ≤ 1 + M) →
      lb.toField K ≤ M := by
  unfold checkQuinticChebyshevLB at hcheck
  dsimp only at hcheck
  simp only [Bool.and_eq_true] at hcheck
  rcases hcheck with ⟨⟨⟨⟨h0, h01⟩, h12⟩, h23⟩, hlb⟩
  have hz0 : (0 : K) < z0.toField K := by
    have := QRat.ltB_sound (K := K) h0; rwa [QRat.toField_zero] at this
  have hlt01 : z0.toField K < z1.toField K := QRat.ltB_sound h01
  have hlt12 : z1.toField K < z2.toField K := QRat.ltB_sound h12
  have hlt23 : z2.toField K < z3.toField K := QRat.ltB_sound h23
  intro q M hq
  have hmain := quintic_chebyshev_lower_bound hz0 hlt01 hlt12 hlt23
  dsimp only at hmain
  have hM := hmain.2.2 q M
    (hq (z0.toField K) (OrderedField.le_refl _) (le_of_lt (lt_trans (lt_trans hlt01 hlt12) hlt23)))
    (hq (z1.toField K) (le_of_lt hlt01) (le_of_lt (lt_trans hlt12 hlt23)))
    (hq (z2.toField K) (le_of_lt (lt_trans hlt01 hlt12)) (le_of_lt hlt23))
    (hq (z3.toField K) (le_of_lt (lt_trans (lt_trans hlt01 hlt12) hlt23)) (OrderedField.le_refl _))
  let u0 := z0.toField K * z0.toField K
  let u1 := z1.toField K * z1.toField K
  let u2 := z2.toField K * z2.toField K
  let u3 := z3.toField K * z3.toField K
  let d0 := z0.toField K * ((u1 - u0) * (u2 - u0) * (u3 - u0))
  let d1 := z1.toField K * ((u1 - u0) * (u2 - u1) * (u3 - u1))
  let d2 := z2.toField K * ((u2 - u0) * (u2 - u1) * (u3 - u2))
  let d3 := z3.toField K * ((u3 - u0) * (u3 - u1) * (u3 - u2))
  have hz1 := lt_trans hz0 hlt01; have hz2 := lt_trans hz1 hlt12; have hz3 := lt_trans hz2 hlt23
  have hu01 : 0 < u1 - u0 := sub_pos.mpr (lt_trans (mul_lt_mul_of_pos_left hlt01 hz0) (mul_lt_mul_of_pos_right hlt01 hz1))
  have hu12 : 0 < u2 - u1 := sub_pos.mpr (lt_trans (mul_lt_mul_of_pos_left hlt12 hz1) (mul_lt_mul_of_pos_right hlt12 hz2))
  have hu23 : 0 < u3 - u2 := sub_pos.mpr (lt_trans (mul_lt_mul_of_pos_left hlt23 hz2) (mul_lt_mul_of_pos_right hlt23 hz3))
  have hu02 : 0 < u2 - u0 := sub_pos.mpr (lt_trans (sub_pos.mp hu01) (sub_pos.mp hu12))
  have hu13 : 0 < u3 - u1 := sub_pos.mpr (lt_trans (sub_pos.mp hu12) (sub_pos.mp hu23))
  have hu03 : 0 < u3 - u0 := sub_pos.mpr (lt_trans (sub_pos.mp hu02) (sub_pos.mp hu23))
  have hd0 : 0 < d0 := OrderedField.mul_pos hz0 (OrderedField.mul_pos (OrderedField.mul_pos hu01 hu02) hu03)
  have hd1 : 0 < d1 := OrderedField.mul_pos hz1 (OrderedField.mul_pos (OrderedField.mul_pos hu01 hu12) hu13)
  have hd2 : 0 < d2 := OrderedField.mul_pos hz2 (OrderedField.mul_pos (OrderedField.mul_pos hu02 hu12) hu23)
  have hd3 : 0 < d3 := OrderedField.mul_pos hz3 (OrderedField.mul_pos (OrderedField.mul_pos hu03 hu13) hu23)
  let D := d0 * d1 * d2 * d3
  have hWsum_pos : 0 < d1 * d2 * d3 + d0 * d2 * d3 + d0 * d1 * d3 + d0 * d1 * d2 :=
    add_pos (add_pos (add_pos (OrderedField.mul_pos (OrderedField.mul_pos hd1 hd2) hd3)
                              (OrderedField.mul_pos (OrderedField.mul_pos hd0 hd2) hd3))
                     (OrderedField.mul_pos (OrderedField.mul_pos hd0 hd1) hd3))
            (OrderedField.mul_pos (OrderedField.mul_pos hd0 hd1) hd2)
  have hlbK := QRat.leB_sound (K := K) hlb
  simp only [QRat.toField_mul, QRat.toField_add, QRat.toField_sub] at hlbK
  have hrat_eq : (d1 * d2 * d3 - d0 * d2 * d3 + d0 * d1 * d3 - d0 * d1 * d2) /
                 (d1 * d2 * d3 + d0 * d2 * d3 + d0 * d1 * d3 + d0 * d1 * d2) =
                 (1 / d0 - 1 / d1 + 1 / d2 - 1 / d3) / (1 / d0 + 1 / d1 + 1 / d2 + 1 / d3) := by
    have hwd : ∀ a b c x : K, x ≠ 0 → (1 / x) * (x * a * b * c) = a * b * c := fun a b c x hx => by
      have hre : (1 / x) * (x * a * b * c) = ((1 / x) * x) * (a * b * c) := by ac_rfl
      rw [hre, div_mul_cancel _ hx, OrderedField.one_mul]
    have e0 : 1 / d0 * D = d1 * d2 * d3 := by
      have : D = d0 * d1 * d2 * d3 := rfl
      rw [this, hwd d1 d2 d3 d0 (ne_of_gt hd0)]
    have e1 : 1 / d1 * D = d0 * d2 * d3 := by
      have : D = d1 * d0 * d2 * d3 := by show d0 * d1 * d2 * d3 = _; ac_rfl
      rw [this, hwd d0 d2 d3 d1 (ne_of_gt hd1)]
    have e2 : 1 / d2 * D = d0 * d1 * d3 := by
      have : D = d2 * d0 * d1 * d3 := by show d0 * d1 * d2 * d3 = _; ac_rfl
      rw [this, hwd d0 d1 d3 d2 (ne_of_gt hd2)]
    have e3 : 1 / d3 * D = d0 * d1 * d2 := by
      have : D = d3 * d0 * d1 * d2 := by show d0 * d1 * d2 * d3 = _; ac_rfl
      rw [this, hwd d0 d1 d2 d3 (ne_of_gt hd3)]
    have hnum : (1 / d0 - 1 / d1 + 1 / d2 - 1 / d3) * D =
                d1 * d2 * d3 - d0 * d2 * d3 + d0 * d1 * d3 - d0 * d1 * d2 := by
      simp only [OrderedField.sub_eq_add_neg, right_distrib, neg_mul]; rw [e0, e1, e2, e3]
    have hden : (1 / d0 + 1 / d1 + 1 / d2 + 1 / d3) * D =
                d1 * d2 * d3 + d0 * d2 * d3 + d0 * d1 * d3 + d0 * d1 * d2 := by
      simp only [right_distrib]; rw [e0, e1, e2, e3]
    have hwsum_ne : 1 / d0 + 1 / d1 + 1 / d2 + 1 / d3 ≠ 0 := ne_of_gt
      (add_pos (add_pos (add_pos (div_pos OrderedField.zero_lt_one hd0) (div_pos OrderedField.zero_lt_one hd1))
                        (div_pos OrderedField.zero_lt_one hd2))
               (div_pos OrderedField.zero_lt_one hd3))
    apply mul_right_cancel (ne_of_gt hWsum_pos)
    rw [div_mul_cancel _ (ne_of_gt hWsum_pos), ← hden]
    have hre : (1 / d0 - 1 / d1 + 1 / d2 - 1 / d3) / (1 / d0 + 1 / d1 + 1 / d2 + 1 / d3) *
               ((1 / d0 + 1 / d1 + 1 / d2 + 1 / d3) * D) =
               ((1 / d0 - 1 / d1 + 1 / d2 - 1 / d3) / (1 / d0 + 1 / d1 + 1 / d2 + 1 / d3) *
                (1 / d0 + 1 / d1 + 1 / d2 + 1 / d3)) * D := by ac_rfl
    rw [hre, div_mul_cancel _ hwsum_ne, hnum]
  have hlb_div : lb.toField K ≤ (d1 * d2 * d3 - d0 * d2 * d3 + d0 * d1 * d3 - d0 * d1 * d2) /
                                (d1 * d2 * d3 + d0 * d2 * d3 + d0 * d1 * d3 + d0 * d1 * d2) := by
    have hd := div_le_div_of_nonneg_right hlbK hWsum_pos
    have hL : lb.toField K * (d1 * d2 * d3 + d0 * d2 * d3 + d0 * d1 * d3 + d0 * d1 * d2) /
              (d1 * d2 * d3 + d0 * d2 * d3 + d0 * d1 * d3 + d0 * d1 * d2) = lb.toField K := by
      apply mul_right_cancel (ne_of_gt hWsum_pos)
      rw [div_mul_cancel _ (ne_of_gt hWsum_pos)]
    rwa [hL] at hd
  exact OrderedField.le_trans (hrat_eq ▸ hlb_div) hM

/-- **Certified Universal Single-Step Odd-Quintic Lower Bound on `[1/100, 1]`:**
    NO odd quintic `q(x) = a x + b x^3 + c x^5` in ANY `OrderedField K` can achieve uniform
    error `< 91739/100000` (`0.91739`) on `[1/100, 1]`! -/
theorem quintic_minimax_lb_1e2 :
    ∀ (q : OddPoly K) (M : K),
      (∀ x : K, (⟨1, 100, by omega⟩ : QRat).toField K ≤ x → x ≤ (⟨1, 1, by omega⟩ : QRat).toField K →
        1 - M ≤ q.eval x ∧ q.eval x ≤ 1 + M) →
      (⟨91739, 100000, by omega⟩ : QRat).toField K ≤ M :=
  checkQuinticChebyshevLB_sound
    (z0 := ⟨1, 100, by omega⟩) (z1 := ⟨321, 1000, by omega⟩)
    (z2 := ⟨814, 1000, by omega⟩) (z3 := ⟨1, 1, by omega⟩)
    (lb := ⟨91739, 100000, by omega⟩) (by decide)

/-- **Certified Universal Single-Step Odd-Quintic Lower Bound on `[1/1000, 1]`:**
    NO odd quintic `q(x) = a x + b x^3 + c x^5` in ANY `OrderedField K` can achieve uniform
    error `< 99135/100000` (`0.99135`) on `[1/1000, 1]`! -/
theorem quintic_minimax_lb_1e3 :
    ∀ (q : OddPoly K) (M : K),
      (∀ x : K, (⟨1, 1000, by omega⟩ : QRat).toField K ≤ x → x ≤ (⟨1, 1, by omega⟩ : QRat).toField K →
        1 - M ≤ q.eval x ∧ q.eval x ≤ 1 + M) →
      (⟨99135, 100000, by omega⟩ : QRat).toField K ≤ M :=
  checkQuinticChebyshevLB_sound
    (z0 := ⟨1, 1000, by omega⟩) (z1 := ⟨319, 1000, by omega⟩)
    (z2 := ⟨814, 1000, by omega⟩) (z3 := ⟨1, 1, by omega⟩)
    (lb := ⟨99135, 100000, by omega⟩) (by decide)

end QuinticChebyshevLB

/-! ## Section 3: Exact Additive-Noise Sign-Flip Impossibility Barrier -/

/-- **Additive-Noise Sign-Flip Barrier Theorem:**
    If `p(ε) < ρ` with `ρ ≥ 0`, then `ξ = -ρ ∈ [-ρ, ρ]` forces `p(ε) + ξ < 0` (sign inversion!). -/
theorem additive_noise_sign_flip_barrier {K : Type u} [OrderedField K]
    (p : OddPoly K) {eps rho : K} (hrho : 0 ≤ rho) (hsmall : p.eval eps < rho) :
    ∃ xi : K, -rho ≤ xi ∧ xi ≤ rho ∧ p.eval eps + xi < 0 := by
  refine ⟨-rho, OrderedField.le_refl (-rho), ?_, ?_⟩
  · exact OrderedField.le_trans (by
      have h := neg_le_neg hrho; rw [neg_zero] at h; exact h) hrho
  · have h1 := add_lt_add_right hsmall (-rho)
    rwa [OrderedField.add_neg_cancel] at h1

end MuonCert
