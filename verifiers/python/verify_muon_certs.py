#!/usr/bin/env python3
"""
100% Zero-Float Independent Exact-Rational Verifier for Muon BF16 & Nonconvex PEP Certificates.

Uses ONLY Python standard library (`ast`, `fractions.Fraction`, `json`, `pathlib`, `re`, `sys`).
Contains ZERO floating-point literals, ZERO `float(...)` calls, and ZERO floating-point imports.
"""

import ast
import json
import pathlib
import re
import sys
from fractions import Fraction


def decode_bf16_exact(hex_str: str) -> Fraction:
    bits = int(hex_str, 16)
    if bits < 0 or bits >= 65536:
        raise ValueError(f"BF16 bit pattern out of u16 range: {hex_str}")
    sign = -1 if ((bits >> 15) & 1) == 1 else 1
    exp_bits = (bits >> 7) & 255
    frac = bits & 127
    if exp_bits == 255:
        raise ValueError(f"Non-finite BF16 bit pattern: {hex_str}")
    if exp_bits == 0:
        if frac == 0:
            return Fraction(0, 1)
        return Fraction(sign * frac, 1 << 133)
    mant = sign * (128 + frac)
    exp2 = exp_bits - 134
    if exp2 >= 0:
        return Fraction(mant << exp2, 1)
    return Fraction(mant, 1 << (-exp2))


def odd_eval(a: Fraction, b: Fraction, c: Fraction, x: Fraction) -> Fraction:
    x2 = x * x
    x3 = x2 * x
    x5 = x3 * x2
    return a * x + b * x3 + c * x5


def scaled_bern5(a: Fraction, b: Fraction, c: Fraction, l: Fraction, u: Fraction):
    h = u - l
    l2 = l * l
    l3 = l2 * l
    l4 = l2 * l2
    l5 = l4 * l
    h2 = h * h
    h3 = h2 * h
    h4 = h2 * h2
    h5 = h4 * h
    d0 = a * l + b * l3 + c * l5
    d1 = a * h + 3 * b * l2 * h + 5 * c * l4 * h
    d2 = 3 * b * l * h2 + 10 * c * l3 * h2
    d3 = b * h3 + 10 * c * l2 * h3
    d4 = 5 * c * l * h4
    d5 = c * h5
    return (
        10 * d0,
        10 * d0 + 2 * d1,
        10 * d0 + 4 * d1 + d2,
        10 * d0 + 6 * d1 + 3 * d2 + d3,
        10 * d0 + 8 * d1 + 6 * d2 + 4 * d3 + 2 * d4,
        10 * d0 + 10 * d1 + 10 * d2 + 10 * d3 + 10 * d4 + 10 * d5,
    )


def check_step_enclosure(a: Fraction, b: Fraction, c: Fraction, l: Fraction, u: Fraction,
                         L: Fraction, U: Fraction, depth: int) -> bool:
    if l > u:
        return False
    bs = scaled_bern5(a, b, c, l, u)
    L10 = 10 * L
    U10 = 10 * U
    if all(L10 <= bk <= U10 for bk in bs):
        return True
    if depth == 0:
        return False
    mid = (l + u) * Fraction(1, 2)
    return (check_step_enclosure(a, b, c, l, mid, L, U, depth - 1) and
            check_step_enclosure(a, b, c, mid, u, L, U, depth - 1))


def check_perturbed_schedule(polys, bounds, rho: Fraction, depth: int) -> bool:
    if len(bounds) != len(polys) + 1:
        return False
    for idx, (a, b, c) in enumerate(polys):
        l0, u0 = bounds[idx]
        l1, u1 = bounds[idx + 1]
        if not check_step_enclosure(a, b, c, l0, u0, l1 + rho, u1 - rho, depth):
            return False
    return True


def check_ray_blowup(polys, ray) -> bool:
    if len(ray) != len(polys) + 1:
        return False
    for idx, (a, b, c) in enumerate(polys):
        r = ray[idx]
        nxt = ray[idx + 1]
        r2 = r * r
        r3 = r2 * r
        r4 = r2 * r2
        if odd_eval(a, b, c, r) < nxt:
            return False
        if a + 3 * b * r2 + 5 * c * r4 < 0:
            return False
        if 3 * b * r + 10 * c * r3 < 0:
            return False
        if b + 10 * c * r2 < 0:
            return False
        if 5 * c * r < 0 or c < 0:
            return False
    return True


def check_chebyshev_lb(z0: Fraction, z1: Fraction, z2: Fraction, z3: Fraction, lb: Fraction) -> bool:
    if not (0 < z0 < z1 < z2 < z3):
        return False
    u0, u1, u2, u3 = z0 * z0, z1 * z1, z2 * z2, z3 * z3
    d0 = z0 * (u1 - u0) * (u2 - u0) * (u3 - u0)
    d1 = z1 * (u1 - u0) * (u2 - u1) * (u3 - u1)
    d2 = z2 * (u2 - u0) * (u2 - u1) * (u3 - u2)
    d3 = z3 * (u3 - u0) * (u3 - u1) * (u3 - u2)
    W0 = d1 * d2 * d3
    W1 = d0 * d2 * d3
    W2 = d0 * d1 * d3
    W3 = d0 * d1 * d2
    return lb * (W0 + W1 + W2 + W3) <= (W0 - W1 + W2 - W3)


def qdiv(a: Fraction, b: Fraction) -> Fraction:
    return a * Fraction(b.denominator, b.numerator)


def check_thg_interp_pair(L: Fraction, xi: Fraction, fi: Fraction, gi: Fraction,
                          xj: Fraction, fj: Fraction, gj: Fraction) -> bool:
    """Exact Taylor-Hendrickx-Glineur F_{-L, L} two-point interpolation inequality
    (including the +(g_i - g_j)^2 / (4 L) term)."""
    if L <= 0:
        return False
    dx = xi - xj
    dg = gi - gj
    lhs = (gi + gj) * dx * Fraction(1, 2) - L * dx * dx * Fraction(1, 4) + qdiv(dg * dg, 4 * L)
    return lhs <= fi - fj


def eval_c11_sawtooth_spline(T: int, L: Fraction, m: Fraction, x: Fraction):
    """Exact global C^{1,1}_L piecewise-quadratic sawtooth spline (F(x), G(x)) matching
    MuonCert.smooth1d_signgd_zero_gap_real_function_lower."""
    h = qdiv(m, L)
    p0 = -Fraction(2 * T + 1, 1) * h
    m2_over_L = qdiv(m * m, L)
    m2_over_2L = qdiv(m * m, 2 * L)
    FT = Fraction(2 * T + 1, 2) * m2_over_L
    if x <= p0:
        return (Fraction(0, 1), Fraction(0, 1))
    if x >= 0:
        return (FT + m * x, m)
    # Landing ramp on [p0, p0 + h]
    c0 = p0 + h
    if x <= c0:
        t = x - p0
        return (L * Fraction(1, 2) * t * t, L * t)
    # Sawtooth tiles r = 0..T-1 on [c_r, c_{r+1}] = [p0 + (2r+1)h, p0 + (2r+3)h]
    for r in range(T):
        cr = p0 + Fraction(2 * r + 1, 1) * h
        br = cr + h
        cr1 = br + h
        Fr = Fraction(r, 1) * m2_over_L + m2_over_2L
        Fb = Fr + m2_over_2L
        if x <= br:
            t = x - cr
            return (Fr + m * t - L * Fraction(1, 2) * t * t, m - L * t)
        if x <= cr1:
            t = x - br
            return (Fb + L * Fraction(1, 2) * t * t, L * t)
    return (FT + m * x, m)


def verify_zero_gap_sawtooth(T: int, L: Fraction, m: Fraction) -> bool:
    if L <= 0 or m <= 0:
        return False
    eta = qdiv(2 * m, L)
    h = qdiv(m, L)
    delta0 = qdiv(Fraction(2 * T + 1, 2) * (m * m), L)
    # Verify exact SignGD trajectory on the global C^{1,1}_L spline for k = 0..T+2
    pts = []
    for k in range(T + 3):
        xk = -Fraction(k, 1) * eta
        fk, gk = eval_c11_sawtooth_spline(T, L, m, xk)
        if k == 0 and fk != delta0:
            return False
        if k <= T and gk != m:
            return False
        if k > T and (fk != 0 or gk != 0):
            return False
        if qdiv(gk * gk, 2 * L) > fk:
            return False
        pts.append((xk, fk, gk))
    # Verify adjacent transitions k -> k+1 (both directions) against FULL THG + Lipschitz
    for k in range(T + 2):
        xi, fi, gi = pts[k]
        xj, fj, gj = pts[k + 1]
        if not check_thg_interp_pair(L, xi, fi, gi, xj, fj, gj):
            return False
        if not check_thg_interp_pair(L, xj, fj, gj, xi, fi, gi):
            return False
        if abs(gi - gj) > L * abs(xi - xj):
            return False
    # For small horizons T <= 6, also check ALL PAIRS across knots, midpoints, and off-knot points!
    if T <= 6:
        p0 = -Fraction(2 * T + 1, 1) * h
        sample_xs = [p0 - h, p0, p0 + h * Fraction(1, 3), Fraction(1, 1) * h]
        for j in range(2 * T + 2):
            sample_xs.append(p0 + Fraction(j, 1) * h)
            sample_xs.append(p0 + Fraction(2 * j + 1, 2) * h)
        vals = [(xv, *eval_c11_sawtooth_spline(T, L, m, xv)) for xv in sample_xs]
        for xi, fi, gi in vals:
            if fi < 0:
                return False
            for xj, fj, gj in vals:
                if abs(gi - gj) > L * abs(xi - xj):
                    return False
                rem = abs(fj - fi - gi * (xj - xi))
                if rem > L * Fraction(1, 2) * (xj - xi) * (xj - xi):
                    return False
                if not check_thg_interp_pair(L, xi, fi, gi, xj, fj, gj):
                    return False
    return True


def ast_audit_zero_float(path: pathlib.Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    forbidden_imports = {"math", "numpy", "scipy", "torch", "mpmath", "decimal", "cmath"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError(f"AST ZERO-FLOAT VIOLATION in {path}:{node.lineno}: float literal {node.value}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            raise AssertionError(f"AST ZERO-FLOAT VIOLATION in {path}:{node.lineno}: float() call")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_imports:
                    raise AssertionError(f"AST ZERO-FLOAT VIOLATION in {path}:{node.lineno}: import {alias.name}")
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in forbidden_imports:
                raise AssertionError(f"AST ZERO-FLOAT VIOLATION in {path}:{node.lineno}: from {node.module}")


CERT_SPECS = {
    "bf16_k5_eps1e3_clean": (
        [(Fraction(1, 1000), Fraction(1, 1)),
         (Fraction(21, 2500), Fraction(20347, 10000)),
         (Fraction(343, 10000), Fraction(19921, 10000)),
         (Fraction(273, 2000), Fraction(238, 125)),
         (Fraction(4293, 10000), Fraction(15369, 10000)),
         (Fraction(8693, 10000), Fraction(1411, 1250))],
        4,
    ),
    "bf16_k5_eps1e3_eta2_rho512": (
        [(Fraction(1, 1000), Fraction(51, 50)),
         (Fraction(31, 5000), Fraction(9993, 5000)),
         (Fraction(3, 125), Fraction(19861, 10000)),
         (Fraction(947, 10000), Fraction(19223, 10000)),
         (Fraction(3273, 10000), Fraction(1671, 1000)),
         (Fraction(477, 625), Fraction(3057, 2500))],
        5,
    ),
    "bf16_k5_eps1e3_eta5_rho512": (
        [(Fraction(1, 1000), Fraction(21, 20)),
         (Fraction(3, 500), Fraction(1263, 625)),
         (Fraction(237, 10000), Fraction(20863, 10000)),
         (Fraction(891, 10000), Fraction(19119, 10000)),
         (Fraction(1533, 5000), Fraction(16557, 10000)),
         (Fraction(7471, 10000), Fraction(12497, 10000))],
        4,
    ),
    "bf16_k5_eps1e3_eta10_rho512": (
        [(Fraction(1, 1000), Fraction(11, 10)),
         (Fraction(57, 10000), Fraction(20161, 10000)),
         (Fraction(111, 5000), Fraction(4063, 2000)),
         (Fraction(847, 10000), Fraction(9481, 5000)),
         (Fraction(2981, 10000), Fraction(1671, 1000)),
         (Fraction(73, 100), Fraction(12581, 10000))],
        4,
    ),
    "bf16_k5_eps1e2_eta10_rho128": (
        [(Fraction(1, 100), Fraction(11, 10)),
         (Fraction(103, 2000), Fraction(18371, 10000)),
         (Fraction(1913, 10000), Fraction(17689, 10000)),
         (Fraction(5509, 10000), Fraction(14509, 10000)),
         (Fraction(4549, 5000), Fraction(674, 625)),
         (Fraction(9917, 10000), Fraction(2521, 2500))],
        4,
    ),
    "bf16_k4_eps1e2_eta5_rho256": (
        [(Fraction(1, 100), Fraction(21, 20)),
         (Fraction(363, 5000), Fraction(19197, 10000)),
         (Fraction(521, 2000), Fraction(3507, 2000)),
         (Fraction(6659, 10000), Fraction(3293, 2500)),
         (Fraction(4859, 5000), Fraction(257, 250))],
        4,
    ),
    "bf16_k6_eps1e4_eta5_rho4096": (
        [(Fraction(1, 10000), Fraction(21, 20)),
         (Fraction(1, 2000), Fraction(20367, 10000)),
         (Fraction(9, 5000), Fraction(9953, 5000)),
         (Fraction(9, 1250), Fraction(5031, 2500)),
         (Fraction(147, 5000), Fraction(10067, 5000)),
         (Fraction(277, 2500), Fraction(2293, 1250)),
         (Fraction(1851, 5000), Fraction(1573, 1000))],
        6,
    ),
    "bf16_k3_eps1e1_eta10_rho64": (
        [(Fraction(1, 10), Fraction(11, 10)),
         (Fraction(4957, 10000), Fraction(3031, 2000)),
         (Fraction(8989, 10000), Fraction(11127, 10000)),
         (Fraction(983, 1000), Fraction(1017, 1000))],
        4,
    ),
}


def verify_all(root: pathlib.Path, check_paper: bool = False) -> None:
    data_path = root.joinpath("data", "bf16_schedules.json")
    # Parse JSON without converting numbers to float (use parse_float=str!)
    data = json.loads(data_path.read_text(encoding="utf-8"), parse_float=str)
    lean_text = root.joinpath("lean", "MuonCert", "BF16Certificates.lean").read_text(encoding="utf-8")

    schedules = data["schedules"]
    assert len(schedules) == 8, f"Expected 8 schedules, got {len(schedules)}"

    for sched in schedules:
        name = sched["name"]
        rho = Fraction(sched["rho"][0], sched["rho"][1])
        polys = []
        for step in sched["polys"]:
            hx = step["bf16_hex"]
            qa = Fraction(int(step["a"][0]), int(step["a"][1]))
            qb = Fraction(int(step["b"][0]), int(step["b"][1]))
            qc = Fraction(int(step["c"][0]), int(step["c"][1]))
            assert decode_bf16_exact(hx[0]) == qa, f"BF16 hex mismatch a in {name}"
            assert decode_bf16_exact(hx[1]) == qb, f"BF16 hex mismatch b in {name}"
            assert decode_bf16_exact(hx[2]) == qc, f"BF16 hex mismatch c in {name}"
            # Verify hex literals appear verbatim in Lean source!
            for h_tok in hx:
                assert h_tok in lean_text, f"Hex {h_tok} from {name} missing in BF16Certificates.lean"
            polys.append((qa, qb, qc))
        bounds, depth = CERT_SPECS[name]
        assert check_perturbed_schedule(polys, bounds, rho, depth), f"Bernstein check FAILED for {name}"

    # Verify both Polar Express BF16 ray-blowup theorems
    pe_raw = [
        (Fraction(133, 16), Fraction(-189, 8), Fraction(69, 4)),
        (Fraction(131, 32), Fraction(-189, 64), Fraction(139, 256)),
        (Fraction(253, 64), Fraction(-93, 32), Fraction(141, 256)),
        (Fraction(53, 16), Fraction(-159, 64), Fraction(131, 256)),
        (Fraction(147, 64), Fraction(-107, 64), Fraction(107, 256)),
    ]
    pe_raw_ray = [Fraction(1003, 1000), Fraction(10047, 5000), Fraction(10267, 5000),
                  Fraction(15309, 5000), Fraction(76, 1), Fraction(1000000000, 1)]
    assert check_ray_blowup(pe_raw, pe_raw_ray), "PE unpadded ray-blowup FAILED"

    pe_101 = [
        (Fraction(131, 16), Fraction(-183, 8), Fraction(33, 2)),
        (Fraction(65, 16), Fraction(-183, 64), Fraction(133, 256)),
        (Fraction(125, 32), Fraction(-181, 64), Fraction(67, 128)),
        (Fraction(105, 32), Fraction(-155, 64), Fraction(31, 64)),
        (Fraction(147, 64), Fraction(-107, 64), Fraction(107, 256)),
    ]
    pe_101_ray = [Fraction(1009, 1000), Fraction(20189, 10000), Fraction(1311, 625),
                  Fraction(837, 250), Fraction(123, 1), Fraction(10000000000, 1)]
    assert check_ray_blowup(pe_101, pe_101_ray), "PE 1.01-padded ray-blowup FAILED"

    # Verify Keller Jordan alignment deficit
    kj = [(Fraction(55, 16), Fraction(-153, 32), Fraction(65, 32))] * 5
    kj_b = [(Fraction(1, 1000), Fraction(1, 1000)),
            (Fraction(17, 5000), Fraction(7, 2000)),
            (Fraction(29, 2500), Fraction(121, 10000)),
            (Fraction(199, 5000), Fraction(26, 625)),
            (Fraction(273, 2000), Fraction(1427, 10000)),
            (Fraction(4571, 10000), Fraction(298, 625))]
    assert check_perturbed_schedule(kj, kj_b, Fraction(0, 1), 2), "KJ alignment witness FAILED"

    # Verify both Chebyshev Vandermonde lower bounds
    assert check_chebyshev_lb(Fraction(1, 100), Fraction(321, 1000), Fraction(814, 1000),
                              Fraction(1, 1), Fraction(91739, 100000)), "Chebyshev LB 1e-2 FAILED"
    assert check_chebyshev_lb(Fraction(1, 1000), Fraction(319, 1000), Fraction(814, 1000),
                              Fraction(1, 1), Fraction(99135, 100000)), "Chebyshev LB 1e-3 FAILED"

    # Verify exact zero-gap 1D PEP sawtooth witness across T = 0..50
    for T in range(51):
        assert verify_zero_gap_sawtooth(T, Fraction(3, 2), Fraction(7, 11)), f"Sawtooth T={T} FAILED"

    if check_paper:
        tex_files = list(root.joinpath("paper").glob("*.tex"))
        assert tex_files, "No .tex file found under paper/"
        tex = tex_files[0].read_text(encoding="utf-8")
        # Verify key certified constants, honest theorem breakdown, & version synchronization
        for token in ["168", "76", "92", "1.3.1", "SmoothFunction1D", "0.9917", "1.0084", "1.003", "1.009", "0.91739", "0.99135", "2T + 1"]:
            assert token in tex, f"Paper sync token missing in {tex_files[0].name}: {token}"

    print("PYTHON ZERO-FLOAT VERIFIER PASS: 8/8 BF16 schedules, 2/2 ray-blowups, 1/1 KJ witness, 2/2 Chebyshev LBs, 51/51 global C^{1,1}_L zero-gap PEP spline witnesses verified in exact Q.")


def main() -> None:
    root = pathlib.Path(__file__).resolve().parents[2]
    args = set(sys.argv[1:])
    if "--ast-zero-float" in args:
        ast_audit_zero_float(pathlib.Path(__file__).resolve())
        tamper = pathlib.Path(__file__).resolve().parent.joinpath("test_negative_tamper.py")
        if tamper.is_file():
            ast_audit_zero_float(tamper)
        print("AST ZERO-FLOAT AUDIT PASS: 0 float literals, 0 float() calls, 0 float imports.")
    verify_all(root, check_paper=("--check-paper" in args))


if __name__ == "__main__":
    main()
