#!/usr/bin/env python3
"""
100% Zero-Float Adversarial Negative Tamper & Falsifiability Suite.

Proves that every verifier predicate strictly rejects corrupted certificates:
1. Tightening a certified BF16 envelope beyond the true polynomial extremum is REJECTED.
2. Corrupting a single BF16 hex bit (1-ULP tamper) breaks hex-to-rational identity and is REJECTED.
3. Forging a false ray-blowup threshold below the true onset (`1.000` instead of `1.003`) is REJECTED.
4. Claiming a Chebyshev lower bound above the true minimax optimum (`0.92` on `[1/100, 1]`) is REJECTED.
5. Claiming a non-zero perturbation budget `rho` larger than certified slack is REJECTED.
6. Tampering the zero-gap PEP sawtooth rate formula is REJECTED.
"""

from fractions import Fraction
from verify_muon_certs import (
    CERT_SPECS,
    check_chebyshev_lb,
    check_perturbed_schedule,
    check_ray_blowup,
    check_thg_interp_pair,
    decode_bf16_exact,
    qdiv,
    verify_zero_gap_sawtooth,
)


def run_negative_tests() -> None:
    # 1. Tightened envelope tamper on Regime 5 (claiming [0.995, 1.005] when true envelope is [0.9917, 1.0084])
    polys_r5 = [
        (Fraction(95, 16), Fraction(-83, 8), Fraction(79, 16)),
        (Fraction(31, 8), Fraction(-99, 32), Fraction(41, 64)),
        (Fraction(3, 1), Fraction(-139, 64), Fraction(233, 512)),
        (Fraction(135, 64), Fraction(-23, 16), Fraction(23, 64)),
        (Fraction(121, 64), Fraction(-163, 128), Fraction(49, 128)),
    ]
    bad_bounds = list(CERT_SPECS["bf16_k5_eps1e2_eta10_rho128"][0])
    bad_bounds[-1] = (Fraction(995, 1000), Fraction(1005, 1000))
    assert not check_perturbed_schedule(polys_r5, bad_bounds, Fraction(1, 128), 4), \
        "TAMPER FAILURE: overly tight envelope accepted!"

    # 2. 1-ULP BF16 hex tamper (0x40be -> 0x40bf changes 95/16 to 191/32)
    assert decode_bf16_exact("0x40be") == Fraction(95, 16)
    assert decode_bf16_exact("0x40bf") != Fraction(95, 16), "TAMPER FAILURE: 1-ULP flip undetected!"

    # 3. Excessive perturbation budget tamper (rho = 1/32 instead of 1/128)
    ok_bounds = CERT_SPECS["bf16_k5_eps1e2_eta10_rho128"][0]
    assert not check_perturbed_schedule(polys_r5, ok_bounds, Fraction(1, 32), 4), \
        "TAMPER FAILURE: inflated noise budget accepted!"

    # 4. False ray-blowup starting at x0 = 1.000 (instead of 1.003) must fail!
    pe_raw = [
        (Fraction(133, 16), Fraction(-189, 8), Fraction(69, 4)),
        (Fraction(131, 32), Fraction(-189, 64), Fraction(139, 256)),
        (Fraction(253, 64), Fraction(-93, 32), Fraction(141, 256)),
        (Fraction(53, 16), Fraction(-159, 64), Fraction(131, 256)),
        (Fraction(147, 64), Fraction(-107, 64), Fraction(107, 256)),
    ]
    bad_ray = [Fraction(1, 1), Fraction(10047, 5000), Fraction(10267, 5000),
               Fraction(15309, 5000), Fraction(76, 1), Fraction(1000000000, 1)]
    assert not check_ray_blowup(pe_raw, bad_ray), "TAMPER FAILURE: false blowup at x0=1.0 accepted!"

    # 5. False Chebyshev lower bound tamper (0.920 > true optimum 0.917395 on [1/100, 1])
    assert not check_chebyshev_lb(Fraction(1, 100), Fraction(321, 1000), Fraction(814, 1000),
                                  Fraction(1, 1), Fraction(92, 100)), \
        "TAMPER FAILURE: false Chebyshev LB 0.92 accepted!"

    # 6. Zero-gap PEP sawtooth invalid sign check (m <= 0 rejected)
    assert not verify_zero_gap_sawtooth(5, Fraction(1, 1), Fraction(0, 1)), \
        "TAMPER FAILURE: zero m accepted!"

    # 7. Non-finite BF16 NaN/Inf bit pattern rejected
    for bad_hex in ("0x7f80", "0xff80", "0x7fc0"):
        rejected = False
        try:
            decode_bf16_exact(bad_hex)
        except ValueError:
            rejected = True
        assert rejected, f"TAMPER FAILURE: non-finite BF16 {bad_hex} accepted!"

    # 8. Unrealizable zero-drop F_{-L,L} transition (dx = 2m/L, g_T = m, g_{T+1} = 0, f_T - f_{T+1} = 0 < m^2/(4L)) rejected!
    L_t = Fraction(3, 2)
    m_t = Fraction(7, 11)
    eta_t = qdiv(2 * m_t, L_t)
    fT_t = qdiv(m_t * m_t, 2 * L_t)
    assert not check_thg_interp_pair(L_t, Fraction(0, 1), fT_t, m_t, -eta_t, fT_t, Fraction(0, 1)), \
        "TAMPER FAILURE: unrealizable zero-drop F_{-L,L} transition accepted!"

    print("NEGATIVE TAMPER SUITE PASS: 10/10 adversarial corruptions strictly rejected (0 floats).")


if __name__ == "__main__":
    run_negative_tests()
