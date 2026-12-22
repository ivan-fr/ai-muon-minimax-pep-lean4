#!/usr/bin/env julia
#=
100% Zero-Float Pure-Stdlib Julia Exact-Rational (`Rational{BigInt}`) Independent Verifier
for Muon BF16 Schedules, Ray-Blowup Counterexamples, Chebyshev Lower Bounds, & Zero-Gap PEP.
Contains ZERO floating-point literals or float conversions.
=#

function decode_bf16_exact(hex_str::AbstractString)::Rational{BigInt}
    bits = parse(Int, replace(hex_str, "0x" => ""), base=16)
    @assert 0 <= bits < 65536 "BF16 out of u16 range"
    sign = ((bits >> 15) & 1) == 1 ? BigInt(-1) : BigInt(1)
    exp_bits = (bits >> 7) & 255
    frac = bits & 127
    @assert exp_bits != 255 "Non-finite BF16"
    if exp_bits == 0
        return frac == 0 ? Rational{BigInt}(0, 1) : Rational{BigInt}(sign * BigInt(frac), BigInt(1) << 133)
    end
    mant = sign * BigInt(128 + frac)
    exp2 = exp_bits - 134
    return exp2 >= 0 ? Rational{BigInt}(mant << exp2, 1) : Rational{BigInt}(mant, BigInt(1) << (-exp2))
end

function odd_eval(a::Rational{BigInt}, b::Rational{BigInt}, c::Rational{BigInt}, x::Rational{BigInt})
    x2 = x * x
    x3 = x2 * x
    x5 = x3 * x2
    return a * x + b * x3 + c * x5
end

function scaled_bern5(a, b, c, l, u)
    h = u - l
    l2 = l * l; l3 = l2 * l; l4 = l2 * l2; l5 = l4 * l
    h2 = h * h; h3 = h2 * h; h4 = h2 * h2; h5 = h4 * h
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
end

function check_step_enclosure(a, b, c, l, u, L, U, depth::Int)::Bool
    l > u && return false
    bs = scaled_bern5(a, b, c, l, u)
    L10 = 10 * L
    U10 = 10 * U
    all(bk -> L10 <= bk <= U10, bs) && return true
    depth == 0 && return false
    mid = (l + u) // 2
    return check_step_enclosure(a, b, c, l, mid, L, U, depth - 1) &&
           check_step_enclosure(a, b, c, mid, u, L, U, depth - 1)
end

function check_schedule(polys, bounds, rho, depth::Int)::Bool
    length(bounds) == length(polys) + 1 || return false
    for i in 1:length(polys)
        a, b, c = polys[i]
        l0, u0 = bounds[i]
        l1, u1 = bounds[i + 1]
        check_step_enclosure(a, b, c, l0, u0, l1 + rho, u1 - rho, depth) || return false
    end
    return true
end

function check_ray(polys, ray)::Bool
    for i in 1:length(polys)
        a, b, c = polys[i]
        r = ray[i]; nxt = ray[i + 1]
        r2 = r * r; r3 = r2 * r; r4 = r2 * r2
        odd_eval(a, b, c, r) >= nxt || return false
        a + 3 * b * r2 + 5 * c * r4 >= 0 || return false
        3 * b * r + 10 * c * r3 >= 0 || return false
        b + 10 * c * r2 >= 0 || return false
        5 * c * r >= 0 && c >= 0 || return false
    end
    return true
end

function check_cheb_lb(z0, z1, z2, z3, lb)::Bool
    u0 = z0*z0; u1 = z1*z1; u2 = z2*z2; u3 = z3*z3
    d0 = z0*(u1-u0)*(u2-u0)*(u3-u0)
    d1 = z1*(u1-u0)*(u2-u1)*(u3-u1)
    d2 = z2*(u2-u0)*(u2-u1)*(u3-u2)
    d3 = z3*(u3-u0)*(u3-u1)*(u3-u2)
    W0 = d1*d2*d3; W1 = d0*d2*d3; W2 = d0*d1*d3; W3 = d0*d1*d2
    return lb * (W0 + W1 + W2 + W3) <= (W0 - W1 + W2 - W3)
end

Q(n, d=1) = Rational{BigInt}(BigInt(n), BigInt(d))

# Verify 4 flagship BF16 schedules directly from hex encodings!
s_clean = [
    (decode_bf16_exact("0x4107"), decode_bf16_exact("0xc1bf"), decode_bf16_exact("0x418b")),
    (decode_bf16_exact("0x4083"), decode_bf16_exact("0xc036"), decode_bf16_exact("0x3f01")),
    (decode_bf16_exact("0x407f"), decode_bf16_exact("0xc038"), decode_bf16_exact("0x3f08")),
    (decode_bf16_exact("0x404c"), decode_bf16_exact("0xc012"), decode_bf16_exact("0x3ee5")),
    (decode_bf16_exact("0x4015"), decode_bf16_exact("0xbfdd"), decode_bf16_exact("0x3ee4")),
]
b_clean = [(Q(1,1000),Q(1,1)), (Q(21,2500),Q(20347,10000)), (Q(343,10000),Q(19921,10000)),
           (Q(273,2000),Q(238,125)), (Q(4293,10000),Q(15369,10000)), (Q(8693,10000),Q(1411,1250))]
@assert check_schedule(s_clean, b_clean, Q(0, 1), 4)

s_eta5 = [
    (decode_bf16_exact("0x40ff"), decode_bf16_exact("0xc1a3"), decode_bf16_exact("0x4152")),
    (decode_bf16_exact("0x4089"), decode_bf16_exact("0xc03e"), decode_bf16_exact("0x3f07")),
    (decode_bf16_exact("0x4076"), decode_bf16_exact("0xc024"), decode_bf16_exact("0x3ede")),
    (decode_bf16_exact("0x405f"), decode_bf16_exact("0xc024"), decode_bf16_exact("0x3f01")),
    (decode_bf16_exact("0x4028"), decode_bf16_exact("0xbffd"), decode_bf16_exact("0x3ef1")),
]
b_eta5 = [(Q(1,1000),Q(21,20)), (Q(3,500),Q(1263,625)), (Q(237,10000),Q(20863,10000)),
          (Q(891,10000),Q(19119,10000)), (Q(1533,5000),Q(16557,10000)), (Q(7471,10000),Q(12497,10000))]
@assert check_schedule(s_eta5, b_eta5, Q(1, 512), 4)

s_e2_10 = [
    (decode_bf16_exact("0x40be"), decode_bf16_exact("0xc126"), decode_bf16_exact("0x409e")),
    (decode_bf16_exact("0x4078"), decode_bf16_exact("0xc046"), decode_bf16_exact("0x3f24")),
    (decode_bf16_exact("0x4040"), decode_bf16_exact("0xc00b"), decode_bf16_exact("0x3ee9")),
    (decode_bf16_exact("0x4007"), decode_bf16_exact("0xbfb8"), decode_bf16_exact("0x3eb8")),
    (decode_bf16_exact("0x3ff2"), decode_bf16_exact("0xbfa3"), decode_bf16_exact("0x3ec4")),
]
b_e2_10 = [(Q(1,100),Q(11,10)), (Q(103,2000),Q(18371,10000)), (Q(1913,10000),Q(17689,10000)),
           (Q(5509,10000),Q(14509,10000)), (Q(4549,5000),Q(674,625)), (Q(9917,10000),Q(2521,2500))]
@assert check_schedule(s_e2_10, b_e2_10, Q(1, 128), 4)

s_k6 = [
    (decode_bf16_exact("0x40ff"), decode_bf16_exact("0xc1a0"), decode_bf16_exact("0x4149")),
    (decode_bf16_exact("0x4084"), decode_bf16_exact("0xc03a"), decode_bf16_exact("0x3f04")),
    (decode_bf16_exact("0x4085"), decode_bf16_exact("0xc03b"), decode_bf16_exact("0x3f09")),
    (decode_bf16_exact("0x4084"), decode_bf16_exact("0xc036"), decode_bf16_exact("0x3eff")),
    (decode_bf16_exact("0x4072"), decode_bf16_exact("0xc029"), decode_bf16_exact("0x3ef1")),
    (decode_bf16_exact("0x4058"), decode_bf16_exact("0xc025"), decode_bf16_exact("0x3f0a")),
]
b_k6 = [(Q(1,10000),Q(21,20)), (Q(1,2000),Q(20367,10000)), (Q(9,5000),Q(9953,5000)),
        (Q(9,1250),Q(5031,2500)), (Q(147,5000),Q(10067,5000)), (Q(277,2500),Q(2293,1250)),
        (Q(1851,5000),Q(1573,1000))]
@assert check_schedule(s_k6, b_k6, Q(1, 4096), 6)

# Verify Polar Express ray-blowups
pe_raw = [
    (Q(133,16), Q(-189,8), Q(69,4)), (Q(131,32), Q(-189,64), Q(139,256)),
    (Q(253,64), Q(-93,32), Q(141,256)), (Q(53,16), Q(-159,64), Q(131,256)),
    (Q(147,64), Q(-107,64), Q(107,256)),
]
@assert check_ray(pe_raw, [Q(1003,1000), Q(10047,5000), Q(10267,5000), Q(15309,5000), Q(76,1), Q(1000000000,1)])

pe_101 = [
    (Q(131,16), Q(-183,8), Q(33,2)), (Q(65,16), Q(-183,64), Q(133,256)),
    (Q(125,32), Q(-181,64), Q(67,128)), (Q(105,32), Q(-155,64), Q(31,64)),
    (Q(147,64), Q(-107,64), Q(107,256)),
]
@assert check_ray(pe_101, [Q(1009,1000), Q(20189,10000), Q(1311,625), Q(837,250), Q(123,1), Q(10000000000,1)])

# Verify Chebyshev Vandermonde lower bounds
@assert check_cheb_lb(Q(1,100), Q(321,1000), Q(814,1000), Q(1,1), Q(91739,100000))
@assert check_cheb_lb(Q(1,1000), Q(319,1000), Q(814,1000), Q(1,1), Q(99135,100000))

# Verify full Taylor-Hendrickx-Glineur C^{1,1}_L zero-gap sawtooth trajectory (f_k = 0 for k > T)
function check_thg_pair(L, xi, fi, gi, xj, fj, gj)::Bool
    dx = xi - xj
    dg = gi - gj
    lhs = (gi + gj) * dx // 2 - L * dx * dx // 4 + (dg * dg) // (4 * L)
    return lhs <= fi - fj
end

function verify_c11_sawtooth(T::Int, L, m)::Bool
    eta = 2 * m // L
    m2_L = (m * m) // L
    m2_2L = (m * m) // (2 * L)
    delta0 = Q(2 * T + 1, 2) * m2_L
    Q(T, 1) * m2_L + m2_2L == delta0 || return false
    for k in 0:(T + 2)
        xk = -Q(k, 1) * eta
        fk = k <= T ? Q(T - k, 1) * m2_L + m2_2L : Q(0, 1)
        gk = k <= T ? m : Q(0, 1)
        (gk * gk) // (2 * L) <= fk || return false
        xk1 = -Q(k + 1, 1) * eta
        fk1 = (k + 1) <= T ? Q(T - (k + 1), 1) * m2_L + m2_2L : Q(0, 1)
        gk1 = (k + 1) <= T ? m : Q(0, 1)
        check_thg_pair(L, xk, fk, gk, xk1, fk1, gk1) || return false
        check_thg_pair(L, xk1, fk1, gk1, xk, fk, gk) || return false
        abs(gk - gk1) <= L * abs(xk - xk1) || return false
    end
    return true
end

for T in 0:50
    @assert verify_c11_sawtooth(T, Q(3, 2), Q(7, 11)) "C^{1,1}_L sawtooth T=$T failed"
end

# Negative tamper checks
@assert !check_cheb_lb(Q(1,100), Q(321,1000), Q(814,1000), Q(1,1), Q(92,100))
let L = Q(3, 2), m = Q(7, 11), eta = 2 * m // L, fT = (m * m) // (2 * L)
    @assert !check_thg_pair(L, Q(0, 1), fT, m, -eta, fT, Q(0, 1))
end

println("JULIA ZERO-FLOAT VERIFIER PASS: BF16 hex schedules, Bernstein enclosures, 2/2 ray-blowups, 2/2 Chebyshev LBs, 51/51 C^{1,1}_L zero-gap PEP trajectories & 2/2 negative tampers verified in exact Rational{BigInt}.")
flush(stdout)
