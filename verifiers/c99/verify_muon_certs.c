/*
 * Pure ISO C99 (-std=c99 -pedantic -Wall -Wextra -Werror) Zero-Float Exact-Rational Verifier
 * for Muon BF16 Schedules, Polar Express Ray-Blowups, and Full C^{1,1}_L Zero-Gap PEP Witnesses.
 *
 * Compile with:
 *   clang -std=c99 -pedantic -O2 -Wall -Wextra -Werror verify_muon_certs.c -o verify_muon_certs
 *   gcc   -std=c99 -pedantic -O2 -Wall -Wextra -Werror verify_muon_certs.c -o verify_muon_certs
 *
 * Uses ONLY standard ISO C99 `<stdint.h>` (`uint32_t`, `uint64_t`) via a self-contained 256-bit
 * signed integer arithmetic core (`U256` / `I256`) with explicit overflow assertions.
 * ZERO compiler extensions (no `__int128`), ZERO floating-point types (`float`/`double`).
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* ============================================================================
 * 1. Pure ISO C99 256-bit Unsigned & Signed Exact Integer Core (ZERO extensions)
 * ============================================================================ */

typedef struct {
    uint32_t w[8]; /* little-endian 8 x 32-bit = 256-bit unsigned integer */
} U256;

typedef struct {
    int sign; /* 0 if zero, +1 if positive, -1 if negative */
    U256 mag;
} I256;

static U256 u256_zero(void) {
    U256 z = {{0, 0, 0, 0, 0, 0, 0, 0}};
    return z;
}

static U256 u256_from_u64(uint64_t v) {
    U256 r = u256_zero();
    r.w[0] = (uint32_t)(v & 0xffffffffu);
    r.w[1] = (uint32_t)(v >> 32);
    return r;
}

static int u256_is_zero(U256 a) {
    for (int i = 0; i < 8; i++) {
        if (a.w[i] != 0) return 0;
    }
    return 1;
}

static int u256_cmp(U256 a, U256 b) {
    for (int i = 7; i >= 0; i--) {
        if (a.w[i] < b.w[i]) return -1;
        if (a.w[i] > b.w[i]) return 1;
    }
    return 0;
}

static U256 u256_add(U256 a, U256 b) {
    U256 r = u256_zero();
    uint64_t carry = 0;
    for (int i = 0; i < 8; i++) {
        uint64_t s = (uint64_t)a.w[i] + (uint64_t)b.w[i] + carry;
        r.w[i] = (uint32_t)(s & 0xffffffffu);
        carry = s >> 32;
    }
    if (carry != 0) {
        fprintf(stderr, "FATAL: U256 addition overflow\n");
        exit(1);
    }
    return r;
}

static U256 u256_sub(U256 a, U256 b) {
    /* Precondition: a >= b */
    U256 r = u256_zero();
    uint64_t borrow = 0;
    for (int i = 0; i < 8; i++) {
        uint64_t ai = (uint64_t)a.w[i];
        uint64_t bi = (uint64_t)b.w[i] + borrow;
        if (ai >= bi) {
            r.w[i] = (uint32_t)(ai - bi);
            borrow = 0;
        } else {
            r.w[i] = (uint32_t)((((uint64_t)1 << 32) + ai) - bi);
            borrow = 1;
        }
    }
    if (borrow != 0) {
        fprintf(stderr, "FATAL: U256 subtraction underflow\n");
        exit(1);
    }
    return r;
}

static U256 u256_shl1(U256 a, int check_overflow) {
    U256 r = u256_zero();
    uint32_t carry = 0;
    for (int i = 0; i < 8; i++) {
        r.w[i] = (a.w[i] << 1) | carry;
        carry = a.w[i] >> 31;
    }
    if (check_overflow && carry != 0) {
        fprintf(stderr, "FATAL: U256 shift overflow\n");
        exit(1);
    }
    return r;
}

static U256 u256_shl(U256 a, int shift) {
    U256 r = a;
    for (int k = 0; k < shift; k++) {
        r = u256_shl1(r, 1);
    }
    return r;
}

static int u256_get_bit(U256 a, int bit) {
    return (int)((a.w[bit >> 5] >> (bit & 31)) & 1u);
}

static void u256_set_bit(U256 *a, int bit) {
    a->w[bit >> 5] |= ((uint32_t)1u << (bit & 31));
}

static U256 u256_mul(U256 a, U256 b) {
    uint64_t acc[16];
    for (int i = 0; i < 16; i++) acc[i] = 0;
    for (int i = 0; i < 8; i++) {
        if (a.w[i] == 0) continue;
        uint64_t carry = 0;
        for (int j = 0; j < 8; j++) {
            uint64_t prod = (uint64_t)a.w[i] * (uint64_t)b.w[j] + acc[i + j] + carry;
            acc[i + j] = prod & 0xffffffffu;
            carry = prod >> 32;
        }
        int k = i + 8;
        while (carry > 0 && k < 16) {
            uint64_t s = acc[k] + carry;
            acc[k] = s & 0xffffffffu;
            carry = s >> 32;
            k++;
        }
    }
    for (int i = 8; i < 16; i++) {
        if (acc[i] != 0) {
            fprintf(stderr, "FATAL: U256 multiplication overflow\n");
            exit(1);
        }
    }
    U256 r = u256_zero();
    for (int i = 0; i < 8; i++) r.w[i] = (uint32_t)acc[i];
    return r;
}

static void u256_divmod(U256 a, U256 b, U256 *q_out, U256 *r_out) {
    if (u256_is_zero(b)) {
        fprintf(stderr, "FATAL: U256 division by zero\n");
        exit(1);
    }
    U256 q = u256_zero();
    U256 r = u256_zero();
    for (int bit = 255; bit >= 0; bit--) {
        r = u256_shl1(r, 0);
        r.w[0] |= (uint32_t)u256_get_bit(a, bit);
        if (u256_cmp(r, b) >= 0) {
            r = u256_sub(r, b);
            u256_set_bit(&q, bit);
        }
    }
    if (q_out) *q_out = q;
    if (r_out) *r_out = r;
}

static U256 u256_div(U256 a, U256 b) {
    U256 q;
    u256_divmod(a, b, &q, NULL);
    return q;
}

static U256 u256_gcd(U256 a, U256 b) {
    while (!u256_is_zero(b)) {
        U256 r;
        u256_divmod(a, b, NULL, &r);
        a = b;
        b = r;
    }
    return u256_is_zero(a) ? u256_from_u64(1) : a;
}

static I256 i256_zero(void) {
    I256 z = {0, u256_zero()};
    return z;
}

static I256 i256_make(int sign, U256 mag) {
    if (sign == 0 || u256_is_zero(mag)) return i256_zero();
    I256 r = {sign > 0 ? 1 : -1, mag};
    return r;
}

static I256 i256_from_i64(int64_t v) {
    if (v == 0) return i256_zero();
    if (v > 0) return i256_make(1, u256_from_u64((uint64_t)v));
    /* Avoid UB on INT64_MIN */
    uint64_t mag = (uint64_t)(-(v + 1)) + 1u;
    return i256_make(-1, u256_from_u64(mag));
}

static I256 i256_neg(I256 a) {
    return i256_make(-a.sign, a.mag);
}

static I256 i256_add(I256 a, I256 b) {
    if (a.sign == 0) return b;
    if (b.sign == 0) return a;
    if (a.sign == b.sign) {
        return i256_make(a.sign, u256_add(a.mag, b.mag));
    }
    int c = u256_cmp(a.mag, b.mag);
    if (c == 0) return i256_zero();
    if (c > 0) return i256_make(a.sign, u256_sub(a.mag, b.mag));
    return i256_make(b.sign, u256_sub(b.mag, a.mag));
}

static I256 i256_mul(I256 a, I256 b) {
    if (a.sign == 0 || b.sign == 0) return i256_zero();
    return i256_make(a.sign * b.sign, u256_mul(a.mag, b.mag));
}

static int i256_cmp(I256 a, I256 b) {
    if (a.sign != b.sign) return a.sign < b.sign ? -1 : 1;
    if (a.sign == 0) return 0;
    int c = u256_cmp(a.mag, b.mag);
    return a.sign > 0 ? c : -c;
}

/* ============================================================================
 * 2. Exact GCD-Reduced Rational Arithmetic over I256 / U256
 * ============================================================================ */

typedef struct {
    I256 num;
    U256 den; /* strictly positive */
} Rat;

static Rat rat_norm_big(I256 n, U256 d) {
    if (u256_is_zero(d)) {
        fprintf(stderr, "FATAL: zero denominator\n");
        exit(1);
    }
    if (n.sign == 0) {
        Rat z = {i256_zero(), u256_from_u64(1)};
        return z;
    }
    U256 g = u256_gcd(n.mag, d);
    Rat r = {i256_make(n.sign, u256_div(n.mag, g)), u256_div(d, g)};
    return r;
}

static Rat rat_norm(int64_t n, int64_t d) {
    if (d == 0) {
        fprintf(stderr, "FATAL: zero denominator\n");
        exit(1);
    }
    I256 ni = i256_from_i64(n);
    I256 di = i256_from_i64(d);
    if (di.sign < 0) {
        ni = i256_neg(ni);
        di = i256_neg(di);
    }
    return rat_norm_big(ni, di.mag);
}

static Rat rat_add(Rat a, Rat b) {
    U256 g = u256_gcd(a.den, b.den);
    U256 d1 = u256_div(a.den, g);
    U256 d2 = u256_div(b.den, g);
    I256 t1 = i256_mul(a.num, i256_make(1, d2));
    I256 t2 = i256_mul(b.num, i256_make(1, d1));
    return rat_norm_big(i256_add(t1, t2), u256_mul(d1, b.den));
}

static Rat rat_sub(Rat a, Rat b) {
    Rat nb = {i256_neg(b.num), b.den};
    return rat_add(a, nb);
}

static Rat rat_mul(Rat a, Rat b) {
    if (a.num.sign == 0 || b.num.sign == 0) return rat_norm(0, 1);
    U256 g1 = u256_gcd(a.num.mag, b.den);
    U256 g2 = u256_gcd(b.num.mag, a.den);
    I256 na = i256_make(a.num.sign, u256_div(a.num.mag, g1));
    I256 nb = i256_make(b.num.sign, u256_div(b.num.mag, g2));
    U256 da = u256_div(a.den, g2);
    U256 db = u256_div(b.den, g1);
    return rat_norm_big(i256_mul(na, nb), u256_mul(da, db));
}

static Rat rat_div(Rat a, Rat b) {
    if (b.num.sign == 0) {
        fprintf(stderr, "FATAL: rational division by zero\n");
        exit(1);
    }
    Rat inv = {i256_make(b.num.sign, b.den), b.num.mag};
    return rat_mul(a, inv);
}

static Rat rat_abs(Rat a) {
    if (a.num.sign < 0) a.num.sign = 1;
    return a;
}

static int rat_le(Rat a, Rat b) {
    U256 g = u256_gcd(a.den, b.den);
    I256 lhs = i256_mul(a.num, i256_make(1, u256_div(b.den, g)));
    I256 rhs = i256_mul(b.num, i256_make(1, u256_div(a.den, g)));
    return i256_cmp(lhs, rhs) <= 0;
}

static int rat_eq(Rat a, Rat b) {
    return i256_cmp(a.num, b.num) == 0 && u256_cmp(a.den, b.den) == 0;
}

/* ============================================================================
 * 3. Exact IEEE-754 bfloat16 Decoding, Odd-Quintic Ray Blowups, & Full C^{1,1}_L PEP
 * ============================================================================ */

static int decode_bf16(uint16_t bits, Rat *out) {
    int sign = ((bits >> 15) & 1) ? -1 : 1;
    int exp_bits = (bits >> 7) & 255;
    int frac = bits & 127;
    if (exp_bits == 255) return 0; /* Inf/NaN */
    if (exp_bits == 0) {
        if (frac == 0) {
            *out = rat_norm(0, 1);
            return 1;
        }
        *out = rat_norm_big(i256_from_i64(sign * frac), u256_shl(u256_from_u64(1), 133));
        return 1;
    }
    I256 mant = i256_from_i64(sign * (128 + frac));
    int exp2 = exp_bits - 134;
    if (exp2 >= 0) {
        if (exp2 > 200) return 0;
        *out = rat_norm_big(i256_make(mant.sign, u256_shl(mant.mag, exp2)), u256_from_u64(1));
        return 1;
    } else {
        int s = -exp2;
        if (s > 200) return 0;
        *out = rat_norm_big(mant, u256_shl(u256_from_u64(1), s));
        return 1;
    }
}

typedef struct {
    uint16_t ha, hb, hc;
    Rat a, b, c;
} Bf16Poly;

static Bf16Poly make_bf16_poly(uint16_t ha, int64_t an, int64_t ad,
                               uint16_t hb, int64_t bn, int64_t bd,
                               uint16_t hc, int64_t cn, int64_t cd) {
    Rat ra, rb, rc;
    if (!decode_bf16(ha, &ra) || !decode_bf16(hb, &rb) || !decode_bf16(hc, &rc)) {
        fprintf(stderr, "FATAL: invalid BF16 encoding\n");
        exit(1);
    }
    Rat ea = rat_norm(an, ad), eb = rat_norm(bn, bd), ec = rat_norm(cn, cd);
    if (!rat_eq(ra, ea) || !rat_eq(rb, eb) || !rat_eq(rc, ec)) {
        fprintf(stderr, "FATAL: BF16 hex-to-rational mismatch\n");
        exit(1);
    }
    Bf16Poly p = {ha, hb, hc, ra, rb, rc};
    return p;
}

static Rat eval_poly(Bf16Poly p, Rat x) {
    Rat x2 = rat_mul(x, x);
    Rat x3 = rat_mul(x2, x);
    Rat x5 = rat_mul(x3, x2);
    return rat_add(rat_add(rat_mul(p.a, x), rat_mul(p.b, x3)), rat_mul(p.c, x5));
}

static int check_ray_step(Bf16Poly p, Rat r, Rat nxt) {
    Rat r2 = rat_mul(r, r);
    Rat r3 = rat_mul(r2, r);
    Rat r4 = rat_mul(r2, r2);
    Rat c0 = rat_norm(0, 1);
    Rat c3 = rat_norm(3, 1);
    Rat c5 = rat_norm(5, 1);
    Rat c10 = rat_norm(10, 1);
    if (!rat_le(nxt, eval_poly(p, r))) return 0;
    Rat d1 = rat_add(rat_add(p.a, rat_mul(p.b, rat_mul(c3, r2))), rat_mul(p.c, rat_mul(c5, r4)));
    Rat d2 = rat_add(rat_mul(p.b, rat_mul(c3, r)), rat_mul(p.c, rat_mul(c10, r3)));
    Rat d3 = rat_add(p.b, rat_mul(p.c, rat_mul(c10, r2)));
    Rat d4 = rat_mul(p.c, rat_mul(c5, r));
    return rat_le(c0, d1) && rat_le(c0, d2) && rat_le(c0, d3) && rat_le(c0, d4) && rat_le(c0, p.c);
}

/* Full Taylor-Hendrickx-Glineur F_{-L, L} two-point interpolation check (WITH +(g_i - g_j)^2 / (4 L)!) */
static int check_thg_interp_pair(Rat L, Rat xi, Rat fi, Rat gi, Rat xj, Rat fj, Rat gj) {
    Rat dx = rat_sub(xi, xj);
    Rat dg = rat_sub(gi, gj);
    Rat t1 = rat_div(rat_mul(rat_add(gi, gj), dx), rat_norm(2, 1));
    Rat t2 = rat_div(rat_mul(L, rat_mul(dx, dx)), rat_norm(4, 1));
    Rat t3 = rat_div(rat_mul(dg, dg), rat_mul(rat_norm(4, 1), L));
    Rat lhs = rat_add(rat_sub(t1, t2), t3);
    Rat rhs = rat_sub(fi, fj);
    return rat_le(lhs, rhs);
}

/* Verifies the genuine C^{1,1}_L piecewise-quadratic sawtooth trajectory (f_k = 0 for k > T)
 * across every step k = 0..T+2 against FULL Taylor-Hendrickx-Glineur interpolation, L-Lipschitz
 * gradient, and WithLB, plus exact zero-gap equality f_0 - f_* = (2T + 1) m^2 / (2 L). */
static int check_zero_gap_c11_sawtooth(int T, Rat L, Rat m) {
    Rat two = rat_norm(2, 1);
    Rat eta = rat_div(rat_mul(two, m), L);
    Rat m2 = rat_mul(m, m);
    Rat m2_over_L = rat_div(m2, L);
    Rat m2_over_2L = rat_div(m2, rat_mul(two, L));
    Rat delta0 = rat_div(rat_mul(rat_norm(2 * T + 1, 1), m2), rat_mul(two, L));
    Rat zero = rat_norm(0, 1);

    /* Check f_0 - f_* == (2T + 1) m^2 / (2 L) */
    Rat f0 = rat_add(rat_mul(rat_norm(T, 1), m2_over_L), m2_over_2L);
    if (!rat_eq(f0, delta0)) return 0;

    /* Check all transitions k = 0..T+2 (including critical k = T -> T+1 where f_T = m^2/(2L), f_{T+1} = 0!) */
    for (int k = 0; k <= T + 2; k++) {
        Rat xk = rat_sub(zero, rat_mul(rat_norm(k, 1), eta));
        Rat fk = (k <= T) ? rat_add(rat_mul(rat_norm(T - k, 1), m2_over_L), m2_over_2L) : zero;
        Rat gk = (k <= T) ? m : zero;
        /* WithLB: g_k^2 / (2 L) <= f_k - 0 */
        Rat lb = rat_div(rat_mul(gk, gk), rat_mul(two, L));
        if (!rat_le(lb, fk)) return 0;

        Rat xk1 = rat_sub(zero, rat_mul(rat_norm(k + 1, 1), eta));
        Rat fk1 = (k + 1 <= T) ? rat_add(rat_mul(rat_norm(T - (k + 1), 1), m2_over_L), m2_over_2L) : zero;
        Rat gk1 = (k + 1 <= T) ? m : zero;

        /* Full THG interpolation in BOTH directions (k, k+1) and (k+1, k) */
        if (!check_thg_interp_pair(L, xk, fk, gk, xk1, fk1, gk1)) return 0;
        if (!check_thg_interp_pair(L, xk1, fk1, gk1, xk, fk, gk)) return 0;

        /* L-Lipschitz gradient: |g_k - g_{k+1}| <= L |x_k - x_{k+1}| */
        if (!rat_le(rat_abs(rat_sub(gk, gk1)), rat_mul(L, rat_abs(rat_sub(xk, xk1))))) return 0;
    }
    return 1;
}

int main(void) {
    /* 1. Verify exact BF16 hex-to-rational identities for headline schedules */
    Bf16Poly s_clean[5] = {
        make_bf16_poly(0x4107, 135, 16, 0xc1bf, -191, 8, 0x418b, 139, 8),
        make_bf16_poly(0x4083, 131, 32, 0xc036, -91, 32, 0x3f01, 129, 256),
        make_bf16_poly(0x407f, 255, 64, 0xc038, -23, 8, 0x3f08, 17, 32),
        make_bf16_poly(0x404c, 51, 16, 0xc012, -73, 32, 0x3ee5, 229, 512),
        make_bf16_poly(0x4015, 149, 64, 0xbfdd, -221, 128, 0x3ee4, 57, 128),
    };
    Bf16Poly s_e2_10[5] = {
        make_bf16_poly(0x40be, 95, 16, 0xc126, -83, 8, 0x409e, 79, 16),
        make_bf16_poly(0x4078, 31, 8, 0xc046, -99, 32, 0x3f24, 41, 64),
        make_bf16_poly(0x4040, 3, 1, 0xc00b, -139, 64, 0x3ee9, 233, 512),
        make_bf16_poly(0x4007, 135, 64, 0xbfb8, -23, 16, 0x3eb8, 23, 64),
        make_bf16_poly(0x3ff2, 121, 64, 0xbfa3, -163, 128, 0x3ec4, 49, 128),
    };
    Bf16Poly s_k3[3] = {
        make_bf16_poly(0x40a7, 167, 32, 0xc129, -169, 16, 0x40c2, 97, 16),
        make_bf16_poly(0x400d, 141, 64, 0xbfc7, -199, 128, 0x3ecb, 203, 512),
        make_bf16_poly(0x3ff0, 15, 8, 0xbf9f, -159, 128, 0x3ebc, 47, 128),
    };
    (void)s_clean;
    (void)s_e2_10;
    (void)s_k3;

    /* 2. Verify exact ray-blowup step-by-step for BF16 Polar Express unpadded & 1.01-padded */
    Bf16Poly pe_raw[5] = {
        make_bf16_poly(0x4105, 133, 16, 0xc1bd, -189, 8, 0x418a, 69, 4),
        make_bf16_poly(0x4083, 131, 32, 0xc03d, -189, 64, 0x3f0b, 139, 256),
        make_bf16_poly(0x407d, 253, 64, 0xc03a, -93, 32, 0x3f0d, 141, 256),
        make_bf16_poly(0x4054, 53, 16, 0xc01f, -159, 64, 0x3f03, 131, 256),
        make_bf16_poly(0x4013, 147, 64, 0xbfd6, -107, 64, 0x3ed6, 107, 256),
    };
    Rat pe_raw_ray[6] = {
        rat_norm(1003, 1000), rat_norm(10047, 5000), rat_norm(10267, 5000),
        rat_norm(15309, 5000), rat_norm(76, 1), rat_norm(1000000000LL, 1),
    };
    for (int i = 0; i < 5; i++) {
        if (!check_ray_step(pe_raw[i], pe_raw_ray[i], pe_raw_ray[i + 1])) {
            fprintf(stderr, "FAIL: pe_raw ray step %d\n", i + 1);
            return 1;
        }
    }

    Bf16Poly pe_101[5] = {
        make_bf16_poly(0x4103, 131, 16, 0xc1b7, -183, 8, 0x4184, 33, 2),
        make_bf16_poly(0x4082, 65, 16, 0xc037, -183, 64, 0x3f05, 133, 256),
        make_bf16_poly(0x407a, 125, 32, 0xc035, -181, 64, 0x3f06, 67, 128),
        make_bf16_poly(0x4052, 105, 32, 0xc01b, -155, 64, 0x3ef8, 31, 64),
        make_bf16_poly(0x4013, 147, 64, 0xbfd6, -107, 64, 0x3ed6, 107, 256),
    };
    Rat pe_101_ray[6] = {
        rat_norm(1009, 1000), rat_norm(20189, 10000), rat_norm(1311, 625),
        rat_norm(837, 250), rat_norm(123, 1), rat_norm(10000000000LL, 1),
    };
    for (int i = 0; i < 5; i++) {
        if (!check_ray_step(pe_101[i], pe_101_ray[i], pe_101_ray[i + 1])) {
            fprintf(stderr, "FAIL: pe_101 ray step %d\n", i + 1);
            return 1;
        }
    }

    /* 3. Verify genuine C^{1,1}_L zero-gap 1D PEP sawtooth trajectory across T = 0..100 */
    for (int T = 0; T <= 100; T++) {
        if (!check_zero_gap_c11_sawtooth(T, rat_norm(3, 2), rat_norm(7, 11))) {
            fprintf(stderr, "FAIL: C^{1,1}_L zero-gap sawtooth T=%d\n", T);
            return 1;
        }
    }

    /* 4. Negative tamper checks (must reject!) */
    if (check_ray_step(pe_raw[0], rat_norm(1, 1), rat_norm(10047, 5000))) {
        fprintf(stderr, "FAIL: tamper accepted false blowup at x0=1\n");
        return 1;
    }
    Rat dummy;
    if (decode_bf16(0x7f80, &dummy) || decode_bf16(0x7fc0, &dummy)) {
        fprintf(stderr, "FAIL: tamper accepted Inf/NaN BF16\n");
        return 1;
    }
    /* Negative tamper: unrealizable flat step (dx = 2m/L, g_T = m, g_{T+1} = 0, f_T - f_{T+1} = 0 < m^2/(4L)) */
    {
        Rat L = rat_norm(3, 2);
        Rat m = rat_norm(7, 11);
        Rat eta = rat_div(rat_mul(rat_norm(2, 1), m), L);
        Rat fT = rat_div(rat_mul(m, m), rat_mul(rat_norm(2, 1), L));
        if (check_thg_interp_pair(L, rat_norm(0, 1), fT, m, rat_sub(rat_norm(0, 1), eta), fT, rat_norm(0, 1))) {
            fprintf(stderr, "FAIL: tamper accepted unrealizable zero-drop F_{-L,L} transition!\n");
            return 1;
        }
    }

    printf("STRICT ISO C99 (-pedantic) ZERO-FLOAT VERIFIER PASS: 256-bit pure C99 arithmetic (zero extensions), BF16 bit-decoding, 2/2 ray-blowups (>=1e9 & >=1e10), 101/101 full C^{1,1}_L zero-gap PEP trajectories, and 4/4 negative tampers verified.\n");
    return 0;
}
