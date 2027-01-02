//! Exact 512-bit unsigned integer and Spark Decimal128 arithmetic helpers.

use std::cmp::Ordering;

use super::arith::ArithKind;
use super::raise_error::decimal_str_param;

/// Maximum unscaled magnitude `10^p - 1` for `Decimal(p, s)` with `p` in `0..=38`.
pub(super) const MAX_DECIMAL_U128: [u128; 39] = {
    let mut table = [0u128; 39];
    let mut pow = 1u128;
    let mut i = 1;
    while i <= 38 {
        pow *= 10;
        table[i] = pow - 1;
        i += 1;
    }
    table
};

/// Powers of 10 `10^k` for `k` in `0..=38`.
pub(super) const POW10_I128: [i128; 39] = {
    let mut table = [1i128; 39];
    let mut pow = 1i128;
    let mut i = 1;
    while i <= 38 {
        pow *= 10;
        table[i] = pow;
        i += 1;
    }
    table
};


// ---------------------------------------------------------------------------
// Exact 512-bit unsigned integer helpers for Spark Decimal arithmetic
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(super) struct U512([u64; 8]);

impl U512 {
    pub(super) const ZERO: Self = Self([0; 8]);
    pub(super) const ONE: Self = Self([1, 0, 0, 0, 0, 0, 0, 0]);

    #[inline]
    pub(super) fn from_u128(v: u128) -> Self {
        Self([v as u64, (v >> 64) as u64, 0, 0, 0, 0, 0, 0])
    }

    #[inline]
    pub(super) fn to_u128(self) -> Option<u128> {
        if self.0[2..].iter().any(|&w| w != 0) {
            return None;
        }
        Some(u128::from(self.0[0]) | (u128::from(self.0[1]) << 64))
    }

    #[inline]
    pub(super) fn is_zero(self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }

    pub(super) fn cmp_val(self, other: Self) -> Ordering {
        for i in (0..8).rev() {
            match self.0[i].cmp(&other.0[i]) {
                Ordering::Equal => continue,
                ord => return ord,
            }
        }
        Ordering::Equal
    }

    fn add(self, other: Self) -> Self {
        let mut out = [0u64; 8];
        let mut carry = 0u128;
        for i in 0..8 {
            let sum = u128::from(self.0[i]) + u128::from(other.0[i]) + carry;
            out[i] = sum as u64;
            carry = sum >> 64;
        }
        Self(out)
    }

    fn sub(self, other: Self) -> Self {
        let mut out = [0u64; 8];
        let mut borrow = 0u128;
        for i in 0..8 {
            let a = u128::from(self.0[i]);
            let b = u128::from(other.0[i]) + borrow;
            if a >= b {
                out[i] = (a - b) as u64;
                borrow = 0;
            } else {
                out[i] = ((1u128 << 64) + a - b) as u64;
                borrow = 1;
            }
        }
        Self(out)
    }

    pub(super) fn mul_u64(self, rhs: u64) -> Self {
        let mut out = [0u64; 8];
        let mut carry = 0u128;
        let rhs = u128::from(rhs);
        for i in 0..8 {
            let prod = u128::from(self.0[i]) * rhs + carry;
            out[i] = prod as u64;
            carry = prod >> 64;
        }
        Self(out)
    }

    pub(super) fn mul_u128(self, rhs: u128) -> Self {
        let lo = rhs as u64;
        let hi = (rhs >> 64) as u64;
        let p_lo = self.mul_u64(lo);
        if hi == 0 {
            return p_lo;
        }
        let p_hi = self.mul_u64(hi);
        let mut shifted = [0u64; 8];
        shifted[1..8].copy_from_slice(&p_hi.0[0..7]);
        p_lo.add(Self(shifted))
    }

    pub(super) fn mul_pow10(mut self, mut exp: u32) -> Self {
        const TEN_19: u64 = 10_000_000_000_000_000_000;
        while exp >= 19 {
            self = self.mul_u64(TEN_19);
            exp -= 19;
        }
        if exp > 0 {
            self = self.mul_u64(10u64.pow(exp));
        }
        self
    }

    pub(super) fn pow10(exp: u32) -> Self {
        Self::ONE.mul_pow10(exp)
    }

    pub(super) fn div_rem_u64(self, rhs: u64) -> (Self, u64) {
        let mut q = [0u64; 8];
        let mut rem = 0u128;
        let den = u128::from(rhs);
        for i in (0..8).rev() {
            let cur = (rem << 64) | u128::from(self.0[i]);
            q[i] = (cur / den) as u64;
            rem = cur % den;
        }
        (Self(q), rem as u64)
    }

    /// Strips trailing base-10 zeros (matching Java `BigDecimal.divideToIntegralValue`
    /// stripping trailing zeros before checking `MathContext(39)` precision).
    fn strip_trailing_zeros(mut self) -> Self {
        if self.is_zero() {
            return self;
        }
        loop {
            let (q, rem) = self.div_rem_u64(10);
            if rem != 0 {
                return self;
            }
            self = q;
        }
    }

    #[inline]
    fn bit_len(self) -> usize {
        for i in (0..8).rev() {
            if self.0[i] != 0 {
                return i * 64 + (64 - self.0[i].leading_zeros() as usize);
            }
        }
        0
    }

    #[inline]
    fn bit(self, idx: usize) -> u64 {
        (self.0[idx / 64] >> (idx % 64)) & 1
    }

    #[inline]
    fn set_bit(&mut self, idx: usize) {
        self.0[idx / 64] |= 1u64 << (idx % 64);
    }

    #[inline]
    fn shl1(self) -> Self {
        let mut out = [0u64; 8];
        let mut carry = 0u64;
        for i in 0..8 {
            out[i] = (self.0[i] << 1) | carry;
            carry = self.0[i] >> 63;
        }
        Self(out)
    }

    fn div_rem(self, divisor: Self) -> (Self, Self) {
        debug_assert!(!divisor.is_zero());
        if self.cmp_val(divisor) == Ordering::Less {
            return (Self::ZERO, self);
        }
        let mut q = Self::ZERO;
        let mut r = Self::ZERO;
        let bits = self.bit_len();
        for bit_idx in (0..bits).rev() {
            r = r.shl1();
            r.0[0] |= self.bit(bit_idx);
            if r.cmp_val(divisor) != Ordering::Less {
                r = r.sub(divisor);
                q.set_bit(bit_idx);
            }
        }
        (q, r)
    }

    /// Exact unsigned quotient `num / den` with Java `RoundingMode.HALF_UP`
    /// (round away from zero on exact half ties: `2 * rem >= den`).
    pub(super) fn div_round_half_up(num: Self, den: Self) -> Self {
        let (q, r) = num.div_rem(den);
        if r.shl1().cmp_val(den) != Ordering::Less {
            q.add(Self::ONE)
        } else {
            q
        }
    }

    /// Exact unsigned quotient `num / den` with Java `RoundingMode.HALF_EVEN`
    /// (round to even on exact half ties: `2 * rem == den`).
    pub(super) fn div_round_half_even(num: Self, den: Self) -> Self {
        let (q, r) = num.div_rem(den);
        match r.shl1().cmp_val(den) {
            Ordering::Greater => q.add(Self::ONE),
            Ordering::Less => q,
            Ordering::Equal => {
                if (q.0[0] & 1) == 1 {
                    q.add(Self::ONE)
                } else {
                    q
                }
            }
        }
    }

    /// Number of base-10 digits in `self` (returns `1` for `0`).
    pub(super) fn decimal_digits(mut self) -> u32 {
        if self.is_zero() {
            return 1;
        }
        let mut digits = 0u32;
        while !self.is_zero() {
            let (q, _) = self.div_rem_u64(10);
            self = q;
            digits += 1;
        }
        digits
    }

    pub(super) fn to_decimal_string(mut self, neg: bool, scale: i8) -> String {
        if self.is_zero() {
            return decimal_str_param(0, scale);
        }
        let base = Self::from_u128(1_000_000_000);
        let mut chunks = Vec::new();
        while !self.is_zero() {
            let (q, r) = self.div_rem(base);
            chunks.push(r.to_u128().expect("remainder < 1e9") as u32);
            self = q;
        }
        let mut digits = String::new();
        if let Some(&top) = chunks.last() {
            digits.push_str(&top.to_string());
            for &chunk in chunks[..chunks.len() - 1].iter().rev() {
                use std::fmt::Write;
                let _ = write!(&mut digits, "{chunk:09}");
            }
        }
        if scale <= 0 {
            let zeros = "0".repeat(scale.unsigned_abs() as usize);
            return format!("{}{digits}{zeros}", if neg { "-" } else { "" });
        }
        let s = scale as usize;
        if digits.len() <= s {
            let pad = "0".repeat(s + 1 - digits.len());
            digits = format!("{pad}{digits}");
        }
        let (i, f) = digits.split_at(digits.len() - s);
        format!("{}{i}.{f}", if neg { "-" } else { "" })
    }
}

/// Spark `DecimalPrecision.adjustPrecisionScale` with `allowPrecisionLoss = true`.
#[inline]
fn adjust_precision_scale(p: i32, s: i32) -> (u8, i8) {
    if p <= 38 {
        (p as u8, s as i8)
    } else {
        let int_digits = p - s;
        let min_scale = s.min(6);
        (38, (38 - int_digits).max(min_scale) as i8)
    }
}

pub(super) fn decimal_arith_output_type(kind: ArithKind, p1: u8, s1: i8, p2: u8, s2: i8) -> Option<(u8, i8)> {
    let (p1, s1, p2, s2) = (i32::from(p1), i32::from(s1), i32::from(p2), i32::from(s2));
    match kind {
        ArithKind::Add | ArithKind::TryAdd | ArithKind::Sub | ArithKind::TrySub => {
            let s = s1.max(s2);
            let p = (p1 - s1).max(p2 - s2) + s + 1;
            Some(adjust_precision_scale(p, s))
        }
        ArithKind::Mul | ArithKind::TryMul => Some(adjust_precision_scale(p1 + p2 + 1, s1 + s2)),
        ArithKind::Div | ArithKind::TryDiv => {
            let s = 6.max(s1 + p2 + 1);
            let p = p1 - s1 + s2 + s;
            Some(adjust_precision_scale(p, s))
        }
        ArithKind::Mod | ArithKind::TryMod => {
            let s = s1.max(s2);
            let p = (p1 - s1).min(p2 - s2) + s;
            Some(adjust_precision_scale(p, s))
        }
        ArithKind::IntDiv | ArithKind::TryIntDiv => None,
    }
}

#[inline]
fn apply_sign_checked(mag: u128, neg: bool, limit: u128) -> Option<i128> {
    if mag > limit {
        return None;
    }
    let val = mag as i128;
    Some(if neg && val != 0 { -val } else { val })
}

#[inline]
pub fn decimal_add_sub(
    a: i128,
    s1: i8,
    b: i128,
    s2: i8,
    is_sub: bool,
    out_p: u8,
    out_s: i8,
) -> Option<i128> {
    if out_p == 0 || out_p > 38 || s1 < 0 || s1 > 38 || s2 < 0 || s2 > 38 || out_s < 0 || out_s > out_p as i8 {
        return None;
    }
    let limit = MAX_DECIMAL_U128[out_p as usize];
    let max_s = s1.max(s2);

    // Fast path: no rounding down and operands fit in i128 at common scale.
    if out_s == max_s {
        let sa = if max_s == s1 {
            Some(a)
        } else {
            a.checked_mul(POW10_I128[(max_s - s1) as usize])
        };
        let sb = if max_s == s2 {
            Some(b)
        } else {
            b.checked_mul(POW10_I128[(max_s - s2) as usize])
        };
        if let (Some(la), Some(rb)) = (sa, sb) {
            let res = if is_sub {
                la.checked_sub(rb)
            } else {
                la.checked_add(rb)
            };
            if let Some(v) = res {
                return (v.unsigned_abs() <= limit).then_some(v);
            }
            return None;
        }
    }

    // General exact path in U512 (handles precision loss rounding and wide scaling).
    let a_neg = a < 0;
    let b_neg = if is_sub { b > 0 } else { b < 0 };
    let a_mag = U512::from_u128(a.unsigned_abs()).mul_pow10((max_s - s1) as u32);
    let b_mag = U512::from_u128(b.unsigned_abs()).mul_pow10((max_s - s2) as u32);
    let (res_neg, mut res_mag) = if a_neg == b_neg {
        (a_neg, a_mag.add(b_mag))
    } else {
        match a_mag.cmp_val(b_mag) {
            Ordering::Equal => return Some(0),
            Ordering::Greater => (a_neg, a_mag.sub(b_mag)),
            Ordering::Less => (b_neg, b_mag.sub(a_mag)),
        }
    };
    if max_s > out_s {
        let den = U512::pow10((max_s - out_s) as u32);
        res_mag = U512::div_round_half_up(res_mag, den);
    } else if out_s > max_s {
        res_mag = res_mag.mul_pow10((out_s - max_s) as u32);
    }
    let mag = res_mag.to_u128()?;
    apply_sign_checked(mag, res_neg, limit)
}

#[inline]
pub fn decimal_mul(a: i128, s1: i8, b: i128, s2: i8, out_p: u8, out_s: i8) -> Option<i128> {
    if out_p == 0 || out_p > 38 || s1 < 0 || s1 > 38 || s2 < 0 || s2 > 38 || out_s < 0 || out_s > out_p as i8 {
        return None;
    }
    let limit = MAX_DECIMAL_U128[out_p as usize];
    let raw_s = i32::from(s1) + i32::from(s2);
    let target_s = i32::from(out_s);

    // Hot path (covers all TPC-H Q1/Q6 multiplications): zero scale reduction.
    if raw_s == target_s {
        let prod = a.checked_mul(b)?;
        return (prod.unsigned_abs() <= limit).then_some(prod);
    }

    if a == 0 || b == 0 {
        return Some(0);
    }
    let neg = (a < 0) ^ (b < 0);
    let prod = U512::from_u128(a.unsigned_abs()).mul_u128(b.unsigned_abs());
    let scaled = if raw_s > target_s {
        let den = U512::pow10((raw_s - target_s) as u32);
        U512::div_round_half_up(prod, den)
    } else {
        prod.mul_pow10((target_s - raw_s) as u32)
    };
    let mag = scaled.to_u128()?;
    apply_sign_checked(mag, neg, limit)
}

#[inline]
pub fn decimal_div(
    a: i128,
    s1: i8,
    b: i128,
    s2: i8,
    out_p: u8,
    out_s: i8,
) -> Result<Option<i128>, ()> {
    if b == 0 {
        return Err(());
    }
    if out_p == 0 || out_p > 38 || s1 < 0 || s1 > 38 || s2 < 0 || s2 > 38 || out_s < 0 || out_s > out_p as i8 {
        return Ok(None);
    }
    if a == 0 {
        return Ok(Some(0));
    }
    let limit = MAX_DECIMAL_U128[out_p as usize];
    let neg = (a < 0) ^ (b < 0);
    let shift = i32::from(out_s) + i32::from(s2) - i32::from(s1);
    let (num, den) = if shift >= 0 {
        (
            U512::from_u128(a.unsigned_abs()).mul_pow10(shift as u32),
            U512::from_u128(b.unsigned_abs()),
        )
    } else {
        (
            U512::from_u128(a.unsigned_abs()),
            U512::from_u128(b.unsigned_abs()).mul_pow10((-shift) as u32),
        )
    };
    let q = U512::div_round_half_up(num, den);
    Ok(q.to_u128()
        .and_then(|mag| apply_sign_checked(mag, neg, limit)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DecimalModError {
    DivideByZero,
    /// Integer quotient reached or exceeded `10^39`, matching Spark
    /// `Decimal.scala:557-565` `MathContext(39)` `ArithmeticException: Division impossible`.
    DivisionImpossible,
}

#[inline]
pub(super) fn decimal_mod(
    a: i128,
    s1: i8,
    b: i128,
    s2: i8,
    out_p: u8,
    out_s: i8,
) -> Result<Option<i128>, DecimalModError> {
    if b == 0 {
        return Err(DecimalModError::DivideByZero);
    }
    if out_p == 0
        || out_p > 38
        || s1 < 0
        || s1 > 38
        || s2 < 0
        || s2 > 38
        || out_s < 0
        || out_s > out_p as i8
    {
        return Ok(None);
    }
    if a == 0 {
        return Ok(Some(0));
    }
    let limit = MAX_DECIMAL_U128[out_p as usize];
    let max_s = s1.max(s2);
    let a_mag = U512::from_u128(a.unsigned_abs()).mul_pow10((max_s - s1) as u32);
    let b_mag = U512::from_u128(b.unsigned_abs()).mul_pow10((max_s - s2) as u32);
    let (q, mut rem) = a_mag.div_rem(b_mag);
    if q.strip_trailing_zeros().cmp_val(U512::pow10(39)) != Ordering::Less {
        return Err(DecimalModError::DivisionImpossible);
    }
    if max_s > out_s {
        rem = U512::div_round_half_up(rem, U512::pow10((max_s - out_s) as u32));
    }
    Ok(rem
        .to_u128()
        .and_then(|mag| apply_sign_checked(mag, a < 0, limit)))
}

/// Checked constant-fold helper for Spark `Decimal % Decimal`: returns `None` on
/// division by zero, precision overflow, invalid precision/scale, or when the
/// exact integer quotient reaches or exceeds `10^39` (matching Spark
/// `Decimal.scala:557-565` `MathContext(39)` `ArithmeticException: Division
/// impossible` boundary).
#[inline]
pub fn decimal_mod_fold(
    a: i128,
    s1: i8,
    b: i128,
    s2: i8,
    out_p: u8,
    out_s: i8,
) -> Option<i128> {
    decimal_mod(a, s1, b, s2, out_p, out_s).ok().flatten()
}

/// Exact `Decimal` division `(sum * 10^scale_diff) / count` with `HALF_UP` rounding
/// for `spark.avg` over `Decimal(p, s)`.
#[inline]
pub(super) fn decimal_avg_div(sum: i128, count: i64, scale_diff: u32, out_p: u8) -> Option<i128> {
    debug_assert!(count > 0);
    if sum == 0 {
        return Some(0);
    }
    let limit = MAX_DECIMAL_U128[out_p as usize];
    let neg = sum < 0;
    let abs_sum = sum.unsigned_abs();
    let count_u128 = count as u128;

    // Fast path when `abs_sum * 10^scale_diff` fits in u128.
    let scale_mul = 10u128.pow(scale_diff);
    if let Some(scaled) = abs_sum.checked_mul(scale_mul) {
        let mut q = scaled / count_u128;
        let r = scaled % count_u128;
        if r >= count_u128 - r {
            q += 1;
        }
        return apply_sign_checked(q, neg, limit);
    }

    let num = U512::from_u128(abs_sum).mul_pow10(scale_diff);
    let den = U512::from_u128(count_u128);
    let q = U512::div_round_half_up(num, den).to_u128()?;
    apply_sign_checked(q, neg, limit)
}

/// Exact `Decimal(src_s) -> Decimal(dst_p, dst_s)` rescaling with Spark `HALF_UP` rounding.
/// Returns `None` on precision overflow or invalid precision/scale.
#[inline]
pub fn decimal_cast(value: i128, src_scale: i8, dst_p: u8, dst_s: i8) -> Option<i128> {
    if dst_p == 0 || dst_p > 38 || src_scale < 0 || src_scale > 38 || dst_s < 0 || dst_s > dst_p as i8 {
        return None;
    }
    let limit = MAX_DECIMAL_U128[dst_p as usize];
    if value == 0 {
        return Some(0);
    }
    let neg = value < 0;
    let mag = U512::from_u128(value.unsigned_abs());
    let rescaled = if dst_s >= src_scale {
        mag.mul_pow10((dst_s - src_scale) as u32)
    } else {
        U512::div_round_half_up(mag, U512::pow10((src_scale - dst_s) as u32))
    };
    let out_mag = rescaled.to_u128()?;
    apply_sign_checked(out_mag, neg, limit)
}

/// Exact truncating-toward-zero integer division `a * 10^(-s1) DIV b * 10^(-s2)` -> `i64`.
/// Returns `None` if `b == 0`, scales are negative, or the quotient overflows `i64`.
#[inline]
pub fn decimal_int_div(a: i128, s1: i8, b: i128, s2: i8) -> Option<i64> {
    if b == 0 || s1 < 0 || s1 > 38 || s2 < 0 || s2 > 38 {
        return None;
    }
    if a == 0 {
        return Some(0);
    }
    let neg = (a < 0) ^ (b < 0);
    let (num, den) = if s2 >= s1 {
        (
            U512::from_u128(a.unsigned_abs()).mul_pow10((s2 - s1) as u32),
            U512::from_u128(b.unsigned_abs()),
        )
    } else {
        (
            U512::from_u128(a.unsigned_abs()),
            U512::from_u128(b.unsigned_abs()).mul_pow10((s1 - s2) as u32),
        )
    };
    let (q, _) = num.div_rem(den);
    let q_u128 = q.to_u128()?;
    if neg {
        if q_u128 == (i64::MAX as u128) + 1 {
            Some(i64::MIN)
        } else {
            i64::try_from(q_u128).ok().map(|v| -v)
        }
    } else {
        i64::try_from(q_u128).ok()
    }
}

