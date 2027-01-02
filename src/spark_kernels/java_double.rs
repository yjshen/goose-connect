//! Java 17 `Double.toString`, ported from `jdk.internal.math.FloatingDecimal`
//! (`BinaryToASCIIBuffer.dtoa`, `developLongDigits`, `estimateDecExp`, `roundup` and
//! `getChars`). Its digits are not always the shortest round trip: the stopping test
//! is symmetric except for a halved lower margin at powers of two, exact integers
//! drop "insignificant" digits, and ties keep an even last digit. `1e23` prints as
//! `9.999999999999999E22` and `2^69` as `5.9029581035870565E20`. JDK 19 and later
//! use a different (shortest) algorithm, so the reference JVM is 17.

use std::cmp::Ordering;

const EXP_SHIFT: i32 = 52;
const FRACT_HOB: i64 = 1 << EXP_SHIFT;
const SIGNIF_MASK: u64 = (1 << EXP_SHIFT) - 1;
const EXP_MASK: u64 = 0x7ff << EXP_SHIFT;
const EXP_BIAS: i32 = 1023;
const MAX_SMALL_BIN_EXP: i32 = 62;
const MIN_SMALL_BIN_EXP: i32 = -(63 / 3);

const SMALL_5_POW: [i32; 14] = [
    1, 5, 25, 125, 625, 3125, 15625, 78125, 390625, 1953125, 9765625, 48828125, 244140625,
    1220703125,
];
const LONG_5_POW: [i64; 27] = {
    let mut t = [1i64; 27];
    let mut i = 1;
    while i < 27 {
        t[i] = t[i - 1] * 5;
        i += 1;
    }
    t
};
const N_5_BITS: [i32; 27] = [
    0, 3, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28, 31, 33, 35, 38, 40, 42, 45, 47, 49, 52, 54,
    56, 59, 61,
];
const INSIGNIFICANT_DIGITS_NUMBER: [i32; 64] = [
    0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9,
    9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15, 15, 16,
    16, 16, 17, 17, 17, 18, 18, 18, 19,
];

/// Java 17 `Double.toString(value)`.
pub fn java_double_to_string(value: f64) -> String {
    if value.is_nan() {
        return "NaN".into();
    }
    if value.is_infinite() {
        return if value < 0.0 { "-Infinity" } else { "Infinity" }.into();
    }
    let bits = value.to_bits();
    let negative = bits >> 63 != 0;
    let mut fract_bits = (bits & SIGNIF_MASK) as i64;
    let mut bin_exp = ((bits & EXP_MASK) >> EXP_SHIFT) as i32;
    let n_significant_bits;
    if bin_exp == 0 {
        if fract_bits == 0 {
            return if negative { "-0.0" } else { "0.0" }.into();
        }
        let leading_zeros = fract_bits.leading_zeros() as i32;
        let shift = leading_zeros - (63 - EXP_SHIFT);
        fract_bits <<= shift;
        bin_exp = 1 - shift;
        n_significant_bits = 64 - leading_zeros;
    } else {
        fract_bits |= FRACT_HOB;
        n_significant_bits = EXP_SHIFT + 1;
    }
    bin_exp -= EXP_BIAS;
    let (digits, dec_exponent) = dtoa(bin_exp, fract_bits, n_significant_bits);
    get_chars(negative, &digits, dec_exponent)
}

/// Returns the ASCII digits (possibly with trailing zeros after a carry) and
/// `decExponent`, where the value is `0.d1d2... * 10^decExponent`.
fn dtoa(bin_exp: i32, mut fract_bits: i64, n_significant_bits: i32) -> (Vec<u8>, i32) {
    let tail_zeros = fract_bits.trailing_zeros() as i32;
    let n_fract_bits = EXP_SHIFT + 1 - tail_zeros;
    let n_tiny_bits = 0.max(n_fract_bits - bin_exp - 1);
    if (MIN_SMALL_BIN_EXP..=MAX_SMALL_BIN_EXP).contains(&bin_exp)
        && (n_tiny_bits as usize) < LONG_5_POW.len()
        && n_fract_bits + N_5_BITS[n_tiny_bits as usize] < 64
        && n_tiny_bits == 0
    {
        let insignificant = if bin_exp > n_significant_bits {
            insignificant_digits_for_pow2(bin_exp - n_significant_bits - 1)
        } else {
            0
        };
        let lvalue = if bin_exp >= EXP_SHIFT {
            fract_bits << (bin_exp - EXP_SHIFT)
        } else {
            ((fract_bits as u64) >> (EXP_SHIFT - bin_exp)) as i64
        };
        return develop_long_digits(lvalue, insignificant);
    }

    let mut dec_exp = estimate_dec_exp(fract_bits, bin_exp);
    let b5 = 0.max(-dec_exp);
    let mut b2 = b5 + n_tiny_bits + bin_exp;
    let s5 = 0.max(dec_exp);
    let mut s2 = s5 + n_tiny_bits;
    let m5 = b5;
    let mut m2 = b2 - n_significant_bits;

    fract_bits = ((fract_bits as u64) >> tail_zeros) as i64;
    b2 -= n_fract_bits - 1;
    let common2factor = b2.min(s2);
    b2 -= common2factor;
    s2 -= common2factor;
    m2 -= common2factor;
    // FloatingDecimal's power-of-two "hack": the next smaller double is half as far.
    if n_fract_bits == 1 {
        m2 -= 1;
    }
    if m2 < 0 {
        b2 -= m2;
        s2 -= m2;
        m2 = 0;
    }

    let n5 = |p: i32| if (p as usize) < N_5_BITS.len() { N_5_BITS[p as usize] } else { p * 3 };
    let b_bits = n_fract_bits + b2 + n5(b5);
    let ten_s_bits = s2 + 1 + n5(s5 + 1);

    let mut digits = Vec::with_capacity(20);
    let (low, high, low_digit_difference) = if b_bits < 64 && ten_s_bits < 64 {
        if b_bits < 32 && ten_s_bits < 32 {
            // Java `int` arithmetic, including its wrapping.
            let mut b = (fract_bits as i32)
                .wrapping_mul(SMALL_5_POW[b5 as usize])
                .wrapping_shl(b2 as u32);
            let s = SMALL_5_POW[s5 as usize].wrapping_shl(s2 as u32);
            let mut m = SMALL_5_POW[m5 as usize].wrapping_shl(m2 as u32);
            let tens = s.wrapping_mul(10);
            let mut q = b / s;
            b = (b % s).wrapping_mul(10);
            m = m.wrapping_mul(10);
            let mut low = b < m;
            let mut high = b.wrapping_add(m) > tens;
            if q == 0 && !high {
                dec_exp -= 1;
            } else {
                digits.push(b'0' + q as u8);
            }
            if dec_exp < -3 || dec_exp >= 8 {
                high = false;
                low = false;
            }
            while !low && !high {
                q = b / s;
                b = (b % s).wrapping_mul(10);
                m = m.wrapping_mul(10);
                if m > 0 {
                    low = b < m;
                    high = b.wrapping_add(m) > tens;
                } else {
                    low = true;
                    high = true;
                }
                digits.push(b'0' + q as u8);
            }
            (low, high, i64::from(b.wrapping_shl(1).wrapping_sub(tens)))
        } else {
            // Java `long` arithmetic, including its wrapping.
            let mut b = fract_bits
                .wrapping_mul(LONG_5_POW[b5 as usize])
                .wrapping_shl(b2 as u32);
            let s = LONG_5_POW[s5 as usize].wrapping_shl(s2 as u32);
            let mut m = LONG_5_POW[m5 as usize].wrapping_shl(m2 as u32);
            let tens = s.wrapping_mul(10);
            let mut q = b / s;
            b = (b % s).wrapping_mul(10);
            m = m.wrapping_mul(10);
            let mut low = b < m;
            let mut high = b.wrapping_add(m) > tens;
            if q == 0 && !high {
                dec_exp -= 1;
            } else {
                digits.push(b'0' + q as u8);
            }
            if dec_exp < -3 || dec_exp >= 8 {
                high = false;
                low = false;
            }
            while !low && !high {
                q = b / s;
                b = (b % s).wrapping_mul(10);
                m = m.wrapping_mul(10);
                if m > 0 {
                    low = b < m;
                    high = b.wrapping_add(m) > tens;
                } else {
                    low = true;
                    high = true;
                }
                digits.push(b'0' + q as u8);
            }
            (low, high, b.wrapping_shl(1).wrapping_sub(tens))
        }
    } else {
        // `FDBigInteger` path. Java normalizes every operand by the same left shift,
        // which changes no quotient or comparison, so it is omitted here.
        let s = Big::pow52(s5, s2);
        let mut b = Big::pow52(b5, b2);
        b.mul_small(fract_bits as u64);
        let mut m = Big::pow52(m5 + 1, m2 + 1);
        let ten_s = Big::pow52(s5 + 1, s2 + 1);
        let mut q = b.quo_rem_iteration(&s);
        let mut low = b.cmp(&m) == Ordering::Less;
        let mut high = ten_s.cmp(&b.add(&m)) != Ordering::Greater;
        if q == 0 && !high {
            dec_exp -= 1;
        } else {
            digits.push(b'0' + q);
        }
        if dec_exp < -3 || dec_exp >= 8 {
            high = false;
            low = false;
        }
        while !low && !high {
            q = b.quo_rem_iteration(&s);
            m.mul_small(10);
            low = b.cmp(&m) == Ordering::Less;
            high = ten_s.cmp(&b.add(&m)) != Ordering::Greater;
            digits.push(b'0' + q);
        }
        let difference = if high && low {
            b.mul_small(2);
            match b.cmp(&ten_s) {
                Ordering::Less => -1,
                Ordering::Equal => 0,
                Ordering::Greater => 1,
            }
        } else {
            0
        };
        (low, high, difference)
    };

    let mut dec_exponent = dec_exp + 1;
    if high {
        let round_up = !low
            || low_digit_difference > 0
            || (low_digit_difference == 0 && digits.last().is_some_and(|d| d & 1 != 0));
        if round_up {
            roundup(&mut digits, &mut dec_exponent);
        }
    }
    (digits, dec_exponent)
}

fn develop_long_digits(mut lvalue: i64, insignificant: i32) -> (Vec<u8>, i32) {
    let mut dec_exponent = 0;
    if insignificant != 0 {
        let pow10 = LONG_5_POW[insignificant as usize] << insignificant;
        let residue = lvalue % pow10;
        lvalue /= pow10;
        dec_exponent += insignificant;
        if residue >= pow10 >> 1 {
            lvalue += 1;
        }
    }
    let mut reversed = Vec::with_capacity(20);
    let mut c = lvalue % 10;
    lvalue /= 10;
    while c == 0 {
        dec_exponent += 1;
        c = lvalue % 10;
        lvalue /= 10;
    }
    while lvalue != 0 {
        reversed.push(b'0' + c as u8);
        dec_exponent += 1;
        c = lvalue % 10;
        lvalue /= 10;
    }
    reversed.push(b'0' + c as u8);
    reversed.reverse();
    (reversed, dec_exponent + 1)
}

fn roundup(digits: &mut [u8], dec_exponent: &mut i32) {
    let mut i = digits.len() - 1;
    if digits[i] == b'9' {
        while digits[i] == b'9' && i > 0 {
            digits[i] = b'0';
            i -= 1;
        }
        if digits[i] == b'9' {
            *dec_exponent += 1;
            digits[0] = b'1';
            return;
        }
    }
    digits[i] += 1;
}

fn estimate_dec_exp(fract_bits: i64, bin_exp: i32) -> i32 {
    let d2 = f64::from_bits(((EXP_BIAS as u64) << EXP_SHIFT) | (fract_bits as u64 & SIGNIF_MASK));
    let d = (d2 - 1.5) * 0.289529654 + 0.176091259 + f64::from(bin_exp) * 0.301029995663981;
    let d_bits = d.to_bits();
    let exponent = ((d_bits & EXP_MASK) >> EXP_SHIFT) as i32 - EXP_BIAS;
    let negative = d_bits >> 63 != 0;
    if (0..52).contains(&exponent) {
        let mask = SIGNIF_MASK >> exponent;
        let r = (((d_bits & SIGNIF_MASK) | FRACT_HOB as u64) >> (EXP_SHIFT - exponent)) as i32;
        if !negative {
            r
        } else if mask & d_bits == 0 {
            -r
        } else {
            -r - 1
        }
    } else if exponent < 0 {
        if d_bits & !(1 << 63) == 0 || !negative { 0 } else { -1 }
    } else {
        d as i32
    }
}

fn insignificant_digits_for_pow2(p2: i32) -> i32 {
    if p2 > 1 && (p2 as usize) < INSIGNIFICANT_DIGITS_NUMBER.len() {
        INSIGNIFICANT_DIGITS_NUMBER[p2 as usize]
    } else {
        0
    }
}

fn get_chars(negative: bool, digits: &[u8], dec_exponent: i32) -> String {
    let mut out = String::with_capacity(26);
    if negative {
        out.push('-');
    }
    let text = |d: &[u8]| std::str::from_utf8(d).expect("ASCII digits").to_owned();
    let n = digits.len() as i32;
    if dec_exponent > 0 && dec_exponent < 8 {
        let char_length = n.min(dec_exponent);
        out.push_str(&text(&digits[..char_length as usize]));
        if char_length < dec_exponent {
            out.extend(std::iter::repeat_n('0', (dec_exponent - char_length) as usize));
            out.push_str(".0");
        } else {
            out.push('.');
            if char_length < n {
                out.push_str(&text(&digits[char_length as usize..]));
            } else {
                out.push('0');
            }
        }
    } else if dec_exponent <= 0 && dec_exponent > -3 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', (-dec_exponent) as usize));
        out.push_str(&text(digits));
    } else {
        out.push(digits[0] as char);
        out.push('.');
        if n > 1 {
            out.push_str(&text(&digits[1..]));
        } else {
            out.push('0');
        }
        out.push('E');
        let e = if dec_exponent <= 0 {
            out.push('-');
            -dec_exponent + 1
        } else {
            dec_exponent - 1
        };
        out.push_str(&e.to_string());
    }
    out
}

/// Minimal unsigned big integer (little-endian `u32` limbs) for the `FDBigInteger` path.
#[derive(Clone)]
struct Big(Vec<u32>);

impl Big {
    /// `5^p5 * 2^p2`.
    fn pow52(p5: i32, p2: i32) -> Big {
        let mut v = Big(vec![1]);
        for _ in 0..p5 {
            v.mul_small(5);
        }
        v.shl(p2 as u32);
        v
    }

    fn trim(&mut self) {
        while self.0.len() > 1 && self.0.last() == Some(&0) {
            self.0.pop();
        }
    }

    /// `self *= k` for `k < 2^32` (or any `u64` that fits after splitting).
    fn mul_small(&mut self, k: u64) {
        let (lo, hi) = (k & 0xffff_ffff, k >> 32);
        if hi != 0 {
            let mut high = self.clone();
            high.mul_small(hi);
            high.shl(32);
            self.mul_small(lo);
            *self = self.add(&high);
            return;
        }
        let mut carry = 0u64;
        for limb in &mut self.0 {
            let p = u64::from(*limb) * lo + carry;
            *limb = p as u32;
            carry = p >> 32;
        }
        if carry != 0 {
            self.0.push(carry as u32);
        }
        self.trim();
    }

    fn shl(&mut self, n: u32) {
        let (words, bits) = ((n / 32) as usize, n % 32);
        if bits != 0 {
            let mut carry = 0u32;
            for limb in &mut self.0 {
                let next = *limb >> (32 - bits);
                *limb = (*limb << bits) | carry;
                carry = next;
            }
            if carry != 0 {
                self.0.push(carry);
            }
        }
        self.0.splice(0..0, std::iter::repeat_n(0, words));
        self.trim();
    }

    fn add(&self, other: &Big) -> Big {
        let mut out = Vec::with_capacity(self.0.len().max(other.0.len()) + 1);
        let mut carry = 0u64;
        for i in 0..self.0.len().max(other.0.len()) {
            let s = u64::from(*self.0.get(i).unwrap_or(&0))
                + u64::from(*other.0.get(i).unwrap_or(&0))
                + carry;
            out.push(s as u32);
            carry = s >> 32;
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        let mut v = Big(out);
        v.trim();
        v
    }

    /// `self -= other`, requiring `self >= other`.
    fn sub_assign(&mut self, other: &Big) {
        let mut borrow = 0i64;
        for i in 0..self.0.len() {
            let d = i64::from(self.0[i]) - i64::from(*other.0.get(i).unwrap_or(&0)) - borrow;
            self.0[i] = d.rem_euclid(1 << 32) as u32;
            borrow = i64::from(d < 0);
        }
        debug_assert_eq!(borrow, 0);
        self.trim();
    }

    fn cmp(&self, other: &Big) -> Ordering {
        self.0
            .len()
            .cmp(&other.0.len())
            .then_with(|| self.0.iter().rev().cmp(other.0.iter().rev()))
    }

    /// `FDBigInteger.quoRemIteration`: returns `q = self / s` (a single decimal digit)
    /// and sets `self = (self % s) * 10`.
    fn quo_rem_iteration(&mut self, s: &Big) -> u8 {
        let mut q = 0;
        while self.cmp(s) != Ordering::Less {
            self.sub_assign(s);
            q += 1;
        }
        debug_assert!(q < 10);
        self.mul_small(10);
        q
    }
}
