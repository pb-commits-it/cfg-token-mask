//! Exact JSON Schema Draft 2020-12 numeric bounds (`minimum`, `maximum`,
//! `exclusiveMinimum`, `exclusiveMaximum`), `multipleOf` residue DFAs, and
//! canonical numeric spelling automaton `L_canon_num`.

use crate::dfa::{ByteDfa, DEAD_STATE};
use crate::errors::CompileError;
use crate::CompileLimits;
use serde_json::{Map, Number, Value};
use std::cmp::Ordering;
use std::collections::HashMap;

pub(crate) const MAX_INT_DIGITS: usize = 18;
pub(crate) const MAX_FRAC_DIGITS: u8 = 12;
const TEN_POW_12_U128: u128 = 1_000_000_000_000;
pub(crate) const MAX_DOMAIN_INT: i128 = 999_999_999_999_999_999;
pub(crate) const MIN_DOMAIN_INT: i128 = -999_999_999_999_999_999;
pub(crate) const MAX_DOMAIN_SCALED12: i128 = 999_999_999_999_999_999_999_999_999_999;
pub(crate) const MIN_DOMAIN_SCALED12: i128 = -999_999_999_999_999_999_999_999_999_999;

/// Exact decimal rational `mantissa * 10^exp10` normalized so `mantissa == 0 => exp10 == 0`
/// and `mantissa != 0 => mantissa % 10 != 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecimalBound {
    pub mantissa: i128,
    pub exp10: i32,
}

impl DecimalBound {
    pub fn from_i128(v: i128) -> Self {
        Self::normalize(v, 0)
    }

    pub fn normalize(mut mantissa: i128, mut exp10: i32) -> Self {
        if mantissa == 0 {
            return Self {
                mantissa: 0,
                exp10: 0,
            };
        }
        while mantissa % 10 == 0 {
            mantissa /= 10;
            exp10 = exp10.saturating_add(1);
        }
        Self { mantissa, exp10 }
    }

    /// Parse a JSON number exactly via `as_i64`/`as_u64`, falling back to Rust's
    /// shortest round-trip `f64` scientific rendering (~17 significant digits).
    pub fn from_json_number(n: &Number) -> Result<Self, CompileError> {
        if let Some(i) = n.as_i64() {
            return Ok(Self::from_i128(i as i128));
        }
        if let Some(u) = n.as_u64() {
            return Ok(Self::from_i128(u as i128));
        }
        let f = n.as_f64().ok_or_else(|| {
            CompileError::InvalidJsonSchema(format!("non-representable JSON number '{n}'"))
        })?;
        if !f.is_finite() {
            return Err(CompileError::InvalidJsonSchema(
                "non-finite JSON number".into(),
            ));
        }
        if f == 0.0 {
            return Ok(Self {
                mantissa: 0,
                exp10: 0,
            });
        }
        let sci = format!("{f:e}");
        let (sig, exp_str) = sci.split_once('e').ok_or_else(|| {
            CompileError::InvalidJsonSchema(format!("failed to parse float '{n}'"))
        })?;
        let base_exp: i32 = exp_str.parse().map_err(|_| {
            CompileError::InvalidJsonSchema(format!("invalid float exponent in '{n}'"))
        })?;
        let neg = sig.starts_with('-');
        let body = sig.strip_prefix('-').unwrap_or(sig);
        let (digits_str, frac_len) = match body.split_once('.') {
            Some((ip, fp)) => {
                let mut d = String::with_capacity(ip.len() + fp.len());
                d.push_str(ip);
                d.push_str(fp);
                (d, fp.len() as i32)
            }
            None => (body.to_string(), 0),
        };
        let mag: i128 = digits_str.parse().map_err(|_| {
            CompileError::InvalidJsonSchema(format!("invalid float significand in '{n}'"))
        })?;
        let signed = if neg { -mag } else { mag };
        Ok(Self::normalize(signed, base_exp - frac_len))
    }

    pub fn is_zero(&self) -> bool {
        self.mantissa == 0
    }

    pub fn is_positive(&self) -> bool {
        self.mantissa > 0
    }

    pub fn is_integer(&self) -> bool {
        self.exp10 >= 0
    }

    pub fn neg(self) -> Self {
        Self {
            mantissa: -self.mantissa,
            exp10: self.exp10,
        }
    }

    /// Return `true` iff `self` is an exact integer multiple of `div` (`div > 0`).
    pub fn is_multiple_of(&self, div: &Self) -> bool {
        if !div.is_positive() {
            return false;
        }
        if self.is_zero() {
            return true;
        }
        let diff = self.exp10 - div.exp10;
        if diff < 0 {
            // `self.mantissa` is normalized (not divisible by 10), so `self / div` cannot cancel `10^(-diff)`.
            return false;
        }
        let a = self.mantissa.unsigned_abs();
        let b = div.mantissa.unsigned_abs();
        let g = gcd_u128(a, b);
        let mut b_red = b / g;
        let diff_u = diff as u32;
        let mut twos = 0u32;
        while twos < diff_u && b_red % 2 == 0 {
            b_red /= 2;
            twos += 1;
        }
        let mut fives = 0u32;
        while fives < diff_u && b_red % 5 == 0 {
            b_red /= 5;
            fives += 1;
        }
        b_red == 1
    }

    /// Smallest integer `z ∈ [min_val, max_val]` such that `z >= self` (or `z > self` if `strict`).
    fn ceil_in_bounds(&self, strict: bool, min_val: i128, max_val: i128) -> Option<i128> {
        let min_b = Self::from_i128(min_val);
        let max_b = Self::from_i128(max_val);
        match self.cmp(&max_b) {
            Ordering::Greater => return None,
            Ordering::Equal if strict => return None,
            Ordering::Equal => return Some(max_val),
            Ordering::Less => {}
        }
        match self.cmp(&min_b) {
            Ordering::Less => return Some(min_val),
            Ordering::Equal if !strict => return Some(min_val),
            _ => {}
        }
        // Now `min_val <= self < max_val` (so `|self| <= max_val + 1`).
        let z = if self.exp10 >= 0 {
            let pow = 10i128.checked_pow(self.exp10 as u32)?;
            let exact = self.mantissa.checked_mul(pow)?;
            if strict {
                exact.checked_add(1)?
            } else {
                exact
            }
        } else {
            // Strictly non-integer: `ceil(self)` is identical for inclusive and strict bounds.
            let neg_e = (-self.exp10) as u32;
            if neg_e > 38 {
                if self.mantissa > 0 {
                    1
                } else {
                    0
                }
            } else {
                let d = 10i128.pow(neg_e);
                self.mantissa.div_euclid(d) + 1
            }
        };
        if z > max_val {
            None
        } else {
            Some(z.max(min_val))
        }
    }

    pub fn ceil_int(&self, strict: bool) -> Option<i128> {
        self.ceil_in_bounds(strict, MIN_DOMAIN_INT, MAX_DOMAIN_INT)
    }

    pub fn floor_int(&self, strict: bool) -> Option<i128> {
        self.neg().ceil_int(strict).map(|v| -v)
    }

    pub fn ceil_scaled12(&self, strict: bool) -> Option<i128> {
        let scaled = Self {
            mantissa: self.mantissa,
            exp10: self.exp10.saturating_add(i32::from(MAX_FRAC_DIGITS)),
        };
        scaled.ceil_in_bounds(strict, MIN_DOMAIN_SCALED12, MAX_DOMAIN_SCALED12)
    }

    pub fn floor_scaled12(&self, strict: bool) -> Option<i128> {
        self.neg().ceil_scaled12(strict).map(|v| -v)
    }

    /// Render the unique `L_canon_num` spelling if `self` lies in the 18-int / 12-frac domain.
    pub fn canonical_spelling_in_domain(&self) -> Option<String> {
        if self.is_zero() {
            return Some("0".to_string());
        }
        if self.exp10 < -i32::from(MAX_FRAC_DIGITS) {
            return None;
        }
        let min_b = Self::from_i128(MIN_DOMAIN_INT);
        let max_b = Self::from_i128(MAX_DOMAIN_INT);
        // Check scaled12 domain bounds.
        let scaled = Self {
            mantissa: self.mantissa,
            exp10: self.exp10.checked_add(i32::from(MAX_FRAC_DIGITS))?,
        };
        if scaled < Self::from_i128(MIN_DOMAIN_SCALED12)
            || scaled > Self::from_i128(MAX_DOMAIN_SCALED12)
        {
            return None;
        }
        if self.exp10 >= 0 {
            if *self < min_b || *self > max_b {
                return None;
            }
            let pow = 10i128.checked_pow(self.exp10 as u32)?;
            let val = self.mantissa.checked_mul(pow)?;
            return Some(val.to_string());
        }
        // Strictly fractional with 1..=12 fractional digits and no trailing fractional zero.
        let frac_digits = (-self.exp10) as usize;
        let neg = self.mantissa < 0;
        let mag_str = self.mantissa.unsigned_abs().to_string();
        let mut out = String::with_capacity(mag_str.len() + frac_digits + 3);
        if neg {
            out.push('-');
        }
        if mag_str.len() <= frac_digits {
            out.push_str("0.");
            for _ in 0..(frac_digits - mag_str.len()) {
                out.push('0');
            }
            out.push_str(&mag_str);
        } else {
            let split = mag_str.len() - frac_digits;
            if split > MAX_INT_DIGITS {
                return None;
            }
            out.push_str(&mag_str[..split]);
            out.push('.');
            out.push_str(&mag_str[split..]);
        }
        Some(out)
    }
}

fn decimal_digits_u128(mut v: u128) -> i32 {
    if v == 0 {
        return 1;
    }
    let mut n = 0i32;
    while v > 0 {
        v /= 10;
        n += 1;
    }
    n
}

impl Ord for DecimalBound {
    fn cmp(&self, other: &Self) -> Ordering {
        let sa = self.mantissa.cmp(&0);
        let sb = other.mantissa.cmp(&0);
        if sa != sb {
            return sa.cmp(&sb);
        }
        if sa == Ordering::Equal {
            return Ordering::Equal;
        }
        let mag_a = decimal_digits_u128(self.mantissa.unsigned_abs()) - 1 + self.exp10;
        let mag_b = decimal_digits_u128(other.mantissa.unsigned_abs()) - 1 + other.exp10;
        if mag_a != mag_b {
            return if sa == Ordering::Greater {
                mag_a.cmp(&mag_b)
            } else {
                mag_b.cmp(&mag_a)
            };
        }
        // Equal order of magnitude => `|self.exp10 - other.exp10| <= 20`, shifting fits in `i128`.
        if self.exp10 >= other.exp10 {
            let diff = (self.exp10 - other.exp10) as u32;
            let a_aligned = self.mantissa * 10i128.pow(diff);
            a_aligned.cmp(&other.mantissa)
        } else {
            let diff = (other.exp10 - self.exp10) as u32;
            let b_aligned = other.mantissa * 10i128.pow(diff);
            self.mantissa.cmp(&b_aligned)
        }
    }
}

impl PartialOrd for DecimalBound {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NumericConstraints {
    pub minimum: Option<DecimalBound>,
    pub maximum: Option<DecimalBound>,
    pub exclusive_minimum: Option<DecimalBound>,
    pub exclusive_maximum: Option<DecimalBound>,
    pub multiple_of: Option<DecimalBound>,
}

impl NumericConstraints {
    pub fn has_any(&self) -> bool {
        self.minimum.is_some()
            || self.maximum.is_some()
            || self.exclusive_minimum.is_some()
            || self.exclusive_maximum.is_some()
            || self.multiple_of.is_some()
    }

    pub fn parse_from_obj(obj: &Map<String, Value>) -> Result<Self, CompileError> {
        let read_bound = |key: &str| -> Result<Option<DecimalBound>, CompileError> {
            let Some(v) = obj.get(key) else {
                return Ok(None);
            };
            let n = v.as_number().ok_or_else(|| {
                CompileError::InvalidJsonSchema(format!("'{key}' must be a JSON number"))
            })?;
            Ok(Some(DecimalBound::from_json_number(n)?))
        };
        let minimum = read_bound("minimum")?;
        let maximum = read_bound("maximum")?;
        let exclusive_minimum = read_bound("exclusiveMinimum")?;
        let exclusive_maximum = read_bound("exclusiveMaximum")?;
        let multiple_of = read_bound("multipleOf")?;
        if let Some(mo) = multiple_of {
            if !mo.is_positive() {
                return Err(CompileError::InvalidJsonSchema(
                    "'multipleOf' must be strictly greater than 0".into(),
                ));
            }
        }
        Ok(Self {
            minimum,
            maximum,
            exclusive_minimum,
            exclusive_maximum,
            multiple_of,
        })
    }

    pub fn matches_number(&self, val: &DecimalBound) -> bool {
        if let Some(mn) = &self.minimum {
            if val < mn {
                return false;
            }
        }
        if let Some(mx) = &self.maximum {
            if val > mx {
                return false;
            }
        }
        if let Some(emn) = &self.exclusive_minimum {
            if val <= emn {
                return false;
            }
        }
        if let Some(emx) = &self.exclusive_maximum {
            if val >= emx {
                return false;
            }
        }
        if let Some(mo) = &self.multiple_of {
            if !val.is_multiple_of(mo) {
                return false;
            }
        }
        true
    }
}

pub(crate) fn has_numeric_keywords(obj: &Map<String, Value>) -> bool {
    obj.contains_key("minimum")
        || obj.contains_key("maximum")
        || obj.contains_key("exclusiveMinimum")
        || obj.contains_key("exclusiveMaximum")
        || obj.contains_key("multipleOf")
}

/// Canonical integer spelling DFA: `"0" | "-"?[1-9][0-9]{0,17}` (no `"-0"`, no fraction/exponent).
pub(crate) fn compile_canonical_integer_dfa(lim: CompileLimits) -> Result<ByteDfa, CompileError> {
    let needed = 3 + MAX_INT_DIGITS;
    if needed > lim.max_dfa_states as usize {
        return Err(CompileError::DfaStateLimitExceeded {
            limit: lim.max_dfa_states,
        });
    }
    // 0 = start, 1 = zero_acc, 2 = after_minus, 3..3+18 = int_digit[1..=18]
    let mut trans = vec![[DEAD_STATE; 256]; needed];
    let mut acc = vec![false; needed];
    acc[1] = true;
    trans[0][b'0' as usize] = 1;
    trans[0][b'-' as usize] = 2;
    trans[0][b'1' as usize..=b'9' as usize].fill(3);
    trans[2][b'1' as usize..=b'9' as usize].fill(3);
    for k in 1..=MAX_INT_DIGITS {
        let st = 2 + k;
        acc[st] = true;
        if k < MAX_INT_DIGITS {
            trans[st][b'0' as usize..=b'9' as usize].fill((st + 1) as u32);
        }
    }
    Ok(ByteDfa::from_raw_parts(trans, acc, 0))
}

/// Canonical numeric spelling DFA `L_canon_num`:
/// `"0" | "-"?[1-9][0-9]{0,17} | "-"?(0|[1-9][0-9]{0,17}) "." [0-9]{0,11}[1-9]`
/// (1:1 bijection with every value in the 18-int / 12-frac domain: no exponent, no `"-0"`,
/// no trailing fractional zeros).
pub(crate) fn compile_canonical_number_dfa(lim: CompileLimits) -> Result<ByteDfa, CompileError> {
    let fmax = MAX_FRAC_DIGITS as usize;
    // Layout:
    // 0 = start
    // 1 = pos_zero (acc, '.' -> frac_start)
    // 2 = after_minus ('0' -> neg_zero, '1'..='9' -> int_1)
    // 3 = neg_zero (not acc, '.' -> frac_start)
    // 4..4+18 = int_digit[1..=18] (acc)
    // frac_start = 4 + 18
    // frac_nz[1..=12] = frac_start + 1 .. frac_start + 1 + 12 (acc)
    // frac_z[1..=11] = frac_start + 1 + 12 .. frac_start + 1 + 12 + 11 (not acc)
    let int_base = 4usize;
    let frac_start = int_base + MAX_INT_DIGITS;
    let frac_nz_base = frac_start + 1;
    let frac_z_base = frac_nz_base + fmax;
    let total = frac_z_base + (fmax - 1);
    if total > lim.max_dfa_states as usize {
        return Err(CompileError::DfaStateLimitExceeded {
            limit: lim.max_dfa_states,
        });
    }

    let mut trans = vec![[DEAD_STATE; 256]; total];
    let mut acc = vec![false; total];
    acc[1] = true;
    trans[0][b'0' as usize] = 1;
    trans[0][b'-' as usize] = 2;
    trans[0][b'1' as usize..=b'9' as usize].fill(int_base as u32);
    trans[1][b'.' as usize] = frac_start as u32;
    trans[2][b'0' as usize] = 3;
    trans[2][b'1' as usize..=b'9' as usize].fill(int_base as u32);
    trans[3][b'.' as usize] = frac_start as u32;

    for k in 0..MAX_INT_DIGITS {
        let st = int_base + k;
        acc[st] = true;
        if k + 1 < MAX_INT_DIGITS {
            trans[st][b'0' as usize..=b'9' as usize].fill((st + 1) as u32);
        }
        trans[st][b'.' as usize] = frac_start as u32;
    }

    trans[frac_start][b'1' as usize..=b'9' as usize].fill(frac_nz_base as u32);
    trans[frac_start][b'0' as usize] = frac_z_base as u32;

    for f in 0..fmax {
        let nz_st = frac_nz_base + f;
        acc[nz_st] = true;
        if f + 1 < fmax {
            trans[nz_st][b'1' as usize..=b'9' as usize].fill((frac_nz_base + f + 1) as u32);
            if f + 1 < fmax - 1 {
                trans[nz_st][b'0' as usize] = (frac_z_base + f + 1) as u32;
            }
        }
        if f < fmax - 1 {
            let z_st = frac_z_base + f;
            trans[z_st][b'1' as usize..=b'9' as usize].fill((frac_nz_base + f + 1) as u32);
            if f + 1 < fmax - 1 {
                trans[z_st][b'0' as usize] = (frac_z_base + f + 1) as u32;
            }
        }
    }

    Ok(ByteDfa::from_raw_parts(trans, acc, 0))
}

fn push_state(
    trans: &mut Vec<[u32; 256]>,
    acc: &mut Vec<bool>,
    lim: u32,
) -> Result<u32, CompileError> {
    if trans.len() >= lim as usize {
        return Err(CompileError::DfaStateLimitExceeded { limit: lim });
    }
    let id = trans.len() as u32;
    trans.push([DEAD_STATE; 256]);
    acc.push(false);
    Ok(id)
}

/// Wire a non-negative integer range `[lo, hi]` (`0 <= lo <= hi <= MAX_DOMAIN_INT`) starting from `entry`.
/// Returns a list of `(state_id, eq_lo, eq_hi)` for every accepting integer state.
fn wire_nonneg_int_range(
    trans: &mut Vec<[u32; 256]>,
    acc: &mut Vec<bool>,
    entry: u32,
    lo: u64,
    hi: u64,
    lim: u32,
) -> Result<Vec<(u32, bool, bool)>, CompileError> {
    let lo_str = lo.to_string();
    let hi_str = hi.to_string();
    let lo_b = lo_str.as_bytes();
    let hi_b = hi_str.as_bytes();
    let lmin = lo_b.len();
    let lmax = hi_b.len();

    let mut valid_int_states: Vec<(u32, bool, bool)> = Vec::new();

    if lo == 0 {
        let z = push_state(trans, acc, lim)?;
        trans[entry as usize][b'0' as usize] = z;
        valid_int_states.push((z, true, hi == 0));
    }

    if hi == 0 {
        return Ok(valid_int_states);
    }

    let mut map: HashMap<(usize, Ordering, Ordering), u32> = HashMap::new();
    let mut work: Vec<(usize, Ordering, Ordering, u32)> = Vec::new();

    for d in b'1'..=b'9' {
        let cmp_lo = if 1 <= lmin {
            d.cmp(&lo_b[0])
        } else {
            Ordering::Greater
        };
        let cmp_hi = d.cmp(&hi_b[0]);
        if lmax == 1 && cmp_hi == Ordering::Greater {
            continue;
        }
        if lmin == lmax && cmp_lo == Ordering::Less {
            continue;
        }
        let key = (1usize, cmp_lo, cmp_hi);
        let st = if let Some(&id) = map.get(&key) {
            id
        } else {
            let id = push_state(trans, acc, lim)?;
            map.insert(key, id);
            work.push((1, cmp_lo, cmp_hi, id));
            id
        };
        trans[entry as usize][d as usize] = st;
    }

    let mut wi = 0usize;
    while wi < work.len() {
        let (pos, cmp_lo, cmp_hi, st) = work[wi];
        wi += 1;

        let valid_here = if pos < lmin {
            false
        } else if pos == lmin && pos == lmax {
            cmp_lo != Ordering::Less && cmp_hi != Ordering::Greater
        } else if pos == lmin {
            cmp_lo != Ordering::Less
        } else if pos < lmax {
            true
        } else {
            cmp_hi != Ordering::Greater
        };
        if valid_here {
            let eq_lo = pos == lmin && cmp_lo == Ordering::Equal;
            let eq_hi = pos == lmax && cmp_hi == Ordering::Equal;
            valid_int_states.push((st, eq_lo, eq_hi));
        }

        if pos >= lmax {
            continue;
        }
        let next_pos = pos + 1;
        for d in b'0'..=b'9' {
            let next_lo = if pos < lmin {
                if cmp_lo == Ordering::Equal {
                    d.cmp(&lo_b[pos])
                } else {
                    cmp_lo
                }
            } else {
                Ordering::Greater
            };
            let next_hi = if cmp_hi == Ordering::Equal {
                d.cmp(&hi_b[pos])
            } else {
                cmp_hi
            };
            if next_pos == lmax && next_hi == Ordering::Greater {
                continue;
            }
            if lmin == lmax && next_lo == Ordering::Less {
                continue;
            }
            let key = (next_pos, next_lo, next_hi);
            let dst = if let Some(&id) = map.get(&key) {
                id
            } else {
                let id = push_state(trans, acc, lim)?;
                map.insert(key, id);
                work.push((next_pos, next_lo, next_hi, id));
                id
            };
            trans[st as usize][d as usize] = dst;
        }
    }

    Ok(valid_int_states)
}

/// Bounded integer range DFA over canonical non-exponent JSON integers in `[lo, hi]`.
pub(crate) fn compile_integer_range_dfa(
    lo: i128,
    hi: i128,
    lim: CompileLimits,
) -> Result<ByteDfa, CompileError> {
    let lo = lo.max(MIN_DOMAIN_INT);
    let hi = hi.min(MAX_DOMAIN_INT);
    if lo > hi {
        return Ok(ByteDfa::empty());
    }
    let mut trans = Vec::new();
    let mut acc = Vec::new();
    let start = push_state(&mut trans, &mut acc, lim.max_dfa_states)?;

    if lo < 0 {
        let minus = push_state(&mut trans, &mut acc, lim.max_dfa_states)?;
        trans[start as usize][b'-' as usize] = minus;
        let mag_lo = if hi < 0 { (-hi) as u64 } else { 1u64 };
        let mag_hi = (-lo) as u64;
        let states = wire_nonneg_int_range(
            &mut trans,
            &mut acc,
            minus,
            mag_lo,
            mag_hi,
            lim.max_dfa_states,
        )?;
        for (st, _, _) in states {
            acc[st as usize] = true;
        }
    }
    if hi >= 0 {
        let pos_lo = lo.max(0) as u64;
        let pos_hi = hi as u64;
        let states = wire_nonneg_int_range(
            &mut trans,
            &mut acc,
            start,
            pos_lo,
            pos_hi,
            lim.max_dfa_states,
        )?;
        for (st, _, _) in states {
            acc[st as usize] = true;
        }
    }
    Ok(ByteDfa::from_raw_parts(trans, acc, start))
}

/// Wire a non-negative fixed-point decimal range `[lo_scaled, hi_scaled]` (scale `10^12`)
/// starting from `entry`.
fn wire_nonneg_decimal_range(
    trans: &mut Vec<[u32; 256]>,
    acc: &mut Vec<bool>,
    entry: u32,
    lo_scaled: u128,
    hi_scaled: u128,
    lim: u32,
) -> Result<(), CompileError> {
    let lo_int = (lo_scaled / TEN_POW_12_U128) as u64;
    let lo_frac = (lo_scaled % TEN_POW_12_U128) as u64;
    let hi_int = (hi_scaled / TEN_POW_12_U128) as u64;
    let hi_frac = (hi_scaled % TEN_POW_12_U128) as u64;

    let lo_frac_str = format!("{lo_frac:012}");
    let hi_frac_str = format!("{hi_frac:012}");
    let lo_fb = lo_frac_str.as_bytes();
    let hi_fb = hi_frac_str.as_bytes();
    let fmax = MAX_FRAC_DIGITS as usize;

    let int_states = wire_nonneg_int_range(trans, acc, entry, lo_int, hi_int, lim)?;

    // Build shared fractional suffix sub-automata indexed by `(fpos, cmp_lo, cmp_hi)`.
    let mut frac_map: HashMap<(usize, Ordering, Ordering), u32> = HashMap::new();
    let mut frac_work: Vec<(usize, Ordering, Ordering, u32)> = Vec::new();
    let mut frac_entry = |constrain_lo: bool,
                          constrain_hi: bool,
                          trans: &mut Vec<[u32; 256]>,
                          acc: &mut Vec<bool>|
     -> Result<u32, CompileError> {
        let key = (
            0usize,
            if constrain_lo {
                Ordering::Equal
            } else {
                Ordering::Greater
            },
            if constrain_hi {
                Ordering::Equal
            } else {
                Ordering::Less
            },
        );
        if let Some(&id) = frac_map.get(&key) {
            return Ok(id);
        }
        let id = push_state(trans, acc, lim)?;
        frac_map.insert(key, id);
        frac_work.push((key.0, key.1, key.2, id));
        Ok(id)
    };

    for (st, eq_lo, eq_hi) in int_states {
        if !eq_lo || lo_frac == 0 {
            acc[st as usize] = true;
        }
        let fe = frac_entry(eq_lo, eq_hi, trans, acc)?;
        trans[st as usize][b'.' as usize] = fe;
    }

    let mut wi = 0usize;
    while wi < frac_work.len() {
        let (fpos, cmp_lo, cmp_hi, st) = frac_work[wi];
        wi += 1;

        if fpos >= 1 {
            let lo_ok = cmp_lo == Ordering::Greater
                || (cmp_lo == Ordering::Equal && lo_fb[fpos..].iter().all(|&b| b == b'0'));
            if lo_ok {
                acc[st as usize] = true;
            }
        }
        if fpos >= fmax {
            continue;
        }
        let next_pos = fpos + 1;
        for d in b'0'..=b'9' {
            let next_lo = if cmp_lo == Ordering::Equal {
                d.cmp(&lo_fb[fpos])
            } else {
                cmp_lo
            };
            let next_hi = if cmp_hi == Ordering::Equal {
                d.cmp(&hi_fb[fpos])
            } else {
                cmp_hi
            };
            if next_lo == Ordering::Less || next_hi == Ordering::Greater {
                continue;
            }
            let key = (next_pos, next_lo, next_hi);
            let dst = if let Some(&id) = frac_map.get(&key) {
                id
            } else {
                let id = push_state(trans, acc, lim)?;
                frac_map.insert(key, id);
                frac_work.push((next_pos, next_lo, next_hi, id));
                id
            };
            trans[st as usize][d as usize] = dst;
        }
    }

    Ok(())
}

/// Fixed-point decimal range DFA over non-exponent decimals in `[lo_scaled, hi_scaled]` (scale `10^12`).
/// Rejects `"-0"` and `"-0.0+"` because negative signs only encode strictly negative values `k < 0`.
pub(crate) fn compile_number_range_dfa(
    lo_scaled: i128,
    hi_scaled: i128,
    lim: CompileLimits,
) -> Result<ByteDfa, CompileError> {
    let lo = lo_scaled.max(MIN_DOMAIN_SCALED12);
    let hi = hi_scaled.min(MAX_DOMAIN_SCALED12);
    if lo > hi {
        return Ok(ByteDfa::empty());
    }
    let mut trans = Vec::new();
    let mut acc = Vec::new();
    let start = push_state(&mut trans, &mut acc, lim.max_dfa_states)?;

    if lo < 0 {
        let minus = push_state(&mut trans, &mut acc, lim.max_dfa_states)?;
        trans[start as usize][b'-' as usize] = minus;
        let mag_lo = if hi < 0 { (-hi) as u128 } else { 1u128 };
        let mag_hi = (-lo) as u128;
        wire_nonneg_decimal_range(
            &mut trans,
            &mut acc,
            minus,
            mag_lo,
            mag_hi,
            lim.max_dfa_states,
        )?;
    }
    if hi >= 0 {
        let pos_lo = lo.max(0) as u128;
        let pos_hi = hi as u128;
        wire_nonneg_decimal_range(
            &mut trans,
            &mut acc,
            start,
            pos_lo,
            pos_hi,
            lim.max_dfa_states,
        )?;
    }
    Ok(ByteDfa::from_raw_parts(trans, acc, start))
}

/// Integer `multipleOf` residue DFA. Returns `Ok(None)` if every integer is a multiple.
pub(crate) fn compile_integer_multiple_of_dfa(
    mo: DecimalBound,
    lim: CompileLimits,
) -> Result<Option<ByteDfa>, CompileError> {
    if !mo.is_positive() {
        return Err(CompileError::InvalidJsonSchema(
            "'multipleOf' must be strictly positive".into(),
        ));
    }
    let modulus: u128 = if mo.exp10 >= 0 {
        if mo.exp10 > MAX_INT_DIGITS as i32 {
            // Only integer multiple in [-10^18+1, 10^18-1] is 0.
            return Ok(Some(ByteDfa::from_literal_bytes(b"0", lim)?));
        }
        let Some(pow) = 10u128.checked_pow(mo.exp10 as u32) else {
            return Ok(Some(ByteDfa::from_literal_bytes(b"0", lim)?));
        };
        let Some(prod) = mo.mantissa.unsigned_abs().checked_mul(pow) else {
            return Ok(Some(ByteDfa::from_literal_bytes(b"0", lim)?));
        };
        if prod > MAX_DOMAIN_INT as u128 {
            return Ok(Some(ByteDfa::from_literal_bytes(b"0", lim)?));
        }
        prod
    } else {
        let mut p = mo.mantissa.unsigned_abs();
        let neg_e = (-mo.exp10) as u32;
        let mut twos = 0u32;
        while twos < neg_e && p % 2 == 0 {
            p /= 2;
            twos += 1;
        }
        let mut fives = 0u32;
        while fives < neg_e && p % 5 == 0 {
            p /= 5;
            fives += 1;
        }
        if p > MAX_DOMAIN_INT as u128 {
            return Ok(Some(ByteDfa::from_literal_bytes(b"0", lim)?));
        }
        p
    };

    if modulus <= 1 {
        return Ok(None);
    }
    if modulus.saturating_add(4) > lim.max_dfa_states as u128 {
        return Err(CompileError::DfaStateLimitExceeded {
            limit: lim.max_dfa_states,
        });
    }
    let m = modulus as usize;
    // 0 = start, 1 = zero_acc, 2 = after_minus, 3..3+m = rem[0..m]
    let mut trans = vec![[DEAD_STATE; 256]; 3 + m];
    let mut acc = vec![false; 3 + m];
    acc[1] = true;
    acc[3] = true;
    trans[0][b'0' as usize] = 1;
    trans[0][b'-' as usize] = 2;
    for d in 1..=9usize {
        let dst = (3 + (d % m)) as u32;
        trans[0][b'0' as usize + d] = dst;
        trans[2][b'0' as usize + d] = dst;
    }
    for r in 0..m {
        let st = 3 + r;
        for d in 0..=9usize {
            let nxt = (r * 10 + d) % m;
            trans[st][b'0' as usize + d] = (3 + nxt) as u32;
        }
    }
    Ok(Some(ByteDfa::from_raw_parts(trans, acc, 0)))
}

fn pow10_mod(exp: u8, m: usize) -> usize {
    let mut acc = 1usize % m;
    for _ in 0..exp {
        acc = (acc * 10) % m;
    }
    acc
}

/// Decimal `multipleOf` residue DFA over the 18-int / 12-frac domain.
/// Returns `Ok(None)` if every number in the 18-int / 12-frac domain is a multiple.
pub(crate) fn compile_number_multiple_of_dfa(
    mo: DecimalBound,
    lim: CompileLimits,
) -> Result<Option<ByteDfa>, CompileError> {
    if !mo.is_positive() {
        return Err(CompileError::InvalidJsonSchema(
            "'multipleOf' must be strictly positive".into(),
        ));
    }

    let (m_int, scale): (u128, u8) = if mo.exp10 >= 0 {
        if mo.exp10 > MAX_INT_DIGITS as i32 {
            return Ok(Some(compile_number_range_dfa(0, 0, lim)?));
        }
        let Some(pow) = 10u128.checked_pow(mo.exp10 as u32) else {
            return Ok(Some(compile_number_range_dfa(0, 0, lim)?));
        };
        let Some(prod) = mo.mantissa.unsigned_abs().checked_mul(pow) else {
            return Ok(Some(compile_number_range_dfa(0, 0, lim)?));
        };
        if prod > MAX_DOMAIN_INT as u128 {
            return Ok(Some(compile_number_range_dfa(0, 0, lim)?));
        }
        (prod, 0)
    } else if -mo.exp10 <= i32::from(MAX_FRAC_DIGITS) {
        (mo.mantissa.unsigned_abs(), (-mo.exp10) as u8)
    } else {
        // `-mo.exp10 > 12`: `k / 10^12 = t * m / 10^(-e)` <=> `k * 10^(-e - 12) = t * m`.
        let extra = (-mo.exp10 - i32::from(MAX_FRAC_DIGITS)) as u32;
        let mut p = mo.mantissa.unsigned_abs();
        let mut twos = 0u32;
        while twos < extra && p % 2 == 0 {
            p /= 2;
            twos += 1;
        }
        let mut fives = 0u32;
        while fives < extra && p % 5 == 0 {
            p /= 5;
            fives += 1;
        }
        if p > MAX_DOMAIN_SCALED12 as u128 {
            return Ok(Some(compile_number_range_dfa(0, 0, lim)?));
        }
        (p, MAX_FRAC_DIGITS)
    };

    if m_int <= 1 && scale == MAX_FRAC_DIGITS {
        return Ok(None);
    }

    let est = m_int
        .saturating_mul(u128::from(scale) + 2)
        .saturating_add(5);
    if est > lim.max_dfa_states as u128 {
        return Err(CompileError::DfaStateLimitExceeded {
            limit: lim.max_dfa_states,
        });
    }

    let m = m_int as usize;
    let s = scale as usize;
    // Layout:
    // 0 = start
    // 1 = pos_zero (acc, '.' -> dot_rem[0])
    // 2 = after_minus
    // 3 = neg_zero (not acc, '.' -> dot_rem[0])
    // 4 = trailing_zero (acc, '0' -> trailing_zero)
    // int_base = 5, len m
    // dot_base = 5 + m, len m
    // frac_base = 5 + 2*m, len s * m (f = 1..=s mapped to (f-1)*m + r)
    let int_base = 5usize;
    let dot_base = int_base + m;
    let frac_base = dot_base + m;
    let total = frac_base + s * m;

    let mut trans = vec![[DEAD_STATE; 256]; total];
    let mut acc = vec![false; total];
    acc[1] = true;
    acc[4] = true;

    trans[0][b'0' as usize] = 1;
    trans[0][b'-' as usize] = 2;
    trans[1][b'.' as usize] = dot_base as u32;
    trans[2][b'0' as usize] = 3;
    trans[3][b'.' as usize] = dot_base as u32;
    trans[4][b'0' as usize] = 4;

    for d in 1..=9usize {
        let dst = (int_base + (d % m)) as u32;
        trans[0][b'0' as usize + d] = dst;
        trans[2][b'0' as usize + d] = dst;
    }

    let mult_int = pow10_mod(scale, m);
    for r in 0..m {
        let ist = int_base + r;
        if (r * mult_int) % m == 0 {
            acc[ist] = true;
        }
        for d in 0..=9usize {
            let nxt = (r * 10 + d) % m;
            trans[ist][b'0' as usize + d] = (int_base + nxt) as u32;
        }
        trans[ist][b'.' as usize] = (dot_base + r) as u32;

        let dst_dot = dot_base + r;
        if s == 0 {
            if r == 0 {
                trans[dst_dot][b'0' as usize] = 4;
            }
        } else {
            for d in 0..=9usize {
                let nxt = (r * 10 + d) % m;
                trans[dst_dot][b'0' as usize + d] = (frac_base + nxt) as u32;
            }
        }
    }

    for f in 1..=s {
        let mult_f = pow10_mod((s - f) as u8, m);
        let row_base = frac_base + (f - 1) * m;
        for r in 0..m {
            let fst = row_base + r;
            if (r * mult_f) % m == 0 {
                acc[fst] = true;
            }
            if f < s {
                let next_row = frac_base + f * m;
                for d in 0..=9usize {
                    let nxt = (r * 10 + d) % m;
                    trans[fst][b'0' as usize + d] = (next_row + nxt) as u32;
                }
            } else if r == 0 {
                trans[fst][b'0' as usize] = 4;
            }
        }
    }

    Ok(Some(ByteDfa::from_raw_parts(trans, acc, 0)))
}

/// Compile a constrained JSON integer or number DFA over the 18-int / 12-frac non-exponent domain.
/// When `canonical_only` is `true`, intersects with `L_canon_num` (required inside `oneOf`).
pub(crate) fn compile_constrained_json_number(
    is_integer: bool,
    constraints: &NumericConstraints,
    canonical_only: bool,
    lim: CompileLimits,
) -> Result<ByteDfa, CompileError> {
    if is_integer {
        let mut lo = MIN_DOMAIN_INT;
        let mut hi = MAX_DOMAIN_INT;
        if let Some(mn) = constraints.minimum {
            let Some(c) = mn.ceil_int(false) else {
                return Ok(ByteDfa::empty());
            };
            lo = lo.max(c);
        }
        if let Some(emn) = constraints.exclusive_minimum {
            let Some(c) = emn.ceil_int(true) else {
                return Ok(ByteDfa::empty());
            };
            lo = lo.max(c);
        }
        if let Some(mx) = constraints.maximum {
            let Some(f) = mx.floor_int(false) else {
                return Ok(ByteDfa::empty());
            };
            hi = hi.min(f);
        }
        if let Some(emx) = constraints.exclusive_maximum {
            let Some(f) = emx.floor_int(true) else {
                return Ok(ByteDfa::empty());
            };
            hi = hi.min(f);
        }
        if lo > hi {
            return Ok(ByteDfa::empty());
        }
        let mut dfa = compile_integer_range_dfa(lo, hi, lim)?;
        if let Some(mo) = constraints.multiple_of {
            if let Some(mod_dfa) = compile_integer_multiple_of_dfa(mo, lim)? {
                dfa = dfa.intersect(&mod_dfa, lim)?;
            }
        }
        return Ok(dfa);
    }

    let mut lo = MIN_DOMAIN_SCALED12;
    let mut hi = MAX_DOMAIN_SCALED12;
    if let Some(mn) = constraints.minimum {
        let Some(c) = mn.ceil_scaled12(false) else {
            return Ok(ByteDfa::empty());
        };
        lo = lo.max(c);
    }
    if let Some(emn) = constraints.exclusive_minimum {
        let Some(c) = emn.ceil_scaled12(true) else {
            return Ok(ByteDfa::empty());
        };
        lo = lo.max(c);
    }
    if let Some(mx) = constraints.maximum {
        let Some(f) = mx.floor_scaled12(false) else {
            return Ok(ByteDfa::empty());
        };
        hi = hi.min(f);
    }
    if let Some(emx) = constraints.exclusive_maximum {
        let Some(f) = emx.floor_scaled12(true) else {
            return Ok(ByteDfa::empty());
        };
        hi = hi.min(f);
    }
    if lo > hi {
        return Ok(ByteDfa::empty());
    }

    let mut dfa = compile_number_range_dfa(lo, hi, lim)?;
    if let Some(mo) = constraints.multiple_of {
        if let Some(mod_dfa) = compile_number_multiple_of_dfa(mo, lim)? {
            dfa = dfa.intersect(&mod_dfa, lim)?;
        }
    }
    if canonical_only && !dfa.is_empty() {
        let canon = compile_canonical_number_dfa(lim)?;
        dfa = dfa.intersect(&canon, lim)?;
    }
    Ok(dfa)
}
