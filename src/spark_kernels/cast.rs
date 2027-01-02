//! Vectorized Spark cast scalar kernels:
//! - `spark.cast_str_to_date@1` (`CAST(STRING AS DATE)`)
//! - `spark.cast_str_to_timestamp@1` (`CAST(STRING AS TIMESTAMP | TIMESTAMP_NTZ)`)
//! - `spark.cast_str_to_decimal@1` (`CAST(STRING AS DECIMAL(p, s))`)
//! - `spark.cast_to_binary@1` (`CAST(STRING | BYTE | SHORT | INT | LONG AS BINARY)`)
//! - `spark.cast_float_to_timestamp@1` (`CAST(FLOAT | DOUBLE AS TIMESTAMP)`)
//! - `spark.cast_bool_to_str@1` (`CAST(BOOLEAN AS STRING)`)
//! - `spark.cast_date_to_timestamp@1` (`CAST(DATE AS TIMESTAMP | TIMESTAMP_NTZ)`)
//! - `spark.cast_ts_tz_convert@1` (`CAST(TIMESTAMP <-> TIMESTAMP_NTZ)`)
//! - `spark.cast_legacy_narrow@1` (`CAST(LONG|INT|SHORT AS INT|SHORT|BYTE)` in Legacy mode)

use std::str::FromStr;
use std::sync::Arc;

use chrono::{Datelike, NaiveDate, NaiveDateTime, Offset, TimeZone, Timelike};
use chrono_tz::Tz;
use goose_common::{ErrorCode, UserErrorDetail};
use goose_function::{
    BoundUdf, DriverContext, EvalContext, FunctionError, FunctionId, NullHandling, ResolveRequest,
    ResolvedSignature, ScalarBatch, ScalarUdf, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{Fallibility, Volatility};
use goose_types::DataType;
use goose_vector::{
    BinaryViewBuilder, FlatVector, MutableBitmap, MutableBuffer, StringViewBuilder, Vector,
};
use serde::{Deserialize, Serialize};

use crate::errors::{ANSI, SparkErrorSite, SparkExceptionKind};

use super::datetime::{AnsiPayload, civil_from_days, days_from_civil};
use super::decimal::MAX_DECIMAL_U128;
use super::interval::plain_arithmetic_error;
use super::{KERNEL_VERSION, SPARK_NAMESPACE};

const MICROS_PER_SEC: i64 = 1_000_000;
const MICROS_PER_DAY: i64 = 86_400_000_000;

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkCastStrToDateUdf))?;
    builder.register_scalar(Arc::new(SparkCastStrToTimestampUdf))?;
    builder.register_scalar(Arc::new(SparkCastStrToDecimalUdf))?;
    builder.register_scalar(Arc::new(SparkCastToBinaryUdf))?;
    builder.register_scalar(Arc::new(SparkCastFloatToTimestampUdf))?;
    builder.register_scalar(Arc::new(SparkCastBoolToStrUdf))?;
    builder.register_scalar(Arc::new(SparkCastDateToTimestampUdf))?;
    builder.register_scalar(Arc::new(SparkCastTsTzConvertUdf))?;
    builder.register_scalar(Arc::new(SparkCastLegacyNarrowUdf))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Spark ZoneId resolution (Java ZoneId.of + ZoneId.SHORT_IDS)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparkZone {
    Fixed(i32),
    Iana(Tz),
}

fn java_short_zone_id(s: &str) -> Option<&'static str> {
    Some(match s {
        "ACT" => "Australia/Darwin",
        "AET" => "Australia/Sydney",
        "AGT" => "America/Argentina/Buenos_Aires",
        "ART" => "Africa/Cairo",
        "AST" => "America/Anchorage",
        "BET" => "America/Sao_Paulo",
        "BST" => "Asia/Dhaka",
        "CAT" => "Africa/Harare",
        "CNT" => "America/St_Johns",
        "CST" => "America/Chicago",
        "CTT" => "Asia/Shanghai",
        "EAT" => "Africa/Addis_Ababa",
        "ECT" => "Europe/Paris",
        "IET" => "America/Indiana/Indianapolis",
        "IST" => "Asia/Kolkata",
        "JST" => "Asia/Tokyo",
        "MIT" => "Pacific/Apia",
        "NET" => "Asia/Yerevan",
        "NST" => "Pacific/Auckland",
        "PLT" => "Asia/Karachi",
        "PNT" => "America/Phoenix",
        "PRT" => "America/Puerto_Rico",
        "PST" => "America/Los_Angeles",
        "SST" => "Pacific/Guadalcanal",
        "VST" => "Asia/Ho_Chi_Minh",
        "EST" => "-05:00",
        "MST" => "-07:00",
        "HST" => "-10:00",
        _ => return None,
    })
}

fn parse_zone_offset_secs(s: &str) -> Option<i32> {
    // Java ZoneId.of accepts uppercase "Z", "UTC", "GMT", "UT" (rejects lowercase "z").
    if matches!(s, "Z" | "UTC" | "GMT" | "UT") {
        return Some(0);
    }
    let rest = s
        .strip_prefix("UTC")
        .or_else(|| s.strip_prefix("GMT"))
        .or_else(|| s.strip_prefix("UT"))
        .unwrap_or(s);
    let (sign, digits) = if let Some(r) = rest.strip_prefix('+') {
        (1i32, r)
    } else if let Some(r) = rest.strip_prefix('-') {
        (-1i32, r)
    } else {
        return None;
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit() || b == b':') {
        return None;
    }
    let (h, m, sec): (i32, i32, i32) = if digits.contains(':') {
        let mut parts = digits.split(':');
        let h_str = parts.next()?;
        let m_str = parts.next()?;
        let s_str = parts.next();
        if parts.next().is_some() {
            return None;
        }
        // SparkDateTimeUtils.getZoneId supports (+|-)h:mm and (+|-)hh:m (and (+|-)h:m).
        let valid_m = match s_str {
            None => (1..=2).contains(&m_str.len()),
            Some(_) => m_str.len() == 2,
        };
        if !(1..=2).contains(&h_str.len()) || !valid_m {
            return None;
        }
        let sec = match s_str {
            Some(ss) => {
                if ss.len() != 2 {
                    return None;
                }
                ss.parse().ok()?
            }
            None => 0,
        };
        (h_str.parse().ok()?, m_str.parse().ok()?, sec)
    } else {
        match digits.len() {
            1 | 2 => (digits.parse().ok()?, 0, 0),
            4 => (digits[0..2].parse().ok()?, digits[2..4].parse().ok()?, 0),
            6 => (
                digits[0..2].parse().ok()?,
                digits[2..4].parse().ok()?,
                digits[4..6].parse().ok()?,
            ),
            _ => return None,
        }
    };
    if h > 18 || m > 59 || sec > 59 {
        return None;
    }
    let total = h * 3600 + m * 60 + sec;
    if total > 18 * 3600 {
        return None;
    }
    Some(sign * total)
}

/// Java `String.trim()`: strips the code points `<= U+0020` only (not `U+00A0` or other
/// Unicode spaces).
pub fn java_trim(s: &str) -> &str {
    s.trim_matches(|c: char| c <= ' ')
}

/// Whether `convertSpecialDate` / `convertSpecialTimestamp` may read `s` as a special value: a
/// leading `epoch`, `now`, `today`, `yesterday` or `tomorrow` word after Java trimming. What
/// follows the word (a zone, or garbage Spark would reject) is not checked.
pub fn is_special_datetime_word(s: &str) -> bool {
    let word = java_trim(s);
    let word = &word[..word.bytes().take_while(u8::is_ascii_alphabetic).count()];
    ["epoch", "now", "today", "yesterday", "tomorrow"].iter().any(|k| word.eq_ignore_ascii_case(k))
}

pub fn resolve_spark_zone(name: &str) -> Option<SparkZone> {
    let trimmed = java_trim(name);
    if trimmed.is_empty() {
        return None;
    }
    let mapped = java_short_zone_id(trimmed).unwrap_or(trimmed);
    if let Some(secs) = parse_zone_offset_secs(mapped) {
        return Some(SparkZone::Fixed(secs));
    }
    // `ROC` is a `chrono-tz` ID that `ZoneId.of` never accepts.
    if mapped == "ROC" {
        return None;
    }
    Tz::from_str(mapped).ok().map(SparkZone::Iana)
}

/// Zone IDs whose validity `chrono-tz` cannot decide for Spark: the JDK 17 `SystemV/*` IDs,
/// which `chrono-tz` lacks, and `America/Coyhaique`, which JDK 17 only knows from tzdb 2025b
/// (17.0.16) on. An explicit zone argument naming one is refused rather than resolved or
/// reported as invalid.
pub fn is_unverified_zone_id(name: &str) -> bool {
    UNVERIFIED_ZONE_IDS.contains(&name)
}

pub(super) const UNVERIFIED_ZONE_IDS: [&str; 14] = [
    "America/Coyhaique",
    "SystemV/AST4",
    "SystemV/AST4ADT",
    "SystemV/CST6",
    "SystemV/CST6CDT",
    "SystemV/EST5",
    "SystemV/EST5EDT",
    "SystemV/HST10",
    "SystemV/MST7",
    "SystemV/MST7MDT",
    "SystemV/PST8",
    "SystemV/PST8PDT",
    "SystemV/YST9",
    "SystemV/YST9YDT",
];

/// Whether a `stringToTimestamp` input names a zone in [`is_unverified_zone_id`].
pub fn names_unverified_zone(s: &str) -> bool {
    // Every such ID has a `/`: skip the second parse for the common input.
    s.contains('/')
        && parse_spark_ts_unresolved(s).and_then(|(_, z)| z).is_some_and(|z| is_unverified_zone_id(java_trim(z)))
}

/// `SparkDateTimeUtils.getZoneId` on a zone argument: unlike the session zone, the string is
/// not trimmed, so `' UTC'` is invalid.
pub fn resolve_spark_zone_exact(name: &str) -> Option<SparkZone> {
    if java_trim(name) != name {
        return None;
    }
    resolve_spark_zone(name)
}

/// Earliest year at which `chrono-tz 0.10.4` stops generating recurring DST transitions
/// (America/Santiago ends in Sep 2099; US/Europe zones end in Nov 2099). Every year `< 2099`
/// has complete tzdb transitions; years `>= 2099` fail closed with `U-literal-zone`, except
/// the `America/Los_Angeles` pattern-parse times that `SparkZone::past_horizon_rules_all`
/// proves.
const IANA_TRANSITION_HORIZON_YEAR: i64 = 2099;

/// Inclusive year ranges in which offsets in `tz` differ between JDK 17.0.12 (tzdb 2024a) and
/// `chrono-tz 0.10.4` (tzdb 2025b), widened by three days on each side so that a local year and
/// the UTC year of the same instant are both covered. Derived by comparing the total offset of
/// every zone known to both at every transition instant of either side from before year 1 to
/// 2100 (`i64::MIN` marks an initial offset that differs). 42 of the 590 shared zones differ:
/// tzdb 2024b made `CET`, `EET`, `MET`, `WET` and the `*ST*DT` rule zones links and rewrote
/// early Mexico, Portugal and Mongolia data; 2025a rewrote early Philippines data and dropped
/// DST in Paraguay from 2025; 2025b moved the 1978 Iran change.
fn iana_divergent_years(tz: Tz) -> &'static [(i64, i64)] {
    match tz {
        Tz::MST7MDT => &[(i64::MIN, 1883), (1920, 1921), (1965, 1966)],
        Tz::CST6CDT | Tz::EST5EDT => &[(i64::MIN, 1883), (1920, 1941), (1946, 1966)],
        Tz::PST8PDT => &[(i64::MIN, 1883), (1948, 1966)],
        Tz::Asia__Manila => {
            &[(i64::MIN, 1899), (1937, 1937), (1941, 1942), (1944, 1945), (1954, 1954), (1977, 1978), (1990, 1990)]
        }
        Tz::Asia__Choibalsan => &[(i64::MIN, 1905), (1983, 2008)],
        Tz::Africa__Blantyre
        | Tz::Africa__Bujumbura
        | Tz::Africa__Gaborone
        | Tz::Africa__Harare
        | Tz::Africa__Kigali
        | Tz::Africa__Lubumbashi
        | Tz::Africa__Lusaka
        | Tz::Africa__Maputo => &[(i64::MIN, 1909)],
        Tz::WET => &[
            (i64::MIN, 1912),
            (1916, 1921),
            (1924, 1924),
            (1926, 1929),
            (1931, 1932),
            (1934, 1977),
            (1981, 1985),
            (1992, 1996),
        ],
        Tz::CET | Tz::MET => &[(i64::MIN, 1914), (1916, 1916), (1918, 1940), (1944, 1944), (1946, 1946)],
        Tz::EET => &[(i64::MIN, 1916), (1932, 1932), (1941, 1944), (1952, 1952), (1975, 1980)],
        Tz::Asia__Dili => &[(1911, 1912)],
        Tz::Atlantic__Madeira => &[(1917, 1921), (1924, 1924), (1940, 1940), (1977, 1986)],
        Tz::Atlantic__Azores => &[(1917, 1921), (1924, 1924), (1940, 1940), (1977, 1993)],
        Tz::Europe__Lisbon | Tz::Portugal => &[(1917, 1921), (1924, 1924), (1940, 1940), (1978, 1985)],
        Tz::America__Monterrey => &[(1921, 1927), (1930, 1932)],
        Tz::America__Bahia_Banderas | Tz::America__Hermosillo | Tz::America__Mazatlan | Tz::Mexico__BajaSur => {
            &[(1927, 1927), (1931, 1931), (1949, 1970)]
        }
        Tz::America__Chihuahua
        | Tz::America__Ciudad_Juarez
        | Tz::America__Mexico_City
        | Tz::America__Ojinaga
        | Tz::Mexico__General => &[(1927, 1927), (1931, 1931)],
        Tz::America__Ensenada | Tz::America__Santa_Isabel | Tz::America__Tijuana | Tz::Mexico__BajaNorte => {
            &[(1927, 1927), (1945, 1945), (1950, 1952)]
        }
        Tz::Asia__Tehran | Tz::Iran => &[(1978, 1979)],
        Tz::America__Cancun => &[(1981, 1981), (1983, 1997)],
        Tz::America__Merida => &[(1981, 1982)],
        Tz::America__Asuncion => &[(2025, i64::MAX)],
        _ => &[],
    }
}

/// Whether conversions in `tz` within `year` (local or UTC) match JDK 17.0.12.
fn iana_year_aligned(tz: Tz, year: i64) -> bool {
    year < IANA_TRANSITION_HORIZON_YEAR && !iana_divergent_years(tz).iter().any(|&(lo, hi)| (lo..=hi).contains(&year))
}

/// Earliest year at which any IANA timezone has a transition is 1844-12-31. All years `< 1800`
/// (including `chrono::NaiveDate::MIN` = -262143) use the exact initial LMT offset (`timespans().first`)
/// via `i128` arithmetic, avoiding `chrono::NaiveDateTime` underflow panics.
const IANA_PRE_TRANSITION_YEAR: i64 = 1800;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZoneConvError {
    Overflow,
    UnsupportedIanaRange,
}

fn iana_lmt_offset_secs(tz: chrono_tz::Tz) -> i32 {
    // Earliest transition across the entire IANA tzdb (chrono-tz 0.10.4) is 1844-12-31.
    // Querying 1800-01-01 00:00:00 UTC returns the exact initial LMT offset (`timespans().first`).
    let ref_dt = NaiveDate::from_ymd_opt(1800, 1, 1)
        .expect("1800-01-01 valid")
        .and_hms_opt(0, 0, 0)
        .expect("00:00:00 valid");
    tz.from_utc_datetime(&ref_dt).offset().fix().local_minus_utc()
}

// Offsets (seconds east of UTC) in force before and after the gap that contains local `ndt`.
fn gap_offsets(tz: Tz, ndt: &NaiveDateTime) -> Option<(i32, i32)> {
    let offset_near = |delta: chrono::Duration| match tz.from_local_datetime(&ndt.checked_add_signed(delta)?) {
        chrono::offset::LocalResult::Single(d) | chrono::offset::LocalResult::Ambiguous(d, _) => {
            Some(d.offset().fix().local_minus_utc())
        }
        chrono::offset::LocalResult::None => None,
    };
    let (mut before, mut after) = (None, None);
    for hrs in [2i64, 24, 36, 48] {
        before = before.or_else(|| offset_near(chrono::Duration::hours(-hrs)));
        after = after.or_else(|| offset_near(chrono::Duration::hours(hrs)));
    }
    Some((before?, after?))
}

impl SparkZone {
    /// Spark `daysToMicros`: `LocalDate.atStartOfDay(zone)`. A midnight inside a gap resolves
    /// to the first valid local time after the transition. That differs from the
    /// `ZonedDateTime.ofLocal` shift (midnight plus the gap length) when the gap starts before
    /// midnight, e.g. `America/Toronto` 1919-03-30 23:30 -> 00:30.
    pub fn start_of_day_micros_checked(self, days: i32) -> Result<i64, ZoneConvError> {
        let (y, m, d) = civil_from_days(i64::from(days));
        if let SparkZone::Iana(tz) = self
            && y >= IANA_PRE_TRANSITION_YEAR
            && iana_year_aligned(tz, y)
            && let Some(ndt) = NaiveDate::from_ymd_opt(y as i32, m, d).and_then(|nd| nd.and_hms_opt(0, 0, 0))
            && matches!(tz.from_local_datetime(&ndt), chrono::offset::LocalResult::None)
        {
            let (ob, oa) = gap_offsets(tz, &ndt).ok_or(ZoneConvError::UnsupportedIanaRange)?;
            let offset_at = |secs: i64| {
                chrono::DateTime::from_timestamp(secs, 0)
                    .map(|t| tz.offset_from_utc_datetime(&t.naive_utc()).fix().local_minus_utc())
            };
            // The transition instant `t` satisfies `midnight - oa < t <= midnight - ob`:
            // bisect for the first second at which the later offset is in force.
            let midnight = ndt.and_utc().timestamp();
            let (mut lo, mut hi) = (midnight - i64::from(oa), midnight - i64::from(ob));
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                if offset_at(mid).ok_or(ZoneConvError::UnsupportedIanaRange)? == oa {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            // `hi` must be the transition itself. Probed offsets that belong to another
            // transition break that, so refuse rather than return an unproven instant.
            if hi <= lo || offset_at(hi) != Some(oa) || offset_at(hi - 1) == Some(oa) {
                return Err(ZoneConvError::UnsupportedIanaRange);
            }
            return hi.checked_mul(MICROS_PER_SEC).ok_or(ZoneConvError::Overflow);
        }
        self.local_to_utc_micros_checked(y, m, d, 0, 0, 0, 0)
    }

    /// Checked local date-time to UTC epoch microseconds conversion that never silently falls back
    /// to UTC offset 0 or a frozen post-transition DST offset for IANA zones.
    pub fn local_to_utc_micros_checked(
        self,
        year: i64,
        month: u32,
        day: u32,
        hour: u32,
        min: u32,
        sec: u32,
        micro: u32,
    ) -> Result<i64, ZoneConvError> {
        self.local_to_utc_micros_checked_prefer(year, month, day, hour, min, sec, micro, None)
    }

    /// `local_to_utc_micros_checked` with Java `ZonedDateTime.ofLocal(local, zone, preferred)`
    /// overlap resolution: a local time inside a DST fall-back overlap keeps
    /// `preferred_offset_secs` when it is one of the two valid offsets, else the earlier one.
    #[allow(clippy::too_many_arguments)]
    pub fn local_to_utc_micros_checked_prefer(
        self,
        year: i64,
        month: u32,
        day: u32,
        hour: u32,
        min: u32,
        sec: u32,
        micro: u32,
        preferred_offset_secs: Option<i32>,
    ) -> Result<i64, ZoneConvError> {
        if !(1..=12).contains(&month)
            || day < 1
            || day > days_in_month_civil(year, month)
            || hour > 23
            || min > 59
            || sec > 59
            || micro > 999_999
        {
            return Err(ZoneConvError::Overflow);
        }
        let time_us = i128::from(hour) * 3_600_000_000
            + i128::from(min) * 60_000_000
            + i128::from(sec) * 1_000_000
            + i128::from(micro);
        match self {
            SparkZone::Fixed(offset_secs) => {
                let days = days_from_civil(year, month, day);
                let total_us = i128::from(days) * i128::from(MICROS_PER_DAY)
                    + time_us
                    - i128::from(offset_secs) * i128::from(MICROS_PER_SEC);
                i64::try_from(total_us).map_err(|_| ZoneConvError::Overflow)
            }
            SparkZone::Iana(tz) => {
                if !iana_year_aligned(tz, year) {
                    // The JDK offset is unknown here, but none (at most 18h) brings a local
                    // time this far beyond the `i64` micros range back into it: the overflow
                    // is certain whatever the JDK rules are.
                    let wall = i128::from(days_from_civil(year, month, day)) * i128::from(MICROS_PER_DAY) + time_us;
                    let slack = 18 * 3600 * i128::from(MICROS_PER_SEC);
                    let certain = wall - slack > i128::from(i64::MAX) || wall + slack < i128::from(i64::MIN);
                    return Err(if certain { ZoneConvError::Overflow } else { ZoneConvError::UnsupportedIanaRange });
                }
                if year < IANA_PRE_TRANSITION_YEAR {
                    // Before earliest IANA transition (1844-12-31): exact initial LMT offset
                    // (`timespans().first`) via `i128`, safely handling NaiveDate::MIN (-262143)
                    // and far-past years without ever risking chrono underflow panics.
                    let lmt_offset = iana_lmt_offset_secs(tz);
                    let days = days_from_civil(year, month, day);
                    let total_us = i128::from(days) * i128::from(MICROS_PER_DAY)
                        + time_us
                        - i128::from(lmt_offset) * i128::from(MICROS_PER_SEC);
                    return i64::try_from(total_us).map_err(|_| ZoneConvError::Overflow);
                }
                if let Ok(y32) = i32::try_from(year)
                    && let Some(nd) = NaiveDate::from_ymd_opt(y32, month, day)
                    && let Some(ndt) = nd.and_hms_micro_opt(hour, min, sec, micro)
                {
                    let dt = match tz.from_local_datetime(&ndt) {
                        chrono::offset::LocalResult::Single(dt) => dt,
                        chrono::offset::LocalResult::Ambiguous(early, late) => {
                            if preferred_offset_secs == Some(late.offset().fix().local_minus_utc()) {
                                late
                            } else {
                                early
                            }
                        }
                        chrono::offset::LocalResult::None => {
                            // A gap this code cannot walk is an engine limit, not a Spark
                            // overflow: refuse it instead of reporting `long overflow`.
                            let (ob, oa) =
                                gap_offsets(tz, &ndt).ok_or(ZoneConvError::UnsupportedIanaRange)?;
                            let gap = i64::from(oa - ob).max(0);
                            let shifted = ndt
                                .checked_add_signed(chrono::Duration::seconds(gap))
                                .ok_or(ZoneConvError::UnsupportedIanaRange)?;
                            match tz.from_local_datetime(&shifted) {
                                chrono::offset::LocalResult::Single(d)
                                | chrono::offset::LocalResult::Ambiguous(d, _) => d,
                                chrono::offset::LocalResult::None => {
                                    return Err(ZoneConvError::UnsupportedIanaRange);
                                }
                            }
                        }
                    };
                    let total_us = i128::from(dt.timestamp()) * i128::from(MICROS_PER_SEC)
                        + i128::from(dt.timestamp_subsec_micros());
                    i64::try_from(total_us).map_err(|_| ZoneConvError::Overflow)
                } else {
                    Err(ZoneConvError::UnsupportedIanaRange)
                }
            }
        }
    }

    /// Whether [`Self::local_to_utc_micros`] is exact for a local time past the IANA horizon:
    /// the wall-clock time has the zone's final offset, and no gap or overlap, under its
    /// yearly rules (see [`Self::past_horizon_rules_all`]).
    #[allow(clippy::too_many_arguments)]
    pub fn past_horizon_offset_settled(
        self,
        year: i64,
        month: u32,
        day: u32,
        hour: u32,
        min: u32,
        sec: u32,
        micro: u32,
    ) -> bool {
        if let SparkZone::Fixed(_) = self {
            return true;
        }
        let Some(utc) = self.local_to_utc_micros(year, month, day, hour, min, sec, micro) else {
            return false;
        };
        let wall = i128::from(days_from_civil(year, month, day)) * i128::from(MICROS_PER_DAY)
            + i128::from(hour) * 3_600_000_000
            + i128::from(min) * 60_000_000
            + i128::from(sec) * 1_000_000
            + i128::from(micro);
        let offset = wall - i128::from(utc);
        self.past_horizon_rules_all(year, month, day, hour, min, sec, micro, |r| match r {
            chrono::offset::LocalResult::Single(dt) => {
                i128::from(dt.offset().fix().local_minus_utc()) * i128::from(MICROS_PER_SEC) == offset
            }
            _ => false,
        })
    }

    /// Whether a local time past the IANA horizon is in no gap under the zone's yearly rules
    /// (see [`Self::past_horizon_rules_all`]), so that a round trip through an instant keeps it.
    #[allow(clippy::too_many_arguments)]
    pub fn past_horizon_gap_free(
        self,
        year: i64,
        month: u32,
        day: u32,
        hour: u32,
        min: u32,
        sec: u32,
        micro: u32,
    ) -> bool {
        self.past_horizon_rules_all(year, month, day, hour, min, sec, micro, |r| {
            !matches!(r, chrono::offset::LocalResult::None)
        })
    }

    /// `chrono-tz` keeps the zone's final offset past the horizon, while Java repeats the
    /// zone's yearly rules, which depend only on the calendar: every Gregorian year matches
    /// one of the 28 years 2071..=2098 in leap status and weekdays. What `ok` accepts for the
    /// wall-clock time in each of those years holds in Java for `year` too.
    ///
    /// This needs the JDK's tzdb and chrono-tz's tzdb to share the zone's yearly rules. That
    /// was checked for `America/Los_Angeles` only (JDK 17 tzdb 2024a against chrono-tz tzdb
    /// 2025b); other zones can differ (`America/Asuncion` dropped DST in 2025a), so every other
    /// IANA zone, and any year outside chrono's range, fails.
    #[allow(clippy::too_many_arguments)]
    fn past_horizon_rules_all(
        self,
        year: i64,
        month: u32,
        day: u32,
        hour: u32,
        min: u32,
        sec: u32,
        micro: u32,
        ok: impl Fn(chrono::offset::LocalResult<chrono::DateTime<Tz>>) -> bool,
    ) -> bool {
        let SparkZone::Iana(tz) = self else { return false };
        // The conversion to UTC can cross chrono's last year (+262142), so that year fails too.
        if tz != Tz::America__Los_Angeles
            || year < IANA_TRANSITION_HORIZON_YEAR
            || year >= i64::from(chrono::Datelike::year(&NaiveDate::MAX))
            || i32::try_from(year).ok().and_then(|y| NaiveDate::from_ymd_opt(y, month, day)).is_none()
        {
            return false;
        }
        (2071..=2098).filter(|y: &i32| day <= days_in_month_civil(i64::from(*y), month)).all(|y| {
            NaiveDate::from_ymd_opt(y, month, day)
                .and_then(|d| d.and_hms_micro_opt(hour, min, sec, micro))
                .is_some_and(|ndt| ok(tz.from_local_datetime(&ndt)))
        })
    }

    /// Converts a proleptic Gregorian local date-time in `self` to UTC epoch microseconds.
    pub fn local_to_utc_micros(
        self,
        year: i64,
        month: u32,
        day: u32,
        hour: u32,
        min: u32,
        sec: u32,
        micro: u32,
    ) -> Option<i64> {
        if !(1..=12).contains(&month)
            || day < 1
            || day > days_in_month_civil(year, month)
            || hour > 23
            || min > 59
            || sec > 59
            || micro > 999_999
        {
            return None;
        }
        let time_us = i64::from(hour) * 3_600_000_000
            + i64::from(min) * 60_000_000
            + i64::from(sec) * 1_000_000
            + i64::from(micro);
        match self {
            SparkZone::Fixed(offset_secs) => {
                let days = days_from_civil(year, month, day);
                let total_us = i128::from(days) * i128::from(MICROS_PER_DAY)
                    + i128::from(time_us)
                    - i128::from(offset_secs) * i128::from(MICROS_PER_SEC);
                i64::try_from(total_us).ok()
            }
            SparkZone::Iana(tz) => {
                if year < IANA_PRE_TRANSITION_YEAR {
                    let lmt_offset = iana_lmt_offset_secs(tz);
                    let days = days_from_civil(year, month, day);
                    let total_us = i128::from(days) * i128::from(MICROS_PER_DAY)
                        + i128::from(time_us)
                        - i128::from(lmt_offset) * i128::from(MICROS_PER_SEC);
                    return i64::try_from(total_us).ok();
                }
                let y32 = i32::try_from(year).ok()?;
                if let Some(nd) = NaiveDate::from_ymd_opt(y32, month, day)
                    && let Some(ndt) = nd.and_hms_micro_opt(hour, min, sec, micro)
                {
                    let dt = match tz.from_local_datetime(&ndt) {
                        chrono::offset::LocalResult::Single(dt) => dt,
                        chrono::offset::LocalResult::Ambiguous(early, _late) => early,
                        chrono::offset::LocalResult::None => {
                            // Java ZonedDateTime.of(local, zone) advances across a DST/dateline gap
                            // (including 24h jumps such as Pacific/Apia 2011-12-30) by the gap duration.
                            let mut off_before = None;
                            let mut off_after = None;
                            for hrs in [2i64, 24, 36, 48] {
                                if off_before.is_none()
                                    && let Some(before) =
                                        ndt.checked_sub_signed(chrono::Duration::hours(hrs))
                                    && let chrono::offset::LocalResult::Single(d)
                                    | chrono::offset::LocalResult::Ambiguous(d, _) =
                                        tz.from_local_datetime(&before)
                                {
                                    off_before = Some(d.offset().fix().local_minus_utc());
                                }
                                if off_after.is_none()
                                    && let Some(after) =
                                        ndt.checked_add_signed(chrono::Duration::hours(hrs))
                                    && let chrono::offset::LocalResult::Single(d)
                                    | chrono::offset::LocalResult::Ambiguous(d, _) =
                                        tz.from_local_datetime(&after)
                                {
                                    off_after = Some(d.offset().fix().local_minus_utc());
                                }
                                if off_before.is_some() && off_after.is_some() {
                                    break;
                                }
                            }
                            let (Some(ob), Some(oa)) = (off_before, off_after) else {
                                return None;
                            };
                            let gap = i64::from(oa - ob).max(0);
                            let shifted = ndt.checked_add_signed(chrono::Duration::seconds(gap))?;
                            match tz.from_local_datetime(&shifted) {
                                chrono::offset::LocalResult::Single(d)
                                | chrono::offset::LocalResult::Ambiguous(d, _) => d,
                                chrono::offset::LocalResult::None => return None,
                            }
                        }
                    };
                    let total_us = i128::from(dt.timestamp()) * i128::from(MICROS_PER_SEC)
                        + i128::from(dt.timestamp_subsec_micros());
                    i64::try_from(total_us).ok()
                } else {
                    // Extended future year outside chrono::NaiveDate range.
                    let days = days_from_civil(year, month, day);
                    let total_us = i128::from(days) * i128::from(MICROS_PER_DAY) + i128::from(time_us);
                    i64::try_from(total_us).ok()
                }
            }
        }
    }

    /// Checked UTC epoch microseconds to local `(year, month, day, hour, min, sec, micro)` that
    /// uses `i128` for fixed offsets and rejects IANA dates beyond `chrono-tz`'s DST horizon.
    pub fn utc_micros_to_local_checked(
        self,
        micros: i64,
    ) -> Result<(i64, u32, u32, u32, u32, u32, u32), ZoneConvError> {
        match self {
            SparkZone::Fixed(offset_secs) => {
                let shifted =
                    i128::from(micros) + i128::from(offset_secs) * i128::from(MICROS_PER_SEC);
                let secs = shifted.div_euclid(i128::from(MICROS_PER_SEC));
                let micro = shifted.rem_euclid(i128::from(MICROS_PER_SEC)) as u32;
                let days = secs.div_euclid(86_400) as i64;
                let sod = secs.rem_euclid(86_400) as u32;
                let (y, m, d) = civil_from_days(days);
                Ok((y, m, d, sod / 3600, (sod / 60) % 60, sod % 60, micro))
            }
            SparkZone::Iana(tz) => {
                let secs = micros.div_euclid(MICROS_PER_SEC);
                let micro = micros.rem_euclid(MICROS_PER_SEC) as u32;
                let utc_days = secs.div_euclid(86_400);
                let (utc_y, _, _) = civil_from_days(utc_days);
                if utc_y > IANA_TRANSITION_HORIZON_YEAR {
                    return Err(ZoneConvError::UnsupportedIanaRange);
                }
                if utc_y < IANA_PRE_TRANSITION_YEAR {
                    let lmt_offset = iana_lmt_offset_secs(tz);
                    let shifted =
                        i128::from(micros) + i128::from(lmt_offset) * i128::from(MICROS_PER_SEC);
                    let lsecs = shifted.div_euclid(i128::from(MICROS_PER_SEC));
                    let lmicro = shifted.rem_euclid(i128::from(MICROS_PER_SEC)) as u32;
                    let days = lsecs.div_euclid(86_400) as i64;
                    let sod = lsecs.rem_euclid(86_400) as u32;
                    let (y, m, d) = civil_from_days(days);
                    if !iana_year_aligned(tz, y) {
                        return Err(ZoneConvError::UnsupportedIanaRange);
                    }
                    return Ok((y, m, d, sod / 3600, (sod / 60) % 60, sod % 60, lmicro));
                }
                if let Some(utc) = chrono::DateTime::from_timestamp(secs, micro * 1000) {
                    let local = utc.with_timezone(&tz);
                    let ly = i64::from(local.year());
                    if !iana_year_aligned(tz, ly) {
                        return Err(ZoneConvError::UnsupportedIanaRange);
                    }
                    Ok((
                        ly,
                        local.month(),
                        local.day(),
                        local.hour(),
                        local.minute(),
                        local.second(),
                        micro,
                    ))
                } else {
                    Err(ZoneConvError::UnsupportedIanaRange)
                }
            }
        }
    }

    /// Converts UTC epoch microseconds to local `(year, month, day, hour, min, sec, micro)` in `self`.
    pub fn utc_micros_to_local(self, micros: i64) -> (i64, u32, u32, u32, u32, u32, u32) {
        match self {
            SparkZone::Fixed(offset_secs) => {
                let shifted =
                    i128::from(micros) + i128::from(offset_secs) * i128::from(MICROS_PER_SEC);
                let secs = shifted.div_euclid(i128::from(MICROS_PER_SEC));
                let micro = shifted.rem_euclid(i128::from(MICROS_PER_SEC)) as u32;
                let days = secs.div_euclid(86_400) as i64;
                let sod = secs.rem_euclid(86_400) as u32;
                let (y, m, d) = civil_from_days(days);
                (y, m, d, sod / 3600, (sod / 60) % 60, sod % 60, micro)
            }
            SparkZone::Iana(tz) => {
                let secs = micros.div_euclid(MICROS_PER_SEC);
                let micro = micros.rem_euclid(MICROS_PER_SEC) as u32;
                if let Some(utc) = chrono::DateTime::from_timestamp(secs, micro * 1000) {
                    let local = utc.with_timezone(&tz);
                    (
                        i64::from(local.year()),
                        local.month(),
                        local.day(),
                        local.hour(),
                        local.minute(),
                        local.second(),
                        micro,
                    )
                } else {
                    let days = secs.div_euclid(86_400);
                    let (utc_y, _, _) = civil_from_days(days);
                    let offset = if utc_y < -262_143 { iana_lmt_offset_secs(tz) } else { 0 };
                    let shifted =
                        i128::from(micros) + i128::from(offset) * i128::from(MICROS_PER_SEC);
                    let lsecs = shifted.div_euclid(i128::from(MICROS_PER_SEC));
                    let lmicro = shifted.rem_euclid(i128::from(MICROS_PER_SEC)) as u32;
                    let ldays = lsecs.div_euclid(86_400) as i64;
                    let sod = lsecs.rem_euclid(86_400) as u32;
                    let (y, m, d) = civil_from_days(ldays);
                    (y, m, d, sod / 3600, (sod / 60) % 60, sod % 60, lmicro)
                }
            }
        }
    }

    pub fn days_to_utc_micros(self, days: i32) -> Option<i64> {
        match self {
            SparkZone::Fixed(0) => i64::from(days).checked_mul(MICROS_PER_DAY),
            _ => {
                let (y, m, d) = civil_from_days(i64::from(days));
                self.local_to_utc_micros(y, m, d, 0, 0, 0, 0)
            }
        }
    }

    pub fn utc_micros_to_days(self, micros: i64) -> i32 {
        let (y, m, d, _, _, _, _) = self.utc_micros_to_local(micros);
        days_from_civil(y, m, d) as i32
    }

    pub(super) fn utc_micros_offset_secs(self, micros: i64) -> i32 {
        use chrono::Offset;
        match self {
            SparkZone::Fixed(offset_secs) => offset_secs,
            SparkZone::Iana(tz) => {
                let secs = micros.div_euclid(MICROS_PER_SEC);
                let micro = micros.rem_euclid(MICROS_PER_SEC) as u32;
                if let Some(utc) = chrono::DateTime::from_timestamp(secs, micro * 1000) {
                    utc.with_timezone(&tz).offset().fix().local_minus_utc()
                } else {
                    let days = secs.div_euclid(86_400);
                    let (utc_y, _, _) = civil_from_days(days);
                    if utc_y < -262_143 { iana_lmt_offset_secs(tz) } else { 0 }
                }
            }
        }
    }

    /// Checked conversion of TIMESTAMP_NTZ wall-clock micros <-> TIMESTAMP_LTZ UTC micros,
    /// using `i128` for fixed offsets and rejecting IANA dates past `chrono-tz`'s DST horizon.
    pub fn convert_ntz_ltz_checked(self, micros: i64, to_ntz: bool) -> Result<i64, ZoneConvError> {
        match self {
            SparkZone::Fixed(0) => Ok(micros),
            SparkZone::Fixed(off) => {
                let delta = i128::from(off) * i128::from(MICROS_PER_SEC);
                let out = if to_ntz {
                    i128::from(micros) + delta
                } else {
                    i128::from(micros) - delta
                };
                i64::try_from(out).map_err(|_| ZoneConvError::Overflow)
            }
            SparkZone::Iana(_) => {
                if to_ntz {
                    let (y, m, d, h, min, s, us) = self.utc_micros_to_local_checked(micros)?;
                    SparkZone::Fixed(0).local_to_utc_micros_checked(y, m, d, h, min, s, us)
                } else {
                    let (y, m, d, h, min, s, us) = SparkZone::Fixed(0).utc_micros_to_local(micros);
                    self.local_to_utc_micros_checked(y, m, d, h, min, s, us)
                }
            }
        }
    }

    /// Returns UTC epoch micros for a `NaiveDateTime` interpreted in `self`.
    #[allow(dead_code)]
    pub fn naive_to_utc_micros(self, ndt: NaiveDateTime) -> Option<i64> {
        self.local_to_utc_micros(
            i64::from(ndt.year()),
            ndt.month(),
            ndt.day(),
            ndt.hour(),
            ndt.minute(),
            ndt.second(),
            ndt.nanosecond() / 1000,
        )
    }
}

#[inline]
pub(crate) fn is_leap_civil(y: i64) -> bool {
    (y.rem_euclid(4) == 0 && y.rem_euclid(100) != 0) || y.rem_euclid(400) == 0
}

#[inline]
pub fn days_in_month_civil(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_civil(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

#[inline]
fn is_spark_ws_or_ctrl(b: u8) -> bool {
    b <= 0x20 || b == 0x7f
}

fn trim_spark_bytes(bytes: &[u8]) -> &[u8] {
    let mut start = 0;
    while start < bytes.len() && is_spark_ws_or_ctrl(bytes[start]) {
        start += 1;
    }
    let mut end = bytes.len();
    while end > start && is_spark_ws_or_ctrl(bytes[end - 1]) {
        end -= 1;
    }
    &bytes[start..end]
}

/// Exact port of Spark 4.3.0 `UTF8String.toInt(IntWrapper, boolean allowDecimal)`
/// (`allow_decimal = false` for ANSI `toIntExact`, `true` for legacy `toInt`).
/// Trims ASCII control/space bytes (`<= 0x20` and `0x7F` DEL), rejects Unicode whitespace
/// such as NBSP (`U+00A0`), and truncates well-formed fractional suffixes in legacy mode.
pub fn parse_spark_int_str(s: &str, allow_decimal: bool) -> Option<i32> {
    let bytes = trim_spark_bytes(s.as_bytes());
    if bytes.is_empty() {
        return None;
    }
    let mut offset = 0usize;
    let end = bytes.len() - 1;
    let negative = bytes[offset] == b'-';
    if negative || bytes[offset] == b'+' {
        if end == offset {
            return None;
        }
        offset += 1;
    }
    const STOP_VALUE: i32 = i32::MIN / 10;
    let mut result: i32 = 0;
    while offset <= end {
        let b = bytes[offset];
        offset += 1;
        if b == b'.' && allow_decimal {
            break;
        }
        if !b.is_ascii_digit() {
            return None;
        }
        let digit = i32::from(b - b'0');
        if result < STOP_VALUE {
            return None;
        }
        result = result.wrapping_mul(10).wrapping_sub(digit);
        if result > 0 {
            return None;
        }
    }
    while offset <= end {
        if !bytes[offset].is_ascii_digit() {
            return None;
        }
        offset += 1;
    }
    if !negative {
        result = result.wrapping_neg();
        if result < 0 {
            return None;
        }
    }
    Some(result)
}

// ---------------------------------------------------------------------------
// SparkDateTimeUtils.stringToDate (exact port)
// ---------------------------------------------------------------------------

/// Parses a Spark date string (`[+-]yyyy*`, `[+-]yyyy*-[m]m`, `[+-]yyyy*-[m]m-[d]d[ |T]*`).
pub fn parse_spark_date_str(s: &str) -> Option<i32> {
    let is_valid_digits = |segment: usize, digits: usize| -> bool {
        (segment == 0 && (4..=7).contains(&digits)) || (segment != 0 && (1..=2).contains(&digits))
    };
    let bytes = trim_spark_bytes(s.as_bytes());
    if bytes.is_empty() {
        return None;
    }
    let mut segments = [1i64, 1, 1];
    let mut sign = 1i64;
    let mut i = 0usize;
    let mut cur_val = 0i64;
    let mut cur_digits = 0usize;
    let mut j = 0usize;
    if bytes[j] == b'-' || bytes[j] == b'+' {
        sign = if bytes[j] == b'-' { -1 } else { 1 };
        j += 1;
    }
    while j < bytes.len() && i < 3 && bytes[j] != b' ' && bytes[j] != b'T' {
        let b = bytes[j];
        if i < 2 && b == b'-' {
            if !is_valid_digits(i, cur_digits) {
                return None;
            }
            segments[i] = cur_val;
            cur_val = 0;
            cur_digits = 0;
            i += 1;
        } else if b.is_ascii_digit() {
            cur_val = cur_val.checked_mul(10)?.checked_add(i64::from(b - b'0'))?;
            cur_digits += 1;
        } else {
            return None;
        }
        j += 1;
    }
    if !is_valid_digits(i, cur_digits) {
        return None;
    }
    if i < 2 && j < bytes.len() {
        return None;
    }
    segments[i] = cur_val;
    let year = sign * segments[0];
    let month = u32::try_from(segments[1]).ok()?;
    let day = u32::try_from(segments[2]).ok()?;
    if !(1..=12).contains(&month) || day < 1 || day > days_in_month_civil(year, month) {
        return None;
    }
    i32::try_from(days_from_civil(year, month, day)).ok()
}

// ---------------------------------------------------------------------------
// SparkDateTimeUtils.parseTimestampString / stringToTimestamp / stringToTimestampWithoutTimeZone
// ---------------------------------------------------------------------------

pub struct ParsedTs {
    pub year: i64,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub min: u32,
    pub sec: u32,
    pub micro: u32,
    /// Fractional digits 7 to 9 as `0..=999` (`segments(9)`); later digits are dropped.
    pub nanos_within_micro: u32,
    pub zone: Option<SparkZone>,
    pub just_time: bool,
}

/// `SparkDateTimeUtils.parseTimestampString`: the fields, zone and time-only flag, or `None`.
pub fn parse_spark_ts_segments(s: &str) -> Option<ParsedTs> {
    let (mut parsed, tz) = parse_spark_ts_unresolved(s)?;
    if let Some(z) = tz {
        parsed.zone = Some(resolve_spark_zone(java_trim(z))?);
    }
    Some(parsed)
}

/// Like [`parse_spark_ts_segments`], with the zone left as its untrimmed text.
pub fn parse_spark_ts_unresolved(s: &str) -> Option<(ParsedTs, Option<&str>)> {
    let is_valid_digits = |segment: usize, digits: usize| -> bool {
        segment == 6
            || (segment == 0 && (4..=6).contains(&digits))
            || (segment == 7 && digits <= 2)
            || (segment != 0 && segment != 6 && segment != 7 && (1..=2).contains(&digits))
    };
    let raw = s.as_bytes();
    let mut start = 0usize;
    while start < raw.len() && is_spark_ws_or_ctrl(raw[start]) {
        start += 1;
    }
    let mut end = raw.len();
    while end > start && is_spark_ws_or_ctrl(raw[end - 1]) {
        end -= 1;
    }
    if start == end {
        return None;
    }

    let mut segments = [1i64, 1, 1, 0, 0, 0, 0, 0, 0];
    let mut tz_str: Option<&str> = None;
    let mut i = 0usize;
    let mut cur_val = 0i64;
    let mut cur_digits = 0usize;
    let mut digits_milli = 0usize;
    let mut nanos_within_micro = 0u32;
    let mut just_time = false;
    let mut year_sign: Option<i64> = None;
    let mut j = start;

    if raw[j] == b'-' || raw[j] == b'+' {
        year_sign = Some(if raw[j] == b'-' { -1 } else { 1 });
        j += 1;
    }
    while j < end {
        let b = raw[j];
        if !b.is_ascii_digit() {
            // SparkDateTimeUtils.scala:754 checks `j == 0 && b == 'T'` against the untrimmed index `j`.
            if j == 0 && b == b'T' {
                just_time = true;
                i += 3;
            } else if i < 2 {
                if b == b'-' {
                    if !is_valid_digits(i, cur_digits) {
                        return None;
                    }
                    segments[i] = cur_val;
                    cur_val = 0;
                    cur_digits = 0;
                    i += 1;
                } else if i == 0 && b == b':' && year_sign.is_none() {
                    just_time = true;
                    if !is_valid_digits(3, cur_digits) {
                        return None;
                    }
                    segments[3] = cur_val;
                    cur_val = 0;
                    cur_digits = 0;
                    i = 4;
                } else {
                    return None;
                }
            } else if i == 2 {
                if b == b' ' || b == b'T' {
                    if !is_valid_digits(i, cur_digits) {
                        return None;
                    }
                    segments[i] = cur_val;
                    cur_val = 0;
                    cur_digits = 0;
                    i += 1;
                } else {
                    return None;
                }
            } else if i == 3 || i == 4 {
                if b == b':' {
                    if !is_valid_digits(i, cur_digits) {
                        return None;
                    }
                    segments[i] = cur_val;
                    cur_val = 0;
                    cur_digits = 0;
                    i += 1;
                } else {
                    return None;
                }
            } else if i == 5 || i == 6 {
                if b == b'.' && i == 5 {
                    if !is_valid_digits(i, cur_digits) {
                        return None;
                    }
                    segments[i] = cur_val;
                    cur_val = 0;
                    cur_digits = 0;
                    i += 1;
                } else {
                    if !is_valid_digits(i, cur_digits) {
                        return None;
                    }
                    segments[i] = cur_val;
                    cur_val = 0;
                    cur_digits = 0;
                    i += 1;
                    tz_str = std::str::from_utf8(&raw[j..end]).ok();
                    j = end - 1;
                }
                if i == 6 && b != b'.' {
                    i += 1;
                }
            } else if i < 9 && (b == b':' || b == b' ') {
                if !is_valid_digits(i, cur_digits) {
                    return None;
                }
                segments[i] = cur_val;
                cur_val = 0;
                cur_digits = 0;
                i += 1;
            } else {
                return None;
            }
        } else {
            if i == 6 {
                digits_milli += 1;
            }
            if i != 6 || cur_digits < 6 {
                cur_val = cur_val.checked_mul(10)?.checked_add(i64::from(b - b'0'))?;
            } else if cur_digits < 9 {
                nanos_within_micro = nanos_within_micro * 10 + u32::from(b - b'0');
            }
            cur_digits += 1;
        }
        j += 1;
    }

    if !is_valid_digits(i, cur_digits) {
        return None;
    }
    if i < segments.len() {
        segments[i] = cur_val;
    }
    // SparkDateTimeUtils.scala:866-874: right-pad the captured sub-microsecond digits.
    for _ in digits_milli.clamp(6, 9)..9 {
        nanos_within_micro *= 10;
    }
    while digits_milli < 6 {
        segments[6] *= 10;
        digits_milli += 1;
    }
    let year = segments[0] * year_sign.unwrap_or(1);
    let parsed = ParsedTs {
        year,
        month: u32::try_from(segments[1]).ok()?,
        day: u32::try_from(segments[2]).ok()?,
        hour: u32::try_from(segments[3]).ok()?,
        min: u32::try_from(segments[4]).ok()?,
        sec: u32::try_from(segments[5]).ok()?,
        micro: u32::try_from(segments[6]).ok()?,
        nanos_within_micro,
        zone: None,
        just_time,
    };
    Some((parsed, tz_str))
}

pub fn parse_spark_timestamp_str_with_now(
    s: &str,
    session_zone: SparkZone,
    now_micros: i64,
) -> Option<i64> {
    let parsed = parse_spark_ts_segments(s)?;
    let zone = parsed.zone.unwrap_or(session_zone);
    let (year, month, day) = if parsed.just_time {
        // SparkDateTimeUtils.scala:908 computes LocalDate.now(zoneId) using the explicit zone when present.
        let (y, m, d, _, _, _, _) = zone.utc_micros_to_local(now_micros);
        (y, m, d)
    } else {
        (parsed.year, parsed.month, parsed.day)
    };
    zone.local_to_utc_micros(
        year,
        month,
        day,
        parsed.hour,
        parsed.min,
        parsed.sec,
        parsed.micro,
    )
}

/// `parse_spark_timestamp_str_with_now` that refuses a local time whose IANA offset is not
/// proven (`Err`) instead of guessing it. `Ok(None)` is an unparsable or out-of-range string.
/// An `Err` current instant is returned only for a time-only string, the one that needs it.
pub fn parse_spark_timestamp_str_checked(
    s: &str,
    session_zone: SparkZone,
    now_micros: Result<i64, ZoneConvError>,
) -> Result<Option<i64>, ZoneConvError> {
    let Some(p) = parse_spark_ts_segments(s) else {
        return Ok(None);
    };
    let zone = p.zone.unwrap_or(session_zone);
    let (year, month, day) = if p.just_time {
        let (y, m, d, _, _, _, _) = zone.utc_micros_to_local_checked(now_micros?)?;
        (y, m, d)
    } else {
        (p.year, p.month, p.day)
    };
    match zone.local_to_utc_micros_checked(year, month, day, p.hour, p.min, p.sec, p.micro) {
        Ok(us) => Ok(Some(us)),
        Err(ZoneConvError::Overflow) => Ok(None),
        Err(e) => Err(e),
    }
}

pub fn parse_spark_timestamp_str(s: &str, session_zone: SparkZone, now_days: i32) -> Option<i64> {
    // Convert `now_days` (session local date) to a UTC instant in `session_zone` first,
    // so negative-offset zones do not roll back to the previous calendar day.
    let (y, m, d, _, _, _, _) =
        SparkZone::Fixed(0).utc_micros_to_local(i64::from(now_days) * MICROS_PER_DAY);
    let now_micros = session_zone
        .local_to_utc_micros(y, m, d, 0, 0, 0, 0)
        .unwrap_or_else(|| i64::from(now_days) * MICROS_PER_DAY);
    parse_spark_timestamp_str_with_now(s, session_zone, now_micros)
}

pub fn parse_spark_timestamp_ntz_str(s: &str) -> Option<i64> {
    let parsed = parse_spark_ts_segments(s)?;
    if parsed.just_time {
        return None;
    }
    SparkZone::Fixed(0).local_to_utc_micros(
        parsed.year,
        parsed.month,
        parsed.day,
        parsed.hour,
        parsed.min,
        parsed.sec,
        parsed.micro,
    )
}

/// `stringToTimestampWithoutTimeZone(s, allowTimeZone = false)`: zone-bearing input is rejected.
pub fn parse_spark_timestamp_ntz_str_without_zone(s: &str) -> Option<i64> {
    if parse_spark_ts_segments(s)?.zone.is_some() {
        return None;
    }
    parse_spark_timestamp_ntz_str(s)
}

// ---------------------------------------------------------------------------
// Spark Decimal.fromString / Decimal.fromStringANSI + HALF_UP rounding
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecimalParseError {
    InvalidInput,
    Overflow,
}

/// Matches Java `BigDecimal(char[])` / `Character.digit(char, 10)` across BMP Unicode `Nd` blocks.
/// Supplementary-plane digits (`> U+FFFF`, e.g. Mathematical Double-Struck `𝟙`) are UTF-16 surrogate
/// pairs in Java and are rejected by `BigDecimal(char[])`.
fn unicode_decimal_digit(c: char) -> Option<u8> {
    if c.is_ascii_digit() {
        return Some(c as u8 - b'0');
    }
    let u = c as u32;
    if u > 0xFFFF {
        return None;
    }
    const ZERO_BASES: &[u32] = &[
        0x0660, // Arabic-Indic (٠..٩)
        0x06F0, // Extended Arabic-Indic
        0x07C0, // NKo
        0x0966, // Devanagari
        0x09E6, // Bengali
        0x0A66, // Gurmukhi
        0x0AE6, // Gujarati
        0x0B66, // Oriya
        0x0BE6, // Tamil
        0x0C66, // Telugu
        0x0CE6, // Kannada
        0x0D66, // Malayalam
        0x0DE6, // Sinhala Lith
        0x0E50, // Thai
        0x0ED0, // Lao
        0x0F20, // Tibetan
        0x1040, // Myanmar
        0x1090, // Myanmar Shan
        0x17E0, // Khmer
        0x1810, // Mongolian
        0x1946, // Limbu
        0x19D0, // New Tai Lue
        0x1A80, // Tai Tham Hora
        0x1A90, // Tai Tham Tham
        0x1B50, // Balinese
        0x1BB0, // Sundanese
        0x1C40, // Lepcha
        0x1C50, // Ol Chiki
        0xA620, // Vai
        0xA8D0, // Saurashtra
        0xA900, // Kayah Li
        0xA9D0, // Javanese
        0xA9F0, // Myanmar Tai Laing
        0xAA50, // Cham
        0xABF0, // Meetei Mayek
        0xFF10, // Fullwidth (０..９)
    ];
    for &base in ZERO_BASES {
        if u >= base && u <= base + 9 {
            return Some((u - base) as u8);
        }
    }
    None
}

pub fn parse_spark_decimal_str(
    s: &str,
    precision: u8,
    scale: i8,
) -> Result<i128, DecimalParseError> {
    // Java String.trim() strips ASCII control/space characters <= 0x20 (not 0x7F).
    let trimmed = s.trim_matches(|c: char| (c as u32) <= 0x20);
    if trimmed.is_empty() {
        return Err(DecimalParseError::InvalidInput);
    }
    let chars: Vec<char> = trimmed.chars().collect();
    let mut i = 0usize;
    let neg = if chars[i] == '-' {
        i += 1;
        true
    } else if chars[i] == '+' {
        i += 1;
        false
    } else {
        false
    };

    let mut digits: Vec<u8> = Vec::with_capacity(chars.len());
    let mut frac_digits: i64 = 0;
    let mut seen_dot = false;
    let mut seen_digit = false;

    while i < chars.len() {
        let ch = chars[i];
        if let Some(d) = unicode_decimal_digit(ch) {
            seen_digit = true;
            digits.push(b'0' + d);
            if seen_dot {
                frac_digits += 1;
            }
            i += 1;
        } else if ch == '.' && !seen_dot {
            seen_dot = true;
            i += 1;
        } else {
            break;
        }
    }
    if !seen_digit {
        return Err(DecimalParseError::InvalidInput);
    }

    let mut exp_val: i64 = 0;
    if i < chars.len() {
        if chars[i] != 'e' && chars[i] != 'E' {
            return Err(DecimalParseError::InvalidInput);
        }
        i += 1;
        if i >= chars.len() {
            return Err(DecimalParseError::InvalidInput);
        }
        let exp_neg = if chars[i] == '-' {
            i += 1;
            true
        } else if chars[i] == '+' {
            i += 1;
            false
        } else {
            false
        };
        if i >= chars.len() || unicode_decimal_digit(chars[i]).is_none() {
            return Err(DecimalParseError::InvalidInput);
        }
        let mut mag: i128 = 0;
        while i < chars.len() {
            let Some(d) = unicode_decimal_digit(chars[i]) else {
                return Err(DecimalParseError::InvalidInput);
            };
            // Java BigDecimal exponent must fit in signed 32-bit int; reject larger before zero shortcut.
            mag = mag.saturating_mul(10).saturating_add(i128::from(d));
            if mag > i128::from(i32::MAX) + 1 {
                return Err(DecimalParseError::InvalidInput);
            }
            i += 1;
        }
        let signed_exp: i128 = if exp_neg { -mag } else { mag };
        // Java BigDecimal checks that both exponent and adjusted scale (`frac_digits - exp`) fit in i32.
        if i32::try_from(signed_exp).is_err() {
            return Err(DecimalParseError::InvalidInput);
        }
        let adjusted_scale = i128::from(frac_digits) - signed_exp;
        if i32::try_from(adjusted_scale).is_err() {
            return Err(DecimalParseError::InvalidInput);
        }
        exp_val = signed_exp as i64;
    }

    // Strip leading zeros (only after validating exponent syntax & range).
    let first_nz = digits.iter().position(|&b| b != b'0');
    let Some(nz) = first_nz else {
        return Ok(0);
    };
    let sig = &digits[nz..];
    // Total decimal shift = exp_val - frac_digits + scale.
    let shift: i128 = i128::from(exp_val) - i128::from(frac_digits) + i128::from(scale);
    let max_mag = MAX_DECIMAL_U128[precision as usize];

    let mag: u128 = if shift >= 0 {
        let total_digits = (sig.len() as i128).saturating_add(shift);
        if total_digits > i128::from(precision) {
            return Err(DecimalParseError::Overflow);
        }
        let mut acc: u128 = 0;
        for &b in sig {
            acc = acc * 10 + u128::from(b - b'0');
        }
        for _ in 0..(shift as usize) {
            acc = acc.checked_mul(10).ok_or(DecimalParseError::Overflow)?;
        }
        acc
    } else {
        let drop_u128 = shift.unsigned_abs();
        if drop_u128 > sig.len() as u128 {
            0
        } else {
            let drop = drop_u128 as usize;
            let keep = sig.len() - drop;
            if keep > precision as usize {
                return Err(DecimalParseError::Overflow);
            }
            let mut acc: u128 = 0;
            for &b in &sig[..keep] {
                acc = acc * 10 + u128::from(b - b'0');
            }
            // HALF_UP: round away from zero iff first dropped digit >= '5'.
            if sig[keep] >= b'5' {
                acc = acc.checked_add(1).ok_or(DecimalParseError::Overflow)?;
            }
            acc
        }
    };

    if mag > max_mag {
        return Err(DecimalParseError::Overflow);
    }
    Ok(if neg { -(mag as i128) } else { mag as i128 })
}

// ---------------------------------------------------------------------------
// Structured Spark cast errors
// ---------------------------------------------------------------------------

pub(super) fn cast_invalid_input_error(
    input_value: &str,
    source_type: &str,
    target_type: &str,
    kind: SparkExceptionKind,
) -> UdfValueError {
    let spark = SparkErrorSite::new("CAST_INVALID_INPUT", kind).error(vec![
        input_value.to_string(),
        format!("\"{source_type}\""),
        format!("\"{target_type}\""),
        ANSI.into(),
    ]);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "CAST_INVALID_INPUT".into(),
            sqlstate: Some("22018".into()),
            exception_kind: Some(kind.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

fn cast_overflow_error(
    value: &str,
    source_type: &str,
    target_type: &str,
) -> UdfValueError {
    let spark = SparkErrorSite::new("CAST_OVERFLOW", SparkExceptionKind::Arithmetic).error(vec![
        value.to_string(),
        format!("\"{source_type}\""),
        format!("\"{target_type}\""),
        ANSI.into(),
    ]);
    UdfValueError::Structured {
        code: ErrorCode::Overflow,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "CAST_OVERFLOW".into(),
            sqlstate: Some("22003".into()),
            exception_kind: Some(SparkExceptionKind::Arithmetic.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

fn decimal_out_of_range_error(raw: &str, precision: u8, scale: i8) -> UdfValueError {
    let spark = SparkErrorSite::new(
        "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION",
        SparkExceptionKind::Arithmetic,
    )
    .error(vec![
        raw.to_string(),
        precision.to_string(),
        scale.to_string(),
        ANSI.into(),
    ]);
    UdfValueError::Structured {
        code: ErrorCode::Overflow,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION".into(),
            sqlstate: Some("22003".into()),
            exception_kind: Some(SparkExceptionKind::Arithmetic.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

// ---------------------------------------------------------------------------
// 1. spark.cast_str_to_date@1
// ---------------------------------------------------------------------------

struct SparkCastStrToDateUdf;

impl ScalarUdf for SparkCastStrToDateUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_str_to_date", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_str_to_date expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Utf8] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = AnsiPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Date32,
            volatility: Volatility::Immutable,
            fallibility: if cfg.ansi { Fallibility::Fallible } else { Fallibility::Infallible },
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkCastStrToDateBound { ansi: cfg.ansi })))
    }
}

struct SparkCastStrToDateBound {
    ansi: bool,
}

impl BoundUdf for SparkCastStrToDateBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastStrToDateState { ansi: self.ansi }))
    }
}

struct SparkCastStrToDateState {
    ansi: bool,
}

impl UdfState for SparkCastStrToDateState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls: in_nulls, .. }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("cast_str_to_date expected flat Utf8".into()).into());
        };
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            let s = views[i].as_str(buffers);
            match parse_spark_date_str(s) {
                Some(days) => out.push(days),
                None if self.ansi => {
                    return Err(cast_invalid_input_error(
                        &format!("'{s}'"),
                        "STRING",
                        "DATE",
                        SparkExceptionKind::DateTime,
                    )
                    .into());
                }
                None => {
                    out.push(0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                }
            }
        }
        Ok(Vector::Flat(FlatVector::Date32 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 2. spark.cast_str_to_timestamp@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CastStrTsPayload {
    pub ansi: bool,
    pub tz: String,
    pub ntz: bool,
    pub now_days: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub now_micros: Option<i64>,
}

impl CastStrTsPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize cast_str_ts payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid cast_str_ts payload: {e}"))
    }
}

struct SparkCastStrToTimestampUdf;

impl ScalarUdf for SparkCastStrToTimestampUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_str_to_timestamp", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_str_to_timestamp expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Utf8] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = CastStrTsPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let zone = resolve_spark_zone(&cfg.tz).ok_or_else(|| {
            UdfError::Fatal(UdfFatalError::InvalidPayload(format!("unknown zone {}", cfg.tz)))
        })?;
        let facts = UdfFacts {
            return_type: DataType::TimestampMicros,
            volatility: Volatility::Immutable,
            // A zoned string can name an IANA region past the transition horizon, or a zone ID
            // unverified against the JDK (also for TIMESTAMP_NTZ), in any mode.
            fallibility: Fallibility::Fallible,
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        // A payload without `now_micros` takes the session-local midnight of `now_days`, with
        // the checked zone rules: a midnight whose IANA offset is unproven fails the first
        // time-only string instead of shifting its date.
        let now_micros = match cfg.now_micros {
            Some(us) => Ok(us),
            None => {
                let (y, m, d, _, _, _, _) =
                    SparkZone::Fixed(0).utc_micros_to_local(i64::from(cfg.now_days) * MICROS_PER_DAY);
                match zone.local_to_utc_micros_checked(y, m, d, 0, 0, 0, 0) {
                    Err(ZoneConvError::Overflow) => Ok(i64::from(cfg.now_days) * MICROS_PER_DAY),
                    r => r,
                }
            }
        };
        Ok((
            facts,
            Arc::new(SparkCastStrToTimestampBound {
                ansi: cfg.ansi,
                zone,
                ntz: cfg.ntz,
                now_micros,
            }),
        ))
    }
}

struct SparkCastStrToTimestampBound {
    ansi: bool,
    zone: SparkZone,
    ntz: bool,
    now_micros: Result<i64, ZoneConvError>,
}

impl BoundUdf for SparkCastStrToTimestampBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastStrToTimestampState {
            ansi: self.ansi,
            zone: self.zone,
            ntz: self.ntz,
            now_micros: self.now_micros,
        }))
    }
}

struct SparkCastStrToTimestampState {
    ansi: bool,
    zone: SparkZone,
    ntz: bool,
    now_micros: Result<i64, ZoneConvError>,
}

impl UdfState for SparkCastStrToTimestampState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls: in_nulls, .. }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation(
                "cast_str_to_timestamp expected flat Utf8".into(),
            )
            .into());
        };
        let target_label = if self.ntz { "TIMESTAMP_NTZ" } else { "TIMESTAMP" };
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            let s = views[i].as_str(buffers);
            // Spark resolves the zone with `ZoneId.of` for `TIMESTAMP_NTZ` too.
            if names_unverified_zone(s) {
                return Err(super::complex::refusal_error(
                    "U-literal-zone",
                    "timestamp string zone ID unverified against the JDK",
                )
                .into());
            }
            let parsed = if self.ntz {
                parse_spark_timestamp_ntz_str(s)
            } else {
                // Never NULL: the refusal is an engine limit, not a Spark parse failure.
                parse_spark_timestamp_str_checked(s, self.zone, self.now_micros)
                    .map_err(|_| iana_horizon_udf_error())?
            };
            match parsed {
                Some(us) => out.push(us),
                None if self.ansi => {
                    return Err(cast_invalid_input_error(
                        &format!("'{s}'"),
                        "STRING",
                        target_label,
                        SparkExceptionKind::DateTime,
                    )
                    .into());
                }
                None => {
                    out.push(0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                }
            }
        }
        Ok(Vector::Flat(FlatVector::TimestampMicros {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 3. spark.cast_str_to_decimal@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CastStrDecPayload {
    pub ansi: bool,
    pub precision: u8,
    pub scale: i8,
}

impl CastStrDecPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize cast_str_dec payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid cast_str_dec payload: {e}"))
    }
}

struct SparkCastStrToDecimalUdf;

impl ScalarUdf for SparkCastStrToDecimalUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_str_to_decimal", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_str_to_decimal expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Utf8] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = CastStrDecPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        if !(1..=38).contains(&cfg.precision) || cfg.scale < 0 || cfg.scale > cfg.precision as i8 {
            return Err(UdfError::Fatal(UdfFatalError::InvalidPayload(format!(
                "invalid decimal({}, {})",
                cfg.precision, cfg.scale
            ))));
        }
        let facts = UdfFacts {
            return_type: DataType::Decimal(cfg.precision, cfg.scale),
            volatility: Volatility::Immutable,
            fallibility: if cfg.ansi { Fallibility::Fallible } else { Fallibility::Infallible },
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((
            facts,
            Arc::new(SparkCastStrToDecimalBound {
                ansi: cfg.ansi,
                precision: cfg.precision,
                scale: cfg.scale,
            }),
        ))
    }
}

struct SparkCastStrToDecimalBound {
    ansi: bool,
    precision: u8,
    scale: i8,
}

impl BoundUdf for SparkCastStrToDecimalBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastStrToDecimalState {
            ansi: self.ansi,
            precision: self.precision,
            scale: self.scale,
        }))
    }
}

struct SparkCastStrToDecimalState {
    ansi: bool,
    precision: u8,
    scale: i8,
}

impl UdfState for SparkCastStrToDecimalState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls: in_nulls, .. }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation(
                "cast_str_to_decimal expected flat Utf8".into(),
            )
            .into());
        };
        let target_label = format!("DECIMAL({},{})", self.precision, self.scale);
        let mut out = MutableBuffer::<i128>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            let s = views[i].as_str(buffers);
            match parse_spark_decimal_str(s, self.precision, self.scale) {
                Ok(v) => out.push(v),
                Err(DecimalParseError::InvalidInput) if self.ansi => {
                    return Err(cast_invalid_input_error(
                        &format!("'{s}'"),
                        "STRING",
                        &target_label,
                        SparkExceptionKind::NumberFormat,
                    )
                    .into());
                }
                Err(DecimalParseError::Overflow) if self.ansi => {
                    return Err(
                        decimal_out_of_range_error(s.trim(), self.precision, self.scale).into(),
                    );
                }
                Err(_) => {
                    out.push(0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                }
            }
        }
        Ok(Vector::Flat(FlatVector::Decimal128 {
            values: out.freeze(),
            precision: self.precision,
            scale: self.scale,
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 4. spark.cast_to_binary@1
// ---------------------------------------------------------------------------

struct SparkCastToBinaryUdf;

impl ScalarUdf for SparkCastToBinaryUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_to_binary", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument("cast_to_binary expects 1 arg".into()).into());
        };
        Ok(ResolvedSignature { argument_types: vec![arg.clone()] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let facts = UdfFacts {
            return_type: DataType::Binary,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkCastToBinaryBound)))
    }
}

struct SparkCastToBinaryBound;

impl BoundUdf for SparkCastToBinaryBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastToBinaryState))
    }
}

struct SparkCastToBinaryState;

impl UdfState for SparkCastToBinaryState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let mut out = BinaryViewBuilder::with_capacity(n);
        match &batch.args()[0] {
            Vector::Flat(FlatVector::Utf8 { views, buffers, nulls, .. }) => {
                for i in 0..n {
                    if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                        out.append_null();
                    } else {
                        out.try_append(views[i].as_str(buffers).as_bytes())
                            .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
                    }
                }
            }
            Vector::Flat(FlatVector::Int8 { values, nulls }) => {
                for i in 0..n {
                    if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                        out.append_null();
                    } else {
                        out.try_append(&values[i].to_be_bytes())
                            .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
                    }
                }
            }
            Vector::Flat(FlatVector::Int16 { values, nulls }) => {
                for i in 0..n {
                    if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                        out.append_null();
                    } else {
                        out.try_append(&values[i].to_be_bytes())
                            .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
                    }
                }
            }
            Vector::Flat(FlatVector::Int32 { values, nulls }) => {
                for i in 0..n {
                    if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                        out.append_null();
                    } else {
                        out.try_append(&values[i].to_be_bytes())
                            .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
                    }
                }
            }
            Vector::Flat(FlatVector::Int64 { values, nulls }) => {
                for i in 0..n {
                    if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                        out.append_null();
                    } else {
                        out.try_append(&values[i].to_be_bytes())
                            .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
                    }
                }
            }
            other => {
                return Err(UdfFatalError::ContractViolation(format!(
                    "cast_to_binary unsupported input {}",
                    other.data_type()
                ))
                .into());
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// 5. spark.cast_float_to_timestamp@1
// ---------------------------------------------------------------------------

struct SparkCastFloatToTimestampUdf;

impl ScalarUdf for SparkCastFloatToTimestampUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_float_to_timestamp", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument("cast_float_to_timestamp expects 1 arg".into()).into());
        };
        Ok(ResolvedSignature { argument_types: vec![arg.clone()] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = AnsiPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::TimestampMicros,
            volatility: Volatility::Immutable,
            fallibility: if cfg.ansi { Fallibility::Fallible } else { Fallibility::Infallible },
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkCastFloatToTimestampBound { ansi: cfg.ansi })))
    }
}

struct SparkCastFloatToTimestampBound {
    ansi: bool,
}

impl BoundUdf for SparkCastFloatToTimestampBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastFloatToTimestampState { ansi: self.ansi }))
    }
}

struct SparkCastFloatToTimestampState {
    ansi: bool,
}

impl UdfState for SparkCastFloatToTimestampState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let vals: Vec<Option<f64>> = match &batch.args()[0] {
            Vector::Flat(FlatVector::Float32 { values, nulls }) => (0..n)
                .map(|i| {
                    if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                        None
                    } else {
                        Some(f64::from(values[i]))
                    }
                })
                .collect(),
            Vector::Flat(FlatVector::Float64 { values, nulls }) => (0..n)
                .map(|i| {
                    if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                        None
                    } else {
                        Some(values[i])
                    }
                })
                .collect(),
            other => {
                return Err(UdfFatalError::ContractViolation(format!(
                    "cast_float_to_timestamp expected Float32/Float64, got {}",
                    other.data_type()
                ))
                .into());
            }
        };
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for (i, opt_d) in vals.into_iter().enumerate() {
            let Some(d) = opt_d else {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            };
            if d.is_nan() || d.is_infinite() {
                if self.ansi {
                    let vstr = if d.is_nan() {
                        "NaN"
                    } else if d.is_sign_negative() {
                        "-Infinity"
                    } else {
                        "Infinity"
                    };
                    // Spark Cast.castToTimestamp(FloatType) promotes to Double before calling
                    // doubleToTimestampAnsi, so both Float and Double report sourceType="DOUBLE".
                    return Err(cast_invalid_input_error(
                        vstr,
                        "DOUBLE",
                        "TIMESTAMP",
                        SparkExceptionKind::DateTime,
                    )
                    .into());
                }
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            let us_f = d * 1_000_000.0;
            if self.ansi {
                // Spark DoubleExactNumeric.toLong: floor(x) <= Long.MAX_VALUE && ceil(x) >= Long.MIN_VALUE
                if us_f.floor() <= (i64::MAX as f64) && us_f.ceil() >= (i64::MIN as f64) {
                    out.push(us_f as i64);
                } else {
                    return Err(cast_overflow_error(&us_f.to_string(), "DOUBLE", "BIGINT").into());
                }
            } else {
                // Java (long) (d * 1e6) saturates to i64::MIN / i64::MAX (same as Rust `as i64`).
                out.push(us_f as i64);
            }
        }
        Ok(Vector::Flat(FlatVector::TimestampMicros {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 6. spark.cast_bool_to_str@1
// ---------------------------------------------------------------------------

struct SparkCastBoolToStrUdf;

impl ScalarUdf for SparkCastBoolToStrUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_bool_to_str", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_bool_to_str expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Boolean] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let facts = UdfFacts {
            return_type: DataType::Utf8,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkCastBoolToStrBound)))
    }
}

struct SparkCastBoolToStrBound;

impl BoundUdf for SparkCastBoolToStrBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastBoolToStrState))
    }
}

struct SparkCastBoolToStrState;

impl UdfState for SparkCastBoolToStrState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Boolean { values, nulls }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("cast_bool_to_str expected Boolean".into()).into());
        };
        let mut out = StringViewBuilder::with_capacity(n);
        for i in 0..n {
            if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.append_null();
            } else {
                out.try_append_str(if values.is_set(i) { "true" } else { "false" })
                    .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// 7. spark.cast_date_to_timestamp@1
// ---------------------------------------------------------------------------

/// Inclusive day range `[-106_751_990, 106_751_990]` where `days * 86_400_000_000 ± 18h` cannot
/// overflow `i64` microseconds under any valid fixed or IANA timezone offset.
pub const SAFE_DATE_TO_TS_MIN_DAY: i32 = -106_751_990;
pub const SAFE_DATE_TO_TS_MAX_DAY: i32 = 106_751_990;

/// Returns `true` when `days` is guaranteed not to overflow `i64` microseconds under any valid
/// timezone offset when converted from `DATE` to `TIMESTAMP` or `TIMESTAMP_NTZ`.
#[inline]
pub fn is_safe_date_to_ts_day(days: i32) -> bool {
    (SAFE_DATE_TO_TS_MIN_DAY..=SAFE_DATE_TO_TS_MAX_DAY).contains(&days)
}

/// Evaluates an in-range `DATE` literal to `TIMESTAMP` / `TIMESTAMP_NTZ` microseconds when the
/// target uses a fixed offset (or NTZ), returning `None` for out-of-range days or IANA zones.
pub fn safe_date_literal_to_fixed_ts_micros(days: i32, tz: &str, ntz: bool) -> Option<i64> {
    if !is_safe_date_to_ts_day(days) {
        return None;
    }
    let zone = if ntz {
        SparkZone::Fixed(0)
    } else {
        match resolve_spark_zone(tz)? {
            z @ SparkZone::Fixed(_) => z,
            SparkZone::Iana(_) => return None,
        }
    };
    let (y, mo, d) = civil_from_days(i64::from(days));
    zone.local_to_utc_micros_checked(y, mo, d, 0, 0, 0, 0).ok()
}

pub(super) fn iana_horizon_udf_error() -> UdfError {
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: "UNIMPLEMENTED [U-literal-zone]: IANA timezone date outside supported transition horizon"
            .into(),
        detail: UserErrorDetail {
            error_class: "U-literal-zone".into(),
            sqlstate: None,
            exception_kind: None,
            parameters: Vec::new(),
        },
    }
    .into()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CastDateTsPayload {
    pub tz: String,
    pub ntz: bool,
    #[serde(default)]
    pub try_mode: bool,
}

impl CastDateTsPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize cast_date_ts payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid cast_date_ts payload: {e}"))
    }
}

struct SparkCastDateToTimestampUdf;

impl ScalarUdf for SparkCastDateToTimestampUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_date_to_timestamp", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_date_to_timestamp expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Date32] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = CastDateTsPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let zone = if cfg.ntz {
            SparkZone::Fixed(0)
        } else {
            resolve_spark_zone(&cfg.tz).ok_or_else(|| {
                UdfError::Fatal(UdfFatalError::InvalidPayload(format!("unknown zone {}", cfg.tz)))
            })?
        };
        let facts = UdfFacts {
            return_type: DataType::TimestampMicros,
            volatility: Volatility::Immutable,
            fallibility: if cfg.try_mode && matches!(zone, SparkZone::Fixed(_)) {
                Fallibility::Infallible
            } else {
                Fallibility::Fallible
            },
            nullable: cfg.try_mode,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkCastDateToTimestampBound { zone, try_mode: cfg.try_mode })))
    }
}

struct SparkCastDateToTimestampBound {
    zone: SparkZone,
    try_mode: bool,
}

impl BoundUdf for SparkCastDateToTimestampBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastDateToTimestampState { zone: self.zone, try_mode: self.try_mode }))
    }
}

struct SparkCastDateToTimestampState {
    zone: SparkZone,
    try_mode: bool,
}

impl UdfState for SparkCastDateToTimestampState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Date32 { values, nulls: in_nulls }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("cast_date_to_timestamp expected Date32".into()).into());
        };
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            match self.zone.start_of_day_micros_checked(values[i]) {
                Ok(us) => out.push(us),
                Err(ZoneConvError::UnsupportedIanaRange) => return Err(iana_horizon_udf_error()),
                Err(ZoneConvError::Overflow) if self.try_mode => {
                    out.push(0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                }
                // Spark: `Math.*Exact` in `daysToMicros` / `instantToMicros`.
                Err(ZoneConvError::Overflow) => return Err(plain_arithmetic_error("long overflow").into()),
            }
        }
        Ok(Vector::Flat(FlatVector::TimestampMicros {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 8. spark.cast_ts_tz_convert@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CastTsTzPayload {
    pub tz: String,
    pub to_ntz: bool,
    #[serde(default)]
    pub try_mode: bool,
    /// Only the session-zone wall clock is wanted (`hour`, TIMESTAMP -> DATE), for which Spark
    /// never overflows: a wall clock outside the `i64` range is refused, not `long overflow`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub wall_clock: bool,
}

impl CastTsTzPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize cast_ts_tz payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid cast_ts_tz payload: {e}"))
    }
}

struct SparkCastTsTzConvertUdf;

impl ScalarUdf for SparkCastTsTzConvertUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_ts_tz_convert", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("cast_ts_tz_convert expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::TimestampMicros] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        // TIMESTAMP and TIMESTAMP_NTZ share the physical type, in both directions.
        if arg_types != [DataType::TimestampMicros] {
            return Err(UdfError::Fatal(UdfFatalError::InvalidPayload(
                "cast_ts_tz_convert expects 1 TimestampMicros arg".into(),
            )));
        }
        let cfg = CastTsTzPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        // Lowering emits the wall clock only as a plain TIMESTAMP -> TIMESTAMP_NTZ conversion.
        if cfg.wall_clock && (!cfg.to_ntz || cfg.try_mode) {
            return Err(UdfError::Fatal(UdfFatalError::InvalidPayload(
                "cast_ts_tz_convert wall_clock requires to_ntz without try_mode".into(),
            )));
        }
        let zone = resolve_spark_zone(&cfg.tz).ok_or_else(|| {
            UdfError::Fatal(UdfFatalError::InvalidPayload(format!("unknown zone {}", cfg.tz)))
        })?;
        let is_utc = matches!(zone, SparkZone::Fixed(0));
        let facts = UdfFacts {
            return_type: DataType::TimestampMicros,
            volatility: Volatility::Immutable,
            fallibility: if is_utc || (cfg.try_mode && matches!(zone, SparkZone::Fixed(_))) {
                Fallibility::Infallible
            } else {
                Fallibility::Fallible
            },
            nullable: cfg.try_mode && !is_utc,
            null_handling: NullHandling::Strict,
        };
        Ok((
            facts,
            Arc::new(SparkCastTsTzConvertBound {
                zone,
                to_ntz: cfg.to_ntz,
                try_mode: cfg.try_mode && !is_utc,
                wall_clock: cfg.wall_clock,
            }),
        ))
    }
}

struct SparkCastTsTzConvertBound {
    zone: SparkZone,
    to_ntz: bool,
    try_mode: bool,
    wall_clock: bool,
}

impl BoundUdf for SparkCastTsTzConvertBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastTsTzConvertState {
            zone: self.zone,
            to_ntz: self.to_ntz,
            try_mode: self.try_mode,
            wall_clock: self.wall_clock,
        }))
    }
}

struct SparkCastTsTzConvertState {
    zone: SparkZone,
    to_ntz: bool,
    try_mode: bool,
    wall_clock: bool,
}

impl UdfState for SparkCastTsTzConvertState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::TimestampMicros { values, nulls: in_nulls }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation(
                "cast_ts_tz_convert expected TimestampMicros".into(),
            )
            .into());
        };
        let mut out = MutableBuffer::<i64>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            match self.zone.convert_ntz_ltz_checked(values[i], self.to_ntz) {
                Ok(us) => out.push(us),
                Err(ZoneConvError::UnsupportedIanaRange) => return Err(iana_horizon_udf_error()),
                Err(ZoneConvError::Overflow) if self.wall_clock => {
                    return Err(super::complex::refusal_error(
                        "U-literal-zone",
                        "session-zone wall clock outside the microsecond range",
                    )
                    .into());
                }
                Err(ZoneConvError::Overflow) if self.try_mode => {
                    out.push(0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                }
                // Spark: `Math.*Exact` in `daysToMicros` / `instantToMicros`.
                Err(ZoneConvError::Overflow) => return Err(plain_arithmetic_error("long overflow").into()),
            }
        }
        Ok(Vector::Flat(FlatVector::TimestampMicros {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 9. spark.cast_legacy_narrow@1 (JVM two's-complement integral narrowing)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyNarrowPayload {
    pub target_bits: u8,
}

impl LegacyNarrowPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize legacy_narrow payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid legacy_narrow payload: {e}"))
    }
}

struct SparkCastLegacyNarrowUdf;

impl ScalarUdf for SparkCastLegacyNarrowUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "cast_legacy_narrow", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument("cast_legacy_narrow expects 1 arg".into()).into());
        };
        Ok(ResolvedSignature { argument_types: vec![arg.clone()] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = LegacyNarrowPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let return_type = match cfg.target_bits {
            8 => DataType::Int8,
            16 => DataType::Int16,
            32 => DataType::Int32,
            other => {
                return Err(UdfError::Fatal(UdfFatalError::InvalidPayload(format!(
                    "invalid target_bits {other}"
                ))));
            }
        };
        let facts = UdfFacts {
            return_type,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkCastLegacyNarrowBound { target_bits: cfg.target_bits })))
    }
}

struct SparkCastLegacyNarrowBound {
    target_bits: u8,
}

impl BoundUdf for SparkCastLegacyNarrowBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCastLegacyNarrowState {
            target_bits: self.target_bits,
        }))
    }
}

struct SparkCastLegacyNarrowState {
    target_bits: u8,
}

impl UdfState for SparkCastLegacyNarrowState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let vals: Vec<Option<i64>> = match &batch.args()[0] {
            Vector::Flat(FlatVector::Int64 { values, nulls }) => (0..n)
                .map(|i| (!nulls.as_ref().is_some_and(|bm| !bm.is_set(i))).then_some(values[i]))
                .collect(),
            Vector::Flat(FlatVector::Int32 { values, nulls }) => (0..n)
                .map(|i| {
                    (!nulls.as_ref().is_some_and(|bm| !bm.is_set(i))).then_some(i64::from(values[i]))
                })
                .collect(),
            Vector::Flat(FlatVector::Int16 { values, nulls }) => (0..n)
                .map(|i| {
                    (!nulls.as_ref().is_some_and(|bm| !bm.is_set(i))).then_some(i64::from(values[i]))
                })
                .collect(),
            Vector::Flat(FlatVector::Int8 { values, nulls }) => (0..n)
                .map(|i| {
                    (!nulls.as_ref().is_some_and(|bm| !bm.is_set(i))).then_some(i64::from(values[i]))
                })
                .collect(),
            other => {
                return Err(UdfFatalError::ContractViolation(format!(
                    "cast_legacy_narrow expected integral input, got {}",
                    other.data_type()
                ))
                .into());
            }
        };
        let mut nulls: Option<MutableBitmap> = None;
        match self.target_bits {
            8 => {
                let mut out = MutableBuffer::<i8>::with_capacity(n);
                for (i, v) in vals.into_iter().enumerate() {
                    match v {
                        Some(x) => out.push(x as i8),
                        None => {
                            out.push(0);
                            nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        }
                    }
                }
                Ok(Vector::Flat(FlatVector::Int8 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            16 => {
                let mut out = MutableBuffer::<i16>::with_capacity(n);
                for (i, v) in vals.into_iter().enumerate() {
                    match v {
                        Some(x) => out.push(x as i16),
                        None => {
                            out.push(0);
                            nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        }
                    }
                }
                Ok(Vector::Flat(FlatVector::Int16 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            32 => {
                let mut out = MutableBuffer::<i32>::with_capacity(n);
                for (i, v) in vals.into_iter().enumerate() {
                    match v {
                        Some(x) => out.push(x as i32),
                        None => {
                            out.push(0);
                            nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                        }
                    }
                }
                Ok(Vector::Flat(FlatVector::Int32 {
                    values: out.freeze(),
                    nulls: nulls.map(MutableBitmap::freeze),
                }))
            }
            _ => unreachable!(),
        }
    }
}
