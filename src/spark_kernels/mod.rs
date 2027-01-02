//! Startup-loaded native Rust Spark scalar kernels and aggregate UDAFs
//! registered with GooseDB's [`UdfRegistryBuilder`].
//!
//! All kernels are vectorized over dense flat batches, carry zero SQL template
//! or `DECIMAL(38,0)` widening overhead, and surface exact Spark error metadata
//! through GooseDB's structured [`goose_common::UserErrorDetail`] channel.

use std::sync::Arc;

use goose_function::{FunctionError, UdfRegistry, UdfRegistryBuilder};

mod agg;
mod arith;
mod bitwise;
mod calendar_interval;
mod cast;
mod collation;
pub use collation::{CollationKeyPayload, KeyCollation, rtrim_space};
mod complex;
pub use complex::{float32_name, float_name, is_valid_decimal_precision};
mod datetime;
mod datetime_interval;
mod decimal;
mod dt_format;
mod interval;
mod java_double;
mod json;
mod math;
mod raise_error;
mod random;
mod regexp;
mod string;
mod time;
mod timestamp;
mod timestamp_nanos;
pub use timestamp_nanos::{NANOS_CARRIER_PRECISION, TsNanosCastPayload, TsNanosEnd};
mod url;
pub(crate) mod vec_util;
mod vector;

pub use agg::{SparkAggMode, SparkAggPayload, SparkFirstLastPayload};
pub use bitwise::BitGetPayload;
pub use calendar_interval::{MakeIntervalPayload, make_interval_checked, safe_string_to_interval};
pub use cast::{
    CastDateTsPayload, CastStrDecPayload, CastStrTsPayload, CastTsTzPayload, LegacyNarrowPayload,
    SparkZone, ZoneConvError, is_safe_date_to_ts_day, parse_spark_date_str,
    parse_spark_decimal_str, parse_spark_int_str, parse_spark_timestamp_ntz_str,
    parse_spark_timestamp_ntz_str_without_zone, parse_spark_timestamp_str,
    parse_spark_timestamp_str_checked, resolve_spark_zone, resolve_spark_zone_exact,
    safe_date_literal_to_fixed_ts_micros,
};
pub use cast::{
    ParsedTs, days_in_month_civil, is_special_datetime_word, is_unverified_zone_id, java_trim, names_unverified_zone, parse_spark_ts_segments,
};
pub use complex::{
    ArrayExtractMode, ArrayExtractPayload, ArrayInsertPayload, ArrayStructExtractPayload,
    CollectionSizePayload, ComplexWidenNode, ComplexWidenPayload, CreateMapPayload,
    MapExtractPayload, MapSortNode, MapSortPayload, PhysTypeTag, SortArrayPayload,
    StructExtractPayload,
};
pub use datetime_interval::{
    DatetimeIntervalOp, DatetimeIntervalPayload, TsSource, subtract_timestamps, time_add_interval,
    time_add_interval_precision, timestamp_add_day_time, timestamp_add_months,
};
pub use datetime::{
    AnsiPayload, DatePartField, DatePartPayload, civil_from_days, date_add_months,
    days_from_civil, extract_date_part,
};
#[doc(hidden)]
pub use decimal::{
    decimal_add_sub, decimal_cast, decimal_div, decimal_int_div, decimal_mod_fold, decimal_mul,
};
pub use dt_format::{
    DateFormatPayload, ParseDtPatternPayload, ParseDtReturnKind, PatternError, compile_dt_pattern,
    date_format_fallible, has_era_field, has_multiple_parse_zones, has_unsupported_dt_field,
    has_unsupported_format_zone, has_unsupported_parse_zone,
};
pub use interval::{
    CalendarInterval, CastIntervalToNumPayload, CastNumToIntervalPayload, CastStrIntervalPayload,
    DayTimeField as KernelDtField, IntervalArithPayload, IntervalEndPayload, IntervalFamily,
    IntervalFamilyPayload, IntervalIntDivPayload, IntervalNumTarget, IntervalParseErr,
    IntervalRangePayload, SparkIntervalAggPayload, YearMonthField as KernelYmField,
    cast_string_to_dt_interval, cast_string_to_ym_interval, decimal128_mul_then_half_up_to_signed_u128,
    div_i128_half_up, get_duration_micros, guava_round_to_i32_half_up, guava_round_to_i64_half_up,
    interval_div_decimal_to_signed_u128, interval_mul_decimal_to_signed_u128,
    make_ym_interval_checked, string_to_interval, string_to_interval_with_units, truncate_dt,
    truncate_ym, try_cast_string_to_dt_interval, try_cast_string_to_ym_interval,
};
pub use math::{BRoundPayload, CeilFloorPayload, ConvPayload};
pub use json::{
    FromJsonPayload, JsonInferError, JsonInferOptions, JsonScannerOpts, JsonTypeNode,
    NEGATIVE_SCALE_CONF, SchemaOfJsonPayload, ToJsonPayload, infer_json_schema, raw_json_copy_probe,
};
pub use raise_error::{RaiseErrorPayload, format_raise_param};
pub use random::{
    BarrierPayload, Draw, Layout, MAX_RANDSTR_LEN, Number, RandomPayload, SeedPayload, SparkXorShiftRandom,
    UniformValue, fdlibm_log, uniform_cast, uniform_range_proof, uniform_type,
};
pub use regexp::{RegexpTranslateErr, validate_java_regex_pattern};
pub use string::{
    ILikePayload, LikePayload, MaskPayload, StrLenMode, StrLenPayload, ToBinaryPayload,
    ToCharNumPayload, TrimMode, TrimPayload, spark_sql_string_param, validate_like_pattern,
    validate_number_format,
};
pub use time::{
    CastStrTimePayload, CastTimeDecimalPayload, CastTimeIntPayload, CastTimeTsPayload,
    CastTsTimePayload, MakeTimePayload, MakeTimestampDateTimePayload, TimeFormatPayload,
    TimeFromUnit, TimeFromUnitsPayload, TimePartField, TimePartPayload, TimeToUnit,
    TimeToUnitsPayload, ToTimePayload, format_time_nanos, format_time_sql_literal,
    fractional_seconds_digits, parse_spark_time_str, parse_time_with_pattern,
    time_pattern_supported, truncate_time_to_precision,
};
pub use timestamp::{
    MakeTimestampPayload, TimestampUnitPayload, UnixEpochPayload, UnixEpochUnit,
};
pub use url::{CaseConvertPayload, TryPayload};

/// Namespace shared by all Spark scalar kernels and UDAFs.
pub const SPARK_NAMESPACE: &str = "spark";

/// Wire version of all Spark kernels.
pub const KERNEL_VERSION: u32 = 1;

/// Registers all Spark scalar kernels and UDAFs on `builder`.
pub fn register_spark_kernels(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    raise_error::register(builder)?;
    arith::register(builder)?;
    bitwise::register(builder)?;
    calendar_interval::register(builder)?;
    cast::register(builder)?;
    collation::register(builder)?;
    complex::register(builder)?;
    datetime::register(builder)?;
    datetime_interval::register(builder)?;
    dt_format::register(builder)?;
    interval::register(builder)?;
    json::register(builder)?;
    math::register(builder)?;
    random::register(builder)?;
    regexp::register(builder)?;
    string::register(builder)?;
    time::register(builder)?;
    timestamp::register(builder)?;
    timestamp_nanos::register(builder)?;
    url::register(builder)?;
    vector::register(builder)?;
    agg::register(builder)?;
    Ok(())
}

/// Alias matching `register_spark_kernels` for callers expecting `register_spark_udfs`.
pub fn register_spark_udfs(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    register_spark_kernels(builder)
}

/// Builds an immutable startup [`UdfRegistry`] preloaded with all Spark kernels and UDAFs.
pub fn spark_udf_registry() -> Arc<UdfRegistry> {
    let mut builder = UdfRegistry::builder();
    register_spark_kernels(&mut builder).expect("Spark kernel registration must succeed");
    Arc::new(builder.build())
}
