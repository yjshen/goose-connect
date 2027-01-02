//! Spark scalar semantics. Each signature binds the physical template and
//! argument evaluation order together, before any plan rewrites.
use crate::ir::{DataType as T, Literal};
use crate::spark_kernels::Number;
use crate::logical::*;
use crate::types::implicit_cast as cast;
use crate::types::{common_type, is_fractional, is_integral, is_numeric};
use crate::{types, unsupported};
use Tpl::*;
use std::sync::Arc;
use tonic::Status;

use crate::errors::{ANSI, SparkErrorSite, SparkExceptionKind as Ex, analysis, plain_analysis};
type Descriptor = (&'static str, Ex);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Func {
    Add,
    Sub,
    Mul,
    Div,
    Quotient,
    Rem,
    Pmod,
    Negative,
    Positive,
    CaseWhen,
    Operator,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    NullSafe,
    And,
    Or,
    Not,
    IsNull,
    IsNotNull,
    If,
    Coalesce,
    Rand,
    Cast,
    Abs,
    Round,
    Ln,
    Log,
    Substring,
    ConcatWs,
    ToDate,
    Hour,
    DateAdd,
    ElementAt,
    InvalidArrayIndex,
    RaiseError,
    Size,
    CurrentTimestamp,
    CurrentDate,
    BitCount,
    BitGet,
    ShiftLeft,
    ShiftRight,
    ShiftRightUnsigned,
    BRound,
    Ceil,
    Floor,
    Bin,
    Conv,
    WidthBucket,
    Signum,
    Sec,
    Csc,
    Cot,
    Mask,
    Unhex,
    Hex,
    LPad,
    RPad,
    Like,
    ILike,
    SplitPart,
    Left,
    Right,
    Replace,
    Concat,
    Trim,
    BTrim,
    LTrim,
    RTrim,
    BitLength,
    OctetLength,
    CharLength,
    DateSub,
    DateAddMonths,
    MakeDate,
    NextDay,
    Year,
    Month,
    DayOfMonth,
    Quarter,
    DayOfWeek,
    DayOfYear,
    WeekOfYear,
    DateFromUnixDate,
    UnixDate,
    Weekday,
    LocalTimestamp,
    MakeTimestamp,
    TryMakeTimestamp,
    TimestampAdd,
    TimestampDiff,
    ToTimestamp,
    TryToTimestamp,
    UnixTimestamp,
    ToUnixTimestamp,
    DateFormat,
    RegexpExtract,
    RegexpReplace,
    RegexpLike,
    RegexpCount,
    RegexpSubstr,
    RegexpInstr,
    ParseUrl,
    UrlEncode,
    UrlDecode,
    TryUrlDecode,
    Encode,
    Locate,
    Lower,
    Upper,
    Uuid,
    Randn,
    Uniform,
    RandStr,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    BitwiseNot,
    Array,
    Struct,
    Map,
    Subscript,
    Get,
    TryElementAt,
    ArraySize,
    StructExtract,
    ArrayStructExtract,
    ToBinary,
    TryToBinary,
    ToCharNum,
    VectorNorm,
    VectorNormalize,
    VectorCosineSimilarity,
    VectorInnerProduct,
    VectorL2Distance,
    Split,
    RegexpExtractAll,
    JsonArrayLength,
    JsonObjectKeys,
    ToJson,
    FromJson,
    SchemaOfJson,
    Ascii,
    MapContainsKey,
    MapKeys,
    MapValues,
    MapEntries,
    ArrayContains,
    Reverse,
    SortArray,
    Slice,
    ArrayInsert,
    ArraysZip,
    MapSort,
    MakeYmInterval,
    MakeDtInterval,
    MakeInterval,
    Greatest,
    Least,
    MakeTime,
    TimeTrunc,
    TimeDiff,
    TimeFromSeconds,
    TimeFromMillis,
    TimeFromMicros,
    TimeToSeconds,
    TimeToMillis,
    TimeToMicros,
    ToTime,
    TryToTime,
    Minute,
    Second,
    TimeExtract,
    SubtractTimes,
    /// Spark `Collate`, and the hidden retyping of `CollationTypeCoercion`: the value passes
    /// through and only the collation of its type changes. See `analyze::collation`.
    Collate,
    /// Spark `CollationKey`: a plain STRING whose bytes compare like the collated value.
    CollationKey,
    /// A higher-order call that passed analysis; see `higher_order_placeholder`.
    HigherOrder,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AggregateKind {
    Ordinary,
    FirstLast,
    Statistic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FuncKind {
    Scalar,
    Aggregate(AggregateKind),
    Window,
    Generator,
}

impl FuncKind {
    pub fn reject(self, name: &str) -> Status {
        let message = format!("unbound {self:?} {name}");
        match self {
            Self::Aggregate(AggregateKind::FirstLast) => unsupported("first-last", message),
            Self::Aggregate(AggregateKind::Statistic) => unsupported("statistic", message),
            Self::Aggregate(AggregateKind::Ordinary) => unsupported("aggregate-call", message),
            Self::Generator => unsupported("generator", message),
            Self::Window => unsupported("window-call", message),
            Self::Scalar => unsupported("function-name", message),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Policy {
    Always,
    StrictRight,
    DivisorFirst,
    LocatePosFirst,
    RightIf(Test),
    Branches,
    Coalesce,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fallibility {
    Never,
    AnsiIntegral,
    AnsiDivision,
    Conversion,
    // The binder decides from bound argument types, constants and mode.
    Bound,
}

// Who requires a constant argument: Spark's own type check, or only our
// lowering (Spark accepts a column there).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Need {
    SparkLiteral,
    SparkFoldable,
    LoweringRequired,
    LoweringOptional,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConstRole {
    Literal(Need),
    Seed(Need),
    TargetType,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConstSpec {
    None,
    Positions(&'static [(usize, ConstRole)]),
    #[allow(dead_code)] // Frozen for alternating key/value signatures.
    EvenPositions(ConstRole),
    TailFrom(usize, ConstRole),
}

impl ConstSpec {
    fn role(self, pos: usize) -> Option<ConstRole> {
        match self {
            Self::Positions(v) => v.iter().find(|(i, _)| *i == pos).map(|(_, r)| *r),
            Self::EvenPositions(r) if pos % 2 == 0 => Some(r),
            Self::TailFrom(i, r) if pos >= i => Some(r),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stability {
    Immutable,
    Stable,
    Volatile,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateKind {
    None,
    #[allow(dead_code)] // Reserved for E1 stateless calls with reusable buffers.
    Scratch,
    OrderedStream,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputSpec {
    Custom,
    Boolean,
    Double,
    String,
}

type Bind = fn(FuncDef, Vec<Expr>, Params, &Ctx) -> Result<Expr>;

#[derive(Clone, Copy, Debug)]
pub struct FuncDef {
    pub id: Func,
    pub name: &'static str,
    pub kind: FuncKind,
    bind: Bind,
    arity: (usize, usize),
    pub aliases: &'static [&'static str],
    constants: ConstSpec,
    input: InputSpec,
    pub positional: bool,
    pub stability: Stability,
    pub state: StateKind,
    pub(crate) can_fold: bool,
    pub null_intolerant: bool,
    policy: Policy,
    failure: Fallibility,
    pub errors: &'static [Descriptor],
    rejections: &'static [&'static str],
}

// IDs are unique for bound calls. Function addresses are not stable identities.
impl PartialEq for FuncDef {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.name == other.name
            && self.kind == other.kind
            && self.arity == other.arity
            && self.constants == other.constants
            && self.can_fold == other.can_fold
            && self.aliases == other.aliases
            && self.input == other.input
            && self.positional == other.positional
            && self.null_intolerant == other.null_intolerant
            && self.policy == other.policy
            && self.failure == other.failure
            && self.errors == other.errors
            && self.rejections == other.rejections
            && self.stability == other.stability
            && self.state == other.state
    }
}

const OVERFLOW: &[Descriptor] =
    &[("ARITHMETIC_OVERFLOW", Ex::Arithmetic), ("BINARY_ARITHMETIC_OVERFLOW", Ex::Arithmetic)];
const INDEX_ERRORS: &[Descriptor] = &[
    ("INVALID_INDEX_OF_ZERO", Ex::Runtime),
    ("INVALID_ARRAY_INDEX_IN_ELEMENT_AT", Ex::ArrayIndexOutOfBounds),
];
const CAST_ERRORS: &[Descriptor] = &[
    ("CAST_INVALID_INPUT", Ex::NumberFormat),
    ("CAST_INVALID_INPUT", Ex::DateTime),
    ("CAST_INVALID_INPUT", Ex::Runtime),
    ("CAST_OVERFLOW", Ex::Arithmetic),
    ("NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION", Ex::Arithmetic),
];

const fn scalar(
    bind: Bind,
    id: Func,
    name: &'static str,
    arity: usize,
    null_intolerant: bool,
    policy: Policy,
    failure: Fallibility,
    errors: &'static [Descriptor],
) -> FuncDef {
    FuncDef {
        id,
        name,
        kind: FuncKind::Scalar,
        bind,
        arity: match id {
            Func::CaseWhen
            | Func::Coalesce
            | Func::Greatest
            | Func::Least
            | Func::ConcatWs
            | Func::Concat
            | Func::Array
            | Func::Struct
            | Func::Map
            | Func::ArraysZip
            | Func::HigherOrder => (arity, usize::MAX),
            Func::Round
            | Func::BRound
            | Func::Ceil
            | Func::Floor
            | Func::Log
            | Func::Substring
            | Func::ToDate
            | Func::ToTimestamp
            | Func::TryToTimestamp
            | Func::ToUnixTimestamp
            | Func::LPad
            | Func::RPad
            | Func::Replace
            | Func::Trim
            | Func::BTrim
            | Func::LTrim
            | Func::RTrim
            | Func::RegexpExtract
            | Func::RegexpReplace
            | Func::RegexpInstr
            | Func::RegexpExtractAll
            | Func::Split
            | Func::ToBinary
            | Func::TryToBinary
            | Func::ToCharNum
            | Func::VectorNorm
            | Func::VectorNormalize
            | Func::ParseUrl
            | Func::Locate
            | Func::SortArray => (arity, arity + 1),
            Func::Rand | Func::Randn => (0, 1),
            Func::Uniform => (2, 3),
            Func::RandStr => (1, 2),
            Func::UnixTimestamp | Func::MakeYmInterval => (0, 2),
            Func::MakeDtInterval => (0, 4),
            Func::MakeInterval => (0, 7),
            Func::MakeTimestamp | Func::TryMakeTimestamp => (1, 7),
            Func::ToTime | Func::TryToTime => (0, usize::MAX),
            _ => (arity, arity),
        },
        aliases: match id {
            Func::Eq => &["="],
            Func::Ne => &["<>"],
            Func::Rem => &["mod"],
            Func::Rand => &["random"],
            Func::Negative => &["unary_minus"],
            Func::Positive => &["positive"],
            Func::Substring => &["substr"],
            Func::CurrentTimestamp => &["now"],
            Func::CurrentDate => &["curdate"],
            Func::BitGet => &["getbit"],
            Func::ShiftLeft => &["<<"],
            Func::ShiftRight => &[">>"],
            Func::ShiftRightUnsigned => &[">>>"],
            Func::Ceil => &["ceiling"],
            Func::CharLength => &["character_length", "length", "len"],
            Func::DayOfMonth => &["day"],
            Func::RegexpLike => &["regexp", "rlike"],
            Func::Locate => &["position"],
            Func::Lower => &["lcase"],
            Func::Upper => &["ucase"],
            Func::Size => &["cardinality"],
            Func::Signum => &["sign"],
            _ => &[],
        },
        constants: match id {
            Func::Round | Func::BRound | Func::Ceil | Func::Floor => {
                ConstSpec::Positions(&[(1, ConstRole::Literal(Need::SparkFoldable))])
            }
            Func::RegexpReplace => {
                ConstSpec::Positions(&[(3, ConstRole::Literal(Need::SparkFoldable))])
            }
            Func::ToDate
            | Func::ToTimestamp
            | Func::TryToTimestamp
            | Func::UnixTimestamp
            | Func::ToUnixTimestamp
            | Func::DateFormat => {
                ConstSpec::TailFrom(1, ConstRole::Literal(Need::LoweringRequired))
            }
            Func::TimestampAdd | Func::TimestampDiff => {
                ConstSpec::Positions(&[(0, ConstRole::Literal(Need::SparkLiteral))])
            }
            Func::Rand | Func::Randn => ConstSpec::Positions(&[(0, ConstRole::Seed(Need::SparkLiteral))]),
            Func::Uniform => ConstSpec::Positions(&[
                (0, ConstRole::Literal(Need::LoweringRequired)),
                (1, ConstRole::Literal(Need::LoweringRequired)),
                (2, ConstRole::Seed(Need::SparkLiteral)),
            ]),
            Func::RandStr => ConstSpec::Positions(&[
                (0, ConstRole::Literal(Need::LoweringRequired)),
                (1, ConstRole::Seed(Need::SparkLiteral)),
            ]),
            Func::Cast | Func::FromJson | Func::Collate => ConstSpec::Positions(&[(1, ConstRole::TargetType)]),
            Func::HigherOrder => ConstSpec::TailFrom(0, ConstRole::TargetType),
            _ => ConstSpec::None,
        },
        input: match id {
            Func::And | Func::Or | Func::Not => InputSpec::Boolean,
            Func::Ln | Func::Log | Func::Sec | Func::Csc | Func::Cot => InputSpec::Double,
            Func::ConcatWs => InputSpec::String,
            _ => InputSpec::Custom,
        },
        stability: match id {
            Func::Rand | Func::Randn | Func::Uniform | Func::RandStr | Func::Uuid => Stability::Volatile,
            Func::CurrentTimestamp | Func::CurrentDate | Func::LocalTimestamp | Func::UnixTimestamp => {
                Stability::Stable
            }
            _ => Stability::Immutable,
        },
        state: if matches!(id, Func::Rand | Func::Randn | Func::Uniform | Func::RandStr) {
            StateKind::OrderedStream
        } else {
            StateKind::None
        },
        positional: matches!(id, Func::Uuid),
        // Opt in only functions with a literal result when all children are literals.
        can_fold: matches!(
            id,
            Func::Add
                | Func::Collate
                | Func::Sub
                | Func::Mul
                | Func::Div
                | Func::Quotient
                | Func::Rem
                | Func::Pmod
                | Func::Negative
                | Func::Positive
                | Func::CaseWhen
                | Func::Eq
                | Func::Ne
                | Func::Lt
                | Func::Le
                | Func::Gt
                | Func::Ge
                | Func::NullSafe
                | Func::And
                | Func::Or
                | Func::Not
                | Func::IsNull
                | Func::IsNotNull
                | Func::If
                | Func::Coalesce
                | Func::Greatest
                | Func::Least
                | Func::Cast
                | Func::Abs
                | Func::Round
                | Func::Ln
                | Func::Log
                | Func::Substring
                | Func::ConcatWs
                | Func::ToDate
                | Func::Hour
                | Func::DateAdd
                | Func::ElementAt
                | Func::TryElementAt
                | Func::Subscript
                | Func::Get
                | Func::Size
                | Func::ArraySize
                | Func::Array
                | Func::Struct
                | Func::Map
                | Func::StructExtract
                | Func::ArrayStructExtract
                | Func::ToBinary
                | Func::TryToBinary
                | Func::ToCharNum
                | Func::VectorNorm
                | Func::VectorNormalize
                | Func::VectorCosineSimilarity
                | Func::VectorInnerProduct
                | Func::VectorL2Distance
                | Func::Split
                | Func::RegexpExtractAll
                | Func::JsonArrayLength
                | Func::JsonObjectKeys
                | Func::ToJson
                | Func::FromJson
                | Func::SchemaOfJson
                | Func::Ascii
                | Func::MapContainsKey
                | Func::MapKeys
                | Func::MapValues
                | Func::MapEntries
                | Func::ArrayContains
                | Func::Reverse
                | Func::SortArray
                | Func::Slice
                | Func::ArrayInsert
                | Func::ArraysZip
                | Func::BitCount
                | Func::BitGet
                | Func::ShiftLeft
                | Func::ShiftRight
                | Func::ShiftRightUnsigned
                | Func::BRound
                | Func::Ceil
                | Func::Floor
                | Func::Bin
                | Func::Conv
                | Func::WidthBucket
                | Func::Signum
                | Func::Sec
                | Func::Csc
                | Func::Cot
                | Func::Mask
                | Func::Unhex
                | Func::Hex
                | Func::LPad
                | Func::RPad
                | Func::Like
                | Func::ILike
                | Func::SplitPart
                | Func::Left
                | Func::Right
                | Func::Replace
                | Func::Concat
                | Func::Trim
                | Func::BTrim
                | Func::LTrim
                | Func::RTrim
                | Func::BitLength
                | Func::OctetLength
                | Func::CharLength
                | Func::DateSub
                | Func::DateAddMonths
                | Func::MakeDate
                | Func::NextDay
                | Func::Year
                | Func::Month
                | Func::DayOfMonth
                | Func::Quarter
                | Func::DayOfWeek
                | Func::DayOfYear
                | Func::WeekOfYear
                | Func::DateFromUnixDate
                | Func::UnixDate
                | Func::Weekday
                | Func::MakeTimestamp
                | Func::TryMakeTimestamp
                | Func::MakeYmInterval
                | Func::MakeDtInterval
                | Func::MakeInterval
                | Func::TimestampAdd
                | Func::TimestampDiff
                | Func::ToTimestamp
                | Func::TryToTimestamp
                | Func::ToUnixTimestamp
                | Func::DateFormat
                | Func::MakeTime
                | Func::TimeTrunc
                | Func::TimeDiff
                | Func::TimeFromSeconds
                | Func::TimeFromMillis
                | Func::TimeFromMicros
                | Func::TimeToSeconds
                | Func::TimeToMillis
                | Func::TimeToMicros
                | Func::ToTime
                | Func::TryToTime
                | Func::Minute
                | Func::Second
                | Func::TimeExtract
                | Func::SubtractTimes
                | Func::RegexpExtract
                | Func::RegexpReplace
                | Func::RegexpLike
                | Func::RegexpCount
                | Func::RegexpSubstr
                | Func::RegexpInstr
                | Func::ParseUrl
                | Func::UrlEncode
                | Func::UrlDecode
                | Func::TryUrlDecode
                | Func::Encode
                | Func::Locate
                | Func::Lower
                | Func::Upper
                | Func::BitwiseAnd
                | Func::BitwiseOr
                | Func::BitwiseXor
                | Func::BitwiseNot
        ),
        rejections: match id {
            Func::Cast => &["U-hex-float"],
            Func::Round => &["U-round-double-range"],
            Func::ElementAt | Func::Subscript => &["U-element-at-null-index"],
            Func::RegexpExtract
            | Func::RegexpReplace
            | Func::RegexpLike
            | Func::RegexpCount
            | Func::RegexpSubstr
            | Func::RegexpInstr
            | Func::RegexpExtractAll
            | Func::Split
            | Func::ParseUrl => &["U-regexp"],
            Func::VectorNormalize => &["U-signed-zero"],
            Func::WidthBucket => &["U-overflow"],
            Func::ToJson => &["U-datetime-pattern", "U-json-value"],
            Func::FromJson => &["U-signed-zero", "U-datetime-pattern", "U-json-value"],
            Func::SchemaOfJson => &["U-json-schema"],
            Func::HigherOrder => &["U-hof-eval"],
            _ => &[],
        },
        null_intolerant,
        policy,
        failure,
        errors,
    }
}

const fn operator(name: &'static str, kind: FuncKind) -> FuncDef {
    FuncDef {
        kind,
        ..scalar(reject_operator, Func::Operator, name, 0, false, Policy::Always, Fallibility::Never, &[])
    }
}

fn reject_operator(d: FuncDef, _: Vec<Expr>, _: Params, _: &Ctx) -> Result<Expr> {
    Err(d.kind.reject(d.name))
}

#[rustfmt::skip]
const TABLE: &[FuncDef] = {
    use Fallibility::*;
    use Func as F;
    use Policy::*;
    &[
        scalar(bind_arithmetic, F::Add, "+", 2, true, StrictRight, AnsiIntegral, OVERFLOW),
        scalar(bind_arithmetic, F::Sub, "-", 2, true, StrictRight, AnsiIntegral, OVERFLOW),
        scalar(bind_arithmetic, F::Mul, "*", 2, true, StrictRight, AnsiIntegral, OVERFLOW),
        scalar(
            bind_unary,
            F::Negative,
            "negative",
            1,
            true,
            Always,
            AnsiIntegral,
            &[("ARITHMETIC_OVERFLOW", Ex::Arithmetic)],
        ),
        scalar(bind_arithmetic, F::Div, "/", 2, true, DivisorFirst, AnsiDivision, &[("DIVIDE_BY_ZERO", Ex::Arithmetic)]),
        scalar(
            bind_arithmetic,
            F::Quotient,
            "div",
            2,
            true,
            DivisorFirst,
            AnsiDivision,
            &[
                ("DIVIDE_BY_ZERO", Ex::Arithmetic),
                ("ARITHMETIC_OVERFLOW", Ex::Arithmetic),
            ],
        ),
        scalar(
            bind_arithmetic,
            F::Rem,
            "%",
            2,
            true,
            DivisorFirst,
            AnsiDivision,
            &[("REMAINDER_BY_ZERO", Ex::Arithmetic)],
        ),
        scalar(
            bind_arithmetic,
            F::Pmod,
            "pmod",
            2,
            true,
            DivisorFirst,
            AnsiDivision,
            &[
                ("REMAINDER_BY_ZERO", Ex::Arithmetic),
                ("NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION", Ex::Arithmetic),
            ],
        ),
        scalar(bind_compare, F::Eq, "==", 2, true, StrictRight, Never, &[]),
        scalar(bind_compare, F::Ne, "!=", 2, true, StrictRight, Never, &[]),
        scalar(bind_compare, F::Lt, "<", 2, true, StrictRight, Never, &[]),
        scalar(bind_compare, F::Le, "<=", 2, true, StrictRight, Never, &[]),
        scalar(bind_compare, F::Gt, ">", 2, true, StrictRight, Never, &[]),
        scalar(bind_compare, F::Ge, ">=", 2, true, StrictRight, Never, &[]),
        scalar(bind_compare, F::NullSafe, "<=>", 2, false, Always, Never, &[]),
        scalar(bind_logic, F::And, "and", 2, false, RightIf(Test::NotFalse), Never, &[]),
        scalar(bind_logic, F::Or, "or", 2, false, RightIf(Test::NotTrue), Never, &[]),
        scalar(bind_logic, F::Not, "not", 1, true, Always, Never, &[]),
        scalar(bind_test, F::IsNull, "isnull", 1, false, Always, Never, &[]),
        scalar(bind_test, F::IsNotNull, "isnotnull", 1, false, Always, Never, &[]),
        scalar(bind_branches, F::If, "if", 3, false, Branches, Never, &[]),
        scalar(bind_branches, F::Coalesce, "coalesce", 1, false, Coalesce, Never, &[]),
        scalar(bind_greatest_least, F::Greatest, "greatest", 2, false, Always, Never, &[]),
        scalar(bind_greatest_least, F::Least, "least", 2, false, Always, Never, &[]),
        scalar(bind_branches, F::CaseWhen, "when", 2, false, Branches, Never, &[]),
        scalar(bind_unary, F::Positive, "unary_plus", 1, true, Always, Never, &[]),
        scalar(bind_rand, F::Rand, "rand", 0, false, Always, Never, &[]),
        scalar(bind_convert, F::Cast, "cast", 1, true, Always, Conversion, CAST_ERRORS),
        scalar(bind_collate, F::Collate, "collate", 1, false, Always, Never, &[]),
        scalar(bind_collation_key, F::CollationKey, "$collation_key", 1, true, Always, Never, &[]),
        scalar(bind_abs, F::Abs, "abs", 1, true, Always, AnsiIntegral, &[("ARITHMETIC_OVERFLOW", Ex::Arithmetic)]),
        scalar(bind_round, F::Round, "round", 1, true, Always, Bound, &[("ARITHMETIC_OVERFLOW", Ex::Arithmetic)]),
        scalar(bind_log, F::Ln, "ln", 1, true, Always, Never, &[]),
        scalar(bind_log, F::Log, "log", 1, true, StrictRight, Never, &[]),
        scalar(bind_substring, F::Substring, "substring", 2, true, StrictRight, Never, &[]),
        scalar(bind_concat_ws, F::ConcatWs, "concat_ws", 1, false, Always, Never, &[]),
        scalar(bind_to_date, F::ToDate, "to_date", 1, true, Always, Bound, &[("CANNOT_PARSE_TIMESTAMP", Ex::DateTime)]),
        scalar(bind_hour, F::Hour, "hour", 1, true, Always, Never, &[]),
        scalar(bind_time_part_fn, F::Minute, "minute", 1, true, Always, Never, &[]),
        scalar(bind_time_part_fn, F::Second, "second", 1, true, Always, Never, &[]),
        scalar(bind_time_extract, F::TimeExtract, "$time_extract", 1, true, Always, Never, &[]),
        scalar(bind_subtract_times, F::SubtractTimes, "$subtract_times", 2, true, StrictRight, Never, &[]),
        scalar(
            bind_make_time,
            F::MakeTime,
            "make_time",
            3,
            true,
            StrictRight,
            Bound,
            &[("DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION", Ex::DateTime)],
        ),
        scalar(
            bind_time_trunc,
            F::TimeTrunc,
            "time_trunc",
            2,
            true,
            StrictRight,
            Bound,
            &[("INVALID_PARAMETER_VALUE.TIME_UNIT", Ex::SparkIllegalArgument)],
        ),
        scalar(
            bind_time_diff,
            F::TimeDiff,
            "time_diff",
            3,
            true,
            StrictRight,
            Bound,
            &[("INVALID_PARAMETER_VALUE.TIME_UNIT", Ex::SparkIllegalArgument)],
        ),
        scalar(
            bind_time_from_units,
            F::TimeFromSeconds,
            "time_from_seconds",
            1,
            true,
            Always,
            Bound,
            &[("DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION", Ex::DateTime)],
        ),
        scalar(
            bind_time_from_units,
            F::TimeFromMillis,
            "time_from_millis",
            1,
            true,
            Always,
            Bound,
            &[("DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION", Ex::DateTime)],
        ),
        scalar(
            bind_time_from_units,
            F::TimeFromMicros,
            "time_from_micros",
            1,
            true,
            Always,
            Bound,
            &[("DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION", Ex::DateTime)],
        ),
        scalar(bind_time_to_units, F::TimeToSeconds, "time_to_seconds", 1, true, Always, Never, &[]),
        scalar(bind_time_to_units, F::TimeToMillis, "time_to_millis", 1, true, Always, Never, &[]),
        scalar(bind_time_to_units, F::TimeToMicros, "time_to_micros", 1, true, Always, Never, &[]),
        scalar(
            bind_to_time,
            F::ToTime,
            "to_time",
            1,
            true,
            StrictRight,
            Bound,
            &[("CANNOT_PARSE_TIME", Ex::DateTime)],
        ),
        scalar(bind_to_time, F::TryToTime, "try_to_time", 1, true, StrictRight, Bound, &[]),
        scalar(bind_date_add, F::DateAdd, "date_add", 2, true, StrictRight, Never, &[]),
        scalar(bind_date_add, F::DateSub, "date_sub", 2, true, StrictRight, Never, &[]),
        scalar(
            bind_date_add_months,
            F::DateAddMonths,
            "date_add_months",
            2,
            true,
            StrictRight,
            Bound,
            &[("ARITHMETIC_OVERFLOW", Ex::Arithmetic)],
        ),
        scalar(bind_date_part, F::Year, "year", 1, true, Always, Never, &[]),
        scalar(bind_date_part, F::Month, "month", 1, true, Always, Never, &[]),
        scalar(bind_date_part, F::DayOfMonth, "dayofmonth", 1, true, Always, Never, &[]),
        scalar(bind_date_part, F::Quarter, "quarter", 1, true, Always, Never, &[]),
        scalar(bind_date_part, F::DayOfWeek, "dayofweek", 1, true, Always, Never, &[]),
        scalar(bind_date_part, F::DayOfYear, "dayofyear", 1, true, Always, Never, &[]),
        scalar(bind_date_part, F::WeekOfYear, "weekofyear", 1, true, Always, Never, &[]),
        scalar(
            bind_make_date,
            F::MakeDate,
            "make_date",
            3,
            true,
            StrictRight,
            Bound,
            &[
                ("DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION", Ex::DateTime),
                ("ARITHMETIC_OVERFLOW", Ex::Arithmetic),
            ],
        ),
        scalar(
            bind_next_day,
            F::NextDay,
            "next_day",
            2,
            true,
            StrictRight,
            Bound,
            &[("ILLEGAL_DAY_OF_WEEK", Ex::SparkIllegalArgument)],
        ),
        scalar(bind_element_at, F::ElementAt, "element_at", 2, true, StrictRight, Bound, INDEX_ERRORS),
        scalar(
            bind_element_at,
            F::TryElementAt,
            "try_element_at",
            2,
            true,
            StrictRight,
            Bound,
            &[("INVALID_INDEX_OF_ZERO", Ex::Runtime)],
        ),
        scalar(
            bind_subscript,
            F::Subscript,
            "[]",
            2,
            true,
            StrictRight,
            Bound,
            &[("INVALID_ARRAY_INDEX", Ex::ArrayIndexOutOfBounds)],
        ),
        scalar(bind_get, F::Get, "get", 2, true, StrictRight, Never, &[]),
        scalar(bind_index_error, F::InvalidArrayIndex, "invalid_array_index", 2, true, StrictRight, Bound,
            &[("INVALID_ARRAY_INDEX", Ex::ArrayIndexOutOfBounds)]),
        scalar(bind_raise_error, F::RaiseError, "raise_error", 1, false, Always, Bound,
            &[("USER_RAISED_EXCEPTION", Ex::Runtime)]),
        scalar(bind_size, F::Size, "size", 1, false, Always, Never, &[]),
        scalar(bind_array_size, F::ArraySize, "array_size", 1, true, Always, Never, &[]),
        scalar(bind_array, F::Array, "array", 0, false, Always, Bound, &[]),
        scalar(bind_struct, F::Struct, "struct", 0, false, Always, Bound, &[]),
        scalar(
            bind_map,
            F::Map,
            "map",
            0,
            false,
            Always,
            Bound,
            &[("NULL_MAP_KEY", Ex::Runtime), ("DUPLICATED_MAP_KEY", Ex::Runtime)],
        ),
        scalar(bind_struct_extract, F::StructExtract, "$struct_extract", 1, true, Always, Never, &[]),
        scalar(
            bind_array_struct_extract,
            F::ArrayStructExtract,
            "$array_struct_extract",
            1,
            true,
            Always,
            Never,
            &[],
        ),
        scalar(bind_map_contains_key, F::MapContainsKey, "map_contains_key", 2, true, StrictRight, Never, &[]),
        scalar(bind_map_keys, F::MapKeys, "map_keys", 1, true, Always, Never, &[]),
        scalar(bind_map_values, F::MapValues, "map_values", 1, true, Always, Never, &[]),
        scalar(bind_map_entries, F::MapEntries, "map_entries", 1, true, Always, Never, &[]),
        scalar(bind_array_contains, F::ArrayContains, "array_contains", 2, true, StrictRight, Never, &[]),
        scalar(bind_reverse, F::Reverse, "reverse", 1, true, Always, Never, &[]),
        scalar(bind_sort_array, F::SortArray, "sort_array", 1, true, StrictRight, Never, &[]),
        scalar(
            bind_slice,
            F::Slice,
            "slice",
            3,
            true,
            StrictRight,
            Bound,
            &[
                ("INVALID_PARAMETER_VALUE.START", Ex::Runtime),
                ("INVALID_PARAMETER_VALUE.LENGTH", Ex::Runtime),
            ],
        ),
        scalar(
            bind_array_insert,
            F::ArrayInsert,
            "array_insert",
            3,
            false,
            StrictRight,
            Bound,
            &[
                ("INVALID_INDEX_OF_ZERO", Ex::Runtime),
                ("COLLECTION_SIZE_LIMIT_EXCEEDED.FUNCTION", Ex::Runtime),
            ],
        ),
        scalar(bind_arrays_zip, F::ArraysZip, "arrays_zip", 0, false, Always, Never, &[]),
        scalar(bind_map_sort, F::MapSort, "$map_sort", 1, true, Always, Never, &[]),
        scalar(bind_higher_order, F::HigherOrder, "$higher_order", 0, false, Always, Bound, &[]),
        scalar(bind_now, F::CurrentTimestamp, "current_timestamp", 0, false, Always, Never, &[]),
        scalar(bind_now, F::CurrentDate, "current_date", 0, false, Always, Never, &[]),
        scalar(bind_bit_count, F::BitCount, "bit_count", 1, true, Always, Never, &[]),
        scalar(
            bind_bit_get,
            F::BitGet,
            "bit_get",
            2,
            true,
            StrictRight,
            Bound,
            &[("INVALID_PARAMETER_VALUE.BIT_POSITION_RANGE", Ex::SparkIllegalArgument)],
        ),
        scalar(bind_shift, F::ShiftLeft, "shiftleft", 2, true, StrictRight, Never, &[]),
        scalar(bind_shift, F::ShiftRight, "shiftright", 2, true, StrictRight, Never, &[]),
        scalar(bind_shift, F::ShiftRightUnsigned, "shiftrightunsigned", 2, true, StrictRight, Never, &[]),
        scalar(
            bind_bround,
            F::BRound,
            "bround",
            1,
            true,
            Always,
            Bound,
            &[
                ("ARITHMETIC_OVERFLOW", Ex::Arithmetic),
                ("NUMERIC_VALUE_OUT_OF_RANGE.WITHOUT_SUGGESTION", Ex::Arithmetic),
            ],
        ),
        scalar(
            bind_ceil_floor,
            F::Ceil,
            "ceil",
            1,
            true,
            Always,
            Bound,
            &[
                ("ARITHMETIC_OVERFLOW", Ex::Arithmetic),
                ("NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION", Ex::Arithmetic),
                ("NUMERIC_VALUE_OUT_OF_RANGE.WITHOUT_SUGGESTION", Ex::Arithmetic),
            ],
        ),
        scalar(
            bind_ceil_floor,
            F::Floor,
            "floor",
            1,
            true,
            Always,
            Bound,
            &[
                ("ARITHMETIC_OVERFLOW", Ex::Arithmetic),
                ("NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION", Ex::Arithmetic),
                ("NUMERIC_VALUE_OUT_OF_RANGE.WITHOUT_SUGGESTION", Ex::Arithmetic),
            ],
        ),
        scalar(bind_bin, F::Bin, "bin", 1, true, Always, Never, &[]),
        scalar(bind_conv, F::Conv, "conv", 3, true, StrictRight, Bound, &[("ARITHMETIC_OVERFLOW", Ex::Arithmetic)]),
        scalar(bind_width_bucket, F::WidthBucket, "width_bucket", 4, true, StrictRight, Bound, &[]),
        scalar(bind_signum, F::Signum, "signum", 1, true, Always, Never, &[]),
        scalar(bind_trig_recip, F::Sec, "sec", 1, true, Always, Never, &[]),
        scalar(bind_trig_recip, F::Csc, "csc", 1, true, Always, Never, &[]),
        scalar(bind_trig_recip, F::Cot, "cot", 1, true, Always, Never, &[]),
        scalar(bind_mask, F::Mask, "mask", 1, true, Always, Never, &[]),
        scalar(bind_unhex, F::Unhex, "unhex", 1, true, Always, Never, &[]),
        scalar(bind_hex, F::Hex, "hex", 1, true, Always, Never, &[]),
        scalar(bind_pad, F::LPad, "lpad", 2, true, StrictRight, Never, &[]),
        scalar(bind_pad, F::RPad, "rpad", 2, true, StrictRight, Never, &[]),
        scalar(
            bind_like,
            F::Like,
            "like",
            2,
            true,
            StrictRight,
            Bound,
            &[
                ("INVALID_FORMAT.ESC_AT_THE_END", Ex::PlainAnalysis),
                ("INVALID_FORMAT.ESC_IN_THE_MIDDLE", Ex::PlainAnalysis),
            ],
        ),
        scalar(
            bind_ilike,
            F::ILike,
            "ilike",
            2,
            true,
            StrictRight,
            Bound,
            &[
                ("INVALID_FORMAT.ESC_AT_THE_END", Ex::PlainAnalysis),
                ("INVALID_FORMAT.ESC_IN_THE_MIDDLE", Ex::PlainAnalysis),
            ],
        ),
        scalar(
            bind_split_part,
            F::SplitPart,
            "split_part",
            3,
            true,
            StrictRight,
            Bound,
            &[("INVALID_INDEX_OF_ZERO", Ex::Runtime)],
        ),
        scalar(bind_left_right, F::Left, "left", 2, true, StrictRight, Never, &[]),
        scalar(bind_left_right, F::Right, "right", 2, true, StrictRight, Never, &[]),
        scalar(bind_replace, F::Replace, "replace", 2, true, StrictRight, Never, &[]),
        scalar(
            bind_concat,
            F::Concat,
            "concat",
            0,
            false,
            StrictRight,
            Bound,
            &[("COLLECTION_SIZE_LIMIT_EXCEEDED.FUNCTION", Ex::Runtime)],
        ),
        scalar(bind_trim, F::Trim, "trim", 1, true, StrictRight, Never, &[]),
        scalar(bind_trim, F::BTrim, "btrim", 1, true, StrictRight, Never, &[]),
        scalar(bind_trim, F::LTrim, "ltrim", 1, true, StrictRight, Never, &[]),
        scalar(bind_trim, F::RTrim, "rtrim", 1, true, StrictRight, Never, &[]),
        scalar(bind_str_len, F::BitLength, "bit_length", 1, true, Always, Never, &[]),
        scalar(bind_str_len, F::OctetLength, "octet_length", 1, true, Always, Never, &[]),
        scalar(bind_str_len, F::CharLength, "char_length", 1, true, Always, Never, &[]),
        scalar(bind_date_from_unix_date, F::DateFromUnixDate, "date_from_unix_date", 1, true, Always, Never, &[]),
        scalar(bind_unix_date, F::UnixDate, "unix_date", 1, true, Always, Never, &[]),
        scalar(bind_weekday, F::Weekday, "weekday", 1, true, Always, Never, &[]),
        scalar(bind_now, F::LocalTimestamp, "localtimestamp", 0, false, Always, Never, &[]),
        scalar(
            bind_make_timestamp,
            F::MakeTimestamp,
            "make_timestamp",
            1,
            true,
            StrictRight,
            Bound,
            &[
                ("DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION", Ex::DateTime),
                ("INVALID_FRACTION_OF_SECOND", Ex::DateTime),
                ("INVALID_TIMEZONE", Ex::DateTime),
            ],
        ),
        scalar(
            bind_make_timestamp,
            F::TryMakeTimestamp,
            "try_make_timestamp",
            1,
            true,
            StrictRight,
            Bound,
            &[("INVALID_TIMEZONE", Ex::DateTime)],
        ),
        scalar(
            bind_make_ym_interval,
            F::MakeYmInterval,
            "make_ym_interval",
            0,
            true,
            StrictRight,
            Bound,
            &[("INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION", Ex::Arithmetic)],
        ),
        scalar(
            bind_make_dt_interval,
            F::MakeDtInterval,
            "make_dt_interval",
            0,
            true,
            StrictRight,
            Bound,
            &[("INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION", Ex::Arithmetic)],
        ),
        scalar(
            bind_make_interval,
            F::MakeInterval,
            "make_interval",
            0,
            true,
            StrictRight,
            Bound,
            &[("ARITHMETIC_OVERFLOW", Ex::Arithmetic)],
        ),
        scalar(
            bind_timestamp_add,
            F::TimestampAdd,
            "timestampadd",
            3,
            true,
            StrictRight,
            Bound,
            &[("DATETIME_OVERFLOW", Ex::Arithmetic)],
        ),
        scalar(bind_timestamp_diff, F::TimestampDiff, "timestampdiff", 3, true, StrictRight, Bound, &[]),
        scalar(
            bind_to_timestamp,
            F::ToTimestamp,
            "to_timestamp",
            1,
            true,
            Always,
            Bound,
            &[("CANNOT_PARSE_TIMESTAMP", Ex::DateTime)],
        ),
        scalar(bind_to_timestamp, F::TryToTimestamp, "try_to_timestamp", 1, true, Always, Bound, &[]),
        scalar(
            bind_unix_timestamp,
            F::UnixTimestamp,
            "unix_timestamp",
            0,
            false,
            Always,
            Bound,
            &[("CANNOT_PARSE_TIMESTAMP", Ex::DateTime)],
        ),
        scalar(
            bind_unix_timestamp,
            F::ToUnixTimestamp,
            "to_unix_timestamp",
            1,
            true,
            Always,
            Bound,
            &[("CANNOT_PARSE_TIMESTAMP", Ex::DateTime)],
        ),
        scalar(
            bind_date_format,
            F::DateFormat,
            "date_format",
            2,
            true,
            StrictRight,
            Bound,
            &[
                ("INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION", Ex::SparkUpgrade),
                ("INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_WEEK_BASED_PATTERN", Ex::SparkIllegalArgument),
                ("INVALID_DATETIME_PATTERN.LENGTH", Ex::SparkIllegalArgument),
                ("INVALID_DATETIME_PATTERN.ILLEGAL_CHARACTER", Ex::SparkIllegalArgument),
                ("INVALID_DATETIME_PATTERN.WITH_SUGGESTION", Ex::Runtime),
            ],
        ),
        scalar(
            bind_regexp_extract,
            F::RegexpExtract,
            "regexp_extract",
            2,
            true,
            StrictRight,
            Bound,
            &[
                ("INVALID_PARAMETER_VALUE.PATTERN", Ex::Runtime),
                ("INVALID_PARAMETER_VALUE.REGEX_GROUP_INDEX", Ex::Runtime),
            ],
        ),
        scalar(
            bind_regexp_replace,
            F::RegexpReplace,
            "regexp_replace",
            3,
            true,
            StrictRight,
            Bound,
            &[
                ("INVALID_PARAMETER_VALUE.PATTERN", Ex::Runtime),
                ("INVALID_REGEXP_REPLACE", Ex::Runtime),
                ("DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE", Ex::Analysis),
            ],
        ),
        scalar(
            bind_regexp_like,
            F::RegexpLike,
            "regexp_like",
            2,
            true,
            StrictRight,
            Bound,
            &[("INVALID_PARAMETER_VALUE.PATTERN", Ex::Runtime)],
        ),
        scalar(
            bind_regexp_count,
            F::RegexpCount,
            "regexp_count",
            2,
            true,
            StrictRight,
            Bound,
            &[("INVALID_PARAMETER_VALUE.PATTERN", Ex::Runtime)],
        ),
        scalar(
            bind_regexp_substr,
            F::RegexpSubstr,
            "regexp_substr",
            2,
            true,
            StrictRight,
            Bound,
            &[("INVALID_PARAMETER_VALUE.PATTERN", Ex::Runtime)],
        ),
        scalar(
            bind_regexp_instr,
            F::RegexpInstr,
            "regexp_instr",
            2,
            true,
            StrictRight,
            Bound,
            &[
                ("INVALID_PARAMETER_VALUE.PATTERN", Ex::Runtime),
                ("INVALID_PARAMETER_VALUE.REGEX_GROUP_INDEX", Ex::Runtime),
            ],
        ),
        scalar(
            bind_split,
            F::Split,
            "split",
            2,
            true,
            StrictRight,
            Bound,
            &[("INVALID_PARAMETER_VALUE.PATTERN", Ex::Runtime)],
        ),
        scalar(
            bind_regexp_extract_all,
            F::RegexpExtractAll,
            "regexp_extract_all",
            2,
            true,
            StrictRight,
            Bound,
            &[
                ("INVALID_PARAMETER_VALUE.PATTERN", Ex::Runtime),
                ("INVALID_PARAMETER_VALUE.REGEX_GROUP_INDEX", Ex::Runtime),
            ],
        ),
        scalar(
            bind_to_binary,
            F::ToBinary,
            "to_binary",
            1,
            true,
            StrictRight,
            Bound,
            &[("CONVERSION_INVALID_INPUT", Ex::SparkIllegalArgument)],
        ),
        scalar(bind_to_binary, F::TryToBinary, "try_to_binary", 1, false, Always, Never, &[]),
        scalar(bind_to_char_num, F::ToCharNum, "to_char", 1, true, StrictRight, Never, &[]),
        scalar(
            bind_vector_norm,
            F::VectorNorm,
            "vector_norm",
            1,
            true,
            StrictRight,
            Bound,
            &[("INVALID_VECTOR_NORM_DEGREE", Ex::Runtime)],
        ),
        scalar(
            bind_vector_norm,
            F::VectorNormalize,
            "vector_normalize",
            1,
            true,
            StrictRight,
            Bound,
            &[("INVALID_VECTOR_NORM_DEGREE", Ex::Runtime)],
        ),
        scalar(
            bind_vector_binary,
            F::VectorCosineSimilarity,
            "vector_cosine_similarity",
            2,
            true,
            StrictRight,
            Bound,
            &[("VECTOR_DIMENSION_MISMATCH", Ex::Runtime)],
        ),
        scalar(
            bind_vector_binary,
            F::VectorInnerProduct,
            "vector_inner_product",
            2,
            true,
            StrictRight,
            Bound,
            &[("VECTOR_DIMENSION_MISMATCH", Ex::Runtime)],
        ),
        scalar(
            bind_vector_binary,
            F::VectorL2Distance,
            "vector_l2_distance",
            2,
            true,
            StrictRight,
            Bound,
            &[("VECTOR_DIMENSION_MISMATCH", Ex::Runtime)],
        ),
        scalar(
            bind_json_array_length,
            F::JsonArrayLength,
            "json_array_length",
            1,
            true,
            Always,
            Never,
            &[],
        ),
        scalar(
            bind_json_object_keys,
            F::JsonObjectKeys,
            "json_object_keys",
            1,
            true,
            Always,
            Never,
            &[],
        ),
        scalar(
            bind_to_json,
            F::ToJson,
            "to_json",
            1,
            true,
            Always,
            Bound,
            &[
                ("INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION", Ex::SparkUpgrade),
                ("INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_WEEK_BASED_PATTERN", Ex::SparkIllegalArgument),
                ("INVALID_DATETIME_PATTERN.LENGTH", Ex::SparkIllegalArgument),
                ("INVALID_DATETIME_PATTERN.ILLEGAL_CHARACTER", Ex::SparkIllegalArgument),
                ("INVALID_DATETIME_PATTERN.WITH_SUGGESTION", Ex::Runtime),
                ("INVALID_TIMEZONE", Ex::DateTime),
            ],
        ),
        scalar(
            bind_from_json,
            F::FromJson,
            "from_json",
            1,
            true,
            Always,
            Bound,
            &[
                ("INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION", Ex::SparkUpgrade),
                ("INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_WEEK_BASED_PATTERN", Ex::SparkIllegalArgument),
                ("INVALID_DATETIME_PATTERN.LENGTH", Ex::SparkIllegalArgument),
                ("INVALID_DATETIME_PATTERN.ILLEGAL_CHARACTER", Ex::SparkIllegalArgument),
                ("INVALID_DATETIME_PATTERN.WITH_SUGGESTION", Ex::Runtime),
                ("INVALID_TIMEZONE", Ex::DateTime),
                ("PARSE_MODE_UNSUPPORTED", Ex::PlainAnalysis),
                ("INVALID_CORRUPT_RECORD_TYPE", Ex::PlainAnalysis),
            ],
        ),
        scalar(
            bind_schema_of_json,
            F::SchemaOfJson,
            "schema_of_json",
            1,
            true,
            Always,
            Bound,
            &[("NEGATIVE_SCALE_DISALLOWED", Ex::PlainAnalysis)],
        ),
        scalar(bind_ascii, F::Ascii, "ascii", 1, true, Always, Never, &[]),
        scalar(
            bind_parse_url,
            F::ParseUrl,
            "parse_url",
            2,
            true,
            StrictRight,
            Bound,
            &[("INVALID_URL", Ex::SparkIllegalArgument)],
        ),
        scalar(bind_url_encode, F::UrlEncode, "url_encode", 1, true, Always, Never, &[]),
        scalar(
            bind_url_decode,
            F::UrlDecode,
            "url_decode",
            1,
            true,
            Always,
            Bound,
            &[("CANNOT_DECODE_URL", Ex::SparkIllegalArgument)],
        ),
        scalar(bind_url_decode, F::TryUrlDecode, "try_url_decode", 1, true, Always, Never, &[]),
        scalar(
            bind_encode,
            F::Encode,
            "encode",
            2,
            true,
            StrictRight,
            Bound,
            &[
                ("INVALID_PARAMETER_VALUE.CHARSET", Ex::SparkIllegalArgument),
                ("MALFORMED_CHARACTER_CODING", Ex::Runtime),
            ],
        ),
        scalar(bind_locate, F::Locate, "locate", 2, false, LocatePosFirst, Never, &[]),
        scalar(bind_case_convert, F::Lower, "lower", 1, true, Always, Never, &[]),
        scalar(bind_case_convert, F::Upper, "upper", 1, true, Always, Never, &[]),
        scalar(bind_uuid, F::Uuid, "uuid", 0, false, Always, Never, &[]),
        scalar(bind_randn, F::Randn, "randn", 0, false, Always, Never, &[]),
        scalar(bind_uniform, F::Uniform, "uniform", 2, false, Always, Never, &[]),
        scalar(bind_randstr, F::RandStr, "randstr", 1, false, Always, Never, &[]),
        scalar(bind_bitwise_bin, F::BitwiseAnd, "&", 2, true, StrictRight, Never, &[]),
        scalar(bind_bitwise_bin, F::BitwiseOr, "|", 2, true, StrictRight, Never, &[]),
        scalar(bind_bitwise_bin, F::BitwiseXor, "^", 2, true, StrictRight, Never, &[]),
        scalar(bind_bitwise_not, F::BitwiseNot, "~", 1, true, Always, Never, &[]),
        operator("first", FuncKind::Aggregate(AggregateKind::FirstLast)),
        operator("last", FuncKind::Aggregate(AggregateKind::FirstLast)),
        operator("first_value", FuncKind::Aggregate(AggregateKind::FirstLast)),
        operator("last_value", FuncKind::Aggregate(AggregateKind::FirstLast)),
        operator("any_value", FuncKind::Aggregate(AggregateKind::FirstLast)),
        operator("sum", FuncKind::Aggregate(AggregateKind::Ordinary)),
        operator("try_sum", FuncKind::Aggregate(AggregateKind::Ordinary)),
        operator("count", FuncKind::Aggregate(AggregateKind::Ordinary)),
        operator("avg", FuncKind::Aggregate(AggregateKind::Ordinary)),
        operator("try_avg", FuncKind::Aggregate(AggregateKind::Ordinary)),
        operator("mean", FuncKind::Aggregate(AggregateKind::Ordinary)),
        operator("min", FuncKind::Aggregate(AggregateKind::Ordinary)),
        operator("max", FuncKind::Aggregate(AggregateKind::Ordinary)),
        operator("stddev", FuncKind::Aggregate(AggregateKind::Statistic)),
        operator("var_pop", FuncKind::Aggregate(AggregateKind::Statistic)),
        operator("variance", FuncKind::Aggregate(AggregateKind::Statistic)),
        operator("median", FuncKind::Aggregate(AggregateKind::Statistic)),
        operator("max_by", FuncKind::Aggregate(AggregateKind::Statistic)),
        operator("corr", FuncKind::Aggregate(AggregateKind::Statistic)),
        operator("rank", FuncKind::Window),
        operator("dense_rank", FuncKind::Window),
        operator("row_number", FuncKind::Window),
        operator("lag", FuncKind::Window),
        operator("lead", FuncKind::Window),
        operator("percent_rank", FuncKind::Window),
        operator("cume_dist", FuncKind::Window),
        operator("ntile", FuncKind::Window),
        operator("explode", FuncKind::Generator),
        operator("posexplode", FuncKind::Generator),
        operator("inline", FuncKind::Generator),
        operator("explode_outer", FuncKind::Generator),
        operator("posexplode_outer", FuncKind::Generator),
        operator("inline_outer", FuncKind::Generator),
        operator("stack", FuncKind::Generator),
    ]
};

impl Func {
    pub fn comparison(self) -> bool {
        matches!(self, Self::Eq | Self::Ne | Self::Lt | Self::Le | Self::Gt | Self::Ge | Self::NullSafe)
    }
    pub fn definition(self) -> FuncDef {
        *TABLE.iter().find(|d| d.id == self).expect("registered scalar")
    }
    pub fn bind(self, args: Vec<Expr>, ctx: &Ctx) -> Result<Expr> {
        self.definition().bind(args, ctx)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Test {
    NotNull,
    Null,
    NonZero,
    True,
    NotTrue,
    NotFalse,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArgEval {
    pub arg: usize,
    pub uses: usize,
    pub when: Vec<(usize, Test)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EvalContract {
    pub args: Vec<ArgEval>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Params {
    pub eval_mode: Option<Mode>,
    pub target: Option<T>,
    pub seed: Option<i64>,
    pub literals: Vec<(usize, Literal)>,
    pub options: Vec<(String, String)>,
}

impl Params {
    pub fn target(t: T) -> Self {
        Self { target: Some(t), ..Self::default() }
    }
    pub fn mode(&self, ctx: &Ctx) -> Mode {
        self.eval_mode.unwrap_or(ctx.mode)
    }
}

/// How Spark's analyzer sees a call that Goose has already expanded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SparkFold {
    /// Foldable whenever its children are.
    Plain,
    /// Not foldable during analysis (a `RuntimeReplaceable` node, or an expression that never
    /// overrides `foldable`), although the optimizer folds it later.
    Deferred,
    /// `Deferred`, and its replacement is a `With` expression that Spark cannot evaluate
    /// before optimization.
    DeferredWith,
}

// Equality is derived, `spark_fold` included: two calls that Spark's canonicalization would
// merge (`nvl(a, b)` and `coalesce(a, b)`) compare unequal here, which only makes consumers
// of `Bound` equality more conservative. GROUP BY matching compares the syntax tree instead.
#[derive(Clone, Debug, PartialEq)]
pub struct Bound {
    pub null_intolerant: bool,
    pub foldable: bool,
    pub context_independent_foldable: bool,
    /// See `Expr::spark_foldable`.
    pub spark_fold: SparkFold,
    pub positional: bool,
    pub occurrence_id: Option<OccurrenceId>,
    pub state: StateKind,
    pub fallible: bool,
    // Spark wraps this call in `TryEval`, which also catches errors raised while
    // evaluating its arguments, including any producer projection the optimizer
    // collapses into them. Placement fails closed on such producers.
    pub try_eval: bool,
    pub def: FuncDef,
    pub params: Params,
    pub ctx: Ctx,
    pub contract: EvalContract,
    pub inputs: Vec<T>,
    pub ret: T,
    pub body: Tpl,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Tpl {
    Arg(usize),
    Lit(Literal),
    Op(&'static str, Box<Tpl>, Box<Tpl>),
    Fn(&'static str, Vec<Tpl>),
    Neg(Box<Tpl>),
    Post(Box<Tpl>, &'static str),
    Cast(Box<Tpl>, T, bool),
    Case(Box<Tpl>, Box<Tpl>, Box<Tpl>),
    Raise(SparkErrorSite, Vec<Tpl>),
}

impl Tpl {
    pub fn has_raise(&self) -> bool {
        self.any(|t| matches!(t, Self::Raise(..)))
    }

    pub fn any(&self, check: fn(&Self) -> bool) -> bool {
        check(self)
            || match self {
                Op(_, a, b) => a.any(check) || b.any(check),
                Fn(_, a) | Raise(_, a) => a.iter().any(|x| x.any(check)),
                Case(c, a, b) => c.any(check) || a.any(check) || b.any(check),
                Neg(x) | Cast(x, ..) | Post(x, _) => x.any(check),
                Lit(_) | Arg(_) => false,
            }
    }

    fn op(self, op: &'static str, b: Self) -> Self {
        Op(op, Box::new(self), Box::new(b))
    }
    fn post(self, test: &'static str) -> Self {
        Post(Box::new(self), test)
    }
    fn cast(self, t: &T) -> Self {
        Cast(Box::new(self), t.clone(), false)
    }
    fn branch(self, a: Self, b: Self) -> Self {
        Case(Box::new(self), Box::new(a), Box::new(b))
    }
    fn uses(&self, counts: &mut [usize], def: FuncDef) -> Result<()> {
        match self {
            Arg(i) => *counts.get_mut(*i).ok_or_else(|| Status::internal("template argument index"))? += 1,
            Op(_, a, b) => {
                a.uses(counts, def)?;
                b.uses(counts, def)?;
            }
            Raise(site, values)
                if site.param_names.len() != values.len()
                    || *site != SparkErrorSite::new(site.condition, site.exception_kind)
                    || if site.condition.starts_with("U-") {
                        !def.rejections.contains(&site.condition) || site.exception_kind != Ex::Internal
                    } else {
                        !def.errors.contains(&(site.condition, site.exception_kind))
                    } =>
            {
                return Err(Status::internal("undeclared Raise"));
            }
            Fn(_, a) | Raise(_, a) => {
                for e in a {
                    e.uses(counts, def)?;
                }
            }
            Case(c, a, b) => {
                c.uses(counts, def)?;
                a.uses(counts, def)?;
                b.uses(counts, def)?;
            }
            Neg(x) | Cast(x, ..) | Post(x, _) => x.uses(counts, def)?,
            Lit(_) => {}
        }
        Ok(())
    }
}

impl Bound {
    pub fn rebind(&self, args: Vec<Expr>) -> Result<Expr> {
        let _rebinding = Rebinding::enter();
        let mut x = self.def.bind_with(args, self.params.clone(), &self.ctx)?;
        if let Kind::Call(b, _) = &mut x.kind {
            Arc::make_mut(b).occurrence_id = self.occurrence_id;
        }
        if self.try_eval {
            mark_try_eval(&mut x)?;
        }
        Ok(x)
    }

    pub fn verify(&self, args: &[Expr], ret: &T, nullable: bool) -> Result<()> {
        let _rebinding = Rebinding::enter();
        let registered = self.def.id.definition();
        if self.def != registered || self.def.kind != FuncKind::Scalar || self.ctx.mode == Mode::Try {
            return Err(Status::internal("unregistered evaluation contract"));
        }
        let mut counts = vec![0; args.len()];
        self.body.uses(&mut counts, self.def)?;
        if self.ret != *ret || !self.inputs.iter().eq(args.iter().map(|e| &e.ty)) {
            return Err(Status::internal("physical signature mismatch"));
        }
        if self.occurrence_id.is_some() != (self.positional || self.state == StateKind::OrderedStream)
            || self.foldable != (self.def.can_fold && args.iter().all(Expr::foldable))
            || self.context_independent_foldable != context_free(self.def, args)
        {
            return Err(Status::internal("invalid occurrence or foldability"));
        }
        // Reconstruct the signature from its registered binder, independently
        // of the stored template. Stand-ins keep verification linear.
        let inputs = args
            .iter()
            .map(|a| {
                if a.atom() {
                    a.clone()
                } else {
                    Expr { kind: Kind::Ref(0), ty: a.ty.clone(), nullable: a.nullable }
                }
            })
            .collect();
        let expected = registered.bind_checked(inputs, self.params.clone(), &self.ctx)?;
        let Kind::Call(canonical, _) = expected.kind else {
            return Err(Status::internal("noncanonical call"));
        };
        // `TryEval` is nullable whatever call it wraps (see `mark_try_eval`).
        if nullable != (expected.nullable || self.try_eval)
            || self.body != canonical.body
            || self.contract != canonical.contract
            || self.ret != canonical.ret
            || self.inputs != canonical.inputs
            || self.fallible != canonical.fallible
            || self.null_intolerant != canonical.null_intolerant
            || self.positional != canonical.positional
            || self.state != canonical.state
        {
            return Err(Status::internal("template or evaluation contract mismatch"));
        }
        let mut seen = vec![false; args.len()];
        for a in &self.contract.args {
            if a.arg >= args.len()
                || seen[a.arg]
                || counts[a.arg] == 0
                || counts[a.arg] != a.uses
                || a.when.iter().any(|(i, _)| !seen.get(*i).copied().unwrap_or(false))
            {
                return Err(Status::internal("invalid evaluation contract"));
            }
            seen[a.arg] = true;
        }
        if seen.contains(&false) {
            return Err(Status::internal("incomplete evaluation contract"));
        }
        Ok(())
    }
}

fn int(n: i32) -> Tpl {
    Lit(Literal::Int(n))
}
fn raise(condition: &'static str, kind: Ex, args: Vec<Tpl>) -> Tpl {
    Raise(SparkErrorSite::new(condition, kind), args)
}
fn rejection(id: &'static str) -> Tpl {
    raise(id, Ex::Internal, vec![])
}
fn overflow(suggested: &str) -> Tpl {
    overflow_message("overflow", suggested)
}
fn overflow_message(message: &str, suggested: &str) -> Tpl {
    let alternative = if suggested.is_empty() {
        String::new()
    } else {
        format!(" Use '{suggested}' to tolerate overflow and return NULL instead.")
    };
    raise("ARITHMETIC_OVERFLOW", Ex::Arithmetic, vec![text(message), text(&alternative), text(ANSI)])
}
fn checked(x: Tpl, t: &T, failure: Tpl) -> Tpl {
    let narrowed = Cast(Box::new(x), t.clone(), true);
    narrowed.clone().post("IS NULL").branch(failure, narrowed)
}
fn context_free(def: FuncDef, args: &[Expr]) -> bool {
    def.can_fold
        && !matches!(def.id, Func::Cast | Func::ToDate | Func::Size)
        && args.iter().all(|a| match &a.kind {
            Kind::Lit(_) => true,
            Kind::Call(b, _) => b.context_independent_foldable,
            _ => false,
        })
}

impl FuncDef {
    fn finish(
        self,
        args: Vec<Expr>,
        params: Params,
        ty: T,
        nullable: bool,
        ctx: &Ctx,
        body: Tpl,
        checked_cast: bool,
    ) -> Result<Expr> {
        check_complex_temporal(self, &args, &params.literals, Some(&ty))?;
        check_calendar_interval(self, &args, &params.literals, Some(&ty))?;
        let mut counts = vec![0; args.len()];
        body.uses(&mut counts, self)?;
        let mut eval: Vec<_> =
            counts.into_iter().enumerate().map(|(arg, uses)| ArgEval { arg, uses, when: vec![] }).collect();
        let mode = params.mode(ctx);
        let effective_policy = if self.id == Func::Div
            && matches!(
                args.first().map(|a| &a.ty),
                Some(T::YearMonthInterval(..) | T::DayTimeInterval(..))
            )
        {
            Policy::StrictRight
        } else {
            self.policy
        };
        match effective_policy {
            Policy::DivisorFirst => {
                let test = if mode == Mode::Ansi { Test::NotNull } else { Test::NonZero };
                eval[0].when = vec![(1, test)];
                eval.swap(0, 1);
            }
            Policy::LocatePosFirst => {
                // Spark StringLocate evaluates pos (arg 2) first, then substr (arg 0), then str (arg 1).
                // When pos IS NULL, StringLocate returns 0 without evaluating substr or str.
                if args[2].nullable {
                    eval[0].when.push((2, Test::NotNull));
                    eval[1].when.push((2, Test::NotNull));
                }
                if args[0].nullable {
                    eval[1].when.push((0, Test::NotNull));
                }
                let pos = eval.remove(2);
                eval.insert(0, pos);
            }
            Policy::Branches => {
                let mut prior = vec![];
                for (i, slot) in eval.iter_mut().enumerate() {
                    slot.when.clone_from(&prior);
                    if i % 2 == 1 {
                        slot.when.push((i - 1, Test::True));
                        prior.push((i - 1, Test::NotTrue));
                    }
                }
            }
            Policy::Coalesce => {
                for (i, slot) in eval.iter_mut().enumerate() {
                    slot.when = (0..i).map(|j| (j, Test::Null)).collect();
                }
            }
            Policy::RightIf(test) => eval[1].when = vec![(0, test)],
            // Stop at the first NULL, regardless of arity.
            Policy::StrictRight => {
                for k in 1..eval.len() {
                    eval[k].when = (0..k).filter(|&j| args[j].nullable).map(|j| (j, Test::NotNull)).collect();
                }
            }
            Policy::Always => {}
        }
        let fallible = match self.failure {
            Fallibility::Never => false,
            Fallibility::AnsiIntegral => {
                let interval_fallible = match self.id {
                    Func::Negative | Func::Abs
                        if matches!(ty, T::YearMonthInterval(..) | T::DayTimeInterval(..)) =>
                    {
                        checked_cast
                    }
                    Func::Mul if matches!(ty, T::YearMonthInterval(..) | T::DayTimeInterval(..)) => {
                        mode != Mode::Try && checked_cast
                    }
                    // Interval and datetime binders pass their exact fallibility: TRY is
                    // infallible except for an IANA-zone horizon refusal.
                    Func::Add | Func::Sub
                        if matches!(
                            ty,
                            T::YearMonthInterval(..)
                                | T::DayTimeInterval(..)
                                | T::Date
                                | T::Timestamp
                                | T::TimestampNtz
                                | T::Time(..)
                        ) =>
                    {
                        checked_cast
                    }
                    _ => false,
                };
                interval_fallible
                    || (mode == Mode::Ansi
                        && (is_integral(&ty)
                            || (matches!(self.id, Func::Add | Func::Sub | Func::Mul)
                                && matches!(ty, T::Decimal(38, _))
                                && !(self.id == Func::Mul
                                    && args.len() == 2
                                    && matches!(ty, T::Decimal(38, s) if proven_decimal_mul(&args[0], &args[1], 38, s))))))
            }
            Fallibility::AnsiDivision => {
                let interval_div = (self.id == Func::Div
                    && matches!(ty, T::YearMonthInterval(..) | T::DayTimeInterval(..))
                    && mode != Mode::Try)
                    || (self.id == Func::Quotient
                        && args.first().is_some_and(|a| {
                            matches!(a.ty, T::YearMonthInterval(..) | T::DayTimeInterval(..))
                        }));
                // Spark Decimal.% (`Decimal.scala:557-565`) uses `BigDecimal.remainder(MathContext(39))`,
                // which throws `ArithmeticException: Division impossible` in ANSI, legacy, and TRY modes
                // whenever `p1 - s1 + s2 >= 40` allows a >= 40-digit quotient (`>= 10^39`) after stripping trailing zeros.
                let wide_decimal_mod = self.id == Func::Rem
                    && args.len() == 2
                    && matches!(
                        (&args[0].ty, &args[1].ty),
                        (T::Decimal(p1, s1), T::Decimal(_, s2))
                            if i32::from(*p1) - i32::from(*s1) + i32::from(*s2) >= 40
                    );
                interval_div
                    || wide_decimal_mod
                    || (mode == Mode::Ansi
                        && (!proven_divisor(self.id, &args[1])
                            || matches!(self.id, Func::Div | Func::Pmod) && matches!(ty, T::Decimal(..))))
            }
            Fallibility::Conversion => checked_cast || (args[0].ty == T::String && is_fractional(&ty)),
            Fallibility::Bound => checked_cast,
        };
        let bound = Bound {
            null_intolerant: self.null_intolerant,
            foldable: self.can_fold && args.iter().all(Expr::foldable),
            context_independent_foldable: context_free(self, &args),
            spark_fold: SparkFold::Plain,
            positional: self.positional || params.seed.is_some(),
            state: self.state,
            occurrence_id: None,
            def: self,
            params,
            ctx: ctx.clone(),
            fallible,
            try_eval: false,
            inputs: args.iter().map(|a| a.ty.clone()).collect(),
            ret: ty.clone(),
            contract: EvalContract { args: eval },
            body,
        };
        Ok(Expr { kind: Kind::Call(Arc::new(bound), args), ty, nullable })
    }
}

/// The one gate for ARRAY, STRUCT and MAP values that hold TIME or an ANSI interval. A call
/// that takes or returns such a value is refused unless it is listed here, and the list names
/// only what was checked against Spark 4.3.0: the constructors, the element, key and field
/// accessors, the NULL tests, the conditionals (whose branches widen through `bind_cast`),
/// comparison, the two sorts, and `to_json` and `from_json`. Anything else, including a
/// function added later, fails closed.
///
/// `bind_checked` applies it to the arguments as they were written, constants included, so a
/// binder that folds to a typed NULL before looking at its inputs cannot slip past, and
/// `finish` applies it again to the result type.
#[inline(never)]
fn check_complex_temporal(
    d: FuncDef,
    args: &[Expr],
    literals: &[(usize, Literal)],
    ret: Option<&T>,
) -> Result<()> {
    let nested = |t: &T| types::is_complex(t) && types::contains_temporal_foundation(t);
    // Only a typed NULL can carry a complex type as a literal.
    if !ret.is_some_and(nested)
        && !args.iter().any(|a| nested(&a.ty))
        && !literals.iter().any(|(_, l)| matches!(l, Literal::Null(t) if nested(t)))
    {
        return Ok(());
    }
    if matches!(
        d.id,
        Func::Array
            | Func::Struct
            | Func::Map
            | Func::Subscript
            | Func::Get
            | Func::ElementAt
            | Func::StructExtract
            | Func::ArrayStructExtract
            | Func::IsNull
            | Func::IsNotNull
            | Func::Coalesce
            | Func::If
            | Func::CaseWhen
            | Func::Eq
            | Func::Ne
            | Func::Lt
            | Func::Le
            | Func::Gt
            | Func::Ge
            | Func::NullSafe
            | Func::SortArray
            | Func::MapSort
            // `bind_cast` admits only the proven complex casts before it gets here.
            | Func::Cast
            // The JSON kernels write and read all three types; their own binders and
            // kernels refuse the options and values that are not modeled.
            | Func::ToJson
            | Func::FromJson
    ) {
        return Ok(());
    }
    Err(unsupported("type", format!("interval/time inside complex types in {}", d.name)))
}

// Refuses every scalar call that reads or returns Spark's `CalendarIntervalType` unless this
// list proves it. The value is a 16-byte binary carrier, so an unlisted function would treat
// it as plain BINARY. Inside a complex type nothing is proven at all.
fn check_calendar_interval(
    d: FuncDef,
    args: &[Expr],
    literals: &[(usize, Literal)],
    ret: Option<&T>,
) -> Result<()> {
    let types_seen = || {
        ret.into_iter().chain(args.iter().map(|a| &a.ty)).chain(literals.iter().filter_map(
            |(_, l)| match l {
                Literal::Null(t) => Some(t),
                _ => None,
            },
        ))
    };
    if !types_seen().any(types::contains_calendar_interval) {
        return Ok(());
    }
    if types_seen().any(|t| types::is_complex(t) && types::contains_calendar_interval(t)) {
        return Err(unsupported("type", format!("INTERVAL inside complex types in {}", d.name)));
    }
    if matches!(
        d.id,
        // `bind_cast` admits only the STRING pairs and the identity.
        Func::Cast
            | Func::MakeInterval
            | Func::IsNull
            | Func::IsNotNull
            | Func::Coalesce
            | Func::If
            | Func::CaseWhen
    ) {
        return Ok(());
    }
    Err(unsupported("type", format!("INTERVAL in {}", d.name)))
}

fn proven_divisor(id: Func, rhs: &Expr) -> bool {
    matches!(id, Func::Div | Func::Rem | Func::Pmod)
        && match rhs.kind {
            Kind::Lit(Literal::Double(v)) => v != 0.0,
            Kind::Lit(Literal::Int(v)) => v != 0,
            Kind::Lit(Literal::Long(v)) => v != 0,
            _ => false,
        }
}

/// Proves that multiplying a `Decimal(p1, s1)` expression by a constant `Decimal` literal
/// cannot overflow `Decimal(p_out, s_out)` (even after HALF_UP rounding).
fn proven_decimal_mul(lhs: &Expr, rhs: &Expr, p_out: u8, s_out: i8) -> bool {
    if s_out < 0 || s_out > p_out as i8 {
        return false;
    }
    let out_int_digits = i32::from(p_out) - i32::from(s_out);
    for (var, lit) in [(lhs, rhs), (rhs, lhs)] {
        let T::Decimal(p1, s1) = var.ty else { continue };
        if s1 < 0 || s1 > p1 as i8 {
            continue;
        }
        let Kind::Lit(Literal::Decimal { value, scale: s2, .. }) = lit.kind else { continue };
        if s2 < 0 {
            continue;
        }
        let mag = value.unsigned_abs();
        if mag == 0 {
            return true;
        }
        let mut e = 0i32;
        let mut pow10 = 1u128;
        let mut ok = true;
        while pow10 < mag {
            match pow10.checked_mul(10) {
                Some(next) => {
                    pow10 = next;
                    e += 1;
                }
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && (i32::from(p1) - i32::from(s1)) + (e - i32::from(s2)) < out_int_digits {
            return true;
        }
    }
    false
}

/// Returns `true` when `x` is a constant numeric literal whose exact value fits
/// strictly inside `Decimal(p, s)` without overflow or lossy rounding.
fn literal_fits_decimal(x: &Expr, p: u8, s: i8) -> bool {
    if !(1..=38).contains(&p) || s < 0 || s > p as i8 {
        return false;
    }
    let int_digits = (p as i8 - s) as u32;
    let int_limit = 10u128.pow(int_digits);
    match x.kind {
        Kind::Lit(Literal::Byte(v)) => i128::from(v).unsigned_abs() < int_limit,
        Kind::Lit(Literal::Short(v)) => i128::from(v).unsigned_abs() < int_limit,
        Kind::Lit(Literal::Int(v)) => i128::from(v).unsigned_abs() < int_limit,
        Kind::Lit(Literal::Long(v)) => i128::from(v).unsigned_abs() < int_limit,
        Kind::Lit(Literal::Decimal { value, scale, .. }) if scale >= 0 && scale <= s => {
            let shift = (s - scale) as u32;
            10u128
                .checked_pow(shift)
                .and_then(|mul| value.unsigned_abs().checked_mul(mul))
                .is_some_and(|v| v < 10u128.pow(p as u32))
        }
        _ => false,
    }
}

// Spark DecimalPrecisionTypeCoercion rewrites ordered comparisons before
// coercion and before the analyzer derives the output name.
pub fn decimal_threshold(op: &str, a: &[Expr]) -> Result<Option<(usize, i64)>> {
    if !matches!(op, ">" | "<" | ">=" | "<=") || a.len() != 2 {
        return Ok(None);
    }
    for i in 0..2 {
        if let Kind::Lit(Literal::Decimal { value, scale, .. }) = a[i].kind
            && scale >= 0
            && is_integral(&a[1 - i].ty)
        {
            let unit = 10i128.pow(scale as u32);
            let ceil = (i == 0) == matches!(op, ">" | "<=");
            let v = value.div_euclid(unit) + i128::from(ceil && value.rem_euclid(unit) != 0);
            return Ok(Some((
                i,
                i64::try_from(v)
                    .map_err(|_| unsupported("decimal-threshold", "comparison outside bigint range"))?,
            )));
        }
    }
    Ok(None)
}

fn promote_decimal(a: &mut [Expr], ctx: &Ctx) -> Result<()> {
    for i in 0..2 {
        if matches!(a[1 - i].ty, T::Decimal(..)) && is_integral(&a[i].ty) {
            let digits = match &a[i].kind {
                Kind::Lit(l) if !matches!(l, Literal::Null(_)) => {
                    crate::types::literal(l)?.name.trim_start_matches('-').len() as u8
                }
                _ => crate::types::integral_decimal(&a[i].ty).unwrap().0,
            };
            a[i] = cast(std::mem::replace(&mut a[i], Expr::null(T::Null)), &T::Decimal(digits, 0), ctx)?;
        }
    }
    Ok(())
}

fn sql_type(t: &T) -> String {
    format!("\"{}\"", types::spark_sql_type(t))
}
// Spark `Cast.sql`: a complex target type renders only the child.
fn cast_sql(x: &Expr, t: &T, mode: Mode) -> String {
    let child = arg_pretty_sql(Some(0), x);
    if matches!(t, T::Array(..) | T::Map(..) | T::Struct(_)) {
        return format!("\"{child}\"");
    }
    let op = if mode == Mode::Try { "TRY_CAST" } else { "CAST" };
    format!("\"{op}({child} AS {})\"", types::spark_sql_type(t))
}
fn decimal_error(v: Tpl, t: &T) -> Tpl {
    let T::Decimal(p, s) = t else { unreachable!() };
    raise(
        "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION",
        Ex::Arithmetic,
        vec![v, text(&p.to_string()), text(&s.to_string()), text(ANSI)],
    )
}

fn parse_number(t: &T, legacy: bool) -> Tpl {
    let pat = |s: &str| Lit(Literal::String(s.into()));
    let replace = |x, re: &str, to: &str| Fn("regexp_replace", vec![x, pat(re), pat(to)]);
    // UTF8String trims whitespace or ISO control bytes. Java floating parsers use String.trim.
    let ws = if is_integral(t) { r"[\x00-\x20\x7f]" } else { r"[\x00-\x20]" };
    let x = replace(replace(Arg(0), &format!("^{ws}+"), ""), &format!("{ws}+$"), "");
    let matches = |re| Fn("regexp_matches", vec![x.clone(), pat(re)]);
    let invalid = Lit(Literal::Null(T::String));
    if is_integral(t) {
        if legacy {
            let digits = matches("^[+-]?[0-9]+([.][0-9]*)?$");
            let dot = matches("^[+-]?[.][0-9]*$");
            return dot.branch(pat("0"), digits.branch(replace(x, "[.][0-9]*$", ""), invalid));
        }
        return matches("^[+-]?[0-9]+$").branch(x, invalid);
    }
    let decimal = matches("^[+-]?([0-9]+[.]?[0-9]*|[.][0-9]+)([eE][+-]?[0-9]+)?[dDfF]?$");
    let special = matches("^([+-]?NaN|(?i:nan|[+-]?inf(inity)?))$");
    let hex = matches("^[+-]?0[xX]");
    let valid = decimal.branch(replace(x.clone(), "[dDfF]$", ""), special.branch(x, invalid));
    hex.branch(rejection("U-hex-float").cast(&T::String), valid)
}

thread_local! {
    // Set while an optimizer or placement pass re-binds or verifies an analyzed call.
    static REBINDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

// Restores the previous `REBINDING` value on drop, so a panic cannot leave it set.
struct Rebinding(bool);

impl Rebinding {
    fn enter() -> Self {
        Self(REBINDING.replace(true))
    }
}

impl Drop for Rebinding {
    fn drop(&mut self) {
        REBINDING.set(self.0);
    }
}

// Whether Spark's analyzer may see `e` as foldable. Fails closed: only reading a non-VOID
// column, an outer reference or a subquery, or drawing a random value (`Nondeterministic`,
// whose `foldable` is final `false`) proves it is not; any other expression counts, so a
// function with an unknown `foldable` (e.g. `unix_timestamp('...')`) can never slip through.
// Any VOID subexpression counts as foldable whatever it reads (`raise_error(c)`,
// `IF(c > 0, NULL, NULL)`, a `VALUES (NULL)` column): Spark's `ImplicitTypeCoercion`
// (TypeCoercionHelper.scala:652-663) replaces it with a typed NULL literal under an
// `ExpectsInputTypes` parent such as AND (`NULL AND raise_error(c)` folds), so only a
// top-level `raise_error` is exempt, in `bind_cast_as_written`.
fn column_free(e: &Expr, with_ids: &mut Vec<Id>) -> bool {
    if e.ty == T::Null {
        return true;
    }
    match &e.kind {
        Kind::Lit(_) => true,
        Kind::Ref(id) => with_ids.contains(id),
        Kind::Call(b, args) => {
            b.def.stability != Stability::Volatile && args.iter().all(|a| column_free(a, with_ids))
        }
        Kind::With(id, value, body) => {
            with_ids.push(*id);
            let result = column_free(value, with_ids) && column_free(body, with_ids);
            with_ids.pop();
            result
        }
        Kind::OuterRef { .. }
        | Kind::Guard(..)
        | Kind::ScalarSubquery { .. }
        | Kind::Exists { .. }
        | Kind::InSubquery { .. } => false,
    }
}

fn raise_error_under_casts(e: &Expr) -> bool {
    match &e.kind {
        Kind::Call(b, args) if b.def.id == Func::Cast => raise_error_under_casts(&args[0]),
        Kind::Call(b, _) => b.def.id == Func::RaiseError,
        _ => false,
    }
}

fn bind_cast(x: Expr, t: &T, params: Params, ctx: &Ctx) -> Result<Expr> {
    let forced = force_nullable_marked(&params);
    let mut out = bind_cast_as_written(x, t, params, ctx)?;
    out.nullable |= forced;
    Ok(out)
}

// Spark `Collate`: `params.target` differs from the operand's type only in collations, and
// the option records the collation strength of its strings.
fn bind_collate(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let target = params.target.clone().ok_or_else(|| Status::internal("collate without a target type"))?;
    if types::strip_collation(&a[0].ty) != types::strip_collation(&target)
        || !matches!(params.options.as_slice(), [(k, _)] if k == COLLATION_STRENGTH)
    {
        return Err(Status::internal("invalid collate call"));
    }
    let nullable = a[0].nullable;
    d.finish(a, params, target, nullable, ctx, Arg(0), false)
}

/// The option of a `Func::Collate` call that holds the collation strength of its strings:
/// `E`xplicit, `I`mplicit or `D`efault.
pub(crate) const COLLATION_STRENGTH: &str = "collation_strength";

// Spark `CollationFactory.getCollationKey`. Only UTF8_BINARY_RTRIM has a kernel.
fn bind_collation_key(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty != T::CollatedString(crate::ir::Collation::Utf8BinaryRtrim) {
        return Err(unsupported("collation", "collation key outside UTF8_BINARY_RTRIM"));
    }
    let nullable = a[0].nullable;
    d.finish(a, params, T::String, nullable, ctx, Fn("spark_collation_key", vec![Arg(0)]), false)
}

// A cast that reads or produces a collated string. Spark converts to a `StringType` the same
// way whatever its collation, and a cast between two string collations never changes the
// value; `UpCastRule` makes it an up-cast, so TRY_CAST keeps the operand's nullability.
fn bind_collation_cast(x: Expr, t: &T, params: Params, ctx: &Ctx) -> Result<Expr> {
    let refuse = unsupported("collation", format!("cast {:?} to {t:?}", x.ty));
    if !params.options.is_empty() {
        return Err(refuse);
    }
    if matches!(x.kind, Kind::Lit(Literal::Null(T::Null))) {
        return Ok(Expr::null(t.clone()));
    }
    if types::strip_collation(&x.ty) == types::strip_collation(t) {
        let nullable = x.nullable;
        return Func::Cast.definition().finish(vec![x], params, t.clone(), nullable, ctx, Arg(0), false);
    }
    if !matches!(t, T::CollatedString(_)) || types::contains_collation(&x.ty) || types::is_complex(&x.ty) {
        return Err(refuse);
    }
    // Any analysis error of the inner cast would name STRING instead of the collated type.
    let plain = Func::Cast
        .definition()
        .bind_with(vec![x], Params { target: Some(T::String), ..params }, ctx)
        .map_err(|e| if e.message().starts_with("UNIMPLEMENTED [U-") { e } else { refuse })?;
    collate(plain, t.clone(), "D", ctx)
}

/// Retypes `x` to `target`, which differs only in collations. `strength` is `E`xplicit,
/// `I`mplicit or `D`efault.
pub(crate) fn collate(x: Expr, target: T, strength: &str, ctx: &Ctx) -> Result<Expr> {
    let params = Params {
        target: Some(target),
        options: vec![(COLLATION_STRENGTH.into(), strength.into())],
        ..Params::default()
    };
    Func::Collate.definition().bind_with(vec![x], params, ctx)
}

fn bind_cast_as_written(x: Expr, t: &T, params: Params, ctx: &Ctx) -> Result<Expr> {
    if types::contains_collation(&x.ty) || types::contains_collation(t) {
        return bind_collation_cast(x, t, params, ctx);
    }
    // A complex cast that touches TIME or an ANSI interval is proven only as an identity, a
    // typed NULL, or the recursive widening whose leaves truncate like Spark's own cast.
    if (types::is_complex(&x.ty) || types::is_complex(t))
        && (types::contains_temporal_foundation(&x.ty) || types::contains_temporal_foundation(t))
        && x.ty != *t
        && x.ty != T::Null
        && types::complex_widen_node(&x.ty, t, false).is_none()
    {
        return Err(unsupported("type", "interval/time inside complex types"));
    }
    let mode = params.mode(ctx);
    // A calendar interval inside ARRAY / MAP / STRUCT has no proven carrier. An atomic source
    // can never cast to a complex target, which Spark reports before anything else.
    let nested_interval = |ty: &T| types::is_complex(ty) && types::contains_calendar_interval(ty);
    if nested_interval(&x.ty) || nested_interval(t) {
        if !types::is_complex(&x.ty) && x.ty != T::Null {
            return Err(analysis(
                "DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION",
                [cast_sql(&x, t, mode), sql_type(&x.ty), sql_type(t)],
            ));
        }
        return Err(unsupported("type", "INTERVAL inside complex types"));
    }
    if wall_clock_marked(&params.options[usize::from(force_nullable_marked(&params))..])? {
        // Cast.scala:773-782: TIMESTAMP -> DATE is no upcast, so its TRY form is nullable.
        let nullable = x.nullable || (mode == Mode::Try && !types::can_upcast(&T::Timestamp, t));
        let (body, fallible) = match (&x.ty, t) {
            (T::Timestamp, T::TimestampNtz) => (Fn("spark_ts_local_wall", vec![Arg(0)]), true),
            (T::TimestampNtz, T::Date) => (Arg(0).cast(&T::Date), false),
            _ => return Err(Status::internal("invalid wall clock cast")),
        };
        return Func::Cast.definition().finish(vec![x], params, t.clone(), nullable, ctx, body, fallible);
    }
    if (types::contains_timestamp_nanos(&x.ty) || types::contains_timestamp_nanos(t))
        && (types::is_complex(t) || (x.ty != *t && x.ty != T::Null))
    {
        return bind_nanos_cast(x, t, params, mode, ctx);
    }
    if matches!(t, T::Array(..) | T::Struct(_) | T::Map(..)) {
        if x.ty == *t {
            let nullable = x.nullable || (mode == Mode::Try && !types::can_upcast(&x.ty, t));
            return Func::Cast.definition().finish(vec![x], params, t.clone(), nullable, ctx, Arg(0), false);
        }
        if x.ty == T::Null {
            if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(t.clone()));
            }
            return Func::Cast.definition().finish(vec![x], params, t.clone(), true, ctx, Arg(0).cast(t), false);
        }
        // Check Spark `Cast.canCast` / `resolvableNullability` (`Cast.scala:173-220`) recursively.
        if let Some(widen) = types::complex_widen_node(&x.ty, t, false) {
            // Cast.scala:773-782: TRY_CAST is nullable unless the cast is an up-cast.
            let nullable = x.nullable || (mode == Mode::Try && !types::can_upcast(&x.ty, t));
            let body = if widen.is_noop() {
                Arg(0)
            } else {
                Fn("spark_complex_widen", vec![Arg(0)])
            };
            return Func::Cast.definition().finish(
                vec![x],
                params,
                t.clone(),
                nullable,
                ctx,
                body,
                false,
            );
        }
        enum ComplexCastCheck {
            Noop,
            Disallowed,
            Unsupported,
        }
        fn check_complex_cast(from: &T, to: &T) -> ComplexCastCheck {
            if from == to {
                return ComplexCastCheck::Noop;
            }
            match (from, to) {
                (T::Array(e1, n1), T::Array(e2, n2)) => {
                    if *n1 && !*n2 {
                        return ComplexCastCheck::Disallowed;
                    }
                    if **e1 == T::Null {
                        return ComplexCastCheck::Noop;
                    }
                    check_complex_cast(e1, e2)
                }
                (T::Map(k1, v1, n1), T::Map(k2, v2, n2)) => {
                    if *n1 && !*n2 {
                        return ComplexCastCheck::Disallowed;
                    }
                    if **k1 == T::Null && **v1 == T::Null {
                        return ComplexCastCheck::Noop;
                    }
                    match (check_complex_cast(k1, k2), check_complex_cast(v1, v2)) {
                        (ComplexCastCheck::Disallowed, _) | (_, ComplexCastCheck::Disallowed) => {
                            ComplexCastCheck::Disallowed
                        }
                        (ComplexCastCheck::Noop, ComplexCastCheck::Noop) => ComplexCastCheck::Noop,
                        _ => ComplexCastCheck::Unsupported,
                    }
                }
                (T::Struct(f1), T::Struct(f2)) => {
                    if f1.len() != f2.len() {
                        return ComplexCastCheck::Disallowed;
                    }
                    let mut all_noop = true;
                    for (a, b) in f1.iter().zip(f2) {
                        if a.nullable && !b.nullable {
                            return ComplexCastCheck::Disallowed;
                        }
                        match check_complex_cast(&a.ty, &b.ty) {
                            ComplexCastCheck::Disallowed => return ComplexCastCheck::Disallowed,
                            ComplexCastCheck::Noop => {}
                            ComplexCastCheck::Unsupported => all_noop = false,
                        }
                    }
                    if all_noop { ComplexCastCheck::Noop } else { ComplexCastCheck::Unsupported }
                }
                _ => ComplexCastCheck::Unsupported,
            }
        }
        match check_complex_cast(&x.ty, t) {
            ComplexCastCheck::Noop => {
                let nullable = x.nullable;
                return Func::Cast.definition().finish(
                    vec![x],
                    params,
                    t.clone(),
                    nullable,
                    ctx,
                    Arg(0),
                    false,
                );
            }
            ComplexCastCheck::Disallowed => {
                return Err(analysis(
                    "DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION",
                    [cast_sql(&x, t, mode), sql_type(&x.ty), sql_type(t)],
                ));
            }
            ComplexCastCheck::Unsupported => {
                return Err(unsupported("cast-pair", format!("cast {:?} to {t:?}", x.ty)));
            }
        }
    }
    if x.ty == *t {
        let nullable = x.nullable;
        return Func::Cast.definition().finish(vec![x], params, t.clone(), nullable, ctx, Arg(0), false);
    }
    if x.ty == T::Null {
        if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
            return Ok(Expr::null(t.clone()));
        }
        return Func::Cast.definition().finish(vec![x], params, t.clone(), true, ctx, Arg(0).cast(t), false);
    }
    // Spark `Cast.canCast`: a calendar interval casts only from and to STRING (`Cast.scala`
    // lines 131, 299, 502, 568). `safeStringToInterval` yields NULL for a malformed string in
    // every mode, so the cast from STRING is always nullable and never raises.
    if x.ty == T::CalendarInterval || *t == T::CalendarInterval {
        let (body, nullable) = match (&x.ty, t) {
            (T::String, T::CalendarInterval) => {
                (Fn("spark_cast_str_to_calendar_interval", vec![Arg(0)]), true)
            }
            (T::CalendarInterval, T::String) => {
                (Fn("spark_cast_calendar_interval_to_str", vec![Arg(0)]), x.nullable)
            }
            _ => {
                return Err(analysis(
                    "DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION",
                    [cast_sql(&x, t, mode), sql_type(&x.ty), sql_type(t)],
                ));
            }
        };
        if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
            return Ok(Expr::null(t.clone()));
        }
        return Func::Cast.definition().finish(vec![x], params, t.clone(), nullable, ctx, body, false);
    }
    if types::is_temporal_foundation(&x.ty) || types::is_temporal_foundation(t) {
        if !ctx.time_type_enabled && types::contains_time(t) {
            return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
        }
        if matches!(&x.ty, T::Time(_)) || matches!(t, T::Time(_)) {
            return bind_time_cast(x, t, params, mode, ctx);
        }
        // ANSI INTERVAL casts: same-family qualifier cast (truncates when `from != to`
        // and target `endField` is coarser than Month/Second; identity cast already returned
        // `Arg(0)` above), interval <-> string, and numeric/decimal <-> interval.
        match (&x.ty, t) {
            (T::YearMonthInterval(..), T::YearMonthInterval(_, e2)) => {
                let body = if *e2 != crate::ir::YearMonthField::Month {
                    Fn("spark_cast_ym_to_ym", vec![Arg(0)])
                } else {
                    Arg(0)
                };
                let nullable = x.nullable;
                return Func::Cast.definition().finish(vec![x], params, t.clone(), nullable, ctx, body, false);
            }
            (T::DayTimeInterval(..), T::DayTimeInterval(_, e2)) => {
                let body = if *e2 != crate::ir::DayTimeField::Second {
                    Fn("spark_cast_dt_to_dt", vec![Arg(0)])
                } else {
                    Arg(0)
                };
                let nullable = x.nullable;
                return Func::Cast.definition().finish(vec![x], params, t.clone(), nullable, ctx, body, false);
            }
            (T::YearMonthInterval(..), T::String) => {
                let nullable = x.nullable;
                return Func::Cast.definition().finish(
                    vec![x],
                    params,
                    t.clone(),
                    nullable,
                    ctx,
                    Fn("spark_cast_ym_to_str", vec![Arg(0)]),
                    false,
                );
            }
            (T::DayTimeInterval(..), T::String) => {
                let nullable = x.nullable;
                return Func::Cast.definition().finish(
                    vec![x],
                    params,
                    t.clone(),
                    nullable,
                    ctx,
                    Fn("spark_cast_dt_to_str", vec![Arg(0)]),
                    false,
                );
            }
            (T::String, T::YearMonthInterval(..)) => {
                let fallible = mode != Mode::Try;
                return Func::Cast.definition().finish(
                    vec![x],
                    params,
                    t.clone(),
                    true,
                    ctx,
                    Fn("spark_cast_str_to_ym", vec![Arg(0)]),
                    fallible,
                );
            }
            (T::String, T::DayTimeInterval(..)) => {
                let fallible = mode != Mode::Try;
                return Func::Cast.definition().finish(
                    vec![x],
                    params,
                    t.clone(),
                    true,
                    ctx,
                    Fn("spark_cast_str_to_dt", vec![Arg(0)]),
                    fallible,
                );
            }
            (T::YearMonthInterval(..) | T::DayTimeInterval(..), dst)
                if is_integral(dst)
                    || matches!(dst, T::Decimal(p, s) if (1..=38).contains(p) && *s >= 0 && *s <= *p as i8) =>
            {
                let fallible = mode != Mode::Try && *dst != T::Long;
                let nullable = matches!(dst, T::Decimal(..)) || x.nullable || mode == Mode::Try;
                return Func::Cast.definition().finish(
                    vec![x],
                    params,
                    t.clone(),
                    nullable,
                    ctx,
                    Fn("spark_cast_interval_to_num", vec![Arg(0)]),
                    fallible,
                );
            }
            (src, T::YearMonthInterval(..) | T::DayTimeInterval(..))
                if is_integral(src)
                    || matches!(src, T::Decimal(p, s) if (1..=38).contains(p) && *s >= -38 && *s <= *p as i8) =>
            {
                let fallible = mode != Mode::Try;
                let nullable = x.nullable || mode == Mode::Try;
                return Func::Cast.definition().finish(
                    vec![x],
                    params,
                    t.clone(),
                    nullable,
                    ctx,
                    Fn("spark_cast_num_to_interval", vec![Arg(0)]),
                    fallible,
                );
            }
            // All other casts involving ANSI intervals (e.g. YM <-> DT, interval <-> Boolean/Date/Timestamp/Float/Double/Binary)
            // are disallowed in Spark in both ANSI and Legacy modes.
            (T::YearMonthInterval(..) | T::DayTimeInterval(..), _)
            | (_, T::YearMonthInterval(..) | T::DayTimeInterval(..)) => {
                return Err(analysis(
                    "DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION",
                    [cast_sql(&x, t, mode), sql_type(&x.ty), sql_type(t)],
                ));
            }
            _ => return Err(unsupported("type", format!("cast {:?} to {t:?}", x.ty))),
        }
    }
    // Spark's `SpecialDatetimeValues` (finishAnalysis.scala:247-259) folds a cast of any
    // foldable string to a special value in every mode. A string literal is refused when it is
    // one; any other string expression Spark's analyzer may fold is refused, since its value is
    // not known here. The rule runs once, before the optimizer, so a rebind (whose argument an
    // optimizer pass may have made constant) is exempt.
    if matches!(t, T::Date | T::Timestamp | T::TimestampNtz) && x.ty == T::String && !REBINDING.get() {
        match &x.kind {
            Kind::Lit(Literal::String(s)) if crate::spark_kernels::is_special_datetime_word(s) => {
                return Err(unsupported("literal", "special date or timestamp value in a string cast"));
            }
            Kind::Lit(_) => {}
            // `RaiseError.foldable = false` (misc.scala:85) and nothing above it can drop it.
            _ if raise_error_under_casts(&x) => {}
            _ if column_free(&x, &mut Vec::new()) => {
                return Err(unsupported("literal", "foldable string expression cast to a date or timestamp"));
            }
            _ => {}
        }
    }
    // A canonical ISO date literal has no time zone or parsing ambiguity.
    // Spark's string-to-date cast remains nullable even on a valid literal.
    if let (Kind::Lit(Literal::String(s)), T::Date) = (&x.kind, t) {
        if s.len() == 10
            && let Ok(date) = chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d")
            && (1..=9999).contains(&chrono::Datelike::year(&date))
            && date.format("%Y-%m-%d").to_string() == *s
        {
            let days = date.signed_duration_since(chrono::NaiveDate::default()).num_days();
            return Ok(Expr { kind: Kind::Lit(Literal::Date(days as i32)), ty: T::Date, nullable: true });
        }
    }
    if (&x.ty, t) == (&T::Timestamp, &T::Date) && !matches!(ctx.tz.as_ref(), "UTC" | "Z") {
        let mut params = params;
        mark_wall_clock(&mut params);
        return bind_cast(local_wall_clock(x, ctx)?, t, params, ctx);
    }
    let ansi = mode == Mode::Ansi;
    let mut fallible = false;
    let mut nullable = x.nullable;
    let mut arg = Arg(0);
    let mut class = "CAST_OVERFLOW";
    let needs_check = match (&x.ty, t) {
        (i, T::Timestamp) if is_integral(i) => {
            // Spark converts epoch seconds to microseconds with saturation.
            let micros = arg.clone().cast(&T::Decimal(20, 0)).op("*", int(1_000_000));
            let clamp = Fn(
                "least",
                vec![
                    Lit(Literal::Long(i64::MAX)),
                    Fn("greatest", vec![Lit(Literal::Long(i64::MIN)), micros]),
                ],
            );
            arg = arg.post("IS NULL").branch(Lit(Literal::Null(T::Long)), clamp.cast(&T::Long));
            false
        }
        // UTC here: other zones take the wall clock above.
        (T::Timestamp, T::Date) => false,
        (T::TimestampNtz, T::Date) => {
            // Spark Cast.scala:560-563: TimestampNTZType falls through to `case (_, DateType) => true`.
            nullable = true;
            false
        }
        (T::Timestamp, T::Long) => {
            // Negative microseconds round toward negative infinity, not zero.
            arg = Fn(
                "floor",
                vec![arg.cast(&T::Long).op("*", Lit(Literal::Decimal { value: 1, precision: 6, scale: 6 }))],
            );
            false
        }
        (T::String, i) if is_integral(i) || is_fractional(i) => {
            class = "CAST_INVALID_INPUT";
            nullable = true;
            arg = parse_number(t, mode == Mode::Legacy);
            true
        }
        (f, i) if (is_fractional(f) || matches!(f, T::Decimal(..))) && is_integral(i) => {
            nullable = true;
            if let T::Decimal(p, s) = f
                && *i != T::Long
            {
                // Spark `Decimal.roundToInt/Short/Byte` truncate a compact (unscaled long)
                // value exactly but a `BigDecimal`-backed one through `toDouble`, and which one
                // a row holds depends on where it came from. The two agree except when DOUBLE
                // rounding can cross an integer inside the target range: 16 or more digits with
                // at least 7 fractional ones (0.99999999999999999 is 0 or 1). Widening the
                // precision at the same scale (`a + b`, `CAST(n AS DECIMAL(19,17))`) can keep a
                // value compact, so there is no upper bound. A SQL literal is always
                // `BigDecimal`-backed.
                if *p >= 16 && *s >= 7 && mode != Mode::Legacy && !matches!(x.kind, Kind::Lit(_)) {
                    return Err(unsupported("cast-pair", format!("cast {:?} to {t:?} rounds by representation", x.ty)));
                }
                arg = arg.cast(&T::String).cast(&T::Double);
            }
            arg = Fn("trunc", vec![arg]);
            true
        }
        (n, i) if is_integral(n) && is_integral(i) => {
            if mode == Mode::Legacy && common_type(n, i, true).as_ref() != Some(i) {
                if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                    return Ok(Expr::null(t.clone()));
                }
                return Func::Cast.definition().finish(
                    vec![x],
                    params,
                    t.clone(),
                    nullable,
                    ctx,
                    Fn("spark_cast_legacy_narrow", vec![Arg(0)]),
                    false,
                );
            }
            common_type(n, i, true).as_ref() != Some(i)
        }
        (T::String, T::Binary) => {
            if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(t.clone()));
            }
            return Func::Cast.definition().finish(
                vec![x],
                params,
                t.clone(),
                nullable,
                ctx,
                Fn("spark_cast_to_binary", vec![Arg(0)]),
                false,
            );
        }
        (i, T::Binary) if is_integral(i) => {
            if ctx.mode == Mode::Ansi {
                return Err(analysis(
                    "DATATYPE_MISMATCH.CAST_WITH_CONF_SUGGESTION",
                    ["CAST".into(), sql_type(&x.ty), sql_type(t), ANSI.into(), r#""false""#.into()],
                ));
            }
            if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(t.clone()));
            }
            return Func::Cast.definition().finish(
                vec![x],
                params,
                t.clone(),
                nullable,
                ctx,
                Fn("spark_cast_to_binary", vec![Arg(0)]),
                false,
            );
        }
        (T::Boolean, T::String) => {
            if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(t.clone()));
            }
            return Func::Cast.definition().finish(
                vec![x],
                params,
                t.clone(),
                nullable,
                ctx,
                Fn("spark_cast_bool_to_str", vec![Arg(0)]),
                false,
            );
        }
        (T::Date, T::Timestamp | T::TimestampNtz) => {
            if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(t.clone()));
            }
            let safe_date_lit = matches!(
                x.kind,
                Kind::Lit(Literal::Date(d)) if crate::spark_kernels::is_safe_date_to_ts_day(d)
            );
            let can_overflow = !safe_date_lit;
            let iana_horizon = *t == T::Timestamp
                && matches!(
                    crate::spark_kernels::resolve_spark_zone(&ctx.tz),
                    Some(crate::spark_kernels::SparkZone::Iana(_))
                );
            // `Cast.forceNullable(DATE, TIMESTAMP_NTZ)`, which a TRY cast does not consult.
            let nullable = x.nullable
                || (mode != Mode::Try && *t == T::TimestampNtz)
                || (mode == Mode::Try && can_overflow);
            let can_fail_overflow = can_overflow && mode != Mode::Try;
            let fallible = can_fail_overflow || iana_horizon;
            return Func::Cast.definition().finish(
                vec![x],
                params,
                t.clone(),
                nullable,
                ctx,
                Fn("spark_cast_date_to_timestamp", vec![Arg(0)]),
                fallible,
            );
        }
        (T::Timestamp, T::TimestampNtz) | (T::TimestampNtz, T::Timestamp) => {
            if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(t.clone()));
            }
            let zone = crate::spark_kernels::resolve_spark_zone(&ctx.tz);
            let is_utc = matches!(zone, Some(crate::spark_kernels::SparkZone::Fixed(0)));
            let try_mode = mode == Mode::Try && !is_utc;
            let nullable = x.nullable || try_mode;
            let fallible = if is_utc {
                false
            } else {
                !try_mode || matches!(zone, Some(crate::spark_kernels::SparkZone::Iana(_)))
            };
            return Func::Cast.definition().finish(
                vec![x],
                params,
                t.clone(),
                nullable,
                ctx,
                Fn("spark_cast_ts_tz_convert", vec![Arg(0)]),
                fallible,
            );
        }
        (T::String, T::Date) => {
            if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(t.clone()));
            }
            return Func::Cast.definition().finish(
                vec![x],
                params,
                t.clone(),
                true,
                ctx,
                Fn("spark_cast_str_to_date", vec![Arg(0)]),
                ansi,
            );
        }
        (T::String, T::Timestamp | T::TimestampNtz) => {
            if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(t.clone()));
            }
            return Func::Cast.definition().finish(
                vec![x],
                params,
                t.clone(),
                true,
                ctx,
                Fn("spark_cast_str_to_timestamp", vec![Arg(0)]),
                // A zoned string can name an IANA region past the transition horizon, or a
                // zone ID unverified against the JDK (also for TIMESTAMP_NTZ), in any mode.
                true,
            );
        }
        (T::String, T::Decimal(..)) => {
            if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(t.clone()));
            }
            return Func::Cast.definition().finish(
                vec![x],
                params,
                t.clone(),
                true,
                ctx,
                Fn("spark_cast_str_to_decimal", vec![Arg(0)]),
                ansi,
            );
        }
        (f, T::Timestamp) if is_fractional(f) => {
            if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(t.clone()));
            }
            return Func::Cast.definition().finish(
                vec![x],
                params,
                t.clone(),
                true,
                ctx,
                Fn("spark_cast_float_to_timestamp", vec![Arg(0)]),
                ansi,
            );
        }
        (n, T::Decimal(p, s)) if is_numeric(n) => {
            class = "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION";
            if let Some((digits, scale)) = crate::types::integral_decimal(n) {
                let spare = i16::from(*p) - i16::from(*s) - (i16::from(digits) - i16::from(scale));
                let unsafe_cast = spare < 0 || (spare == 0 && scale > *s);
                nullable |= unsafe_cast;
                unsafe_cast && !literal_fits_decimal(&x, *p, *s)
            } else {
                return Err(unsupported("floating-to-decimal", "floating to decimal"));
            }
        }
        (n, f) if is_numeric(n) && is_fractional(f) => false,
        (n, T::String) if is_integral(n) => false,
        (T::Date, T::String) => {
            // GooseDB write_date32 matches Spark ISO formatting for years <= 9999
            // (including 0000 and negative years); Spark prefixes '+' for year > 9999.
            let raw = arg.clone().cast(&T::String);
            arg = arg
                .op(">", Lit(Literal::Date(2_932_896)))
                .branch(Fn("concat", vec![text("+"), raw.clone()]), raw);
            false
        }
        (T::Binary, T::String) => false,
        (n, T::Boolean) if is_numeric(n) => {
            arg = Arg(0).op("<>", int(0).cast(n));
            false
        }
        (T::String, T::Boolean) => {
            class = "CAST_INVALID_INPUT";
            nullable = true;
            let matches = |pattern| Fn("regexp_matches", vec![Arg(0), text(pattern)]);
            arg = matches(r"(?i)^[\x00-\x20\x7f]*(true|t|yes|y|1)[\x00-\x20\x7f]*$").branch(
                Lit(Literal::Boolean(true)),
                matches(r"(?i)^[\x00-\x20\x7f]*(false|f|no|n|0)[\x00-\x20\x7f]*$")
                    .branch(Lit(Literal::Boolean(false)), null(t)),
            );
            true
        }
        (T::Date, i) if is_integral(i) && mode == Mode::Legacy => {
            return null_call_with(Func::Cast.definition(), vec![x], params, ctx, t.clone(), NullArgs::Evaluated);
        }
        (T::Date, i) if is_integral(i) => {
            return Err(analysis(
                "DATATYPE_MISMATCH.CAST_WITH_FUNC_SUGGESTION",
                ["CAST".into(), sql_type(&x.ty), sql_type(t), "`UNIX_DATE`".into()],
            ));
        }
        (T::Boolean, T::Timestamp) if mode != Mode::Legacy => {
            return Err(analysis(
                "DATATYPE_MISMATCH.CAST_WITH_CONF_SUGGESTION",
                ["CAST".into(), sql_type(&x.ty), sql_type(t), ANSI.into(), r#""false""#.into()],
            ));
        }
        _ => return Err(unsupported("cast-pair", format!("cast {:?} to {t:?}", x.ty))),
    };
    if mode == Mode::Try {
        // Cast.scala:773-782. A decimal can overflow even on an upcast to integral.
        nullable =
            x.nullable || (matches!(x.ty, T::Decimal(..)) && is_integral(t)) || !types::can_upcast(&x.ty, t);
    }
    if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
        return Ok(Expr::null(t.clone()));
    }
    let mut body = arg.clone().cast(t);
    if needs_check {
        if ansi {
            fallible = true;
            let failure = if matches!(t, T::Decimal(..)) {
                decimal_error(Arg(0), t)
            } else {
                let kind = match (class, t) {
                    ("CAST_INVALID_INPUT", T::Date | T::Timestamp) => Ex::DateTime,
                    ("CAST_INVALID_INPUT", T::Boolean) => Ex::Runtime,
                    ("CAST_INVALID_INPUT", _) => Ex::NumberFormat,
                    _ => Ex::Arithmetic,
                };
                raise(class, kind, vec![Arg(0), text(&sql_type(&x.ty)), text(&sql_type(t)), text(ANSI)])
            };
            body = Arg(0).post("IS NULL").branch(Lit(Literal::Null(t.clone())), checked(arg, t, failure));
        } else {
            // An input that is always NULL (`ceil(NULL, 1)`) has nothing to narrow.
            let always_null = matches!(&x.kind, Kind::Call(b, _) if is_null_body(b));
            if mode == Mode::Legacy && x.ty != T::String && !always_null {
                return Err(unsupported("legacy-narrowing", "legacy narrowing"));
            }
            nullable = true;
            body = Cast(Box::new(arg), t.clone(), true);
        }
    }
    if is_fractional(&x.ty) && *t == T::Long {
        // Long.MAX_VALUE rounds to 2^63 as both float and double. The JVM
        // saturates this one accepted endpoint instead of rejecting it.
        body =
            Arg(0).op("=", Lit(Literal::Double(i64::MAX as f64))).branch(Lit(Literal::Long(i64::MAX)), body);
    }
    Func::Cast.definition().finish(vec![x], params, t.clone(), nullable, ctx, body, fallible)
}

pub fn is_generator(name: &str) -> bool {
    TABLE.iter().any(|d| d.kind == FuncKind::Generator && d.name.eq_ignore_ascii_case(name))
}

pub fn lookup(name: &str) -> Result<FuncDef> {
    if let Some(def) = TABLE.iter().find(|d| {
        (d.name == name || d.aliases.contains(&name))
            && !matches!(
                d.id,
                Func::Cast
                    | Func::InvalidArrayIndex
                    | Func::DateAddMonths
                    | Func::StructExtract
                    | Func::ArrayStructExtract
                    | Func::SubtractTimes
                    | Func::TimeExtract
                    | Func::HigherOrder
            )
    }) {
        return Ok(*def);
    }
    let message = format!("function {name}");
    Err(match name {
        "array_repeat" => unsupported("collection-call", message),
        _ => FuncKind::Scalar.reject(name),
    })
}

impl FuncDef {
    pub fn folds_argument(self, i: usize) -> bool {
        matches!(
            self.constants.role(i),
            Some(ConstRole::Literal(Need::SparkFoldable | Need::LoweringRequired))
        )
    }

    pub fn extract(self, mut args: Vec<Expr>) -> Result<(Vec<Expr>, Params)> {
        if self.kind != FuncKind::Scalar {
            return Err(self.kind.reject(self.name));
        }
        if !self.accepts(args.len()) {
            if self.id == Func::ConcatWs {
                return Err(crate::errors::plain_analysis(
                    "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
                    [
                        format!("`{}`", self.name),
                        "> 0".into(),
                        args.len().to_string(),
                        "https://spark.apache.org/docs/latest".into(),
                    ],
                ));
            }
            if matches!(self.id, Func::Greatest | Func::Least) {
                return Err(crate::errors::plain_analysis(
                    "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
                    [
                        format!("`{}`", self.name),
                        "> 1".into(),
                        args.len().to_string(),
                        "https://spark.apache.org/docs/latest".into(),
                    ],
                ));
            }
            if matches!(self.id, Func::MakeYmInterval | Func::MakeDtInterval | Func::MakeInterval) {
                let expected = match self.id {
                    Func::MakeYmInterval => "[0, 1, 2]",
                    Func::MakeDtInterval => "[0, 1, 2, 3, 4]",
                    _ => "[0, 1, 2, 3, 4, 5, 6, 7]",
                };
                return Err(crate::errors::plain_analysis(
                    "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
                    [
                        format!("`{}`", self.name),
                        expected.into(),
                        args.len().to_string(),
                        "https://spark.apache.org/docs/latest".into(),
                    ],
                ));
            }
            if matches!(
                self.id,
                Func::RaiseError
                    | Func::CurrentDate
                    | Func::CurrentTimestamp
                    | Func::LocalTimestamp
                    | Func::Uuid
                    | Func::JsonArrayLength
                    | Func::JsonObjectKeys
                    | Func::Ascii
                    | Func::VectorCosineSimilarity
                    | Func::VectorInnerProduct
                    | Func::VectorL2Distance
                    | Func::ToCharNum
            ) {
                return Err(crate::errors::plain_analysis(
                    "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
                    [
                        format!("`{}`", self.name),
                        self.arity.0.to_string(),
                        args.len().to_string(),
                        "https://spark.apache.org/docs/latest".into(),
                    ],
                ));
            }
            if matches!(
                self.id,
                Func::ToBinary
                    | Func::TryToBinary
                    | Func::VectorNorm
                    | Func::VectorNormalize
                    | Func::Split
                    | Func::RegexpExtractAll
            ) {
                return Err(crate::errors::plain_analysis(
                    "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
                    [
                        format!("`{}`", self.name),
                        format!("[{}, {}]", self.arity.0, self.arity.1),
                        args.len().to_string(),
                        "https://spark.apache.org/docs/latest".into(),
                    ],
                ));
            }
            return Err(unsupported("argument-count", "argument count"));
        }
        let mut p = Params::default();
        for i in (0..args.len()).rev() {
            let Some(role) = self.constants.role(i) else {
                continue;
            };
            let x = &args[i];
            match role {
                ConstRole::TargetType => {
                    return Err(Status::internal("cast target must be supplied by analysis"));
                }
                // `analyze::random` folds and validates every seed before binding.
                ConstRole::Seed(_) => return Err(Status::internal("random seed must be bound by analysis")),
                ConstRole::Literal(need) => match &x.kind {
                    Kind::Lit(l) => p.literals.push((i, l.clone())),
                    _ if need == Need::LoweringOptional => continue,
                    _ if x.foldable() => {
                        return Err(unsupported("constant-fold", "foldable non-literal constant argument"));
                    }
                    _ if need == Need::LoweringRequired => {
                        return Err(unsupported(
                            "constant-argument",
                            format!("{} argument {i} is not a literal", self.name),
                        ));
                    }
                    _ => {
                        return Err(analysis(
                            "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT",
                            [self.name.into(), "scale".into(), "INT".into(), format!("argument {i}")],
                        ));
                    }
                },
            }
            args.remove(i);
        }
        p.literals.reverse();
        Ok((args, p))
    }
}

impl FuncDef {
    fn accepts(self, count: usize) -> bool {
        (self.arity.0..=self.arity.1).contains(&count)
    }

    pub fn bind(self, a: Vec<Expr>, ctx: &Ctx) -> Result<Expr> {
        self.bind_with(a, Params::default(), ctx)
    }

    pub fn bind_with(self, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
        // Aggregate and window rows bind only through their operator's entry.
        if self.kind != FuncKind::Scalar {
            return Err(self.kind.reject(self.name));
        }
        self.bind_checked(a, params, ctx)
    }

    // Check source positions before dereferencing any physical operand.
    fn bind_checked(self, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
        let n = a.len() + params.literals.len() + usize::from(params.seed.is_some());
        if !self.accepts(n) {
            return Err(unsupported("argument-count", "argument count"));
        }
        let mut literals = params.literals.iter().peekable();
        let mut seed = false;
        for i in 0..n {
            match self.constants.role(i) {
                Some(ConstRole::Seed(_)) => seed = true,
                Some(ConstRole::Literal(need)) => {
                    if literals.peek().is_some_and(|(pos, _)| *pos == i) {
                        literals.next();
                    } else if need != Need::LoweringOptional {
                        return Err(Status::internal("missing constant"));
                    }
                }
                _ => {}
            }
        }
        if seed != params.seed.is_some()
            || literals.next().is_some()
            || params.target.is_some() != (self.constants.role(n) == Some(ConstRole::TargetType))
            || (!params.options.is_empty()
                && !matches!(
                    self.id,
                    Func::BitGet
                        | Func::Mask
                        | Func::Like
                        | Func::ILike
                        | Func::Array
                        | Func::Struct
                        | Func::Map
                        | Func::StructExtract
                        | Func::ArrayStructExtract
                        | Func::Subscript
                        | Func::Get
                        | Func::ElementAt
                        | Func::TryElementAt
                        | Func::ToBinary
                        | Func::TryToBinary
                        | Func::ToCharNum
                        | Func::SortArray
                        | Func::ArraysZip
                        | Func::ToTime
                        | Func::TryToTime
                        | Func::TimeExtract
                        | Func::ToJson
                        | Func::FromJson
                        | Func::SchemaOfJson
                        | Func::Cast
                        | Func::Collate
                        | Func::Hour
                        | Func::HigherOrder
                        | Func::UnixTimestamp
                        | Func::ToUnixTimestamp
                        | Func::ToDate
                        | Func::ToTimestamp
                        | Func::TryToTimestamp
                        | Func::DateFormat
                        | Func::RegexpReplace
                ))
            || params.eval_mode.is_some()
                && !matches!(self.id, Func::Cast | Func::Add | Func::Sub | Func::Mul | Func::Div | Func::Rem)
        {
            return Err(Status::internal("invalid scalar parameters"));
        }
        // A collated string is read only by the calls listed here. Any other binder would
        // type-check it as something that is not a STRING or cast it to a plain one, so the
        // call fails closed before an implicit cast or a binder runs. `analyze::collation`
        // strips or keys the operands of the functions it has audited before they get here.
        if !matches!(self.id, Func::Cast | Func::Collate | Func::CollationKey | Func::IsNull | Func::IsNotNull)
            && (a.iter().any(|x| types::contains_collation(&x.ty))
                || params.target.as_ref().is_some_and(types::contains_collation)
                || params.literals.iter().any(|(_, l)| matches!(l, Literal::Null(t) if types::contains_collation(t))))
        {
            return Err(unsupported("collation", format!("collated string in {}", self.name)));
        }
        // Only CAST and the NULL tests are audited for the nanosecond timestamp types: every
        // other function would read the DECIMAL(22, 0) carrier as a number. This runs before
        // the implicit input casts, which are not audited either. A COALESCE of TIME and nanos
        // binds first so Spark's `DATA_DIFF_TYPES` (no common type) still surfaces.
        if !matches!(self.id, Func::Cast | Func::IsNull | Func::IsNotNull)
            && (a.iter().any(|x| types::contains_timestamp_nanos(&x.ty))
                || params.target.as_ref().is_some_and(types::contains_timestamp_nanos))
        {
            if self.id == Func::Coalesce && a.iter().all(|x| matches!(x.ty, T::Time(_) | T::TimestampNanos { .. })) {
                (self.bind)(self, a, params, ctx)?;
            }
            return Err(unsupported("type", "nanosecond timestamp function argument"));
        }
        let a = match self.input {
            InputSpec::Custom => a,
            spec => a
                .into_iter()
                .map(|x| {
                    let target = match spec {
                        InputSpec::Boolean if matches!(x.ty, T::Boolean | T::Null) => T::Boolean,
                        InputSpec::Boolean => {
                            return Err(unsupported("non-boolean-predicate", "non-boolean predicate"));
                        }
                        InputSpec::Double if is_numeric(&x.ty) || matches!(x.ty, T::String | T::Null) => {
                            T::Double
                        }
                        InputSpec::Double => return Err(mismatch("log", &x, 0, "DOUBLE")),
                        InputSpec::String if matches!(x.ty, T::Array(..)) => {
                            return Err(unsupported("concat-ws-array", "array argument to concat_ws"));
                        }
                        // Before the cast, which would hide the interval from the check below.
                        InputSpec::String if types::contains_calendar_interval(&x.ty) => {
                            return Err(unsupported("type", format!("INTERVAL in {}", self.name)));
                        }
                        InputSpec::String => T::String,
                        InputSpec::Custom => unreachable!(),
                    };
                    types::implicit_cast(x, &target, ctx)
                })
                .collect::<Result<_>>()?,
        };
        let try_eval = spark_try_eval(self.id, &a, &params, ctx);
        let child_fallible = try_eval && a.iter().any(fallible_under_try);
        // Before the binder: an unlisted binder would type-check the carrier as BINARY and
        // report a mismatch Spark does not have.
        check_calendar_interval(self, &a, &params.literals, None)?;
        // Judged on the arguments as written, and raised after the binder so that its own
        // analysis errors keep Spark's precedence.
        let unproven = check_complex_temporal(self, &a, &params.literals, None);
        let mut x = (self.bind)(self, a, params, ctx)?;
        unproven?;
        if self.id != Func::Cast && types::contains_timestamp_nanos(&x.ty) {
            return Err(unsupported("type", "nanosecond timestamp function result"));
        }
        // After binding, so analysis errors keep Spark's precedence. Placement repeats this
        // check for producers that reach the call through a column reference. A binder that
        // folded to a NULL literal is exact: `TryEval` of anything null-folded is NULL.
        if child_fallible && matches!(x.kind, Kind::Call(..)) {
            return Err(unsupported("try-eval", "subtree TRY requires recoverable engine errors"));
        }
        if try_eval {
            mark_try_eval(&mut x)?;
        }
        Ok(x)
    }
}

// `TryEval` is always nullable: its result is NULL whenever the wrapped call fails, even
// if the rewritten call (e.g. `DateAdd` for `try_add(date, int)`) has non-null inputs.
fn mark_try_eval(x: &mut Expr) -> Result<()> {
    match &mut x.kind {
        Kind::Call(b, _) => {
            Arc::make_mut(b).try_eval = true;
            x.nullable = true;
        }
        // A binder drops the call only by folding to NULL, which is also Spark's
        // `TryEval(NULL)` result and references nothing the guard would inspect.
        Kind::Lit(Literal::Null(_)) => {}
        // Anything else would silently lose the guard.
        _ => return Err(Status::internal("TryEval binder returned neither a call nor NULL")),
    }
    Ok(())
}

// Whether a `TryEval` argument can raise an error that Spark's `TryEval` would catch.
// `TRY_CAST(String AS Float/Double)` (inserted for `try_multiply`/`try_divide`) lowers to a
// non-throwing cast although `Fallibility::Conversion` conservatively tags it; only its
// input counts, so a rebind does not falsely reject it. `TRY_CAST(String AS TIMESTAMP)`
// (inserted for a timestamp difference) raises nothing but the IANA horizon refusal, which
// `TryEval` must not catch anyway.
pub(crate) fn fallible_under_try(e: &Expr) -> bool {
    if let Kind::Call(b, cargs) = &e.kind
        && b.def.id == Func::Cast
        && b.params.mode(&b.ctx) == Mode::Try
        && cargs.len() == 1
        && cargs[0].ty == T::String
        && (is_fractional(&e.ty) || e.ty == T::Timestamp)
    {
        return cargs[0].fallible();
    }
    e.fallible()
}

// Spark functions whose replacement is `TryEval(..)`: `try_add`/`try_subtract`/`try_multiply`/
// `try_divide`/`try_mod` unless both operands are numeric (`TryEval.scala`), `try_to_binary`,
// and `try_to_time` (`timeExpressions.scala`). Other TRY forms (`try_cast`, numeric `try_*`,
// `try_sum`/`try_avg`) use `EvalMode.TRY` and let argument errors propagate.
fn spark_try_eval(id: Func, a: &[Expr], params: &Params, ctx: &Ctx) -> bool {
    match id {
        Func::TryToBinary | Func::TryToTime => true,
        Func::Add | Func::Sub | Func::Mul | Func::Div | Func::Rem => {
            params.mode(ctx) == Mode::Try && !a.iter().all(|x| is_numeric(&x.ty))
        }
        _ => false,
    }
}

fn bind_convert(_: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let t = params.target.clone().ok_or_else(|| Status::internal("missing cast target"))?;
    bind_cast(a.remove(0), &t, params, ctx)
}

// Seeded draws, and every `randn` / `uniform` / `randstr`, lower to `spark.random_stream@1`
// by function id; `RANDOM_STREAM` only names that template. Unseeded `rand()` stays native.
const RANDOM_STREAM: &str = "spark_random_stream";

fn bind_rand(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let body = Fn(if params.seed.is_some() { RANDOM_STREAM } else { "random" }, vec![]);
    d.finish(a, params, T::Double, false, ctx, body, false)
}

fn bind_test(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let body = Arg(0).post(if d.id == Func::IsNull { "IS NULL" } else { "IS NOT NULL" });
    d.finish(a, params, T::Boolean, false, ctx, body, false)
}

fn bind_logic(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let nullable = a.iter().any(|x| x.nullable);
    let body = if d.id == Func::Not {
        Arg(0).op("=", Lit(Literal::Boolean(false)))
    } else {
        Arg(0).op(d.name, Arg(1))
    };
    d.finish(a, params, T::Boolean, nullable, ctx, body, false)
}

fn bind_branches(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    // Guard lists grow quadratically. Bound their total cost before allocation.
    if a.len().saturating_mul(a.len()) > 1_048_576 {
        return Err(unsupported("expansion", "conditional guard budget"));
    }
    let coalesce = d.id == Func::Coalesce;
    let is_if = d.id == Func::If;
    let implicit_else = d.id == Func::CaseWhen && a.len() % 2 == 0;
    if implicit_else {
        a.push(Expr::null(T::Null));
    }
    let last = a.len() - 1;
    let predicate = |i: usize| !coalesce && i < last && i % 2 == 0;
    let ansi = ctx.mode == Mode::Ansi;

    // Spark `If.checkInputDataTypes` (`conditionalExpressions.scala:76-88`) checks the
    // predicate BEFORE branch result types, whereas `CaseWhen.checkInputDataTypes`
    // (`conditionalExpressions.scala:191-195,211-235`) checks all branch result types BEFORE
    // checking `WHEN` predicates.
    if is_if && !matches!(a[0].ty, T::Boolean | T::Null) {
        return Err(unsupported("case-predicate", "IF predicate"));
    }

    let result_types: Vec<&T> = a
        .iter()
        .enumerate()
        .filter(|(idx, _)| !predicate(*idx) && !(implicit_else && *idx == last))
        .map(|(_, e)| &e.ty)
        .collect();

    let mut ty = T::Null;
    let mut pending_unimpl: Option<Status> = None;
    for (i, x) in a.iter().enumerate() {
        if predicate(i) {
            continue;
        }
        match common_type(&ty, &x.ty, ansi) {
            Some(t) => ty = t,
            None => match types::spark_multi_type_compat(&result_types, ansi) {
                types::SparkMultiTypeCompat::Incompatible => {
                    // For `IF(NULL, incompat1, incompat2)`, Spark's `IfTypeCoercion` does not cast
                    // the `VOID` predicate to `BOOLEAN` when branch types fail to merge, so
                    // `If.checkInputDataTypes` reports `UNEXPECTED_INPUT_TYPE` on `first` (`VOID`).
                    if is_if && a[0].ty == T::Null {
                        return Err(mismatch("if", &a[0], 0, "BOOLEAN"));
                    }
                    let fn_name = if d.id == Func::CaseWhen { "casewhen" } else { d.name };
                    let items: Vec<String> = result_types.iter().map(|t| sql_type(t)).collect();
                    let data_type = if d.id == Func::Coalesce {
                        format!("({})", items.join(" or "))
                    } else {
                        format!("[{}]", items.join(", "))
                    };
                    return Err(analysis(
                        "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
                        [format!("\"{fn_name}\""), format!("`{fn_name}`"), data_type],
                    ));
                }
                types::SparkMultiTypeCompat::Compatible => {
                    // Spark provably merges these result types (e.g. string promotion). Defer
                    // `UNIMPLEMENTED` until after `CASE WHEN` predicate checks so invalid
                    // predicates (e.g. `CASE WHEN 1 THEN 1 ELSE '1' END`) still report
                    // `UNEXPECTED_INPUT_TYPE`.
                    pending_unimpl = Some(unsupported("branch-types", "branch types"));
                    break;
                }
                types::SparkMultiTypeCompat::Unknown => {
                    // Compatibility is not proven: fail closed immediately so Pass 2 never masks
                    // a possible Spark `DATA_DIFF_TYPES` with a predicate error.
                    return Err(unsupported("branch-types", "branch types"));
                }
            },
        }
    }

    // Pass 2: Validate `CASE WHEN` predicates using 0-based branch index (`i / 2`).
    if d.id == Func::CaseWhen {
        for (i, x) in a.iter().enumerate() {
            if !predicate(i) {
                continue;
            }
            if x.ty != T::Boolean {
                return Err(mismatch("CASE condition", x, i / 2, "BOOLEAN"));
            }
        }
    }
    if let Some(err) = pending_unimpl {
        return Err(err);
    }
    for (i, x) in a.iter_mut().enumerate() {
        let target = if predicate(i) { &T::Boolean } else { &ty };
        *x = cast(std::mem::replace(x, Expr::null(T::Null)), target, ctx)?;
    }
    let (body, nullable) = if coalesce {
        (Fn("coalesce", (0..a.len()).map(Arg).collect()), a.iter().all(|x| x.nullable))
    } else {
        let mut nullable = a[last].nullable;
        let mut body = Arg(last);
        for i in (0..last).step_by(2).rev() {
            if d.id == Func::CaseWhen && matches!(a[i].kind, Kind::Lit(Literal::Boolean(true))) {
                nullable = false;
            }
            nullable |= a[i + 1].nullable;
            body = Arg(i).branch(Arg(i + 1), body);
        }
        (body, nullable)
    };
    d.finish(a, params, ty, nullable, ctx, body, false)
}

fn bind_unary(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if matches!(a[0].ty, T::YearMonthInterval(..) | T::DayTimeInterval(..)) {
        let (ty, nullable) = (a[0].ty.clone(), a[0].nullable);
        if d.id == Func::Positive {
            return d.finish(a, params, ty, nullable, ctx, Arg(0), false);
        }
        let proven_safe = match &a[0].kind {
            Kind::Lit(Literal::YearMonthInterval { months, .. }) => months.checked_neg().is_some(),
            Kind::Lit(Literal::DayTimeInterval { micros, .. }) => micros.checked_neg().is_some(),
            _ => false,
        };
        let kname = if matches!(ty, T::YearMonthInterval(..)) {
            "spark_negate_ym_interval"
        } else {
            "spark_negate_dt_interval"
        };
        return d.finish(a, params, ty, nullable, ctx, Fn(kname, vec![Arg(0)]), !proven_safe);
    }
    if d.id == Func::Positive {
        if matches!(a[0].ty, T::String | T::Null) {
            a = vec![cast(a.remove(0), &T::Double, ctx)?];
        }
        if !is_numeric(&a[0].ty) {
            return Err(mismatch("unary plus", &a[0], 0, "NUMERIC"));
        }
        let (ty, nullable) = (a[0].ty.clone(), a[0].nullable);
        return d.finish(a, params, ty, nullable, ctx, Arg(0), false);
    }

    if let Kind::Lit(Literal::Long(n)) = a[0].kind
        && let Some(v) = n.checked_neg()
    {
        return Expr::lit(Literal::Long(v));
    }
    if a[0].ty == T::String {
        a[0] = cast(take(&mut a[0]), &T::Double, ctx)?;
    }
    let ty = a[0].ty.clone();
    if ty == T::Null {
        return Err(unsupported("unary-minus", "unary minus"));
    }
    if !is_numeric(&ty) {
        return Err(analysis(
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            [
                format!("\"(- {})\"", types::spark_sql_type(&ty)),
                "first".into(),
                r#"("NUMERIC" or "INTERVAL DAY TO SECOND" or "INTERVAL YEAR TO MONTH" or "INTERVAL")"#.into(),
                format!("\"{}\"", types::spark_sql_type(&ty)),
                sql_type(&ty),
            ],
        ));
    }
    let nullable = a[0].nullable;
    let body = if is_integral(&ty) {
        integral("-", int(0), Arg(0), &ty, ctx.mode == Mode::Ansi, false)
    } else {
        Neg(Box::new(Arg(0)))
    };
    d.finish(a, params, ty, nullable, ctx, body, false)
}

fn bind_compare(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let (n, ansi) = (d.name, ctx.mode == Mode::Ansi);
    promote_decimal(&mut a, ctx)?;

    if types::contains_map(&a[0].ty) || types::contains_map(&a[1].ty) {
        let fn_name = if n == "==" { "=" } else { n };
        if types::compare_type(&a[0].ty, &a[1].ty, ansi).is_none() {
            return Err(analysis(
                "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES",
                [
                    format!("\"{fn_name}\""),
                    format!("\"{}\"", types::spark_sql_type(&a[0].ty)),
                    format!("\"{}\"", types::spark_sql_type(&a[1].ty)),
                ],
            ));
        }
        let offending = if types::contains_map(&a[0].ty) { &a[0].ty } else { &a[1].ty };
        return Err(analysis(
            "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE",
            [
                format!("\"{fn_name}\""),
                format!("`{fn_name}`"),
                format!("\"{}\"", types::spark_sql_type(offending)),
            ],
        ));
    }

    if matches!(
        (&a[0].ty, &a[1].ty),
        (T::Time(..), T::String) | (T::String, T::Time(..))
    ) {
        return Err(unsupported("type", "time vs string comparison"));
    }
    let t = match types::compare_type(&a[0].ty, &a[1].ty, ansi) {
        Some(t) => t,
        None if types::is_complex(&a[0].ty)
            || types::is_complex(&a[1].ty)
            || types::is_temporal_foundation(&a[0].ty)
            || types::is_temporal_foundation(&a[1].ty) =>
        {
            let fn_name = if n == "==" { "=" } else { n };
            return Err(analysis(
                "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES",
                [
                    format!("\"{fn_name}\""),
                    format!("\"{}\"", types::spark_sql_type(&a[0].ty)),
                    format!("\"{}\"", types::spark_sql_type(&a[1].ty)),
                ],
            ));
        }
        None => return Err(unsupported("comparison", "comparison")),
    };
    let complex_ok = if matches!(d.id, Func::Eq | Func::Ne | Func::NullSafe) {
        types::is_equatable_type(&t)
    } else {
        types::is_orderable_type(&t)
    };
    if !is_numeric(&t)
        && !matches!(
            t,
            T::Null
                | T::String
                | T::Binary
                | T::Boolean
                | T::Date
                | T::Timestamp
                | T::TimestampNtz
                | T::YearMonthInterval(..)
                | T::DayTimeInterval(..)
                | T::Time(..)
        )
        && !complex_ok
    {
        return Err(unsupported("comparison", "comparison type"));
    }
    for x in &mut a {
        *x = cast(std::mem::replace(x, Expr::null(T::Null)), &t, ctx)?
    }
    let nullable = n != "<=>" && a.iter().any(|x| x.nullable);
    let op = match n {
        "==" => "=",
        "<=>" => "IS NOT DISTINCT FROM",
        _ => n,
    };
    d.finish(a, params, T::Boolean, nullable, ctx, Arg(0).op(op, Arg(1)), false)
}

fn bind_arithmetic(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let (n, ansi) = (d.name, ctx.mode == Mode::Ansi);
    if types::is_temporal_foundation(&a[0].ty) || types::is_temporal_foundation(&a[1].ty) {
        if !ctx.time_type_enabled
            && (types::contains_time(&a[0].ty) || types::contains_time(&a[1].ty))
        {
            return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
        }
        let mode = params.mode(ctx);
        match (n, &a[0].ty, &a[1].ty) {
            ("-", T::Time(..), T::Time(..)) => {
                if mode == Mode::Try && a.iter().any(|x| x.fallible()) {
                    return Err(unsupported("try-eval", "subtree TRY requires recoverable engine errors"));
                }
                return Func::SubtractTimes.definition().bind(a, ctx);
            }
            ("-", T::Time(p), T::String) | ("-", T::String, T::Time(p)) => {
                if !ansi {
                    // Spark StringPromotionTypeCoercion promotes STRING -> DOUBLE in Legacy mode,
                    // which then fails Subtract type-check with BINARY_OP_DIFF_TYPES.
                    let fmt_side = |e: &Expr| -> String {
                        match &e.kind {
                            Kind::Lit(Literal::Time { nanos, precision }) => format!(
                                "TIME '{}'",
                                crate::spark_kernels::format_time_sql_literal(*nanos, *precision)
                            ),
                            Kind::Lit(Literal::String(s)) => s.clone(),
                            _ => types::spark_sql_type(&e.ty),
                        }
                    };
                    let sql_expr = format!("\"({} - {})\"", fmt_side(&a[0]), fmt_side(&a[1]));
                    let (lt, rt) = if matches!(a[0].ty, T::Time(_)) {
                        (sql_type(&a[0].ty), "\"DOUBLE\"".into())
                    } else {
                        ("\"DOUBLE\"".into(), sql_type(&a[1].ty))
                    };
                    return Err(analysis(
                        "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES",
                        [sql_expr, lt, rt],
                    ));
                }
                if mode == Mode::Try && a.iter().any(|x| x.fallible()) {
                    return Err(unsupported("try-eval", "subtree TRY requires recoverable engine errors"));
                }
                // Spark AnsiStringPromotionTypeCoercion promotes STRING -> exact Time(p) of the other side.
                let target_time = T::Time(*p);
                let cast_mode = (mode == Mode::Try).then_some(Mode::Try);
                if a[0].ty == T::String {
                    a[0] = Func::Cast.definition().bind_with(
                        vec![take(&mut a[0])],
                        Params { target: Some(target_time), eval_mode: cast_mode, ..Params::default() },
                        ctx,
                    )?;
                } else {
                    a[1] = Func::Cast.definition().bind_with(
                        vec![take(&mut a[1])],
                        Params { target: Some(target_time), eval_mode: cast_mode, ..Params::default() },
                        ctx,
                    )?;
                }
                return Func::SubtractTimes.definition().bind(a, ctx);
            }
            ("-", T::Time(..), T::Null) | ("-", T::Null, T::Time(..)) => {
                if mode == Mode::Try && a.iter().any(|x| x.fallible()) {
                    return Err(unsupported("try-eval", "subtree TRY requires recoverable engine errors"));
                }
                if !a[0].fallible() && !a[1].fallible() {
                    let ty = T::DayTimeInterval(crate::ir::DayTimeField::Hour, crate::ir::DayTimeField::Second);
                    return null_call(d, a, params, ctx, ty);
                }
                for x in &mut a {
                    if x.ty == T::Null {
                        *x = cast(take(x), &T::Time(6), ctx)?;
                    }
                }
                return Func::SubtractTimes.definition().bind(a, ctx);
            }
            ("+", T::Time(p), T::Null) | ("+", T::Null, T::Time(p)) => {
                if mode == Mode::Try && a.iter().any(|x| x.fallible()) {
                    return Err(unsupported("try-eval", "subtree TRY requires recoverable engine errors"));
                }
                let prec = (*p).max(6);
                if !a[0].fallible() && !a[1].fallible() {
                    return null_call(d, a, params, ctx, T::Time(prec));
                }
                // The NULL is an `INTERVAL DAY TO SECOND` (`DayTimeIntervalType.DEFAULT`).
                let i = usize::from(a[0].ty == T::Null);
                let dt = T::DayTimeInterval(crate::ir::DayTimeField::Day, crate::ir::DayTimeField::Second);
                a[1 - i] = cast(take(&mut a[1 - i]), &dt, ctx)?;
                if i == 1 {
                    a.swap(0, 1);
                }
                return finish_datetime_interval(d, a, params, ctx, T::Time(prec));
            }
            // `SubtractTimestamps(timestamp, time)` rejects its second input.
            ("-", T::Timestamp | T::TimestampNtz, T::Time(..)) => {
                let sql_expr =
                    format!("\"({} - {})\"", arg_pretty_sql(Some(0), &a[0]), arg_pretty_sql(Some(1), &a[1]));
                return Err(mismatch_sql(sql_expr, &a[1], 1, ANY_TIMESTAMP));
            }
            ("-", T::Time(..), T::Timestamp | T::TimestampNtz) => {
                let lhs_sql = match &a[0].kind {
                    Kind::Lit(Literal::Time { nanos, precision }) => {
                        format!("TIME '{}'", crate::spark_kernels::format_time_sql_literal(*nanos, *precision))
                    }
                    _ => types::spark_sql_type(&a[0].ty),
                };
                let fmt_ts = |tag: &str, y: i64, m: u32, d: u32, h: u32, min: u32, s: u32, us: u32| {
                    if us == 0 {
                        format!("{tag} '{y:04}-{m:02}-{d:02} {h:02}:{min:02}:{s:02}'")
                    } else {
                        let f = format!("{us:06}");
                        format!("{tag} '{y:04}-{m:02}-{d:02} {h:02}:{min:02}:{s:02}.{}'", f.trim_end_matches('0'))
                    }
                };
                let rhs_sql = match &a[1].kind {
                    Kind::Lit(Literal::Timestamp(us)) => {
                        let zone = crate::spark_kernels::resolve_spark_zone(&ctx.tz)
                            .unwrap_or(crate::spark_kernels::SparkZone::Fixed(0));
                        let (y, m, d, h, min, s, frac) = zone.utc_micros_to_local(*us);
                        fmt_ts("TIMESTAMP", y, m, d, h, min, s, frac)
                    }
                    Kind::Lit(Literal::TimestampNtz(us)) => {
                        let (y, m, d, h, min, s, frac) =
                            crate::spark_kernels::SparkZone::Fixed(0).utc_micros_to_local(*us);
                        fmt_ts("TIMESTAMP_NTZ", y, m, d, h, min, s, frac)
                    }
                    _ => types::spark_sql_type(&a[1].ty),
                };
                return Err(analysis(
                    "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
                    [
                        format!("\"({lhs_sql} - {rhs_sql})\""),
                        "first".into(),
                        "(\"(TIMESTAMP OR TIMESTAMP WITHOUT TIME ZONE)\" or \"(TIMESTAMP_LTZ(P) OR TIMESTAMP_NTZ(P) WITH P IN [7, 9])\")".into(),
                        format!("\"{lhs_sql}\""),
                        sql_type(&a[0].ty),
                    ],
                ));
            }
            _ => {}
        }
        let is_interval = |t: &T| matches!(t, T::YearMonthInterval(..) | T::DayTimeInterval(..));
        let is_dt_or_ts = |t: &T| matches!(t, T::Date | T::Timestamp | T::TimestampNtz);
        let is_num_or_str = |t: &T| is_numeric(t) || *t == T::String;

        // Pure ANSI INTERVAL arithmetic (+, -, *, /, DIV, try_*).
        match (n, &a[0].ty, &a[1].ty) {
            ("+" | "-", T::YearMonthInterval(..), T::YearMonthInterval(..))
            | ("+" | "-", T::DayTimeInterval(..), T::DayTimeInterval(..)) => {
                if mode == Mode::Try && a.iter().any(fallible_under_try) {
                    return Err(unsupported("try-eval", "subtree TRY requires recoverable engine errors"));
                }
                let widened = types::common_type(&a[0].ty, &a[1].ty, ansi)
                    .ok_or_else(|| Status::internal("same-family interval common_type"))?;
                for x in &mut a {
                    if x.ty != widened {
                        *x = cast(take(x), &widened, ctx)?;
                    }
                }
                let nullable = mode == Mode::Try || a[0].nullable || a[1].nullable;
                let kname = if n == "+" { "spark_interval_add" } else { "spark_interval_sub" };
                return d.finish(
                    a,
                    params,
                    widened,
                    nullable,
                    ctx,
                    Fn(kname, vec![Arg(0), Arg(1)]),
                    mode != Mode::Try,
                );
            }
            ("+" | "-", l, T::Null) | ("+" | "-", T::Null, l) if is_interval(l) => {
                if mode == Mode::Try && a.iter().any(fallible_under_try) {
                    return Err(unsupported("try-eval", "subtree TRY requires recoverable engine errors"));
                }
                let iv_ty = l.clone();
                if a.iter().any(|x| x.ty == T::Null && is_null_lit(x))
                    && !a[0].fallible()
                    && !a[1].fallible()
                {
                    return null_call(d, a, params, ctx, iv_ty);
                }
                for x in &mut a {
                    if x.ty == T::Null {
                        *x = cast(take(x), &iv_ty, ctx)?;
                    }
                }
                let kname = if n == "+" { "spark_interval_add" } else { "spark_interval_sub" };
                return d.finish(
                    a,
                    params,
                    iv_ty,
                    true,
                    ctx,
                    Fn(kname, vec![Arg(0), Arg(1)]),
                    mode != Mode::Try,
                );
            }
            ("*", l, r)
                if (is_interval(l) && (is_num_or_str(r) || *r == T::Null))
                    || ((is_num_or_str(l) || *l == T::Null) && is_interval(r)) =>
            {
                if mode == Mode::Try && a.iter().any(fallible_under_try) {
                    return Err(unsupported("try-eval", "subtree TRY requires recoverable engine errors"));
                }
                if !is_interval(&a[0].ty) {
                    a.swap(0, 1);
                }
                let ret_ty = match a[0].ty {
                    T::YearMonthInterval(..) => T::YearMonthInterval(
                        crate::ir::YearMonthField::Year,
                        crate::ir::YearMonthField::Month,
                    ),
                    T::DayTimeInterval(..) => T::DayTimeInterval(
                        crate::ir::DayTimeField::Day,
                        crate::ir::DayTimeField::Second,
                    ),
                    _ => unreachable!(),
                };
                if a[1].ty == T::String {
                    let cast_mode = (mode == Mode::Try).then_some(Mode::Try);
                    a[1] = Func::Cast.definition().bind_with(
                        vec![take(&mut a[1])],
                        Params { target: Some(T::Double), eval_mode: cast_mode, ..Params::default() },
                        ctx,
                    )?;
                } else if a[1].ty == T::Null {
                    if is_null_lit(&a[1]) && !a[0].fallible() && !a[1].fallible() {
                        return null_call(d, a, params, ctx, ret_ty);
                    }
                    a[1] = cast(take(&mut a[1]), &T::Double, ctx)?;
                }
                let nullable = mode == Mode::Try || a[0].nullable || a[1].nullable;
                return d.finish(
                    a,
                    params,
                    ret_ty,
                    nullable,
                    ctx,
                    Fn("spark_interval_mul", vec![Arg(0), Arg(1)]),
                    mode != Mode::Try,
                );
            }
            ("/", l, r) if is_interval(l) && (is_num_or_str(r) || *r == T::Null) => {
                if mode == Mode::Try && a.iter().any(fallible_under_try) {
                    return Err(unsupported("try-eval", "subtree TRY requires recoverable engine errors"));
                }
                let ret_ty = match a[0].ty {
                    T::YearMonthInterval(..) => T::YearMonthInterval(
                        crate::ir::YearMonthField::Year,
                        crate::ir::YearMonthField::Month,
                    ),
                    T::DayTimeInterval(..) => T::DayTimeInterval(
                        crate::ir::DayTimeField::Day,
                        crate::ir::DayTimeField::Second,
                    ),
                    _ => unreachable!(),
                };
                if a[1].ty == T::String {
                    let cast_mode = (mode == Mode::Try).then_some(Mode::Try);
                    a[1] = Func::Cast.definition().bind_with(
                        vec![take(&mut a[1])],
                        Params { target: Some(T::Double), eval_mode: cast_mode, ..Params::default() },
                        ctx,
                    )?;
                } else if a[1].ty == T::Null {
                    if is_null_lit(&a[1]) && !a[0].fallible() && !a[1].fallible() {
                        return null_call(d, a, params, ctx, ret_ty);
                    }
                    a[1] = cast(take(&mut a[1]), &T::Double, ctx)?;
                }
                let nullable = mode == Mode::Try || a[0].nullable || a[1].nullable;
                return d.finish(
                    a,
                    params,
                    ret_ty,
                    nullable,
                    ctx,
                    Fn("spark_interval_div", vec![Arg(0), Arg(1)]),
                    mode != Mode::Try,
                );
            }
            ("div", T::YearMonthInterval(..), T::YearMonthInterval(..))
            | ("div", T::DayTimeInterval(..), T::DayTimeInterval(..)) => {
                let widened = types::common_type(&a[0].ty, &a[1].ty, ansi)
                    .ok_or_else(|| Status::internal("same-family interval common_type"))?;
                for x in &mut a {
                    if x.ty != widened {
                        *x = cast(take(x), &widened, ctx)?;
                    }
                }
                return d.finish(
                    a,
                    params,
                    T::Long,
                    true,
                    ctx,
                    Fn("spark_interval_int_div", vec![Arg(0), Arg(1)]),
                    true,
                );
            }
            ("div", l, T::Null) | ("div", T::Null, l) if is_interval(l) => {
                let iv_ty = l.clone();
                if a.iter().any(|x| x.ty == T::Null && is_null_lit(x))
                    && !a[0].fallible()
                    && !a[1].fallible()
                {
                    return null_call(d, a, params, ctx, T::Long);
                }
                for x in &mut a {
                    if x.ty == T::Null {
                        *x = cast(take(x), &iv_ty, ctx)?;
                    }
                }
                return d.finish(
                    a,
                    params,
                    T::Long,
                    true,
                    ctx,
                    Fn("spark_interval_int_div", vec![Arg(0), Arg(1)]),
                    true,
                );
            }
            _ => {}
        }

        // Datetime ± ANSI interval (`BinaryArithmeticWithDatetimeResolver`); `interval + x`
        // commutes, `x - interval` is `x + (- interval)`.
        let addable = |x: &T, iv: &T| match (x, iv) {
            (T::Date | T::Timestamp | T::TimestampNtz, _) => is_interval(iv),
            (T::Time(..), T::DayTimeInterval(..)) => true,
            _ => false,
        };
        // `STRING ± DayTimeInterval` is `Cast(TimestampAddInterval(Cast(s AS TIMESTAMP), i) AS
        // STRING)`, which needs the unsupported TIMESTAMP -> STRING cast.
        if matches!(
            (n, &a[0].ty, &a[1].ty),
            ("+" | "-", T::String, T::DayTimeInterval(..)) | ("+", T::DayTimeInterval(..), T::String)
        ) {
            return Err(unsupported("type", format!("temporal arithmetic ({n})")));
        }
        let swapped = n == "+" && addable(&a[1].ty, &a[0].ty);
        if swapped || (matches!(n, "+" | "-") && addable(&a[0].ty, &a[1].ty)) {
            use crate::ir::DayTimeField::Day;
            if swapped {
                a.swap(0, 1);
            }
            let ret = match (&a[0].ty, &a[1].ty) {
                // `DateAdd(d, ExtractANSIIntervalDays(i))` and `DateAddYMInterval`.
                (T::Date, T::DayTimeInterval(Day, Day) | T::YearMonthInterval(..)) => T::Date,
                // `TimestampAddInterval(Cast(d AS TIMESTAMP), i)`, whatever the interval value.
                (T::Date, _) => T::Timestamp,
                (T::Time(p), T::DayTimeInterval(_, end)) => {
                    T::Time(crate::spark_kernels::time_add_interval_precision(*p, *end as u8))
                }
                (t, _) => t.clone(),
            };
            return finish_datetime_interval(d, a, params, ctx, ret);
        }
        // `sqlExpr` follows the Spark node each form is rewritten to: BinaryArithmetic,
        // SubtractDates/Timestamps, MultiplyInterval and DivideInterval parenthesize;
        // TimestampAddInterval does not.
        // By position: equal typed NULLs (`CAST(NULL ..)` and `TRY_CAST(NULL ..)`) are distinct
        // arguments with distinct names.
        let sql = |i: usize| arg_pretty_sql(Some(i), &a[i]);
        let paren_sql = |l: usize, r: usize| format!("\"({} {n} {})\"", sql(l), sql(r));
        // Spark BinaryArithmeticWithDatetimeResolver.scala:143-153 rewrites
        // `(interval - date)` to `SubtractDates(interval, date)` and
        // `(interval - timestamp[_ntz])` to `SubtractTimestamps(interval, timestamp[_ntz])`,
        // failing with UNEXPECTED_INPUT_TYPE on `first`.
        if n == "-" && is_interval(&a[0].ty) && is_dt_or_ts(&a[1].ty) {
            let required = if a[1].ty == T::Date {
                "\"DATE\""
            } else {
                "(\"(TIMESTAMP OR TIMESTAMP WITHOUT TIME ZONE)\" or \"(TIMESTAMP_LTZ(P) OR TIMESTAMP_NTZ(P) WITH P IN [7, 9])\")"
            };
            return Err(analysis(
                "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
                [
                    paren_sql(0, 1),
                    "first".into(),
                    required.into(),
                    format!("\"{}\"", sql(0)),
                    sql_type(&a[0].ty),
                ],
            ));
        }
        // Spark DateTimeOperations rewrites `(interval * x)`, `(x * interval)`, and
        // `(interval / x)` to `MultiplyInterval` / `DivideInterval`, which require `NUMERIC`
        // for the second parameter (`UNEXPECTED_INPUT_TYPE`). For `*`, Spark prioritizes
        // `YearMonthInterval` before `DayTimeInterval` (`BinaryArithmeticWithDatetimeResolver.scala:161-164`),
        // so `INTERVAL 1 DAY * INTERVAL 1 YEAR` checks `INTERVAL 1 DAY` as the invalid second parameter.
        if matches!(n, "*") && (is_interval(&a[0].ty) || is_interval(&a[1].ty))
            || matches!(n, "/") && is_interval(&a[0].ty)
        {
            let bad_idx = if matches!(n, "/") {
                1
            } else if matches!(a[0].ty, T::YearMonthInterval(..)) {
                1
            } else if matches!(a[1].ty, T::YearMonthInterval(..)) {
                0
            } else if matches!(a[0].ty, T::DayTimeInterval(..)) {
                1
            } else {
                0
            };
            return Err(analysis(
                "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
                [
                    // The interval operand always becomes the first child.
                    paren_sql(1 - bad_idx, bad_idx),
                    "second".into(),
                    "\"NUMERIC\"".into(),
                    format!("\"{}\"", sql(bad_idx)),
                    sql_type(&a[bad_idx].ty),
                ],
            ));
        }
        // Spark DateTimeOperations rewrites `(x + dt)`, `(dt + x)`, `(x - dt)` to
        // `TimestampAddInterval(x, dt)` which fails with UNEXPECTED_INPUT_TYPE on `first`.
        if matches!(
            (n, &a[0].ty, &a[1].ty),
            ("+" | "-", _, T::DayTimeInterval(..)) | ("+", T::DayTimeInterval(..), _)
        ) {
            let (bad, iv) = if matches!(a[0].ty, T::DayTimeInterval(..)) { (1, 0) } else { (0, 1) };
            // TimestampAddInterval(bad, iv); `x - iv` adds `UnaryMinus(iv)`.
            let iv_sql = if n == "-" { format!("(- {})", sql(iv)) } else { sql(iv) };
            return Err(analysis(
                "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
                [
                    format!("\"{} + {iv_sql}\"", sql(bad)),
                    "first".into(),
                    "(\"(TIMESTAMP OR TIMESTAMP WITHOUT TIME ZONE)\" or \"(TIMESTAMP_LTZ(P) OR TIMESTAMP_NTZ(P) WITH P IN [7, 9])\")".into(),
                    format!("\"{}\"", sql(bad)),
                    sql_type(&a[bad].ty),
                ],
            ));
        }
        let op_sql = if n == "pmod" {
            format!("\"pmod({}, {})\"", sql(0), sql(1))
        } else {
            paren_sql(0, 1)
        };
        if a[0].ty != a[1].ty {
            return Err(analysis(
                "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES",
                [op_sql, sql_type(&a[0].ty), sql_type(&a[1].ty)],
            ));
        }
        let expected = match n {
            "/" => r#"("DOUBLE" or "DECIMAL")"#,
            "*" | "%" | "pmod" => r#""NUMERIC""#,
            _ => r#"("NUMERIC" or "INTERVAL DAY TO SECOND" or "INTERVAL YEAR TO MONTH" or "INTERVAL")"#,
        };
        return Err(analysis(
            "DATATYPE_MISMATCH.BINARY_OP_WRONG_TYPE",
            [op_sql, expected.into(), sql_type(&a[0].ty)],
        ));
    }
    let mode = params.mode(ctx);
    if let Some(x) = bind_datetime_difference(d, &mut a, &params, ctx)? {
        return Ok(x);
    }
    promote_decimal(&mut a, ctx)?;
    // Date +/- Byte|Short|Int -> Spark DateAdd / DateSub (including try_add(date, int)).
    if n == "+" {
        match (&a[0].ty, &a[1].ty) {
            (T::Date, T::Byte | T::Short | T::Int) => {
                if mode == Mode::Try && a.iter().any(|x| x.fallible()) {
                    return Err(unsupported("try-eval", "subtree TRY requires recoverable engine errors"));
                }
                return Func::DateAdd.definition().bind(a, ctx);
            }
            (T::Byte | T::Short | T::Int, T::Date) => {
                if mode == Mode::Try && a.iter().any(|x| x.fallible()) {
                    return Err(unsupported("try-eval", "subtree TRY requires recoverable engine errors"));
                }
                a.swap(0, 1);
                return Func::DateAdd.definition().bind(a, ctx);
            }
            (T::Date, T::Float | T::Double | T::Decimal(..) | T::Long) => {
                return Err(mismatch("date_add", &a[1], 1, "(\"INT\" or \"SMALLINT\" or \"TINYINT\")"));
            }
            (T::Date, T::String) | (T::String, T::Date) => {
                let bad_idx = if a[0].ty == T::String { 0 } else { 1 };
                let input_sql = match &a[bad_idx].kind {
                    Kind::Lit(Literal::String(s)) => format!("\"{s}\""),
                    Kind::Ref(id) => format!("\"_{id}\""),
                    Kind::Call(b, _) => format!("\"{}\"", b.def.name),
                    _ => sql_type(&a[bad_idx].ty),
                };
                let actual = if ansi { "\"DATE\"" } else { "\"DOUBLE\"" };
                return Err(analysis(
                    "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
                    [
                        "\"date_add\"".into(),
                        "second".into(),
                        "(\"INT\" or \"SMALLINT\" or \"TINYINT\")".into(),
                        input_sql,
                        actual.into(),
                    ],
                ));
            }
            (T::Timestamp | T::TimestampNtz, T::String) | (T::String, T::Timestamp | T::TimestampNtz) => {
                if ansi {
                    return Err(analysis(
                        "DATATYPE_MISMATCH.BINARY_OP_WRONG_TYPE",
                        [
                            "\"(+)\"".into(),
                            "(\"NUMERIC\" or \"INTERVAL DAY TO SECOND\" or \"INTERVAL YEAR TO MONTH\" or \"INTERVAL\")".into(),
                            "\"TIMESTAMP\"".into(),
                        ],
                    ));
                } else {
                    let (left, right) = if matches!(a[0].ty, T::Timestamp | T::TimestampNtz) {
                        ("\"TIMESTAMP\"", "\"DOUBLE\"")
                    } else {
                        ("\"DOUBLE\"", "\"TIMESTAMP\"")
                    };
                    return Err(analysis(
                        "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES",
                        ["\"(+)\"".into(), left.into(), right.into()],
                    ));
                }
            }
            _ => {}
        }
    } else if n == "-" && matches!((&a[0].ty, &a[1].ty), (T::Date, T::Byte | T::Short | T::Int)) {
        if mode == Mode::Try && a.iter().any(|x| x.fallible()) {
            return Err(unsupported("try-eval", "subtree TRY requires recoverable engine errors"));
        }
        return Func::DateSub.definition().bind(a, ctx);
    }
    // Spark TryAdd/TrySubtract/TryMultiply/TryDivide/TryMod lower non-numeric operands to
    // TryEval(Op(l, r, ANSI)), which enforces ANSI type rules BEFORE NULL widening
    // (rejecting String op String and String op NULL under ANSI=true) AND catches child errors.
    if mode == Mode::Try && matches!(n, "+" | "-" | "*" | "/" | "%") {
        let str_with_str_or_null = (a[0].ty == T::String && matches!(a[1].ty, T::String | T::Null))
            || (a[1].ty == T::String && matches!(a[0].ty, T::String | T::Null));
        if ansi && str_with_str_or_null {
            let expected = match n {
                "/" => r#"("DOUBLE" or "DECIMAL")"#,
                "%" => r#""NUMERIC""#,
                _ => r#"("NUMERIC" or "INTERVAL DAY TO SECOND" or "INTERVAL YEAR TO MONTH" or "INTERVAL")"#,
            };
            return Err(analysis(
                "DATATYPE_MISMATCH.BINARY_OP_WRONG_TYPE",
                [format!("\"({n})\""), expected.into(), "\"STRING\"".into()],
            ));
        }
        if (a[0].ty == T::String || a[1].ty == T::String) && a.iter().any(|x| x.fallible()) {
            return Err(unsupported("try-eval", "subtree TRY requires recoverable engine errors"));
        }
    }
    if (n == "/" && a.iter().any(|x| x.ty == T::Null))
        || (matches!(n, "%" | "pmod") && a[0].ty == T::Null && a[1].ty == T::Null)
    {
        for x in &mut a {
            *x = cast(std::mem::replace(x, Expr::null(T::Null)), &T::Double, ctx)?;
        }
    }
    if a[0].ty == T::Null {
        let target = a[1].ty.clone();
        a[0] = cast(take(&mut a[0]), &target, ctx)?;
    }
    if a[1].ty == T::Null {
        let target = a[0].ty.clone();
        a[1] = cast(take(&mut a[1]), &target, ctx)?;
    }
    let cast_arg = |x: Expr, target: &T| -> Result<Expr> {
        if mode == Mode::Try {
            Func::Cast.definition().bind_with(
                vec![x],
                Params { target: Some(target.clone()), eval_mode: Some(Mode::Try), ..Params::default() },
                ctx,
            )
        } else {
            cast(x, target, ctx)
        }
    };
    if ansi && matches!(n, "+" | "-" | "*" | "/" | "%") {
        for i in 0..2 {
            if a[i].ty == T::String && is_integral(&a[1 - i].ty) {
                a[i] = cast_arg(a[i].clone(), &T::Long)?;
            }
        }
    }
    if mode == Mode::Try
        && matches!(n, "+" | "-" | "*" | "/" | "%")
        && (a[0].ty == T::String || a[1].ty == T::String)
        && a.iter().all(|x| is_numeric(&x.ty) || x.ty == T::String)
        && (!ansi || a.iter().any(|x| is_numeric(&x.ty)))
    {
        for x in &mut a {
            if x.ty == T::String {
                *x = cast_arg(std::mem::replace(x, Expr::null(T::Null)), &T::Double)?;
            }
        }
    }
    let (l, r) = (&a[0].ty, &a[1].ty);
    if n == "div" && (is_fractional(l) || is_fractional(r)) {
        return Err(if l == r {
            analysis(
                "DATATYPE_MISMATCH.BINARY_OP_WRONG_TYPE",
                ["DIV".into(), "integral or decimal".into(), sql_type(l)],
            )
        } else {
            analysis("DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES", ["DIV".into(), sql_type(l), sql_type(r)])
        });
    }
    let decimal = matches!(l, T::Decimal(..)) || matches!(r, T::Decimal(..));
    let op = match n {
        "pmod" => "%",
        "div" => "DIV",
        _ => n,
    };
    let t = if n == "div" && is_numeric(l) && is_numeric(r) {
        T::Long
    } else {
        types::arith_type(op, l, r, ansi)
            .ok_or_else(|| unsupported("arithmetic-operands", "arithmetic operands"))?
    };
    if !decimal || is_fractional(&t) {
        for x in &mut a {
            *x = cast(std::mem::replace(x, Expr::null(T::Null)), &t, ctx)?
        }
    }
    let mut nullable = mode == Mode::Try
        || mode == Mode::Legacy && matches!(t, T::Decimal(..))
        || a.iter().any(|x| x.nullable);
    let body = if matches!(n, "/" | "div" | "%" | "pmod") {
        // Keep proven divisors visible even after repeated operands become slots.
        if matches!(d.id, Func::Rem | Func::Pmod)
            && t == T::Long
            && let Some(arg) = a[1].call(Func::Cast)
            && let Kind::Lit(Literal::Int(v)) = arg[0].kind
        {
            a[1] = Expr::lit(Literal::Long(v.into()))?;
        }
        nullable = true;
        divide(n, &a, &t, mode)?
    } else if is_integral(&t) {
        if mode == Mode::Try {
            nullable = true;
            let wide = T::Decimal(38, 0);
            Cast(Box::new(Arg(0).cast(&wide).op(op, Arg(1).cast(&wide))), t.clone(), true)
        } else {
            integral(op, Arg(0), Arg(1), &t, mode == Mode::Ansi, true)
        }
    } else {
        Arg(0).op(op, Arg(1))
    };
    d.finish(a, params, t, nullable, ctx, body, false)
}

fn text(x: &str) -> Tpl {
    Lit(Literal::String(x.into()))
}
fn null(t: &T) -> Tpl {
    Lit(Literal::Null(t.clone()))
}
fn any_null(n: usize) -> Tpl {
    (1..n).fold(Arg(0).post("IS NULL"), |c, i| c.op("OR", Arg(i).post("IS NULL")))
}
// Spark `Literal.toString`, which `toPrettySQL` uses for every non-string literal.
pub(crate) fn literal_sql(l: &Literal) -> Result<String> {
    Ok(match l {
        Literal::Null(_) => "NULL".into(),
        // `java.math.BigDecimal.toString` switches to scientific notation below 1E-6.
        Literal::Decimal { value, scale, .. } if *scale > 6 => {
            let digits = value.unsigned_abs().to_string();
            let exponent = digits.len() as i32 - i32::from(*scale) - 1;
            if exponent < -6 {
                let point = if digits.len() > 1 { "." } else { "" };
                let sign = if *value < 0 { "-" } else { "" };
                format!("{sign}{}{point}{}E{exponent}", &digits[..1], &digits[1..])
            } else {
                types::decimal_str(*value, *scale)
            }
        }
        Literal::Double(v) => crate::spark_kernels::float_name(*v),
        Literal::Float(v) => crate::spark_kernels::float32_name(*v),
        _ => types::literal(l)?.name,
    })
}

thread_local! {
    // The analyzer's Spark `toPrettySQL` text for the arguments of the call being bound, by
    // position. Binder signatures carry no display names, and Spark renders columns by name
    // and drops implicit casts, so error parameters look the top-level arguments up here.
    static ARG_SQL: std::cell::RefCell<Vec<(Option<ArgKey>, String)>> = const { std::cell::RefCell::new(Vec::new()) };
    // The lowercase name the call was written with: Spark's `FUNC_ALIAS` (`substr`).
    static CALL_NAME: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

enum ArgKey {
    Lit(Literal),
    Ref(Id),
    With(Id),
    // Identity, not structure: a rewritten argument is a different expression.
    Call(Arc<Bound>),
}

impl ArgKey {
    fn new(x: &Expr) -> Option<Self> {
        match &x.kind {
            Kind::Lit(l) => Some(Self::Lit(l.clone())),
            Kind::Ref(id) => Some(Self::Ref(*id)),
            Kind::With(id, ..) => Some(Self::With(*id)),
            Kind::Call(b, _) => Some(Self::Call(b.clone())),
            _ => None,
        }
    }

    fn matches(&self, x: &Expr) -> bool {
        match (self, &x.kind) {
            (Self::Lit(l), Kind::Lit(m)) => l == m,
            (Self::Ref(a), Kind::Ref(b)) | (Self::With(a), Kind::With(b, ..)) => a == b,
            (Self::Call(a), Kind::Call(b, _)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// Names the arguments of one analyzer call for binder error parameters until dropped.
pub(crate) struct ArgSqlScope(Vec<(Option<ArgKey>, String)>, String);

impl ArgSqlScope {
    pub(crate) fn enter(call: &str, args: &[Expr], names: &[String]) -> Self {
        let keys = args.iter().zip(names).map(|(a, n)| (ArgKey::new(a), n.clone())).collect();
        Self(ARG_SQL.with(|s| s.replace(keys)), CALL_NAME.with(|s| s.replace(call.to_string())))
    }
}

impl Drop for ArgSqlScope {
    fn drop(&mut self) {
        ARG_SQL.with(|s| *s.borrow_mut() = std::mem::take(&mut self.0));
        CALL_NAME.with(|s| *s.borrow_mut() = std::mem::take(&mut self.1));
    }
}

// The alias of `d` the current call was written with, else its registered name.
fn called_as(d: FuncDef) -> &'static str {
    CALL_NAME.with(|s| d.aliases.iter().copied().find(|a| *a == *s.borrow()).unwrap_or(d.name))
}

// The name of `x` as argument `index` of the current call, or, without a position, the one
// name every matching argument shares (equal typed NULLs from `CAST(NULL AS INT)` and
// `TRY_CAST(NULL AS INT)` are ambiguous).
fn arg_sql(index: Option<usize>, x: &Expr) -> Option<String> {
    ARG_SQL.with(|s| {
        let s = s.borrow();
        let hit = |(k, _): &&(Option<ArgKey>, String)| k.as_ref().is_some_and(|k| k.matches(x));
        if let Some(at) = index.and_then(|i| s.get(i)).filter(|e| hit(e)) {
            return Some(at.1.clone());
        }
        let mut names = s.iter().filter(hit).map(|(_, n)| n);
        let first = names.next()?;
        names.all(|n| n == first).then(|| first.clone())
    })
}

// Spark `toPrettySQL` of argument `index` (when known) of the call being bound.
fn arg_pretty_sql(index: Option<usize>, x: &Expr) -> String {
    if let Some(name) = arg_sql(index, x) {
        return name;
    }
    match &x.kind {
        // `toPrettySQL` renders string literals unquoted.
        Kind::Lit(Literal::String(s)) => s.clone(),
        // ponytail: only error text depends on this; an unrenderable literal shows its type.
        Kind::Lit(l) => literal_sql(l).unwrap_or_else(|_| types::spark_sql_type(&x.ty)),
        Kind::Ref(id) => format!("_{id}"),
        Kind::Call(b, _) => b.def.name.to_string(),
        _ => types::spark_sql_type(&x.ty),
    }
}

pub(crate) fn expr_sql_preview(x: &Expr) -> String {
    arg_pretty_sql(None, x)
}
// Like `mismatch`, but `sqlExpr` lists every argument as Spark does.
fn mismatch_call(what: &str, args: &[Expr], index: usize, required: &str) -> Status {
    let call = args.iter().enumerate().map(|(i, x)| arg_pretty_sql(Some(i), x)).collect::<Vec<_>>().join(", ");
    mismatch_sql(format!("\"{what}({call})\""), &args[index], index, required)
}
fn mismatch(what: &str, x: &Expr, index: usize, required: &str) -> Status {
    mismatch_sql(format!("\"{what}({})\"", expr_sql_preview(x)), x, index, required)
}
fn mismatch_sql(sql_expr: String, x: &Expr, index: usize, required: &str) -> Status {
    let input = arg_pretty_sql(Some(index), x);
    let ordinal = match index {
        0 => "first".into(),
        1 => "second".into(),
        2 => "third".into(),
        _ => format!("{}th", index + 1),
    };
    // A type collection such as `("INT" or "BIGINT")` is already quoted per member.
    let required = if required.starts_with('(') { required.to_owned() } else { format!("\"{required}\"") };
    analysis(
        "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
        [
            sql_expr,
            ordinal,
            required,
            format!("\"{input}\""),
            sql_type(&x.ty),
        ],
    )
}
fn take(x: &mut Expr) -> Expr {
    std::mem::replace(x, Expr::null(T::Null))
}

/// How Spark treats the arguments of a call that is always NULL.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NullArgs {
    /// `NullPropagation` (a null-intolerant call with a NULL literal child), a `Literal(null)`
    /// replacement, or a call that never evaluates its arguments (`RoundBase.eval` with a NULL
    /// scale, see `check_null_scale`): the body reads no argument.
    Folded,
    /// The call evaluates its arguments first (`ToTimestamp.eval` for a STRING input with a
    /// NULL pattern, legacy `Cast` of a DATE to an integral type).
    Evaluated,
}

/// A call whose result is always NULL. Spark keeps the call through analysis, so unless every
/// argument is foldable, deterministic and infallible and NullPropagation derives the NULL, the
/// bound call stays: seed foldability, constant argument (`check_fallible_parts`) and aggregate
/// determinism checks still see its arguments. A `Folded` call can still fail when Spark
/// evaluates it during analysis, since `NullPropagation` only runs later. Its body reads its
/// argument when Spark evaluates it and the argument can fail; otherwise the body is a NULL
/// literal and `simplify` folds the call after analysis.
fn null_call_with(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx, ty: T, how: NullArgs) -> Result<Expr> {
    let evaluated = how == NullArgs::Evaluated;
    let inert = a.iter().all(|x| x.spark_foldable() && !x.produces_draw() && !x.fallible());
    // Only a NULL that NullPropagation derives may become a NULL literal here. Any other stays
    // a call (`propagates` is false for it): Spark folds it only in ConstantFolding, which
    // evaluates its parent's other arguments too (`(1 DIV 0) + round(1, NULL)` and
    // `(1 DIV 0) + unix_timestamp('x', NULL)` fail).
    if inert && !evaluated && propagates_def(d.id, &params) {
        return Ok(Expr::null(ty));
    }
    let body = if evaluated && !inert {
        // Every `Evaluated` call has exactly one argument.
        if a.len() != 1 {
            return Err(Status::internal("null call reads one argument"));
        }
        null_after(&ty)
    } else {
        null(&ty)
    };
    let mut x = template_call(d, a, params, ctx, ty, body)?;
    // `simplify` folds a NULL body over foldable arguments (a seed `unix_timestamp('x', NULL)`).
    if let Kind::Call(b, args) = &mut x.kind
        && is_null_body(b)
    {
        Arc::make_mut(b).foldable = args.iter().all(Expr::foldable);
    }
    Ok(x)
}

fn null_call(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx, ty: T) -> Result<Expr> {
    null_call_with(d, a, params, ctx, ty, NullArgs::Folded)
}

/// Marks a call bound with a NULL constant argument (a pattern, a position) that only
/// ConstantFolding made NULL (`IF(true, NULL, 'yyyy')`): NullPropagation cannot fold the call.
pub const CONSTANT_NULL: &str = "constant_null";

/// The functions that may be bound with a `CONSTANT_NULL` argument.
pub fn marks_constant_null(id: Func) -> bool {
    matches!(
        id,
        Func::DateFormat
            | Func::RegexpReplace
            | Func::UnixTimestamp
            | Func::ToUnixTimestamp
            | Func::ToDate
            | Func::ToTimestamp
            | Func::TryToTimestamp
    )
}

fn propagates_def(id: Func, params: &Params) -> bool {
    // `RoundBase` (`round`, `bround`, and `ceil` / `floor` with a scale) is not
    // `NullIntolerant`, nor is `GetTimestamp` / `ToUnixTimestamp` / `UnixTimestamp`, which
    // `to_date`, `to_timestamp` and `to_unix_timestamp` become.
    let round_base = matches!(id, Func::Round | Func::BRound)
        || matches!(id, Func::Ceil | Func::Floor) && !params.literals.is_empty();
    let timestamp = matches!(
        id,
        Func::ToDate | Func::ToTimestamp | Func::TryToTimestamp | Func::ToUnixTimestamp | Func::UnixTimestamp
    );
    !round_base && !timestamp && !params.options.iter().any(|(k, _)| k == CONSTANT_NULL)
}

/// Whether Spark's NullPropagation folds this call when an argument is a NULL literal, without
/// evaluating the others.
pub fn propagates(b: &Bound) -> bool {
    b.null_intolerant && propagates_def(b.def.id, &b.params)
}

/// A nullable call whose infallible `body` lowers as a template (see `lowers_by_template`).
fn template_call(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx, ty: T, body: Tpl) -> Result<Expr> {
    let mut x = d.finish(a, params, ty, true, ctx, body, false)?;
    // The body never fails (`interval div NULL` is not a `Quotient` that can).
    if let Kind::Call(b, _) = &mut x.kind {
        std::sync::Arc::make_mut(b).fallible = false;
    }
    Ok(x)
}

/// Reads the argument, then gives NULL.
fn null_after(ty: &T) -> Tpl {
    Arg(0).post("IS NULL").branch(null(ty), null(ty))
}

/// Whether a bound call is a `null_call` whose body evaluates no argument.
pub fn is_null_body(b: &Bound) -> bool {
    matches!(b.body, Tpl::Lit(Literal::Null(_)))
}

/// Whether a bound call comes from `template_call`, so it lowers by its body rather than by
/// its function (a `to_date` with a NULL pattern has no pattern to compile).
pub fn lowers_by_template(b: &Bound) -> bool {
    is_null_body(b)
        || b.inputs.len() == 1 && b.body == null_after(&b.ret)
        || matches!(b.def.id, Func::ToTimestamp | Func::TryToTimestamp) && b.body == Arg(0)
}

fn constant(params: &Params) -> Result<Option<&Literal>> {
    Ok(params.literals.first().map(|(_, l)| l))
}
// Low-order bits of an exact integer, as BigDecimal.intValue and Java
// narrowing keep them.
fn wrap(v: Tpl, t: &T) -> Tpl {
    let bits = match t {
        T::Byte => 8,
        T::Short => 16,
        T::Int => 32,
        _ => 64,
    };
    let num = |value| Lit(Literal::Decimal { value, precision: 20, scale: 0 });
    let (m, half) = (num(1i128 << bits), num(1i128 << (bits - 1)));
    v.op("%", m.clone()).op("+", m.clone()).op("+", half.clone()).op("%", m).op("-", half)
}

fn bind_abs(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    // Abs.scala: numeric or ANSI interval input, same result type; integral MIN overflows
    // under ANSI and stays MIN otherwise (Math.abs); interval MIN overflows in BOTH modes.
    if matches!(a[0].ty, T::YearMonthInterval(..) | T::DayTimeInterval(..)) {
        let (ty, nullable) = (a[0].ty.clone(), a[0].nullable);
        let proven_safe = match &a[0].kind {
            Kind::Lit(Literal::YearMonthInterval { months, .. }) => months.checked_abs().is_some(),
            Kind::Lit(Literal::DayTimeInterval { micros, .. }) => micros.checked_abs().is_some(),
            _ => false,
        };
        return d.finish(a, params, ty, nullable, ctx, Fn("spark_interval_abs", vec![Arg(0)]), !proven_safe);
    }
    if matches!(a[0].ty, T::String | T::Null) {
        a[0] = cast(take(&mut a[0]), &T::Double, ctx)?;
    }
    let ty = a[0].ty.clone();
    if !is_numeric(&ty) {
        return Err(mismatch("abs", &a[0], 0, "NUMERIC"));
    }
    let min = match ty {
        T::Byte => Some(i64::from(i8::MIN)),
        T::Short => Some(i64::from(i16::MIN)),
        T::Int => Some(i64::from(i32::MIN)),
        T::Long => Some(i64::MIN),
        _ => None,
    };
    let body = match min {
        Some(min) => {
            let at_min = if ctx.mode == Mode::Ansi { overflow("") } else { Arg(0) };
            Arg(0).op("=", Lit(Literal::Long(min))).branch(at_min, Fn("abs", vec![Arg(0)]))
        }
        None => Fn("abs", vec![Arg(0)]),
    };
    let nullable = a[0].nullable;
    d.finish(a, params, ty, nullable, ctx, body, false)
}

fn bind_round(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    // RoundBase (mathExpressions.scala): HALF_UP on the decimal value; a
    // double rounds BigDecimal.valueOf(d), its shortest decimal text.
    let scale = match constant(&params)? {
        None => Some(0),
        Some(Literal::Null(_)) => None,
        Some(Literal::Byte(n)) => Some(i32::from(*n)),
        Some(Literal::Short(n)) => Some(i32::from(*n)),
        Some(Literal::Int(n)) => Some(*n),
        Some(Literal::Long(n)) => {
            Some(i32::try_from(*n).map_err(|_| unsupported("round-scale", "scale outside int range"))?)
        }
        Some(_) => return Err(unsupported("round-scale", "non-integral scale")),
    };
    if matches!(a[0].ty, T::String | T::Null) {
        a[0] = cast(take(&mut a[0]), &T::Double, ctx)?;
    }
    let t = a[0].ty.clone();
    if !is_numeric(&t) {
        return Err(mismatch("round", &a[0], 0, "NUMERIC"));
    }
    let n = scale.unwrap_or(0);
    let ty = match t {
        T::Decimal(p, s) => {
            // i64: 1 - i32::MIN overflows i32.
            let (n, least) = (i64::from(n), i64::from(p) - i64::from(s) + 1);
            let (p, s) = if n < 0 {
                (least.max(1 - n), 0)
            } else {
                (least + n.min(i64::from(s)), n.min(i64::from(s)))
            };
            if p > 38 {
                return Err(unsupported("round-precision", "rounded decimal precision exceeds 38"));
            }
            T::Decimal(p as u8, s as i8)
        }
        _ => t.clone(),
    };
    let Some(n) = scale else {
        return null_call(d, a, params, ctx, ty);
    };
    let ansi = ctx.mode == Mode::Ansi;
    let digits = Lit(Literal::Int(n));
    let mut fallible = false;
    let body = match &t {
        i if is_integral(i) && n >= 0 => Arg(0),
        // Every bigint rounds to zero at 10^20 and beyond.
        i if is_integral(i) && n <= -20 => Arg(0).post("IS NULL").branch(null(&ty), int(0)),
        i if is_integral(i) => {
            let v = Fn("round", vec![Arg(0).cast(&T::Decimal(38, 0)), digits]);
            fallible = ansi;
            let narrowed = if ansi { checked(v, &ty, overflow("")) } else { wrap(v, &ty) };
            Arg(0).post("IS NULL").branch(null(&ty), narrowed)
        }
        // toPrecision(..., nullOnOverflow = true): overflow at the precision cap is NULL.
        // GooseDB keeps the input type, so widen before a carry can overflow it.
        T::Decimal(_, s) => {
            let wide = Arg(0).cast(&T::Decimal(38, *s));
            Cast(Box::new(Fn("round", vec![wide, digits])), ty.clone(), true)
        }
        _ => {
            if !(-15..=18).contains(&n) {
                return Err(unsupported("round-scale", "floating scale outside the exact decimal window"));
            }
            let x = Arg(0).cast(&T::Double);
            let shortest = x.clone().cast(&T::String);
            let exact = |scale: i8| {
                let rounded =
                    Fn("round", vec![shortest.clone().cast(&T::Decimal(38, scale)), digits.clone()]);
                rounded.cast(&T::String).cast(&ty)
            };
            let magnitude = Fn("abs", vec![x.clone()]);
            let below = |v: f64| magnitude.clone().op("<", Lit(Literal::Double(v)));
            if n >= 0 {
                // |x| >= 1e16 is integral. NaN and infinities fail every bound.
                // The double nearest 5e-(n+1); 5.0 * 10^-(n+1) can land one ulp above it.
                let tiny: f64 = format!("5e-{}", n + 1).parse().expect("decimal literal");
                below(1e16).branch(
                    below(tiny)
                        .branch(Lit(Literal::Double(0.0)).cast(&ty), below(1.0).branch(exact(37), exact(21))),
                    Arg(0),
                )
            } else {
                fallible = true;
                let special = magnitude
                    .clone()
                    .op("=", Lit(Literal::Double(f64::INFINITY)))
                    .op("OR", x.clone().op("=", Lit(Literal::Double(f64::NAN))));
                let beyond = special.branch(Arg(0), rejection("U-round-double-range").cast(&ty));
                Arg(0).post("IS NULL").branch(null(&ty), below(1e15).branch(exact(21), beyond))
            }
        }
    };
    d.finish(a, params, ty, true, ctx, body, fallible)
}

fn bind_log(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    // Logarithm and Log: null for a non-positive input or base; NaN is
    // positive in both Java and GooseDB ordering.
    // Spark evaluates StrictMath.log (fdlibm); the engine's ln differs in the
    // last ulp (log(3.0)), so only the E1 scalar extension can be exact.
    if !cfg!(feature = "e1") {
        return Err(unsupported("strict-math", format!("{} needs fdlibm-exact log", d.name)));
    }
    let zero = Lit(Literal::Double(0.0));
    let positive = |i| Arg(i).op(">", zero.clone());
    let ln = |i| Fn("spark_ln", vec![Arg(i)]);
    let body = if a.len() == 1 {
        positive(0).branch(ln(0), null(&T::Double))
    } else {
        positive(0).op("AND", positive(1)).branch(ln(1).op("/", ln(0)), null(&T::Double))
    };
    d.finish(a, params, T::Double, true, ctx, body, false)
}

fn bind_substring(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    // Substring.scala over UTF8String.substringSQL, in bigint arithmetic.
    if a.len() == 2 {
        a.push(Expr::lit(Literal::Int(i32::MAX))?);
    }
    // Spark `ImplicitCastInputTypes` reports the first parameter, in order, that cannot be
    // implicitly cast; `sqlExpr` renders the arguments before implicit casts.
    if !(can_implicit_cast_to_string(&a[0].ty) || a[0].ty == T::Binary) {
        return Err(mismatch_call(called_as(d), &a, 0, "(\"STRING\" or \"BINARY\")"));
    }
    if let Some(i) = (1..a.len()).find(|&i| !can_implicit_cast_to_int(&a[i].ty)) {
        return Err(mismatch_call(called_as(d), &a, i, "INT"));
    }
    if a[0].ty == T::Binary {
        return Err(unsupported("binary-substring", "binary substring"));
    }
    if a[0].ty != T::String {
        a[0] = cast(take(&mut a[0]), &T::String, ctx)?;
    }
    for x in &mut a[1..] {
        if x.ty != T::Int {
            *x = cast(take(x), &T::Int, ctx)?;
        }
    }
    let long = |t: Tpl| t.cast(&T::Long);
    let zero = Lit(Literal::Long(0));
    let one = Lit(Literal::Long(1));
    let chars = long(Fn("length", vec![Arg(0)]));
    let pos = long(Arg(1));
    let start = pos.clone().op(">", zero.clone()).branch(
        pos.clone().op("-", one.clone()),
        pos.clone().op("<", zero.clone()).branch(chars.clone().op("+", pos), zero.clone()),
    );
    let end = Fn("least", vec![start.clone().op("+", long(Arg(2))), chars]);
    let first = Fn("greatest", vec![start, zero]);
    let slice = first
        .clone()
        .op(">=", end.clone())
        .branch(text(""), Fn("substring", vec![Arg(0), first.clone().op("+", one), end.op("-", first)]));
    let body = any_null(3).branch(null(&T::String), slice);
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(a, params, T::String, nullable, ctx, body, false)
}

fn bind_concat_ws(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    // ConcatWs evaluates every child; NULL children are skipped and a NULL
    // separator gives NULL.
    let nullable = a[0].nullable;
    let body = Fn("concat_ws", (0..a.len()).map(Arg).collect());
    d.finish(a, params, T::String, nullable, ctx, body, false)
}

// GooseDB TimestampMicros stores the instant in UTC. Apply the session zone before extracting
// any local calendar component, with the checked zone rules: an IANA zone past its transition
// horizon, or a wall clock outside the `i64` range, is refused.
fn local_wall_clock(x: Expr, ctx: &Ctx) -> Result<Expr> {
    let mut params = Params::target(T::TimestampNtz);
    mark_wall_clock(&mut params);
    Func::Cast.definition().bind_with(vec![x], params, ctx)
}

/// Marks the `Cast` that [`local_wall_clock`] binds, and a call whose argument is such a wall
/// clock (`hour`, TIMESTAMP -> DATE), which rebinding may see only as a TIMESTAMP_NTZ column.
const WALL_CLOCK: &str = "wall_clock";

fn wall_clock_marked(options: &[(String, String)]) -> Result<bool> {
    match options {
        [] => Ok(false),
        [(k, _)] if k == WALL_CLOCK => Ok(true),
        _ => Err(Status::internal("invalid wall clock options")),
    }
}

fn mark_wall_clock(params: &mut Params) {
    params.options.push((WALL_CLOCK.into(), "1".into()));
}

/// Leads the options of a `Cast` that is nullable whatever its input (`to_date(DATE, fmt)`
/// outside ANSI mode), so a rebind keeps Spark's nullability and the `IS NULL` folding it
/// allows.
const FORCE_NULLABLE: &str = "nullable";

fn force_nullable_marked(params: &Params) -> bool {
    params.options.first().is_some_and(|(k, _)| k == FORCE_NULLABLE)
}

fn bind_hour(d: FuncDef, mut a: Vec<Expr>, mut params: Params, ctx: &Ctx) -> Result<Expr> {
    if matches!(a[0].ty, T::Time(..)) {
        if !ctx.time_type_enabled {
            return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
        }
        return d.finish(a, params, T::Int, true, ctx, Fn("spark_time_part", vec![Arg(0)]), false);
    }
    // Only bind instant inputs (or, when rebinding, their session-zone wall clock). Other
    // temporal coercions need their own rules.
    if a[0].ty == T::Timestamp && !matches!(ctx.tz.as_ref(), "UTC" | "Z") {
        a[0] = local_wall_clock(take(&mut a[0]), ctx)?;
        mark_wall_clock(&mut params);
    } else if a[0].ty != T::Timestamp && !(a[0].ty == T::TimestampNtz && wall_clock_marked(&params.options)?) {
        return Err(unsupported("cast-pair", "hour requires a timestamp"));
    }
    let nullable = a[0].nullable;
    let body = Fn("date_part", vec![text("hour"), Arg(0)]).cast(&T::Int);
    d.finish(a, params, T::Int, nullable, ctx, body, false)
}

fn bind_time_part_fn(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if matches!(a[0].ty, T::Time(..)) {
        if !ctx.time_type_enabled {
            return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
        }
        return d.finish(a, params, T::Int, true, ctx, Fn("spark_time_part", vec![Arg(0)]), false);
    }
    Err(unsupported("function-name", d.name))
}

fn bind_time_extract(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if !ctx.time_type_enabled {
        return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
    }
    let T::Time(p) = a[0].ty else {
        return Err(Status::internal("time_extract expected TIME"));
    };
    let field = params
        .options
        .iter()
        .find_map(|(k, v)| (k == "field").then_some(v.as_str()))
        .ok_or_else(|| Status::internal("missing time_extract field"))?;
    let ret = match field {
        "HOUR" | "MINUTE" => T::Int,
        "SECOND" => T::Decimal(2 + p, p as i8),
        _ => return Err(Status::internal("invalid time_extract field")),
    };
    d.finish(a, params, ret, true, ctx, Fn("spark_time_part", vec![Arg(0)]), false)
}

const ANY_TIMESTAMP: &str = "(\"(TIMESTAMP OR TIMESTAMP WITHOUT TIME ZONE)\" or \"(TIMESTAMP_LTZ(P) OR TIMESTAMP_NTZ(P) WITH P IN [7, 9])\")";

// Binds `spark.datetime_interval@1` over coerced operands; lowering derives the operation
// from the operand types. Spark errors are recoverable under TRY, but a session IANA zone
// can still refuse a date outside its proven transition horizon.
fn finish_datetime_interval(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx, ret: T) -> Result<Expr> {
    use crate::ir::DayTimeField::Day;
    use crate::spark_kernels::{SparkZone, resolve_spark_zone};
    let mode = params.mode(ctx);
    // `TimestampAddInterval(Cast(d AS TIMESTAMP), i)`: outside TRY the cast is its own
    // expression, so it is evaluated, and can fail, before the right operand is. Under TRY
    // the kernel casts instead, which keeps that failure recoverable.
    if mode != Mode::Try && a[0].ty == T::Date && ret == T::Timestamp {
        a[0] = cast(take(&mut a[0]), &T::Timestamp, ctx)?;
    }
    let zoned = ret == T::Timestamp || a.iter().any(|x| x.ty == T::Timestamp);
    let iana = zoned
        && matches!(
            resolve_spark_zone(&ctx.tz).ok_or_else(|| unsupported("literal-zone", "unknown session zone"))?,
            SparkZone::Iana(_)
        );
    // `DateAdd` wraps and never fails.
    let wraps = matches!((&a[0].ty, &a[1].ty), (T::Date, T::DayTimeInterval(Day, Day)));
    let fallible = !wraps && (mode != Mode::Try || iana);
    // `TimeAddInterval` is a nullable `StaticInvoke`.
    let nullable = mode == Mode::Try || matches!(ret, T::Time(_)) || a.iter().any(|x| x.nullable);
    d.finish(a, params, ret, nullable, ctx, Fn("spark_datetime_interval", vec![Arg(0), Arg(1)]), fallible)
}

// `SubtractTimestamps`, `SubtractDates` and `datetime + NULL` (whose NULL is an
// `INTERVAL DAY TO SECOND`). Returns `None` for every other operand pair.
fn bind_datetime_difference(d: FuncDef, a: &mut Vec<Expr>, params: &Params, ctx: &Ctx) -> Result<Option<Expr>> {
    use crate::ir::DayTimeField::{Day, Second};
    let (n, mode, ansi) = (d.name, params.mode(ctx), ctx.mode == Mode::Ansi);
    let is_ts = |t: &T| matches!(t, T::Timestamp | T::TimestampNtz);
    let quiet = !a[0].fallible() && !a[1].fallible();
    let coerce = |x: &mut Expr, t: &T| -> Result<()> {
        if x.ty != *t {
            // `TryEval` also recovers the implicit string cast.
            let eval_mode = (mode == Mode::Try && x.ty == T::String).then_some(Mode::Try);
            *x = Func::Cast.definition().bind_with(
                vec![take(x)],
                Params { target: Some(t.clone()), eval_mode, ..Params::default() },
                ctx,
            )?;
        }
        Ok(())
    };
    if n == "+" {
        let Some(i) = (0..2).find(|&i| {
            matches!(a[i].ty, T::Date | T::Timestamp | T::TimestampNtz) && a[1 - i].ty == T::Null
        }) else {
            return Ok(None);
        };
        let ret = if a[i].ty == T::Date { T::Timestamp } else { a[i].ty.clone() };
        if quiet {
            return Ok(Some(Expr::null(ret)));
        }
        coerce(&mut a[1 - i], &T::DayTimeInterval(Day, Second))?;
        if i == 1 {
            a.swap(0, 1);
        }
        return finish_datetime_interval(d, take_all(a), params.clone(), ctx, ret).map(Some);
    }
    if n != "-" {
        return Ok(None);
    }
    let sql_expr = format!("\"({} - {})\"", arg_pretty_sql(Some(0), &a[0]), arg_pretty_sql(Some(1), &a[1]));
    let (target, ret) = if is_ts(&a[0].ty) || is_ts(&a[1].ty) {
        // LTZ with NTZ subtracts as NTZ; DATE, NULL and (ANSI) STRING follow the timestamp side.
        let target = match (&a[0].ty, &a[1].ty) {
            (l, r) if is_ts(l) && is_ts(r) && l != r => T::TimestampNtz,
            (l, r) => if is_ts(l) { l.clone() } else { r.clone() },
        };
        for i in 0..2 {
            let ok = match a[i].ty {
                T::Timestamp | T::TimestampNtz | T::Date | T::Null => true,
                T::String => ansi,
                _ => false,
            };
            if !ok {
                return Err(mismatch_sql(sql_expr, &a[i], i, ANY_TIMESTAMP));
            }
        }
        (target, T::DayTimeInterval(Day, Second))
    } else if a[1].ty == T::Date {
        // `SubtractDates` implicitly casts a STRING or NULL left operand in both modes.
        if !matches!(a[0].ty, T::Date | T::String | T::Null) {
            return Err(mismatch_sql(sql_expr, &a[0], 0, "DATE"));
        }
        (T::Date, T::DayTimeInterval(Day, Day))
    } else if a[0].ty == T::Date && a[1].ty == T::Null {
        (T::Date, T::DayTimeInterval(Day, Day))
    } else if a[0].ty == T::Date && a[1].ty == T::String {
        if !ansi {
            // Legacy promotes the string to DOUBLE, which `DateSub` rejects.
            return Err(analysis(
                "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
                [
                    format!(
                        "\"date_sub({}, {})\"",
                        arg_pretty_sql(Some(0), &a[0]),
                        arg_pretty_sql(Some(1), &a[1])
                    ),
                    "second".into(),
                    "(\"INT\" or \"SMALLINT\" or \"TINYINT\")".into(),
                    format!("\"{}\"", arg_pretty_sql(Some(1), &a[1])),
                    "\"DOUBLE\"".into(),
                ],
            ));
        }
        (T::Date, T::DayTimeInterval(Day, Day))
    } else {
        return Ok(None);
    };
    if quiet && a.iter().any(is_null_lit) {
        return Ok(Some(Expr::null(ret)));
    }
    // Spark's `CAST(DATE AS TIMESTAMP_NTZ)` is nullable, and so is the difference built on it.
    let date_as_ntz = target == T::TimestampNtz && a.iter().any(|x| x.ty == T::Date);
    for x in a.iter_mut() {
        // Under TRY the kernel casts a DATE or the other timestamp type of a timestamp
        // difference itself, which keeps the cast recoverable. Otherwise the cast is its own
        // expression (Spark's `SubtractTimestamps(Cast(l), r)`), evaluated before a fallible
        // right operand.
        if mode == Mode::Try && is_ts(&target) && matches!(x.ty, T::Date | T::Timestamp | T::TimestampNtz) {
            continue;
        }
        coerce(x, &target)?;
    }
    let mut out = finish_datetime_interval(d, take_all(a), params.clone(), ctx, ret)?;
    out.nullable |= date_as_ntz;
    Ok(Some(out))
}

fn take_all(a: &mut Vec<Expr>) -> Vec<Expr> {
    std::mem::take(a)
}

fn bind_subtract_times(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if !ctx.time_type_enabled {
        return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
    }
    if a.len() != 2 || !matches!(a[0].ty, T::Time(..)) || !matches!(a[1].ty, T::Time(..)) {
        return Err(Status::internal("subtract_times expected two TIME operands"));
    }
    d.finish(
        a,
        params,
        T::DayTimeInterval(crate::ir::DayTimeField::Hour, crate::ir::DayTimeField::Second),
        true,
        ctx,
        Fn("spark_subtract_times", vec![Arg(0), Arg(1)]),
        false,
    )
}

/// Spark 4.3.0 `Cast` with a `TIMESTAMP_NTZ(p)` / `TIMESTAMP_LTZ(p)` side (`p` in 7..=9):
/// STRING, DATE, TIME and every timestamp type are castable (`Cast.canCast` / `canAnsiCast` /
/// `canTryCast`); any other atomic type is `CAST_WITHOUT_SUGGESTION` in every mode.
fn bind_nanos_cast(x: Expr, t: &T, params: Params, mode: Mode, ctx: &Ctx) -> Result<Expr> {
    let endpoint = |ty: &T| {
        matches!(ty, T::String | T::Date | T::Time(_) | T::Timestamp | T::TimestampNtz | T::TimestampNanos { .. })
    };
    if types::is_complex(&x.ty) || types::is_complex(t) {
        return Err(unsupported("type", "nanosecond timestamp inside complex types"));
    }
    if !(endpoint(&x.ty) && endpoint(t)) {
        return Err(analysis(
            "DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION",
            [cast_sql(&x, t, mode), sql_type(&x.ty), sql_type(t)],
        ));
    }
    if !ctx.time_type_enabled && (types::contains_time(&x.ty) || types::contains_time(t)) {
        return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
    }
    let wall = |ty: &T| !matches!(ty, T::Timestamp | T::TimestampNanos { ntz: false, .. });
    let from_string = x.ty == T::String;
    // Mirrors `spark.ts_nanos_cast` restore: a STRING parse, a zone shift and DATE -> NTZ
    // (`Math.multiplyExact`) can raise. TIME -> LTZ cannot: lowering proves CURRENT_DATE converts.
    let zoned = wall(&x.ty) != wall(t)
        && !matches!(crate::spark_kernels::resolve_spark_zone(&ctx.tz), Some(crate::spark_kernels::SparkZone::Fixed(0)));
    let fallible = from_string || (zoned && !matches!(x.ty, T::Time(_))) || x.ty == T::Date;
    // `Cast.nullable`: `forceNullable` is true only for a STRING source here; TRY_CAST is
    // nullable unless the pair is an up-cast. An overflow under TRY is NULL, so a fallible
    // up-cast stays nullable too (as for the microsecond TIMESTAMP <-> TIMESTAMP_NTZ).
    let nullable = x.nullable
        || if mode == Mode::Try { fallible || !types::can_upcast(&x.ty, t) } else { from_string };
    Func::Cast.definition().finish(
        vec![x],
        params,
        t.clone(),
        nullable,
        ctx,
        Fn("spark_ts_nanos_cast", vec![Arg(0)]),
        fallible,
    )
}

#[inline(never)]
fn bind_time_cast(x: Expr, t: &T, params: Params, mode: Mode, ctx: &Ctx) -> Result<Expr> {
    let ansi = mode == Mode::Ansi;
    match (&x.ty, t) {
        (T::Time(_), T::Time(_)) => {
            // Spark Cast.scala:773-782 + UpCastRule.scala: TIME(p1) -> TIME(p2) with
            // p1 != p2 is not an upcast in Cast.canUpCast, so TRY_CAST is nullable.
            let nullable = x.nullable || mode == Mode::Try;
            Func::Cast
                .definition()
                .finish(vec![x], params, t.clone(), nullable, ctx, Arg(0), false)
        }
        (T::String, T::Time(p)) => {
            if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(t.clone()));
            }
            if let Kind::Lit(Literal::String(s)) = &x.kind
                && let Some(nanos) = crate::spark_kernels::parse_spark_time_str(s)
            {
                let truncated = crate::spark_kernels::truncate_time_to_precision(nanos, *p);
                return Ok(Expr {
                    kind: Kind::Lit(Literal::Time { nanos: truncated, precision: *p }),
                    ty: T::Time(*p),
                    nullable: true,
                });
            }
            Func::Cast.definition().finish(
                vec![x],
                params,
                t.clone(),
                true,
                ctx,
                Fn("spark_cast_str_to_time", vec![Arg(0)]),
                ansi,
            )
        }
        (T::Time(_), T::String) => {
            if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(t.clone()));
            }
            let nullable = x.nullable;
            Func::Cast.definition().finish(
                vec![x],
                params,
                t.clone(),
                nullable,
                ctx,
                Fn("spark_cast_time_to_str", vec![Arg(0)]),
                false,
            )
        }
        (T::Time(_), T::Byte | T::Short | T::Int | T::Long) => {
            if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(t.clone()));
            }
            let can_overflow = matches!(t, T::Byte | T::Short);
            let nullable = x.nullable || can_overflow || mode == Mode::Try;
            Func::Cast.definition().finish(
                vec![x],
                params,
                t.clone(),
                nullable,
                ctx,
                Fn("spark_cast_time_to_int", vec![Arg(0)]),
                ansi && can_overflow,
            )
        }
        (T::Time(_), T::Decimal(..)) => {
            if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(t.clone()));
            }
            Func::Cast.definition().finish(
                vec![x],
                params,
                t.clone(),
                true,
                ctx,
                Fn("spark_cast_time_to_decimal", vec![Arg(0)]),
                ansi,
            )
        }
        (T::Time(_), T::Timestamp | T::TimestampNtz) => {
            if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(t.clone()));
            }
            let nullable = x.nullable || mode == Mode::Try;
            Func::Cast.definition().finish(
                vec![x],
                params,
                t.clone(),
                nullable,
                ctx,
                Fn("spark_cast_time_to_ts", vec![Arg(0)]),
                false,
            )
        }
        (T::Timestamp | T::TimestampNtz, T::Time(_)) => {
            if matches!(x.kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(t.clone()));
            }
            let nullable = x.nullable || mode == Mode::Try;
            let fallible = x.ty == T::Timestamp
                && matches!(
                    crate::spark_kernels::resolve_spark_zone(&ctx.tz),
                    Some(crate::spark_kernels::SparkZone::Iana(_))
                );
            Func::Cast.definition().finish(
                vec![x],
                params,
                t.clone(),
                nullable,
                ctx,
                Fn("spark_cast_ts_to_time", vec![Arg(0)]),
                fallible,
            )
        }
        _ => {
            let src_sql = match &x.kind {
                Kind::Lit(Literal::Time { nanos, precision }) => format!(
                    "TIME '{}'",
                    crate::spark_kernels::format_time_sql_literal(*nanos, *precision)
                ),
                Kind::Lit(Literal::Date(days)) => format!("DATE '{}'", types::civil_date(i64::from(*days))),
                Kind::Lit(Literal::Boolean(v)) => v.to_string(),
                Kind::Lit(Literal::Byte(v)) => v.to_string(),
                Kind::Lit(Literal::Short(v)) => v.to_string(),
                Kind::Lit(Literal::Int(v)) => v.to_string(),
                Kind::Lit(Literal::Long(v)) => v.to_string(),
                Kind::Lit(Literal::Float(v)) => crate::spark_kernels::float32_name(*v),
                Kind::Lit(Literal::Double(v)) => {
                    crate::spark_kernels::float_name(*v)
                }
                _ => types::spark_sql_type(&x.ty),
            };
            let op = if mode == Mode::Try { "TRY_CAST" } else { "CAST" };
            let cast_sql = format!("\"{op}({src_sql} AS {})\"", types::spark_sql_type(t));
            Err(analysis(
                "DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION",
                [cast_sql, sql_type(&x.ty), sql_type(t)],
            ))
        }
    }
}

fn bind_make_time(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if !ctx.time_type_enabled {
        return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
    }
    // Spark MakeTime extends ImplicitCastInputTypes(Int, Int, Decimal(16, 6)).
    for i in 0..2 {
        if !(a[i].ty == T::Null || is_numeric(&a[i].ty) || a[i].ty == T::String) {
            return Err(mismatch(d.name, &a[i], i, "INT"));
        }
    }
    if !(a[2].ty == T::Null || is_numeric(&a[2].ty) || a[2].ty == T::String) {
        return Err(mismatch(d.name, &a[2], 2, "DECIMAL(16,6)"));
    }
    if a.iter().any(|x| x.ty == T::Null) && a.iter().all(|x| !x.fallible()) {
        return null_call(d, a, params, ctx, T::Time(6));
    }
    for i in 0..2 {
        if a[i].ty != T::Int {
            a[i] = cast(take(&mut a[i]), &T::Int, ctx)?;
        }
    }
    if is_fractional(&a[2].ty) {
        if a[2].ty != T::Double {
            a[2] = cast(take(&mut a[2]), &T::Double, ctx)?;
        }
    } else if a[2].ty != T::Decimal(16, 6) {
        a[2] = cast(take(&mut a[2]), &T::Decimal(16, 6), ctx)?;
    }
    d.finish(
        a,
        params,
        T::Time(6),
        true,
        ctx,
        Fn("spark_make_time", vec![Arg(0), Arg(1), Arg(2)]),
        true,
    )
}

fn bind_time_trunc(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if !ctx.time_type_enabled {
        return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
    }
    if a[0].ty != T::Null && a[0].ty != T::String {
        if !can_implicit_cast_to_string(&a[0].ty) {
            return Err(mismatch(d.name, &a[0], 0, "STRING"));
        }
        a[0] = cast(take(&mut a[0]), &T::String, ctx)?;
    }
    let ret = match a[1].ty {
        T::Time(p) => T::Time(p),
        T::String => {
            a[1] = cast(take(&mut a[1]), &T::Time(6), ctx)?;
            T::Time(6)
        }
        T::Timestamp | T::TimestampNtz | T::Date if ctx.mode == Mode::Ansi => {
            a[1] = cast(take(&mut a[1]), &T::Time(6), ctx)?;
            T::Time(6)
        }
        T::Null => T::Time(6),
        _ => return Err(mismatch(d.name, &a[1], 1, "TIME")),
    };
    if (a[0].ty == T::Null || a[1].ty == T::Null) && a.iter().all(|x| !x.fallible()) {
        return null_call(d, a, params, ctx, ret);
    }
    if a[0].ty == T::Null {
        a[0] = cast(take(&mut a[0]), &T::String, ctx)?;
    }
    if a[1].ty == T::Null {
        a[1] = cast(take(&mut a[1]), &T::Time(6), ctx)?;
    }
    d.finish(a, params, ret, true, ctx, Fn("spark_time_trunc", vec![Arg(0), Arg(1)]), true)
}

fn bind_time_diff(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if !ctx.time_type_enabled {
        return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
    }
    if a[0].ty != T::Null && a[0].ty != T::String {
        if !can_implicit_cast_to_string(&a[0].ty) {
            return Err(mismatch(d.name, &a[0], 0, "STRING"));
        }
        a[0] = cast(take(&mut a[0]), &T::String, ctx)?;
    }
    for i in 1..=2 {
        match a[i].ty {
            T::Time(_) | T::Null => {}
            T::String => {
                a[i] = cast(take(&mut a[i]), &T::Time(6), ctx)?;
            }
            T::Timestamp | T::TimestampNtz | T::Date if ctx.mode == Mode::Ansi => {
                a[i] = cast(take(&mut a[i]), &T::Time(6), ctx)?;
            }
            _ => return Err(mismatch(d.name, &a[i], i, "TIME")),
        }
    }
    if a.iter().any(|x| x.ty == T::Null) && a.iter().all(|x| !x.fallible()) {
        return null_call(d, a, params, ctx, T::Long);
    }
    if a[0].ty == T::Null {
        a[0] = cast(take(&mut a[0]), &T::String, ctx)?;
    }
    for i in 1..=2 {
        if a[i].ty == T::Null {
            a[i] = cast(take(&mut a[i]), &T::Time(6), ctx)?;
        }
    }
    d.finish(
        a,
        params,
        T::Long,
        true,
        ctx,
        Fn("spark_time_diff", vec![Arg(0), Arg(1), Arg(2)]),
        true,
    )
}

fn bind_time_from_units(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if !ctx.time_type_enabled {
        return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
    }
    let is_seconds = d.id == Func::TimeFromSeconds;
    // Spark TimeFromBase extends ExpectsInputTypes (not ImplicitCastInputTypes):
    // TypeCoercionHelper.scala:654-663 replaces bare NullType (even raise_error) with typed NULL.
    if a[0].ty == T::Null {
        return Ok(Expr::null(T::Time(6)));
    } else if is_seconds {
        if is_integral(&a[0].ty) {
            if a[0].ty != T::Long {
                a[0] = cast(take(&mut a[0]), &T::Long, ctx)?;
            }
        } else if is_fractional(&a[0].ty) {
            if a[0].ty != T::Double {
                a[0] = cast(take(&mut a[0]), &T::Double, ctx)?;
            }
        } else if !matches!(a[0].ty, T::Decimal(..)) {
            return Err(mismatch(d.name, &a[0], 0, "NUMERIC"));
        }
    } else if is_integral(&a[0].ty) {
        if a[0].ty != T::Long {
            a[0] = cast(take(&mut a[0]), &T::Long, ctx)?;
        }
    } else {
        return Err(mismatch(d.name, &a[0], 0, "INTEGRAL"));
    }
    d.finish(a, params, T::Time(6), true, ctx, Fn("spark_time_from_units", vec![Arg(0)]), true)
}

fn bind_time_to_units(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if !ctx.time_type_enabled {
        return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
    }
    let ret = if d.id == Func::TimeToSeconds { T::Decimal(14, 6) } else { T::Long };
    // Spark TimeToBase extends ExpectsInputTypes (not ImplicitCastInputTypes):
    // bare NullType is replaced with typed NULL before evaluation.
    if a[0].ty == T::Null {
        return Ok(Expr::null(ret));
    } else if !matches!(a[0].ty, T::Time(..)) {
        return Err(mismatch(d.name, &a[0], 0, "TIME"));
    }
    let tpl = if d.id == Func::TimeToSeconds {
        Fn("spark_time_to_seconds", vec![Arg(0)])
    } else {
        Fn("spark_time_to_units", vec![Arg(0)])
    };
    d.finish(a, params, ret, true, ctx, tpl, false)
}

fn bind_to_time(d: FuncDef, mut a: Vec<Expr>, mut params: Params, ctx: &Ctx) -> Result<Expr> {
    if !ctx.time_type_enabled {
        return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
    }
    if !(1..=2).contains(&a.len()) {
        return Err(plain_analysis(
            "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
            [
                format!("`{}`", d.name),
                "[1, 2]".into(),
                a.len().to_string(),
                "https://spark.apache.org/docs/latest".into(),
            ],
        ));
    }
    let is_try = d.id == Func::TryToTime;
    if !matches!(a[0].ty, T::String | T::Null) {
        return Err(mismatch("to_time", &a[0], 0, "STRING"));
    }
    if a.len() == 2 && !matches!(a[1].ty, T::String | T::Null) {
        return Err(mismatch("to_time", &a[1], 1, "STRING"));
    }
    // Spark ToTime extends ExpectsInputTypes (not ImplicitCastInputTypes):
    // bare NullType in either child is replaced by typed NULL before evaluation / TryEval.
    if a[0].ty == T::Null || (a.len() == 2 && a[1].ty == T::Null) {
        for x in &mut a {
            if x.ty == T::Null {
                *x = Expr::null(T::String);
            }
        }
        return null_call(d, a, params, ctx, T::Time(6));
    }
    // Spark TryToTime wraps ToTime in TryEval(ToTime(...)), covering fallible child expressions.
    if is_try && a.iter().any(|x| x.fallible()) {
        return Err(unsupported("try-eval", "subtree TRY requires recoverable engine errors"));
    }
    if a.len() == 2 {
        if let Kind::Lit(Literal::String(fmt)) = &a[1].kind {
            let fmt = fmt.clone();
            match crate::spark_kernels::compile_dt_pattern(&fmt, true) {
                Ok(compiled) => {
                    if !crate::spark_kernels::time_pattern_supported(&compiled) {
                        return Err(unsupported(
                            "datetime-pattern",
                            format!("unsupported to_time pattern {fmt:?}"),
                        ));
                    }
                }
                Err(crate::spark_kernels::PatternError::UnsupportedLength) => {
                    return Err(crate::spark_kernels::PatternError::UnsupportedLength.into_status());
                }
                // Defer Spark invalid-pattern errors to evaluation time so branch short-circuiting
                // (e.g., `IF(false, to_time(..., 'bad_fmt'), ...)`) matches Spark 4.3.0.
                Err(_) => {}
            }
            let encoded = crate::spark_kernels::ToTimePayload {
                pattern: Some(fmt.clone()),
                is_try,
            }
            .encode()
            .map_err(Status::internal)?;
            if encoded.len() > 4096 {
                return Err(unsupported(
                    "datetime-pattern",
                    "to_time serialized payload exceeds 4096 bytes",
                ));
            }
            a.pop();
            params.options.push(("pattern".into(), fmt));
            return d.finish(
                a,
                params,
                T::Time(6),
                true,
                ctx,
                Fn("spark_to_time", vec![Arg(0)]),
                !is_try,
            );
        }
        return d.finish(
            a,
            params,
            T::Time(6),
            true,
            ctx,
            Fn("spark_to_time", vec![Arg(0), Arg(1)]),
            true,
        );
    }
    d.finish(a, params, T::Time(6), true, ctx, Fn("spark_to_time", vec![Arg(0)]), !is_try)
}

fn check_parse_dt_payload_size(
    fmt: &str,
    ansi: bool,
    is_try: bool,
    tz: &str,
    return_kind: crate::spark_kernels::ParseDtReturnKind,
    suggestion_func: &str,
) -> Result<()> {
    let encoded = crate::spark_kernels::ParseDtPatternPayload {
        pattern: fmt.to_owned(),
        ansi,
        is_try,
        tz: tz.to_owned(),
        return_kind,
        suggestion_func: suggestion_func.to_owned(),
    }
    .encode()
    .map_err(Status::internal)?;
    if encoded.len() > 4096 {
        return Err(unsupported(
            "datetime-pattern",
            "datetime pattern serialized payload exceeds 4096 bytes",
        ));
    }
    Ok(())
}

fn bind_to_date(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    // ParseToDate: Cast(GetTimestamp(s, fmt), DateType). The kernel takes the parsed
    // instant back to its local date in the session zone (a gap can move it).
    if a[0].ty == T::Date && !params.literals.is_empty() {
        // `GetTimestamp` ignores the pattern, even NULL, for a DATE and applies `daysToMicros`:
        // the date's first instant, whose `long overflow` and gap shift (`Pacific/Apia`
        // 2011-12-30 is 2011-12-31) the DATE -> TIMESTAMP -> DATE casts reproduce.
        let ts = cast(a.remove(0), &T::Timestamp, ctx)?;
        // `ToTimestamp.nullable`: `if (failOnError) children.exists(_.nullable) else true`.
        let mut cast_params = Params::target(T::Date);
        if ctx.mode != Mode::Ansi || matches!(constant(&params)?, Some(Literal::Null(_))) {
            cast_params.options.push((FORCE_NULLABLE.into(), "1".into()));
        }
        return Func::Cast.definition().bind_with(vec![ts], cast_params, ctx);
    }
    let fmt = match constant(&params)? {
        None => return cast(a.remove(0), &T::Date, ctx),
        Some(Literal::String(f)) => Some(f.clone()),
        Some(Literal::Null(_)) => None,
        Some(_) => return Err(unsupported("datetime-pattern", "non-string pattern")),
    };
    // `GetTimestamp` reads the pattern only for a STRING input, after evaluating it.
    match a[0].ty {
        T::String => {}
        T::Null => {}
        _ => return Err(unsupported("to-date-input", "to_date input type")),
    }
    // `GetTimestamp` is not null-intolerant: a NULL input stays a call too.
    let Some(fmt) = fmt.filter(|_| a[0].ty != T::Null) else {
        return null_call_with(d, a, params, ctx, T::Date, NullArgs::Evaluated);
    };
    // Validate Spark DateTimeFormatter pattern rules first (including SparkUpgradeException).
    let compiled = crate::spark_kernels::compile_dt_pattern(&fmt, true).map_err(|e| e.into_status())?;
    if compiled.has_zone
        || crate::spark_kernels::has_unsupported_dt_field(&compiled)
        || crate::spark_kernels::has_era_field(&compiled)
    {
        return Err(unsupported("datetime-pattern", "unsupported to_date pattern field"));
    }
    let ansi = ctx.mode == Mode::Ansi;
    check_parse_dt_payload_size(
        &fmt,
        ansi,
        false,
        &ctx.tz,
        crate::spark_kernels::ParseDtReturnKind::Date,
        "`try_to_date`",
    )?;
    let nullable = !ansi || a[0].nullable;
    // `long overflow` and the zone and pattern refusals are raised in every mode.
    d.finish(a, params, T::Date, nullable, ctx, Fn("spark_parse_dt_pattern", vec![Arg(0)]), true)
}

fn bind_to_timestamp(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let is_try = d.id == Func::TryToTimestamp;
    let fmt = match constant(&params)? {
        None => {
            if a[0].ty == T::Null {
                return Ok(Expr::null(T::Timestamp));
            }
            if a[0].ty == T::Timestamp {
                return Ok(a.remove(0));
            }
            if is_numeric(&a[0].ty) {
                return Err(unsupported("literal-zone", "numeric to_timestamp depends on session timezone"));
            }
            if !matches!(a[0].ty, T::String | T::Date | T::TimestampNtz) {
                return Err(mismatch(d.name, &a[0], 0, "STRING"));
            }
            return Func::Cast.definition().bind_with(
                vec![a.remove(0)],
                Params {
                    target: Some(T::Timestamp),
                    eval_mode: is_try.then_some(Mode::Try),
                    ..Params::default()
                },
                ctx,
            );
        }
        Some(Literal::String(f)) => f.clone(),
        // `GetTimestamp` reads the pattern only for a STRING input, after evaluating it.
        Some(Literal::Null(_)) => {
            return match a[0].ty {
                // `GetTimestamp` is nullable with a NULL pattern child.
                T::Timestamp => template_call(d, a, params, ctx, T::Timestamp, Arg(0)),
                T::String | T::Null => null_call_with(d, a, params, ctx, T::Timestamp, NullArgs::Evaluated),
                _ => Err(unsupported("to-date-input", "to_timestamp input type with a NULL pattern")),
            };
        }
        Some(_) => return Err(unsupported("datetime-pattern", "non-string pattern")),
    };
    let compiled = crate::spark_kernels::compile_dt_pattern(&fmt, true).map_err(|e| e.into_status())?;
    if crate::spark_kernels::has_unsupported_dt_field(&compiled) || crate::spark_kernels::has_era_field(&compiled) {
        return Err(unsupported("datetime-pattern", "unsupported to_timestamp pattern field"));
    }
    if a[0].ty == T::Null {
        // As in `unix_timestamp`: `GetTimestamp` is not null-intolerant.
        a[0] = Expr::null(T::Null);
        return null_call(d, a, params, ctx, T::Timestamp);
    }
    if a[0].ty == T::Timestamp {
        return Ok(a.remove(0));
    }
    if a[0].ty != T::String {
        return Err(mismatch(d.name, &a[0], 0, "STRING"));
    }
    if crate::spark_kernels::has_multiple_parse_zones(&compiled) {
        return Err(unsupported("datetime-pattern", "to_timestamp pattern with more than one zone field"));
    }
    if crate::spark_kernels::has_unsupported_parse_zone(&compiled) {
        return Err(unsupported("literal-zone", "to_timestamp with full timezone name pattern 'zzzz'"));
    }
    let ansi = ctx.mode == Mode::Ansi && !is_try;
    check_parse_dt_payload_size(
        &fmt,
        ansi,
        is_try,
        &ctx.tz,
        crate::spark_kernels::ParseDtReturnKind::Timestamp,
        "`try_to_timestamp`",
    )?;
    let nullable = !ansi || a[0].nullable;
    // `long overflow` and the zone refusals are raised in every mode, TRY included.
    d.finish(a, params, T::Timestamp, nullable, ctx, Fn("spark_parse_dt_pattern", vec![Arg(0)]), true)
}

/// `ToTimestamp.nullable`: any child under ANSI (the pattern is one, as it was before the
/// optimizer folded it), always otherwise.
fn date_input_nullable(x: &Expr, params: &Params, ctx: &Ctx) -> bool {
    ctx.mode != Mode::Ansi
        || x.nullable
        || matches!(params.literals.first(), Some((_, Literal::Null(_))))
        || params.options.iter().any(|(k, _)| k == "nullable_pattern")
}

fn bind_unix_timestamp(d: FuncDef, mut a: Vec<Expr>, mut params: Params, ctx: &Ctx) -> Result<Expr> {
    if a.is_empty() {
        return Expr::lit(Literal::Long(ctx.now.div_euclid(1_000_000)));
    }
    if a[0].ty == T::Null {
        // `ExpectsInputTypes` replaces the NULL input with a literal, and the call stays:
        // `UnixTimestamp` is not null-intolerant.
        a[0] = Expr::null(T::Null);
        return null_call(d, a, params, ctx, T::Long);
    }
    // Spark UnixTimestamp ignores the format argument (even NULL) when input is Date or Timestamp.
    // `ToTimestamp.eval` divides the epoch microseconds of either timestamp type, so a
    // TIMESTAMP_NTZ reads its wall clock as UTC.
    if matches!(a[0].ty, T::Timestamp | T::TimestampNtz) {
        let nullable = date_input_nullable(&a[0], &params, ctx);
        return d.finish(
            a,
            params,
            T::Long,
            nullable,
            ctx,
            Fn("spark_unix_ts_trunc", vec![Arg(0)]),
            false,
        );
    }
    if a[0].ty == T::Date {
        a[0] = cast(take(&mut a[0]), &T::Timestamp, ctx)?;
        let nullable = date_input_nullable(&a[0], &params, ctx);
        return d.finish(
            a,
            params,
            T::Long,
            nullable,
            ctx,
            Fn("spark_unix_ts_trunc", vec![Arg(0)]),
            false,
        );
    }
    let fmt = match constant(&params)? {
        None => {
            params.literals.push((1, Literal::String("yyyy-MM-dd HH:mm:ss".into())));
            "yyyy-MM-dd HH:mm:ss".to_string()
        }
        Some(Literal::String(f)) => f.clone(),
        // Evaluated first, then the NULL pattern gives NULL.
        Some(Literal::Null(_)) if a[0].ty == T::String => {
            return null_call_with(d, a, params, ctx, T::Long, NullArgs::Evaluated);
        }
        Some(Literal::Null(_)) => return Err(pattern_input_mismatch(d.name, &a[0], &params, UNIX_TS_INPUT)),
        Some(_) => return Err(unsupported("datetime-pattern", "non-string pattern")),
    };
    let compiled = crate::spark_kernels::compile_dt_pattern(&fmt, true).map_err(|e| e.into_status())?;
    if a[0].ty != T::String {
        return Err(pattern_input_mismatch(d.name, &a[0], &params, UNIX_TS_INPUT));
    }
    // An era refusal takes precedence over the zone one, as in `to_timestamp` and `to_date`.
    if crate::spark_kernels::has_era_field(&compiled) {
        return Err(unsupported("datetime-pattern", "unsupported unix_timestamp pattern field"));
    }
    if compiled.has_zone {
        return Err(unsupported("literal-zone", "unix_timestamp with timezone specifier"));
    }
    if crate::spark_kernels::has_unsupported_dt_field(&compiled) {
        return Err(unsupported("datetime-pattern", "unsupported unix_timestamp pattern field"));
    }
    let ansi = ctx.mode == Mode::Ansi;
    check_parse_dt_payload_size(
        &fmt,
        ansi,
        false,
        &ctx.tz,
        crate::spark_kernels::ParseDtReturnKind::UnixSeconds,
        "`try_to_timestamp`",
    )?;
    let nullable = date_input_nullable(&a[0], &params, ctx);
    // `long overflow` and the zone and pattern refusals are raised in every mode.
    d.finish(a, params, T::Long, nullable, ctx, Fn("spark_parse_dt_pattern", vec![Arg(0)]), true)
}

const UNIX_TS_INPUT: &str = "(\"STRING\" or \"DATE\" or \"TIMESTAMP\" or \"TIMESTAMP_NTZ\" or \"(TIMESTAMP_LTZ(P) OR TIMESTAMP_NTZ(P) WITH P IN [7, 9])\")";
const DATE_FORMAT_INPUT: &str = "(\"TIMESTAMP\" or \"TIME\" or \"(TIMESTAMP_LTZ(P) OR TIMESTAMP_NTZ(P) WITH P IN [7, 9])\")";

/// An input type error of a call whose pattern `extract` moved into `params`: `sqlExpr` still
/// lists the pattern, as Spark's does.
fn pattern_input_mismatch(what: &str, input: &Expr, params: &Params, required: &str) -> Status {
    let mut args = vec![input.clone()];
    if let Some((_, l)) = params.literals.first() {
        match Expr::lit(l.clone()) {
            Ok(x) => args.push(x),
            Err(e) => return e,
        }
    }
    mismatch_call(what, &args, 0, required)
}

fn bind_date_format(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let fmt = match constant(&params)? {
        Some(Literal::String(f)) => f.clone(),
        // `ImplicitCastInputTypes` checks the input and casts a STRING to TIMESTAMP before
        // the NULL pattern can fold the call, and a constant argument check evaluates that cast.
        Some(Literal::Null(_)) => {
            match a[0].ty {
                // A literal that converts in the session zone cannot fail, and the pattern
                // ignores the value. The zone matters: a wall clock near the range's end
                // overflows in one zone and not in another.
                T::String
                    if matches!(&a[0].kind, Kind::Lit(Literal::String(s))
                        if crate::spark_kernels::resolve_spark_zone(&ctx.tz).is_some_and(|z| {
                            matches!(crate::spark_kernels::parse_spark_timestamp_str_checked(s, z, Ok(ctx.now)), Ok(Some(_)))
                        })) => {}
                T::String => a[0] = cast(take(&mut a[0]), &T::Timestamp, ctx)?,
                T::Null | T::Date | T::Timestamp | T::TimestampNtz | T::Time(..) => {}
                _ => return Err(pattern_input_mismatch(d.name, &a[0], &params, DATE_FORMAT_INPUT)),
            }
            return null_call(d, a, params, ctx, T::String);
        }
        _ => return Err(unsupported("datetime-pattern", "non-string date_format pattern")),
    };
    let compiled = crate::spark_kernels::compile_dt_pattern(&fmt, false);
    if matches!(compiled, Err(crate::spark_kernels::PatternError::UnsupportedLength)) {
        return Err(crate::spark_kernels::PatternError::UnsupportedLength.into_status());
    }
    if a[0].ty == T::Null {
        if is_null_lit(&a[0]) {
            return Ok(Expr::null(T::String));
        }
        // Any other NULL input (`IF(true, NULL, NULL)`, a column) folds only in ConstantFolding
        // or at run time, so the call stays.
        if !a[0].fallible() {
            let mut params = params;
            if !params.options.iter().any(|(k, _)| k == CONSTANT_NULL) {
                params.options.push((CONSTANT_NULL.into(), "1".into()));
            }
            return null_call(d, a, params, ctx, T::String);
        }
        // Cast fallible NullType via String -> Timestamp so physical Int32 -> Utf8 ->
        // spark_cast_str_to_timestamp evaluates the child without hitting Int32 -> TimestampMicros.
        a[0] = cast(take(&mut a[0]), &T::String, ctx)?;
    }
    if matches!(a[0].ty, T::Time(..)) {
        if let Ok(ref c) = compiled
            && !crate::spark_kernels::time_pattern_supported(c)
        {
            return Err(unsupported("datetime-pattern", "unsupported time date_format pattern"));
        }
        if compiled.is_ok() {
            let encoded = crate::spark_kernels::TimeFormatPayload {
                pattern: fmt.clone(),
                err: None,
            }
            .encode()
            .map_err(Status::internal)?;
            if encoded.len() > 4096 {
                return Err(unsupported(
                    "datetime-pattern",
                    "time_format serialized payload exceeds 4096 bytes",
                ));
            }
        }
        let nullable = a[0].nullable;
        let fallible = compiled.is_err();
        return d.finish(a, params, T::String, nullable, ctx, Fn("spark_time_format", vec![Arg(0)]), fallible);
    }
    if compiled.as_ref().is_ok_and(crate::spark_kernels::has_unsupported_format_zone) {
        return Err(unsupported("literal-zone", "date_format with timezone specifier"));
    }
    if compiled.as_ref().is_ok_and(crate::spark_kernels::has_unsupported_dt_field) {
        return Err(unsupported("datetime-pattern", "unsupported date_format pattern field"));
    }
    if a[0].ty == T::String {
        a[0] = cast(take(&mut a[0]), &T::Timestamp, ctx)?;
    }
    if !matches!(a[0].ty, T::Date | T::Timestamp | T::TimestampNtz) {
        return Err(pattern_input_mismatch(d.name, &a[0], &params, DATE_FORMAT_INPUT));
    }
    if compiled.is_ok() {
        let encoded = crate::spark_kernels::DateFormatPayload {
            pattern: fmt.clone(),
            tz: ctx.tz.to_string(),
            ntz: a[0].ty == T::TimestampNtz,
            err: None,
        }
        .encode()
        .map_err(Status::internal)?;
        if encoded.len() > 4096 {
            return Err(unsupported(
                "datetime-pattern",
                "date_format serialized payload exceeds 4096 bytes",
            ));
        }
    }
    let nullable = a[0].nullable;
    let zone = crate::spark_kernels::resolve_spark_zone(&ctx.tz)
        .ok_or_else(|| unsupported("literal-zone", "unknown session zone for date_format"))?;
    let fallible = compiled.is_err()
        || crate::spark_kernels::date_format_fallible(a[0].ty == T::Date, a[0].ty == T::TimestampNtz, zone);
    d.finish(a, params, T::String, nullable, ctx, Fn("spark_date_format", vec![Arg(0)]), fallible)
}

fn check_literal_regex_pattern(arg: &Expr) -> Result<()> {
    if let Kind::Lit(Literal::String(pat)) = &arg.kind
        && let Err(crate::spark_kernels::RegexpTranslateErr::Unsupported(reason)) =
            crate::spark_kernels::validate_java_regex_pattern(pat)
    {
        return Err(unsupported("regexp", reason));
    }
    Ok(())
}

fn bind_regexp_extract(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a.len() == 2 {
        a.push(Expr::lit(Literal::Int(1))?);
    }
    for i in [0, 1] {
        if !can_implicit_cast_to_string(&a[i].ty) {
            return Err(mismatch(d.name, &a[i], i, "STRING"));
        }
        if a[i].ty != T::String {
            a[i] = cast(take(&mut a[i]), &T::String, ctx)?;
        }
    }
    if !can_implicit_cast_to_int(&a[2].ty) {
        return Err(mismatch_call(d.name, &a, 2, "INT"));
    }
    if a[2].ty != T::Int {
        a[2] = cast(take(&mut a[2]), &T::Int, ctx)?;
    }
    check_literal_regex_pattern(&a[1])?;
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(a, params, T::String, nullable, ctx, Fn("spark_regexp_extract", vec![Arg(0), Arg(1), Arg(2)]), true)
}

// Spark `Cast.canANSIStoreAssign` / `TypeCoercion.implicitCast`: every AtomicType,
// including ANSI intervals and TIME, implicitly casts to STRING.
fn can_implicit_cast_to_string(ty: &T) -> bool {
    *ty == T::Null
        || is_atomic(ty)
        || matches!(ty, T::YearMonthInterval(..) | T::DayTimeInterval(..) | T::Time(_))
}

fn can_implicit_cast_to_int(ty: &T) -> bool {
    *ty == T::Null || is_numeric(ty) || *ty == T::String
}

fn bind_split(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a.len() == 2 {
        a.push(Expr::lit(Literal::Int(-1))?);
    }
    for i in [0, 1] {
        if !can_implicit_cast_to_string(&a[i].ty) {
            return Err(mismatch(d.name, &a[i], i, "STRING"));
        }
        if is_null_lit(&a[i]) {
            a[i] = Expr::null(T::String);
        } else if a[i].ty != T::String {
            a[i] = cast(take(&mut a[i]), &T::String, ctx)?;
        }
    }
    if !can_implicit_cast_to_int(&a[2].ty) {
        return Err(mismatch_call(d.name, &a, 2, "INT"));
    }
    if is_null_lit(&a[2]) {
        a[2] = Expr::null(T::Int);
    } else if a[2].ty != T::Int {
        a[2] = cast(take(&mut a[2]), &T::Int, ctx)?;
    }
    check_literal_regex_pattern(&a[1])?;
    let ret = T::Array(Box::new(T::String), false);
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(a, params, ret, nullable, ctx, Fn("spark_split", vec![Arg(0), Arg(1), Arg(2)]), true)
}

fn bind_regexp_extract_all(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a.len() == 2 {
        a.push(Expr::lit(Literal::Int(1))?);
    }
    for i in [0, 1] {
        if !can_implicit_cast_to_string(&a[i].ty) {
            return Err(mismatch(d.name, &a[i], i, "STRING"));
        }
        if is_null_lit(&a[i]) {
            a[i] = Expr::null(T::String);
        } else if a[i].ty != T::String {
            a[i] = cast(take(&mut a[i]), &T::String, ctx)?;
        }
    }
    if !can_implicit_cast_to_int(&a[2].ty) {
        return Err(mismatch_call(d.name, &a, 2, "INT"));
    }
    if is_null_lit(&a[2]) {
        a[2] = Expr::null(T::Int);
    } else if a[2].ty != T::Int {
        a[2] = cast(take(&mut a[2]), &T::Int, ctx)?;
    }
    check_literal_regex_pattern(&a[1])?;
    let ret = T::Array(Box::new(T::String), true);
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(
        a,
        params,
        ret,
        nullable,
        ctx,
        Fn("spark_regexp_extract_all", vec![Arg(0), Arg(1), Arg(2)]),
        true,
    )
}

/// Evaluates simple statically-foldable string expressions (`Literal`, `concat`, `lower`, `upper`,
/// `trim`) at bind time so `to_binary` matches Spark's exact `INVALID_ARG_VALUE` vs
/// `UNEXPECTED_INPUT_TYPE` error priority without guessing.
pub(crate) fn eval_foldable_str(e: &Expr) -> Option<Option<String>> {
    const MAX_FOLD_BYTES: usize = 64 * 1024;
    if e.ty != T::String || e.fallible() {
        return None;
    }
    match &e.kind {
        Kind::Lit(Literal::Null(_)) => Some(None),
        Kind::Lit(Literal::String(s)) => (s.len() <= MAX_FOLD_BYTES).then(|| Some(s.clone())),
        Kind::Call(b, args) => match b.def.id {
            Func::Concat => {
                // Evaluate EVERY argument before returning NULL so an earlier NULL never masks
                // a later fallible or non-folded argument (e.g. `concat(NULL, CAST('x' AS INT))`).
                let mut saw_null = false;
                let mut out = String::new();
                for arg in args {
                    match eval_foldable_str(arg)? {
                        None => saw_null = true,
                        Some(part) => {
                            if !saw_null {
                                if out.len().saturating_add(part.len()) > MAX_FOLD_BYTES {
                                    return None;
                                }
                                out.push_str(&part);
                            }
                        }
                    }
                }
                if saw_null { Some(None) } else { Some(Some(out)) }
            }
            Func::Lower if args.len() == 1 => match eval_foldable_str(&args[0])? {
                None => Some(None),
                Some(s) => {
                    let out = s.to_lowercase();
                    (out.len() <= MAX_FOLD_BYTES).then_some(Some(out))
                }
            },
            Func::Upper if args.len() == 1 => match eval_foldable_str(&args[0])? {
                None => Some(None),
                Some(s) => {
                    let out = s.to_uppercase();
                    (out.len() <= MAX_FOLD_BYTES).then_some(Some(out))
                }
            },
            Func::Trim if args.len() == 1 => match eval_foldable_str(&args[0])? {
                None => Some(None),
                Some(s) => {
                    let out = s.trim_matches(' ').to_owned();
                    (out.len() <= MAX_FOLD_BYTES).then_some(Some(out))
                }
            },
            _ => None,
        },
        _ => None,
    }
}

fn bind_to_binary(d: FuncDef, mut a: Vec<Expr>, mut params: Params, ctx: &Ctx) -> Result<Expr> {
    let is_try = d.id == Func::TryToBinary;
    let already_validated_foldable = params.options.iter().any(|(k, _)| k == "foldable_fmt");
    let already_has_fmt = params.options.iter().any(|(k, _)| k == "fmt");
    // Match Spark 4.3.0 `ToBinary.checkInputDataTypes()` exact error priority:
    // 1) Check `fmt` foldability (`NON_FOLDABLE_INPUT`) and format validity (`INVALID_ARG_VALUE`
    //    for strict `to_binary` BEFORE checking `a[0]`, so `to_binary(array(1), 'bad')` and
    //    `to_binary(array(1), concat('b', 'ad'))` raise `INVALID_ARG_VALUE`, while unevaluable
    //    foldable formats fail closed with `U-constant-fold` before guessing an error class).
    // 2) Validate `a[0]` type (`UNEXPECTED_INPUT_TYPE`) BEFORE any NULL or invalid-format
    //    short-circuit so `to_binary(array(1), concat('he', 'x'))`, `try_to_binary(array(1), 'bad')`,
    //    and `to_binary(array(1), NULL)` raise `UNEXPECTED_INPUT_TYPE`.
    let mut pass_fmt_arg = false;
    let mut fold_to_null = false;
    if a.len() == 2 {
        if !already_validated_foldable && !a[1].foldable() {
            return Err(analysis(
                "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT",
                [
                    format!("\"to_binary(...)\""),
                    "`fmt`".into(),
                    "\"STRING\"".into(),
                    format!("\"{}\"", types::spark_sql_type(&a[1].ty)),
                ],
            ));
        }
        if !can_implicit_cast_to_string(&a[1].ty) {
            return Err(analysis(
                "DATATYPE_MISMATCH.INVALID_ARG_VALUE",
                [
                    format!("\"to_binary(...)\""),
                    "fmt".into(),
                    "case-insensitive \"STRING\"".into(),
                    "'hex', 'utf-8', 'utf8', or 'base64'".into(),
                    if is_null_lit(&a[1]) {
                        "NULL".into()
                    } else {
                        format!("\"{}\"", types::spark_sql_type(&a[1].ty))
                    },
                ],
            ));
        }
        if is_null_lit(&a[1]) {
            fold_to_null = true;
        } else {
            if a[1].ty != T::String {
                a[1] = cast(take(&mut a[1]), &T::String, ctx)?;
            }
            match eval_foldable_str(&a[1]) {
                Some(None) => fold_to_null = true,
                Some(Some(fmt)) => {
                    let lower = fmt.to_ascii_lowercase();
                    if matches!(lower.as_str(), "hex" | "utf-8" | "utf8" | "base64") {
                        if !already_has_fmt {
                            params.options.push(("fmt".into(), lower));
                        }
                        a.pop();
                    } else if is_try {
                        fold_to_null = true;
                    } else {
                        return Err(analysis(
                            "DATATYPE_MISMATCH.INVALID_ARG_VALUE",
                            [
                                format!("\"to_binary(...)\""),
                                "fmt".into(),
                                "case-insensitive \"STRING\"".into(),
                                "'hex', 'utf-8', 'utf8', or 'base64'".into(),
                                crate::spark_kernels::spark_sql_string_param(&lower),
                            ],
                        ));
                    }
                }
                None => {
                    // Unevaluable foldable non-literal format (e.g. substr(...), replace(...),
                    // CAST(1 AS STRING)). Spark evaluates `fmt` at analysis time BEFORE checking
                    // `a[0]`: fail closed on strict `to_binary` (cannot distinguish INVALID_ARG_VALUE
                    // vs UNEXPECTED_INPUT_TYPE) and on fallible `try_to_binary` formats.
                    if is_try && !a[1].fallible() {
                        if !already_validated_foldable {
                            params.options.push(("foldable_fmt".into(), "1".into()));
                        }
                        pass_fmt_arg = true;
                    } else {
                        return Err(unsupported(
                            "constant-fold",
                            "foldable non-literal to_binary format",
                        ));
                    }
                }
            }
        }
    } else if !already_has_fmt {
        params.options.push(("fmt".into(), "hex".into()));
    }
    if !can_implicit_cast_to_string(&a[0].ty) {
        return Err(mismatch(d.name, &a[0], 0, "STRING"));
    }
    if fold_to_null {
        return Ok(Expr::null(T::Binary));
    }
    // Spark's `try_to_binary` wraps the entire `ToBinary` (including evaluating `a[0]`) in `TryEval`.
    // Fail closed when `a[0]` can itself fail so we never leak an uncaught runtime error.
    if is_try && a[0].fallible() {
        return Err(unsupported(
            "try-eval",
            "try_to_binary with fallible input expression",
        ));
    }
    if is_null_lit(&a[0]) {
        if pass_fmt_arg {
            a[0] = Expr::null(T::String);
        } else {
            return Ok(Expr::null(T::Binary));
        }
    } else if a[0].ty != T::String {
        a[0] = cast(take(&mut a[0]), &T::String, ctx)?;
        if is_try && a[0].fallible() {
            return Err(unsupported(
                "try-eval",
                "try_to_binary with fallible input expression",
            ));
        }
    }
    let tpl_args = if pass_fmt_arg { vec![Arg(0), Arg(1)] } else { vec![Arg(0)] };
    // Match Spark ToBinary.replacement nullability:
    // - try_to_binary: always nullable
    // - to_binary(..., 'base64'): UnBase64.nullable == expr.nullable
    // - to_binary(..., 'hex'|'utf-8'|'utf8'): Unhex.nullable == true, Encode.nullable == true
    let static_fmt = params
        .options
        .iter()
        .find_map(|(k, v)| (k == "fmt").then(|| v.as_str()));
    let nullable = if is_try {
        true
    } else if static_fmt == Some("base64") {
        a[0].nullable
    } else {
        true
    };
    d.finish(a, params, T::Binary, nullable, ctx, Fn("spark_to_binary", tpl_args), !is_try)
}

fn bind_to_char_num(d: FuncDef, mut a: Vec<Expr>, mut params: Params, ctx: &Ctx) -> Result<Expr> {
    let already_has_fmt = params.options.iter().any(|(k, _)| k == "fmt");
    if a.len() == 2 {
        if !a[1].foldable() {
            return Err(analysis(
                "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT",
                [
                    "\"to_char(...)\"".into(),
                    "`format`".into(),
                    "\"STRING\"".into(),
                    format!("\"{}\"", types::spark_sql_type(&a[1].ty)),
                ],
            ));
        }
        if !can_implicit_cast_to_string(&a[1].ty) {
            return Err(mismatch(d.name, &a[1], 1, "STRING"));
        }
        if is_null_lit(&a[1]) {
            return Ok(Expr::null(T::String));
        }
        if a[1].ty != T::String {
            a[1] = cast(take(&mut a[1]), &T::String, ctx)?;
        }
        let fmt = match &a[1].kind {
            Kind::Lit(Literal::Null(_)) => return Ok(Expr::null(T::String)),
            Kind::Lit(Literal::String(f)) => f.clone(),
            _ => return Err(unsupported("constant-fold", "foldable non-literal to_char format")),
        };
        if let Err((cond, err_params)) = crate::spark_kernels::validate_number_format(&fmt) {
            return Err(analysis(cond, err_params));
        }
        if !already_has_fmt {
            params.options.push(("fmt".into(), fmt));
        }
        a.pop();
    } else if !already_has_fmt {
        return Err(Status::internal("to_char_num missing format option"));
    }
    let target_dec = match a[0].ty {
        T::Decimal(p, s) => T::Decimal(p, s),
        T::Byte => T::Decimal(3, 0),
        T::Short => T::Decimal(5, 0),
        T::Int | T::Null => T::Decimal(10, 0),
        T::Long => T::Decimal(20, 0),
        _ => return Err(mismatch(d.name, &a[0], 0, "DECIMAL")),
    };
    if is_null_lit(&a[0]) {
        return Ok(Expr::null(T::String));
    }
    if a[0].ty != target_dec {
        a[0] = cast(take(&mut a[0]), &target_dec, ctx)?;
    }
    let nullable = a[0].nullable;
    d.finish(a, params, T::String, nullable, ctx, Fn("spark_to_char_num", vec![Arg(0)]), false)
}

fn is_float_array(ty: &T) -> bool {
    matches!(ty, T::Array(elem, _) if **elem == T::Float)
}

fn bind_vector_norm(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a.len() == 1 {
        a.push(Expr::lit(Literal::Float(2.0_f32))?);
    }
    if !is_float_array(&a[0].ty) {
        return Err(mismatch(d.name, &a[0], 0, "ARRAY<FLOAT>"));
    }
    if a[1].ty != T::Float {
        return Err(mismatch(d.name, &a[1], 1, "FLOAT"));
    }
    let is_normalize = d.id == Func::VectorNormalize;
    let ret = if is_normalize { T::Array(Box::new(T::Float), true) } else { T::Float };
    let kname = if is_normalize { "spark_vector_normalize" } else { "spark_vector_norm" };
    d.finish(a, params, ret, true, ctx, Fn(kname, vec![Arg(0), Arg(1)]), true)
}

fn bind_vector_binary(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if !is_float_array(&a[0].ty) {
        return Err(mismatch(d.name, &a[0], 0, "ARRAY<FLOAT>"));
    }
    if !is_float_array(&a[1].ty) {
        return Err(mismatch(d.name, &a[1], 1, "ARRAY<FLOAT>"));
    }
    let kname = match d.id {
        Func::VectorCosineSimilarity => "spark_vector_cosine_similarity",
        Func::VectorInnerProduct => "spark_vector_inner_product",
        Func::VectorL2Distance => "spark_vector_l2_distance",
        _ => unreachable!(),
    };
    d.finish(a, params, T::Float, true, ctx, Fn(kname, vec![Arg(0), Arg(1)]), true)
}

fn bind_json_array_length(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    // Match Spark 4.3.0 `LengthOfJsonArray` (ExpectsInputTypes): `T::Null` (including
    // `raise_error('x')`) folds to `NULL`, while typed non-string NULLs (e.g. `CAST(NULL AS INT)`)
    // raise `DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE`.
    if a[0].ty == T::Null {
        return Ok(Expr::null(T::Int));
    }
    if a[0].ty != T::String {
        return Err(mismatch(d.name, &a[0], 0, "STRING"));
    }
    d.finish(a, params, T::Int, true, ctx, Fn("spark_json_array_length", vec![Arg(0)]), false)
}

fn bind_json_object_keys(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let ret = T::Array(Box::new(T::String), true);
    if a[0].ty == T::Null {
        return Ok(Expr::null(ret));
    }
    if a[0].ty != T::String {
        return Err(mismatch(d.name, &a[0], 0, "STRING"));
    }
    d.finish(a, params, ret, true, ctx, Fn("spark_json_object_keys", vec![Arg(0)]), false)
}

fn bind_to_json(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty == T::Null {
        return Ok(Expr::null(T::String));
    }
    if !matches!(a[0].ty, T::Struct(_) | T::Array(..) | T::Map(..)) {
        return Err(analysis(
            "DATATYPE_MISMATCH.INVALID_JSON_SCHEMA",
            [
                format!("\"to_json({})\"", types::spark_sql_type(&a[0].ty)),
                format!("\"{}\"", types::spark_sql_type(&a[0].ty)),
            ],
        ));
    }
    let node = types::to_json_type_node(&a[0].ty)?;
    if node.contains_unrenderable_map_key() {
        return Err(unsupported("type", "BINARY or MAP inside a to_json map key"));
    }
    node.validate(0, false).map_err(|msg| unsupported("json-schema", msg))?;
    // Time zone, formatter and value errors all surface at run time.
    d.finish(a, params, T::String, true, ctx, Fn("spark_to_json", vec![Arg(0)]), true)
}

fn bind_from_json(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let Some(target) = params.target.clone() else {
        return Err(Status::internal("from_json missing target schema"));
    };
    if !matches!(target, T::Struct(_) | T::Array(..) | T::Map(..)) {
        return Err(analysis(
            "DATATYPE_MISMATCH.INVALID_JSON_SCHEMA",
            [
                "\"from_json\"".into(),
                format!("\"{}\"", types::spark_sql_type(&target)),
            ],
        ));
    }
    types::to_json_type_node(&target)?
        .validate(0, true)
        .map_err(|msg| unsupported("json-schema", msg))?;
    let out_ty = types::as_nullable(&target);
    if a[0].ty == T::Null {
        return Ok(Expr::null(out_ty));
    }
    if a[0].ty != T::String {
        return Err(mismatch(d.name, &a[0], 0, "STRING"));
    }
    d.finish(a, params, out_ty, true, ctx, Fn("spark_from_json", vec![Arg(0)]), true)
}

/// The typed result of a higher-order call that passed analysis. It keeps the collection
/// arguments and the lambda bodies, so that it is as volatile and as fallible as they are
/// and refers to the same columns. The analyzer refuses the query with `U-hof-eval`, and
/// the body repeats that refusal should such a plan ever be lowered.
pub(crate) fn higher_order_placeholder(ty: T, nullable: bool, inputs: Vec<Expr>, ctx: &Ctx) -> Result<Expr> {
    let options = vec![("nullable".into(), nullable.to_string())];
    Func::HigherOrder.definition().bind_with(inputs, Params { target: Some(ty), options, ..Params::default() }, ctx)
}

fn bind_higher_order(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let ty = params.target.clone().ok_or_else(|| Status::internal("higher-order call without a type"))?;
    let nullable = params.options.iter().any(|(k, v)| k == "nullable" && v == "true");
    d.finish(a, params, ty, nullable, ctx, rejection("U-hof-eval"), false)
}

fn bind_schema_of_json(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty != T::String {
        return Err(mismatch(d.name, &a[0], 0, "STRING"));
    }
    d.finish(a, params, T::String, false, ctx, Fn("spark_schema_of_json", vec![Arg(0)]), true)
}

fn bind_ascii(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty == T::Null && is_null_lit(&a[0]) {
        return Ok(Expr::null(T::Int));
    }
    if a[0].ty != T::String {
        a[0] = cast(take(&mut a[0]), &T::String, ctx)?;
    }
    let nullable = a[0].nullable;
    d.finish(a, params, T::Int, nullable, ctx, Fn("spark_ascii", vec![Arg(0)]), false)
}

/// Coerces a foldable `regexp_replace` position literal to `Option<i32>` using Spark's
/// `CAST(pos AS INT)` semantics (ASCII-only whitespace trim, ANSI overflow/invalid errors,
/// legacy wrapping for `Long`/`Decimal` and `NULL` for malformed strings).
pub(crate) fn eval_regexp_replace_pos(lit: &Literal, ansi: bool) -> Result<Option<i32>> {
    match lit {
        Literal::Null(_) => Ok(None),
        Literal::Byte(v) => Ok(Some(i32::from(*v))),
        Literal::Short(v) => Ok(Some(i32::from(*v))),
        Literal::Int(v) => Ok(Some(*v)),
        Literal::Long(v) => {
            if let Ok(i) = i32::try_from(*v) {
                Ok(Some(i))
            } else if ansi {
                Err(crate::errors::SparkErrorSite::new(
                    "CAST_OVERFLOW",
                    crate::errors::SparkExceptionKind::Arithmetic,
                )
                .error(vec![format!("{v}L"), "\"BIGINT\"".into(), "\"INT\"".into(), ANSI.into()])
                .into_status())
            } else {
                Ok(Some(*v as i32))
            }
        }
        Literal::Float(v) => {
            let f = *v;
            if !f.is_finite() || f < (i32::MIN as f32) || f >= 2_147_483_648.0_f32 {
                if ansi {
                    Err(crate::errors::SparkErrorSite::new(
                        "CAST_OVERFLOW",
                        crate::errors::SparkExceptionKind::Arithmetic,
                    )
                    .error(vec![format!("{f}"), "\"FLOAT\"".into(), "\"INT\"".into(), ANSI.into()])
                    .into_status())
                } else if f.is_nan() {
                    Ok(Some(0))
                } else {
                    Ok(Some(f as i32))
                }
            } else {
                Ok(Some(f.trunc() as i32))
            }
        }
        Literal::Double(v) => {
            let d = *v;
            if !d.is_finite() || d.trunc() < (i32::MIN as f64) || d.trunc() > (i32::MAX as f64) {
                if ansi {
                    Err(crate::errors::SparkErrorSite::new(
                        "CAST_OVERFLOW",
                        crate::errors::SparkExceptionKind::Arithmetic,
                    )
                    .error(vec![format!("{d}"), "\"DOUBLE\"".into(), "\"INT\"".into(), ANSI.into()])
                    .into_status())
                } else if d.is_nan() {
                    Ok(Some(0))
                } else {
                    Ok(Some(d as i32))
                }
            } else {
                Ok(Some(d.trunc() as i32))
            }
        }
        Literal::Decimal { value, precision, scale } => {
            let trunc: Option<i128> = if *scale >= 0 {
                10_i128.checked_pow(*scale as u32).map(|div| *value / div)
            } else {
                10_i128
                    .checked_pow((-*scale) as u32)
                    .and_then(|mul| value.checked_mul(mul))
            };
            if let Some(iv) = trunc
                && let Ok(i) = i32::try_from(iv)
            {
                Ok(Some(i))
            } else if ansi {
                Err(crate::errors::SparkErrorSite::new(
                    "CAST_OVERFLOW",
                    crate::errors::SparkExceptionKind::Arithmetic,
                )
                .error(vec![
                    format!("{value}"),
                    format!("\"DECIMAL({precision},{scale})\""),
                    "\"INT\"".into(),
                    ANSI.into(),
                ])
                .into_status())
            } else {
                Ok(Some(trunc.unwrap_or(0) as i32))
            }
        }
        Literal::String(s) => {
            // Exact Spark UTF8String.toInt / UTF8StringUtils.toIntExact semantics.
            if let Some(v) = crate::spark_kernels::parse_spark_int_str(s, !ansi) {
                Ok(Some(v))
            } else if ansi {
                Err(crate::errors::SparkErrorSite::new(
                    "CAST_INVALID_INPUT",
                    crate::errors::SparkExceptionKind::NumberFormat,
                )
                .error(vec![format!("'{s}'"), "\"STRING\"".into(), "\"INT\"".into(), ANSI.into()])
                .into_status())
            } else {
                Ok(None)
            }
        }
        _ => Err(mismatch("regexp_replace", &Expr::lit(lit.clone())?, 3, "INT")),
    }
}

fn bind_regexp_replace(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    for i in [0, 1, 2] {
        if a[i].ty != T::String {
            a[i] = cast(take(&mut a[i]), &T::String, ctx)?;
        }
    }
    if let Some(pos_lit) = constant(&params)? {
        let Some(pos) = eval_regexp_replace_pos(pos_lit, ctx.mode == Mode::Ansi)? else {
            return null_call(d, a, params, ctx, T::String);
        };
        if pos <= 0 {
            return Err(analysis(
                "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE",
                [
                    "regexp_replace".into(),
                    "position".into(),
                    "(0, 2147483647]".into(),
                    pos.to_string(),
                ],
            ));
        }
    }
    check_literal_regex_pattern(&a[1])?;
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(
        a,
        params,
        T::String,
        nullable,
        ctx,
        Fn("spark_regexp_replace", vec![Arg(0), Arg(1), Arg(2)]),
        true,
    )
}

fn bind_regexp_like(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    for x in &mut a {
        if x.ty != T::String {
            *x = cast(take(x), &T::String, ctx)?;
        }
    }
    check_literal_regex_pattern(&a[1])?;
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(a, params, T::Boolean, nullable, ctx, Fn("spark_regexp_like", vec![Arg(0), Arg(1)]), true)
}

fn bind_regexp_count(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    for x in &mut a {
        if x.ty != T::String {
            *x = cast(take(x), &T::String, ctx)?;
        }
    }
    check_literal_regex_pattern(&a[1])?;
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(a, params, T::Int, nullable, ctx, Fn("spark_regexp_count", vec![Arg(0), Arg(1)]), true)
}

fn bind_regexp_substr(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    for x in &mut a {
        if x.ty != T::String {
            *x = cast(take(x), &T::String, ctx)?;
        }
    }
    check_literal_regex_pattern(&a[1])?;
    d.finish(a, params, T::String, true, ctx, Fn("spark_regexp_substr", vec![Arg(0), Arg(1)]), true)
}

fn bind_regexp_instr(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a.len() == 2 {
        a.push(Expr::lit(Literal::Int(0))?);
    }
    for i in [0, 1] {
        if !can_implicit_cast_to_string(&a[i].ty) {
            return Err(mismatch(d.name, &a[i], i, "STRING"));
        }
        if a[i].ty != T::String {
            a[i] = cast(take(&mut a[i]), &T::String, ctx)?;
        }
    }
    if !can_implicit_cast_to_int(&a[2].ty) {
        return Err(mismatch_call(d.name, &a, 2, "INT"));
    }
    if a[2].ty != T::Int {
        a[2] = cast(take(&mut a[2]), &T::Int, ctx)?;
    }
    check_literal_regex_pattern(&a[1])?;
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(a, params, T::Int, nullable, ctx, Fn("spark_regexp_instr", vec![Arg(0), Arg(1), Arg(2)]), true)
}

fn bind_parse_url(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    for x in &mut a {
        if x.ty != T::String {
            *x = cast(take(x), &T::String, ctx)?;
        }
    }
    if a.len() == 3 {
        let is_non_query = matches!(&a[1].kind, Kind::Lit(Literal::String(p)) if p != "QUERY");
        if !is_non_query
            && let Kind::Lit(Literal::String(key)) = &a[2].kind
        {
            let pat = format!("(&|^){key}=([^&]*)");
            if let Err(crate::spark_kernels::RegexpTranslateErr::Unsupported(reason)) =
                crate::spark_kernels::validate_java_regex_pattern(&pat)
            {
                return Err(unsupported("regexp", reason));
            }
        }
    }
    let tpl_args = (0..a.len()).map(Arg).collect();
    let fallible = ctx.mode == Mode::Ansi || a.len() == 3;
    d.finish(a, params, T::String, true, ctx, Fn("spark_parse_url", tpl_args), fallible)
}

fn bind_url_encode(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty != T::String {
        a[0] = cast(take(&mut a[0]), &T::String, ctx)?;
    }
    let nullable = a[0].nullable;
    d.finish(a, params, T::String, nullable, ctx, Fn("spark_url_encode", vec![Arg(0)]), false)
}

fn bind_url_decode(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty != T::String {
        a[0] = cast(take(&mut a[0]), &T::String, ctx)?;
    }
    let is_try = d.id == Func::TryUrlDecode;
    let nullable = is_try || a[0].nullable;
    d.finish(a, params, T::String, nullable, ctx, Fn("spark_url_decode", vec![Arg(0)]), !is_try)
}

fn bind_encode(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    for x in &mut a {
        if x.ty != T::String {
            *x = cast(take(x), &T::String, ctx)?;
        }
    }
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(a, params, T::Binary, nullable, ctx, Fn("spark_encode", vec![Arg(0), Arg(1)]), true)
}

fn bind_locate(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a.len() == 2 {
        a.push(Expr::lit(Literal::Int(1))?);
    }
    for i in [0, 1] {
        if !can_implicit_cast_to_string(&a[i].ty) {
            return Err(mismatch(d.name, &a[i], i, "STRING"));
        }
        if a[i].ty != T::String {
            a[i] = cast(take(&mut a[i]), &T::String, ctx)?;
        }
    }
    if !can_implicit_cast_to_int(&a[2].ty) {
        return Err(mismatch_call(d.name, &a, 2, "INT"));
    }
    if a[2].ty != T::Int {
        a[2] = cast(take(&mut a[2]), &T::Int, ctx)?;
    }
    // Spark StringLocate checks `pos` first; literal NULL pos short-circuits to 0
    // without evaluating `substr` or `str`.
    if matches!(a[2].kind, Kind::Lit(Literal::Null(_))) {
        return Expr::lit(Literal::Int(0));
    }
    // Spark StringLocate returns NULL only when substr or str is NULL; NULL pos returns 0.
    let nullable = a[0].nullable || a[1].nullable;
    d.finish(a, params, T::Int, nullable, ctx, Fn("spark_locate", vec![Arg(0), Arg(1), Arg(2)]), false)
}

fn bind_case_convert(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty != T::String {
        a[0] = cast(take(&mut a[0]), &T::String, ctx)?;
    }
    let nullable = a[0].nullable;
    d.finish(a, params, T::String, nullable, ctx, Fn("spark_case_convert", vec![Arg(0)]), false)
}

fn bind_uuid(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    d.finish(a, params, T::String, false, ctx, Fn("spark_uuid", vec![]), false)
}

fn bind_randn(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    d.finish(a, params, T::Double, false, ctx, Fn(RANDOM_STREAM, vec![]), false)
}

/// `uniform(min, max[, seed])` with constant endpoints in `params.literals`; the analyzer
/// has already lowered NULL endpoints to a typed NULL.
fn bind_uniform(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let [(0, min), (1, max)] = params.literals.as_slice() else {
        return Err(Status::internal("uniform endpoints"));
    };
    let ty = uniform_shape(min)
        .zip(uniform_shape(max))
        .and_then(|(min, max)| crate::spark_kernels::uniform_type(&min, &max).ok())
        .and_then(|t| from_number_type(&t))
        .ok_or_else(|| Status::internal("uniform endpoints"))?;
    // Connect marks a NULL endpoint's result nullable where Spark reports `nullable = false`.
    let null = uniform_endpoints(&params).is_none();
    d.finish(a, params, ty, null, ctx, Fn(RANDOM_STREAM, vec![]), false)
}

/// The constant `(min, max)` endpoints of a bound `uniform`; `None` for a NULL endpoint.
pub fn uniform_endpoints(params: &Params) -> Option<(Number, Number)> {
    match params.literals.as_slice() {
        [(0, min), (1, max)] => Some((uniform_number(min)?, uniform_number(max)?)),
        _ => None,
    }
}

/// A `uniform` endpoint for `Uniform.dataType`: a NULL endpoint is a zero of its type, and a
/// NullType one is implicitly cast to DOUBLE.
pub fn uniform_shape(l: &Literal) -> Option<Number> {
    let Literal::Null(t) = l else { return uniform_number(l) };
    uniform_number(&match t {
        T::Null | T::Double => Literal::Double(0.0),
        T::Float => Literal::Float(0.0),
        T::Byte => Literal::Byte(0),
        T::Short => Literal::Short(0),
        T::Int => Literal::Int(0),
        T::Long => Literal::Long(0),
        T::Decimal(precision, scale) => Literal::Decimal { value: 0, precision: *precision, scale: *scale },
        _ => return None,
    })
}

/// A non-NULL numeric literal as a `uniform` endpoint.
pub fn uniform_number(l: &Literal) -> Option<Number> {
    Some(match l {
        Literal::Byte(v) => Number::I8 { v: *v },
        Literal::Short(v) => Number::I16 { v: *v },
        Literal::Int(v) => Number::I32 { v: *v },
        Literal::Long(v) => Number::I64 { v: *v },
        Literal::Float(v) => Number::F32 { bits: v.to_bits() },
        Literal::Double(v) => Number::F64 { bits: v.to_bits() },
        Literal::Decimal { value, precision, scale } => {
            Number::Decimal { unscaled: value.to_string(), precision: *precision, scale: *scale }
        }
        _ => return None,
    })
}

pub fn from_number_type(t: &goose_types::DataType) -> Option<T> {
    use goose_types::DataType as D;
    Some(match t {
        D::Int8 => T::Byte,
        D::Int16 => T::Short,
        D::Int32 => T::Int,
        D::Int64 => T::Long,
        D::Float32 => T::Float,
        D::Float64 => T::Double,
        D::Decimal(p, s) => T::Decimal(*p, *s),
        _ => return None,
    })
}

fn bind_randstr(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if !matches!(params.literals.as_slice(), [(0, Literal::Int(n))] if *n >= 0) {
        return Err(Status::internal("randstr length"));
    }
    d.finish(a, params, T::String, false, ctx, Fn(RANDOM_STREAM, vec![]), false)
}

fn bind_bitwise_bin(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let target = match (&a[0].ty, &a[1].ty) {
        (T::Null, T::Null) => T::Int,
        (T::Null, t) | (t, T::Null) if is_integral(t) => t.clone(),
        (l, r) if is_integral(l) && is_integral(r) => {
            types::common_type(l, r, ctx.mode == Mode::Ansi)
                .ok_or_else(|| mismatch(d.name, &a[0], 0, "INTEGRAL"))?
        }
        (l, _) if !is_integral(l) => {
            return Err(analysis(
                "DATATYPE_MISMATCH.BINARY_OP_WRONG_TYPE",
                [
                    format!(r#""{}""#, d.name),
                    r#""INTEGRAL""#.into(),
                    format!(r#""{}""#, types::spark_sql_type(l)),
                ],
            ));
        }
        (_, r) => {
            return Err(analysis(
                "DATATYPE_MISMATCH.BINARY_OP_WRONG_TYPE",
                [
                    format!(r#""{}""#, d.name),
                    r#""INTEGRAL""#.into(),
                    format!(r#""{}""#, types::spark_sql_type(r)),
                ],
            ));
        }
    };
    for x in &mut a {
        if x.ty != target {
            *x = cast(take(x), &target, ctx)?;
        }
    }
    let nullable = a[0].nullable || a[1].nullable;
    d.finish(a, params, target, nullable, ctx, Fn(d.name, vec![Arg(0), Arg(1)]), false)
}

fn bind_bitwise_not(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let target = if a[0].ty == T::Null {
        a[0] = cast(take(&mut a[0]), &T::Int, ctx)?;
        T::Int
    } else if is_integral(&a[0].ty) {
        a[0].ty.clone()
    } else {
        return Err(mismatch(d.name, &a[0], 0, "INTEGRAL"));
    };
    let nullable = a[0].nullable;
    d.finish(a, params, target, nullable, ctx, Fn("~", vec![Arg(0)]), false)
}

fn bind_date_add(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    // DateAdd / DateSub: date +/- INT/SMALLINT/TINYINT days; a string date is cast.
    if a[0].ty != T::Date {
        if !matches!(a[0].ty, T::String | T::Null | T::Timestamp | T::TimestampNtz) {
            return Err(mismatch(d.name, &a[0], 0, "DATE"));
        }
        a[0] = cast(take(&mut a[0]), &T::Date, ctx)?;
    }
    match a[1].ty {
        T::Int => {}
        T::Short | T::Byte | T::Null => a[1] = cast(take(&mut a[1]), &T::Int, ctx)?,
        // ANSI coerces a string implicitly. Legacy accepts only a string literal
        // that parses as an int (SECOND_FUNCTION_ARGUMENT_NOT_INTEGER otherwise).
        T::String if ctx.mode == Mode::Ansi => a[1] = cast(take(&mut a[1]), &T::Int, ctx)?,
        T::String => match &a[1].kind {
            Kind::Lit(Literal::String(v)) => match v.trim().parse::<i32>() {
                Ok(n) => a[1] = Expr::lit(Literal::Int(n))?,
                Err(_) => {
                    return Err(plain_analysis(
                        "SECOND_FUNCTION_ARGUMENT_NOT_INTEGER",
                        [d.name.into()],
                    ));
                }
            },
            _ => {
                return Err(unsupported("date-add-string-days", "legacy non-literal string day count"));
            }
        },
        _ => return Err(mismatch(d.name, &a[1], 1, "(\"INT\" or \"SMALLINT\" or \"TINYINT\")")),
    }
    // Date32 casts expose epoch days. Add/Sub in i64, then keep the low 32
    // bits as in Spark DateAdd/DateSub, including intermediate out-of-calendar dates.
    let op = if d.id == Func::DateSub { "-" } else { "+" };
    let days = Arg(0).cast(&T::Long).op(op, Arg(1).cast(&T::Long));
    let body = wrap(days, &T::Int).cast(&T::Int).cast(&T::Date);
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(a, params, T::Date, nullable, ctx, body, false)
}

fn is_null_lit(e: &Expr) -> bool {
    matches!(e.kind, Kind::Lit(Literal::Null(_)))
}

fn bind_greatest_least(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let ansi = ctx.mode == Mode::Ansi;
    let mut ty = T::Null;
    let any_interval = a
        .iter()
        .any(|e| matches!(e.ty, T::YearMonthInterval(..) | T::DayTimeInterval(..)));
    for x in &a {
        ty = match common_type(&ty, &x.ty, ansi) {
            Some(t) => t,
            None if any_interval || !types::spark_would_coerce_with_string(&ty, &x.ty, ansi) => {
                let list = a.iter().map(|e| sql_type(&e.ty)).collect::<Vec<_>>().join(", ");
                return Err(analysis(
                    "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
                    [format!("\"{}\"", d.name), format!("`{}`", d.name), format!("[{list}]")],
                ));
            }
            None => return Err(unsupported("branch-types", "greatest/least types")),
        };
    }
    if types::contains_map(&ty) {
        return Err(analysis(
            "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE",
            [format!("\"{}\"", d.name), format!("`{}`", d.name), sql_type(&ty)],
        ));
    }
    // Only lower orderable types whose GooseDB ordering matches Spark's (exclude NaN-sensitive
    // floats and complex types here to keep float NaN/complex semantics untouched).
    if !matches!(
        ty,
        T::Null
            | T::Boolean
            | T::Byte
            | T::Short
            | T::Int
            | T::Long
            | T::Decimal(..)
            | T::String
            | T::Binary
            | T::Date
            | T::Timestamp
            | T::TimestampNtz
            | T::YearMonthInterval(..)
            | T::DayTimeInterval(..)
            | T::Time(..)
    ) {
        return Err(unsupported("type", format!("{} on {ty:?}", d.name)));
    }
    for x in &mut a {
        *x = cast(take(x), &ty, ctx)?;
    }
    let nullable = a.iter().all(|x| x.nullable);
    let body = Fn(d.name, (0..a.len()).map(Arg).collect());
    d.finish(a, params, ty, nullable, ctx, body, false)
}

fn bind_make_ym_interval(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    use crate::ir::YearMonthField as YM;
    while a.len() < 2 {
        a.push(Expr::lit(Literal::Int(0))?);
    }
    for (idx, x) in a.iter_mut().enumerate() {
        if x.ty != T::Int {
            if !matches!(x.ty, T::Byte | T::Short | T::Long | T::Float | T::Double | T::Decimal(..) | T::String | T::Null) {
                return Err(mismatch(d.name, x, idx, "INT"));
            }
            *x = cast(take(x), &T::Int, ctx)?;
        }
    }
    let proven_safe = matches!(
        (&a[0].kind, &a[1].kind),
        (Kind::Lit(Literal::Int(y)), Kind::Lit(Literal::Int(m)))
            if crate::spark_kernels::make_ym_interval_checked(*y, *m).is_some()
    );
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(
        a,
        params,
        T::YearMonthInterval(YM::Year, YM::Month),
        nullable,
        ctx,
        Fn("spark_make_ym_interval", vec![Arg(0), Arg(1)]),
        !proven_safe,
    )
}

fn bind_make_dt_interval(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    use crate::ir::DayTimeField as DT;
    while a.len() < 3 {
        a.push(Expr::lit(Literal::Int(0))?);
    }
    if a.len() < 4 {
        a.push(Expr::lit(Literal::Decimal { value: 0, precision: 18, scale: 6 })?);
    }
    for (idx, x) in a[..3].iter_mut().enumerate() {
        if x.ty != T::Int {
            if !matches!(x.ty, T::Byte | T::Short | T::Long | T::Float | T::Double | T::Decimal(..) | T::String | T::Null) {
                return Err(mismatch(d.name, x, idx, "INT"));
            }
            *x = cast(take(x), &T::Int, ctx)?;
        }
    }
    let sec_ty = T::Decimal(18, 6);
    if a[3].ty != sec_ty {
        if !matches!(a[3].ty, T::Byte | T::Short | T::Int | T::Long | T::Float | T::Double | T::Decimal(..) | T::String | T::Null) {
            return Err(mismatch(d.name, &a[3], 3, "DECIMAL(18,6)"));
        }
        a[3] = cast(take(&mut a[3]), &sec_ty, ctx)?;
    }
    let proven_safe = matches!(
        (&a[0].kind, &a[1].kind, &a[2].kind, &a[3].kind),
        (
            Kind::Lit(Literal::Int(days)),
            Kind::Lit(Literal::Int(hours)),
            Kind::Lit(Literal::Int(mins)),
            Kind::Lit(Literal::Decimal { value: secs, scale: 6, .. }),
        ) if i64::try_from(*secs)
            .ok()
            .and_then(|s| s.checked_add(i64::from(*days).checked_mul(86_400_000_000)?))
            .and_then(|s| s.checked_add(i64::from(*hours).checked_mul(3_600_000_000)?))
            .and_then(|s| s.checked_add(i64::from(*mins).checked_mul(60_000_000)?))
            .is_some()
    );
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(
        a,
        params,
        T::DayTimeInterval(DT::Day, DT::Second),
        nullable,
        ctx,
        Fn("spark_make_dt_interval", vec![Arg(0), Arg(1), Arg(2), Arg(3)]),
        !proven_safe,
    )
}

/// Spark 4.3.0 `MakeInterval` (`intervalExpressions.scala:352-473`): up to six INT fields and
/// DECIMAL(18, 6) seconds, each missing one filled with zero.
fn bind_make_interval(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    while a.len() < 6 {
        a.push(Expr::lit(Literal::Int(0))?);
    }
    if a.len() < 7 {
        a.push(Expr::lit(Literal::Decimal { value: 0, precision: 18, scale: 6 })?);
    }
    // `ImplicitCastInputTypes` reports the first argument no implicit cast reaches.
    let sec_ty = T::Decimal(18, 6);
    for idx in 0..7 {
        let castable = matches!(
            a[idx].ty,
            T::Byte | T::Short | T::Int | T::Long | T::Float | T::Double | T::Decimal(..) | T::String | T::Null
        );
        if !castable {
            let required = if idx == 6 { "DECIMAL(18,6)" } else { "INT" };
            return Err(mismatch_call(d.name, &a, idx, required));
        }
    }
    for (idx, x) in a.iter_mut().enumerate() {
        let target = if idx == 6 { &sec_ty } else { &T::Int };
        if let (6, Mode::Legacy, Kind::Lit(Literal::Long(v))) = (idx, ctx.mode, &x.kind) {
            // Legacy `CAST(bigint AS DECIMAL(18, 6))` is NULL once the value needs 13 integer digits.
            *x = match v.checked_mul(1_000_000).filter(|u| u.unsigned_abs() < 10u64.pow(18)) {
                Some(u) => Expr::lit(Literal::Decimal { value: u.into(), precision: 18, scale: 6 })?,
                None => Expr::null(sec_ty.clone()),
            };
        } else if x.ty != *target {
            *x = cast(take(x), target, ctx)?;
        }
    }
    let ansi = ctx.mode == Mode::Ansi;
    // `nullable = if (failOnError) children.exists(_.nullable) else true`.
    let nullable = !ansi || a.iter().any(|x| x.nullable);
    // An overflow raises only with ANSI on; a literal call that provably fits never does.
    let fallible = ansi && static_make_interval(&a).is_none();
    d.finish(
        a,
        params,
        T::CalendarInterval,
        nullable,
        ctx,
        Fn("spark_make_interval", (0..7).map(Arg).collect()),
        fallible,
    )
}

/// The value of a `make_interval` call whose seven bound arguments are all literals, when
/// Spark's checked arithmetic accepts them.
fn static_make_interval(a: &[Expr]) -> Option<crate::spark_kernels::CalendarInterval> {
    let int = |x: &Expr| match x.kind {
        Kind::Lit(Literal::Int(v)) => Some(v),
        _ => None,
    };
    let secs = match a.get(6)?.kind {
        Kind::Lit(Literal::Decimal { value, precision: 18, scale: 6 }) => i64::try_from(value).ok()?,
        _ => return None,
    };
    crate::spark_kernels::make_interval_checked(
        int(&a[0])?,
        int(&a[1])?,
        int(&a[2])?,
        int(&a[3])?,
        int(&a[4])?,
        int(&a[5])?,
        secs,
    )
}

/// The calendar interval an expression is statically known to produce: an interval literal,
/// a literal `make_interval` call, or a cast of a string literal.
pub(crate) fn static_calendar_interval(e: &Expr) -> Option<crate::spark_kernels::CalendarInterval> {
    match &e.kind {
        Kind::Lit(Literal::CalendarInterval { months, days, micros }) => {
            Some(crate::spark_kernels::CalendarInterval { months: *months, days: *days, micros: *micros })
        }
        Kind::Call(b, args) if b.def.id == Func::MakeInterval => static_make_interval(args),
        Kind::Call(b, args) if b.def.id == Func::Cast => match args.first().map(|x| &x.kind) {
            Some(Kind::Lit(Literal::String(s))) if e.ty == T::CalendarInterval => {
                crate::spark_kernels::safe_string_to_interval(s).ok().flatten()
            }
            _ => None,
        },
        _ => None,
    }
}

fn bind_date_add_months(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty != T::Date {
        if !matches!(a[0].ty, T::String | T::Null | T::Timestamp | T::TimestampNtz) {
            return Err(mismatch(d.name, &a[0], 0, "DATE"));
        }
        a[0] = cast(take(&mut a[0]), &T::Date, ctx)?;
    }
    if a[1].ty != T::Int && !matches!(a[1].ty, T::YearMonthInterval(..)) {
        if matches!(a[1].ty, T::Short | T::Byte | T::Null) {
            a[1] = cast(take(&mut a[1]), &T::Int, ctx)?;
        } else {
            return Err(mismatch(d.name, &a[1], 1, "INT"));
        }
    }
    let proven_safe = matches!(
        (&a[0].kind, &a[1].kind),
        (Kind::Lit(Literal::Date(days)), Kind::Lit(Literal::Int(months)))
            if crate::spark_kernels::date_add_months(*days, *months).is_some()
    );
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(
        a,
        params,
        T::Date,
        nullable,
        ctx,
        Fn("spark_date_add_months", vec![Arg(0), Arg(1)]),
        !proven_safe,
    )
}

fn bind_date_part(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty != T::Date {
        if !matches!(a[0].ty, T::String | T::Null | T::Timestamp | T::TimestampNtz) {
            return Err(mismatch(d.name, &a[0], 0, "DATE"));
        }
        a[0] = cast(take(&mut a[0]), &T::Date, ctx)?;
    }
    let nullable = a[0].nullable;
    d.finish(a, params, T::Int, nullable, ctx, Fn(d.name, vec![Arg(0)]), false)
}

fn bind_make_date(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    for x in &mut a {
        if matches!(x.ty, T::Null | T::Byte | T::Short | T::Int | T::String) {
            if x.ty != T::Int {
                *x = cast(take(x), &T::Int, ctx)?;
            }
        } else {
            return Err(mismatch("make_date", x, 0, "INT"));
        }
    }
    let ansi = ctx.mode == Mode::Ansi;
    let nullable = !ansi || a.iter().any(|x| x.nullable);
    // Date32 i32 epoch-day overflow throws ARITHMETIC_OVERFLOW in both ANSI and legacy.
    d.finish(a, params, T::Date, nullable, ctx, Fn("spark_make_date", vec![Arg(0), Arg(1), Arg(2)]), true)
}

fn bind_next_day(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty != T::Date {
        if !matches!(a[0].ty, T::String | T::Null | T::Timestamp | T::TimestampNtz) {
            return Err(mismatch("next_day", &a[0], 0, "DATE"));
        }
        a[0] = cast(take(&mut a[0]), &T::Date, ctx)?;
    }
    if a[1].ty != T::String {
        a[1] = cast(take(&mut a[1]), &T::String, ctx)?;
    }
    let ansi = ctx.mode == Mode::Ansi;
    d.finish(a, params, T::Date, true, ctx, Fn("spark_next_day", vec![Arg(0), Arg(1)]), ansi)
}

// Analyzer-only ELSE arm of a checked, one-based string selection.
fn bind_index_error(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a.iter().any(|x| x.ty != T::Int) {
        return Err(Status::internal("invalid index error parameters"));
    }
    let failure = raise("INVALID_ARRAY_INDEX", Ex::ArrayIndexOutOfBounds, vec![Arg(0), Arg(1)]);
    let body = Arg(0).post("IS NULL").branch(null(&T::String), failure);
    d.finish(a, params, T::String, true, ctx, body, true)
}

fn bind_raise_error(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if !types::can_upcast(&a[0].ty, &T::String) {
        return Err(mismatch("raise_error", &a[0], 0, "STRING"));
    }
    if a[0].ty != T::String {
        a[0] = types::implicit_cast(take(&mut a[0]), &T::String, ctx)?;
    }
    let body = raise("USER_RAISED_EXCEPTION", Ex::Runtime, vec![Arg(0)]);
    d.finish(a, params, T::Null, true, ctx, body, true)
}

fn is_atomic(t: &T) -> bool {
    matches!(
        t,
        T::Boolean
            | T::Byte
            | T::Short
            | T::Int
            | T::Long
            | T::Float
            | T::Double
            | T::Decimal(..)
            | T::String
            | T::Binary
            | T::Date
            | T::Timestamp
            | T::TimestampNtz
    )
}

fn is_datetime(t: &T) -> bool {
    matches!(t, T::Date | T::Timestamp | T::TimestampNtz)
}

fn wider_datetime(a: &T, b: &T) -> Option<T> {
    match (a, b) {
        (T::Date, T::Timestamp) | (T::Timestamp, T::Date) => Some(T::Timestamp),
        (T::Date, T::TimestampNtz) | (T::TimestampNtz, T::Date) => Some(T::TimestampNtz),
        (T::Timestamp, T::TimestampNtz) | (T::TimestampNtz, T::Timestamp) => Some(T::Timestamp),
        (x, y) if x == y && is_datetime(x) => Some(x.clone()),
        _ => None,
    }
}

/// Spark `TypeCoercion.findTightestCommonType` / `AnsiTypeCoercion.findTightestCommonType`.
/// Used by `ElementAt(map, key)` and as the first step of `findWiderTypeForTwo`.
pub fn find_tightest_common_type(a: &T, b: &T, ansi: bool) -> Option<T> {
    if a == b {
        return Some(a.clone());
    }
    match (a, b) {
        (T::Null, t) | (t, T::Null) => Some(t.clone()),
        (i, T::Decimal(p, s)) | (T::Decimal(p, s), i) if is_integral(i) => {
            if let Some((digits, scale)) = types::integral_decimal(i)
                && i16::from(*p) - i16::from(*s) >= i16::from(digits) - i16::from(scale)
                && *s >= scale
            {
                Some(T::Decimal(*p, *s))
            } else {
                None
            }
        }
        (x, y)
            if is_numeric(x)
                && is_numeric(y)
                && !matches!(x, T::Decimal(..))
                && !matches!(y, T::Decimal(..)) =>
        {
            let rank = |t: &T| match t {
                T::Byte => 0,
                T::Short => 1,
                T::Int => 2,
                T::Long => 3,
                T::Float => 4,
                T::Double => 5,
                _ => 0,
            };
            let wider = if rank(x) >= rank(y) { x.clone() } else { y.clone() };
            if ansi && wider == T::Float && (is_integral(x) || is_integral(y)) {
                Some(T::Double)
            } else {
                Some(wider)
            }
        }
        (x, y) if is_datetime(x) && is_datetime(y) => wider_datetime(x, y),
        (T::YearMonthInterval(s1, e1), T::YearMonthInterval(s2, e2)) => {
            Some(T::YearMonthInterval((*s1).min(*s2), (*e1).max(*e2)))
        }
        (T::DayTimeInterval(s1, e1), T::DayTimeInterval(s2, e2)) => {
            Some(T::DayTimeInterval((*s1).min(*s2), (*e1).max(*e2)))
        }
        (T::Time(p1), T::Time(p2)) => Some(T::Time((*p1).max(*p2))),
        (T::Array(x, nx), T::Array(y, ny)) => {
            Some(T::Array(Box::new(find_tightest_common_type(x, y, ansi)?), *nx || *ny))
        }
        (T::Map(k1, v1, n1), T::Map(k2, v2, n2)) => Some(T::Map(
            Box::new(find_tightest_common_type(k1, k2, ansi)?),
            Box::new(find_tightest_common_type(v1, v2, ansi)?),
            *n1 || *n2,
        )),
        (T::Struct(f1), T::Struct(f2)) if f1.len() == f2.len() => {
            let mut fields = Vec::with_capacity(f1.len());
            for (x, y) in f1.iter().zip(f2) {
                if !x.name.eq_ignore_ascii_case(&y.name) {
                    return None;
                }
                fields.push(crate::ir::Field {
                    name: x.name.clone(),
                    ty: find_tightest_common_type(&x.ty, &y.ty, ansi)?,
                    nullable: x.nullable || y.nullable,
                });
            }
            Some(T::Struct(fields))
        }
        _ => None,
    }
}

fn find_wider_type_for_decimal(a: &T, b: &T) -> Option<T> {
    match (a, b) {
        (f, T::Decimal(..)) | (T::Decimal(..), f) if is_fractional(f) => Some(T::Double),
        (x, y) if matches!(x, T::Decimal(..)) || matches!(y, T::Decimal(..)) => {
            let (p1, s1) = types::integral_decimal(x)?;
            let (p2, s2) = types::integral_decimal(y)?;
            let s = s1.max(s2);
            let int = (i16::from(p1) - i16::from(s1)).max(i16::from(p2) - i16::from(s2));
            let p = (int + i16::from(s)).min(38) as u8;
            let clamped_scale = s.min((38 - int).max(0) as i8);
            Some(T::Decimal(p, clamped_scale))
        }
        _ => None,
    }
}

/// Spark `TypeCoercion.findWiderTypeForTwo` / `AnsiTypeCoercion.findWiderTypeForTwo`
/// for collection constructors (`array(...)`, `map(...)`).
pub fn collection_common_type(a: &T, b: &T, ansi: bool) -> Option<T> {
    if let Some(t) = find_tightest_common_type(a, b, ansi) {
        return Some(t);
    }
    if let Some(t) = find_wider_type_for_decimal(a, b) {
        return Some(t);
    }
    // String promotion (AnsiTypeCoercion.findWiderTypeForString vs TypeCoercion.stringPromotion).
    if ansi {
        match (a, b) {
            (T::String, i) | (i, T::String) if is_integral(i) => return Some(T::Long),
            (T::String, f) | (f, T::String) if is_fractional(f) || matches!(f, T::Decimal(..)) => {
                return Some(T::Double);
            }
            // `AnsiTypeCoercion.findWiderTypeForString` casts the string to TIME, but never to
            // an ANSI interval.
            (T::String, other) | (other, T::String) if is_atomic(other) || matches!(other, T::Time(_)) => {
                return Some(other.clone());
            }
            _ => {}
        }
    } else {
        match (a, b) {
            // `TypeCoercion.stringPromotion` covers every atomic type, TIME and the ANSI
            // intervals included.
            (T::String, other) | (other, T::String)
                if (is_atomic(other) || types::is_temporal_foundation(other))
                    && !matches!(other, T::Binary | T::Boolean) =>
            {
                return Some(T::String);
            }
            _ => {}
        }
    }
    match (a, b) {
        (T::Array(x, nx), T::Array(y, ny)) => {
            Some(T::Array(Box::new(collection_common_type(x, y, ansi)?), *nx || *ny))
        }
        (T::Map(k1, v1, n1), T::Map(k2, v2, n2)) => Some(T::Map(
            Box::new(collection_common_type(k1, k2, ansi)?),
            Box::new(collection_common_type(v1, v2, ansi)?),
            *n1 || *n2,
        )),
        (T::Struct(f1), T::Struct(f2)) if f1.len() == f2.len() => {
            let mut fields = Vec::with_capacity(f1.len());
            for (x, y) in f1.iter().zip(f2) {
                if !x.name.eq_ignore_ascii_case(&y.name) {
                    return None;
                }
                fields.push(crate::ir::Field {
                    name: x.name.clone(),
                    ty: collection_common_type(&x.ty, &y.ty, ansi)?,
                    nullable: x.nullable || y.nullable,
                });
            }
            Some(T::Struct(fields))
        }
        _ => None,
    }
}

fn has_string_type(t: &T) -> bool {
    // Matches Spark `TypeCoercion.hasStringType`: only StringType and nested ArrayType.
    match t {
        T::String => true,
        T::Array(e, _) => has_string_type(e),
        _ => false,
    }
}

/// Spark `findWiderCommonType(Seq[DataType])`: in Legacy mode partitions string-containing types
/// first so non-associative string promotions match Catalyst.
pub fn collection_wider_common_type(types: &[&T], ansi: bool) -> Option<T> {
    if !ansi {
        let mut ordered: Vec<&T> = Vec::with_capacity(types.len());
        for t in types {
            if has_string_type(t) && !ordered.contains(t) {
                ordered.push(t);
            }
        }
        for t in types {
            if !has_string_type(t) {
                ordered.push(t);
            }
        }
        let mut acc = T::Null;
        for t in ordered {
            acc = collection_common_type(&acc, t, false)?;
        }
        Some(acc)
    } else {
        let mut acc = T::Null;
        for t in types {
            acc = collection_common_type(&acc, t, true)?;
        }
        Some(acc)
    }
}

/// Spark `AnsiTypeCoercion.implicitCast` / `TypeCoercion.implicitCast` for concrete target types
/// (used by `GetMapValue` and `Get`).
fn can_implicit_cast_to(from: &T, to: &T, ansi: bool) -> bool {
    if from == to {
        return true;
    }
    if *to == T::Null {
        return false;
    }
    if *from == T::Null {
        return true;
    }
    // `Cast.canANSIStoreAssign` lets TIME widen to a higher precision only, while
    // `TypeCoercion.implicitCast` also narrows it, as it does any datetime. An ANSI interval
    // never changes its qualifier. A string casts to either, and either casts to a string in
    // both modes (`TypeCoercion.implicitCast` takes any atomic type to STRING); `bind_subscript`
    // refuses the legacy string-keyed lookup before it gets here.
    match (from, to) {
        (T::Time(p1), T::Time(p2)) => return !ansi || p1 <= p2,
        (T::String, t) if types::is_temporal_foundation(t) => return true,
        (t, T::String) if types::is_temporal_foundation(t) => return true,
        _ => {}
    }
    if ansi {
        match (from, to) {
            (T::String, other) if is_atomic(other) => true,
            (other, T::String) if is_atomic(other) && !matches!(other, T::Binary) => true,
            (a, b) if is_numeric(a) && is_numeric(b) => true,
            (a, b) if is_datetime(a) && is_datetime(b) => true,
            _ => false,
        }
    } else {
        match (from, to) {
            (a, b) if is_numeric(a) && is_numeric(b) => true,
            (a, b) if is_datetime(a) && is_datetime(b) => true,
            (T::String, b) if is_numeric(b) || is_datetime(b) || matches!(b, T::Binary) => true,
            (a, T::String) if is_atomic(a) => true,
            _ => false,
        }
    }
}

/// Whether Spark's implicit cast can take a map key or a lookup key from `from` to `to`, for
/// the two rules a common type does not already settle: no implicit cast changes an interval
/// qualifier (`Cast.canANSIStoreAssign` and `TypeCoercion.implicitCast` alike), and outside
/// ANSI mode none reaches into a STRUCT. Every other pair is left to the caller.
fn key_implicit_cast(from: &T, to: &T, ansi: bool) -> bool {
    match (from, to) {
        _ if types::same_type_ignore_nullability(from, to) => true,
        (T::YearMonthInterval(..), T::YearMonthInterval(..))
        | (T::DayTimeInterval(..), T::DayTimeInterval(..)) => false,
        (T::Array(a, _), T::Array(b, _)) => key_implicit_cast(a, b, ansi),
        (T::Map(k1, v1, _), T::Map(k2, v2, _)) => {
            key_implicit_cast(k1, k2, ansi) && key_implicit_cast(v1, v2, ansi)
        }
        (T::Struct(f1), T::Struct(f2)) => {
            ansi && f1.len() == f2.len()
                && f1.iter().zip(f2).all(|(x, y)| key_implicit_cast(&x.ty, &y.ty, ansi))
        }
        _ => true,
    }
}

/// Resolves a struct field case-insensitively, matching Spark's `FIELD_NOT_FOUND` (42704)
/// and `AMBIGUOUS_REFERENCE_TO_FIELDS` (42000). Fails closed with `U-case-collision` when
/// non-ASCII names participate in case-insensitive resolution (matching top-level `check_names`).
pub fn resolve_struct_field(fields: &[crate::ir::Field], name: &str) -> Result<usize> {
    if !name.is_ascii() || fields.iter().any(|f| !f.name.is_ascii()) {
        return Err(unsupported(
            "case-collision",
            "non-ASCII struct field in case-insensitive resolution",
        ));
    }
    let matches: Vec<usize> = fields
        .iter()
        .enumerate()
        .filter_map(|(i, f)| f.name.eq_ignore_ascii_case(name).then_some(i))
        .collect();
    match matches.as_slice() {
        [idx] => Ok(*idx),
        [] => Err(plain_analysis(
            "FIELD_NOT_FOUND",
            [
                format!("`{name}`"),
                fields.iter().map(|f| format!("`{}`", f.name)).collect::<Vec<_>>().join(", "),
            ],
        )),
        many => Err(plain_analysis(
            "AMBIGUOUS_REFERENCE_TO_FIELDS",
            [format!("`{name}`"), many.len().to_string()],
        )),
    }
}

fn may_carry_signed_zero(e: &Expr) -> bool {
    if !matches!(e.ty, T::Float | T::Double) {
        return false;
    }
    match e.kind {
        Kind::Lit(Literal::Float(v)) => v == 0.0 && v.is_sign_negative(),
        Kind::Lit(Literal::Double(v)) => v == 0.0 && v.is_sign_negative(),
        Kind::Lit(Literal::Null(_)) => false,
        _ => true,
    }
}

fn bind_array(d: FuncDef, mut a: Vec<Expr>, mut params: Params, ctx: &Ctx) -> Result<Expr> {
    if a.is_empty() {
        let ty = T::Array(Box::new(T::Null), false);
        return d.finish(a, params, ty, false, ctx, Fn("make_array", vec![]), false);
    }
    let ansi = ctx.mode == Mode::Ansi;
    let elem_types: Vec<&T> = a.iter().map(|x| &x.ty).collect();
    let elem_ty = collection_wider_common_type(&elem_types, ansi).ok_or_else(|| {
        let list = a
            .iter()
            .map(|e| format!("\"{}\"", types::spark_sql_type(&e.ty)))
            .collect::<Vec<_>>()
            .join(", ");
        analysis(
            "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
            ["\"array\"".into(), "`array`".into(), format!("[{list}]")],
        )
    })?;
    for x in &mut a {
        if x.ty != elem_ty {
            *x = cast(take(x), &elem_ty, ctx)?;
        }
    }
    let had_cn = params.options.iter().any(|(k, v)| k == "cn" && v == "1");
    let contains_null = had_cn || a.iter().any(|x| x.nullable);
    if contains_null && !had_cn {
        params.options.push(("cn".into(), "1".into()));
    }
    let fallible = a.iter().any(may_carry_signed_zero);
    let ty = T::Array(Box::new(elem_ty), contains_null);
    let body = Fn("make_array", (0..a.len()).map(Arg).collect());
    d.finish(a, params, ty, false, ctx, body, fallible)
}

fn bind_struct(d: FuncDef, a: Vec<Expr>, mut params: Params, ctx: &Ctx) -> Result<Expr> {
    let explicit_names: Vec<String> = params
        .options
        .iter()
        .filter(|(k, _)| k == "field")
        .map(|(_, v)| v.clone())
        .collect();
    let field_names: Vec<String> = if explicit_names.len() == a.len() {
        explicit_names
    } else {
        (0..a.len()).map(|i| format!("col{}", i + 1)).collect()
    };
    let prev_nulls: Option<Vec<bool>> = params
        .options
        .iter()
        .find(|(k, _)| k == "fnull")
        .map(|(_, v)| v.bytes().map(|b| b == b'1').collect());
    let fields: Vec<crate::ir::Field> = a
        .iter()
        .zip(field_names)
        .enumerate()
        .map(|(i, (x, name))| {
            let prev = prev_nulls.as_ref().and_then(|v| v.get(i).copied()).unwrap_or(false);
            crate::ir::Field { name, ty: x.ty.clone(), nullable: prev || x.nullable }
        })
        .collect();
    if fields.iter().any(|f| f.nullable) {
        let mask: String = fields.iter().map(|f| if f.nullable { '1' } else { '0' }).collect();
        if let Some((_, v)) = params.options.iter_mut().find(|(k, _)| k == "fnull") {
            *v = mask;
        } else {
            params.options.push(("fnull".into(), mask));
        }
    }
    let fallible = a.iter().any(may_carry_signed_zero);
    let ty = T::Struct(fields);
    let body = Fn("make_array", (0..a.len()).map(Arg).collect());
    d.finish(a, params, ty, false, ctx, body, fallible)
}

/// Normalized literal key for static duplicate detection (handles Decimal precision/scale aliasing).
#[derive(PartialEq, Eq)]
enum StaticMapKey<'a> {
    Bool(bool),
    Int(i64),
    Decimal(i128, i8),
    Str(&'a str),
    Bin(&'a [u8]),
    Date(i32),
    Ts(i64),
    TsNtz(i64),
    YearMonth(i32),
    DayTime(i64),
    Time(i64),
}

fn normalize_decimal(mut val: i128, mut scale: i8) -> (i128, i8) {
    if val == 0 {
        return (0, 0);
    }
    while scale > 0 && val % 10 == 0 {
        val /= 10;
        scale -= 1;
    }
    (val, scale)
}

pub(crate) fn map_keys_statically_safe(a: &[Expr]) -> bool {
    let mut keys: Vec<StaticMapKey<'_>> = Vec::with_capacity(a.len() / 2);
    for i in (0..a.len()).step_by(2) {
        let Kind::Lit(lit) = &a[i].kind else {
            return false;
        };
        let key = match lit {
            Literal::Boolean(b) => StaticMapKey::Bool(*b),
            Literal::Byte(v) => StaticMapKey::Int(i64::from(*v)),
            Literal::Short(v) => StaticMapKey::Int(i64::from(*v)),
            Literal::Int(v) => StaticMapKey::Int(i64::from(*v)),
            Literal::Long(v) => StaticMapKey::Int(*v),
            Literal::Decimal { value, scale, .. } => {
                let (v, s) = normalize_decimal(*value, *scale);
                StaticMapKey::Decimal(v, s)
            }
            Literal::String(s) => StaticMapKey::Str(s.as_str()),
            Literal::Binary(b) => StaticMapKey::Bin(b.as_slice()),
            Literal::Date(d) => StaticMapKey::Date(*d),
            Literal::Timestamp(us) => StaticMapKey::Ts(*us),
            Literal::LocalTimestamp(us) | Literal::TimestampNtz(us) => StaticMapKey::TsNtz(*us),
            // Every key shares one type here, so equal literals are exactly the duplicates.
            Literal::YearMonthInterval { months, .. } => StaticMapKey::YearMonth(*months),
            Literal::DayTimeInterval { micros, .. } => StaticMapKey::DayTime(*micros),
            Literal::Time { nanos, .. } => StaticMapKey::Time(*nanos),
            Literal::Null(_)
            | Literal::Float(_)
            | Literal::Double(_)
            | Literal::CalendarInterval { .. }
            | Literal::TimestampNanos { .. }
            | Literal::LocalTimestampNanos { .. } => return false,
        };
        if keys.contains(&key) {
            return false;
        }
        keys.push(key);
    }
    true
}

fn bind_map(d: FuncDef, mut a: Vec<Expr>, mut params: Params, ctx: &Ctx) -> Result<Expr> {
    if a.len() % 2 != 0 {
        return Err(plain_analysis(
            "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
            [
                "`map`".into(),
                "2n (n > 0)".into(),
                a.len().to_string(),
                "https://spark.apache.org/docs/latest".into(),
            ],
        ));
    }
    if a.is_empty() {
        let ty = T::Map(Box::new(T::Null), Box::new(T::Null), false);
        return d.finish(a, params, ty, false, ctx, Fn("make_array", vec![]), false);
    }
    let ansi = ctx.mode == Mode::Ansi;
    let key_types: Vec<&T> = (0..a.len()).step_by(2).map(|i| &a[i].ty).collect();
    let key_ty = collection_wider_common_type(&key_types, ansi).ok_or_else(|| {
        let list = key_types
            .iter()
            .map(|t| format!("\"{}\"", types::spark_sql_type(t)))
            .collect::<Vec<_>>()
            .join(", ");
        analysis(
            "DATATYPE_MISMATCH.CREATE_MAP_KEY_DIFF_TYPES",
            ["\"map\"".into(), "`map`".into(), format!("[{list}]")],
        )
    })?;
    let val_types: Vec<&T> = (1..a.len()).step_by(2).map(|i| &a[i].ty).collect();
    let val_ty = collection_wider_common_type(&val_types, ansi).ok_or_else(|| {
        let list = val_types
            .iter()
            .map(|t| format!("\"{}\"", types::spark_sql_type(t)))
            .collect::<Vec<_>>()
            .join(", ");
        analysis(
            "DATATYPE_MISMATCH.CREATE_MAP_VALUE_DIFF_TYPES",
            ["\"map\"".into(), "`map`".into(), format!("[{list}]")],
        )
    })?;
    if types::contains_map(&key_ty) {
        return Err(analysis(
            "DATATYPE_MISMATCH.INVALID_MAP_KEY_TYPE",
            ["\"map\"".into(), format!("\"{}\"", types::spark_sql_type(&key_ty))],
        ));
    }
    for i in (0..a.len()).step_by(2) {
        if a[i].ty != key_ty {
            a[i] = cast(take(&mut a[i]), &key_ty, ctx)?;
        }
        if a[i + 1].ty != val_ty {
            a[i + 1] = cast(take(&mut a[i + 1]), &val_ty, ctx)?;
        }
    }
    let had_vcn = params.options.iter().any(|(k, v)| k == "vcn" && v == "1");
    let val_contains_null = had_vcn || (1..a.len()).step_by(2).any(|i| a[i].nullable);
    if val_contains_null && !had_vcn {
        params.options.push(("vcn".into(), "1".into()));
    }
    let fallible = !map_keys_statically_safe(&a) || a.iter().any(may_carry_signed_zero);
    let ty = T::Map(Box::new(key_ty), Box::new(val_ty), val_contains_null);
    let body = Fn("spark_create_map", (0..a.len()).map(Arg).collect());
    d.finish(a, params, ty, false, ctx, body, fallible)
}

/// Evaluates a constant integral expression strictly in its own Spark type and `EvalMode`,
/// returning `None` if nullable, non-foldable, unsupported/unhandled, or overflowing in ANSI mode.
fn eval_const_integral(e: &Expr) -> Option<i64> {
    if e.nullable || !e.foldable() {
        return None;
    }
    let wrap_width = |v: i64, ty: &T| -> Option<i64> {
        match ty {
            T::Byte => Some(i64::from(v as i8)),
            T::Short => Some(i64::from(v as i16)),
            T::Int => Some(i64::from(v as i32)),
            T::Long => Some(v),
            _ => None,
        }
    };
    let checked_width = |v: i128, ty: &T| -> Option<i64> {
        match ty {
            T::Byte => i8::try_from(v).ok().map(i64::from),
            T::Short => i16::try_from(v).ok().map(i64::from),
            T::Int => i32::try_from(v).ok().map(i64::from),
            T::Long => i64::try_from(v).ok(),
            _ => None,
        }
    };
    match &e.kind {
        Kind::Lit(Literal::Byte(v)) => Some(i64::from(*v)),
        Kind::Lit(Literal::Short(v)) => Some(i64::from(*v)),
        Kind::Lit(Literal::Int(v)) => Some(i64::from(*v)),
        Kind::Lit(Literal::Long(v)) => Some(*v),
        Kind::Call(bc, args) => {
            let ansi = bc.ctx.mode == Mode::Ansi;
            match bc.def.id {
                Func::Positive => eval_const_integral(args.first()?),
                Func::Negative => {
                    let v = eval_const_integral(args.first()?)?;
                    if ansi {
                        checked_width(-i128::from(v), &e.ty)
                    } else {
                        wrap_width(v.wrapping_neg(), &e.ty)
                    }
                }
                Func::Abs => {
                    let v = eval_const_integral(args.first()?)?;
                    if ansi {
                        checked_width(i128::from(v).abs(), &e.ty)
                    } else {
                        wrap_width(v.wrapping_abs(), &e.ty)
                    }
                }
                Func::Add if args.len() == 2 => {
                    let l = eval_const_integral(&args[0])?;
                    let r = eval_const_integral(&args[1])?;
                    if ansi {
                        checked_width(i128::from(l) + i128::from(r), &e.ty)
                    } else {
                        wrap_width(l.wrapping_add(r), &e.ty)
                    }
                }
                Func::Sub if args.len() == 2 => {
                    let l = eval_const_integral(&args[0])?;
                    let r = eval_const_integral(&args[1])?;
                    if ansi {
                        checked_width(i128::from(l) - i128::from(r), &e.ty)
                    } else {
                        wrap_width(l.wrapping_sub(r), &e.ty)
                    }
                }
                Func::Mul if args.len() == 2 => {
                    let l = eval_const_integral(&args[0])?;
                    let r = eval_const_integral(&args[1])?;
                    if ansi {
                        checked_width(i128::from(l) * i128::from(r), &e.ty)
                    } else {
                        wrap_width(l.wrapping_mul(r), &e.ty)
                    }
                }
                Func::Cast if matches!(e.ty, T::Byte | T::Short | T::Int | T::Long) => {
                    let inner = args.first()?;
                    if !is_integral(&inner.ty) {
                        return None;
                    }
                    let v = eval_const_integral(inner)?;
                    let cast_mode = bc.params.mode(&bc.ctx);
                    if cast_mode != Mode::Legacy {
                        checked_width(i128::from(v), &e.ty)
                    } else {
                        wrap_width(v, &e.ty)
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Evaluates a safe constant integral ordinal expression and applies Spark's `Number.intValue()`
/// (`as i32`) ONLY after exact typed evaluation succeeds without overflow.
pub(crate) fn eval_const_int_ordinal(e: &Expr) -> Option<i32> {
    eval_const_integral(e).map(|v| v as i32)
}

fn compute_array_extract_nullability(
    arr: &Expr,
    idx: &Expr,
    mut params: Params,
    contains_null: bool,
    fail_on_error: bool,
    one_based: bool,
) -> Result<(bool, Params)> {
    if let Some((_, v)) = params.options.iter().find(|(k, _)| k == "elem_nullable") {
        let n = match v.as_str() {
            "0" => false,
            "1" => true,
            _ => return Err(Status::internal("invalid elem_nullable option")),
        };
        return Ok((n, params));
    }
    if idx.foldable() && !idx.nullable {
        let ord = eval_const_int_ordinal(idx);
        let elem_nullability = |elems: &[Expr], ord: i32| -> bool {
            let ord64 = i64::from(ord);
            if one_based {
                if ord64 == 0 {
                    false
                } else if (elems.len() as u64) < ord64.unsigned_abs() {
                    !fail_on_error
                } else if ord64 < 0 {
                    elems[(elems.len() as i64 + ord64) as usize].nullable
                } else {
                    elems[(ord64 - 1) as usize].nullable
                }
            } else if ord64 >= 0 && (ord64 as usize) < elems.len() {
                elems[ord64 as usize].nullable
            } else {
                !fail_on_error
            }
        };
        if let Some(ord) = ord {
            let computed = match &arr.kind {
                Kind::Call(bc, elems) if bc.def.id == Func::Array => {
                    Some(elem_nullability(elems, ord))
                }
                Kind::Call(bc, args) if bc.def.id == Func::ArrayStructExtract => {
                    if let Some(inner) = args.first()
                        && let Kind::Call(inner_bc, elems) = &inner.kind
                        && inner_bc.def.id == Func::Array
                    {
                        // Spark complexTypeExtractors.scala:343-344:
                        // `nullability(elements, intOrdinal) || field.nullable`
                        // Use the struct field's own nullability, NOT the outer array's containsNull.
                        let field_ord = bc
                            .params
                            .options
                            .iter()
                            .find(|(k, _)| k == "ord")
                            .and_then(|(_, v)| v.parse::<usize>().ok());
                        let field_nullable = match (&inner.ty, field_ord) {
                            (T::Array(elem_ty, _), Some(fo)) => match elem_ty.as_ref() {
                                T::Struct(fields) => fields.get(fo).map_or(true, |f| f.nullable),
                                _ => true,
                            },
                            _ => true,
                        };
                        Some(elem_nullability(elems, ord) || field_nullable)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(n) = computed {
                params.options.push(("elem_nullable".into(), if n { "1" } else { "0" }.into()));
                return Ok((n, params));
            }
        }
        Ok((true, params))
    } else if fail_on_error {
        Ok((contains_null || arr.nullable, params))
    } else {
        Ok((true, params))
    }
}

fn bind_subscript(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let ansi = ctx.mode == Mode::Ansi;
    match a[0].ty.clone() {
        T::Array(elem, _)
            if matches!(elem.as_ref(), T::Struct(_))
                && matches!(a[1].kind, Kind::Lit(Literal::String(_))) =>
        {
            let T::Struct(fields) = elem.as_ref() else { unreachable!() };
            let Kind::Lit(Literal::String(field_name)) = &a[1].kind else { unreachable!() };
            let field_name = field_name.clone();
            let ord = resolve_struct_field(fields, &field_name)?;
            Func::ArrayStructExtract.definition().bind_with(
                vec![a.remove(0)],
                Params {
                    options: vec![("ord".into(), ord.to_string()), ("name".into(), field_name)],
                    ..Params::default()
                },
                ctx,
            )
        }
        T::Array(elem, contains_null) => {
            // Spark `SimplifyExtractValueOps` (`ComplexTypes.scala:56`) only folds `GetArrayItem`
            // when the ordinal is originally `IntegerType` (`IntegerLiteral`), NOT `Byte`/`Short`/
            // `Long`. Record non-INT ordinals before widening `Byte`/`Short`/`Null` to `Int`.
            let mut params = params;
            if a[1].ty != T::Int && !params.options.iter().any(|(k, _)| k == "non_int_idx") {
                params.options.push(("non_int_idx".into(), "1".into()));
            }
            match a[1].ty {
                T::Int | T::Long => {}
                T::Byte | T::Short | T::Null => a[1] = cast(take(&mut a[1]), &T::Int, ctx)?,
                // A field of an array that holds no struct (`a.f`, `getField`): Spark's
                // mismatch prints the array, whose text is not known here.
                T::String => return Err(unsupported("field-extract", "field of an array that holds no struct")),
                _ => return Err(mismatch("[]", &a[1], 1, "INTEGRAL")),
            }
            let (nullable, params) = compute_array_extract_nullability(
                &a[0],
                &a[1],
                params,
                contains_null,
                ansi,
                false,
            )?;
            let body = if !nullable && a[1].nullable {
                let refuse = rejection("U-element-at-null-index").cast(&elem);
                Arg(0).post("IS NULL").branch(
                    null(&elem),
                    Arg(1).post("IS NULL").branch(refuse, Fn("spark_array_extract", vec![Arg(0), Arg(1)])),
                )
            } else {
                Fn("spark_array_extract", vec![Arg(0), Arg(1)])
            };
            d.finish(a, params, *elem, nullable, ctx, body, ansi)
        }
        T::Map(k_ty, v_ty, _) => {
            // Spark `CollationTypeCoercion.scala:75-82` allows casting a STRING literal (not a
            // column or cast expression) to BOOLEAN in Legacy GetMapValue.
            let legacy_str_lit_to_bool =
                !ansi && *k_ty == T::Boolean && matches!(a[1].kind, Kind::Lit(Literal::String(_)));
            // Outside ANSI mode only a string literal is proven to cast to a TIME or interval
            // key, and a TIME or interval looked up in a string-keyed map is not proven at all.
            if !ansi
                && ((a[1].ty == T::String
                    && types::is_temporal_foundation(&k_ty)
                    && !matches!(a[1].kind, Kind::Lit(Literal::String(_))))
                    || (*k_ty == T::String && types::is_temporal_foundation(&a[1].ty)))
            {
                return Err(unsupported("type", "interval/time map key coerced with a string"));
            }
            // Spark casts TIME implicitly to and from a DATE or TIMESTAMP key in both modes,
            // and a nested key wherever its nullability allows; neither cast is proven here.
            // A nested key that Spark provably refuses falls through to the mismatch below.
            let time_with_datetime = matches!(
                (&a[1].ty, k_ty.as_ref()),
                (T::Time(_), other) | (other, T::Time(_)) if is_datetime(other)
            );
            let nested_temporal = a[1].ty != *k_ty
                && types::is_complex(&a[1].ty)
                && types::is_complex(&k_ty)
                && (types::contains_temporal_foundation(&a[1].ty)
                    || types::contains_temporal_foundation(&k_ty))
                && key_implicit_cast(&a[1].ty, &k_ty, ansi);
            if time_with_datetime || nested_temporal {
                return Err(unsupported(
                    "cast-pair",
                    format!("implicit cast of map key {:?} to {:?}", a[1].ty, k_ty),
                ));
            }
            if !legacy_str_lit_to_bool && !can_implicit_cast_to(&a[1].ty, &k_ty, ansi) {
                return Err(mismatch("[]", &a[1], 1, &types::spark_sql_type(&k_ty)));
            }
            let mut params = params;
            if let Kind::Lit(Literal::String(raw_k)) = &a[1].kind
                && !params.options.iter().any(|(k, _)| k == "key_name")
            {
                params.options.push(("key_name".into(), raw_k.clone()));
            }
            if a[1].ty != *k_ty {
                a[1] = cast(take(&mut a[1]), &k_ty, ctx)?;
            }
            d.finish(a, params, *v_ty, true, ctx, Fn("spark_map_extract", vec![Arg(0), Arg(1)]), false)
        }
        T::Struct(fields) => {
            let Kind::Lit(Literal::String(field_name)) = &a[1].kind else {
                let extraction = params
                    .options
                    .iter()
                    .find(|(k, _)| k == "key_label")
                    .map(|(_, v)| v.clone())
                    .or_else(|| match &a[1].kind {
                        Kind::Lit(l) => types::literal(l).map(|f| f.name).ok(),
                        _ => None,
                    })
                    .unwrap_or_else(|| types::spark_sql_type(&a[1].ty));
                return Err(plain_analysis("INVALID_EXTRACT_FIELD_TYPE", [format!("\"{extraction}\"")]));
            };
            let field_name = field_name.clone();
            let ord = resolve_struct_field(&fields, &field_name)?;
            Func::StructExtract.definition().bind_with(
                vec![a.remove(0)],
                Params {
                    options: vec![("ord".into(), ord.to_string()), ("name".into(), field_name)],
                    ..Params::default()
                },
                ctx,
            )
        }
        // Spark `ExtractValue.applyOrNull` resolves any NullType base to Literal(null, NullType).
        T::Null => Ok(Expr::null(T::Null)),
        other => Err(plain_analysis(
            "INVALID_EXTRACT_BASE_FIELD_TYPE",
            ["\"\"".into(), format!("\"{}\"", types::spark_sql_type(&other))],
        )),
    }
}

fn bind_get(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let ansi = ctx.mode == Mode::Ansi;
    let (elem, contains_null) = match &a[0].ty {
        T::Array(e, cn) => ((**e).clone(), *cn),
        _ => return Err(mismatch("get", &a[0], 0, "ARRAY")),
    };
    if a[1].ty != T::Int {
        if can_implicit_cast_to(&a[1].ty, &T::Int, ansi) {
            a[1] = cast(take(&mut a[1]), &T::Int, ctx)?;
        } else {
            return Err(mismatch("get", &a[1], 1, "INT"));
        }
    }
    let (nullable, params) =
        compute_array_extract_nullability(&a[0], &a[1], params, contains_null, false, false)?;
    d.finish(a, params, elem, nullable, ctx, Fn("spark_array_extract", vec![Arg(0), Arg(1)]), false)
}

fn bind_element_at(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let is_try = d.id == Func::TryElementAt;
    let ansi = ctx.mode == Mode::Ansi;
    match a[0].ty.clone() {
        T::Array(elem, contains_null) => {
            // ElementAt.inputTypes: INT (Byte/Short widen to INT; untyped NULL is rejected).
            match a[1].ty {
                T::Int => {}
                T::Byte | T::Short => a[1] = cast(take(&mut a[1]), &T::Int, ctx)?,
                _ => return Err(mismatch(d.name, &a[1], 1, "INT")),
            }
            let literal_safe =
                matches!(a[1].kind, Kind::Lit(Literal::Int(i)) if i != 0) && (is_try || !ansi);
            // computeNullabilityFromArray ignores the index's own nullability for ElementAt in ANSI.
            let (nullable, params) = compute_array_extract_nullability(
                &a[0],
                &a[1],
                params,
                contains_null,
                !is_try && ansi,
                true,
            )?;
            let body = if !is_try && !nullable && a[1].nullable {
                let refuse = rejection("U-element-at-null-index").cast(&elem);
                Arg(0).post("IS NULL").branch(
                    null(&elem),
                    Arg(1).post("IS NULL").branch(refuse, Fn("spark_array_extract", vec![Arg(0), Arg(1)])),
                )
            } else {
                Fn("spark_array_extract", vec![Arg(0), Arg(1)])
            };
            d.finish(a, params, *elem, nullable, ctx, body, !literal_safe)
        }
        T::Map(k_ty, v_ty, _) => {
            // Spark `collectionOperations.scala:2868-2871` ALWAYS uses
            // `TypeCoercion.findTightestCommonType` (where Float + Int -> Float even in ANSI).
            // Spark then casts the map and the key implicitly to that type and keeps a side it
            // cannot cast as it is, so the two key types still differ and the pair is rejected.
            let common = find_tightest_common_type(&k_ty, &a[1].ty, false).filter(|common| {
                key_implicit_cast(&k_ty, common, ansi) && key_implicit_cast(&a[1].ty, common, ansi)
            });
            let Some(common) = common else {
                return Err(analysis(
                    "DATATYPE_MISMATCH.MAP_FUNCTION_DIFF_TYPES",
                    [
                        format!("\"{}\"", d.name),
                        format!("`{}`", d.name),
                        "\"MAP\"".into(),
                        format!("\"{}\"", types::spark_sql_type(&a[0].ty)),
                        format!("\"{}\"", types::spark_sql_type(&a[1].ty)),
                    ],
                ));
            };
            if *k_ty != T::Null && common != *k_ty {
                // Widening the map key type without rewriting the map is only lossless when the
                // Variant physical encoding is identical (Integral->Integral or Float->Double).
                // Spark's cast truncates a TIME key to the target precision, and a Connect
                // literal may carry digits beyond its declared one, so a temporal key stays
                // as it is only where the recursive widening is a proven no-op (TIME(9)).
                let same_variant_encoding = (is_integral(&k_ty) && is_integral(&common))
                    || (*k_ty == T::Float && common == T::Double)
                    || (types::contains_temporal_foundation(&k_ty)
                        && types::complex_widen_node(&k_ty, &common, true)
                            .is_some_and(|node| node.is_noop()));
                if !same_variant_encoding {
                    return Err(unsupported(
                        "cast-pair",
                        format!("widen map key {:?} to {common:?} in {}", k_ty, d.name),
                    ));
                }
            }
            if a[1].ty != common && common != T::Null {
                a[1] = cast(take(&mut a[1]), &common, ctx)?;
            }
            d.finish(a, params, *v_ty, true, ctx, Fn("spark_map_extract", vec![Arg(0), Arg(1)]), false)
        }
        _ => Err(mismatch(d.name, &a[0], 0, "ARRAY or MAP")),
    }
}

fn bind_size(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    // Size / Cardinality: Spark evaluates NullType at resolution time (`NULL` in ANSI, `-1` when
    // `legacy.sizeOfNull=true` and ANSI is off), distinct from `array_size` which evaluates input.
    match a[0].ty {
        T::Array(..) | T::Map(..) => {}
        T::Null => {
            return if ctx.legacy_size_of_null {
                Expr::lit(Literal::Int(-1))
            } else {
                Ok(Expr::null(T::Int))
            };
        }
        _ => return Err(mismatch("size", &a[0], 0, "ARRAY or MAP")),
    }
    let nullable = !ctx.legacy_size_of_null && a[0].nullable;
    d.finish(a, params, T::Int, nullable, ctx, Fn("spark_collection_size", vec![Arg(0)]), false)
}

fn bind_array_size(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    match a[0].ty {
        T::Array(..) => {}
        T::Null => {
            if !a[0].fallible() && matches!(a[0].kind, Kind::Lit(Literal::Null(_))) {
                return Ok(Expr::null(T::Int));
            }
        }
        _ => return Err(mismatch("array_size", &a[0], 0, "ARRAY")),
    }
    let nullable = a[0].nullable;
    d.finish(a, params, T::Int, nullable, ctx, Fn("spark_collection_size", vec![Arg(0)]), false)
}

fn bind_struct_extract(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let T::Struct(fields) = &a[0].ty else {
        return Err(Status::internal("struct_extract requires Struct input"));
    };
    let ord = params
        .options
        .iter()
        .find(|(k, _)| k == "ord")
        .and_then(|(_, v)| v.parse::<usize>().ok())
        .filter(|&i| i < fields.len())
        .ok_or_else(|| Status::internal("struct_extract missing valid ordinal"))?;
    let field = &fields[ord];
    let ty = field.ty.clone();
    let nullable = a[0].nullable || field.nullable;
    d.finish(a, params, ty, nullable, ctx, Fn("spark_struct_extract", vec![Arg(0)]), false)
}

fn bind_array_struct_extract(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let T::Array(elem, elem_null) = &a[0].ty else {
        return Err(Status::internal("array_struct_extract requires Array<Struct> input"));
    };
    let T::Struct(fields) = elem.as_ref() else {
        return Err(Status::internal("array_struct_extract requires Array<Struct> input"));
    };
    let ord = params
        .options
        .iter()
        .find(|(k, _)| k == "ord")
        .and_then(|(_, v)| v.parse::<usize>().ok())
        .filter(|&i| i < fields.len())
        .ok_or_else(|| Status::internal("array_struct_extract missing valid ordinal"))?;
    let field = &fields[ord];
    let ty = T::Array(Box::new(field.ty.clone()), *elem_null || field.nullable);
    let nullable = a[0].nullable;
    d.finish(a, params, ty, nullable, ctx, Fn("spark_array_struct_extract", vec![Arg(0)]), false)
}

fn find_wider_type_without_string_promotion(a: &T, b: &T, ansi: bool) -> Option<T> {
    if let Some(t) = find_tightest_common_type(a, b, ansi) {
        return Some(t);
    }
    if let Some(t) = find_wider_type_for_decimal(a, b) {
        return Some(t);
    }
    match (a, b) {
        (T::Array(x, nx), T::Array(y, ny)) => Some(T::Array(
            Box::new(find_wider_type_without_string_promotion(x, y, ansi)?),
            *nx || *ny,
        )),
        (T::Map(k1, v1, n1), T::Map(k2, v2, n2)) => Some(T::Map(
            Box::new(find_wider_type_without_string_promotion(k1, k2, ansi)?),
            Box::new(find_wider_type_without_string_promotion(v1, v2, ansi)?),
            *n1 || *n2,
        )),
        (T::Struct(f1), T::Struct(f2)) if f1.len() == f2.len() => {
            let mut fields = Vec::with_capacity(f1.len());
            for (x, y) in f1.iter().zip(f2) {
                if !x.name.eq_ignore_ascii_case(&y.name) {
                    return None;
                }
                fields.push(crate::ir::Field {
                    name: x.name.clone(),
                    ty: find_wider_type_without_string_promotion(&x.ty, &y.ty, ansi)?,
                    nullable: x.nullable || y.nullable,
                });
            }
            Some(T::Struct(fields))
        }
        _ => None,
    }
}

fn bind_map_sort(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if !types::contains_map(&a[0].ty) {
        return Err(Status::internal("map_sort requires a type containing MAP"));
    }
    let ty = a[0].ty.clone();
    let nullable = a[0].nullable;
    d.finish(a, params, ty, nullable, ctx, Fn("spark_map_sort", vec![Arg(0)]), false)
}

fn bind_map_contains_key(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[1].ty == T::Null {
        return Err(analysis(
            "DATATYPE_MISMATCH.NULL_TYPE",
            ["\"map_contains_key\"".into(), "`map_contains_key`".into()],
        ));
    }
    let T::Map(kt, vt, vcn) = a[0].ty.clone() else {
        return Err(analysis(
            "DATATYPE_MISMATCH.MAP_FUNCTION_DIFF_TYPES",
            [
                "\"map_contains_key\"".into(),
                "`map_contains_key`".into(),
                "\"MAP\"".into(),
                sql_type(&a[0].ty),
                sql_type(&a[1].ty),
            ],
        ));
    };
    // Spark MapContainsKey uses non-ANSI TypeCoercion.findWiderTypeWithoutStringPromotionForTwo
    // (Int + Float -> Float even under ANSI, Decimal widening allowed, struct field names must match).
    let Some(common_k) = find_wider_type_without_string_promotion(&kt, &a[1].ty, false) else {
        return Err(analysis(
            "DATATYPE_MISMATCH.MAP_FUNCTION_DIFF_TYPES",
            [
                "\"map_contains_key\"".into(),
                "`map_contains_key`".into(),
                "\"MAP\"".into(),
                sql_type(&a[0].ty),
                sql_type(&a[1].ty),
            ],
        ));
    };
    if types::contains_map(&common_k) {
        return Err(analysis(
            "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE",
            [
                "\"map_contains_key\"".into(),
                "`map_contains_key`".into(),
                sql_type(&common_k),
            ],
        ));
    }
    let target_map = T::Map(Box::new(common_k.clone()), vt, vcn);
    if a[0].ty != target_map && types::complex_widen_node(&a[0].ty, &target_map, false).is_none() {
        // When key widening is lossy (e.g. MAP<INT, V> vs FLOAT key), follow Spark's exact
        // `MapContainsKey.replacement = ArrayContains(MapKeys(left), right)` so map key
        // uniqueness is never violated by widening.
        let keys = Func::MapKeys.bind(vec![take(&mut a[0])], ctx)?;
        return Func::ArrayContains.bind(vec![keys, take(&mut a[1])], ctx);
    }
    if a[0].ty != target_map {
        a[0] = cast(take(&mut a[0]), &target_map, ctx)?;
    }
    if a[1].ty != common_k {
        a[1] = cast(take(&mut a[1]), &common_k, ctx)?;
    }
    // Spark MapContainsKey replaces with ArrayContains(MapKeys(left), right), where MapKeys
    // produces ArrayType(keyType, containsNull = true), so nullable is always true.
    d.finish(a, params, T::Boolean, true, ctx, Fn("spark_map_contains_key", vec![Arg(0), Arg(1)]), false)
}

fn bind_map_keys(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    // Spark MapKeys extends ExpectsInputTypes (AbstractMapType): NullType (including
    // `raise_error`) is replaced with `Literal(null, MapType(NullType, NullType))` during analysis.
    if a[0].ty == T::Null {
        return Ok(Expr::null(T::Array(Box::new(T::Null), true)));
    }
    let T::Map(kt, _, _) = a[0].ty.clone() else {
        return Err(mismatch("map_keys", &a[0], 0, "MAP"));
    };
    let nullable = a[0].nullable;
    // Spark MapKeys.dataType = ArrayType(keyType) where containsNull defaults to true.
    let ty = T::Array(kt, true);
    d.finish(a, params, ty, nullable, ctx, Fn("spark_map_keys", vec![Arg(0)]), false)
}

fn bind_map_values(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty == T::Null {
        return Ok(Expr::null(T::Array(Box::new(T::Null), true)));
    }
    let T::Map(_, vt, _) = a[0].ty.clone() else {
        return Err(mismatch("map_values", &a[0], 0, "MAP"));
    };
    let nullable = a[0].nullable;
    // Spark MapValues.dataType = ArrayType(valueType) where containsNull defaults to true.
    let ty = T::Array(vt, true);
    d.finish(a, params, ty, nullable, ctx, Fn("spark_map_values", vec![Arg(0)]), false)
}

fn bind_map_entries(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty == T::Null {
        let entry_struct = T::Struct(vec![
            crate::ir::Field { name: "key".into(), ty: T::Null, nullable: false },
            crate::ir::Field { name: "value".into(), ty: T::Null, nullable: true },
        ]);
        return Ok(Expr::null(T::Array(Box::new(entry_struct), false)));
    }
    let T::Map(kt, vt, vcn) = a[0].ty.clone() else {
        return Err(mismatch("map_entries", &a[0], 0, "MAP"));
    };
    let nullable = a[0].nullable;
    let entry_struct = T::Struct(vec![
        crate::ir::Field { name: "key".into(), ty: *kt, nullable: false },
        crate::ir::Field { name: "value".into(), ty: *vt, nullable: vcn },
    ]);
    let ty = T::Array(Box::new(entry_struct), false);
    // Positional Variant encoding of MAP ([[k, v], ...]) is identical to ARRAY<STRUCT<key, value>>.
    d.finish(a, params, ty, nullable, ctx, Arg(0), false)
}

fn bind_array_contains(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty == T::Null || a[1].ty == T::Null {
        return Err(analysis(
            "DATATYPE_MISMATCH.NULL_TYPE",
            ["\"array_contains\"".into(), "`array_contains`".into()],
        ));
    }
    let T::Array(et, cn) = a[0].ty.clone() else {
        return Err(mismatch("array_contains", &a[0], 0, "ARRAY"));
    };
    // Spark ArrayContains uses non-ANSI TypeCoercion.findWiderTypeWithoutStringPromotionForTwo
    // (Int + Float -> Float even under ANSI, Decimal widening allowed, struct field names must match).
    let Some(common_e) = find_wider_type_without_string_promotion(&et, &a[1].ty, false) else {
        return Err(analysis(
            "DATATYPE_MISMATCH.ARRAY_FUNCTION_DIFF_TYPES",
            [
                "\"array_contains\"".into(),
                "`array_contains`".into(),
                "\"ARRAY\"".into(),
                sql_type(&a[0].ty),
                sql_type(&a[1].ty),
            ],
        ));
    };
    if types::contains_map(&common_e) {
        return Err(analysis(
            "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE",
            [
                "\"array_contains\"".into(),
                "`array_contains`".into(),
                sql_type(&common_e),
            ],
        ));
    }
    let target_arr = T::Array(Box::new(common_e.clone()), cn);
    if a[0].ty != target_arr {
        a[0] = cast(take(&mut a[0]), &target_arr, ctx)?;
    }
    if a[1].ty != common_e {
        a[1] = cast(take(&mut a[1]), &common_e, ctx)?;
    }
    let nullable = a[0].nullable || a[1].nullable || cn;
    d.finish(a, params, T::Boolean, nullable, ctx, Fn("spark_array_contains", vec![Arg(0), Arg(1)]), false)
}

fn bind_reverse(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty == T::Null && is_null_lit(&a[0]) {
        return Ok(Expr::null(T::String));
    }
    match &a[0].ty {
        T::Array(..) | T::String | T::Binary => {}
        T::Map(..) | T::Struct(_) => {
            return Err(mismatch("reverse", &a[0], 0, "(\"STRING\" or \"BINARY\" or \"ARRAY\")"));
        }
        _ => {
            a[0] = cast(take(&mut a[0]), &T::String, ctx)?;
        }
    }
    let ty = a[0].ty.clone();
    let nullable = a[0].nullable;
    d.finish(a, params, ty, nullable, ctx, Fn("spark_reverse", vec![Arg(0)]), false)
}

fn eval_const_bool(e: &Expr) -> Option<Option<bool>> {
    match &e.kind {
        Kind::Lit(Literal::Boolean(b)) => Some(Some(*b)),
        Kind::Lit(Literal::Null(_)) => Some(None),
        Kind::Call(b, args) => match b.def.id {
            Func::Not if args.len() == 1 => eval_const_bool(&args[0]).map(|o| o.map(|v| !v)),
            Func::Cast if args.len() == 1 && e.ty == T::Boolean => eval_const_bool(&args[0]),
            _ => None,
        },
        _ => None,
    }
}

fn bind_sort_array(d: FuncDef, mut a: Vec<Expr>, mut params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty == T::Null {
        let null_arr = T::Array(Box::new(T::Null), true);
        a[0] = cast(take(&mut a[0]), &null_arr, ctx)?;
    }
    let T::Array(et, _) = a[0].ty.clone() else {
        return Err(mismatch("sort_array", &a[0], 0, "ARRAY"));
    };
    if types::contains_map(&et) || !types::is_orderable_type(&et) {
        return Err(analysis(
            "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE",
            [
                "\"sort_array\"".into(),
                "`sort_array`".into(),
                sql_type(&a[0].ty),
            ],
        ));
    }
    if a.len() == 2 {
        let arg1 = a.pop().unwrap();
        if !arg1.foldable() {
            return Err(analysis(
                "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT",
                [
                    "\"sort_array\"".into(),
                    "`ascendingOrder`".into(),
                    sql_type(&arg1.ty),
                    format!("\"argument 1\""),
                ],
            ));
        }
        if arg1.ty != T::Boolean && arg1.ty != T::Null {
            return Err(mismatch("sort_array", &arg1, 1, "BOOLEAN"));
        }
        let asc = match eval_const_bool(&arg1) {
            Some(Some(b)) => b,
            Some(None) => return Ok(Expr::null(a[0].ty.clone())),
            None => {
                return Err(unsupported(
                    "constant-fold",
                    "foldable non-literal sort_array ascendingOrder",
                ));
            }
        };
        params.options.retain(|(k, _)| k != "asc");
        params.options.push(("asc".into(), if asc { "true" } else { "false" }.into()));
    } else if !params.options.iter().any(|(k, _)| k == "asc") {
        params.options.push(("asc".into(), "true".into()));
    }
    let ty = a[0].ty.clone();
    let nullable = a[0].nullable;
    d.finish(a, params, ty, nullable, ctx, Fn("spark_sort_array", vec![Arg(0)]), false)
}

fn bind_slice(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let ansi = ctx.mode == Mode::Ansi;
    if a[0].ty == T::Null {
        let null_arr = T::Array(Box::new(T::Null), true);
        a[0] = cast(take(&mut a[0]), &null_arr, ctx)?;
    }
    if !matches!(a[0].ty, T::Array(..)) {
        return Err(mismatch("slice", &a[0], 0, "ARRAY"));
    }
    for idx in [1, 2] {
        if a[idx].ty != T::Int {
            if can_implicit_cast_to(&a[idx].ty, &T::Int, ansi) {
                a[idx] = cast(take(&mut a[idx]), &T::Int, ctx)?;
            } else {
                return Err(mismatch("slice", &a[idx], idx, "INT"));
            }
        }
    }
    let ty = a[0].ty.clone();
    let nullable = a.iter().any(|x| x.nullable);
    let fallible = !(matches!(&a[1].kind, Kind::Lit(Literal::Int(s)) if *s != 0)
        && matches!(&a[2].kind, Kind::Lit(Literal::Int(l)) if *l >= 0));
    d.finish(
        a,
        params,
        ty,
        nullable,
        ctx,
        Fn("spark_slice", vec![Arg(0), Arg(1), Arg(2)]),
        fallible,
    )
}

fn bind_array_insert(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let T::Array(et, cn) = a[0].ty.clone() else {
        return Err(analysis(
            "DATATYPE_MISMATCH.ARRAY_FUNCTION_DIFF_TYPES",
            [
                "\"array_insert\"".into(),
                "`array_insert`".into(),
                "\"ARRAY\"".into(),
                sql_type(&a[0].ty),
                sql_type(&a[2].ty),
            ],
        ));
    };
    match &a[1].ty {
        T::Int => {}
        T::Byte | T::Short => {
            a[1] = cast(take(&mut a[1]), &T::Int, ctx)?;
        }
        _ => return Err(mismatch("array_insert", &a[1], 1, "INT")),
    }
    // Spark ArrayInsert uses non-ANSI TypeCoercion.findTightestCommonType
    // (Int + Float -> Float even under ANSI, no Decimal widening, struct field names must match).
    let Some(common_e) = types::tightest_common_type(&et, &a[2].ty, false) else {
        return Err(analysis(
            "DATATYPE_MISMATCH.ARRAY_FUNCTION_DIFF_TYPES",
            [
                "\"array_insert\"".into(),
                "`array_insert`".into(),
                "\"ARRAY\"".into(),
                sql_type(&a[0].ty),
                sql_type(&a[2].ty),
            ],
        ));
    };
    let target_arr = T::Array(Box::new(common_e.clone()), cn);
    if a[0].ty != target_arr {
        a[0] = cast(take(&mut a[0]), &target_arr, ctx)?;
    }
    if a[2].ty != common_e {
        a[2] = cast(take(&mut a[2]), &common_e, ctx)?;
    }
    // Spark ArrayInsert.dataType = ArrayType(elementType.asNullable, containsNull = true),
    // and nullable = src.nullable || pos.nullable (NULL item inserts NULL into the array).
    let out_ty = T::Array(Box::new(types::as_nullable(&common_e)), true);
    let nullable = a[0].nullable || a[1].nullable;
    let fallible = true;
    d.finish(
        a,
        params,
        out_ty,
        nullable,
        ctx,
        Fn("spark_array_insert", vec![Arg(0), Arg(1), Arg(2)]),
        fallible,
    )
}

fn bind_arrays_zip(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let field_names: Vec<String> = params
        .options
        .iter()
        .filter(|(k, _)| k == "field")
        .map(|(_, v)| v.clone())
        .collect();
    let mut fields = Vec::with_capacity(a.len());
    for (i, x) in a.iter_mut().enumerate() {
        if x.ty == T::Null {
            *x = cast(take(x), &T::Array(Box::new(T::Null), true), ctx)?;
        }
        let T::Array(et, _) = &x.ty else {
            return Err(mismatch("arrays_zip", x, i, "ARRAY"));
        };
        let fname = field_names
            .get(i)
            .cloned()
            .unwrap_or_else(|| i.to_string());
        fields.push(crate::ir::Field {
            name: fname,
            ty: (**et).clone(),
            nullable: true,
        });
    }
    let out_ty = T::Array(Box::new(T::Struct(fields)), false);
    let nullable = a.iter().any(|x| x.nullable);
    let tpl_args = (0..a.len()).map(Arg).collect();
    d.finish(a, params, out_ty, nullable, ctx, Fn("spark_arrays_zip", tpl_args), false)
}

fn bind_mask(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    // Spark `Mask` extends `ExpectsInputTypes` (not `ImplicitCastInputTypes`):
    // `TypeCoercionHelper.scala:652-662` replaces NullType (including `raise_error`)
    // with `Literal(null, StringType)` during analysis.
    if a[0].ty == T::Null {
        return Ok(Expr::null(T::String));
    }
    if a[0].ty != T::String {
        return Err(mismatch(d.name, &a[0], 0, "STRING"));
    }
    d.finish(a, params, T::String, true, ctx, Fn("spark_mask", vec![Arg(0)]), false)
}

fn bind_unhex(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty == T::Null && is_null_lit(&a[0]) {
        return Ok(Expr::null(T::Binary));
    }
    if a[0].ty != T::String {
        a[0] = cast(take(&mut a[0]), &T::String, ctx)?;
    }
    d.finish(a, params, T::Binary, true, ctx, Fn("spark_unhex", vec![Arg(0)]), false)
}

fn bind_hex(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    match &a[0].ty {
        T::Null => {
            if is_null_lit(&a[0]) {
                return Ok(Expr::null(T::String));
            }
            a[0] = cast(take(&mut a[0]), &T::String, ctx)?;
        }
        T::Byte | T::Short | T::Int => {
            if is_null_lit(&a[0]) {
                return Ok(Expr::null(T::String));
            }
            a[0] = cast(take(&mut a[0]), &T::Long, ctx)?;
        }
        T::Long | T::String | T::Binary => {
            if is_null_lit(&a[0]) {
                return Ok(Expr::null(T::String));
            }
        }
        T::Float | T::Double | T::Decimal(..) if is_null_lit(&a[0]) => {
            return Ok(Expr::null(T::String));
        }
        _ => return Err(mismatch("hex", &a[0], 0, "(\"BIGINT\" or \"BINARY\" or \"STRING\")")),
    }
    let nullable = a[0].nullable;
    d.finish(a, params, T::String, nullable, ctx, Fn("spark_hex", vec![Arg(0)]), false)
}

fn bind_pad(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a.len() == 2 {
        let default_pad = if a[0].ty == T::Binary {
            Expr::lit(Literal::Binary(vec![0]))?
        } else {
            Expr::lit(Literal::String(" ".into()))?
        };
        a.push(default_pad);
    }
    let is_binary = (a[0].ty == T::Binary && matches!(a[2].ty, T::Binary | T::Null))
        || (matches!(a[0].ty, T::Binary | T::Null) && a[2].ty == T::Binary);
    let str_target = if is_binary { T::Binary } else { T::String };
    // Spark `ImplicitCastInputTypes` reports the first parameter, in order, that cannot be
    // implicitly cast; `sqlExpr` renders the arguments before implicit casts.
    for i in 0..3 {
        let ok = if i == 1 {
            can_implicit_cast_to_int(&a[1].ty)
        } else {
            is_binary || can_implicit_cast_to_string(&a[i].ty)
        };
        if !ok {
            let required = if i == 1 { "INT" } else { "STRING" };
            return Err(mismatch_call(d.name, &a, i, required));
        }
    }
    for idx in [0, 2] {
        if a[idx].ty != str_target {
            a[idx] = cast(take(&mut a[idx]), &str_target, ctx)?;
        }
    }
    if a[1].ty != T::Int {
        a[1] = cast(take(&mut a[1]), &T::Int, ctx)?;
    }
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(a, params, str_target, nullable, ctx, Fn(d.name, vec![Arg(0), Arg(1), Arg(2)]), false)
}

fn bind_like(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    for x in &mut a {
        if x.ty != T::String {
            *x = cast(take(x), &T::String, ctx)?;
        }
    }
    let escape = params
        .options
        .iter()
        .find(|(k, _)| k == "escape")
        .and_then(|(_, v)| v.chars().next())
        .unwrap_or('\\');
    // Valid literal patterns and NULL patterns are statically infallible (so subqueries
    // like TPC-H Q16/Q20 remain provably infallible). Invalid literal patterns stay
    // runtime-fallible so NULL LIKE '!' ESCAPE '!' and dead branches match Spark.
    let fallible = match &a[1].kind {
        Kind::Lit(Literal::Null(_)) => false,
        Kind::Lit(Literal::String(pat)) => {
            crate::spark_kernels::validate_like_pattern(pat, escape).is_err()
        }
        _ => true,
    };
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(a, params, T::Boolean, nullable, ctx, Fn("spark_like", vec![Arg(0), Arg(1)]), fallible)
}

fn bind_ilike(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    for x in &mut a {
        if x.ty != T::String {
            *x = cast(take(x), &T::String, ctx)?;
        }
    }
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(a, params, T::Boolean, nullable, ctx, Fn("spark_ilike", vec![Arg(0), Arg(1)]), true)
}

fn bind_split_part(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    for idx in [0, 1] {
        if a[idx].ty != T::String {
            a[idx] = cast(take(&mut a[idx]), &T::String, ctx)?;
        }
    }
    if !can_implicit_cast_to_int(&a[2].ty) {
        return Err(mismatch_call(d.name, &a, 2, "INT"));
    }
    if a[2].ty != T::Int {
        a[2] = cast(take(&mut a[2]), &T::Int, ctx)?;
    }
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(a, params, T::String, nullable, ctx, Fn("spark_split_part", vec![Arg(0), Arg(1), Arg(2)]), true)
}

fn bind_left_right(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    // Spark `Left` accepts `StringType | BinaryType` and preserves Binary;
    // `Right` only accepts `StringType`.
    let out_ty = if d.id == Func::Left && a[0].ty == T::Binary {
        T::Binary
    } else {
        if a[0].ty != T::String {
            a[0] = cast(take(&mut a[0]), &T::String, ctx)?;
        }
        T::String
    };
    if !can_implicit_cast_to_int(&a[1].ty) {
        return Err(mismatch_call(d.name, &a, 1, "INT"));
    }
    if a[1].ty != T::Int {
        a[1] = cast(take(&mut a[1]), &T::Int, ctx)?;
    }
    let nullable = a[0].nullable || a[1].nullable;
    d.finish(a, params, out_ty, nullable, ctx, Fn(d.name, vec![Arg(0), Arg(1)]), false)
}

fn bind_replace(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a.len() == 2 {
        a.push(Expr::lit(Literal::String(String::new()))?);
    }
    for x in &mut a {
        if x.ty != T::String {
            *x = cast(take(x), &T::String, ctx)?;
        }
    }
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(a, params, T::String, nullable, ctx, Fn("spark_replace", vec![Arg(0), Arg(1), Arg(2)]), false)
}

fn bind_concat(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a.is_empty() {
        return Expr::lit(Literal::String(String::new()));
    }
    if let Some((i, x)) = a
        .iter()
        .enumerate()
        .find(|(_, x)| matches!(x.ty, T::Map(..) | T::Struct(_)))
    {
        return Err(mismatch("concat", x, i, "(\"STRING\" or \"BINARY\" or \"ARRAY\")"));
    }
    if a.iter().any(|x| matches!(x.ty, T::Array(..))) {
        let ansi = ctx.mode == Mode::Ansi;
        if a.iter().any(|x| !matches!(x.ty, T::Array(..))) {
            let list = a
                .iter()
                .map(|e| sql_type(&e.ty))
                .collect::<Vec<_>>()
                .join(" or ");
            return Err(analysis(
                "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
                ["\"concat\"".into(), "`concat`".into(), format!("({list})")],
            ));
        }
        let tys: Vec<&T> = a.iter().map(|x| &x.ty).collect();
        let target = match collection_wider_common_type(&tys, ansi) {
            Some(t) => t,
            None => {
                if tys.windows(2).all(|w| types::spark_would_coerce_with_string(w[0], w[1], ansi)) {
                    return Err(unsupported("cast-pair", "array concat with string coercion"));
                }
                let list = a
                    .iter()
                    .map(|e| sql_type(&e.ty))
                    .collect::<Vec<_>>()
                    .join(" or ");
                return Err(analysis(
                    "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
                    ["\"concat\"".into(), "`concat`".into(), format!("({list})")],
                ));
            }
        };
        for x in &mut a {
            if x.ty != target {
                *x = cast(take(x), &target, ctx)?;
            }
        }
        let nullable = a.iter().any(|x| x.nullable);
        let tpl_args = (0..a.len()).map(Arg).collect();
        return d.finish(a, params, target, nullable, ctx, Fn("spark_array_concat", tpl_args), false);
    }
    let all_binary = a.iter().any(|x| x.ty == T::Binary)
        && a.iter().all(|x| matches!(x.ty, T::Binary | T::Null));
    let target = if all_binary { T::Binary } else { T::String };
    for x in &mut a {
        if x.ty != target {
            *x = cast(take(x), &target, ctx)?;
        }
    }
    let nullable = a.iter().any(|x| x.nullable);
    let tpl_args = (0..a.len()).map(Arg).collect();
    d.finish(a, params, target, nullable, ctx, Fn("spark_concat", tpl_args), false)
}

fn bind_trim(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    for x in &mut a {
        if x.ty != T::String {
            *x = cast(take(x), &T::String, ctx)?;
        }
    }
    let nullable = a.iter().any(|x| x.nullable);
    let tpl_args = (0..a.len()).map(Arg).collect();
    d.finish(a, params, T::String, nullable, ctx, Fn(d.name, tpl_args), false)
}

fn bind_str_len(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty == T::Null && is_null_lit(&a[0]) {
        return Ok(Expr::null(T::Int));
    }
    match a[0].ty {
        T::String | T::Binary => {
            if is_null_lit(&a[0]) {
                return Ok(Expr::null(T::Int));
            }
        }
        _ => a[0] = cast(take(&mut a[0]), &T::String, ctx)?,
    }
    let nullable = a[0].nullable;
    d.finish(a, params, T::Int, nullable, ctx, Fn(d.name, vec![Arg(0)]), false)
}

fn bind_bround(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let scale = match constant(&params)? {
        None => Some(0),
        Some(Literal::Null(_)) => None,
        Some(Literal::Byte(n)) => Some(i32::from(*n)),
        Some(Literal::Short(n)) => Some(i32::from(*n)),
        Some(Literal::Int(n)) => Some(*n),
        Some(Literal::Long(n)) => {
            Some(i32::try_from(*n).map_err(|_| unsupported("round-scale", "scale outside int range"))?)
        }
        Some(_) => return Err(unsupported("round-scale", "non-integral scale")),
    };
    if matches!(a[0].ty, T::String | T::Null) {
        a[0] = cast(take(&mut a[0]), &T::Double, ctx)?;
    }
    let t = a[0].ty.clone();
    if !is_numeric(&t) {
        return Err(mismatch("bround", &a[0], 0, "NUMERIC"));
    }
    let n = scale.unwrap_or(0);
    let ty = match t {
        T::Decimal(p, s) => {
            let (n, least) = (i64::from(n), i64::from(p) - i64::from(s) + 1);
            let (p, s) = if n < 0 {
                (least.max(1 - n), 0)
            } else {
                (least + n.min(i64::from(s)), n.min(i64::from(s)))
            };
            T::Decimal(p.min(38) as u8, s as i8)
        }
        _ => t.clone(),
    };
    let Some(n) = scale else {
        return null_call(d, a, params, ctx, ty);
    };
    // Spark `RoundBase`: negative-scale Decimal throws NUMERIC_VALUE_OUT_OF_RANGE.WITHOUT_SUGGESTION
    // in BOTH ANSI and legacy; ANSI negative-scale Integral throws ARITHMETIC_OVERFLOW.
    let fallible = (matches!(t, T::Decimal(..)) && n < 0)
        || (ctx.mode == Mode::Ansi && is_integral(&t) && n < 0);
    // Spark `RoundBase.nullable` is always `true`.
    d.finish(a, params, ty, true, ctx, Fn("spark_bround", vec![Arg(0)]), fallible)
}

fn bind_ceil_floor(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let scale = match constant(&params)? {
        None => None,
        Some(Literal::Int(n)) => Some(*n),
        Some(_) => {
            return Err(plain_analysis(
                "NON_FOLDABLE_ARGUMENT",
                [format!("`{}`", d.name), "`scale`".into(), r#""INT""#.into()],
            ));
        }
    };
    if let Some(n) = scale {
        // 2-arg RoundCeil / RoundFloor: input coerces to DecimalType.forType.
        let (p, s, is_float) = if a[0].ty == T::Null && is_null_lit(&a[0]) {
            let least = 38i64 - 18 + 1;
            let (out_p, out_s) = if n < 0 {
                (least.max(1 - i64::from(n)).min(38) as u8, 0i8)
            } else {
                let ns = 18i64.min(i64::from(n));
                ((least + ns).min(38) as u8, ns as i8)
            };
            // `RoundBase` is not null-intolerant: only ConstantFolding makes it NULL, and it
            // evaluates the parent's other arguments (`(1 DIV 0) + ceil(NULL, 1)` fails).
            return null_call(d, a, params, ctx, T::Decimal(out_p, out_s));
        } else if a[0].ty == T::Null {
            a[0] = cast(take(&mut a[0]), &T::Decimal(38, 18), ctx)?;
            (38u8, 18i8, false)
        } else if let T::Decimal(p, s) = a[0].ty {
            (p, s, false)
        } else if let Some((p, s)) = types::integral_decimal(&a[0].ty) {
            a[0] = cast(take(&mut a[0]), &T::Decimal(p, s), ctx)?;
            (p, s, false)
        } else if a[0].ty == T::Float {
            // Spark `DecimalType.forType(FloatType) = Decimal(14, 7)`; coerced inside kernel.
            (14u8, 7i8, true)
        } else if a[0].ty == T::Double {
            // Spark `DecimalType.forType(DoubleType) = Decimal(30, 15)`; coerced inside kernel.
            (30u8, 15i8, true)
        } else if types::is_temporal_foundation(&a[0].ty) {
            return Err(mismatch(d.name, &a[0], 0, "NUMERIC"));
        } else {
            return Err(unsupported("cast-pair", "2-arg ceil/floor requires numeric input"));
        };
        let least = i64::from(p) - i64::from(s) + 1;
        let (out_p, out_s) = if n < 0 {
            (least.max(1 - i64::from(n)).min(38) as u8, 0i8)
        } else {
            let ns = i64::from(s).min(i64::from(n));
            ((least + ns).min(38) as u8, ns as i8)
        };
        // Spark `RoundBase.nullable` is always `true`; negative-scale Decimal overflow
        // always throws, and ANSI float/double->Decimal overflow throws.
        let fallible = n < 0 || (is_float && ctx.mode == Mode::Ansi);
        return d.finish(
            a,
            params,
            T::Decimal(out_p, out_s),
            true,
            ctx,
            Fn(d.name, vec![Arg(0)]),
            fallible,
        );
    }
    // 1-arg Ceil / Floor: validate input type BEFORE null-literal folding.
    match &a[0].ty {
        T::Null => {
            if is_null_lit(&a[0]) {
                return Ok(Expr::null(T::Long));
            }
            a[0] = cast(take(&mut a[0]), &T::Double, ctx)?;
            let fallible = ctx.mode == Mode::Ansi;
            d.finish(a, params, T::Long, true, ctx, Fn(d.name, vec![Arg(0)]), fallible)
        }
        T::Decimal(p, 0) => {
            let ty = T::Decimal(*p, 0);
            if is_null_lit(&a[0]) {
                return Ok(Expr::null(ty));
            }
            let nullable = a[0].nullable;
            d.finish(a, params, ty, nullable, ctx, Fn(d.name, vec![Arg(0)]), false)
        }
        T::Decimal(p, s) => {
            let out_p = (i32::from(*p) - i32::from(*s) + 1).clamp(1, 38) as u8;
            let ty = T::Decimal(out_p, 0);
            if is_null_lit(&a[0]) {
                return Ok(Expr::null(ty));
            }
            let nullable = a[0].nullable;
            d.finish(a, params, ty, nullable, ctx, Fn(d.name, vec![Arg(0)]), false)
        }
        i if is_integral(i) => {
            if is_null_lit(&a[0]) {
                return Ok(Expr::null(T::Long));
            }
            a[0] = cast(take(&mut a[0]), &T::Long, ctx)?;
            let nullable = a[0].nullable;
            d.finish(a, params, T::Long, nullable, ctx, Fn(d.name, vec![Arg(0)]), false)
        }
        T::Float | T::Double | T::String => {
            if is_null_lit(&a[0]) {
                return Ok(Expr::null(T::Long));
            }
            a[0] = cast(take(&mut a[0]), &T::Double, ctx)?;
            let nullable = a[0].nullable;
            let fallible = ctx.mode == Mode::Ansi;
            d.finish(a, params, T::Long, nullable, ctx, Fn(d.name, vec![Arg(0)]), fallible)
        }
        _ => Err(mismatch(d.name, &a[0], 0, "NUMERIC")),
    }
}

fn bind_bin(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty != T::Null && a[0].ty != T::String && !is_numeric(&a[0].ty) {
        return Err(mismatch("bin", &a[0], 0, "BIGINT"));
    }
    if is_null_lit(&a[0]) {
        return Ok(Expr::null(T::String));
    }
    // Always use Spark's standard `bind_cast` to `BIGINT` in ANSI mode (preserving
    // `CAST_OVERFLOW` 22003 for `bin(1e30D)` and `bin(18446744073709551616BD)`) and
    // for integral/string/null inputs. In legacy mode, Float/Double/Decimal pass
    // directly to `spark.bin@1` for Spark's legacy JVM narrowing semantics.
    let legacy_narrow = ctx.mode == Mode::Legacy
        && matches!(a[0].ty, T::Float | T::Double | T::Decimal(..));
    if !legacy_narrow && a[0].ty != T::Long {
        a[0] = cast(take(&mut a[0]), &T::Long, ctx)?;
    }
    let nullable = a[0].nullable;
    d.finish(a, params, T::String, nullable, ctx, Fn("spark_bin", vec![Arg(0)]), false)
}

fn bind_conv(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty != T::String {
        a[0] = cast(take(&mut a[0]), &T::String, ctx)?;
    }
    for idx in [1, 2] {
        if !can_implicit_cast_to_int(&a[idx].ty) {
            return Err(mismatch_call(d.name, &a, idx, "INT"));
        }
        if a[idx].ty != T::Int {
            a[idx] = cast(take(&mut a[idx]), &T::Int, ctx)?;
        }
    }
    let fallible = ctx.mode == Mode::Ansi;
    d.finish(a, params, T::String, true, ctx, Fn("spark_conv", vec![Arg(0), Arg(1), Arg(2)]), fallible)
}

const DOUBLE_OR_INTERVAL: &str =
    r#"("DOUBLE" or "INTERVAL YEAR TO MONTH" or "INTERVAL DAY TO SECOND")"#;

// Spark `TypeCollection(DoubleType, YearMonthIntervalType, DayTimeIntervalType)`: an interval
// stays as it is, and whatever casts implicitly to DOUBLE (numeric, STRING, NULL) becomes one.
fn is_double_or_interval(t: &T) -> bool {
    is_numeric(t) || matches!(t, T::Null | T::String | T::YearMonthInterval(..) | T::DayTimeInterval(..))
}

fn to_double_or_interval(x: Expr, ctx: &Ctx) -> Result<Expr> {
    if matches!(x.ty, T::Double | T::YearMonthInterval(..) | T::DayTimeInterval(..)) {
        Ok(x)
    } else {
        cast(x, &T::Double, ctx)
    }
}

// Spark `Signum`: `Math.signum` of a DOUBLE, or of an interval's months or microseconds
// (`Number.doubleValue`). Always nullable, like every `UnaryMathExpression`.
fn bind_signum(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if !is_double_or_interval(&a[0].ty) {
        // Spark prints the registered name in capitals and the `sign` alias as written.
        let what = if called_as(d) == "sign" { "sign" } else { "SIGNUM" };
        return Err(mismatch(what, &a[0], 0, DOUBLE_OR_INTERVAL));
    }
    a[0] = to_double_or_interval(take(&mut a[0]), ctx)?;
    d.finish(a, params, T::Double, true, ctx, Fn("spark_signum", vec![Arg(0)]), false)
}

fn bind_width_bucket(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if let Some(idx) = (0..3).find(|&i| !is_double_or_interval(&a[i].ty)) {
        return Err(mismatch_call(d.name, &a, idx, DOUBLE_OR_INTERVAL));
    }
    let interval = |t: &T| matches!(t, T::YearMonthInterval(..) | T::DayTimeInterval(..));
    if a[..3].iter().any(|x| interval(&x.ty)) {
        return bind_width_bucket_interval(d, a, params, ctx);
    }
    for idx in 0..3 {
        if a[idx].ty != T::Double {
            a[idx] = cast(take(&mut a[idx]), &T::Double, ctx)?;
        }
    }
    if !can_implicit_cast_to_int(&a[3].ty) {
        return Err(mismatch_call(d.name, &a, 3, "BIGINT"));
    }
    if matches!(a[3].ty, T::Decimal(..)) {
        // Spark casts Decimal numBucket via Cast(..., LongType).
        a[3] = cast(take(&mut a[3]), &T::Long, ctx)?;
    } else if a[3].ty != T::Long {
        a[3] = cast(take(&mut a[3]), &T::Long, ctx)?;
    }
    d.finish(
        a,
        params,
        T::Long,
        true,
        ctx,
        Fn("spark_width_bucket", vec![Arg(0), Arg(1), Arg(2), Arg(3)]),
        false,
    )
}

// Spark `WidthBucket` over intervals: the value and both bounds must all be year-month or all
// be day-time intervals (qualifiers may differ), and each is read as a DOUBLE count of months
// or microseconds, so the kernel takes the physical integers as they are.
#[inline(never)]
fn bind_width_bucket_interval(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    // `ExpectsInputTypes` checks all four inputs before `WidthBucket` compares the families.
    if !can_implicit_cast_to_int(&a[3].ty) {
        return Err(mismatch_call(d.name, &a, 3, "BIGINT"));
    }
    let call = a.iter().enumerate().map(|(i, x)| arg_pretty_sql(Some(i), x)).collect::<Vec<_>>();
    for x in &mut a[..3] {
        *x = to_double_or_interval(take(x), ctx)?;
    }
    let same_family = a[..3].iter().all(|x| matches!(x.ty, T::YearMonthInterval(..)))
        || a[..3].iter().all(|x| matches!(x.ty, T::DayTimeInterval(..)));
    if !same_family {
        let types = a[..3].iter().map(|x| sql_type(&x.ty)).collect::<Vec<_>>();
        return Err(analysis(
            "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
            [
                format!("\"{}({})\"", d.name, call.join(", ")),
                format!("`{}`", d.name),
                format!("({})", types.join(" or ")),
            ],
        ));
    }
    if a[3].ty != T::Long {
        a[3] = cast(take(&mut a[3]), &T::Long, ctx)?;
    }
    // Fallible: `(numBucket.toDouble * ratio).toLong + 1` wraps once the product reaches 2^63,
    // and the kernel refuses that row (`U-overflow`) rather than return Spark's negative bucket.
    d.finish(
        a,
        params,
        T::Long,
        true,
        ctx,
        Fn("spark_width_bucket", vec![Arg(0), Arg(1), Arg(2), Arg(3)]),
        true,
    )
}

fn bind_trig_recip(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let nullable = a[0].nullable;
    d.finish(a, params, T::Double, nullable, ctx, Fn(d.name, vec![Arg(0)]), false)
}

fn bind_bit_count(d: FuncDef, a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    // Spark `BitwiseCount` extends `ExpectsInputTypes` (not `ImplicitCastInputTypes`):
    // `TypeCoercionHelper.scala:652-662` replaces NullType (including `raise_error`)
    // with `Literal(null, IntegralType)` during analysis.
    if a[0].ty == T::Null {
        return Ok(Expr::null(T::Int));
    }
    if !is_integral(&a[0].ty) && a[0].ty != T::Boolean {
        return Err(mismatch("bit_count", &a[0], 0, "(\"INTEGRAL\" or \"BOOLEAN\")"));
    }
    let nullable = a[0].nullable;
    d.finish(a, params, T::Int, nullable, ctx, Fn("spark_bit_count", vec![Arg(0)]), false)
}

fn bind_bit_get(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty == T::Null {
        a[0] = cast(take(&mut a[0]), &T::Long, ctx)?;
    } else if !is_integral(&a[0].ty) {
        return Err(mismatch("bit_get", &a[0], 0, "INTEGRAL"));
    }
    if matches!(a[1].ty, T::Null | T::Byte | T::Short | T::Int) {
        if a[1].ty != T::Int {
            a[1] = cast(take(&mut a[1]), &T::Int, ctx)?;
        }
    } else {
        return Err(mismatch("bit_get", &a[1], 1, "INT"));
    }
    let nullable = a[0].nullable || a[1].nullable;
    d.finish(a, params, T::Byte, nullable, ctx, Fn("spark_bit_get", vec![Arg(0), Arg(1)]), true)
}

fn bind_shift(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let target_lhs = match a[0].ty {
        T::Null | T::Byte | T::Short | T::Int => T::Int,
        T::Long => T::Long,
        _ => return Err(mismatch(d.name, &a[0], 0, "(\"INT\" or \"BIGINT\")")),
    };
    if a[0].ty != target_lhs {
        a[0] = cast(take(&mut a[0]), &target_lhs, ctx)?;
    }
    if matches!(a[1].ty, T::Null | T::Byte | T::Short | T::Int | T::Long) {
        if a[1].ty != T::Int {
            a[1] = cast(take(&mut a[1]), &T::Int, ctx)?;
        }
    } else {
        return Err(mismatch(d.name, &a[1], 1, "INT"));
    }
    let nullable = a[0].nullable || a[1].nullable;
    let body = Fn(d.name, vec![Arg(0), Arg(1)]);
    d.finish(a, params, target_lhs, nullable, ctx, body, false)
}

fn bind_now(d: FuncDef, _: Vec<Expr>, _: Params, ctx: &Ctx) -> Result<Expr> {
    // ComputeCurrentTime replaces every call in a query with one instant.
    if d.id == Func::CurrentTimestamp {
        return Expr::lit(Literal::Timestamp(ctx.now));
    }
    let zone = crate::spark_kernels::resolve_spark_zone(&ctx.tz)
        .ok_or_else(|| unsupported("literal-zone", "unknown session zone"))?;
    // A session zone whose rules for the current year differ from JDK 17 (America/Asuncion
    // from 2025) has no proven wall clock.
    let unproven = |_| unsupported("literal-zone", format!("current time in {} is not verified against JDK 17", ctx.tz));
    if d.id == Func::LocalTimestamp {
        let local_us = zone.convert_ntz_ltz_checked(ctx.now, true).map_err(unproven)?;
        return Expr::lit(Literal::TimestampNtz(local_us));
    }
    let (y, m, day, ..) = zone.utc_micros_to_local_checked(ctx.now).map_err(unproven)?;
    let days = crate::spark_kernels::days_from_civil(y, m, day);
    Expr::lit(Literal::Date(i32::try_from(days).map_err(|_| Status::internal("query date"))?))
}

fn bind_date_from_unix_date(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty == T::Null {
        return Ok(Expr::null(T::Date));
    }
    if matches!(a[0].ty, T::Byte | T::Short | T::Int) {
        a[0] = cast(take(&mut a[0]), &T::Int, ctx)?;
    } else if a[0].ty == T::String && ctx.mode == Mode::Ansi {
        a[0] = cast(take(&mut a[0]), &T::Int, ctx)?;
    } else {
        return Err(mismatch(d.name, &a[0], 0, "INT"));
    }
    let nullable = a[0].nullable;
    d.finish(a, params, T::Date, nullable, ctx, Fn("spark_date_from_unix_date", vec![Arg(0)]), false)
}

fn bind_unix_date(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty == T::Null {
        return Ok(Expr::null(T::Int));
    }
    if !matches!(a[0].ty, T::Date | T::String | T::Timestamp | T::TimestampNtz) {
        return Err(mismatch(d.name, &a[0], 0, "DATE"));
    }
    a[0] = cast(take(&mut a[0]), &T::Date, ctx)?;
    let nullable = a[0].nullable;
    d.finish(a, params, T::Int, nullable, ctx, Fn("spark_unix_date", vec![Arg(0)]), false)
}

fn bind_weekday(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if a[0].ty == T::Null {
        return Ok(Expr::null(T::Int));
    }
    if !matches!(a[0].ty, T::Date | T::String | T::Timestamp | T::TimestampNtz) {
        return Err(mismatch(d.name, &a[0], 0, "DATE"));
    }
    a[0] = cast(take(&mut a[0]), &T::Date, ctx)?;
    let nullable = a[0].nullable;
    d.finish(a, params, T::Int, nullable, ctx, Fn("spark_weekday", vec![Arg(0)]), false)
}

fn bind_make_timestamp(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let is_try = d.id == Func::TryMakeTimestamp;
    match a.len() {
        1 => {
            if a[0].ty == T::Null {
                return Ok(Expr::null(T::Timestamp));
            }
            if a[0].ty != T::Date {
                return Err(mismatch(d.name, &a[0], 0, "DATE"));
            }
            // Spark MakeTimestampFromDateTime(date) keeps a 1-arg logical signature (valid even
            // when `spark.sql.timeType.enabled=false`) and injects midnight TIME(0) only during
            // replacement/lowering, throwing `long overflow` on out-of-range dates for both
            // `make_timestamp` and `try_make_timestamp`.
            let nullable = a[0].nullable;
            d.finish(
                a,
                params,
                T::Timestamp,
                nullable,
                ctx,
                Fn("spark_make_timestamp_date_time", vec![Arg(0)]),
                true,
            )
        }
        2 | 3 => {
            if !matches!(a[0].ty, T::Date | T::Null) {
                return Err(mismatch(d.name, &a[0], 0, "DATE"));
            }
            if !matches!(a[1].ty, T::Time(..) | T::Null) {
                return Err(mismatch(d.name, &a[1], 1, "TIME"));
            }
            if a.len() == 3 && !matches!(a[2].ty, T::String | T::Null) {
                return Err(mismatch(d.name, &a[2], 2, "STRING"));
            }
            // Spark MakeTimestampFromDateTime does not extend TimeExpression and returns
            // TIMESTAMP, so `make_timestamp(date, TIME '...')` is allowed even when
            // `spark.sql.timeType.enabled=false`. It extends ExpectsInputTypes (not
            // ImplicitCastInputTypes), so bare NullType is replaced with typed NULL.
            if a.iter().any(|x| x.ty == T::Null) {
                return Ok(Expr::null(T::Timestamp));
            }
            // Both `make_timestamp(date, time[, zone])` and `try_make_timestamp(date, time[, zone])`
            // delegate to `MakeTimestampFromDateTime` in Spark 4.3.0, throwing `INVALID_TIMEZONE`
            // and `long overflow` and never producing NULL from non-null inputs.
            let nullable = a.iter().any(|x| x.nullable);
            let body = Fn("spark_make_timestamp_date_time", (0..a.len()).map(Arg).collect());
            d.finish(a, params, T::Timestamp, nullable, ctx, body, true)
        }
        6 | 7 => {
            // `MakeTimestamp` is `ImplicitCastInputTypes`: numeric and STRING arguments are cast
            // to INT / DECIMAL(16, 6), and any atomic zone to STRING, keeping each argument's
            // evaluation (a `raise_error` still raises).
            for i in 0..a.len() {
                let (target, name) = match i {
                    0..=4 => (T::Int, "INT"),
                    5 => (T::Decimal(16, 6), "DECIMAL(16,6)"),
                    _ => (T::String, "STRING"),
                };
                let castable =
                    if i == 6 { can_implicit_cast_to_string(&a[i].ty) } else { can_implicit_cast_to_int(&a[i].ty) };
                if !castable {
                    return Err(mismatch(d.name, &a[i], i, name));
                }
                if a[i].ty != target {
                    a[i] = cast(take(&mut a[i]), &target, ctx)?;
                }
            }
            // `NullPropagation` folds the null-intolerant call once a NULL literal is an argument,
            // dropping the other arguments.
            if a.iter().any(is_null_lit) {
                return Ok(Expr::null(T::Timestamp));
            }
            let ansi = ctx.mode == Mode::Ansi && !is_try;
            if a.len() == 7 {
                // Outside ANSI mode Spark's interpreted path raises `INVALID_TIMEZONE` while its
                // generated code returns NULL, and constant folding is skipped in conditional
                // branches: which one applies is not provable here. The kernel refuses the same
                // way for a zone column.
                if !ansi
                    && let Kind::Lit(Literal::String(z)) = &a[6].kind
                    && crate::spark_kernels::resolve_spark_zone_exact(z).is_none()
                {
                    return Err(unsupported("literal-zone", "invalid make_timestamp timezone outside ANSI mode"));
                }
            }
            let nullable = !ansi || a.iter().any(|x| x.nullable);
            let tpl_args = (0..a.len()).map(Arg).collect();
            // `long overflow`, the zone horizon and an invalid zone fail in every mode.
            d.finish(a, params, T::Timestamp, nullable, ctx, Fn("spark_make_timestamp", tpl_args), true)
        }
        _ => Err(plain_analysis(
            "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
            [
                format!("`{}`", d.name),
                "[1, 2, 3, 6, 7]".into(),
                a.len().to_string(),
                "https://spark.apache.org/docs/latest".into(),
            ],
        )),
    }
}

fn bind_timestamp_add(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    if !is_integral(&a[0].ty) && a[0].ty != T::Null {
        return Err(mismatch(d.name, &a[0], 0, "BIGINT"));
    }
    a[0] = cast(take(&mut a[0]), &T::Long, ctx)?;
    let ret_ty = if a[1].ty == T::TimestampNtz { T::TimestampNtz } else { T::Timestamp };
    if !matches!(a[1].ty, T::Timestamp | T::TimestampNtz | T::Date | T::String | T::Null) {
        return Err(mismatch(d.name, &a[1], 1, "TIMESTAMP"));
    }
    a[1] = cast(take(&mut a[1]), &ret_ty, ctx)?;
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(a, params, ret_ty, nullable, ctx, Fn("spark_timestamp_add", vec![Arg(0), Arg(1)]), true)
}

fn bind_timestamp_diff(d: FuncDef, mut a: Vec<Expr>, params: Params, ctx: &Ctx) -> Result<Expr> {
    let ts_ty = if a[0].ty == T::TimestampNtz && a[1].ty == T::TimestampNtz {
        T::TimestampNtz
    } else {
        T::Timestamp
    };
    for i in 0..2 {
        if !matches!(a[i].ty, T::Timestamp | T::TimestampNtz | T::Date | T::String | T::Null) {
            return Err(mismatch(d.name, &a[i], i, "TIMESTAMP"));
        }
        a[i] = cast(take(&mut a[i]), &ts_ty, ctx)?;
    }
    let nullable = a.iter().any(|x| x.nullable);
    d.finish(a, params, T::Long, nullable, ctx, Fn("spark_timestamp_diff", vec![Arg(0), Arg(1)]), true)
}

fn integral(op: &'static str, x: Tpl, y: Tpl, t: &T, ansi: bool, binary: bool) -> Tpl {
    let wide = T::Decimal(38, 0);
    let v = x.clone().cast(&wide).op(op, y.clone().cast(&wide));
    if ansi {
        let suggestion = match op {
            "+" => "try_add",
            "-" => "try_subtract",
            _ => "try_multiply",
        };
        let failure = if binary && matches!(t, T::Byte | T::Short) {
            raise(
                "BINARY_ARITHMETIC_OVERFLOW",
                Ex::Arithmetic,
                vec![x.clone(), text(op), y.clone(), text(&format!("`{suggestion}`"))],
            )
        } else {
            overflow(if binary { suggestion } else { "" })
        };
        return x
            .post("IS NULL")
            .op("OR", y.post("IS NULL"))
            .branch(Lit(Literal::Null(t.clone())), checked(v, t, failure));
    }
    let bits = match t {
        T::Byte => 8,
        T::Short => 16,
        T::Int => 32,
        _ => 64,
    };
    let num = |value| Lit(Literal::Decimal { value, precision: 20, scale: 0 });
    let m = num(1i128 << bits);
    let half = num(1i128 << (bits - 1));
    v.op("%", m.clone()).op("+", m.clone()).op("+", half.clone()).op("%", m).op("-", half)
}

fn divide(n: &str, a: &[Expr], t: &T, mode: Mode) -> Result<Tpl> {
    let ansi = mode == Mode::Ansi;
    let zero = Arg(1).op("=", int(0));
    let null = Lit(Literal::Null(t.clone()));
    let mut value = match (n, t) {
        ("/", T::Decimal(p, s)) => {
            let (_, scale) = crate::types::integral_decimal(&a[1].ty)
                .ok_or_else(|| Status::internal("unknown divisor scale"))?;
            if let Kind::Lit(Literal::Decimal { value, scale, .. }) = &a[1].kind
                && 10_i128.checked_pow(*scale as u32) == Some(*value)
                && let Some((digits, frac)) = crate::types::integral_decimal(&a[0].ty)
                && i16::from(digits) - i16::from(frac) + i16::from(frac > *s) <= i16::from(*p) - i16::from(*s)
            {
                // Dividing by one only changes scale. Reserve a carry digit
                // when rounding, including at the precision-38 boundary.
                return Ok(Arg(1).post("IS NULL").branch(null, Arg(0).cast(t)));
            }
            if *p >= 38 || scale as i16 + *s as i16 >= 38 {
                Arg(0).op("/", Arg(1))
            } else {
                let unit = Lit(Literal::Decimal { value: 1, precision: *s as u8 + 1, scale: *s + 1 });
                Arg(0).op("DIV", Arg(1).op("*", unit.clone())).op("*", unit)
            }
        }
        ("/", _) => Arg(0).op("/", Arg(1)),
        ("div", _) => {
            if let (T::Decimal(p, s), T::Decimal(_, scale)) = (&a[0].ty, &a[1].ty)
                && i16::from(*p) - i16::from(*s) + i16::from(*scale) > 18
            {
                return Err(unsupported("decimal-div-long", "decimal quotient may require wrapping toLong"));
            }
            let v = Arg(0).op("DIV", Arg(1));
            if a[0].ty == T::Long && a[1].ty == T::Long {
                let overflows =
                    Arg(0).op("=", Lit(Literal::Long(i64::MIN))).op("AND", Arg(1).op("=", int(-1)));
                overflows.branch(
                    if ansi {
                        overflow_message("Overflow in integral divide", "try_divide")
                    } else {
                        Lit(Literal::Long(i64::MIN))
                    },
                    v,
                )
            } else {
                v
            }
        }
        _ => {
            let r = Arg(0).op("%", Arg(1));
            if n == "pmod" {
                let sum = match t {
                    T::Int | T::Long => integral("+", r.clone(), Arg(1), t, false, true).cast(t),
                    T::Byte | T::Short => r.clone().cast(&T::Int).op("+", Arg(1).cast(&T::Int)),
                    _ => r.clone().op("+", Arg(1)),
                };
                // Pmod adjusts a negative remainder before narrowing to
                // min(integer digits) + max(scale). The adjusted value can
                // exceed that precision even with a proven nonzero divisor.
                let adjusted = sum.op("%", Arg(1));
                let adjusted = match t {
                    T::Decimal(..) if ansi => checked(adjusted.clone(), t, decimal_error(adjusted, t)),
                    T::Decimal(..) => Cast(Box::new(adjusted), t.clone(), true),
                    _ => adjusted,
                };
                r.clone().op("<", int(0)).branch(adjusted, r)
            } else {
                r
            }
        }
    };
    // A literal nonzero divisor makes the zero and null arms unreachable.
    // Omit them to match `proven_divisor` (avoiding deep SELECT stacks and
    // unreachable `Tpl::Raise` templates inside anchor-free join filters).
    if matches!(n, "/" | "%" | "pmod")
        && !matches!(t, T::Decimal(..))
        && (matches!(a[1].kind, Kind::Lit(Literal::Double(v)) if v != 0.0)
            || matches!(a[1].kind, Kind::Lit(Literal::Int(v)) if v != 0)
            || matches!(a[1].kind, Kind::Lit(Literal::Long(v)) if v != 0))
    {
        return Ok(value);
    }
    let fail = if ansi {
        raise(
            if matches!(n, "%" | "pmod") { "REMAINDER_BY_ZERO" } else { "DIVIDE_BY_ZERO" },
            Ex::Arithmetic,
            vec![text(ANSI)],
        )
    } else {
        null.clone()
    };
    value = zero.branch(fail, value);
    if ansi {
        value = Arg(0).post("IS NULL").branch(null.clone(), value);
    }
    Ok(Arg(1).post("IS NULL").branch(null, value))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ctx() -> Ctx {
        Ctx {
            mode: Mode::Ansi,
            tz: "UTC".into(),
            now: 0,
            legacy_size_of_null: false,
            map_key_dedup_last_win: false,
            insert_map_sort_in_distinct_aggregates: true,
            legacy_negative_index_in_array_insert: false,
            time_type_enabled: true,
            timestamp_nanos_enabled: false,
        }
    }
    #[test]
    fn canonical_date_cast_leaves_extended_years_to_the_kernel() {
        let date = |s: &str| cast(Expr::lit(Literal::String(s.into())).unwrap(), &T::Date, &ctx());
        let x = date("2011-11-11").unwrap();
        assert!(matches!(x.kind, Kind::Lit(Literal::Date(15289))) && x.nullable);
        for s in ["0001-01-01", "9999-12-31"] {
            assert!(matches!(date(s).unwrap().kind, Kind::Lit(Literal::Date(_))));
        }
        for s in ["0000-01-01", "-0001-01-01", "10000-01-01", "+10000-01-01"] {
            assert!(matches!(date(s).unwrap().kind, Kind::Call(..)), "{s}");
        }
    }
    #[test]
    fn operator_kind_selects_the_rejection_without_name_dispatch() {
        for (name, id) in [
            ("sum", "aggregate-call"),
            ("first", "first-last"),
            ("median", "statistic"),
            ("lag", "window-call"),
            ("explode", "generator"),
        ] {
            let def = TABLE.iter().find(|d| d.name == name).unwrap();
            let probe = FuncDef { name: "renamed", ..*def };
            let error = probe.bind(vec![], &ctx()).unwrap_err();
            assert!(error.message().contains(&format!("[U-{id}]")), "{error}");
        }
    }
    #[test]
    fn non_argument_parameters_survive_rebinding() {
        for (id, params, args) in [
            (Func::Rand, Params { seed: Some(42), ..Params::default() }, vec![]),
            (Func::Cast, Params::target(T::Int), vec![Expr::lit(Literal::Int(3)).unwrap()]),
        ] {
            let mut e = id.definition().bind_with(args, params.clone(), &ctx()).unwrap();
            if id == Func::Rand
                && let Kind::Call(b, _) = &mut e.kind
            {
                Arc::make_mut(b).occurrence_id = Some(OccurrenceId(1));
            }
            let Kind::Call(bound, args) = &e.kind else { panic!() };
            assert_eq!(bound.params, params);
            assert_eq!(e, bound.rebind(args.clone()).unwrap());
            bound.verify(args, &e.ty, e.nullable).unwrap();
        }
        let optional = FuncDef { arity: (1, 2), ..Func::Coalesce.definition() };
        assert!(optional.accepts(1) && optional.accepts(2) && !optional.accepts(3));
        assert!(optional.can_fold && !Func::Rand.definition().can_fold);
        assert!(CAST_ERRORS.iter().all(|e| !e.0.starts_with("U-")));
    }
    #[test]
    fn constants_keep_source_positions_and_omitted_arguments_distinct() {
        let role = ConstRole::Literal(Need::LoweringOptional);
        assert_eq!(ConstSpec::EvenPositions(role).role(2), Some(role));
        assert_eq!(ConstSpec::EvenPositions(role).role(1), None);
        assert_eq!(ConstSpec::TailFrom(1, role).role(0), None);
        assert_eq!(ConstSpec::TailFrom(1, role).role(2), Some(role));
        let d = Func::Round.definition();
        let x = Expr::lit(Literal::Int(1)).unwrap();
        let (_, omitted) = d.extract(vec![x.clone()]).unwrap();
        assert!(omitted.literals.is_empty());
        let (args, explicit) = d.extract(vec![x.clone(), Expr::null(T::Int)]).unwrap();
        assert_eq!(args, [x.clone()]);
        assert_eq!(explicit.literals, [(1, Literal::Null(T::Int))]);
        let (args, params) = d.extract(vec![x.clone(), x]).unwrap();
        let e = d.bind_with(args, params, &ctx()).unwrap();
        let Kind::Call(b, a) = e.kind else { panic!() };
        b.verify(&a, &e.ty, e.nullable).unwrap();
        let mut bad = (*b).clone();
        bad.params.literals[0].0 = 0;
        assert!(bad.verify(&a, &e.ty, e.nullable).is_err());
        let mut bad = (*b).clone();
        bad.occurrence_id = Some(OccurrenceId(1));
        assert!(bad.verify(&a, &e.ty, e.nullable).is_err());
    }

    #[test]
    fn null_intolerant_contracts_have_one_first_nullable_input() {
        for def in TABLE.iter().filter(|d| d.null_intolerant) {
            // StrictRight guards all inputs after the first nullable one.
            // DivisorFirst guards the dividend. Always must be unary once
            // constant arguments have been extracted.
            match def.policy {
                Policy::StrictRight | Policy::DivisorFirst => {}
                Policy::Always => {
                    assert_eq!(def.arity.0, 1, "{}", def.name);
                    assert!((1..def.arity.1).all(|i| def.folds_argument(i)), "{}", def.name);
                }
                _ => panic!("unverified first input for {}", def.name),
            }
        }
    }

    #[test]
    fn variadic_prefixes_are_conjunctions_in_source_order() {
        use Test::*;
        let c = Expr::null(T::Boolean);
        let n = Expr::null(T::Long);
        let case = Func::CaseWhen.bind(vec![c.clone(), n.clone(), c, n.clone(), n.clone()], &ctx()).unwrap();
        let coal = Func::Coalesce.bind(vec![n; 4], &ctx()).unwrap();
        let guards = |e: Expr| {
            let Kind::Call(b, _) = e.kind else { panic!() };
            b.contract.args.iter().map(|x| (x.arg, x.when.clone())).collect::<Vec<_>>()
        };
        assert_eq!(
            guards(case),
            [
                (0, vec![]),
                (1, vec![(0, True)]),
                (2, vec![(0, NotTrue)]),
                (3, vec![(0, NotTrue), (2, True)]),
                (4, vec![(0, NotTrue), (2, NotTrue)]),
            ]
        );
        assert_eq!(guards(coal)[3], (3, vec![(0, Null), (1, Null), (2, Null)]));
    }

    #[test]
    fn rejects_bad_argument_or_guard_position() {
        let x = Expr::lit(Literal::Long(1)).unwrap();
        let e = Func::Quotient.bind(vec![x.clone(), x], &ctx()).unwrap();
        let Kind::Call(b, a) = e.kind else { panic!() };
        let mut invalid = (*b).clone();
        invalid.body = Arg(2);
        assert!(invalid.verify(&a, &e.ty, e.nullable).is_err());
        invalid = (*b).clone();
        invalid.contract.args[0].when = vec![(0, Test::NotNull)];
        assert!(invalid.verify(&a, &e.ty, e.nullable).is_err());
        invalid = (*b).clone();
        invalid.body = raise("INVALID_INDEX_OF_ZERO", Ex::Runtime, vec![]);
        assert!(invalid.verify(&a, &e.ty, e.nullable).is_err());
        invalid = (*b).clone();
        invalid.body =
            Cast(Box::new(raise("DIVIDE_BY_ZERO", Ex::Runtime, vec![text(ANSI)])), T::String, true);
        assert!(invalid.verify(&a, &e.ty, e.nullable).is_err());
        invalid = (*b).clone();
        invalid.body = rejection("U-hex-float");
        assert!(invalid.verify(&a, &e.ty, e.nullable).is_err());
        invalid = (*b).clone();
        invalid.inputs[0] = T::Double;
        assert!(invalid.verify(&a, &e.ty, e.nullable).is_err());
    }
    #[test]
    fn ansi_dividend_does_not_depend_on_nullability() {
        let x = Expr::lit(Literal::Long(1)).unwrap();
        for (left, test) in [(x.clone(), Test::NotNull), (Expr::null(T::Long), Test::NotNull)] {
            let e = Func::Quotient.bind(vec![left, x.clone()], &ctx()).unwrap();
            let Kind::Call(b, _) = e.kind else { panic!() };
            assert_eq!(b.contract.args[0].arg, 1);
            assert_eq!(b.contract.args[1].when, vec![(1, test)]);
        }
    }
}
