//! Vectorized Spark string & binary scalar kernels:
//! - `spark.mask@1` (`mask`)
//! - `spark.unhex@1` (`unhex`)
//! - `spark.hex@1` (`hex`)
//! - `spark.lpad@1`, `spark.rpad@1` (`lpad`/`rpad` for String and Binary)
//! - `spark.like@1` (`like`)
//! - `spark.ilike@1` (`ilike`)
//! - `spark.split_part@1` (`split_part`)
//! - `spark.left@1`, `spark.right@1` (`left`, `right`)
//! - `spark.replace@1` (`replace`)
//! - `spark.concat@1` (`concat` / `||` for String and Binary)
//! - `spark.trim@1` (`trim`/`btrim`/`ltrim`/`rtrim`)
//! - `spark.str_len@1` (`bit_length`, `octet_length`, `length`/`char_length`/`character_length`)

use std::sync::Arc;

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

use crate::errors::{SparkErrorSite, SparkExceptionKind};

use super::{KERNEL_VERSION, SPARK_NAMESPACE};

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkMaskUdf))?;
    builder.register_scalar(Arc::new(SparkUnhexUdf))?;
    builder.register_scalar(Arc::new(SparkHexUdf))?;
    builder.register_scalar(Arc::new(SparkPadUdf { is_left: true }))?;
    builder.register_scalar(Arc::new(SparkPadUdf { is_left: false }))?;
    builder.register_scalar(Arc::new(SparkLikeUdf))?;
    builder.register_scalar(Arc::new(SparkILikeUdf))?;
    builder.register_scalar(Arc::new(SparkSplitPartUdf))?;
    builder.register_scalar(Arc::new(SparkLeftRightUdf { is_left: true }))?;
    builder.register_scalar(Arc::new(SparkLeftRightUdf { is_left: false }))?;
    builder.register_scalar(Arc::new(SparkReplaceUdf))?;
    builder.register_scalar(Arc::new(SparkConcatUdf))?;
    builder.register_scalar(Arc::new(SparkTrimUdf))?;
    builder.register_scalar(Arc::new(SparkStrLenUdf))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// spark.mask@1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskPayload {
    pub upper: Option<char>,
    pub lower: Option<char>,
    pub digit: Option<char>,
    pub other: Option<char>,
}

impl MaskPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize mask payload: {e}"))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid mask payload: {e}"))
    }
}

struct SparkMaskUdf;

impl ScalarUdf for SparkMaskUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "mask", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("spark.mask expects 1 argument".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Utf8],
        })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = MaskPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Utf8,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkMaskBound { cfg })))
    }
}

struct SparkMaskBound {
    cfg: MaskPayload,
}

impl BoundUdf for SparkMaskBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkMaskState {
            cfg: self.cfg.clone(),
        }))
    }
}

struct SparkMaskState {
    cfg: MaskPayload,
}

// Unicode General Category tables matching Java `Character.getType` (`Lu`, `Ll`, `Nd`)
// used by Spark `Mask.transformCodePoint` (`maskExpressions.scala:370-374`).
const UNICODE_ND_RANGES: &[(u32, u32)] = &[
    (0x0030, 0x0039), (0x0660, 0x0669), (0x06F0, 0x06F9), (0x07C0, 0x07C9),
    (0x0966, 0x096F), (0x09E6, 0x09EF), (0x0A66, 0x0A6F), (0x0AE6, 0x0AEF),
    (0x0B66, 0x0B6F), (0x0BE6, 0x0BEF), (0x0C66, 0x0C6F), (0x0CE6, 0x0CEF),
    (0x0D66, 0x0D6F), (0x0DE6, 0x0DEF), (0x0E50, 0x0E59), (0x0ED0, 0x0ED9),
    (0x0F20, 0x0F29), (0x1040, 0x1049), (0x1090, 0x1099), (0x17E0, 0x17E9),
    (0x1810, 0x1819), (0x1946, 0x194F), (0x19D0, 0x19D9), (0x1A80, 0x1A89),
    (0x1A90, 0x1A99), (0x1B50, 0x1B59), (0x1BB0, 0x1BB9), (0x1C40, 0x1C49),
    (0x1C50, 0x1C59), (0xA620, 0xA629), (0xA8D0, 0xA8D9), (0xA900, 0xA909),
    (0xA9D0, 0xA9D9), (0xA9F0, 0xA9F9), (0xAA50, 0xAA59), (0xABF0, 0xABF9),
    (0xFF10, 0xFF19), (0x104A0, 0x104A9), (0x10D30, 0x10D39), (0x11066, 0x1106F),
    (0x110F0, 0x110F9), (0x11136, 0x1113F), (0x111D0, 0x111D9), (0x112F0, 0x112F9),
    (0x11450, 0x11459), (0x114D0, 0x114D9), (0x11650, 0x11659), (0x116C0, 0x116C9),
    (0x11730, 0x11739), (0x118E0, 0x118E9), (0x11950, 0x11959), (0x11C50, 0x11C59),
    (0x11D50, 0x11D59), (0x11DA0, 0x11DA9), (0x16A60, 0x16A69), (0x16B50, 0x16B59),
    (0x1D7CE, 0x1D7FF), (0x1E140, 0x1E149), (0x1E2F0, 0x1E2F9), (0x1E950, 0x1E959),
    (0x1FBF0, 0x1FBF9),
];

// `Other_Uppercase` code points that Rust `char::is_uppercase()` includes beyond `Lu`.
const UNICODE_OTHER_UPPER: &[(u32, u32)] = &[
    (0x2160, 0x216F), (0x24B6, 0x24CF), (0x1F130, 0x1F149),
    (0x1F150, 0x1F169), (0x1F170, 0x1F189),
];

// `Other_Lowercase` code points that Rust `char::is_lowercase()` includes beyond `Ll`.
const UNICODE_OTHER_LOWER: &[(u32, u32)] = &[
    (0x00AA, 0x00AA), (0x00BA, 0x00BA), (0x02B0, 0x02B8), (0x02C0, 0x02C1),
    (0x02E0, 0x02E4), (0x0345, 0x0345), (0x037A, 0x037A), (0x1D2C, 0x1D6A),
    (0x1D78, 0x1D78), (0x1D9B, 0x1DBF), (0x2071, 0x2071), (0x207F, 0x207F),
    (0x2090, 0x209C), (0x2170, 0x217F), (0x24D0, 0x24E9), (0x2C7C, 0x2C7D),
    (0xA69C, 0xA69D), (0xA770, 0xA770), (0xA7F8, 0xA7F9), (0xAB5C, 0xAB5F),
];

fn in_codepoint_ranges(cp: u32, ranges: &[(u32, u32)]) -> bool {
    ranges
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

fn mask_char(ch: char, cfg: &MaskPayload) -> char {
    if ch.is_ascii() {
        return match ch as u8 {
            b'A'..=b'Z' => cfg.upper.unwrap_or(ch),
            b'a'..=b'z' => cfg.lower.unwrap_or(ch),
            b'0'..=b'9' => cfg.digit.unwrap_or(ch),
            _ => cfg.other.unwrap_or(ch),
        };
    }
    let cp = ch as u32;
    if ch.is_uppercase() && !in_codepoint_ranges(cp, UNICODE_OTHER_UPPER) {
        cfg.upper.unwrap_or(ch)
    } else if ch.is_lowercase() && !in_codepoint_ranges(cp, UNICODE_OTHER_LOWER) {
        cfg.lower.unwrap_or(ch)
    } else if in_codepoint_ranges(cp, UNICODE_ND_RANGES) {
        cfg.digit.unwrap_or(ch)
    } else {
        cfg.other.unwrap_or(ch)
    }
}

impl UdfState for SparkMaskState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, .. }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("spark.mask expected flat Utf8".into()).into());
        };
        let mut out = StringViewBuilder::with_capacity(n);
        let mut scratch = String::new();
        for i in 0..n {
            let s = views[i].as_str(buffers);
            scratch.clear();
            scratch.reserve(s.len());
            for ch in s.chars() {
                scratch.push(mask_char(ch, &self.cfg));
            }
            out.append_str(&scratch);
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// spark.unhex@1
// ---------------------------------------------------------------------------

fn decode_hex_spark(s: &str) -> Option<Vec<u8>> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return Some(Vec::new());
    }
    let hex_val = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(bytes.len().div_ceil(2));
    let mut idx = 0;
    if bytes.len() % 2 == 1 {
        out.push(hex_val(bytes[0])?);
        idx = 1;
    }
    while idx < bytes.len() {
        let hi = hex_val(bytes[idx])?;
        let lo = hex_val(bytes[idx + 1])?;
        out.push((hi << 4) | lo);
        idx += 2;
    }
    Some(out)
}

struct SparkUnhexUdf;

impl ScalarUdf for SparkUnhexUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "unhex", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("spark.unhex expects 1 argument".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Utf8],
        })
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
            nullable: true,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkUnhexBound)))
    }
}

struct SparkUnhexBound;

impl BoundUdf for SparkUnhexBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkUnhexState))
    }
}

struct SparkUnhexState;

impl UdfState for SparkUnhexState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, .. }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("spark.unhex expected flat Utf8".into()).into());
        };
        let mut out = BinaryViewBuilder::with_capacity(n);
        for i in 0..n {
            match decode_hex_spark(views[i].as_str(buffers)) {
                Some(bytes) => out
                    .try_append(&bytes)
                    .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?,
                None => out.append_null(),
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// spark.hex@1
// ---------------------------------------------------------------------------

fn encode_hex_upper(bytes: &[u8], buf: &mut String) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    buf.clear();
    buf.reserve(bytes.len() * 2);
    for &b in bytes {
        buf.push(HEX[(b >> 4) as usize] as char);
        buf.push(HEX[(b & 0x0F) as usize] as char);
    }
}

struct SparkHexUdf;

impl ScalarUdf for SparkHexUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "hex", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument("spark.hex expects 1 argument".into()).into());
        };
        Ok(ResolvedSignature {
            argument_types: vec![arg.clone()],
        })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let [arg] = arg_types else {
            return Err(UdfFatalError::InvalidPayload("spark.hex expects 1 argument".into()).into());
        };
        let facts = UdfFacts {
            return_type: DataType::Utf8,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((
            facts,
            Arc::new(SparkHexBound {
                input_type: arg.clone(),
            }),
        ))
    }
}

struct SparkHexBound {
    input_type: DataType,
}

impl BoundUdf for SparkHexBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkHexState {
            input_type: self.input_type.clone(),
        }))
    }
}

struct SparkHexState {
    input_type: DataType,
}

impl UdfState for SparkHexState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let mut out = StringViewBuilder::with_capacity(n);
        let mut scratch = String::new();
        match (&self.input_type, &batch.args()[0]) {
            (DataType::Int64, Vector::Flat(FlatVector::Int64 { values, .. })) => {
                for &v in &values[..n] {
                    let s = format!("{:X}", v as u64);
                    out.append_str(&s);
                }
            }
            (DataType::Utf8, Vector::Flat(FlatVector::Utf8 { views, buffers, .. })) => {
                for i in 0..n {
                    encode_hex_upper(views[i].as_str(buffers).as_bytes(), &mut scratch);
                    out.append_str(&scratch);
                }
            }
            (DataType::Binary, Vector::Flat(FlatVector::Binary { views, buffers, .. })) => {
                for i in 0..n {
                    encode_hex_upper(views[i].0.as_bytes(buffers), &mut scratch);
                    out.append_str(&scratch);
                }
            }
            (_, other) => {
                return Err(UdfFatalError::ContractViolation(format!(
                    "spark.hex expected flat {:?}, got {}",
                    self.input_type,
                    other.data_type()
                ))
                .into());
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// spark.lpad@1 / spark.rpad@1 (String and Binary)
// ---------------------------------------------------------------------------

fn pad_string(s: &str, len: i32, pad: &str, is_left: bool, out: &mut String) {
    out.clear();
    if len <= 0 {
        return;
    }
    let target = len as usize;
    let char_len = s.chars().count();
    if char_len >= target {
        for ch in s.chars().take(target) {
            out.push(ch);
        }
        return;
    }
    if pad.is_empty() {
        out.push_str(s);
        return;
    }
    let need = target - char_len;
    if is_left {
        for ch in pad.chars().cycle().take(need) {
            out.push(ch);
        }
        out.push_str(s);
    } else {
        out.push_str(s);
        for ch in pad.chars().cycle().take(need) {
            out.push(ch);
        }
    }
}

fn pad_binary(s: &[u8], len: i32, pad: &[u8], is_left: bool, out: &mut Vec<u8>) {
    out.clear();
    if len <= 0 {
        return;
    }
    let target = len as usize;
    if s.len() >= target {
        out.extend_from_slice(&s[..target]);
        return;
    }
    if pad.is_empty() {
        out.extend_from_slice(s);
        return;
    }
    let need = target - s.len();
    out.reserve(target);
    if is_left {
        let mut rem = need;
        while rem > 0 {
            let take = rem.min(pad.len());
            out.extend_from_slice(&pad[..take]);
            rem -= take;
        }
        out.extend_from_slice(s);
    } else {
        out.extend_from_slice(s);
        let mut rem = need;
        while rem > 0 {
            let take = rem.min(pad.len());
            out.extend_from_slice(&pad[..take]);
            rem -= take;
        }
    }
}

struct SparkPadUdf {
    is_left: bool,
}

impl ScalarUdf for SparkPadUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(
            SPARK_NAMESPACE,
            if self.is_left { "lpad" } else { "rpad" },
            KERNEL_VERSION,
        )
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [s, _len, pad] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument("spark.lpad/rpad expects 3 arguments".into()).into());
        };
        let ty = if *s == DataType::Binary && *pad == DataType::Binary {
            DataType::Binary
        } else {
            DataType::Utf8
        };
        Ok(ResolvedSignature {
            argument_types: vec![ty.clone(), DataType::Int32, ty],
        })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let [s, _, _] = arg_types else {
            return Err(UdfFatalError::InvalidPayload("spark.lpad/rpad expects 3 arguments".into()).into());
        };
        let is_binary = *s == DataType::Binary;
        let facts = UdfFacts {
            return_type: if is_binary {
                DataType::Binary
            } else {
                DataType::Utf8
            },
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((
            facts,
            Arc::new(SparkPadBound {
                is_left: self.is_left,
                is_binary,
            }),
        ))
    }
}

struct SparkPadBound {
    is_left: bool,
    is_binary: bool,
}

impl BoundUdf for SparkPadBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkPadState {
            is_left: self.is_left,
            is_binary: self.is_binary,
        }))
    }
}

struct SparkPadState {
    is_left: bool,
    is_binary: bool,
}

impl UdfState for SparkPadState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Int32 { values: lens, .. }) = &batch.args()[1] else {
            return Err(UdfFatalError::ContractViolation("spark.lpad/rpad expected Int32 len".into()).into());
        };
        if self.is_binary {
            let Vector::Flat(FlatVector::Binary {
                views: s_views,
                buffers: s_bufs,
                ..
            }) = &batch.args()[0]
            else {
                return Err(UdfFatalError::ContractViolation("spark.lpad/rpad expected Binary".into()).into());
            };
            let Vector::Flat(FlatVector::Binary {
                views: p_views,
                buffers: p_bufs,
                ..
            }) = &batch.args()[2]
            else {
                return Err(UdfFatalError::ContractViolation("spark.lpad/rpad expected Binary pad".into()).into());
            };
            let mut out = BinaryViewBuilder::with_capacity(n);
            let mut scratch = Vec::new();
            for i in 0..n {
                pad_binary(
                    s_views[i].0.as_bytes(s_bufs),
                    lens[i],
                    p_views[i].0.as_bytes(p_bufs),
                    self.is_left,
                    &mut scratch,
                );
                out.try_append(&scratch)
                    .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
            }
            Ok(Vector::Flat(out.finish()))
        } else {
            let Vector::Flat(FlatVector::Utf8 {
                views: s_views,
                buffers: s_bufs,
                ..
            }) = &batch.args()[0]
            else {
                return Err(UdfFatalError::ContractViolation("spark.lpad/rpad expected Utf8".into()).into());
            };
            let Vector::Flat(FlatVector::Utf8 {
                views: p_views,
                buffers: p_bufs,
                ..
            }) = &batch.args()[2]
            else {
                return Err(UdfFatalError::ContractViolation("spark.lpad/rpad expected Utf8 pad".into()).into());
            };
            let mut out = StringViewBuilder::with_capacity(n);
            let mut scratch = String::new();
            for i in 0..n {
                pad_string(
                    s_views[i].as_str(s_bufs),
                    lens[i],
                    p_views[i].as_str(p_bufs),
                    self.is_left,
                    &mut scratch,
                );
                out.append_str(&scratch);
            }
            Ok(Vector::Flat(out.finish()))
        }
    }
}

// ---------------------------------------------------------------------------
// spark.like@1 (case-sensitive SQL LIKE with Spark escape validation)
// & spark.ilike@1 (Unicode case-insensitive SQL LIKE with custom escape char)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LikePayload {
    pub escape: char,
}

impl LikePayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize like payload: {e}"))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.is_empty() {
            return Ok(Self { escape: '\\' });
        }
        serde_json::from_slice(bytes).map_err(|e| format!("invalid like payload: {e}"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ILikePayload {
    pub escape: char,
}

impl ILikePayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize ilike payload: {e}"))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.is_empty() {
            return Ok(Self { escape: '\\' });
        }
        serde_json::from_slice(bytes).map_err(|e| format!("invalid ilike payload: {e}"))
    }
}

#[derive(Clone, Copy)]
enum LikeTok {
    AnySeq,
    AnyOne,
    Literal(char),
}

/// Validates a Spark LIKE pattern per `StringUtils.escapeLikeRegex`:
/// `escape` may only precede `'%'`, `'_'`, or `escape`, and may not end the pattern.
pub fn validate_like_pattern(pat: &str, escape: char) -> Result<(), (bool, Option<char>)> {
    let mut chars = pat.chars();
    while let Some(c) = chars.next() {
        if c == escape {
            match chars.next() {
                Some('%' | '_') => {}
                Some(next) if next == escape => {}
                Some(next) => return Err((false, Some(next))),
                None => return Err((true, None)),
            }
        }
    }
    Ok(())
}

fn to_sql_string_value(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\\' || ch == '\'' {
            out.push('\\');
        }
        out.push(ch);
    }
    out.push('\'');
    out
}

fn invalid_format_esc_at_end_error(pattern: &str) -> UdfValueError {
    let fmt = to_sql_string_value(pattern);
    let spark = SparkErrorSite::new(
        "INVALID_FORMAT.ESC_AT_THE_END",
        SparkExceptionKind::PlainAnalysis,
    )
    .error(vec![fmt]);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "INVALID_FORMAT.ESC_AT_THE_END".into(),
            sqlstate: Some("42601".into()),
            exception_kind: Some(SparkExceptionKind::PlainAnalysis.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

fn invalid_format_esc_in_middle_error(pattern: &str, ch: char) -> UdfValueError {
    let fmt = to_sql_string_value(pattern);
    let mut ch_buf = [0u8; 4];
    let ch_sql = to_sql_string_value(ch.encode_utf8(&mut ch_buf));
    let spark = SparkErrorSite::new(
        "INVALID_FORMAT.ESC_IN_THE_MIDDLE",
        SparkExceptionKind::PlainAnalysis,
    )
    .error(vec![fmt, ch_sql]);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "INVALID_FORMAT.ESC_IN_THE_MIDDLE".into(),
            sqlstate: Some("42601".into()),
            exception_kind: Some(SparkExceptionKind::PlainAnalysis.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

/// Validates and compiles a LIKE/ILIKE pattern matching Spark
/// `StringUtils.escapeLikeRegex` (`StringUtils.scala:48-65`).
fn compile_like_pattern(pat: &str, escape: char) -> Result<Vec<LikeTok>, UdfValueError> {
    let mut toks = Vec::new();
    let mut chars = pat.chars();
    while let Some(c) = chars.next() {
        if c == escape {
            let Some(next) = chars.next() else {
                return Err(invalid_format_esc_at_end_error(pat));
            };
            if next == '_' || next == '%' || next == escape {
                toks.push(LikeTok::Literal(next));
            } else {
                return Err(invalid_format_esc_in_middle_error(pat, next));
            }
        } else if c == '%' {
            if !matches!(toks.last(), Some(LikeTok::AnySeq)) {
                toks.push(LikeTok::AnySeq);
            }
        } else if c == '_' {
            toks.push(LikeTok::AnyOne);
        } else {
            toks.push(LikeTok::Literal(c));
        }
    }
    Ok(toks)
}

fn match_like_tokens(text: &[char], toks: &[LikeTok]) -> bool {
    let (mut ti, mut pi) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti: usize = 0;

    while ti < text.len() {
        if pi < toks.len() {
            match toks[pi] {
                LikeTok::AnySeq => {
                    star_pi = Some(pi);
                    star_ti = ti;
                    pi += 1;
                    continue;
                }
                LikeTok::AnyOne => {
                    ti += 1;
                    pi += 1;
                    continue;
                }
                LikeTok::Literal(c) if text[ti] == c => {
                    ti += 1;
                    pi += 1;
                    continue;
                }
                _ => {}
            }
        }
        if let Some(sp) = star_pi {
            star_ti += 1;
            ti = star_ti;
            pi = sp + 1;
        } else {
            return false;
        }
    }
    while pi < toks.len() && matches!(toks[pi], LikeTok::AnySeq) {
        pi += 1;
    }
    pi == toks.len()
}

struct SparkLikeUdf;

impl ScalarUdf for SparkLikeUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "like", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument("spark.like expects 2 arguments".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Utf8, DataType::Utf8],
        })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = LikePayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Boolean,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Fallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkLikeBound { escape: cfg.escape })))
    }
}

struct SparkLikeBound {
    escape: char,
}

impl BoundUdf for SparkLikeBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkLikeState { escape: self.escape }))
    }
}

struct SparkLikeState {
    escape: char,
}

impl UdfState for SparkLikeState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 {
            views: s_views,
            buffers: s_bufs,
            ..
        }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("spark.like expected Utf8".into()).into());
        };
        let Vector::Flat(FlatVector::Utf8 {
            views: p_views,
            buffers: p_bufs,
            ..
        }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation("spark.like expected Utf8 pattern".into()).into());
        };
        let mut bm = MutableBitmap::new_all_unset(n);
        let mut text_chars = Vec::new();
        let mut last_pat: Option<(&str, Vec<LikeTok>)> = None;
        for i in 0..n {
            let s = s_views[i].as_str(s_bufs);
            let p = p_views[i].as_str(p_bufs);
            let toks = match &last_pat {
                Some((prev, cached)) if *prev == p => cached.as_slice(),
                _ => {
                    let compiled = compile_like_pattern(p, self.escape)?;
                    last_pat = Some((p, compiled));
                    last_pat.as_ref().unwrap().1.as_slice()
                }
            };
            text_chars.clear();
            text_chars.extend(s.chars());
            if match_like_tokens(&text_chars, toks) {
                bm.set(i);
            }
        }
        Ok(Vector::Flat(FlatVector::Boolean {
            values: bm.freeze(),
            nulls: None,
        }))
    }
}

struct SparkILikeUdf;

impl ScalarUdf for SparkILikeUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "ilike", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument("spark.ilike expects 2 arguments".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Utf8, DataType::Utf8],
        })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = ILikePayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Boolean,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Fallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkILikeBound { escape: cfg.escape })))
    }
}

struct SparkILikeBound {
    escape: char,
}

impl BoundUdf for SparkILikeBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkILikeState {
            escape: self.escape,
        }))
    }
}

struct SparkILikeState {
    escape: char,
}

impl UdfState for SparkILikeState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 {
            views: s_views,
            buffers: s_bufs,
            ..
        }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("spark.ilike expected Utf8".into()).into());
        };
        let Vector::Flat(FlatVector::Utf8 {
            views: p_views,
            buffers: p_bufs,
            ..
        }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation("spark.ilike expected Utf8 pattern".into()).into());
        };
        let mut bm = MutableBitmap::new_all_unset(n);
        let mut text_chars = Vec::new();
        for i in 0..n {
            // Spark `ILike(l, r, esc)` rewrites to `Like(Lower(l), Lower(r), esc)`:
            // whole-string lowercase first (handling Greek final sigma), then escape validation.
            let lower_s = s_views[i].as_str(s_bufs).to_lowercase();
            let lower_p = p_views[i].as_str(p_bufs).to_lowercase();
            let toks = compile_like_pattern(&lower_p, self.escape)?;
            text_chars.clear();
            text_chars.extend(lower_s.chars());
            if match_like_tokens(&text_chars, &toks) {
                bm.set(i);
            }
        }
        Ok(Vector::Flat(FlatVector::Boolean {
            values: bm.freeze(),
            nulls: None,
        }))
    }
}

// ---------------------------------------------------------------------------
// spark.split_part@1
// ---------------------------------------------------------------------------

fn invalid_index_of_zero_error() -> UdfValueError {
    let spark = SparkErrorSite::new("INVALID_INDEX_OF_ZERO", SparkExceptionKind::Runtime)
        .error(vec![]);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "INVALID_INDEX_OF_ZERO".into(),
            sqlstate: Some("22003".into()),
            exception_kind: Some(SparkExceptionKind::Runtime.wire_name().into()),
            parameters: Vec::new(),
        },
    }
}

struct SparkSplitPartUdf;

impl ScalarUdf for SparkSplitPartUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "split_part", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 3 {
            return Err(UdfValueError::InvalidArgument("spark.split_part expects 3 arguments".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Utf8, DataType::Utf8, DataType::Int32],
        })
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
            fallibility: Fallibility::Fallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkSplitPartBound)))
    }
}

struct SparkSplitPartBound;

impl BoundUdf for SparkSplitPartBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkSplitPartState))
    }
}

struct SparkSplitPartState;

impl UdfState for SparkSplitPartState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 {
            views: s_views,
            buffers: s_bufs,
            ..
        }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("spark.split_part expected Utf8".into()).into());
        };
        let Vector::Flat(FlatVector::Utf8 {
            views: d_views,
            buffers: d_bufs,
            ..
        }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation("spark.split_part expected Utf8 delim".into()).into());
        };
        let Vector::Flat(FlatVector::Int32 { values: parts_n, .. }) = &batch.args()[2] else {
            return Err(UdfFatalError::ContractViolation("spark.split_part expected Int32 partNum".into()).into());
        };

        let mut out = StringViewBuilder::with_capacity(n);
        for i in 0..n {
            let pnum = parts_n[i];
            if pnum == 0 {
                return Err(invalid_index_of_zero_error().into());
            }
            let s = s_views[i].as_str(s_bufs);
            let delim = d_views[i].as_str(d_bufs);
            if delim.is_empty() {
                if pnum == 1 || pnum == -1 {
                    out.append_str(s);
                } else {
                    out.append_str("");
                }
                continue;
            }
            let parts: Vec<&str> = s.split(delim).collect();
            let chosen = if pnum > 0 {
                parts.get((pnum - 1) as usize).copied().unwrap_or("")
            } else {
                let back = pnum.unsigned_abs() as usize;
                if back <= parts.len() {
                    parts[parts.len() - back]
                } else {
                    ""
                }
            };
            out.append_str(chosen);
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// spark.left@1 / spark.right@1
// ---------------------------------------------------------------------------

struct SparkLeftRightUdf {
    is_left: bool,
}

impl ScalarUdf for SparkLeftRightUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(
            SPARK_NAMESPACE,
            if self.is_left { "left" } else { "right" },
            KERNEL_VERSION,
        )
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument("spark.left/right expects 2 arguments".into()).into());
        }
        let first_ty = if self.is_left && req.argument_types[0] == DataType::Binary {
            DataType::Binary
        } else {
            DataType::Utf8
        };
        Ok(ResolvedSignature {
            argument_types: vec![first_ty, DataType::Int32],
        })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let is_binary = self.is_left && arg_types.first() == Some(&DataType::Binary);
        let facts = UdfFacts {
            return_type: if is_binary {
                DataType::Binary
            } else {
                DataType::Utf8
            },
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((
            facts,
            Arc::new(SparkLeftRightBound {
                is_left: self.is_left,
                is_binary,
            }),
        ))
    }
}

struct SparkLeftRightBound {
    is_left: bool,
    is_binary: bool,
}

impl BoundUdf for SparkLeftRightBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkLeftRightState {
            is_left: self.is_left,
            is_binary: self.is_binary,
        }))
    }
}

struct SparkLeftRightState {
    is_left: bool,
    is_binary: bool,
}

impl UdfState for SparkLeftRightState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Int32 { values: lens, .. }) = &batch.args()[1] else {
            return Err(UdfFatalError::ContractViolation("spark.left/right expected Int32".into()).into());
        };
        if self.is_binary {
            let Vector::Flat(FlatVector::Binary { views, buffers, .. }) = &batch.args()[0] else {
                return Err(UdfFatalError::ContractViolation("spark.left expected Binary".into()).into());
            };
            let mut out = BinaryViewBuilder::with_capacity(n);
            for i in 0..n {
                let k = lens[i];
                if k <= 0 {
                    out.try_append(&[])
                        .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
                    continue;
                }
                let bytes = views[i].0.as_bytes(buffers);
                let end = (k as usize).min(bytes.len());
                out.try_append(&bytes[..end])
                    .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
            }
            return Ok(Vector::Flat(out.finish()));
        }
        let Vector::Flat(FlatVector::Utf8 { views, buffers, .. }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("spark.left/right expected Utf8".into()).into());
        };
        let mut out = StringViewBuilder::with_capacity(n);
        for i in 0..n {
            let k = lens[i];
            if k <= 0 {
                out.append_str("");
                continue;
            }
            let s = views[i].as_str(buffers);
            let take = k as usize;
            if self.is_left {
                let end = s
                    .char_indices()
                    .nth(take)
                    .map_or(s.len(), |(idx, _)| idx);
                out.append_str(&s[..end]);
            } else {
                let total = s.chars().count();
                if take >= total {
                    out.append_str(s);
                } else {
                    let start = s
                        .char_indices()
                        .nth(total - take)
                        .map_or(s.len(), |(idx, _)| idx);
                    out.append_str(&s[start..]);
                }
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// spark.replace@1
// ---------------------------------------------------------------------------

struct SparkReplaceUdf;

impl ScalarUdf for SparkReplaceUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "replace", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 3 {
            return Err(UdfValueError::InvalidArgument("spark.replace expects 3 arguments".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Utf8, DataType::Utf8, DataType::Utf8],
        })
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
        Ok((facts, Arc::new(SparkReplaceBound)))
    }
}

struct SparkReplaceBound;

impl BoundUdf for SparkReplaceBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkReplaceState))
    }
}

struct SparkReplaceState;

impl UdfState for SparkReplaceState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 {
            views: s_views,
            buffers: s_bufs,
            ..
        }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("spark.replace expected Utf8".into()).into());
        };
        let Vector::Flat(FlatVector::Utf8 {
            views: f_views,
            buffers: f_bufs,
            ..
        }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation("spark.replace expected Utf8 search".into()).into());
        };
        let Vector::Flat(FlatVector::Utf8 {
            views: r_views,
            buffers: r_bufs,
            ..
        }) = &batch.args()[2]
        else {
            return Err(UdfFatalError::ContractViolation("spark.replace expected Utf8 repl".into()).into());
        };
        let mut out = StringViewBuilder::with_capacity(n);
        for i in 0..n {
            let src = s_views[i].as_str(s_bufs);
            let search = f_views[i].as_str(f_bufs);
            let repl = r_views[i].as_str(r_bufs);
            if search.is_empty() {
                out.append_str(src);
            } else {
                let replaced = src.replace(search, repl);
                out.append_str(&replaced);
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// spark.concat@1 (variadic String or Binary)
// ---------------------------------------------------------------------------

struct SparkConcatUdf;

impl ScalarUdf for SparkConcatUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "concat", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let ty = if req.argument_types.first() == Some(&DataType::Binary) {
            DataType::Binary
        } else {
            DataType::Utf8
        };
        Ok(ResolvedSignature {
            argument_types: vec![ty; req.argument_types.len()],
        })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let is_binary = arg_types.first() == Some(&DataType::Binary);
        let facts = UdfFacts {
            return_type: if is_binary {
                DataType::Binary
            } else {
                DataType::Utf8
            },
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkConcatBound { is_binary })))
    }
}

struct SparkConcatBound {
    is_binary: bool,
}

impl BoundUdf for SparkConcatBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkConcatState {
            is_binary: self.is_binary,
        }))
    }
}

struct SparkConcatState {
    is_binary: bool,
}

impl UdfState for SparkConcatState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let args = batch.args();
        if self.is_binary {
            let mut out = BinaryViewBuilder::with_capacity(n);
            let mut buf = Vec::new();
            for row in 0..n {
                buf.clear();
                for arg in args {
                    let Vector::Flat(FlatVector::Binary { views, buffers, .. }) = arg else {
                        return Err(UdfFatalError::ContractViolation(
                            "spark.concat expected Binary".into(),
                        )
                        .into());
                    };
                    buf.extend_from_slice(views[row].0.as_bytes(buffers));
                }
                out.try_append(&buf)
                    .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
            }
            Ok(Vector::Flat(out.finish()))
        } else {
            let mut out = StringViewBuilder::with_capacity(n);
            let mut buf = String::new();
            for row in 0..n {
                buf.clear();
                for arg in args {
                    let Vector::Flat(FlatVector::Utf8 { views, buffers, .. }) = arg else {
                        return Err(UdfFatalError::ContractViolation(
                            "spark.concat expected Utf8".into(),
                        )
                        .into());
                    };
                    buf.push_str(views[row].as_str(buffers));
                }
                out.append_str(&buf);
            }
            Ok(Vector::Flat(out.finish()))
        }
    }
}

// ---------------------------------------------------------------------------
// spark.trim@1 (`trim` / `btrim` / `ltrim` / `rtrim`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrimMode {
    Both,
    Left,
    Right,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrimPayload {
    pub mode: TrimMode,
}

impl TrimPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize trim payload: {e}"))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid trim payload: {e}"))
    }
}

struct SparkTrimUdf;

impl ScalarUdf for SparkTrimUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "trim", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if !matches!(req.argument_types.len(), 1 | 2) {
            return Err(UdfValueError::InvalidArgument("spark.trim expects 1 or 2 arguments".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Utf8; req.argument_types.len()],
        })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = TrimPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Utf8,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkTrimBound { mode: cfg.mode })))
    }
}

struct SparkTrimBound {
    mode: TrimMode,
}

impl BoundUdf for SparkTrimBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkTrimState { mode: self.mode }))
    }
}

struct SparkTrimState {
    mode: TrimMode,
}

impl UdfState for SparkTrimState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 {
            views: s_views,
            buffers: s_bufs,
            ..
        }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("spark.trim expected Utf8".into()).into());
        };
        let chars_arg = if batch.args().len() == 2 {
            let Vector::Flat(FlatVector::Utf8 { views, buffers, .. }) = &batch.args()[1] else {
                return Err(UdfFatalError::ContractViolation("spark.trim expected Utf8 chars".into()).into());
            };
            Some((views, buffers))
        } else {
            None
        };
        let mut out = StringViewBuilder::with_capacity(n);
        for i in 0..n {
            let s = s_views[i].as_str(s_bufs);
            let trimmed = if let Some((c_views, c_bufs)) = chars_arg {
                let pat = c_views[i].as_str(c_bufs);
                let pred = |c: char| pat.contains(c);
                match self.mode {
                    TrimMode::Both => s.trim_matches(pred),
                    TrimMode::Left => s.trim_start_matches(pred),
                    TrimMode::Right => s.trim_end_matches(pred),
                }
            } else {
                // Spark default trim strips ASCII space (0x20).
                match self.mode {
                    TrimMode::Both => s.trim_matches(' '),
                    TrimMode::Left => s.trim_start_matches(' '),
                    TrimMode::Right => s.trim_end_matches(' '),
                }
            };
            out.append_str(trimmed);
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// spark.str_len@1 (`bit_length`, `octet_length`, `length`/`char_length`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StrLenMode {
    Chars,
    Bytes,
    Bits,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrLenPayload {
    pub mode: StrLenMode,
}

impl StrLenPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize str_len payload: {e}"))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid str_len payload: {e}"))
    }
}

struct SparkStrLenUdf;

impl ScalarUdf for SparkStrLenUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "str_len", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument("spark.str_len expects 1 argument".into()).into());
        };
        Ok(ResolvedSignature {
            argument_types: vec![arg.clone()],
        })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let [arg] = arg_types else {
            return Err(UdfFatalError::InvalidPayload("spark.str_len expects 1 argument".into()).into());
        };
        let cfg = StrLenPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Int32,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((
            facts,
            Arc::new(SparkStrLenBound {
                is_binary: *arg == DataType::Binary,
                mode: cfg.mode,
            }),
        ))
    }
}

struct SparkStrLenBound {
    is_binary: bool,
    mode: StrLenMode,
}

impl BoundUdf for SparkStrLenBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkStrLenState {
            is_binary: self.is_binary,
            mode: self.mode,
        }))
    }
}

struct SparkStrLenState {
    is_binary: bool,
    mode: StrLenMode,
}

impl UdfState for SparkStrLenState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        if self.is_binary {
            let Vector::Flat(FlatVector::Binary { views, buffers, .. }) = &batch.args()[0] else {
                return Err(UdfFatalError::ContractViolation("spark.str_len expected Binary".into()).into());
            };
            for i in 0..n {
                let len = views[i].0.as_bytes(buffers).len() as i32;
                out.push(match self.mode {
                    StrLenMode::Bits => len.wrapping_mul(8),
                    StrLenMode::Bytes | StrLenMode::Chars => len,
                });
            }
        } else {
            let Vector::Flat(FlatVector::Utf8 { views, buffers, .. }) = &batch.args()[0] else {
                return Err(UdfFatalError::ContractViolation("spark.str_len expected Utf8".into()).into());
            };
            for i in 0..n {
                let s = views[i].as_str(buffers);
                let len = match self.mode {
                    StrLenMode::Chars => s.chars().count() as i32,
                    StrLenMode::Bytes => s.len() as i32,
                    StrLenMode::Bits => (s.len() as i32).wrapping_mul(8),
                };
                out.push(len);
            }
        }
        Ok(Vector::Flat(FlatVector::Int32 {
            values: out.freeze(),
            nulls: None,
        }))
    }
}
