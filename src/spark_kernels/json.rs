//! Vectorized Spark 4.3.0 JSON scalar kernels:
//! - `spark.json_array_length@1` (`json_array_length(string) -> int`)
//! - `spark.json_object_keys@1` (`json_object_keys(string) -> array<string>`)
//!
//! Matches Spark 4.3.0 `JsonExpressionUtils.java` backed by `SharedFactory.jsonFactory()`
//! (Jackson with `ALLOW_UNESCAPED_CONTROL_CHARS` and `ALLOW_SINGLE_QUOTES`):
//! - Streaming parser stops at the matching closing `]` / `}` of the outermost value
//!   (ignoring trailing tokens after a complete top-level array/object).
//! - `json_object_keys` preserves exact input key order including duplicate keys.
//! - Invalid JSON, empty strings, and non-array/non-object JSON return `NULL`.

use std::sync::Arc;

use goose_function::{
    BoundUdf, DriverContext, EvalContext, FunctionError, FunctionId, NullHandling, ResolveRequest,
    ResolvedSignature, ScalarBatch, ScalarUdf, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{Fallibility, Volatility};
use goose_types::DataType;
use goose_variant::VariantBuilder;
use goose_vector::{FlatVector, MutableBitmap, MutableBuffer, VariantVectorBuilder, Vector};

use super::{KERNEL_VERSION, SPARK_NAMESPACE};

/// Jackson 2.21 `StreamReadConstraints` defaults used by Spark 4.3.0 `SharedFactory.jsonFactory()`.
const MAX_JSON_DEPTH: usize = 1000;
const MAX_JSON_NUMBER_LEN: usize = 1000;
const MAX_JSON_NAME_LEN: usize = 50_000;
const MAX_JSON_ROW_BYTES: usize = 16 * 1024 * 1024;
const MAX_JSON_BATCH_BYTES: usize = 64 * 1024 * 1024;

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkJsonArrayLengthUdf))?;
    builder.register_scalar(Arc::new(SparkJsonObjectKeysUdf))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Jackson-compatible streaming JSON scanner
// ---------------------------------------------------------------------------

struct JsonScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonScanner<'a> {
    fn new(s: &'a str) -> Self {
        Self { bytes: s.as_bytes(), pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    /// Parses a JSON string (double-quoted or single-quoted, allowing unescaped control
    /// characters per Spark `SharedFactory.jsonFactory()`). When `out` is `Some`, appends
    /// the decoded string content into `out`. When `max_units` is `Some(limit)`, enforces
    /// Jackson's UTF-16 code-unit length constraint (e.g. `DEFAULT_MAX_NAME_LEN = 50_000`).
    fn parse_string(&mut self, mut out: Option<&mut String>, max_units: Option<usize>) -> bool {
        let Some(quote) = self.peek() else {
            return false;
        };
        if quote != b'"' && quote != b'\'' {
            return false;
        }
        self.pos += 1;
        let mut units = 0usize;
        let mut add_units = |n: usize| -> bool {
            units = units.saturating_add(n);
            max_units.is_none_or(|limit| units <= limit)
        };
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == quote {
                self.pos += 1;
                return true;
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return false;
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('"');
                        }
                    }
                    b'\'' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('\'');
                        }
                    }
                    b'\\' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('\\');
                        }
                    }
                    b'/' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('/');
                        }
                    }
                    b'b' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('\u{0008}');
                        }
                    }
                    b'f' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('\u{000C}');
                        }
                    }
                    b'n' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('\n');
                        }
                    }
                    b'r' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('\r');
                        }
                    }
                    b't' => {
                        if !add_units(1) {
                            return false;
                        }
                        if let Some(buf) = out.as_deref_mut() {
                            buf.push('\t');
                        }
                    }
                    b'u' => {
                        let Some(cu) = self.read_hex4() else {
                            return false;
                        };
                        if (0xD800..=0xDBFF).contains(&cu) {
                            // Surrogate pair: look ahead for \uDC00..\uDFFF.
                            if self.pos + 6 <= self.bytes.len()
                                && self.bytes[self.pos] == b'\\'
                                && self.bytes[self.pos + 1] == b'u'
                            {
                                let save = self.pos;
                                self.pos += 2;
                                if let Some(low) = self.read_hex4()
                                    && (0xDC00..=0xDFFF).contains(&low)
                                {
                                    if !add_units(2) {
                                        return false;
                                    }
                                    let cp = 0x10000
                                        + ((u32::from(cu - 0xD800) << 10) | u32::from(low - 0xDC00));
                                    if let Some(c) = char::from_u32(cp)
                                        && let Some(buf) = out.as_deref_mut()
                                    {
                                        buf.push(c);
                                    }
                                    continue;
                                }
                                self.pos = save;
                            }
                            // Java String.getBytes(UTF_8) replaces lone surrogates with '?' (0x3F).
                            if !add_units(1) {
                                return false;
                            }
                            if let Some(buf) = out.as_deref_mut() {
                                buf.push('?');
                            }
                        } else if (0xDC00..=0xDFFF).contains(&cu) {
                            // Java String.getBytes(UTF_8) replaces lone surrogates with '?' (0x3F).
                            if !add_units(1) {
                                return false;
                            }
                            if let Some(buf) = out.as_deref_mut() {
                                buf.push('?');
                            }
                        } else if let Some(c) = char::from_u32(u32::from(cu)) {
                            if !add_units(1) {
                                return false;
                            }
                            if let Some(buf) = out.as_deref_mut() {
                                buf.push(c);
                            }
                        }
                    }
                    _ => return false,
                }
            } else {
                // Advance one UTF-8 scalar value (input is valid UTF-8 &str).
                let start = self.pos;
                self.pos += 1;
                while self.pos < self.bytes.len() && (self.bytes[self.pos] & 0xC0) == 0x80 {
                    self.pos += 1;
                }
                let utf16_units = if self.pos - start == 4 { 2 } else { 1 };
                if !add_units(utf16_units) {
                    return false;
                }
                if let Some(buf) = out.as_deref_mut()
                    && let Ok(chunk) = std::str::from_utf8(&self.bytes[start..self.pos])
                {
                    buf.push_str(chunk);
                }
            }
        }
        false
    }

    fn read_hex4(&mut self) -> Option<u16> {
        if self.pos + 4 > self.bytes.len() {
            return None;
        }
        let mut val: u16 = 0;
        for &b in &self.bytes[self.pos..self.pos + 4] {
            let d = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return None,
            };
            val = (val << 4) | d;
        }
        self.pos += 4;
        Some(val)
    }

    fn skip_number(&mut self) -> bool {
        let mut digits = 0usize;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                digits += 1;
                // Leading zeroes like 01 are rejected by Jackson default config.
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return false;
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                digits += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                    digits += 1;
                }
            }
            _ => return false,
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return false;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
                digits += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return false;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
                digits += 1;
            }
        }
        // Jackson 2.21 StreamReadConstraints.DEFAULT_MAX_NUM_LEN = 1000 counts ASCII digits only.
        digits <= MAX_JSON_NUMBER_LEN
    }

    fn skip_literal(&mut self, lit: &[u8]) -> bool {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            true
        } else {
            false
        }
    }

    fn skip_value(&mut self, depth: usize) -> bool {
        self.skip_ws();
        match self.peek() {
            Some(b'"' | b'\'') => self.parse_string(None, None),
            Some(b'-' | b'0'..=b'9') => self.skip_number(),
            Some(b't') => self.skip_literal(b"true"),
            Some(b'f') => self.skip_literal(b"false"),
            Some(b'n') => self.skip_literal(b"null"),
            Some(b'[') => {
                if depth >= MAX_JSON_DEPTH {
                    return false;
                }
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return true;
                }
                loop {
                    if !self.skip_value(depth + 1) {
                        return false;
                    }
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return true;
                        }
                        _ => return false,
                    }
                }
            }
            Some(b'{') => {
                if depth >= MAX_JSON_DEPTH {
                    return false;
                }
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return true;
                }
                loop {
                    self.skip_ws();
                    if !self.parse_string(None, Some(MAX_JSON_NAME_LEN)) {
                        return false;
                    }
                    self.skip_ws();
                    if self.peek() != Some(b':') {
                        return false;
                    }
                    self.pos += 1;
                    if !self.skip_value(depth + 1) {
                        return false;
                    }
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return true;
                        }
                        _ => return false,
                    }
                }
            }
            _ => false,
        }
    }
}

pub(crate) fn eval_json_array_length(s: &str) -> Option<i32> {
    let mut sc = JsonScanner::new(s);
    sc.skip_ws();
    if sc.peek() != Some(b'[') {
        return None;
    }
    sc.pos += 1;
    sc.skip_ws();
    if sc.peek() == Some(b']') {
        return Some(0);
    }
    let mut count: i32 = 0;
    loop {
        if !sc.skip_value(1) {
            return None;
        }
        count = count.checked_add(1)?;
        sc.skip_ws();
        match sc.peek() {
            Some(b',') => sc.pos += 1,
            Some(b']') => return Some(count),
            _ => return None,
        }
    }
}

/// Streams top-level JSON object keys directly into `builder` (zero intermediate `Vec<String>`),
/// enforcing Jackson 2.21 `StreamReadConstraints` and explicit per-row / per-batch memory budgets.
/// Returns `Ok(Some(row_bytes))` on valid JSON object, `Ok(None)` on invalid/non-object JSON,
/// or `Err(ResourceExhausted)` on memory budget overflow.
fn stream_json_object_keys(
    s: &str,
    key_buf: &mut String,
    builder: &mut VariantBuilder,
    remaining_batch: usize,
) -> Result<Option<usize>, UdfFatalError> {
    let mut sc = JsonScanner::new(s);
    sc.skip_ws();
    if sc.peek() != Some(b'{') {
        return Ok(None);
    }
    sc.pos += 1;
    sc.skip_ws();
    let row_cap = MAX_JSON_ROW_BYTES.min(remaining_batch);
    // GooseDB Variant encoding: 16-byte array header + (12 + len) bytes per string element.
    if row_cap < 16 {
        return Err(UdfFatalError::ResourceExhausted(
            "json_object_keys output exceeded memory budget".into(),
        ));
    }
    builder.clear();
    builder.begin_array();
    if sc.peek() == Some(b'}') {
        builder
            .end_array()
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        return Ok(Some(16));
    }
    let mut row_bytes = 16usize;
    loop {
        sc.skip_ws();
        key_buf.clear();
        if !sc.parse_string(Some(key_buf), Some(MAX_JSON_NAME_LEN)) {
            return Ok(None);
        }
        sc.skip_ws();
        if sc.peek() != Some(b':') {
            return Ok(None);
        }
        sc.pos += 1;
        if !sc.skip_value(1) {
            return Ok(None);
        }
        row_bytes = row_bytes.saturating_add(key_buf.len().saturating_add(12));
        if row_bytes > row_cap {
            return Err(UdfFatalError::ResourceExhausted(
                "json_object_keys output exceeded memory budget".into(),
            ));
        }
        builder
            .add_string(key_buf)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        sc.skip_ws();
        match sc.peek() {
            Some(b',') => sc.pos += 1,
            Some(b'}') => {
                builder
                    .end_array()
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                return Ok(Some(row_bytes));
            }
            _ => return Ok(None),
        }
    }
}

// ---------------------------------------------------------------------------
// 1. spark.json_array_length@1
// ---------------------------------------------------------------------------

struct SparkJsonArrayLengthUdf;

impl ScalarUdf for SparkJsonArrayLengthUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "json_array_length", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument(
                "json_array_length expects 1 argument".into(),
            )
            .into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Utf8] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Utf8] {
            return Err(
                UdfFatalError::InvalidPayload("json_array_length expects (Utf8)".into()).into(),
            );
        }
        Ok((
            UdfFacts {
                return_type: DataType::Int32,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkJsonArrayLengthBound),
        ))
    }
}

struct SparkJsonArrayLengthBound;
impl BoundUdf for SparkJsonArrayLengthBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkJsonArrayLengthState))
    }
}
struct SparkJsonArrayLengthState;
impl UdfState for SparkJsonArrayLengthState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls: in_nulls, .. }) =
            &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation(
                "json_array_length expected flat Utf8".into(),
            )
            .into());
        };
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            match eval_json_array_length(views[i].as_str(buffers)) {
                Some(len) => out.push(len),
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
}

// ---------------------------------------------------------------------------
// 2. spark.json_object_keys@1
// ---------------------------------------------------------------------------

struct SparkJsonObjectKeysUdf;

impl ScalarUdf for SparkJsonObjectKeysUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "json_object_keys", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument(
                "json_object_keys expects 1 argument".into(),
            )
            .into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Utf8] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Utf8] {
            return Err(
                UdfFatalError::InvalidPayload("json_object_keys expects (Utf8)".into()).into(),
            );
        }
        Ok((
            UdfFacts {
                return_type: DataType::Variant,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkJsonObjectKeysBound),
        ))
    }
}

struct SparkJsonObjectKeysBound;
impl BoundUdf for SparkJsonObjectKeysBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkJsonObjectKeysState))
    }
}
struct SparkJsonObjectKeysState;
impl UdfState for SparkJsonObjectKeysState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls: in_nulls, .. }) =
            &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation(
                "json_object_keys expected flat Utf8".into(),
            )
            .into());
        };
        let mut out = VariantVectorBuilder::try_with_capacity(n)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        let mut builder = VariantBuilder::new();
        let mut key_buf = String::new();
        let mut batch_bytes = 0usize;
        for i in 0..n {
            if in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.append_null();
                continue;
            }
            let remaining = MAX_JSON_BATCH_BYTES.saturating_sub(batch_bytes);
            match stream_json_object_keys(views[i].as_str(buffers), &mut key_buf, &mut builder, remaining)? {
                Some(row_bytes) => {
                    batch_bytes = batch_bytes.saturating_add(row_bytes);
                    out.try_append_builder(&mut builder)
                        .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                }
                None => out.append_null(),
            }
        }
        Ok(Vector::Flat(
            out.try_finish()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
        ))
    }
}
