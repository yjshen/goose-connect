//! `spark.sum@1` and `spark.avg@1` Spark aggregate UDAFs (ANSI, Legacy, Try).

use std::sync::Arc;

use goose_common::{ErrorCode, UserErrorDetail};
use goose_function::{
    AggregateFacts, AggregateUdf, BoundAggregate, EvalContext, FunctionError, FunctionId,
    GroupsAccumulator, ResolveRequest, ResolvedSignature, StateField, UdfArg, UdfError,
    UdfFatalError, UdfRegistryBuilder, UdfValueError,
};
use goose_ir::{ExternalScalarRef, ScalarValue};
use goose_types::DataType;
use goose_vector::{AlignedBuffer, FlatVector, MutableBitmap, SelectivityVector, Vector};
use serde::{Deserialize, Serialize};

use crate::errors::{ANSI, SparkErrorSite, SparkExceptionKind};

use super::arith::ArithKind;
use super::decimal::{MAX_DECIMAL_U128, U512, decimal_avg_div};
use super::vec_util::{
    bool_flat_vector, read_bool_at, read_decimal_at, read_f64_at, read_i64_at,
};
use super::{KERNEL_VERSION, SPARK_NAMESPACE};

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_aggregate(Arc::new(SparkSumUdf))?;
    builder.register_aggregate(Arc::new(SparkAvgUdf))?;
    builder.register_aggregate(Arc::new(SparkFirstUdf))?;
    builder.register_aggregate(Arc::new(SparkLastUdf))?;
    Ok(())
}

/// Evaluation mode carried in `spark.sum@1` and `spark.avg@1` aggregate payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SparkAggMode {
    Ansi,
    Legacy,
    Try,
}

/// Serializable payload for `spark.sum@1` and `spark.avg@1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparkAggPayload {
    pub mode: SparkAggMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_precision: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_scale: Option<i8>,
}

impl SparkAggPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        let bytes = serde_json::to_vec(self).map_err(|e| format!("serialize agg payload: {e}"))?;
        if bytes.len() > ExternalScalarRef::MAX_PAYLOAD_BYTES {
            return Err(format!(
                "aggregate payload size {} exceeds maximum {}",
                bytes.len(),
                ExternalScalarRef::MAX_PAYLOAD_BYTES
            ));
        }
        Ok(bytes)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.is_empty() {
            return Ok(Self {
                mode: SparkAggMode::Ansi,
                out_precision: None,
                out_scale: None,
            });
        }
        serde_json::from_slice(bytes).map_err(|e| format!("invalid aggregate payload: {e}"))
    }
}


// ---------------------------------------------------------------------------
// Spark structured overflow error builders
// ---------------------------------------------------------------------------

fn spark_agg_overflow_error(alternative_func: &str) -> UdfValueError {
    let alt = format!(" Use '{alternative_func}' to tolerate overflow and return NULL instead.");
    let spark = SparkErrorSite::new("ARITHMETIC_OVERFLOW", SparkExceptionKind::Arithmetic)
        .error(vec!["overflow".into(), alt, ANSI.into()]);
    UdfValueError::Structured {
        code: ErrorCode::Overflow,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "ARITHMETIC_OVERFLOW".into(),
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
// spark.sum@1 AggregateUdf
// ---------------------------------------------------------------------------

struct SparkSumUdf;

impl AggregateUdf for SparkSumUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "sum", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.sum expects 1 argument, got {}",
                req.argument_types.len()
            ))
            .into());
        };
        let target = match arg {
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 | DataType::Null => {
                DataType::Int64
            }
            DataType::Float32 | DataType::Float64 => DataType::Float64,
            DataType::Decimal(p, s) => DataType::Decimal(*p, *s),
            other => {
                return Err(UdfValueError::InvalidCast(format!(
                    "spark.sum does not support input type {other}"
                ))
                .into());
            }
        };
        Ok(ResolvedSignature {
            argument_types: vec![target],
        })
    }

    fn bind(&self, args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        let (out_precision, out_scale) = match args.first().map(|a| &a.data_type) {
            Some(DataType::Decimal(p, s)) => (Some((*p).saturating_add(10).min(38)), Some(*s)),
            _ => (None, None),
        };
        SparkAggPayload {
            mode: SparkAggMode::Ansi,
            out_precision,
            out_scale,
        }
        .encode()
        .map_err(|e| UdfFatalError::InvalidPayload(e).into())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(AggregateFacts, Arc<dyn BoundAggregate>), UdfError> {
        let spec = SparkAggPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let [arg] = arg_types else {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.sum expects 1 argument type, got {}",
                arg_types.len()
            ))
            .into());
        };

        match arg {
            DataType::Int32 | DataType::Int64 => {
                let mut state_fields = vec![
                    StateField {
                        name: "sum".into(),
                        data_type: DataType::Int64,
                        nullable: false,
                    },
                    StateField {
                        name: "has_val".into(),
                        data_type: DataType::Boolean,
                        nullable: false,
                    },
                ];
                if spec.mode == SparkAggMode::Try {
                    state_fields.push(StateField {
                        name: "overflowed".into(),
                        data_type: DataType::Boolean,
                        nullable: false,
                    });
                }
                let facts = AggregateFacts {
                    return_type: DataType::Int64,
                    nullable: true,
                    state_fields,
                    bytes_per_group: 16,
                };
                Ok((facts, Arc::new(SparkSumI64Bound { mode: spec.mode })))
            }
            DataType::Float64 => {
                let facts = AggregateFacts {
                    return_type: DataType::Float64,
                    nullable: true,
                    state_fields: vec![
                        StateField {
                            name: "sum".into(),
                            data_type: DataType::Float64,
                            nullable: false,
                        },
                        StateField {
                            name: "has_val".into(),
                            data_type: DataType::Boolean,
                            nullable: false,
                        },
                    ],
                    bytes_per_group: 16,
                };
                Ok((facts, Arc::new(SparkSumF64Bound)))
            }
            DataType::Decimal(p, s) => {
                let out_p = (*p).saturating_add(10).min(38);
                let out_s = *s;
                if let Some(req_p) = spec.out_precision
                    && req_p != out_p
                {
                    return Err(UdfFatalError::InvalidPayload(format!(
                        "spark.sum decimal out_precision {req_p} does not match expected {out_p}"
                    ))
                    .into());
                }
                if let Some(req_s) = spec.out_scale
                    && req_s != out_s
                {
                    return Err(UdfFatalError::InvalidPayload(format!(
                        "spark.sum decimal out_scale {req_s} does not match expected {out_s}"
                    ))
                    .into());
                }
                let facts = AggregateFacts {
                    return_type: DataType::Decimal(out_p, out_s),
                    nullable: true,
                    state_fields: vec![
                        StateField {
                            name: "sum".into(),
                            data_type: DataType::Decimal(38, *s),
                            nullable: false,
                        },
                        StateField {
                            name: "has_val".into(),
                            data_type: DataType::Boolean,
                            nullable: false,
                        },
                        StateField {
                            name: "overflowed".into(),
                            data_type: DataType::Boolean,
                            nullable: false,
                        },
                    ],
                    bytes_per_group: 32,
                };
                Ok((
                    facts,
                    Arc::new(SparkSumDecimalBound {
                        mode: spec.mode,
                        in_scale: *s,
                        out_precision: out_p,
                        out_scale: out_s,
                    }),
                ))
            }
            other => Err(UdfFatalError::InvalidPayload(format!(
                "spark.sum unsupported argument type {other}"
            ))
            .into()),
        }
    }
}

struct SparkSumI64Bound {
    mode: SparkAggMode,
}

impl BoundAggregate for SparkSumI64Bound {
    fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(SparkSumI64Acc {
            mode: self.mode,
            sums: Vec::new(),
            has_val: Vec::new(),
            overflowed: Vec::new(),
        })
    }
}

struct SparkSumI64Acc {
    mode: SparkAggMode,
    sums: Vec<i64>,
    has_val: Vec<bool>,
    overflowed: Vec<bool>,
}

impl SparkSumI64Acc {
    #[inline]
    fn add_one(&mut self, g: usize, v: i64) -> Result<(), UdfError> {
        self.has_val[g] = true;
        match self.mode {
            SparkAggMode::Ansi => {
                self.sums[g] = self.sums[g]
                    .checked_add(v)
                    .ok_or_else(|| spark_agg_overflow_error("try_sum"))?;
            }
            SparkAggMode::Legacy => {
                self.sums[g] = self.sums[g].wrapping_add(v);
            }
            SparkAggMode::Try => {
                if !self.overflowed[g] {
                    match self.sums[g].checked_add(v) {
                        Some(s) => self.sums[g] = s,
                        None => {
                            self.overflowed[g] = true;
                            self.sums[g] = 0;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl GroupsAccumulator for SparkSumI64Acc {
    fn resize(&mut self, total_groups: usize) {
        self.sums.resize(total_groups, 0);
        self.has_val.resize(total_groups, false);
        if self.mode == SparkAggMode::Try {
            self.overflowed.resize(total_groups, false);
        }
    }

    fn update_batch(
        &mut self,
        args: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let input = args[0];
        if let Vector::Flat(FlatVector::Int64 { values, nulls }) = input {
            let vals = values.as_slice();
            match (active, nulls) {
                (None, None) => {
                    for (row, &gid) in group_ids.iter().enumerate() {
                        self.add_one(gid as usize, vals[row])?;
                    }
                }
                (Some(mask), None) => {
                    for row in mask.iter_selected() {
                        self.add_one(group_ids[row] as usize, vals[row])?;
                    }
                }
                (None, Some(nb)) => {
                    for (row, &gid) in group_ids.iter().enumerate() {
                        if nb.is_set(row) {
                            self.add_one(gid as usize, vals[row])?;
                        }
                    }
                }
                (Some(mask), Some(nb)) => {
                    for row in mask.iter_selected() {
                        if nb.is_set(row) {
                            self.add_one(group_ids[row] as usize, vals[row])?;
                        }
                    }
                }
            }
            return Ok(());
        }

        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            if let Some(v) = read_i64_at(input, row) {
                self.add_one(gid as usize, v)?;
            }
        }
        Ok(())
    }

    fn merge_batch(
        &mut self,
        states: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let sums = states[0];
        let has_vals = states[1];
        let overflows = (self.mode == SparkAggMode::Try).then(|| states[2]);

        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            let hv = read_bool_at(has_vals, row);
            let ov = overflows.is_some_and(|o| read_bool_at(o, row));
            if !hv && !ov {
                continue;
            }
            let g = gid as usize;
            let s = read_i64_at(sums, row).unwrap_or(0);
            if ov {
                self.has_val[g] = true;
                self.overflowed[g] = true;
                self.sums[g] = 0;
            } else {
                self.add_one(g, s)?;
            }
        }
        Ok(())
    }

    fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
        let mut out = vec![
            Vector::Flat(FlatVector::Int64 {
                values: AlignedBuffer::from_slice(&self.sums),
                nulls: None,
            }),
            bool_flat_vector(&self.has_val),
        ];
        if self.mode == SparkAggMode::Try {
            out.push(bool_flat_vector(&self.overflowed));
        }
        Ok(out)
    }

    fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = self.sums.len();
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            let is_null = !self.has_val[i] || (self.mode == SparkAggMode::Try && self.overflowed[i]);
            if is_null {
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            }
        }
        Ok(Vector::Flat(FlatVector::Int64 {
            values: AlignedBuffer::from_slice(&self.sums),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }

    fn memory_bytes(&self) -> usize {
        self.sums.capacity() * size_of::<i64>()
            + self.has_val.capacity()
            + self.overflowed.capacity()
    }
}

struct SparkSumF64Bound;

impl BoundAggregate for SparkSumF64Bound {
    fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(SparkSumF64Acc {
            sums: Vec::new(),
            has_val: Vec::new(),
        })
    }
}

struct SparkSumF64Acc {
    sums: Vec<f64>,
    has_val: Vec<bool>,
}

impl GroupsAccumulator for SparkSumF64Acc {
    fn resize(&mut self, total_groups: usize) {
        self.sums.resize(total_groups, 0.0);
        self.has_val.resize(total_groups, false);
    }

    fn update_batch(
        &mut self,
        args: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let input = args[0];
        if let Vector::Flat(FlatVector::Float64 { values, nulls }) = input {
            let vals = values.as_slice();
            match (active, nulls) {
                (None, None) => {
                    for (row, &gid) in group_ids.iter().enumerate() {
                        let g = gid as usize;
                        self.has_val[g] = true;
                        self.sums[g] += vals[row];
                    }
                }
                (Some(mask), None) => {
                    for row in mask.iter_selected() {
                        let g = group_ids[row] as usize;
                        self.has_val[g] = true;
                        self.sums[g] += vals[row];
                    }
                }
                (None, Some(nb)) => {
                    for (row, &gid) in group_ids.iter().enumerate() {
                        if nb.is_set(row) {
                            let g = gid as usize;
                            self.has_val[g] = true;
                            self.sums[g] += vals[row];
                        }
                    }
                }
                (Some(mask), Some(nb)) => {
                    for row in mask.iter_selected() {
                        if nb.is_set(row) {
                            let g = group_ids[row] as usize;
                            self.has_val[g] = true;
                            self.sums[g] += vals[row];
                        }
                    }
                }
            }
            return Ok(());
        }
        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            if let Some(v) = read_f64_at(input, row) {
                let g = gid as usize;
                self.has_val[g] = true;
                self.sums[g] += v;
            }
        }
        Ok(())
    }

    fn merge_batch(
        &mut self,
        states: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let sums = states[0];
        let has_vals = states[1];
        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            if !read_bool_at(has_vals, row) {
                continue;
            }
            let g = gid as usize;
            self.has_val[g] = true;
            self.sums[g] += read_f64_at(sums, row).unwrap_or(0.0);
        }
        Ok(())
    }

    fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
        Ok(vec![
            Vector::Flat(FlatVector::Float64 {
                values: AlignedBuffer::from_slice(&self.sums),
                nulls: None,
            }),
            bool_flat_vector(&self.has_val),
        ])
    }

    fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = self.sums.len();
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if !self.has_val[i] {
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            }
        }
        Ok(Vector::Flat(FlatVector::Float64 {
            values: AlignedBuffer::from_slice(&self.sums),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }

    fn memory_bytes(&self) -> usize {
        self.sums.capacity() * size_of::<f64>() + self.has_val.capacity()
    }
}

struct SparkSumDecimalBound {
    mode: SparkAggMode,
    in_scale: i8,
    out_precision: u8,
    out_scale: i8,
}

impl BoundAggregate for SparkSumDecimalBound {
    fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(SparkSumDecimalAcc {
            mode: self.mode,
            in_scale: self.in_scale,
            out_precision: self.out_precision,
            out_scale: self.out_scale,
            limit: MAX_DECIMAL_U128[self.out_precision as usize],
            sums: Vec::new(),
            has_val: Vec::new(),
            overflowed: Vec::new(),
        })
    }
}

struct SparkSumDecimalAcc {
    mode: SparkAggMode,
    in_scale: i8,
    out_precision: u8,
    out_scale: i8,
    limit: u128,
    sums: Vec<i128>,
    has_val: Vec<bool>,
    overflowed: Vec<bool>,
}

impl SparkSumDecimalAcc {
    #[inline(always)]
    fn add_one(&mut self, g: usize, v: i128) {
        self.has_val[g] = true;
        if !self.overflowed[g] {
            match self.sums[g].checked_add(v) {
                Some(next) if next.unsigned_abs() <= self.limit => self.sums[g] = next,
                _ => {
                    self.overflowed[g] = true;
                    self.sums[g] = 0;
                }
            }
        }
    }
}

impl GroupsAccumulator for SparkSumDecimalAcc {
    fn resize(&mut self, total_groups: usize) {
        self.sums.resize(total_groups, 0);
        self.has_val.resize(total_groups, false);
        self.overflowed.resize(total_groups, false);
    }

    fn update_batch(
        &mut self,
        args: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let input = args[0];
        match input {
            Vector::Flat(FlatVector::Decimal128 { values, nulls, .. }) => {
                let vals = values.as_slice();
                match (active, nulls) {
                    (None, None) => {
                        for (row, &gid) in group_ids.iter().enumerate() {
                            self.add_one(gid as usize, vals[row]);
                        }
                    }
                    (Some(mask), None) => {
                        for row in mask.iter_selected() {
                            self.add_one(group_ids[row] as usize, vals[row]);
                        }
                    }
                    (None, Some(nb)) => {
                        for (row, &gid) in group_ids.iter().enumerate() {
                            if nb.is_set(row) {
                                self.add_one(gid as usize, vals[row]);
                            }
                        }
                    }
                    (Some(mask), Some(nb)) => {
                        for row in mask.iter_selected() {
                            if nb.is_set(row) {
                                self.add_one(group_ids[row] as usize, vals[row]);
                            }
                        }
                    }
                }
                return Ok(());
            }
            Vector::Flat(FlatVector::Int64 { values, nulls }) => {
                let vals = values.as_slice();
                match (active, nulls) {
                    (None, None) => {
                        for (row, &gid) in group_ids.iter().enumerate() {
                            self.add_one(gid as usize, i128::from(vals[row]));
                        }
                    }
                    (Some(mask), None) => {
                        for row in mask.iter_selected() {
                            self.add_one(group_ids[row] as usize, i128::from(vals[row]));
                        }
                    }
                    (None, Some(nb)) => {
                        for (row, &gid) in group_ids.iter().enumerate() {
                            if nb.is_set(row) {
                                self.add_one(gid as usize, i128::from(vals[row]));
                            }
                        }
                    }
                    (Some(mask), Some(nb)) => {
                        for row in mask.iter_selected() {
                            if nb.is_set(row) {
                                self.add_one(group_ids[row] as usize, i128::from(vals[row]));
                            }
                        }
                    }
                }
                return Ok(());
            }
            _ => {}
        }

        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            if let Some(v) = read_decimal_at(input, row) {
                self.add_one(gid as usize, v);
            }
        }
        Ok(())
    }

    fn merge_batch(
        &mut self,
        states: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let sums = states[0];
        let has_vals = states[1];
        let overflows = states[2];

        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            let hv = read_bool_at(has_vals, row);
            let ov = read_bool_at(overflows, row);
            if !hv && !ov {
                continue;
            }
            let g = gid as usize;
            self.has_val[g] = true;
            if ov || self.overflowed[g] {
                self.overflowed[g] = true;
                self.sums[g] = 0;
            } else if let Some(s) = read_decimal_at(sums, row) {
                self.add_one(g, s);
            }
        }
        Ok(())
    }

    fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
        // emit_state NEVER raises; overflowed groups carry sum=0 and overflowed=true.
        Ok(vec![
            Vector::Flat(FlatVector::Decimal128 {
                values: AlignedBuffer::from_slice(&self.sums),
                precision: 38,
                scale: self.in_scale,
                nulls: None,
            }),
            bool_flat_vector(&self.has_val),
            bool_flat_vector(&self.overflowed),
        ])
    }

    fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = self.sums.len();
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if self.overflowed[i] {
                if self.mode == SparkAggMode::Ansi {
                    return Err(spark_agg_overflow_error("try_sum").into());
                }
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            } else if !self.has_val[i] {
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            }
        }
        Ok(Vector::Flat(FlatVector::Decimal128 {
            values: AlignedBuffer::from_slice(&self.sums),
            precision: self.out_precision,
            scale: self.out_scale,
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }

    fn memory_bytes(&self) -> usize {
        self.sums.capacity() * size_of::<i128>()
            + self.has_val.capacity()
            + self.overflowed.capacity()
    }
}

// ---------------------------------------------------------------------------
// spark.avg@1 AggregateUdf
// ---------------------------------------------------------------------------

struct SparkAvgUdf;

impl AggregateUdf for SparkAvgUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "avg", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.avg expects 1 argument, got {}",
                req.argument_types.len()
            ))
            .into());
        };
        let target = match arg {
            DataType::Int8 | DataType::Int16 | DataType::Int32 => DataType::Int32,
            DataType::Int64 => DataType::Int64,
            DataType::Float32 | DataType::Float64 | DataType::Null => DataType::Float64,
            DataType::Decimal(p, s) => DataType::Decimal(*p, *s),
            other => {
                return Err(UdfValueError::InvalidCast(format!(
                    "spark.avg does not support input type {other}"
                ))
                .into());
            }
        };
        Ok(ResolvedSignature {
            argument_types: vec![target],
        })
    }

    fn bind(&self, args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        let (out_precision, out_scale) = match args.first().map(|a| &a.data_type) {
            Some(DataType::Decimal(p, s)) => (
                Some((*p).saturating_add(4).min(38)),
                Some((*s).saturating_add(4).min(38)),
            ),
            _ => (None, None),
        };
        SparkAggPayload {
            mode: SparkAggMode::Ansi,
            out_precision,
            out_scale,
        }
        .encode()
        .map_err(|e| UdfFatalError::InvalidPayload(e).into())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(AggregateFacts, Arc<dyn BoundAggregate>), UdfError> {
        let spec = SparkAggPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let [arg] = arg_types else {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.avg expects 1 argument type, got {}",
                arg_types.len()
            ))
            .into());
        };

        match arg {
            DataType::Int32 | DataType::Int64 | DataType::Float64 => {
                let facts = AggregateFacts {
                    return_type: DataType::Float64,
                    nullable: true,
                    state_fields: vec![
                        StateField {
                            name: "sum".into(),
                            data_type: DataType::Float64,
                            nullable: false,
                        },
                        StateField {
                            name: "count".into(),
                            data_type: DataType::Int64,
                            nullable: false,
                        },
                    ],
                    bytes_per_group: 16,
                };
                Ok((facts, Arc::new(SparkAvgFloatBound)))
            }
            DataType::Decimal(p, s) => {
                let out_p = (*p).saturating_add(4).min(38);
                let out_s = (*s).saturating_add(4).min(38);
                if let Some(req_p) = spec.out_precision
                    && req_p != out_p
                {
                    return Err(UdfFatalError::InvalidPayload(format!(
                        "spark.avg decimal out_precision {req_p} does not match expected {out_p}"
                    ))
                    .into());
                }
                if let Some(req_s) = spec.out_scale
                    && req_s != out_s
                {
                    return Err(UdfFatalError::InvalidPayload(format!(
                        "spark.avg decimal out_scale {req_s} does not match expected {out_s}"
                    ))
                    .into());
                }
                let sum_precision = (*p).saturating_add(10).min(38);
                let facts = AggregateFacts {
                    return_type: DataType::Decimal(out_p, out_s),
                    nullable: true,
                    state_fields: vec![
                        StateField {
                            name: "sum".into(),
                            data_type: DataType::Decimal(38, *s),
                            nullable: false,
                        },
                        StateField {
                            name: "count".into(),
                            data_type: DataType::Int64,
                            nullable: false,
                        },
                        StateField {
                            name: "overflowed".into(),
                            data_type: DataType::Boolean,
                            nullable: false,
                        },
                    ],
                    bytes_per_group: 32,
                };
                Ok((
                    facts,
                    Arc::new(SparkAvgDecimalBound {
                        mode: spec.mode,
                        in_scale: *s,
                        sum_precision,
                        out_precision: out_p,
                        out_scale: out_s,
                    }),
                ))
            }
            other => Err(UdfFatalError::InvalidPayload(format!(
                "spark.avg unsupported argument type {other}"
            ))
            .into()),
        }
    }
}

struct SparkAvgFloatBound;

impl BoundAggregate for SparkAvgFloatBound {
    fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(SparkAvgFloatAcc {
            sums: Vec::new(),
            counts: Vec::new(),
        })
    }
}

struct SparkAvgFloatAcc {
    sums: Vec<f64>,
    counts: Vec<i64>,
}

impl GroupsAccumulator for SparkAvgFloatAcc {
    fn resize(&mut self, total_groups: usize) {
        self.sums.resize(total_groups, 0.0);
        self.counts.resize(total_groups, 0);
    }

    fn update_batch(
        &mut self,
        args: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let input = args[0];
        if let Vector::Flat(FlatVector::Float64 { values, nulls }) = input {
            let vals = values.as_slice();
            match (active, nulls) {
                (None, None) => {
                    for (row, &gid) in group_ids.iter().enumerate() {
                        let g = gid as usize;
                        self.sums[g] += vals[row];
                        self.counts[g] += 1;
                    }
                }
                (Some(mask), None) => {
                    for row in mask.iter_selected() {
                        let g = group_ids[row] as usize;
                        self.sums[g] += vals[row];
                        self.counts[g] += 1;
                    }
                }
                (None, Some(nb)) => {
                    for (row, &gid) in group_ids.iter().enumerate() {
                        if nb.is_set(row) {
                            let g = gid as usize;
                            self.sums[g] += vals[row];
                            self.counts[g] += 1;
                        }
                    }
                }
                (Some(mask), Some(nb)) => {
                    for row in mask.iter_selected() {
                        if nb.is_set(row) {
                            let g = group_ids[row] as usize;
                            self.sums[g] += vals[row];
                            self.counts[g] += 1;
                        }
                    }
                }
            }
            return Ok(());
        }

        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            if let Some(v) = read_f64_at(input, row) {
                let g = gid as usize;
                self.sums[g] += v;
                self.counts[g] += 1;
            }
        }
        Ok(())
    }

    fn merge_batch(
        &mut self,
        states: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let sums = states[0];
        let counts = states[1];
        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            let c = read_i64_at(counts, row).unwrap_or(0);
            if c == 0 {
                continue;
            }
            let g = gid as usize;
            self.sums[g] += read_f64_at(sums, row).unwrap_or(0.0);
            self.counts[g] += c;
        }
        Ok(())
    }

    fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
        Ok(vec![
            Vector::Flat(FlatVector::Float64 {
                values: AlignedBuffer::from_slice(&self.sums),
                nulls: None,
            }),
            Vector::Flat(FlatVector::Int64 {
                values: AlignedBuffer::from_slice(&self.counts),
                nulls: None,
            }),
        ])
    }

    fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = self.sums.len();
        let mut out = Vec::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if self.counts[i] == 0 {
                out.push(0.0);
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            } else {
                out.push(self.sums[i] / self.counts[i] as f64);
            }
        }
        Ok(Vector::Flat(FlatVector::Float64 {
            values: AlignedBuffer::from_slice(&out),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }

    fn memory_bytes(&self) -> usize {
        self.sums.capacity() * size_of::<f64>() + self.counts.capacity() * size_of::<i64>()
    }
}

struct SparkAvgDecimalBound {
    mode: SparkAggMode,
    in_scale: i8,
    sum_precision: u8,
    out_precision: u8,
    out_scale: i8,
}

impl BoundAggregate for SparkAvgDecimalBound {
    fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(SparkAvgDecimalAcc {
            mode: self.mode,
            in_scale: self.in_scale,
            out_precision: self.out_precision,
            out_scale: self.out_scale,
            sum_limit: MAX_DECIMAL_U128[self.sum_precision as usize],
            sums: Vec::new(),
            counts: Vec::new(),
            overflowed: Vec::new(),
        })
    }
}

struct SparkAvgDecimalAcc {
    mode: SparkAggMode,
    in_scale: i8,
    out_precision: u8,
    out_scale: i8,
    sum_limit: u128,
    sums: Vec<i128>,
    counts: Vec<i64>,
    overflowed: Vec<bool>,
}

impl SparkAvgDecimalAcc {
    #[inline(always)]
    fn add_one(&mut self, g: usize, v: i128) {
        if let Some(c) = self.counts[g].checked_add(1) {
            self.counts[g] = c;
        } else {
            self.overflowed[g] = true;
            self.sums[g] = 0;
            return;
        }
        if !self.overflowed[g] {
            match self.sums[g].checked_add(v) {
                Some(next) if next.unsigned_abs() <= self.sum_limit => self.sums[g] = next,
                _ => {
                    self.overflowed[g] = true;
                    self.sums[g] = 0;
                }
            }
        }
    }
}

impl GroupsAccumulator for SparkAvgDecimalAcc {
    fn resize(&mut self, total_groups: usize) {
        self.sums.resize(total_groups, 0);
        self.counts.resize(total_groups, 0);
        self.overflowed.resize(total_groups, false);
    }

    fn update_batch(
        &mut self,
        args: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let input = args[0];
        match input {
            Vector::Flat(FlatVector::Decimal128 { values, nulls, .. }) => {
                let vals = values.as_slice();
                match (active, nulls) {
                    (None, None) => {
                        for (row, &gid) in group_ids.iter().enumerate() {
                            self.add_one(gid as usize, vals[row]);
                        }
                    }
                    (Some(mask), None) => {
                        for row in mask.iter_selected() {
                            self.add_one(group_ids[row] as usize, vals[row]);
                        }
                    }
                    (None, Some(nb)) => {
                        for (row, &gid) in group_ids.iter().enumerate() {
                            if nb.is_set(row) {
                                self.add_one(gid as usize, vals[row]);
                            }
                        }
                    }
                    (Some(mask), Some(nb)) => {
                        for row in mask.iter_selected() {
                            if nb.is_set(row) {
                                self.add_one(group_ids[row] as usize, vals[row]);
                            }
                        }
                    }
                }
                return Ok(());
            }
            Vector::Flat(FlatVector::Int64 { values, nulls }) => {
                let vals = values.as_slice();
                match (active, nulls) {
                    (None, None) => {
                        for (row, &gid) in group_ids.iter().enumerate() {
                            self.add_one(gid as usize, i128::from(vals[row]));
                        }
                    }
                    (Some(mask), None) => {
                        for row in mask.iter_selected() {
                            self.add_one(group_ids[row] as usize, i128::from(vals[row]));
                        }
                    }
                    (None, Some(nb)) => {
                        for (row, &gid) in group_ids.iter().enumerate() {
                            if nb.is_set(row) {
                                self.add_one(gid as usize, i128::from(vals[row]));
                            }
                        }
                    }
                    (Some(mask), Some(nb)) => {
                        for row in mask.iter_selected() {
                            if nb.is_set(row) {
                                self.add_one(group_ids[row] as usize, i128::from(vals[row]));
                            }
                        }
                    }
                }
                return Ok(());
            }
            _ => {}
        }

        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            if let Some(v) = read_decimal_at(input, row) {
                self.add_one(gid as usize, v);
            }
        }
        Ok(())
    }

    fn merge_batch(
        &mut self,
        states: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let sums = states[0];
        let counts = states[1];
        let overflows = states[2];

        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            let c = read_i64_at(counts, row).unwrap_or(0);
            let ov = read_bool_at(overflows, row);
            if c == 0 && !ov {
                continue;
            }
            let g = gid as usize;
            if let Some(next_c) = self.counts[g].checked_add(c) {
                self.counts[g] = next_c;
            } else {
                self.overflowed[g] = true;
                self.sums[g] = 0;
                continue;
            }
            if ov || self.overflowed[g] {
                self.overflowed[g] = true;
                self.sums[g] = 0;
            } else if let Some(s) = read_decimal_at(sums, row) {
                match self.sums[g].checked_add(s) {
                    Some(next) if next.unsigned_abs() <= self.sum_limit => self.sums[g] = next,
                    _ => {
                        self.overflowed[g] = true;
                        self.sums[g] = 0;
                    }
                }
            }
        }
        Ok(())
    }

    fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
        // emit_state NEVER raises; overflowed groups carry sum=0 and overflowed=true.
        Ok(vec![
            Vector::Flat(FlatVector::Decimal128 {
                values: AlignedBuffer::from_slice(&self.sums),
                precision: 38,
                scale: self.in_scale,
                nulls: None,
            }),
            Vector::Flat(FlatVector::Int64 {
                values: AlignedBuffer::from_slice(&self.counts),
                nulls: None,
            }),
            bool_flat_vector(&self.overflowed),
        ])
    }

    fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = self.sums.len();
        let scale_diff = (self.out_scale - self.in_scale) as u32;
        let mut out = Vec::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;

        for i in 0..n {
            if self.overflowed[i] {
                if self.mode == SparkAggMode::Ansi {
                    return Err(spark_agg_overflow_error("try_avg").into());
                }
                out.push(0);
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
                continue;
            }
            let c = self.counts[i];
            if c == 0 {
                out.push(0);
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
                continue;
            }
            match decimal_avg_div(self.sums[i], c, scale_diff, self.out_precision) {
                Some(v) => out.push(v),
                None => {
                    if self.mode == SparkAggMode::Ansi {
                        let neg = self.sums[i] < 0;
                        let q = U512::div_round_half_up(
                            U512::from_u128(self.sums[i].unsigned_abs()).mul_pow10(scale_diff),
                            U512::from_u128(c as u128),
                        );
                        let quotient_str = q.to_decimal_string(neg, self.out_scale);
                        return Err(ArithKind::decimal_overflow_error(
                            quotient_str,
                            self.out_precision,
                            self.out_scale,
                        )
                        .into());
                    }
                    out.push(0);
                    nulls
                        .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                        .unset(i);
                }
            }
        }
        Ok(Vector::Flat(FlatVector::Decimal128 {
            values: AlignedBuffer::from_slice(&out),
            precision: self.out_precision,
            scale: self.out_scale,
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }

    fn memory_bytes(&self) -> usize {
        self.sums.capacity() * size_of::<i128>()
            + self.counts.capacity() * size_of::<i64>()
            + self.overflowed.capacity()
    }
}

// ---------------------------------------------------------------------------
// spark.first@1 and spark.last@1 (ANY type including Variant, respect/ignore nulls)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparkFirstLastPayload {
    pub ignore_nulls: bool,
}

impl SparkFirstLastPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize first/last payload: {e}"))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.is_empty() {
            return Err("spark.first/last requires non-empty SparkFirstLastPayload".into());
        }
        serde_json::from_slice(bytes).map_err(|e| format!("invalid first/last payload: {e}"))
    }
}

struct SparkFirstUdf;
struct SparkLastUdf;

fn restore_first_last(
    is_last: bool,
    arg_types: &[DataType],
    payload: &[u8],
) -> Result<(AggregateFacts, Arc<dyn BoundAggregate>), UdfError> {
    let spec = SparkFirstLastPayload::decode(payload)
        .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
    let [arg] = arg_types else {
        return Err(UdfFatalError::InvalidPayload(format!(
            "spark.first/last expects 1 argument, got {}",
            arg_types.len()
        ))
        .into());
    };
    let state_ty = if *arg == DataType::Null {
        DataType::Int32
    } else {
        arg.clone()
    };
    let facts = AggregateFacts {
        return_type: state_ty.clone(),
        nullable: true,
        state_fields: vec![
            StateField {
                name: "val".into(),
                data_type: state_ty.clone(),
                nullable: true,
            },
            StateField {
                name: "value_set".into(),
                data_type: DataType::Boolean,
                nullable: false,
            },
        ],
        bytes_per_group: 48,
    };
    Ok((
        facts,
        Arc::new(SparkFirstLastBound {
            data_type: state_ty,
            is_last,
            ignore_nulls: spec.ignore_nulls,
        }),
    ))
}

impl AggregateUdf for SparkFirstUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "first", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.first expects 1 argument, got {}",
                req.argument_types.len()
            ))
            .into());
        };
        let target = if *arg == DataType::Null {
            DataType::Int32
        } else {
            arg.clone()
        };
        Ok(ResolvedSignature { argument_types: vec![target] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Err(UdfError::Fatal(UdfFatalError::InvalidPayload(
            "spark.first requires explicit SparkFirstLastPayload".into(),
        )))
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(AggregateFacts, Arc<dyn BoundAggregate>), UdfError> {
        restore_first_last(false, arg_types, payload)
    }
}

impl AggregateUdf for SparkLastUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "last", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.last expects 1 argument, got {}",
                req.argument_types.len()
            ))
            .into());
        };
        let target = if *arg == DataType::Null {
            DataType::Int32
        } else {
            arg.clone()
        };
        Ok(ResolvedSignature { argument_types: vec![target] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Err(UdfError::Fatal(UdfFatalError::InvalidPayload(
            "spark.last requires explicit SparkFirstLastPayload".into(),
        )))
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(AggregateFacts, Arc<dyn BoundAggregate>), UdfError> {
        restore_first_last(true, arg_types, payload)
    }
}

struct SparkFirstLastBound {
    data_type: DataType,
    is_last: bool,
    ignore_nulls: bool,
}

impl BoundAggregate for SparkFirstLastBound {
    fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(SparkFirstLastAcc {
            data_type: self.data_type.clone(),
            is_last: self.is_last,
            ignore_nulls: self.ignore_nulls,
            values: Vec::new(),
            value_set: Vec::new(),
        })
    }
}

struct SparkFirstLastAcc {
    data_type: DataType,
    is_last: bool,
    ignore_nulls: bool,
    values: Vec<ScalarValue>,
    value_set: Vec<bool>,
}

impl GroupsAccumulator for SparkFirstLastAcc {
    fn resize(&mut self, total_groups: usize) {
        if total_groups > self.values.len() {
            let null = ScalarValue::Null(self.data_type.clone());
            self.values.resize(total_groups, null);
            self.value_set.resize(total_groups, false);
        }
    }

    fn update_batch(
        &mut self,
        args: &[&Vector],
        group_indices: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let [vec] = args else {
            return Err(UdfFatalError::ContractViolation(format!(
                "spark.first/last expected 1 input column, got {}",
                args.len()
            ))
            .into());
        };
        let mut step = |row: usize, g: usize| {
            if !self.is_last && self.value_set[g] {
                return;
            }
            if self.ignore_nulls && vec.is_null(row) {
                return;
            }
            self.values[g] = vec.get_scalar(row);
            self.value_set[g] = true;
        };
        match active {
            None => {
                for (row, &gid) in group_indices.iter().enumerate() {
                    step(row, gid as usize);
                }
            }
            Some(mask) => {
                for row in mask.iter_selected() {
                    step(row, group_indices[row] as usize);
                }
            }
        }
        Ok(())
    }

    fn merge_batch(
        &mut self,
        states: &[&Vector],
        group_indices: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let [val_vec, set_vec] = states else {
            return Err(UdfFatalError::ContractViolation(format!(
                "spark.first/last expected 2 state columns, got {}",
                states.len()
            ))
            .into());
        };
        let mut step = |row: usize, g: usize| {
            let other_set = read_bool_at(set_vec, row);
            if !other_set {
                return;
            }
            if !self.is_last && self.value_set[g] {
                return;
            }
            self.values[g] = val_vec.get_scalar(row);
            self.value_set[g] = true;
        };
        match active {
            None => {
                for (row, &gid) in group_indices.iter().enumerate() {
                    step(row, gid as usize);
                }
            }
            Some(mask) => {
                for row in mask.iter_selected() {
                    step(row, group_indices[row] as usize);
                }
            }
        }
        Ok(())
    }

    fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
        let val_vec = Vector::from_scalars(&self.data_type, &self.values)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        Ok(vec![val_vec, bool_flat_vector(&self.value_set)])
    }

    fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        Vector::from_scalars(&self.data_type, &self.values)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()).into())
    }

    fn memory_bytes(&self) -> usize {
        self.values.capacity() * size_of::<ScalarValue>() + self.value_set.capacity()
    }
}
