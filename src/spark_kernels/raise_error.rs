//! `spark.raise_error@1` structured Spark exception scalar kernel.

use std::sync::Arc;

use goose_common::{ErrorCode, UserErrorDetail};
use goose_function::{
    BoundUdf, DriverContext, EvalContext, FunctionError, FunctionId, NullHandling, ResolveRequest,
    ResolvedSignature, ScalarBatch, ScalarUdf, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{ExternalScalarRef, Fallibility, Volatility};
use goose_plan::PlanType;
use goose_types::DataType;
use goose_value::ScalarValue;
use goose_vector::Vector;
use serde::{Deserialize, Serialize};

use crate::errors::{SparkExceptionKind, substitute_template};

use super::{KERNEL_VERSION, SPARK_NAMESPACE};

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(RaiseErrorUdf))?;
    Ok(())
}

/// Serializable payload for `spark.raise_error@1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RaiseErrorPayload {
    pub error_class: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sqlstate: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exception_kind: Option<String>,
    pub message: String,
    #[serde(default)]
    pub parameters: Vec<(String, String)>,
    /// Positional parameter names populated from runtime arguments on active row 0.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dynamic_param_names: Vec<String>,
    /// Return type requested by the enclosing expression (for example inside `CASE`).
    /// Defaults to `PlanType::Int64` when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_type: Option<PlanType>,
}

impl RaiseErrorPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        let bytes =
            serde_json::to_vec(self).map_err(|e| format!("serialize raise_error payload: {e}"))?;
        if bytes.len() > ExternalScalarRef::MAX_PAYLOAD_BYTES {
            return Err(format!(
                "raise_error payload size {} exceeds maximum {}",
                bytes.len(),
                ExternalScalarRef::MAX_PAYLOAD_BYTES
            ));
        }
        Ok(bytes)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid raise_error payload: {e}"))
    }
}


// ---------------------------------------------------------------------------
// spark.raise_error@1
// ---------------------------------------------------------------------------

struct RaiseErrorUdf;

impl ScalarUdf for RaiseErrorUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "raise_error", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() > 16 {
            return Err(UdfValueError::InvalidArgument(
                "spark.raise_error accepts at most 16 arguments".into(),
            )
            .into());
        }
        let argument_types: Vec<DataType> = req
            .argument_types
            .iter()
            .map(|ty| match ty {
                DataType::Null => DataType::Utf8,
                other => other.clone(),
            })
            .collect();
        if !ExternalScalarRef::valid_signature(&argument_types) {
            return Err(UdfValueError::InvalidCast(format!(
                "spark.raise_error unsupported argument types: {argument_types:?}"
            ))
            .into());
        }
        Ok(ResolvedSignature { argument_types })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        let default = RaiseErrorPayload {
            error_class: "USER_RAISED_EXCEPTION".into(),
            sqlstate: Some("P0001".into()),
            exception_kind: Some(SparkExceptionKind::Runtime.wire_name().into()),
            message: "<errorMessage>".into(),
            parameters: Vec::new(),
            dynamic_param_names: vec!["errorMessage".into()],
            return_type: Some(PlanType::Int64),
        };
        default
            .encode()
            .map_err(|e| UdfFatalError::InvalidPayload(e).into())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let spec = RaiseErrorPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        if spec.dynamic_param_names.len() > arg_types.len() {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.raise_error dynamic_param_names len {} exceeds argument count {}",
                spec.dynamic_param_names.len(),
                arg_types.len()
            ))
            .into());
        }
        let return_type = match &spec.return_type {
            Some(pt) => pt
                .to_ir()
                .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e.message)))?,
            None => DataType::Int64,
        };
        if !ExternalScalarRef::primitive(&return_type) {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.raise_error return type {return_type} is not a primitive type"
            ))
            .into());
        }
        let static_detail = UserErrorDetail {
            error_class: spec.error_class.clone(),
            sqlstate: spec.sqlstate.clone(),
            exception_kind: spec.exception_kind.clone(),
            parameters: spec.parameters.clone(),
        };
        static_detail
            .validate()
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e.into())))?;

        let facts = UdfFacts {
            return_type: return_type.clone(),
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Fallible,
            nullable: true,
            null_handling: NullHandling::CalledOnNullInput,
        };
        Ok((facts, Arc::new(RaiseErrorBound { spec, return_type })))
    }
}

struct RaiseErrorBound {
    spec: RaiseErrorPayload,
    return_type: DataType,
}

impl BoundUdf for RaiseErrorBound {
    fn create_state(&self, _context: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(RaiseErrorState {
            spec: self.spec.clone(),
            return_type: self.return_type.clone(),
        }))
    }
}

struct RaiseErrorState {
    spec: RaiseErrorPayload,
    return_type: DataType,
}

/// Maximum byte budget per formatted runtime error parameter (well below
/// GooseDB's 4096-byte total `UserErrorDetail` parameter cap).
const MAX_RAISE_PARAM_BYTES: usize = 512;

fn truncate_utf8_param(value: &str, max_bytes: usize) -> String {
    if value.len() <= max_bytes {
        return value.to_owned();
    }
    let limit = max_bytes.saturating_sub(3);
    let cut = value.floor_char_boundary(limit);
    let mut out = String::with_capacity(cut + 3);
    out.push_str(&value[..cut]);
    out.push_str("...");
    out
}

fn quote_str_param(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

pub(super) fn decimal_str_param(v: i128, scale: i8) -> String {
    if scale <= 0 {
        return if v == 0 {
            "0".into()
        } else {
            format!("{v}{}", "0".repeat(scale.unsigned_abs() as usize))
        };
    }
    let neg = v < 0;
    let digits = v.unsigned_abs().to_string();
    let s = scale as usize;
    let digits = format!("{digits:0>width$}", width = s + 1);
    let (i, f) = digits.split_at(digits.len() - s);
    format!("{}{i}.{f}", if neg { "-" } else { "" })
}

/// Formats and safely bounds a Spark error parameter value (quoting `"expression"`
/// for `CAST_INVALID_INPUT` and truncating safely on UTF-8 char boundaries).
pub fn format_raise_param(name: &str, value: &str, is_null: bool) -> String {
    if is_null {
        return "NULL".into();
    }
    if name == "expression" {
        let mut raw = truncate_utf8_param(value, MAX_RAISE_PARAM_BYTES.saturating_sub(2));
        let mut quoted = quote_str_param(&raw);
        while quoted.len() > MAX_RAISE_PARAM_BYTES {
            let next_len = raw.len().saturating_sub(4).min(raw.len() / 2);
            let cut = raw.floor_char_boundary(next_len);
            raw.truncate(cut);
            raw.push_str("...");
            quoted = quote_str_param(&raw);
        }
        quoted
    } else {
        truncate_utf8_param(value, MAX_RAISE_PARAM_BYTES)
    }
}

fn scalar_to_param_string(val: &ScalarValue) -> String {
    match val {
        ScalarValue::Null(_) => "NULL".into(),
        ScalarValue::Utf8(s) => s.clone(),
        ScalarValue::Boolean(b) => b.to_string(),
        ScalarValue::Int8(v) => v.to_string(),
        ScalarValue::Int16(v) => v.to_string(),
        ScalarValue::Int32(v) => v.to_string(),
        ScalarValue::Int64(v) => v.to_string(),
        ScalarValue::UInt8(v) => v.to_string(),
        ScalarValue::UInt16(v) => v.to_string(),
        ScalarValue::UInt32(v) => v.to_string(),
        ScalarValue::UInt64(v) => v.to_string(),
        ScalarValue::Float32(v) => v.to_string(),
        ScalarValue::Float64(v) => v.to_string(),
        ScalarValue::Decimal128(v, _, s) => decimal_str_param(*v, *s),
        other => other.to_string(),
    }
}

impl UdfState for RaiseErrorState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _context: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        if batch.is_empty() {
            return Ok(Vector::new_null(self.return_type.clone(), 0));
        }
        let mut parameters = self.spec.parameters.clone();
        for (idx, name) in self.spec.dynamic_param_names.iter().enumerate() {
            let val = batch.args()[idx].get_scalar(0);
            let is_null = matches!(val, ScalarValue::Null(_));
            let raw = scalar_to_param_string(&val);
            let rendered = format_raise_param(name, &raw, is_null);
            if let Some((_, existing)) = parameters.iter_mut().find(|(k, _)| k == name) {
                *existing = rendered;
            } else {
                parameters.push((name.clone(), rendered));
            }
        }
        // Enforce GooseDB's 4096-byte total parameter cap defensively on UTF-8 char boundaries.
        while parameters.iter().map(|(k, v)| k.len() + v.len()).sum::<usize>() > 4096 {
            let Some((_, longest)) = parameters
                .iter_mut()
                .max_by_key(|(_, v)| v.len())
                .filter(|(_, v)| v.len() > 3)
            else {
                break;
            };
            let target = longest.len() / 2;
            *longest = truncate_utf8_param(longest, target.max(3));
        }
        let rendered_msg = if self.spec.dynamic_param_names.is_empty() {
            self.spec.message.clone()
        } else {
            substitute_template(&self.spec.message, &parameters)
        };
        let detail = UserErrorDetail {
            error_class: self.spec.error_class.clone(),
            sqlstate: self.spec.sqlstate.clone(),
            exception_kind: self.spec.exception_kind.clone(),
            parameters,
        };
        if let Err(err) = detail.validate() {
            return Err(UdfFatalError::ContractViolation(err.into()).into());
        }
        let full_message = if rendered_msg.starts_with('[') {
            rendered_msg
        } else {
            format!("[{}] {rendered_msg}", detail.error_class)
        };
        Err(UdfValueError::Structured {
            code: ErrorCode::UserError,
            message: full_message,
            detail,
        }
        .into())
    }
}

