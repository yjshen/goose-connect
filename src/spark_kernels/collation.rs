//! Spark 4.3.0 collation sort keys: `spark.collation_key@1`.
//!
//! `CollationFactory.getCollationKey` maps a string to a key whose bytes compare, order and
//! hash like the string does under its collation. Only `UTF8_BINARY_RTRIM` is implemented:
//! its key is `UTF8String.trimRight()`, which drops trailing ASCII spaces (0x20) and nothing
//! else. Tabs, newlines and Unicode whitespace stay, as do leading spaces.

use std::sync::Arc;

use goose_function::{
    BoundUdf, DriverContext, EvalContext, FunctionError, FunctionId, NullHandling, ResolveRequest,
    ResolvedSignature, ScalarBatch, ScalarUdf, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{Fallibility, Volatility};
use goose_types::DataType;
use goose_vector::{FlatVector, StringViewBuilder, Vector};
use serde::{Deserialize, Serialize};

use super::{KERNEL_VERSION, SPARK_NAMESPACE};

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkCollationKeyUdf))
}

/// The collations `spark.collation_key@1` has a key for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KeyCollation {
    #[serde(rename = "UTF8_BINARY_RTRIM")]
    Utf8BinaryRtrim,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CollationKeyPayload {
    pub collation: KeyCollation,
}

impl CollationKeyPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize collation_key payload: {e}"))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        // Serde also reads a struct from a positional array such as `["UTF8_BINARY_RTRIM"]`,
        // and a unit variant from a map such as `{"UTF8_BINARY_RTRIM":null}`.
        let value: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| format!("invalid collation_key payload: {e}"))?;
        if !value.as_object().is_some_and(|o| o.get("collation").is_some_and(serde_json::Value::is_string)) {
            return Err("invalid collation_key payload: expected an object with a string collation".into());
        }
        serde_json::from_value(value).map_err(|e| format!("invalid collation_key payload: {e}"))
    }
}

/// The `UTF8_BINARY_RTRIM` key of `s`: `UTF8String.trimRight()`.
pub fn rtrim_space(s: &str) -> &str {
    s.trim_end_matches(' ')
}

struct SparkCollationKeyUdf;

impl ScalarUdf for SparkCollationKeyUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "collation_key", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("spark.collation_key expects 1 argument".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Utf8] })
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let CollationKeyPayload { collation: KeyCollation::Utf8BinaryRtrim } =
            CollationKeyPayload::decode(payload).map_err(UdfFatalError::InvalidPayload)?;
        if arg_types != [DataType::Utf8] {
            return Err(UdfFatalError::ContractViolation("spark.collation_key expects Utf8".into()).into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCollationKeyBound),
        ))
    }
}

struct SparkCollationKeyBound;

impl BoundUdf for SparkCollationKeyBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCollationKeyState))
    }
}

struct SparkCollationKeyState;

impl UdfState for SparkCollationKeyState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls, .. }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("spark.collation_key expected flat Utf8".into()).into());
        };
        let mut out = StringViewBuilder::with_capacity(n);
        for i in 0..n {
            if nulls.as_ref().is_some_and(|b| !b.is_set(i)) {
                out.append_null();
                continue;
            }
            out.try_append_str(rtrim_space(views[i].as_str(buffers)))
                .map_err(|e| UdfFatalError::ResourceExhausted(format!("{e:?}")))?;
        }
        Ok(Vector::Flat(out.finish()))
    }
}
