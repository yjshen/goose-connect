//! E1 prototype: Spark-exact scalars through GooseDB's local scalar extension point.
//! Built only with `--features e1` against a locally patched GooseDB.
use std::sync::Arc;

use goose_dataframe::ScalarValue::{Float64, Null};
use goose_dataframe::{
    BoundUdf, DataType, Database, ScalarUdf, SelectivityVector, UdfArg, UdfError, UdfState, Vector, Volatility,
};

pub fn register(db: &Database) -> Result<(), String> {
    for udf in [Arc::new(Ln) as Arc<dyn ScalarUdf>] {
        db.register_scalar_udf(udf).map_err(|e| format!("{e:?}"))?;
    }
    Ok(())
}

fn active(a: Option<&SelectivityVector>, row: usize) -> bool {
    a.is_none_or(|a| a.is_selected(row))
}

pub use crate::spark_kernels::fdlibm_log;

/// spark_ln(x): java.lang.StrictMath.log.
struct Ln;

impl ScalarUdf for Ln {
    fn name(&self) -> &str {
        "spark_ln"
    }
    fn arity(&self) -> (usize, Option<usize>) {
        (1, Some(1))
    }
    fn volatility(&self) -> Volatility {
        Volatility::Immutable
    }
    fn bind(&self, args: &[UdfArg]) -> Result<Arc<dyn BoundUdf>, UdfError> {
        if args[0].data_type != DataType::Float64 {
            return Err(UdfError::TypeMismatch("spark_ln takes DOUBLE".into()));
        }
        Ok(Arc::new(Ln))
    }
}

impl BoundUdf for Ln {
    fn return_type(&self) -> DataType {
        DataType::Float64
    }
    fn never_fails(&self) -> bool {
        true
    }
    fn partition_state(&self, _: usize) -> Box<dyn UdfState> {
        Box::new(Ln)
    }
}

impl UdfState for Ln {
    fn invoke(&mut self, args: &[&Vector], a: Option<&SelectivityVector>, rows: usize) -> Result<Vector, UdfError> {
        let out: Vec<_> = (0..rows)
            .map(|r| match active(a, r).then(|| args[0].get_scalar(r)) {
                Some(Float64(x)) => Float64(fdlibm_log(x)),
                _ => Null(DataType::Float64),
            })
            .collect();
        Vector::from_scalars(&DataType::Float64, &out).map_err(|e| UdfError::TypeMismatch(format!("{e:?}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_log_matches_spark() {
        assert_eq!(fdlibm_log(3.0), 1.0986122886681096);
        assert_eq!(fdlibm_log(1.23), 0.2070141693843261);
    }
}
