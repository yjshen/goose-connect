//! GooseDB node binary (`serve`, `worker`, `flock`, `sql`, etc.) with Spark scalar
//! and aggregate UDF kernels pre-registered in the startup `UdfRegistry`.

fn main() -> std::process::ExitCode {
    goose_cli::run_cli_with_udf_registry(goose_connect::spark_kernels::spark_udf_registry())
}
