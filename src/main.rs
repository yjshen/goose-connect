mod analyze;
mod backend;
#[cfg(feature = "e1")]
mod e1;
#[cfg(test)]
mod engine_tests;
mod errors;
mod files;
mod from_proto;
mod from_sql;
mod ir;
mod logging;
mod logical;
mod lower_plan;
#[cfg(test)]
mod plan_backend;
mod read;
mod reject;
#[path = "functions/mod.rs"]
mod scalar;
mod sources;
mod types;
mod variant_arrow;

use goose_connect::spark_kernels;

#[allow(clippy::all)]
pub mod pb {
    tonic::include_proto!("spark.connect");
}

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader};
use arrow_array::{Array, ArrayRef, RecordBatch, cast::AsArray};
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType as ArrowType, Field, Schema, SchemaRef};
use backend::{CoordinatorClient, CoordinatorConfig, GooseBackend};
use goose_dataframe::{Database, DatabaseOptions, SessionOptions};
use pb::spark_connect_service_server::{SparkConnectService, SparkConnectServiceServer};
use pb::{analyze_plan_request as areq, analyze_plan_response as aresp, data_type as dt};
use reject::unsupported;
use tonic::{Request, Response, Status, Streaming};

const SPARK_VERSION: &str = "4.3.0";

type ResponseStream =
    Pin<Box<dyn tokio_stream::Stream<Item = Result<pb::ExecutePlanResponse, Status>> + Send>>;

#[derive(Clone, Debug)]
pub(crate) enum TempView {
    DataFrame {
        plan: Arc<ir::Plan>,
        conf: Arc<HashMap<String, String>>,
        node_count: usize,
        payload_bytes: usize,
    },
    Sql {
        plan: Arc<ir::Plan>,
        schema: Arc<[ir::Field]>,
        conf: Arc<HashMap<String, String>>,
        node_count: usize,
        payload_bytes: usize,
    },
}

struct Sess {
    goose: Option<goose_dataframe::Session>,
    conf: Mutex<HashMap<String, String>>,
    views: Mutex<HashMap<String, TempView>>,
    server_id: String,
}

struct Server {
    backend: GooseBackend,
    sessions: Mutex<HashMap<String, Arc<Sess>>>,
    ids: AtomicU64,
}

/// Spark confs that read another conf while unset (`fallbackConf` in SQLConf).
const FALLBACK_CONFS: &[(&str, &str)] = &[
    ("spark.sql.execution.arrow.pyspark.enabled", "spark.sql.execution.arrow.enabled"),
    ("spark.sql.execution.arrow.pyspark.fallback.enabled", "spark.sql.execution.arrow.fallback.enabled"),
];

fn conf_get(conf: &HashMap<String, String>, key: &str) -> Option<String> {
    conf.get(key).cloned().or_else(|| {
        let (_, fallback) = FALLBACK_CONFS.iter().find(|(k, _)| *k == key)?;
        conf.get(*fallback).cloned()
    })
}

fn err(e: impl std::fmt::Debug) -> Status {
    Status::internal(format!("{e:?}"))
}

fn default_conf() -> HashMap<String, String> {
    // PySpark reads these settings on collect. Use Spark 4.3.0 defaults unless noted.
    [
        // Spark uses the JVM zone; GooseDB timestamps are UTC instants.
        ("spark.sql.session.timeZone", "UTC"),
        ("spark.sql.timestampType", "TIMESTAMP_LTZ"),
        ("spark.sql.ansi.enabled", "true"),
        ("spark.sql.sources.default", "parquet"),
        ("spark.sql.caseSensitive", "false"),
        ("spark.sql.parquet.binaryAsString", "false"),
        ("spark.sql.parquet.int96AsTimestamp", "true"),
        ("spark.sql.parquet.datetimeRebaseModeInRead", "CORRECTED"),
        ("spark.sql.parquet.int96RebaseModeInRead", "CORRECTED"),
        ("spark.sql.legacy.sizeOfNull", "true"),
        ("spark.sql.legacy.interval.enabled", "false"),
        // Spark sets spark.sql.timeType.enabled = Utils.isTesting; default true here
        // so TIME queries (including Golden time.sql.out) work out of the box, while
        // explicitly setting it to "false" enforces Spark's UNSUPPORTED_TIME_TYPE gate.
        ("spark.sql.timeType.enabled", "true"),
        // SQLConf.TIMESTAMP_NANOS_TYPES_ENABLED: Utils.isTesting, so false in production.
        ("spark.sql.timestampNanosTypes.enabled", "false"),
        ("spark.sql.optimizer.insertMapSortInDistinctAggregates.enabled", "true"),
        ("spark.sql.legacy.negativeIndexInArrayInsert", "false"),
        ("spark.sql.execution.pandas.structHandlingMode", "legacy"),
        ("spark.sql.execution.pandas.convertToArrowArraySafely", "true"),
        ("spark.sql.execution.arrow.enabled", "true"),
        ("spark.sql.execution.arrow.fallback.enabled", "true"),
        ("spark.sql.execution.pythonUDF.arrow.enabled", "true"),
        ("spark.sql.execution.pandas.inferPandasDictAsMap", "false"),
        ("spark.sql.execution.arrow.useLargeVarTypes", "false"),
        ("spark.sql.execution.arrow.pyspark.selfDestruct.enabled", "false"),
        ("spark.sql.execution.pyspark.binaryAsBytes", "true"),
        ("spark.sql.pyspark.inferNestedDictAsStruct.enabled", "false"),
        ("spark.sql.pyspark.legacy.inferArrayTypeFromFirstElement.enabled", "false"),
        ("spark.sql.pyspark.legacy.inferMapTypeFromFirstPair.enabled", "false"),
        ("spark.sql.pyspark.jvmStacktrace.enabled", "false"),
        ("spark.sql.connect.serverStacktrace.enabled", "false"),
        ("spark.sql.repl.eagerEval.enabled", "false"),
        ("spark.sql.repl.eagerEval.maxNumRows", "20"),
        ("spark.sql.repl.eagerEval.truncate", "20"),
        // Spark default is 1 MiB; above it the client uploads via AddArtifacts
        // (CachedLocalRelation), which is not implemented, so inline up to the
        // gRPC message limit instead.
        ("spark.sql.session.localRelationCacheThreshold", "268435456"),
        ("spark.sql.session.localRelationSizeLimit", "3221225472"),
        ("spark.sql.session.localRelationChunkSizeRows", "10000"),
        ("spark.sql.session.localRelationChunkSizeBytes", "16777216"),
        ("spark.sql.session.localRelationBatchOfChunksSizeBytes", "1073741824"),
        ("spark.sql.artifact.isolation.enabled", "false"),
        ("spark.sql.artifact.isolation.alwaysApplyClassloader", "false"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect()
}

impl Server {
    fn unavailable_rpc(&self, name: &str) -> Status {
        unsupported("command", name)
    }

    fn new_id(&self) -> String {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        format!("goose-{nanos:x}-{}", self.ids.fetch_add(1, Ordering::Relaxed))
    }

    fn session(&self, id: &str) -> Result<Arc<Sess>, Status> {
        let mut sessions = self.sessions.lock().map_err(err)?;
        if let Some(s) = sessions.get(id) {
            return Ok(s.clone());
        }
        let goose = match &self.backend {
            GooseBackend::Embedded(db) => Some(db.session(SessionOptions::default()).map_err(err)?),
            GooseBackend::Remote(_) => None,
        };
        let s = Arc::new(Sess {
            goose,
            conf: Mutex::new(default_conf()),
            views: Mutex::default(),
            server_id: self.new_id(),
        });
        sessions.insert(id.to_string(), s.clone());
        Ok(s)
    }
}

/// Variant travels over Embedded C Stream and Remote HTTP IPC as lossless binary
/// (`goose.variant_bin` v1). Decode using the resolved Spark Arrow physical field,
/// preserving NaN/±Inf, 38-digit Decimals, Date/Timestamp/TimestampNtz, Binary,
/// positional Structs (with disambiguated duplicate names), and insertion-order Maps.
fn spark_column(col: &ArrayRef, field: &Arc<Field>) -> Result<ArrayRef, Status> {
    if field.data_type() == &ArrowType::Null && col.null_count() == col.len() {
        return Ok(Arc::new(arrow_array::NullArray::new(col.len())));
    }
    match field.data_type() {
        ArrowType::Interval(arrow_schema::IntervalUnit::YearMonth) => {
            if col.data_type() != &ArrowType::Int32 {
                return Err(Status::internal(format!(
                    "expected Int32 physical column for YearMonthInterval {}, got {}",
                    field.name(),
                    col.data_type()
                )));
            }
            return Ok(Arc::new(
                col.as_primitive::<arrow_array::types::Int32Type>()
                    .reinterpret_cast::<arrow_array::types::IntervalYearMonthType>(),
            ));
        }
        ArrowType::Duration(arrow_schema::TimeUnit::Microsecond) => {
            if col.data_type() != &ArrowType::Int64 {
                return Err(Status::internal(format!(
                    "expected Int64 physical column for DayTimeInterval {}, got {}",
                    field.name(),
                    col.data_type()
                )));
            }
            return Ok(Arc::new(
                col.as_primitive::<arrow_array::types::Int64Type>()
                    .reinterpret_cast::<arrow_array::types::DurationMicrosecondType>(),
            ));
        }
        ArrowType::Time64(arrow_schema::TimeUnit::Nanosecond) => {
            if col.data_type() != &ArrowType::Int64 {
                return Err(Status::internal(format!(
                    "expected Int64 physical column for Time {}, got {}",
                    field.name(),
                    col.data_type()
                )));
            }
            return Ok(Arc::new(
                col.as_primitive::<arrow_array::types::Int64Type>()
                    .reinterpret_cast::<arrow_array::types::Time64NanosecondType>(),
            ));
        }
        ArrowType::Interval(arrow_schema::IntervalUnit::MonthDayNano) => {
            return calendar_interval_column(col, field);
        }
        ArrowType::List(_) | ArrowType::Struct(_) | ArrowType::Map(..) => {
            if matches!(col.data_type(), ArrowType::Binary | ArrowType::LargeBinary) {
                return variant_arrow::decode_variant_bin_column(col, field);
            }
            return Err(Status::internal(format!(
                "expected goose.variant_bin Binary column for {}, got {}",
                field.name(),
                col.data_type()
            )));
        }
        _ => {}
    }
    arrow_cast::cast(col, field.data_type()).map_err(err)
}

/// Spark `CalendarIntervalType` travels as the 16-byte carrier of
/// `spark_kernels::CalendarInterval` and leaves as Arrow `Interval(MonthDayNano)`, like Spark's
/// `ArrowWriter.IntervalMonthDayNanoWriter`: the microseconds become nanoseconds, and a value
/// past `Long.MaxValue / 1000` microseconds raises `DATETIME_OVERFLOW` instead of wrapping.
fn calendar_interval_column(col: &ArrayRef, field: &Arc<Field>) -> Result<ArrayRef, Status> {
    let payloads: Vec<Option<&[u8]>> = match col.data_type() {
        ArrowType::Binary => col.as_binary::<i32>().iter().collect(),
        ArrowType::LargeBinary => col.as_binary::<i64>().iter().collect(),
        ArrowType::BinaryView => col.as_binary_view().iter().collect(),
        other => {
            return Err(Status::internal(format!(
                "expected Binary physical column for CalendarInterval {}, got {other}",
                field.name()
            )));
        }
    };
    let mut out = arrow_array::builder::IntervalMonthDayNanoBuilder::with_capacity(payloads.len());
    for payload in payloads {
        let Some(bytes) = payload else {
            out.append_null();
            continue;
        };
        let interval = spark_kernels::CalendarInterval::decode(bytes).ok_or_else(|| {
            Status::internal(format!(
                "CalendarInterval {} payload must be {} bytes, got {}",
                field.name(),
                spark_kernels::CalendarInterval::ENCODED_LEN,
                bytes.len()
            ))
        })?;
        let nanos = interval.arrow_nanos().ok_or_else(|| {
            errors::SparkErrorSite::new("DATETIME_OVERFLOW", errors::SparkExceptionKind::Arithmetic)
                .error(vec![interval.arrow_overflow_operation()])
                .into_status()
        })?;
        out.append_value(arrow_array::types::IntervalMonthDayNano::new(
            interval.months,
            interval.days,
            nanos,
        ));
    }
    Ok(Arc::new(out.finish()))
}

fn spark_batch(batch: RecordBatch, schema: &SchemaRef) -> Result<RecordBatch, Status> {
    if schema.fields().is_empty() && batch.num_rows() == 0 {
        return Ok(RecordBatch::new_empty(schema.clone()));
    }
    let columns = batch.columns().iter().zip(schema.fields())
        .map(|(col, field)| spark_column(col, field))
        .collect::<Result<Vec<_>, _>>()?;
    RecordBatch::try_new(schema.clone(), columns).map_err(|e| Status::internal(e.to_string()))
}

fn ipc(schema: &SchemaRef, batches: &[RecordBatch]) -> Result<Vec<u8>, Status> {
    let mut w = StreamWriter::try_new(Vec::new(), schema).map_err(err)?;
    for b in batches {
        w.write(b).map_err(err)?;
    }
    w.finish().map_err(err)?;
    w.into_inner().map_err(err)
}

pub(crate) fn spark_struct_from_ir(fields: &[ir::Field]) -> pb::DataType {
    let fields = fields
        .iter()
        .map(|f| dt::StructField {
            name: f.name.clone(),
            data_type: Some(spark_type_from_ir(&f.ty)),
            nullable: f.nullable,
            metadata: None,
        })
        .collect();
    pb::DataType {
        kind: Some(dt::Kind::Struct(dt::Struct { fields, type_variation_reference: 0 })),
    }
}

pub(crate) fn spark_type_from_ir(t: &ir::DataType) -> pb::DataType {
    use dt::Kind as K;
    use ir::DataType as T;
    let kind = match t {
        T::Null => K::Null(Default::default()),
        T::Boolean => K::Boolean(Default::default()),
        T::Byte => K::Byte(Default::default()),
        T::Short => K::Short(Default::default()),
        T::Int => K::Integer(Default::default()),
        T::Long => K::Long(Default::default()),
        T::Float => K::Float(Default::default()),
        T::Double => K::Double(Default::default()),
        T::Decimal(p, s) => K::Decimal(dt::Decimal {
            precision: Some(*p as i32),
            scale: Some(*s as i32),
            type_variation_reference: 0,
        }),
        T::String => K::String(Default::default()),
        // Spark `DataTypeProtoConverter`: the name travels only for an explicit collation,
        // an explicit UTF8_BINARY included.
        T::CollatedString(c) => K::String(dt::String { collation: c.name(), type_variation_reference: 0 }),
        T::Binary => K::Binary(Default::default()),
        T::Date => K::Date(Default::default()),
        T::Timestamp => K::Timestamp(Default::default()),
        T::TimestampNtz => K::TimestampNtz(Default::default()),
        T::YearMonthInterval(s, e) => K::YearMonthInterval(dt::YearMonthInterval {
            start_field: Some(*s as i32),
            end_field: Some(*e as i32),
            type_variation_reference: 0,
        }),
        T::DayTimeInterval(s, e) => K::DayTimeInterval(dt::DayTimeInterval {
            start_field: Some(*s as i32),
            end_field: Some(*e as i32),
            type_variation_reference: 0,
        }),
        T::Time(p) => K::Time(dt::Time {
            precision: Some(*p as i32),
            type_variation_reference: 0,
        }),
        T::CalendarInterval => K::CalendarInterval(Default::default()),
        // types.proto:82-83. Not reached today: the analyzer refuses a nanosecond result
        // column and DdlParse a nanosecond type. Kept so the match stays total without a panic.
        T::TimestampNanos { precision, ntz: true } => K::TimestampNtzNanos(dt::TimestampNtzNanos {
            precision: Some(i32::from(*precision)),
            type_variation_reference: 0,
        }),
        T::TimestampNanos { precision, ntz: false } => K::TimestampLtzNanos(dt::TimestampLtzNanos {
            precision: Some(i32::from(*precision)),
            type_variation_reference: 0,
        }),
        T::Array(e, contains_null) => K::Array(Box::new(dt::Array {
            element_type: Some(Box::new(spark_type_from_ir(e))),
            contains_null: *contains_null,
            type_variation_reference: 0,
        })),
        T::Map(k, v, value_contains_null) => K::Map(Box::new(dt::Map {
            key_type: Some(Box::new(spark_type_from_ir(k))),
            value_type: Some(Box::new(spark_type_from_ir(v))),
            value_contains_null: *value_contains_null,
            type_variation_reference: 0,
        })),
        T::Struct(fields) => return spark_struct_from_ir(fields),
    };
    pb::DataType { kind: Some(kind) }
}

fn spark_struct(fields: &arrow_schema::Fields) -> Result<pb::DataType, Status> {
    let fields = fields
        .iter()
        .map(|f| {
            Ok(dt::StructField {
                name: f.name().clone(),
                data_type: Some(spark_type(f.data_type())?),
                nullable: f.is_nullable(),
                metadata: None,
            })
        })
        .collect::<Result<_, Status>>()?;
    Ok(pb::DataType {
        kind: Some(dt::Kind::Struct(dt::Struct { fields, type_variation_reference: 0 })),
    })
}

fn spark_type(t: &ArrowType) -> Result<pb::DataType, Status> {
    use dt::Kind as K;
    let kind = match t {
        ArrowType::Null => K::Null(Default::default()),
        ArrowType::Boolean => K::Boolean(Default::default()),
        ArrowType::Int8 => K::Byte(Default::default()),
        ArrowType::Int16 => K::Short(Default::default()),
        ArrowType::Int32 => K::Integer(Default::default()),
        ArrowType::Int64 => K::Long(Default::default()),
        ArrowType::Float32 => K::Float(Default::default()),
        ArrowType::Float64 => K::Double(Default::default()),
        ArrowType::Utf8 | ArrowType::LargeUtf8 | ArrowType::Utf8View => K::String(Default::default()),
        ArrowType::Binary | ArrowType::LargeBinary | ArrowType::BinaryView => {
            K::Binary(Default::default())
        }
        ArrowType::Date32 => K::Date(Default::default()),
        ArrowType::Timestamp(_, Some(_)) => K::Timestamp(Default::default()),
        ArrowType::Timestamp(_, None) => K::TimestampNtz(Default::default()),
        ArrowType::Decimal128(p, s) => K::Decimal(dt::Decimal {
            precision: Some(*p as i32),
            scale: Some(*s as i32),
            type_variation_reference: 0,
        }),
        ArrowType::List(f) | ArrowType::LargeList(f) => K::Array(Box::new(dt::Array {
            element_type: Some(Box::new(spark_type(f.data_type())?)),
            contains_null: f.is_nullable(),
            type_variation_reference: 0,
        })),
        ArrowType::Struct(fields) => return spark_struct(fields),
        ArrowType::Map(entries, _) => match entries.data_type() {
            ArrowType::Struct(kv) if kv.len() == 2 => K::Map(Box::new(dt::Map {
                key_type: Some(Box::new(spark_type(kv[0].data_type())?)),
                value_type: Some(Box::new(spark_type(kv[1].data_type())?)),
                value_contains_null: kv[1].is_nullable(),
                type_variation_reference: 0,
            })),
            other => return Err(Status::internal(format!("malformed map entries {other}"))),
        },
        other => return Err(Status::internal(format!("unmapped Arrow type {other} in schema"))),
    };
    Ok(pb::DataType { kind: Some(kind) })
}

#[tonic::async_trait]
impl SparkConnectService for Server {
    type ExecutePlanStream = ResponseStream;
    type ReattachExecuteStream = ResponseStream;

    async fn execute_plan(
        &self,
        request: Request<pb::ExecutePlanRequest>,
    ) -> Result<Response<ResponseStream>, Status> {
        read::execute_plan(self, request).await
    }

    async fn analyze_plan(
        &self,
        request: Request<pb::AnalyzePlanRequest>,
    ) -> Result<Response<pb::AnalyzePlanResponse>, Status> {
        read::analyze_plan(self, request).await
    }

    async fn config(
        &self,
        request: Request<pb::ConfigRequest>,
    ) -> Result<Response<pb::ConfigResponse>, Status> {
        use pb::config_request::operation::OpType as Op;
        let req = request.into_inner();
        let sess = self.session(&req.session_id)?;
        let mut conf = sess.conf.lock().map_err(err)?;
        let kv = |key: &str, value: Option<String>| pb::KeyValue { key: key.to_string(), value };
        let pairs = match req.operation.and_then(|o| o.op_type) {
            Some(Op::Set(s)) => {
                for p in s.pairs {
                    match p.value {
                        Some(v) => conf.insert(p.key, v),
                        None => conf.remove(&p.key),
                    };
                }
                vec![]
            }
            Some(Op::Get(g)) => g
                .keys
                .iter()
                .map(|k| match conf_get(&conf, k) {
                    Some(v) => Ok(kv(k, Some(v))),
                    None => Err(Status::not_found(format!("[SQL_CONF_NOT_FOUND] {k}"))),
                })
                .collect::<Result<_, _>>()?,
            Some(Op::GetWithDefault(g)) => g
                .pairs
                .into_iter()
                .map(|p| kv(&p.key, conf_get(&conf, &p.key).or(p.value)))
                .collect(),
            Some(Op::GetOption(g)) => g.keys.iter().map(|k| kv(k, conf_get(&conf, k))).collect(),
            Some(Op::GetAll(g)) => conf
                .iter()
                .filter(|(k, _)| g.prefix.as_deref().is_none_or(|p| k.starts_with(p)))
                .map(|(k, v)| kv(k, Some(v.clone())))
                .collect(),
            Some(Op::Unset(u)) => {
                let defaults = default_conf();
                for k in u.keys {
                    if let Some(value) = defaults.get(&k) {
                        conf.insert(k, value.clone());
                    } else {
                        conf.remove(&k);
                    }
                }
                vec![]
            }
            Some(Op::IsModifiable(m)) => m.keys.iter().map(|k| kv(k, Some("true".into()))).collect(),
            None => return Err(Status::invalid_argument("missing config operation")),
        };
        Ok(Response::new(pb::ConfigResponse {
            session_id: req.session_id,
            server_side_session_id: sess.server_id.clone(),
            pairs,
            warnings: vec![],
        }))
    }

    async fn add_artifacts(
        &self,
        _: Request<Streaming<pb::AddArtifactsRequest>>,
    ) -> Result<Response<pb::AddArtifactsResponse>, Status> {
        Err(self.unavailable_rpc("AddArtifacts"))
    }

    async fn artifact_status(
        &self,
        _: Request<pb::ArtifactStatusesRequest>,
    ) -> Result<Response<pb::ArtifactStatusesResponse>, Status> {
        Err(self.unavailable_rpc("ArtifactStatus"))
    }

    // Closing the stream cancels its query. There is no operation registry.
    async fn interrupt(
        &self,
        _: Request<pb::InterruptRequest>,
    ) -> Result<Response<pb::InterruptResponse>, Status> {
        Err(unsupported("command", "Interrupt requires the operation registry"))
    }

    async fn reattach_execute(
        &self,
        _: Request<pb::ReattachExecuteRequest>,
    ) -> Result<Response<ResponseStream>, Status> {
        Err(unsupported("command", "ReattachExecute"))
    }

    // Nothing is buffered after an ExecutePlan stream completes, so release is a no-op.
    async fn release_execute(
        &self,
        request: Request<pb::ReleaseExecuteRequest>,
    ) -> Result<Response<pb::ReleaseExecuteResponse>, Status> {
        let req = request.into_inner();
        let sess = self.session(&req.session_id)?;
        Ok(Response::new(pb::ReleaseExecuteResponse {
            session_id: req.session_id,
            server_side_session_id: sess.server_id.clone(),
            operation_id: Some(req.operation_id),
        }))
    }

    async fn release_session(
        &self,
        request: Request<pb::ReleaseSessionRequest>,
    ) -> Result<Response<pb::ReleaseSessionResponse>, Status> {
        let req = request.into_inner();
        let removed = self.sessions.lock().map_err(err)?.remove(&req.session_id);
        Ok(Response::new(pb::ReleaseSessionResponse {
            session_id: req.session_id,
            server_side_session_id: removed.map(|s| s.server_id.clone()).unwrap_or_default(),
        }))
    }

    async fn fetch_error_details(
        &self,
        _: Request<pb::FetchErrorDetailsRequest>,
    ) -> Result<Response<pb::FetchErrorDetailsResponse>, Status> {
        Err(self.unavailable_rpc("FetchErrorDetails"))
    }

    async fn get_status(
        &self,
        _: Request<pb::GetStatusRequest>,
    ) -> Result<Response<pb::GetStatusResponse>, Status> {
        Err(self.unavailable_rpc("GetStatus"))
    }

    async fn clone_session(
        &self,
        _: Request<pb::CloneSessionRequest>,
    ) -> Result<Response<pb::CloneSessionResponse>, Status> {
        Err(self.unavailable_rpc("CloneSession"))
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    logging::init()?;
    // Proto decoding, IR conversion and analysis all recurse per plan node;
    // deep DataFrame chains overflow the default 2 MiB thread stacks.
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_stack_size(64 << 20)
        .build()?
        .block_on(serve())
}

async fn serve() -> Result<(), Box<dyn std::error::Error>> {
    let addr = std::env::var("GOOSE_CONNECT_ADDR").unwrap_or_else(|_| "127.0.0.1:15002".into());
    let backend = match CoordinatorConfig::from_env()? {
        Some(config) => {
            if cfg!(feature = "e1") {
                return Err("GOOSE_CONNECT_COORDINATOR_URL is incompatible with e1, which requires Embedded".into());
            }
            GooseBackend::Remote(Arc::new(CoordinatorClient::new(config)?))
        }
        None => {
            let db = Database::open(
                ":memory:",
                DatabaseOptions::new().with_udf_registry(spark_kernels::spark_udf_registry()),
            )
            .map_err(|e| format!("{e:?}"))?;
            #[cfg(feature = "e1")]
            e1::register(&db)?;
            GooseBackend::Embedded(db)
        }
    };
    let server = Server { backend, sessions: Mutex::default(), ids: AtomicU64::new(0) };
    let incoming = tonic::transport::server::TcpIncoming::bind(addr.parse()?)?.with_nodelay(Some(true));
    announce_ready(incoming.local_addr()?);
    tonic::transport::Server::builder()
        .add_service(
            SparkConnectServiceServer::new(server)
                .max_decoding_message_size(256 << 20)
                .max_encoding_message_size(256 << 20),
        )
        .serve_with_incoming(incoming)
        .await?;
    Ok(())
}

fn announce_ready(addr: std::net::SocketAddr) {
    eprintln!("goose-connect listening on {}", addr);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn unset_restores_rebase_defaults_and_removes_custom_settings() {
        use pb::config_request::{Get, Operation, Set, Unset, operation::OpType};
        let server = test_server();
        let request = |op| {
            Request::new(pb::ConfigRequest {
                session_id: "unset".into(),
                operation: Some(Operation { op_type: Some(op) }),
                ..Default::default()
            })
        };
        // A new session reads Spark's production default of the nanosecond preview flag.
        let nanos = || request(OpType::Get(Get { keys: vec!["spark.sql.timestampNanosTypes.enabled".into()] }));
        assert_eq!(server.config(nanos()).await.unwrap().into_inner().pairs[0].value.as_deref(), Some("false"));
        let defaults = vec![
            "spark.sql.parquet.datetimeRebaseModeInRead".to_string(),
            "spark.sql.parquet.int96RebaseModeInRead".to_string(),
            "spark.sql.timestampNanosTypes.enabled".to_string(),
        ];
        let mut keys = defaults.clone();
        keys.push("custom.key".into());
        let pairs = keys
            .iter()
            .map(|key| pb::KeyValue { key: key.clone(), value: Some("EXCEPTION".into()) })
            .collect();
        server.config(request(OpType::Set(Set { pairs, ..Default::default() }))).await.unwrap();
        server.config(request(OpType::Unset(Unset { keys }))).await.unwrap();
        let response = server.config(request(OpType::Get(Get { keys: defaults }))).await.unwrap();
        let pairs = response.into_inner().pairs;
        assert_eq!(pairs[0].value.as_deref(), Some("CORRECTED"));
        assert_eq!(pairs[1].value.as_deref(), Some("CORRECTED"));
        assert_eq!(pairs[2].value.as_deref(), Some("false"));
        let custom = request(OpType::Get(Get { keys: vec!["custom.key".into()] }));
        assert_eq!(server.config(custom).await.unwrap_err().code(), tonic::Code::NotFound);
    }

    pub(super) fn block_on<T>(future: impl Future<Output = T>) -> T {
        tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(future)
    }

    pub(super) fn test_server() -> Server {
        test_server_with_options(DatabaseOptions::new())
    }

    pub(super) fn test_server_with_options(options: DatabaseOptions) -> Server {
        let db = Database::open(
            ":memory:",
            options.with_udf_registry(spark_kernels::spark_udf_registry()),
        )
        .unwrap();
        #[cfg(feature = "e1")]
        e1::register(&db).unwrap();
        Server { backend: GooseBackend::Embedded(db), sessions: Mutex::default(), ids: AtomicU64::new(0) }
    }

    pub(super) fn sql_relation(sql: &str) -> pb::Relation {
        pb::Relation {
            rel_type: Some(pb::relation::RelType::Sql(pb::Sql { query: sql.into(), ..Default::default() })),
            ..Default::default()
        }
    }
}
