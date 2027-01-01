//! Real Parquet files through Connect binding, GooseDB execution and IPC.
use super::paths;
use crate::{
    from_proto, from_sql,
    ir::{DataType as T, Node},
    logical::{Input, Leaf, Read, Result},
    lower_plan, pb, read,
    read::tests::run_query as run,
    tests::test_server,
};
use arrow_array::{RecordBatch, cast::AsArray, types::*};
use arrow_ipc::reader::StreamReader;
use parquet::{
    column::writer::ColumnWriter::*,
    data_type::{ByteArray, FixedLenByteArray, Int96},
    file::{metadata::KeyValue, properties::WriterProperties, writer::SerializedFileWriter},
    schema::{parser::parse_message_type, types::Type},
};
use std::{
    collections::HashMap,
    fs::{self, File},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};
use tonic::Status;

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gc-parquet-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn writer(path: &Path, schema: Type, keys: Vec<KeyValue>) -> SerializedFileWriter<File> {
    let props = WriterProperties::builder().set_key_value_metadata(Some(keys)).build();
    SerializedFileWriter::new(File::create(path).unwrap(), Arc::new(schema), Arc::new(props)).unwrap()
}

fn message(columns: &str) -> Type {
    parse_message_type(&format!("message test {{ {columns} }}")).unwrap()
}

fn ints(path: &Path, columns: &str, data: &[&[i32]]) {
    let mut w = writer(path, message(columns), vec![]);
    if !data.is_empty() {
        let mut group = w.next_row_group().unwrap();
        for values in data {
            let mut col = group.next_column().unwrap().unwrap();
            let Int32ColumnWriter(c) = col.untyped() else { panic!() };
            c.write_batch(values, None, None).unwrap();
            col.close().unwrap();
        }
        assert!(group.next_column().unwrap().is_none());
        group.close().unwrap();
    }
    w.close().unwrap();
}

fn source(path: &Path, ddl: Option<&str>) -> pb::read::DataSource {
    pb::read::DataSource {
        format: Some("PaRqUeT".into()),
        paths: vec![path.to_str().unwrap().into()],
        schema: ddl.map(str::to_owned),
        ..Default::default()
    }
}

fn relation(d: pb::read::DataSource) -> pb::Relation {
    pb::Relation {
        rel_type: Some(pb::relation::RelType::Read(pb::Read {
            read_type: Some(pb::read::ReadType::DataSource(d)),
            ..Default::default()
        })),
        ..Default::default()
    }
}

// Use the SQL parser for expressions and the real DataFrameReader proto for the leaf.
fn bind(path: &Path, ddl: Option<&str>, sql: &str) -> Result<Read> {
    bind_conf(path, ddl, sql, &HashMap::new())
}

fn bind_conf(path: &Path, ddl: Option<&str>, sql: &str, conf: &HashMap<String, String>) -> Result<Read> {
    let mut plan = from_sql::parse_query(sql)?;
    let mut leaf = &mut plan;
    loop {
        match &mut leaf.node {
            Node::Project { input: Some(child), .. }
            | Node::Aggregate { input: child, .. }
            | Node::Distinct { input: child, .. }
            | Node::Filter { input: child, .. }
            | Node::Alias { input: child, .. }
            | Node::Limit { input: child, .. }
            | Node::Sort { input: child, .. } => leaf = child,
            node @ Node::Table { .. } => {
                *node = from_proto::plan_with_default(&relation(source(path, ddl)), "parquet")?.into_node();
                break;
            }
            _ => panic!("expected a unary plan"),
        }
    }
    read::tests::bind(plan, conf)
}

fn compile(path: &Path, ddl: Option<&str>, sql: &str) -> Result<lower_plan::CompiledPlan> {
    lower_plan::compile_embedded(bind(path, ddl, sql)?, &AtomicBool::new(false))
}

fn query(path: &Path, sql: &str) -> Result<Vec<RecordBatch>> {
    run(compile(path, None, sql)?)
}

fn error<T>(r: Result<T>, condition: &str) -> Status {
    let e = r.err().expect("expected rejection");
    assert!(e.message().contains(&format!("[{condition}]")), "expected {condition}, got {e}");
    e
}

#[test]
fn supported_scalars_retain_physical_width_and_arrow_values() {
    let dir = Temp::new();
    let path = dir.path("values.parquet");
    let mut w = writer(
        &path,
        message(
            "
        required boolean flag;
        required int32 i8 (INTEGER(8,true));
        required int32 i16 (INTEGER(16,true));
        required int32 i32;
        required int64 i64;
        required float f;
        required double d;
        required int32 d32 (DECIMAL(9,2));
        required int64 d64 (DECIMAL(18,3));
        required fixed_len_byte_array(16) df (DECIMAL(38,4));
        required binary db (DECIMAL(30,5));
        required binary s (UTF8);
        required binary raw;
        required fixed_len_byte_array(2) fixed;
        required int32 day (DATE);
        required int64 ms (TIMESTAMP(MILLIS,true));
        required int64 us (TIMESTAMP(MICROS,true));
        required int96 legacy;
        required int32 signed32 (INTEGER(32,true));
        required int64 signed64 (INTEGER(64,true));
    ",
        ),
        vec![],
    );
    let mut group = w.next_row_group().unwrap();
    let mut time = Int96::new();
    time.set_data(123_456_000, 0, 2_440_588);
    macro_rules! write {
        ($kind:ident, $value:expr) => {{
            let mut col = group.next_column().unwrap().unwrap();
            let $kind(c) = col.untyped() else { panic!() };
            c.write_batch(&[$value], None, None).unwrap();
            col.close().unwrap();
        }};
    }
    write!(BoolColumnWriter, true);
    write!(Int32ColumnWriter, -128);
    write!(Int32ColumnWriter, 32_767);
    write!(Int32ColumnWriter, 123);
    write!(Int64ColumnWriter, 1 << 40);
    write!(FloatColumnWriter, -1.5);
    write!(DoubleColumnWriter, 3.25);
    write!(Int32ColumnWriter, -1234);
    write!(Int64ColumnWriter, 1234);
    write!(FixedLenByteArrayColumnWriter, FixedLenByteArray::from((-1234i128).to_be_bytes().to_vec()));
    write!(ByteArrayColumnWriter, ByteArray::from(1234i16.to_be_bytes().to_vec()));
    write!(ByteArrayColumnWriter, ByteArray::from("hello"));
    write!(ByteArrayColumnWriter, ByteArray::from(vec![0xff, 0, 42]));
    write!(FixedLenByteArrayColumnWriter, FixedLenByteArray::from(vec![0, 0xfe]));
    write!(Int32ColumnWriter, 100);
    write!(Int64ColumnWriter, 1234);
    write!(Int64ColumnWriter, 12345);
    write!(Int96ColumnWriter, time);
    write!(Int32ColumnWriter, -17);
    write!(Int64ColumnWriter, -19);
    group.close().unwrap();
    w.close().unwrap();

    let r = bind(&path, None, "SELECT * FROM t").unwrap();
    assert!(r.plan.output.iter().all(|a| a.nullable));
    assert_eq!(
        r.plan.output.iter().map(|a| a.ty.clone()).collect::<Vec<_>>(),
        [
            T::Boolean,
            T::Byte,
            T::Short,
            T::Int,
            T::Long,
            T::Float,
            T::Double,
            T::Decimal(9, 2),
            T::Decimal(18, 3),
            T::Decimal(38, 4),
            T::Decimal(30, 5),
            T::String,
            T::Binary,
            T::Binary,
            T::Date,
            T::Timestamp,
            T::Timestamp,
            T::Timestamp,
            T::Int,
            T::Long,
        ]
    );
    let q = lower_plan::compile_embedded(r, &AtomicBool::new(false)).unwrap();
    use goose_dataframe::internal::DataType as Phys;
    assert_eq!(q.physical[12..14], [Phys::Binary, Phys::Binary]);
    assert_eq!(q.physical[15], Phys::TimestampMicros);
    let b = &run(q).unwrap()[0];
    assert_eq!(b.num_rows(), 1);
    assert!(b.column(0).as_boolean().value(0));
    assert_eq!(b.column(1).as_primitive::<Int8Type>().value(0), -128);
    assert_eq!(b.column(2).as_primitive::<Int16Type>().value(0), 32767);
    assert_eq!(b.column(3).as_primitive::<Int32Type>().value(0), 123);
    assert_eq!(b.column(4).as_primitive::<Int64Type>().value(0), 1 << 40);
    assert_eq!(b.column(5).as_primitive::<Float32Type>().value(0), -1.5);
    assert_eq!(b.column(6).as_primitive::<Float64Type>().value(0), 3.25);
    for (i, value) in [-1234, 1234, -1234, 1234].into_iter().enumerate() {
        assert_eq!(b.column(i + 7).as_primitive::<Decimal128Type>().value(0), value);
    }
    assert_eq!(b.column(11).as_string::<i32>().value(0), "hello");
    assert_eq!(b.column(12).as_binary::<i32>().value(0), &[255, 0, 42]);
    assert_eq!(b.column(13).as_binary::<i32>().value(0), &[0, 254]);
    assert_eq!(b.column(14).as_primitive::<Date32Type>().value(0), 100);
    for (i, value) in [1_234_000, 12345, 123456].into_iter().enumerate() {
        assert_eq!(b.column(i + 15).as_primitive::<TimestampMicrosecondType>().value(0), value);
    }
    assert_eq!(b.column(18).as_primitive::<Int32Type>().value(0), -17);
    assert_eq!(b.column(19).as_primitive::<Int64Type>().value(0), -19);
}

#[test]
fn constant_raise_depends_on_actual_row_demand() {
    let dir = Temp::new();
    let path = dir.path("constant.parquet");
    for data in [&[][..], &[4][..], &[4, 5][..], &[4, 4, 4][..]] {
        let rows = if data.is_empty() { vec![] } else { vec![data] };
        ints(&path, "required int32 a;", &rows);
        // Distinguish empty, REQUIRED with varying values and a constant
        // column whose statistics could tempt the engine to fold the anchor.
        let metadata = parquet::file::metadata::ParquetMetaDataReader::new()
            .parse_and_finish(&File::open(&path).unwrap())
            .unwrap();
        assert_eq!(metadata.file_metadata().num_rows() as usize, data.len());
        assert_eq!(metadata.file_metadata().schema_descr().column(0).max_def_level(), 0);
        if data.len() > 1 {
            let Some(parquet::file::statistics::Statistics::Int32(stats)) =
                metadata.row_group(0).column(0).statistics()
            else {
                panic!("missing INT32 statistics")
            };
            assert_eq!(stats.min_opt(), data.iter().min());
            assert_eq!(stats.max_opt(), data.iter().max());
        }
        let q = compile(&path, None, "SELECT 1 DIV 0 FROM t").unwrap();
        assert!(q.envelope.scans.iter().any(|s| matches!(s, goose_plan::ScanBinding::ParquetFiles { .. })));
        if data.is_empty() {
            assert_eq!(run(q).unwrap()[0].num_rows(), 0);
        } else {
            error(run(q), "DIVIDE_BY_ZERO");
        }
        let b = query(&path, "SELECT IF(a<0,1 DIV 0,7) FROM t").unwrap();
        assert_eq!(b[0].column(0).as_primitive::<Int64Type>().values().as_ref(), vec![7; data.len()]);
        for sql in ["SELECT 1 DIV 0 FROM t WHERE a<0", "SELECT 1 DIV a FROM t WHERE a<0"] {
            assert_eq!(query(&path, sql).unwrap()[0].num_rows(), 0);
        }
        let q = compile(&path, None, "SELECT 1 FROM t").unwrap();
        assert!(q.envelope.scans.iter().any(|s| matches!(s, goose_plan::ScanBinding::ParquetFiles { .. })));
        assert_eq!(run(q).unwrap()[0].num_rows(), data.len());
    }
}

#[test]
fn zero_row_groups_preserve_schema_and_skip_page_access() {
    let dir = Temp::new();
    let path = dir.path("empty.parquet");
    ints(&path, "required int32 a;", &[&[]]);
    let q = compile(&path, None, "SELECT 1 DIV 0 FROM t").unwrap();
    assert!(q.envelope.scans.is_empty(), "{:?}", q.envelope.scans);
    assert_eq!(run(q).unwrap()[0].num_rows(), 0);
    assert_eq!(query(&path, "SELECT 1 FROM t").unwrap()[0].num_rows(), 0);
    let grouped = compile(&path, None, "SELECT 'a', count(*) FROM t GROUP BY 'a'").unwrap();
    assert!(grouped.envelope.nodes.iter().any(|n| matches!(n, goose_plan::PlanNode::Aggregate { .. })));
    assert_eq!(run(grouped).unwrap()[0].num_rows(), 0);
    ints(&dir.path("part.parquet"), "required int32 a;", &[&[7]]);
    let batches = query(&dir.0, "SELECT a FROM t").unwrap();
    let values: Vec<_> =
        batches.iter().flat_map(|b| b.column(0).as_primitive::<Int32Type>().iter()).collect();
    assert_eq!(values, [Some(7)]);
    error(query(&dir.0, "SELECT 1 DIV 0 FROM t"), "DIVIDE_BY_ZERO");
    let q = compile(&path, None, "SELECT a FROM t").unwrap();
    fs::remove_file(&path).unwrap();
    error(run(q), "FAILED_READ_FILE.FILE_NOT_EXIST");
}

fn list_files(inputs: &[String], root: Option<&Path>) -> Result<Vec<super::LocalFile>> {
    paths::resolve(inputs, root, &AtomicBool::new(false))
}

#[test]
fn cancelled_listing_stops_before_footer_discovery() {
    let dir = Temp::new();
    fs::write(dir.path("part"), b"x").unwrap();
    let cancelled = AtomicBool::new(true);
    for path in [&dir.0, &dir.path("part*")] {
        let inputs = [path.display().to_string()];
        let error = paths::resolve(&inputs, None, &cancelled).unwrap_err();
        assert_eq!(error.code(), tonic::Code::Cancelled);
    }
}

#[test]
fn local_paths_and_globs_are_resolved_before_filtering() {
    let dir = Temp::new();
    let resolve = |s: &str| list_files(&[dir.path(s).display().to_string()], None);
    for name in ["part1", "part2", "part3", "x%20y", "_p=1", "_x", ".x", "x._COPYING_"] {
        fs::write(dir.path(name), b"x").unwrap();
    }
    fs::write(dir.path("zero"), []).unwrap();
    for (name, n) in [
        ("part[1-2]", 2),
        ("part[!13]", 1),
        ("par?*", 3),
        ("*", 5),
        ("", 5),
        ("_x", 0),
        ("_x*", 0),
        (".x", 0),
        ("x._COPYING_", 0),
        ("zero", 0),
    ] {
        assert_eq!(resolve(name).unwrap().len(), n, "{name}");
    }
    for prefix in ["file:", "file://"] {
        let uri = format!("{prefix}{}/x%20y", dir.0.display());
        let files = list_files(&[uri], None).unwrap();
        assert_eq!(files[0].display(), format!("file:{}/x%20y", dir.0.display()));
    }
    for name in ["missing%20file", "absent*", "_no_such*", "absent?/subdir"] {
        let err = error(resolve(name), "PATH_NOT_FOUND");
        assert_eq!(
            err.message(),
            format!("[PATH_NOT_FOUND] Path does not exist: file:{}/{name}.", dir.0.display())
        );
    }
    let e = error(resolve("child/../absent/"), "PATH_NOT_FOUND");
    assert_eq!(
        e.message(),
        format!("[PATH_NOT_FOUND] Path does not exist: file:{}/absent.", dir.0.display())
    );
    for scheme in ["s3", "gs", "abfs", "hdfs", "http", "https", "file"] {
        error(list_files(&[format!("{scheme}://host/x")], None), "U-source-uri");
    }
    error(resolve("{part1,part2}"), "U-scan-glob");
    fs::write(dir.path("literal{suffix}"), b"x").unwrap();
    error(resolve("literal{suffix}"), "U-scan-glob");
    error(resolve(r"part\*"), "U-scan-glob");
    fs::write(dir.path("odd?"), b"x").unwrap();
    error(resolve("odd*"), "U-scan-path");
    error(resolve(""), "U-scan-path");
}

#[cfg(unix)]
#[test]
fn parent_cancels_symlink_before_following_it() {
    let dir = Temp::new();
    fs::create_dir_all(dir.path("real/sub")).unwrap();
    std::os::unix::fs::symlink("real/sub", dir.path("link")).unwrap();
    ints(&dir.path("x.parquet"), "required int32 x;", &[&[1]]);
    ints(&dir.path("real/x.parquet"), "required int32 x;", &[&[2]]);
    let rows = query(&dir.path("link/../x.parquet"), "SELECT x FROM t").unwrap();
    assert_eq!(rows[0].column(0).as_primitive::<Int32Type>().values(), &[1]);
}

#[test]
fn parent_cancels_glob_before_expansion() {
    let dir = Temp::new();
    for i in 0..7 {
        fs::create_dir(dir.path(&format!("U-scan-{i}"))).unwrap();
    }
    fs::create_dir(dir.path("U-seed-source")).unwrap();
    ints(&dir.path("U-seed-source/part.parquet"), "required int32 k;", &[&[1, 2]]);
    let path = dir.path("U-scan-*/../U-seed-source/part.parquet");
    let rows = query(&path, "SELECT k FROM t").unwrap();
    assert_eq!(rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
}

#[test]
fn parent_cancels_absent_directory_before_stat() {
    let dir = Temp::new();
    ints(&dir.path("part0.parquet"), "required int32 k;", &[&[7]]);
    let rows = query(&dir.path("absent/../part0.parquet"), "SELECT k FROM t").unwrap();
    assert_eq!(rows[0].column(0).as_primitive::<Int32Type>().values(), &[7]);
}

#[test]
fn subdirectories_summary_files_and_file_cap() {
    let dir = Temp::new();
    let sub = dir.path("p=1");
    fs::create_dir(&sub).unwrap();
    ints(&sub.join("part"), "required int32 a;", &[&[1]]);
    error(query(&dir.0, "SELECT * FROM t"), "U-hive-partition");
    for path in [&sub, &sub.join("part"), &dir.path("p=?"), &dir.path("p=*/part")] {
        assert_eq!(query(path, "SELECT * FROM t").unwrap()[0].num_rows(), 1);
    }
    fs::rename(&sub, dir.path("sub")).unwrap();
    error(query(&dir.0, "SELECT * FROM t"), "U-scan-subdir");
    fs::rename(dir.path("sub"), dir.path(".sub")).unwrap();
    for summary in ["_metadata", "_common_metadata", "_metadata.crc", "_common_metadata.bak"] {
        fs::write(dir.path(summary), []).unwrap();
        for p in [&dir.0, &dir.path(summary)] {
            error(bind(p, Some("a int"), "SELECT * FROM t"), "U-parquet-summary");
        }
        fs::remove_file(dir.path(summary)).unwrap();
    }
    for i in 0..128 {
        fs::write(dir.path(&i.to_string()), b"x").unwrap();
    }
    assert_eq!(list_files(&[dir.0.display().to_string()], None).unwrap().len(), 128);
    fs::write(dir.path("extra"), b"x").unwrap();
    error(bind(&dir.0, None, "SELECT * FROM t"), "U-scan-files");
}

#[cfg(unix)]
#[test]
fn allowlist_follows_directory_and_leaf_symlinks() {
    let dir = Temp::new();
    let root = dir.path("root");
    fs::create_dir(&root).unwrap();
    fs::write(root.join("ok"), b"x").unwrap();
    fs::write(dir.path("outside"), b"x").unwrap();
    let resolve = |name: &str| list_files(&[root.join(name).display().to_string()], Some(&root));
    std::os::unix::fs::symlink(dir.path("outside"), root.join("_SUCCESS")).unwrap();
    assert_eq!(resolve("*").unwrap().len(), 1);
    std::os::unix::fs::symlink(&dir.0, root.join("_dir")).unwrap();
    error(resolve("_*"), "U-source-root");
    std::os::unix::fs::symlink(dir.path("outside"), root.join("escape")).unwrap();
    std::os::unix::fs::symlink(&dir.0, root.join("link")).unwrap();
    assert_eq!(resolve("ok").unwrap().len(), 1);
    for name in ["escape", "link/outside", "link/out*", "../outside", ""] {
        error(resolve(name), "U-source-root");
    }
}

#[test]
fn empty_hidden_and_zero_bytes_use_the_declared_schema() {
    let dir = Temp::new();
    for path in [&dir.0, &dir.path("_x"), &dir.path("_*"), &dir.path("zero")] {
        if path == &dir.path("_x") {
            fs::write(path, b"hidden").unwrap();
            fs::write(dir.path("zero"), []).unwrap();
        }
        error(bind(path, None, "SELECT * FROM t"), "UNABLE_TO_INFER_SCHEMA");
        let r = bind(path, Some("a int not null"), "SELECT * FROM t").unwrap();
        assert!(matches!(&r.plan.input, Input::Leaf(Leaf::Empty(cols)) if cols.len() == 1));
        assert!(r.plan.output[0].nullable);
        let q = compile(path, Some("a int"), "SELECT rand(1) FROM t ORDER BY a LIMIT 1").unwrap();
        assert_eq!(run(q).unwrap()[0].num_rows(), 0);
    }
    for schema in [None, Some("a int")] {
        error(bind(&dir.path("missing"), schema, "SELECT * FROM t"), "PATH_NOT_FOUND");
    }
    error(bind(&dir.0, Some("struct<>"), "SELECT * FROM t"), "U-scan-empty-schema");
    ints(&dir.path("good"), "required int32 a;", &[&[42]]);
    assert_eq!(query(&dir.0, "SELECT * FROM t").unwrap()[0].num_rows(), 1);
}

#[test]
fn unordered_slices_and_effect_gates() {
    let dir = Temp::new();
    let path = dir.path("part");
    ints(&path, "required int32 a; required int32 b;", &[&[3, 1, 1, 4], &[1, 2, 3, 4]]);
    for (sql, id) in [
        ("SELECT a/b FROM t LIMIT 2", "U-peer-limit"),
        ("SELECT a/b FROM t OFFSET 1", "U-peer-limit"),
        ("SELECT a/b FROM t ORDER BY b LIMIT 2", "U-peer-limit"),
        ("SELECT a/b FROM (SELECT * FROM t LIMIT 2) ORDER BY a", "U-peer-limit"),
        ("SELECT * FROM t WHERE a/b>1 LIMIT 1", "U-limit-prefix"),
        ("SELECT * FROM t ORDER BY a/b", "U-sort-key-lazy"),
        ("SELECT rand(7) FROM t", "U-seed-source"),
        ("SELECT rand(7) FROM (SELECT * FROM t ORDER BY a)", "U-seed-source"),
        ("SELECT rand() FROM t", "U-draw-scan"),
        ("SELECT uuid() FROM t", "U-draw-scan"),
    ] {
        error(compile(&path, None, sql), id);
    }
    for (sql, n) in [
        ("SELECT a,b FROM t LIMIT 2", 2),
        ("SELECT a FROM t OFFSET 1", 3),
        ("SELECT a FROM t LIMIT 1 OFFSET 1", 1),
        ("SELECT a/b FROM t WHERE b<>0 LIMIT 2", 2),
        ("SELECT a/b FROM t", 4),
        ("SELECT rand(7) FROM t LIMIT 0", 0),
    ] {
        let q = compile(&path, None, sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert!(!q.envelope.nodes.iter().any(|n| matches!(n, goose_plan::PlanNode::Sort { .. })));
        assert_eq!(run(q).unwrap().iter().map(|b| b.num_rows()).sum::<usize>(), n);
    }
    let sorted = query(&path, "SELECT a FROM t ORDER BY a LIMIT 3").unwrap();
    assert_eq!(sorted[0].column(0).as_primitive::<Int32Type>().values().as_ref(), &[1, 1, 3]);
}

#[test]
fn reject_unsupported_physical_and_logical_types() {
    let dir = Temp::new();
    let path = dir.path("bad");
    for def in [
        "required int64 x (TIMESTAMP(MICROS,false));",
        "required int64 x (TIMESTAMP(MILLIS,false));",
        "required int64 x (TIMESTAMP(NANOS,true));",
        "required int32 x (INTEGER(8,false));",
        "required int32 x (INTEGER(16,false));",
        "required int32 x (INTEGER(32,false));",
        "required int64 x (INTEGER(64,false));",
        "required int32 x (TIME(MILLIS,true));",
        "required fixed_len_byte_array(16) x (UUID);",
        "required fixed_len_byte_array(2) x (FLOAT16);",
        "required binary x (ENUM);",
        "required binary x (JSON);",
        "required binary x (BSON);",
        "optional int32 x (UNKNOWN);",
        "required binary x (DECIMAL(39,1));",
        "repeated int32 x;",
        "optional group x { required int32 y; }",
        "optional group x (LIST) { repeated group list { optional int32 element; } }",
        "optional group x (MAP) { repeated group key_value { required binary key (UTF8); optional int32 value; } }",
        "optional group x (VARIANT) { required binary metadata; required binary value; }",
    ] {
        writer(&path, message(def), vec![]).close().unwrap();
        error(bind(&path, None, "SELECT * FROM t"), "U-parquet-type");
    }
}

#[test]
fn footer_metadata_and_conf_are_authoritative() {
    let dir = Temp::new();
    let path = dir.path("meta");
    let key = "org.apache.spark.sql.parquet.row.metadata";
    let write = |k: &str, v: &str| {
        writer(&path, message("required int32 a;"), vec![KeyValue::new(k.into(), v.to_owned())])
            .close()
            .unwrap();
    };
    for k in ["org.apache.spark.legacyDateTime", "org.apache.spark.legacyINT96"] {
        write(k, "");
        error(bind(&path, None, "SELECT * FROM t"), "U-parquet-legacy-datetime");
    }
    let good = r#"{"type":"struct","fields":[{"name":"a","type":"integer","nullable":false,"metadata":{}}]}"#;
    for bad in [
        "bad json".into(),
        good.replace("integer", "long"),
        good.replace("\"a\"", "\"A\""),
        good.replace("{}", r#"{"comment":"char(5)"}"#),
    ] {
        write(key, &bad);
        error(bind(&path, Some("a int"), "SELECT * FROM t"), "U-parquet-type");
    }
    write(key, good);
    let server = test_server();
    let sess = server.session("conf").unwrap();
    for (k, v) in [
        ("caseSensitive", "true"),
        ("parquet.int96AsTimestamp", "false"),
        ("parquet.binaryAsString", "true"),
        ("parquet.datetimeRebaseModeInRead", "LEGACY"),
        ("parquet.int96RebaseModeInRead", "invalid"),
    ] {
        let key = format!("spark.sql.{k}");
        sess.conf.lock().unwrap().insert(key.clone(), v.into());
        error(read::tests::bind_relation(&sess, relation(source(&path, None))), "U-parquet-conf");
        sess.conf.lock().unwrap().remove(&key);
    }
    for option in ["mergeSchema", "pathGlobFilter", "recursiveFileLookup", "datetimeRebaseMode"] {
        let mut d = source(&path, None);
        d.options.insert(option.into(), "true".into());
        error(read::tests::bind_relation(&sess, relation(d)), "U-parquet-option");
    }
    for format in [None, Some("".into())] {
        let mut d = source(&path, None);
        d.format = format;
        sess.conf.lock().unwrap().insert("spark.sql.sources.default".into(), "PARQUET".into());
        assert!(read::tests::bind_relation(&sess, relation(d.clone())).unwrap().plan.output[0].nullable);
        sess.conf.lock().unwrap().insert("spark.sql.sources.default".into(), "orc".into());
        error(read::tests::bind_relation(&sess, relation(d)), "U-format");
    }
}

#[test]
fn union_alignment_missing_columns_and_case_collisions() {
    let dir = Temp::new();
    let one = dir.path("one");
    let two = dir.path("two");
    let both = "required int32 a; required int32 b;";
    ints(&one, both, &[&[11], &[12]]);
    ints(&two, both, &[&[21], &[22]]);
    let q = compile(&dir.0, None, "SELECT * FROM t ORDER BY a").unwrap();
    let parquet_locations: usize = q
        .envelope
        .scans
        .iter()
        .map(|s| match s {
            goose_plan::ScanBinding::ParquetFiles { locations } => locations.len(),
            _ => 0,
        })
        .sum();
    assert_eq!(parquet_locations, 2);
    let batches = run(q).unwrap();
    assert_eq!(batches[0].column(0).as_primitive::<Int32Type>().values().as_ref(), &[11, 21]);
    assert_eq!(query(&dir.0, "SELECT 1 FROM t").unwrap().iter().map(|b| b.num_rows()).sum::<usize>(), 2);
    for columns in [
        "required int32 b; required int32 a;",
        "required int32 A; required int32 b;",
        "required int64 a; required int32 b;",
        "required int32 other;",
    ] {
        writer(&two, message(columns), vec![]).close().unwrap();
        error(bind(&dir.0, None, "SELECT * FROM t"), "U-parquet-schema-merge");
    }
    ints(&two, "required int32 A; required int32 extra;", &[&[21], &[99]]);
    let q = compile(&dir.0, Some("B int, A int, absent binary"), "SELECT * FROM t ORDER BY A").unwrap();
    let b = &run(q).unwrap()[0];
    assert_eq!(b.schema().field(0).name(), "B");
    assert_eq!(b.column(0).as_primitive::<Int32Type>().iter().collect::<Vec<_>>(), [Some(12), None]);
    assert_eq!(b.column(1).as_primitive::<Int32Type>().values().as_ref(), &[11, 21]);
    assert_eq!(b.column(2).null_count(), 2);
    error(bind(&dir.0, Some("a long"), "SELECT * FROM t"), "U-parquet-schema-cast");
    // No scan row-anchor gate needed on goose-plan v2: non-empty scan raises DIVIDE_BY_ZERO.
    let q = compile(&dir.0, Some("b int"), "SELECT 1 DIV 0 FROM t").unwrap();
    error(run(q), "DIVIDE_BY_ZERO");
    let q = compile(&dir.0, Some("missing int, b int, a int"), "SELECT 1 DIV 0 FROM t").unwrap();
    error(run(q), "DIVIDE_BY_ZERO");
    ints(&two, "required int32 A; required int32 a;", &[&[21], &[22]]);
    for ddl in [None, Some("a int")] {
        error(bind(&two, ddl, "SELECT * FROM t"), "U-case-collision");
    }
}

#[test]
fn scans_at_the_file_cap_preserve_duplicate_rows() {
    let dir = Temp::new();
    let first = dir.path("0");
    ints(&first, "required int32 a;", &[&[7]]);
    for i in 1..128 {
        fs::copy(&first, dir.path(&i.to_string())).unwrap();
    }
    let data = query(&dir.0, "SELECT a FROM t").unwrap();
    assert_eq!(data.iter().map(|b| b.num_rows()).sum::<usize>(), 128);
    for b in data {
        assert!(b.column(0).as_primitive::<Int32Type>().iter().all(|a| a == Some(7)));
    }
}

#[test]
fn missing_scalars_are_typed_nulls_even_without_a_live_file_column() {
    let dir = Temp::new();
    let path = dir.path("data");
    ints(&path, "required int32 extra;", &[&[1, 2]]);
    let ddl = "a boolean, b tinyint, c smallint, d int, e bigint, f float, g double,
               h decimal(38,4), i string, j binary, k date, l timestamp";
    let q = compile(&path, Some(ddl), "SELECT * FROM t").unwrap();
    let b = &run(q).unwrap()[0];
    assert_eq!((b.num_columns(), b.num_rows()), (12, 2));
    assert!(b.columns().iter().all(|c| c.null_count() == 2));
}

#[test]
fn names_and_paths_are_quoted_as_single_tokens() {
    use parquet::basic::{Repetition, Type as P};
    let dir = Temp::new();
    let path = dir.path("space '); SELECT 0; --.parquet");
    let names = ["select", "two words", r#"a"; SELECT 1; --"#, "single'quote"];
    let fields = names
        .iter()
        .map(|name| {
            Arc::new(
                Type::primitive_type_builder(*name, P::INT32)
                    .with_repetition(Repetition::REQUIRED)
                    .build()
                    .unwrap(),
            )
        })
        .collect();
    let mut w = writer(&path, Type::group_type_builder("test").with_fields(fields).build().unwrap(), vec![]);
    let mut group = w.next_row_group().unwrap();
    for i in 0..names.len() {
        let mut col = group.next_column().unwrap().unwrap();
        col.typed::<parquet::data_type::Int32Type>().write_batch(&[i as i32], None, None).unwrap();
        col.close().unwrap();
    }
    group.close().unwrap();
    w.close().unwrap();
    let b = &query(&path, "SELECT * FROM t").unwrap()[0];
    for (i, n) in names.iter().enumerate() {
        assert_eq!(b.schema().field(i).name(), n);
        assert_eq!(b.column(i).as_primitive::<Int32Type>().value(0), i as i32);
    }
}

#[test]
fn corrupt_footer_disappearance_and_unproved_engine_failure_are_distinct() {
    let dir = Temp::new();
    let path = dir.path("data");
    fs::write(&path, b"bad").unwrap();
    for ddl in [None, Some("a int")] {
        error(bind(&path, ddl, "SELECT * FROM t"), "FAILED_READ_FILE.CANNOT_READ_FILE_FOOTER");
    }
    ints(&path, "required int32 a;", &[&[1]]);
    let mut q = compile(&path, None, "SELECT * FROM t").unwrap();
    q.physical[0] = goose_dataframe::internal::DataType::Boolean;
    error(run(q), "U-scan-runtime");
    // Overwrite the first page header only. The footer remains readable.
    let mut bytes = fs::read(&path).unwrap();
    bytes[4..8].fill(0);
    fs::write(&path, bytes).unwrap();
    let q = compile(&path, None, "SELECT * FROM t").unwrap();
    error(run(q), "U-scan-runtime");
    let q = compile(&path, None, "SELECT * FROM t").unwrap();
    fs::remove_file(&path).unwrap();
    let e = error(run(q), "FAILED_READ_FILE.FILE_NOT_EXIST");
    assert!(e.message().contains(&format!("file:{}", path.display())));
}

#[test]
fn live_nullable_anchor_is_preferred_and_binary_is_never_an_anchor() {
    let dir = Temp::new();
    let path = dir.path("part");
    let mut w = writer(&path, message("required int32 a; optional int32 b;"), vec![]);
    let mut group = w.next_row_group().unwrap();
    let mut col = group.next_column().unwrap().unwrap();
    col.typed::<parquet::data_type::Int32Type>().write_batch(&[1], None, None).unwrap();
    col.close().unwrap();
    let mut col = group.next_column().unwrap().unwrap();
    col.typed::<parquet::data_type::Int32Type>().write_batch(&[], Some(&[0]), None).unwrap();
    col.close().unwrap();
    group.close().unwrap();
    w.close().unwrap();
    let q = compile(&path, None, "SELECT b, 1 DIV 0 FROM t").unwrap();
    error(run(q), "DIVIDE_BY_ZERO");
    writer(&path, message("required binary x;"), vec![]).close().unwrap();
    // Empty Parquet file never constant-folds spark.raise_error (returns 0 rows).
    let q = compile(&path, None, "SELECT 1 DIV 0 FROM t").unwrap();
    assert_eq!(run(q).unwrap().iter().map(|b| b.num_rows()).sum::<usize>(), 0);
    let q = compile(&path, None, "SELECT raise_error('boom') FROM t").unwrap();
    assert_eq!(run(q).unwrap().iter().map(|b| b.num_rows()).sum::<usize>(), 0);
    assert_eq!(query(&path, "SELECT 1 FROM t").unwrap()[0].num_rows(), 0);

    // Non-empty Parquet file raises USER_RAISED_EXCEPTION; filtered 0-row scan returns 0 rows.
    let ne_path = dir.path("nonempty.parquet");
    ints(&ne_path, "required int32 a;", &[&[1, 2]]);
    let q = compile(&ne_path, None, "SELECT raise_error('boom') FROM t").unwrap();
    let e = error(run(q), "USER_RAISED_EXCEPTION");
    assert!(e.message().contains("boom"), "{e}");
    let q = compile(&ne_path, None, "SELECT raise_error('boom') FROM t WHERE a > 100").unwrap();
    assert_eq!(run(q).unwrap().iter().map(|b| b.num_rows()).sum::<usize>(), 0);

    // Multi-file scan combining an empty Parquet file with a non-empty Parquet file still raises
    // on the non-empty member without constant-folding or eliding the scan.
    let multi_dir = dir.path("multi_raise");
    fs::create_dir(&multi_dir).unwrap();
    writer(&multi_dir.join("00_empty.parquet"), message("required int32 a;"), vec![])
        .close()
        .unwrap();
    ints(&multi_dir.join("01_nonempty.parquet"), "required int32 a;", &[&[7]]);
    let q = compile(&multi_dir, None, "SELECT raise_error('boom') FROM t").unwrap();
    let e = error(run(q), "USER_RAISED_EXCEPTION");
    assert!(e.message().contains("boom"), "{e}");

    // Float MIN/MAX on an unbounded Parquet scan is admitted and executes cleanly.
    let fpath = dir.path("floats.parquet");
    let mut fw = writer(&fpath, message("required double v;"), vec![]);
    let mut fg = fw.next_row_group().unwrap();
    let mut fc = fg.next_column().unwrap().unwrap();
    fc.typed::<parquet::data_type::DoubleType>()
        .write_batch(&[3.5, -0.0, 0.0, -2.25], None, None)
        .unwrap();
    fc.close().unwrap();
    fg.close().unwrap();
    fw.close().unwrap();
    let fb = query(&fpath, "SELECT MIN(v), MAX(v) FROM t").unwrap();
    assert_eq!(fb[0].column(0).as_primitive::<arrow_array::types::Float64Type>().value(0), -2.25);
    assert_eq!(fb[0].column(1).as_primitive::<arrow_array::types::Float64Type>().value(0), 3.5);
}

#[tokio::test]
async fn connect_reader_uses_the_same_schema_for_analysis_and_ipc() {
    use crate::{SparkConnectService, areq, aresp};
    use tokio_stream::StreamExt;
    use tonic::Request;
    let dir = Temp::new();
    ints(&dir.path("one"), "required int32 a;", &[&[11, 12]]);
    ints(&dir.path("two"), "required int32 a;", &[&[13]]);
    let mut d = source(&dir.path("one"), None);
    d.paths.push(dir.path("two").display().to_string());
    d.format = Some(String::new());
    let server = test_server();
    let plan = pb::Plan { op_type: Some(pb::plan::OpType::Root(relation(d))) };
    let response = server
        .analyze_plan(Request::new(pb::AnalyzePlanRequest {
            session_id: "scan".into(),
            analyze: Some(areq::Analyze::Schema(areq::Schema { plan: Some(plan.clone()) })),
            ..Default::default()
        }))
        .await
        .unwrap()
        .into_inner();
    let Some(aresp::Result::Schema(schema)) = response.result else { panic!() };
    let mut stream = server
        .execute_plan(Request::new(pb::ExecutePlanRequest {
            session_id: "scan".into(),
            plan: Some(plan),
            ..Default::default()
        }))
        .await
        .unwrap()
        .into_inner();
    let mut data = vec![];
    loop {
        match stream.next().await.unwrap().unwrap().response_type.unwrap() {
            pb::execute_plan_response::ResponseType::ArrowBatch(b) => {
                let reader = StreamReader::try_new(b.data.as_slice(), None).unwrap();
                assert_eq!(
                    crate::spark_struct(reader.schema().fields()).unwrap(),
                    *schema.schema.as_ref().unwrap()
                );
                for batch in reader {
                    data.extend_from_slice(batch.unwrap().column(0).as_primitive::<Int32Type>().values());
                }
            }
            pb::execute_plan_response::ResponseType::ResultComplete(_) => break,
            _ => panic!("unexpected scan response"),
        }
    }
    assert!(stream.next().await.is_none());
    data.sort();
    assert_eq!(data, [11, 12, 13]);
}

#[tokio::test]
async fn file_show_takes_one_extra_row_after_demand_checks() {
    use crate::SparkConnectService;
    use tokio_stream::StreamExt;
    use tonic::Request;

    let dir = Temp::new();
    let path = dir.path("part");
    ints(&path, "required int32 a; required int32 b;", &[&[3, 3], &[2, 2]]);
    let server = test_server();
    let preview = |expr: Option<&str>, guard: bool, vertical: bool| {
        let mut input = relation(source(&path, None));
        let sql = |expression: &str| pb::Expression {
            expr_type: Some(pb::expression::ExprType::ExpressionString(pb::expression::ExpressionString {
                expression: expression.into(),
            })),
            ..Default::default()
        };
        if guard {
            input = pb::Relation {
                rel_type: Some(pb::relation::RelType::Filter(Box::new(pb::Filter {
                    input: Some(Box::new(input)),
                    condition: Some(sql("b != 0")),
                }))),
                ..Default::default()
            };
        }
        if let Some(expr) = expr {
            input = pb::Relation {
                rel_type: Some(pb::relation::RelType::Project(Box::new(pb::Project {
                    input: Some(Box::new(input)),
                    expressions: vec![sql(expr)],
                }))),
                ..Default::default()
            };
        }
        let show = pb::ShowString { input: Some(Box::new(input)), num_rows: 1, truncate: 20, vertical };
        let rel = pb::Relation {
            rel_type: Some(pb::relation::RelType::ShowString(Box::new(show))),
            ..Default::default()
        };
        let plan = pb::Plan { op_type: Some(pb::plan::OpType::Root(rel)) };
        let server = &server;
        async move {
            let mut responses = server
                .execute_plan(Request::new(pb::ExecutePlanRequest {
                    session_id: "preview".into(),
                    plan: Some(plan),
                    ..Default::default()
                }))
                .await?
                .into_inner();
            let response = responses.next().await.unwrap()?;
            let Some(pb::execute_plan_response::ResponseType::ArrowBatch(arrow)) = response.response_type
            else {
                panic!()
            };
            let mut reader = StreamReader::try_new(arrow.data.as_slice(), None).unwrap();
            assert_eq!(reader.schema().field(0).name(), "show_string");
            let batch = reader.next().unwrap().unwrap();
            assert_eq!(batch.num_rows(), 1);
            assert!(reader.next().is_none());
            let text = batch.column(0).as_string::<i32>().value(0).to_string();
            assert!(matches!(
                responses.next().await.unwrap()?.response_type,
                Some(pb::execute_plan_response::ResponseType::ResultComplete(_))
            ));
            assert!(responses.next().await.is_none());
            Ok::<_, Status>(text)
        }
    };
    error(preview(Some("a/b"), false, false).await, "U-peer-limit");
    assert_eq!(
        preview(None, false, false).await.unwrap(),
        "+---+---+\n|  a|  b|\n+---+---+\n|  3|  2|\n+---+---+\nonly showing top 1 row"
    );
    let shown = preview(Some("a/b"), true, true).await.unwrap();
    assert!(shown.contains("-RECORD 0") && shown.contains(" | 1.5 "), "{shown}");
}

#[test]
fn consecutive_nullable_filters_preserve_inner_division_demand() {
    let dir = Temp::new();
    let path = dir.path("nullable.parquet");
    let sql = "SELECT * FROM (SELECT * FROM t WHERE 10 DIV k > 0) WHERE v > 0";
    for k in [2, 0] {
        let mut w = writer(&path, message("optional int32 k; optional int32 v;"), vec![]);
        let mut group = w.next_row_group().unwrap();
        for (values, levels) in [([2, k, 2], [1, 1, 1, 0]), ([40, -1, 10], [1, 1, 0, 1])] {
            let mut col = group.next_column().unwrap().unwrap();
            col.typed::<parquet::data_type::Int32Type>().write_batch(&values, Some(&levels), None).unwrap();
            col.close().unwrap();
        }
        group.close().unwrap();
        w.close().unwrap();
        if k == 0 {
            // The outer predicate would hide the zero if pushed below the first filter.
            error(query(&path, sql), "DIVIDE_BY_ZERO");
        } else {
            let rows = query(&path, sql).unwrap();
            assert_eq!(rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
            assert_eq!(rows[0].column(0).as_primitive::<Int32Type>().value(0), 2);
            assert_eq!(rows[0].column(1).as_primitive::<Int32Type>().value(0), 40);
        }
    }
}

#[test]
fn repeated_roots_and_overlapping_globs_preserve_every_scan() {
    let dir = Temp::new();
    let a = dir.path("a.parquet");
    let b = dir.path("b.parquet");
    ints(&a, "required int32 x;", &[&[1]]);
    ints(&b, "required int32 x;", &[&[2]]);
    for (roots, expected) in [
        (vec![&a, &a], vec![1, 1]),
        (vec![&b, &dir.0], vec![2, 1, 2]),
        (vec![&dir.path("*.parquet"), &dir.path("a*")], vec![1, 2, 1]),
    ] {
        let mut d = source(&a, None);
        d.paths = roots.iter().map(|p| p.display().to_string()).collect();
        let files = list_files(&d.paths, None).unwrap();
        assert_eq!(
            files.iter().map(|f| &f.listed).collect::<Vec<_>>(),
            expected.iter().map(|&i| if i == 1 { &a } else { &b }).collect::<Vec<_>>()
        );
        let plan = from_proto::plan_with_default(&relation(d), "parquet").unwrap();
        let q = lower_plan::compile_embedded(
            read::tests::bind(plan, &HashMap::new()).unwrap(),
            &AtomicBool::new(false),
        )
        .unwrap();
        let mut values: Vec<_> = run(q)
            .unwrap()
            .iter()
            .flat_map(|b| b.column(0).as_primitive::<Int32Type>().values().iter().copied())
            .collect();
        values.sort();
        let mut expected = expected;
        expected.sort();
        assert_eq!(values, expected);
    }
    error(list_files(&vec![a.display().to_string(); 129], None), "U-scan-files");
}

#[test]
fn hidden_listing_roots_and_streaming_logs() {
    let dir = Temp::new();
    for hidden in [".batch", "_batch"] {
        let batch = dir.path(hidden);
        fs::create_dir(&batch).unwrap();
        ints(&batch.join("data"), "required int32 x;", &[&[7]]);
        fs::write(batch.join("_hidden"), b"ignored").unwrap();
        assert_eq!(query(&batch, "SELECT * FROM t").unwrap()[0].num_rows(), 1);
        error(query(&batch.join("_hidden"), "SELECT * FROM t"), "UNABLE_TO_INFER_SCHEMA");
    }
    error(query(&dir.0, "SELECT * FROM t"), "UNABLE_TO_INFER_SCHEMA");
    ints(&dir.path("uncommitted"), "required int32 x;", &[&[5]]);
    fs::create_dir(dir.path("_spark_metadata")).unwrap();
    for schema in [None, Some("x int")] {
        error(bind(&dir.0, schema, "SELECT * FROM t"), "U-parquet-summary");
    }
}

#[cfg(unix)]
#[test]
fn listed_symlinks_keep_lexical_identity_and_hidden_links_are_not_followed() {
    use std::os::unix::fs::symlink;
    let dir = Temp::new();
    let root = dir.path("data");
    fs::create_dir(&root).unwrap();
    ints(&root.join("part"), "required int32 x;", &[&[7]]);
    symlink("part", root.join("alias")).unwrap();
    symlink("missing", root.join(".#foo")).unwrap();
    symlink(&dir.0, root.join("_SUCCESS")).unwrap();
    let files = list_files(&[root.display().to_string()], Some(&root)).unwrap();
    assert_eq!(files.len(), 2);
    assert_eq!(files[0].path, files[1].path);
    assert_ne!(files[0].listed, files[1].listed);
    assert_eq!(query(&root, "SELECT x FROM t").unwrap().iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
    let q = compile(&root, None, "SELECT * FROM t").unwrap();
    fs::remove_file(root.join("alias")).unwrap();
    ints(&dir.path("other"), "required int32 x;", &[&[8]]);
    symlink(dir.path("other"), root.join("alias")).unwrap();
    error(run(q), "U-scan-runtime");
}

#[test]
fn binding_reuses_discovery_without_reopening_the_file() {
    use crate::{
        analyze,
        backend::{Operation, discover_embedded},
        sources,
        tests::block_on,
    };

    let dir = Temp::new();
    let path = dir.path("part");
    ints(&path, "required int32 a;", &[&[1]]);
    let plan = from_proto::plan_with_default(&relation(source(&path, None)), "parquet").unwrap();
    let op = Operation::new(HashMap::new()).unwrap();
    let requests = sources::collect(&plan, &op.conf.settings);
    let evidence = block_on(discover_embedded(&op, requests));
    fs::remove_file(&path).unwrap();
    let bind = || analyze::analyze(plan.clone(), &op.conf, &evidence).unwrap();
    let read = bind();
    assert_eq!(read.plan, bind().plan);
    assert_eq!(read.plan.output[0].name, "a");
    let q = lower_plan::compile_embedded(read, &AtomicBool::new(false)).unwrap();
    error(run(q), "FAILED_READ_FILE.FILE_NOT_EXIST");
}

#[test]
fn execution_guards_retain_the_listing_and_recheck_on_native_errors() {
    use crate::backend::ExecutionGuard;
    let dir = Temp::new();
    let path = dir.path("part");
    ints(&path, "required int32 a;", &[&[1]]);
    let mut q = compile(&path, None, "SELECT a FROM t").unwrap();
    let listed = list_files(&[path.display().to_string()], None).unwrap();
    assert!(q.local_scans > 0);
    assert_eq!(q.guards, [ExecutionGuard::LocalFileFingerprint(listed[0].clone())]);
    let failure =
        || crate::backend::arrow_failure(&q, arrow_schema::ArrowError::ExternalError("producer".into()));
    assert!(failure().message().contains("[U-scan-runtime]"));
    fs::remove_file(&path).unwrap();
    let missing = failure();
    assert!(missing.message().contains("[FAILED_READ_FILE.FILE_NOT_EXIST]"));
    // A missing input takes precedence even over an invalid plan envelope.
    q.envelope.nodes.clear();
    let start = error(run(q), "FAILED_READ_FILE.FILE_NOT_EXIST");
    crate::errors::tests::assert_same_error(start, missing);
    let empty = compile(&dir.0, Some("a int"), "SELECT * FROM t").unwrap();
    assert!(empty.local_scans == 0 && empty.guards.is_empty());
}

#[test]
fn changed_files_are_rejected_before_engine_binding() {
    let dir = Temp::new();
    let path = dir.path("part");
    let replacement = dir.path("replacement");
    ints(&path, "required int32 a;", &[&[1]]);
    let q = compile(&path, Some("a int, b int"), "SELECT * FROM t").unwrap();
    ints(&path, "required int32 a; required int32 b;", &[&[1], &[2]]);
    error(run(q), "U-scan-runtime");
    let q = compile(&path, None, "SELECT * FROM t").unwrap();
    ints(&replacement, "required int32 a;", &[&[2]]);
    fs::rename(&replacement, &path).unwrap();
    error(run(q), "U-scan-runtime");
    #[cfg(unix)]
    {
        // Identical length and mtime leave inode identity as the only witness.
        let q = compile(&path, None, "SELECT * FROM t").unwrap();
        let modified = path.metadata().unwrap().modified().unwrap();
        fs::copy(&path, &replacement).unwrap();
        File::options().write(true).open(&replacement).unwrap().set_modified(modified).unwrap();
        assert_eq!(replacement.metadata().unwrap().modified().unwrap(), modified);
        fs::rename(&replacement, &path).unwrap();
        error(run(q), "U-scan-runtime");
    }
    let q = compile(&path, None, "SELECT * FROM t").unwrap();
    fs::rename(&path, &replacement).unwrap();
    fs::create_dir(&path).unwrap();
    fs::rename(&replacement, path.join("child")).unwrap();
    error(run(q), "U-scan-runtime");
}

#[test]
fn literal_hive_segment_cannot_override_a_physical_column() {
    let dir = Temp::new();
    fs::create_dir(dir.path("p=1")).unwrap();
    let file = dir.path("p=1/f.parquet");
    ints(&file, "required int32 p;", &[&[99]]);
    let b = &query(&file, "SELECT p FROM t").unwrap()[0];
    assert_eq!(b.column(0).as_primitive::<Int32Type>().value(0), 99);
}

#[test]
fn int96_is_an_instant_in_session_calendar_expressions() {
    let dir = Temp::new();
    let file = dir.path("instants");
    let mut w = writer(&file, message("required int96 ts;"), vec![]);
    let mut group = w.next_row_group().unwrap();
    let mut col = group.next_column().unwrap().unwrap();
    let mut epoch = Int96::new();
    epoch.set_data(0, 0, 2_440_588);
    col.typed::<parquet::data_type::Int96Type>().write_batch(&[epoch], None, None).unwrap();
    col.close().unwrap();
    group.close().unwrap();
    w.close().unwrap();
    let sql = "SELECT ts, hour(ts), CAST(ts AS DATE) FROM t";
    for (zone, hour, day) in [("America/Los_Angeles", 16, -1), ("UTC", 0, 0), ("+05:30", 5, 0)] {
        let conf = HashMap::from([("spark.sql.session.timeZone".into(), zone.into())]);
        let r = bind_conf(&file, None, sql, &conf).unwrap();
        let q = lower_plan::compile_embedded(r, &AtomicBool::new(false)).unwrap();
        assert_eq!(q.physical[0], goose_dataframe::internal::DataType::TimestampMicros);
        let b = &run(q).unwrap()[0];
        assert_eq!(b.column(0).as_primitive::<TimestampMicrosecondType>().value(0), 0);
        assert_eq!(b.column(1).as_primitive::<Int32Type>().value(0), hour, "{zone}");
        assert_eq!(b.column(2).as_primitive::<Date32Type>().value(0), day, "{zone}");
    }
}

#[test]
fn floating_division_guards_exclude_both_zeros_but_allow_nan() {
    let dir = Temp::new();
    let file = dir.path("floats");
    let mut w = writer(&file, message("required float f; required double d;"), vec![]);
    let mut group = w.next_row_group().unwrap();
    let mut col = group.next_column().unwrap().unwrap();
    col.typed::<parquet::data_type::FloatType>().write_batch(&[0., -0., 2., f32::NAN], None, None).unwrap();
    col.close().unwrap();
    let mut col = group.next_column().unwrap().unwrap();
    col.typed::<parquet::data_type::DoubleType>().write_batch(&[0., -0., 2., f64::NAN], None, None).unwrap();
    col.close().unwrap();
    group.close().unwrap();
    w.close().unwrap();
    for field in ["f", "d"] {
        for predicate in [
            format!("{field} != 0"),
            format!("{field} != 0.0"),
            format!("0e0 <> {field}"),
            format!("{field} != -0e0"),
        ] {
            let sql = format!("SELECT 10 / {field} FROM t WHERE {predicate} LIMIT 10");
            let rows = query(&file, &sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
            let v = rows[0].column(0).as_primitive::<Float64Type>();
            assert_eq!(v.len(), 2);
            assert_eq!(v.value(0), 5.);
            assert!(v.value(1).is_nan());
        }
        for predicate in [format!("{field} != 1.0"), format!("{field} = 0"), format!("{field} != 0 OR d = 0")]
        {
            error(
                compile(&file, None, &format!("SELECT 10 / {field} FROM t WHERE {predicate} LIMIT 10")),
                "U-peer-limit",
            );
        }
    }
}

#[test]
fn spark_writer_version_rebase_thresholds() {
    let dir = Temp::new();
    let file = dir.path("version");
    for (column, version, legacy) in [
        ("int32 d (DATE)", "2.4.8", true),
        ("int64 ts (TIMESTAMP(MILLIS,true))", "2.2.1", true),
        ("int64 ts (TIMESTAMP(MICROS,true))", "3.0.0", false),
        ("int96 ts", "3.0.9", true),
        ("int96 ts", "3.1.0", false),
        ("int96 ts", "3.10.0", false),
        ("int96 ts", "10.0.0", true),
    ] {
        writer(
            &file,
            message(&format!("required {column};")),
            vec![KeyValue::new("org.apache.spark.version".into(), version.to_owned())],
        )
        .close()
        .unwrap();
        let r = bind(&file, None, "SELECT * FROM t");
        if legacy {
            error(r, "U-parquet-legacy-datetime");
        } else {
            r.unwrap();
        }
    }
}

#[test]
fn rebase_modes_are_file_specific_and_checked_through_wrappers() {
    let dir = Temp::new();
    let file = dir.path("part");
    ints(&file, "required int32 a;", &[&[1]]);
    let sql = "SELECT * FROM (SELECT a FROM t WHERE a > 0) t2 ORDER BY a LIMIT 1";
    for mode in ["datetime", "int96"] {
        let key = format!("spark.sql.parquet.{mode}RebaseModeInRead");
        assert_eq!(crate::default_conf()[&key], "CORRECTED");
        for value in ["EXCEPTION", "corrected", "LEGACY", "other"] {
            let conf = HashMap::from([(key.clone(), value.into())]);
            let r = bind_conf(&file, None, sql, &conf);
            if matches!(value, "LEGACY" | "other") {
                error(r, "U-parquet-conf");
            } else {
                r.unwrap();
            }
            read::tests::bind(from_sql::parse_query("SELECT id FROM range(1)").unwrap(), &conf).unwrap();
        }
    }
}

#[test]
fn parquet_aliases_references_and_with_column_require_ascii_names() {
    use crate::ir::{Expr, Literal, Plan};

    let dir = Temp::new();
    let file = dir.path("part");
    ints(&file, "required int32 k;", &[&[1]]);
    let df = from_proto::plan_with_default(&relation(source(&file, None)), "parquet").unwrap();
    let with_column = |input, name: &str| {
        let expr = Box::new(Expr::Literal(Literal::Int(7)));
        let plan = Plan::new(Node::WithColumns {
            input: Box::new(input),
            exprs: vec![Expr::Alias { expr, name: name.into() }],
        });
        read::tests::bind(plan, &HashMap::new())
    };
    error(with_column(df.clone(), "\u{212a}"), "U-case-collision");
    let mut projected = from_sql::parse_query("SELECT k AS `É` FROM t").unwrap();
    let Node::Project { input, .. } = &mut projected.node else { panic!() };
    *input = Some(Box::new(df.clone()));
    error(with_column(projected, "é"), "U-case-collision");
    error(bind(&file, None, "SELECT `\u{212a}` FROM t"), "U-case-collision");
    error(bind(&file, None, "SELECT k AS `É` FROM t"), "U-case-collision");
    let replaced = with_column(df, "K").unwrap();
    assert_eq!(replaced.plan.output.len(), 1);
    assert_eq!(replaced.plan.output[0].name, "K");
}

#[test]
fn explicit_schema_and_physical_names_are_checked_before_projection() {
    let dir = Temp::new();
    let file = dir.path("part");
    ints(&file, "required int32 a;", &[&[1]]);
    let sql = "SELECT * FROM t";
    for ddl in [
        "a int, v char(1)",
        "a int, v VARCHAR(9)",
        "a int COMMENT 'data'",
        "string",
        "array<int>",
        "a int, b timestamp_ntz",
        "missing map<string,int>",
        "_Tmp_metadata_row_index int",
        "é int",
        r#""integer""#,
        r#"{"type":"struct","fields":[{"name":"v","type":"integer","nullable":true,"metadata":{"EXISTS_DEFAULT":"7"}}]}"#,
        r#"{"type":"struct","fields":[{"name":"v","type":"string","nullable":true,"metadata":{"__COLLATIONS":{}}}]}"#,
        r#"{"type":"struct","fields":[{"name":"v","type":"varchar(4)","nullable":true,"metadata":{}}]}"#,
    ] {
        error(bind(&file, Some(ddl), sql), "U-parquet-type");
    }
    for name in ["_tmp_metadata_row_index", "_Tmp_Metadata_Row_Index", "É"] {
        ints(&file, &format!("required int32 {name};"), &[&[1]]);
        error(bind(&file, Some("a int"), sql), "U-parquet-type");
        error(bind(&file, None, sql), "U-parquet-type");
    }
    writer(&file, message("required fixed_len_byte_array(17) d (DECIMAL(38,4));"), vec![]).close().unwrap();
    error(bind(&file, None, sql), "U-parquet-type");
    error(bind(&dir.path("missing"), Some("a int, A int"), sql), "PATH_NOT_FOUND");
    for option in [false, true] {
        let mut d = source(&file, None);
        d.paths.clear();
        if option {
            d.options.insert("path".into(), file.display().to_string());
        }
        let sess = test_server().session("options").unwrap();
        error(read::tests::bind_relation(&sess, relation(d)), "U-parquet-option");
    }
}

#[cfg(unix)]
#[test]
fn configured_root_is_enforced_during_binding() {
    // Isolate the process environment from the rest of the parallel test suite.
    if let Some(path) = std::env::var_os("GC_TEST_OUTSIDE_FILE") {
        error(bind(Path::new(&path), None, "SELECT * FROM t"), "U-source-root");
        return;
    }
    let dir = Temp::new();
    let root = dir.path("root");
    fs::create_dir(&root).unwrap();
    ints(&dir.path("outside"), "required int32 x;", &[&[7]]);
    let link = root.join("link");
    std::os::unix::fs::symlink(dir.path("outside"), &link).unwrap();
    let result = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "files::tests::configured_root_is_enforced_during_binding"])
        .env("GOOSE_CONNECT_ROOT", &root)
        .env("GC_TEST_OUTSIDE_FILE", &link)
        .output()
        .unwrap();
    assert!(
        result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
        "{result:?}"
    );
}

#[test]
fn non_file_physical_mismatches_are_internal_errors() {
    let local = crate::ir::Plan::new(Node::LocalRelation {
        data: None,
        schema: Some(vec![crate::ir::Field { name: "i".into(), ty: T::Int, nullable: true }]),
    });
    for plan in [
        from_sql::parse_query("SELECT id FROM range(1)").unwrap(),
        from_sql::parse_query("SELECT * FROM VALUES (1) t(i)").unwrap(),
        local,
    ] {
        let read = read::tests::bind(plan, &HashMap::new()).unwrap();
        let mut q = lower_plan::compile_embedded(read, &AtomicBool::new(false)).unwrap();
        q.physical[0] = goose_dataframe::internal::DataType::Boolean;
        error(run(q), "INTERNAL_ERROR");
    }
}

#[tokio::test]
async fn connect_refusal_metadata_records_the_failing_stage() {
    use crate::SparkConnectService;
    use tokio_stream::StreamExt;
    let dir = Temp::new();
    let path = dir.path("part");
    ints(&path, "required int32 a;", &[&[7]]);
    let mut bytes = fs::read(&path).unwrap();
    bytes[4..8].fill(0);
    fs::write(&path, bytes).unwrap();
    let server = test_server();
    for (ddl, id, phase) in
        [(Some("a string"), "U-parquet-schema-cast", "plan"), (None, "U-scan-runtime", "runtime")]
    {
        let plan = pb::Plan { op_type: Some(pb::plan::OpType::Root(relation(source(&path, ddl)))) };
        let mut stream = server
            .execute_plan(tonic::Request::new(pb::ExecutePlanRequest {
                session_id: "phase".into(),
                plan: Some(plan),
                ..Default::default()
            }))
            .await
            .unwrap()
            .into_inner();
        let status = error(stream.next().await.unwrap(), id);
        assert_eq!(status.metadata().get("goose-phase").unwrap(), phase);
        assert!(stream.next().await.is_none());
    }
}

#[test]
fn parquet_aggregates_use_footer_evidence_and_stage_local_anchors() {
    let dir = Temp::new();
    let path = dir.path("aggregate.parquet");
    fn write_groups(path: &Path, groups: &[([i32; 2], [i64; 2])]) {
        let mut w = writer(path, message("required int32 k; required int64 v;"), vec![]);
        for (keys, values) in groups {
            let mut rg = w.next_row_group().unwrap();
            let mut k = rg.next_column().unwrap().unwrap();
            let Int32ColumnWriter(c) = k.untyped() else { panic!() };
            c.write_batch(keys, None, None).unwrap();
            k.close().unwrap();
            let mut v = rg.next_column().unwrap().unwrap();
            let Int64ColumnWriter(c) = v.untyped() else { panic!() };
            c.write_batch(values, None, None).unwrap();
            v.close().unwrap();
            rg.close().unwrap();
        }
        w.close().unwrap();
    }
    write_groups(&path, &[([1, 2], [10, 20]), ([1, 2], [-2, 21])]);
    let count = compile(&path, None, "SELECT count(*) FROM t").unwrap();
    assert!(count.envelope.scans.iter().any(|s| matches!(s, goose_plan::ScanBinding::ParquetFiles { .. })));
    assert_eq!(run(count).unwrap()[0].column(0).as_primitive::<Int64Type>().value(0), 4);
    let result =
        query(&path, "SELECT k,count(v),min(v),max(v),sum(v),avg(v) FROM t GROUP BY k ORDER BY k").unwrap();
    let b = &result[0];
    assert_eq!(b.column(0).as_primitive::<Int32Type>().values().as_ref(), &[1, 2]);
    for (i, want) in [[2, 2], [-2, 20], [10, 21], [8, 41]].iter().enumerate() {
        assert_eq!(b.column(i + 1).as_primitive::<Int64Type>().values().as_ref(), want);
    }
    assert_eq!(b.column(5).as_primitive::<Float64Type>().values().as_ref(), &[4.0, 20.5]);
    let q = compile(&path, Some("missing int"), "SELECT 1 DIV count(missing) FROM t").unwrap();
    error(run(q), "DIVIDE_BY_ZERO");

    let extra = dir.path("more.parquet");
    write_groups(&extra, &[([1, 2], [i64::MAX, 0])]);
    let bounded = query(&dir.0, "SELECT sum(v) FROM t WHERE v BETWEEN 0 AND 10").unwrap();
    assert_eq!(bounded[0].column(0).as_primitive::<Int64Type>().value(0), 10);
    error(query(&dir.0, "SELECT sum(v) FROM t"), "ARITHMETIC_OVERFLOW");
    let avg = query(&dir.0, "SELECT avg(v) FROM t").unwrap();
    assert_eq!(avg[0].num_rows(), 1);
}

#[test]
fn parquet_unbounded_arithmetic_chains_execute_left_to_right() {
    let dir = Temp::new();
    let path = dir.path("arith.parquet");
    let mut w = writer(
        &path,
        message(
            "required int64 a; required int64 b; required int64 c; \
             required double d1; required double d2; required double d3;",
        ),
        vec![],
    );
    let mut rg = w.next_row_group().unwrap();
    for vals in [[10_i64, -1], [20, i64::MAX], [30, 1]] {
        let mut col = rg.next_column().unwrap().unwrap();
        let Int64ColumnWriter(c) = col.untyped() else { panic!() };
        c.write_batch(&vals, None, None).unwrap();
        col.close().unwrap();
    }
    for vals in [[1.0_f64, 1e16], [2.0, 1.0], [3.0, -1e16]] {
        let mut col = rg.next_column().unwrap().unwrap();
        let DoubleColumnWriter(c) = col.untyped() else { panic!() };
        c.write_batch(&vals, None, None).unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    w.close().unwrap();

    // Unbounded Parquet columns work natively for integral & float chains.
    let res = query(
        &path,
        "SELECT a + b + c, (a + 1) + 2, a * b * c, (d1 + d2) + d3, \
                try_add(try_add(a, b), c), ((d1 + d3) + d2) = (d1 + (d3 + d2)) \
         FROM t WHERE a > 0",
    )
    .unwrap();
    let b = &res[0];
    assert_eq!(b.column(0).as_primitive::<Int64Type>().value(0), 60);
    assert_eq!(b.column(1).as_primitive::<Int64Type>().value(0), 13);
    assert_eq!(b.column(2).as_primitive::<Int64Type>().value(0), 6000);
    assert_eq!(b.column(3).as_primitive::<Float64Type>().value(0), 6.0);
    assert_eq!(b.column(4).as_primitive::<Int64Type>().value(0), 60);
    assert!(b.column(5).as_boolean().value(0));

    // Exact left-to-right semantics on extreme row (a=-1, b=MAX, c=1; d1=1e16, d2=1.0, d3=-1e16):
    // (-1 + MAX) + 1 = MAX (not Spark's buggy NULL/overflow);
    // ((1e16 + -1e16) + 1.0) = 1.0 != 0.0 = (1e16 + (-1e16 + 1.0)) (not Spark's buggy TRUE).
    let extreme = query(
        &path,
        "SELECT (a + b) + c, try_add(try_add(a, b), c), ((d1 + d3) + d2) = (d1 + (d3 + d2)) \
         FROM t WHERE a < 0",
    )
    .unwrap();
    let eb = &extreme[0];
    assert_eq!(eb.column(0).as_primitive::<Int64Type>().value(0), i64::MAX);
    assert_eq!(eb.column(1).as_primitive::<Int64Type>().value(0), i64::MAX);
    assert!(!eb.column(2).as_boolean().value(0));

    // Strict left-to-right ANSI overflow on (c + MAX) + (-1) when c = 1
    // (reassociated `1 + (MAX + (-1)) = MAX` would NOT overflow).
    error(query(&path, "SELECT (c + 9223372036854775807) + (-1) FROM t WHERE a < 0"), "ARITHMETIC_OVERFLOW");
}

#[test]
fn multi_file_parquet_case_varying_column_names_same_index() {
    let dir = Temp::new();
    let one = dir.path("one.parquet");
    let two = dir.path("two.parquet");
    ints(&one, "required int32 a;", &[&[11]]);
    ints(&two, "required int32 A;", &[&[21]]);

    let ds = pb::read::DataSource {
        format: Some("parquet".into()),
        paths: vec![
            one.to_str().unwrap().into(),
            two.to_str().unwrap().into(),
        ],
        schema: Some("a INT".into()),
        ..Default::default()
    };
    let mut plan = from_sql::parse_query("SELECT SUM(a) FROM t").unwrap();
    let mut leaf = &mut plan;
    loop {
        match &mut leaf.node {
            Node::Project { input: Some(child), .. }
            | Node::Aggregate { input: child, .. } => leaf = child,
            node @ Node::Table { .. } => {
                *node = from_proto::plan_with_default(&relation(ds), "parquet")
                    .unwrap()
                    .into_node();
                break;
            }
            other => panic!("unexpected node: {other:?}"),
        }
    }

    let bound = read::tests::bind(plan, &HashMap::new()).unwrap();
    let compiled = lower_plan::compile_embedded(bound, &AtomicBool::new(false)).unwrap();
    let batches = run(compiled).unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].column(0).as_primitive::<Int64Type>().value(0), 32);
}
