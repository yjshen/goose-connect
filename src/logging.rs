//! Only fixed event names, enum labels and counters belong in gateway logs.
use std::env;
use std::fmt::Write as _;
use std::io::Write as _;
use std::time::Duration;

use logforth::filter::FilterResult;
use logforth::kv::ValueView;
use logforth::record::{FilterCriteria, Level, LevelFilter, Record};
use logforth::{Append, Diagnostic, Filter, Layout, starter_log};

#[derive(Debug)]
struct ConnectFilter(LevelFilter);

impl Filter for ConnectFilter {
    fn enabled(&self, criteria: &FilterCriteria, _: &[Box<dyn Diagnostic>]) -> FilterResult {
        if criteria.target() == "goose_connect" && self.0.test(criteria.level()) {
            FilterResult::Accept
        } else {
            FilterResult::Reject
        }
    }

    fn matches(&self, record: &Record, diags: &[Box<dyn Diagnostic>]) -> FilterResult {
        let criteria = FilterCriteria::builder().target(record.target()).level(record.level()).build();
        if self.enabled(&criteria, diags) == FilterResult::Accept && allowed_event(record) {
            FilterResult::Accept
        } else {
            FilterResult::Reject
        }
    }
}

// Fail closed before formatting, even for a new log call on an allowed target.
// Exact arity plus required keys also rules out duplicate or extra fields.
fn allowed_event(record: &Record) -> bool {
    let fields = record.key_values();
    let label = |key| fields.get(key).and_then(|value| value.to_str());
    let count = |key| matches!(fields.get(key), Some(ValueView::U64(_) | ValueView::U128(_)));
    let status = || matches!(fields.get("status_code"), Some(ValueView::I64(0..=16)));
    match (record.level(), record.payload_static(), fields.len()) {
        (Level::Info, Some("read_finished"), 4) => {
            matches!(label("backend"), Some("embedded" | "remote"))
                && count("elapsed_ms")
                && count("rows")
                && status()
        }
        (Level::Debug, Some("discovery_finished"), 3) => {
            count("unique_targets") && count("leaf_count") && count("elapsed_ms")
        }
        (Level::Debug, Some("remote_job_finished"), 3) => {
            matches!(label("routing_mode"), Some("LocalScaleUp" | "DistributedCluster" | "unknown"))
                && count("elapsed_ms")
                && status()
        }
        (Level::Warn, Some("remote_cleanup_failed"), 2) => {
            matches!(label("resource_kind"), Some("submission" | "job" | "upload")) && status()
        }
        (Level::Debug, Some("response_channel_closed"), 1) => {
            matches!(label("phase"), Some("execute" | "terminal_status"))
        }
        _ => false,
    }
}

#[derive(Debug, PartialEq)]
enum Format {
    Text,
    Json,
}

// The stock layouts include source filenames. Keep both formats limited to
// the same event envelope and the structured fields supplied by the caller.
impl Layout for Format {
    fn format(&self, record: &Record, _: &[Box<dyn Diagnostic>]) -> Result<Vec<u8>, logforth::Error> {
        let level = record.level().name();
        let target = record.target();
        let event = record.payload();
        match self {
            Self::Text => {
                let mut line = format!("{level} {target} event={event}");
                for (key, value) in record.key_values().iter() {
                    write!(line, " {key}={value}").expect("writing to a String cannot fail");
                }
                Ok(line.into_bytes())
            }
            Self::Json => {
                let mut line = serde_json::json!({"level": level, "target": target, "event": event});
                for (key, value) in record.key_values().iter() {
                    line[key.as_str()] = serde_json::json!(value);
                }
                Ok(line.to_string().into_bytes())
            }
        }
    }
}

#[derive(Debug)]
struct BestEffortStderr(Format);

// A closed or broken stderr pipe must never panic inside logforth-core and
// swallow terminal gRPC errors or skip remote cleanup.
impl Append for BestEffortStderr {
    fn append(&self, record: &Record, diags: &[Box<dyn Diagnostic>]) -> Result<(), logforth::Error> {
        let mut bytes = self.0.format(record, diags)?;
        bytes.push(b'\n');
        let _ = std::io::stderr().write_all(&bytes);
        Ok(())
    }

    fn flush(&self) -> Result<(), logforth::Error> {
        let _ = std::io::stderr().flush();
        Ok(())
    }
}

fn level(value: Option<&str>) -> Result<log::LevelFilter, &'static str> {
    value
        .unwrap_or("info")
        .parse()
        .map_err(|_| "GOOSE_CONNECT_LOG_LEVEL must be one of off, error, warn, info, debug, trace")
}

fn format(value: Option<&str>) -> Result<Format, &'static str> {
    match value.unwrap_or("text") {
        "text" => Ok(Format::Text),
        "json" => Ok(Format::Json),
        _ => Err("GOOSE_CONNECT_LOG_FORMAT must be text or json"),
    }
}

pub fn init() -> Result<(), Box<dyn std::error::Error>> {
    fn setting(name: &str) -> Result<Option<String>, String> {
        env::var_os(name).map(|v| v.into_string().map_err(|_| format!("invalid {name}"))).transpose()
    }
    let max = level(setting("GOOSE_CONNECT_LOG_LEVEL")?.as_deref())?;
    let layout = format(setting("GOOSE_CONNECT_LOG_FORMAT")?.as_deref())?;
    use log::LevelFilter as Max;
    let filter = ConnectFilter(match max {
        Max::Off => LevelFilter::Off,
        Max::Error => LevelFilter::MoreSevereEqual(Level::Error),
        Max::Warn => LevelFilter::MoreSevereEqual(Level::Warn),
        Max::Info => LevelFilter::MoreSevereEqual(Level::Info),
        Max::Debug => LevelFilter::MoreSevereEqual(Level::Debug),
        Max::Trace => LevelFilter::MoreSevereEqual(Level::Trace),
    });
    // In 0.30.1 starter_log::stderr() reads RUST_LOG even if its filter is replaced.
    starter_log::builder()
        .dispatch(|d| d.filter(filter).append(BestEffortStderr(layout)))
        .try_apply()?;
    log::set_max_level(max);
    Ok(())
}

pub fn discovery_finished(unique_targets: usize, leaf_count: usize, elapsed: Duration) {
    log::debug!(target: "goose_connect", unique_targets, leaf_count, elapsed_ms = elapsed.as_millis();
        "discovery_finished");
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn log_level_is_strict_and_case_insensitive() {
        use log::LevelFilter::*;
        assert_eq!(level(None), Ok(Info));
        for (name, expected) in [
            ("OFF", Off),
            ("error", Error),
            ("wArN", Warn),
            ("Info", Info),
            ("DEBUG", Debug),
            ("trace", Trace),
        ] {
            assert_eq!(level(Some(name)), Ok(expected));
        }
        for invalid in ["", "warning", "fatal", "info2", " debug", "reqwest=trace"] {
            assert!(level(Some(invalid)).unwrap_err().contains("GOOSE_CONNECT_LOG_LEVEL"));
        }
    }

    #[test]
    fn log_format_is_strict() {
        assert_eq!(format(None), Ok(Format::Text));
        assert_eq!(format(Some("text")), Ok(Format::Text));
        assert_eq!(format(Some("json")), Ok(Format::Json));
        for invalid in ["", "JSON", "plain", "json "] {
            assert!(format(Some(invalid)).unwrap_err().contains("GOOSE_CONNECT_LOG_FORMAT"));
        }
    }

    #[test]
    fn target_and_level_must_both_match() {
        let filter = ConnectFilter(LevelFilter::MoreSevereEqual(Level::Info));
        let enabled = |target, level| {
            let criteria = FilterCriteria::builder().target(target).level(level).build();
            filter.enabled(&criteria, &[])
        };
        assert_eq!(enabled("goose_connect", Level::Info), FilterResult::Accept);
        assert_eq!(enabled("goose_connect", Level::Debug), FilterResult::Reject);
        for other in [
            "",
            "goose_connect::read",
            "reqwest",
            "hyper",
            "tonic",
            "h2",
            "goose_io",
            "goose_connect_extra",
            "goose_connect:read",
        ] {
            assert_eq!(enabled(other, Level::Error), FilterResult::Reject);
        }
    }

    #[test]
    fn broken_stderr_pipe_never_panics() {
        const BROKEN_CHILD: &str = "GOOSE_CONNECT_TEST_BROKEN_STDERR";
        if std::env::var_os(BROKEN_CHILD).is_some() {
            init().unwrap();
            log::info!(target: "goose_connect", backend = "embedded", elapsed_ms = 1u128, rows = 0u64, status_code = 0i32; "read_finished");
            log::debug!(target: "goose_connect", unique_targets = 1usize, leaf_count = 1usize, elapsed_ms = 1u128; "discovery_finished");
            log::warn!(target: "goose_connect", resource_kind = "job", status_code = 14i32; "remote_cleanup_failed");
            log::logger().flush();
            return;
        }
        for level in ["info", "debug", "trace"] {
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "logging::tests::broken_stderr_pipe_never_panics", "--nocapture"])
                .env(BROKEN_CHILD, "1")
                .env("GOOSE_CONNECT_LOG_LEVEL", level)
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap();
            // Drop the read end immediately so every stderr write hits EPIPE.
            drop(child.stderr.take());
            let status = child.wait().unwrap();
            assert!(status.success(), "broken pipe failed at level={level}: {status}");
        }
    }

    const READY: &str = "goose-connect listening on 127.0.0.1:15002\n";
    const CHILD: &str = "GOOSE_CONNECT_TEST_LOG_CHILD";

    // A global logger can only be installed once. Run the caller's scenario in
    // a fresh process for each setting, without mutating the test runner's environment.
    pub(crate) fn check_output(test: &str, exercise: impl Future<Output = ()>, check: fn(&str, &str, &str)) {
        if std::env::var_os(CHILD).is_some() {
            init().unwrap();
            assert!(init().is_err());
            crate::announce_ready("127.0.0.1:15002".parse().unwrap());
            let trace = std::env::var("GOOSE_CONNECT_LOG_LEVEL").unwrap() == "trace";
            assert_eq!(log::log_enabled!(target: "goose_connect", log::Level::Trace), trace);
            assert!(!log::log_enabled!(target: "goose_connect::read", log::Level::Error));
            for target in
                ["reqwest", "hyper", "hyper::client", "tonic", "h2", "goose_io", "goose_connect_extra"]
            {
                assert!(!log::log_enabled!(target: target, log::Level::Error));
                log::warn!(target: target, resource_kind = "job", status_code = 14; "remote_cleanup_failed");
                log::trace!(target: target, "sentinel_dependency");
            }
            log::warn!(target: "goose_connect", "sentinel_message");
            log::debug!(target: "goose_connect", phase = "sentinel_phase"; "response_channel_closed");
            log::debug!(target: "goose_connect::read", phase = "execute", extra = "sentinel_extra";
                "response_channel_closed");
            tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(exercise);
            return;
        }

        for format in ["text", "json"] {
            for level in ["off", "error", "warn", "info", "debug", "trace"] {
                let output = Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", test, "--nocapture"])
                    .env(CHILD, "1")
                    .env("RUST_LOG", "trace")
                    .env("GOOSE_CONNECT_LOG_LEVEL", level)
                    .env("GOOSE_CONNECT_LOG_FORMAT", format)
                    .output()
                    .unwrap();
                let stdout = String::from_utf8(output.stdout).unwrap();
                let stderr = String::from_utf8(output.stderr).unwrap();
                assert!(output.status.success(), "{level}/{format}: {stdout}{stderr}");
                for output in [&stdout, &stderr] {
                    let lower = output.to_ascii_lowercase();
                    for forbidden in ["sentinel", "reqwest", "hyper", "tonic", "h2", "goose_io"] {
                        assert!(!lower.contains(forbidden), "{level}/{format}: {forbidden}");
                    }
                }
                assert!(!stdout.contains("goose_connect") && !stdout.contains("listening on"));
                let events = stderr.strip_prefix(READY).expect("readiness bytes changed");
                check(events, level, format);
            }
        }
    }
}
