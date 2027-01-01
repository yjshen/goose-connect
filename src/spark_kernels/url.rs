//! Vectorized Spark URL, encoding, string search, case conversion, and UUID scalar kernels:
//! - `spark.parse_url@1` (`parse_url(url, part[, key])`)
//! - `spark.url_encode@1` (`url_encode`)
//! - `spark.url_decode@1` (`url_decode` / `try_url_decode`)
//! - `spark.encode@1` (`encode(str, charset)`)
//! - `spark.locate@1` (`locate` / `position`)
//! - `spark.case_convert@1` (`lower`/`lcase`, `upper`/`ucase`)
//! - `spark.uuid@1` (`uuid`)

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
use uuid::Uuid;

use crate::errors::{SparkErrorSite, SparkExceptionKind};

use super::datetime::AnsiPayload;
use super::{KERNEL_VERSION, SPARK_NAMESPACE};

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkParseUrlUdf))?;
    builder.register_scalar(Arc::new(SparkUrlEncodeUdf))?;
    builder.register_scalar(Arc::new(SparkUrlDecodeUdf))?;
    builder.register_scalar(Arc::new(SparkEncodeUdf))?;
    builder.register_scalar(Arc::new(SparkLocateUdf))?;
    builder.register_scalar(Arc::new(SparkCaseConvertUdf))?;
    builder.register_scalar(Arc::new(SparkUuidUdf))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. spark.parse_url@1 (Java java.net.URI / RFC 2396 semantics)
// ---------------------------------------------------------------------------

struct ParsedJavaUri<'a> {
    scheme: Option<&'a str>,
    authority: Option<&'a str>,
    userinfo: Option<&'a str>,
    host: Option<&'a str>,
    path: Option<&'a str>,
    query: Option<&'a str>,
    fragment: Option<&'a str>,
}

/// Returns the byte range `(start, end_exclusive)` of a bracketed IPv6 literal `[...]`
/// strictly inside the URI authority host (never inside path, query, or fragment).
fn authority_ipv6_bracket_range(raw: &str) -> Option<(usize, usize)> {
    let before_frag = raw.split('#').next().unwrap_or(raw);
    let mut ssp_start = 0usize;
    for (idx, b) in before_frag.bytes().enumerate() {
        if b == b':' {
            ssp_start = idx + 1;
            break;
        }
        if matches!(b, b'/' | b'?') {
            break;
        }
    }
    let ssp = &before_frag[ssp_start..];
    if !ssp.starts_with("//") {
        return None;
    }
    let auth_start = ssp_start + 2;
    let rest = &before_frag[auth_start..];
    let auth_len = rest.find(|c| matches!(c, '/' | '?')).unwrap_or(rest.len());
    let auth = &rest[..auth_len];
    let host_rel = auth.find('@').map_or(0, |at| at + 1);
    let host_start = auth_start + host_rel;
    let host = &before_frag[host_start..auth_start + auth_len];
    if !host.starts_with('[') {
        return None;
    }
    let close_rel = host.find(']')?;
    Some((host_start, host_start + close_rel + 1))
}

fn validate_java_uri_chars(s: &str) -> bool {
    let ipv6_range = authority_ipv6_bracket_range(s);
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b <= 0x20 || b == 0x7F || matches!(b, b'<' | b'>' | b'"' | b'{' | b'}' | b'|' | b'\\' | b'^' | b'`') {
            return false;
        }
        if b == b'%' {
            // ONLY inside the authority host's `[...]` IPv6 literal does JDK 17 `java.net.URI`
            // permit raw `%<scope>` (validated strictly by `parse_java_authority`);
            // everywhere else (including path/query/fragment brackets like `?q=[%zz]`), `%` MUST be `%HH`.
            if let Some((start, end)) = ipv6_range
                && i > start
                && i < end
            {
                i += 1;
                continue;
            }
            if i + 2 >= bytes.len()
                || !bytes[i + 1].is_ascii_hexdigit()
                || !bytes[i + 2].is_ascii_hexdigit()
            {
                return false;
            }
            i += 3;
            continue;
        }
        i += 1;
    }
    true
}

fn parse_java_authority<'a>(auth: &'a str) -> Result<(Option<&'a str>, Option<&'a str>), ()> {
    if auth.is_empty() {
        return Ok((None, None));
    }
    let (userinfo, hostport) = match auth.split_once('@') {
        Some((u, hp)) => (Some(u), hp),
        None => (None, auth),
    };
    if hostport.contains('@') {
        return Err(());
    }
    if hostport.is_empty() {
        return Ok((userinfo, None));
    }
    let host = if hostport.starts_with('[') {
        let close = hostport.find(']').ok_or(())?;
        let inner = &hostport[1..close];
        // Validate bracketed IPv6 literal per JDK 17 `java.net.URI.parseIPv6Reference`:
        // optional `%<scope>` where `<scope>` is 1+ chars from `[A-Za-z0-9_.]` (rejecting `-`, `!`, `:`, etc.).
        let addr_part = match inner.split_once('%') {
            Some((addr, scope)) => {
                if scope.is_empty()
                    || !scope
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.'))
                {
                    return Err(());
                }
                addr
            }
            None => inner,
        };
        if addr_part.parse::<std::net::Ipv6Addr>().is_err() {
            return Err(());
        }
        let after = &hostport[close + 1..];
        if !after.is_empty() {
            let port_str = after.strip_prefix(':').ok_or(())?;
            if !port_str.is_empty() && !port_str.bytes().all(|b| b.is_ascii_digit()) {
                return Err(());
            }
        }
        &hostport[..=close]
    } else {
        let (h, port_opt) = match hostport.rsplit_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (hostport, None),
        };
        if let Some(p) = port_opt
            && !p.is_empty()
            && !p.bytes().all(|b| b.is_ascii_digit())
        {
            // Non-numeric port: Java URI treats as registry-based authority (host = null).
            return Ok((None, None));
        }
        if h.is_empty() {
            return Ok((userinfo, None));
        }
        // JDK 17 java.net.URI IPv4 (4 numeric octets 0..255, leading zeros allowed) or RFC 2396 hostname.
        let is_java_ipv4 = {
            let mut parts = h.split('.');
            let mut count = 0usize;
            let mut ok = true;
            for part in parts.by_ref() {
                count += 1;
                if part.is_empty()
                    || !part.bytes().all(|b| b.is_ascii_digit())
                    || part.parse::<u16>().is_err_and(|_| true)
                    || part.parse::<u16>().is_ok_and(|v| v > 255)
                {
                    ok = false;
                    break;
                }
            }
            ok && count == 4
        };
        let is_java_hostname = {
            let trimmed = h.strip_suffix('.').unwrap_or(h);
            if trimmed.is_empty() {
                false
            } else if !trimmed.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.')) {
                false
            } else {
                let labels: Vec<&str> = trimmed.split('.').collect();
                let labels_ok = labels
                    .iter()
                    .all(|lbl| !lbl.is_empty() && !lbl.starts_with('-') && !lbl.ends_with('-'));
                if !labels_ok {
                    false
                } else if labels.len() == 1 {
                    // JDK 17 java.net.URI accepts single-label numeric hostnames such as `http://123/`.
                    true
                } else {
                    labels.last().is_some_and(|tld| tld.as_bytes()[0].is_ascii_alphabetic())
                }
            }
        };
        if !is_java_ipv4 && !is_java_hostname {
            return Ok((None, None));
        }
        h
    };
    Ok((userinfo, Some(host)))
}

fn parse_java_uri(raw: &str) -> Result<ParsedJavaUri<'_>, ()> {
    if !validate_java_uri_chars(raw) {
        return Err(());
    }
    let (before_frag, fragment) = match raw.split_once('#') {
        Some((b, f)) => (b, Some(f)),
        None => (raw, None),
    };
    // Determine if a scheme is present: ':' before any '/', '?', '#'.
    let mut scheme: Option<&str> = None;
    let mut ssp = before_frag;
    for (idx, b) in before_frag.bytes().enumerate() {
        if b == b':' {
            let cand = &before_frag[..idx];
            if cand.is_empty()
                || !cand.as_bytes()[0].is_ascii_alphabetic()
                || !cand
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'+' | b'-' | b'.'))
            {
                return Err(());
            }
            scheme = Some(cand);
            ssp = &before_frag[idx + 1..];
            if ssp.is_empty() {
                return Err(());
            }
            break;
        }
        if matches!(b, b'/' | b'?') {
            break;
        }
    }

    // Opaque URI (scheme present and ssp does not start with '/'): e.g. `mailto:user@example.com`.
    if scheme.is_some() && !ssp.starts_with('/') {
        return Ok(ParsedJavaUri {
            scheme,
            authority: None,
            userinfo: None,
            host: None,
            path: None,
            query: None,
            fragment,
        });
    }

    let (before_q, query) = match ssp.split_once('?') {
        Some((b, q)) => (b, Some(q)),
        None => (ssp, None),
    };

    let (authority, userinfo, host, path) = if let Some(after_slashes) = before_q.strip_prefix("//") {
        let (auth, path) = match after_slashes.find('/') {
            Some(slash) => (&after_slashes[..slash], &after_slashes[slash..]),
            None => (after_slashes, ""),
        };
        if auth.is_empty() && path.is_empty() {
            return Err(());
        }
        if auth.is_empty() {
            (None, None, None, Some(path))
        } else {
            let (ui, h) = parse_java_authority(auth)?;
            (Some(auth), ui, h, Some(path))
        }
    } else {
        (None, None, None, Some(before_q))
    };

    Ok(ParsedJavaUri {
        scheme,
        authority,
        userinfo,
        host,
        path,
        query,
        fragment,
    })
}

enum ParseUrlErr {
    InvalidUrl,
    Regex(UdfValueError),
}

fn eval_parse_url(
    raw: &str,
    part: &str,
    key: Option<&str>,
    key_cache: &mut Option<(String, super::regexp::CompiledSparkRegex)>,
) -> Result<Option<String>, ParseUrlErr> {
    if key.is_some() && part != "QUERY" {
        return Ok(None);
    }
    let uri = parse_java_uri(raw).map_err(|()| ParseUrlErr::InvalidUrl)?;
    let val = match part {
        "PROTOCOL" => uri.scheme.map(str::to_string),
        "HOST" => uri.host.map(str::to_string),
        "PATH" => uri.path.map(str::to_string),
        "QUERY" => match (uri.query, key) {
            (Some(q), Some(k)) => {
                // Spark UrlExpressionEvalUtils.scala:42-45, 99-104 compiles `(&|^)` + key + `=([^&]*)`
                // and returns capture group 2.
                if key_cache.as_ref().is_none_or(|(cached_k, _)| cached_k != k) {
                    let pat = format!("(&|^){k}=([^&]*)");
                    let compiled = super::regexp::compile_parse_url_query_regex(&pat)
                        .map_err(ParseUrlErr::Regex)?;
                    *key_cache = Some((k.to_owned(), compiled));
                }
                let compiled = &key_cache.as_ref().unwrap().1;
                match compiled.first_captures(q).map_err(ParseUrlErr::Regex)? {
                    Some(caps) => {
                        if compiled.captures_len() < 3 {
                            return Err(ParseUrlErr::Regex(super::regexp::unsupported_regexp_error(
                                "parse_url QUERY regex missing capture group 2",
                            )));
                        }
                        caps.get(2).map(|m| m.as_str().to_string())
                    }
                    None => None,
                }
            }
            (Some(q), None) => Some(q.to_string()),
            (None, _) => None,
        },
        "REF" => uri.fragment.map(str::to_string),
        "FILE" => uri.path.map(|p| match uri.query {
            Some(q) => format!("{p}?{q}"),
            None => p.to_string(),
        }),
        "AUTHORITY" => uri.authority.map(str::to_string),
        "USERINFO" => uri.userinfo.map(str::to_string),
        _ => None,
    };
    Ok(val)
}

fn invalid_url_error(raw: &str) -> UdfValueError {
    let spark = SparkErrorSite::new("INVALID_URL", SparkExceptionKind::SparkIllegalArgument)
        .error(vec![raw.to_string()]);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "INVALID_URL".into(),
            sqlstate: Some("22P02".into()),
            exception_kind: Some(SparkExceptionKind::SparkIllegalArgument.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

struct SparkParseUrlUdf;

impl ScalarUdf for SparkParseUrlUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "parse_url", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if !(2..=3).contains(&req.argument_types.len()) {
            return Err(UdfValueError::InvalidArgument("parse_url expects 2 or 3 args".into()).into());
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
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if !(2..=3).contains(&arg_types.len()) || arg_types.iter().any(|t| *t != DataType::Utf8) {
            return Err(UdfFatalError::InvalidPayload(
                "parse_url expects 2 or 3 Utf8 arguments".into(),
            )
            .into());
        }
        let ansi = if payload.is_empty() {
            false
        } else {
            AnsiPayload::decode(payload)
                .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?
                .ansi
        };
        let has_key = arg_types.len() == 3;
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                fallibility: if ansi || has_key {
                    Fallibility::Fallible
                } else {
                    Fallibility::Infallible
                },
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkParseUrlBound { has_key, ansi }),
        ))
    }
}

struct SparkParseUrlBound {
    has_key: bool,
    ansi: bool,
}
impl BoundUdf for SparkParseUrlBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkParseUrlState {
            has_key: self.has_key,
            ansi: self.ansi,
            key_cache: None,
        }))
    }
}
struct SparkParseUrlState {
    has_key: bool,
    ansi: bool,
    key_cache: Option<(String, super::regexp::CompiledSparkRegex)>,
}
impl UdfState for SparkParseUrlState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views: uv, buffers: ub, nulls: un, .. }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("parse_url expected Utf8 arg0".into()).into());
        };
        let Vector::Flat(FlatVector::Utf8 { views: pv, buffers: pb, nulls: pn, .. }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation("parse_url expected Utf8 arg1".into()).into());
        };
        let key_arg = if self.has_key { Some(&batch.args()[2]) } else { None };
        let mut out = StringViewBuilder::with_capacity(n);
        for i in 0..n {
            if un.as_ref().is_some_and(|bm| !bm.is_set(i))
                || pn.as_ref().is_some_and(|bm| !bm.is_set(i))
            {
                out.append_null();
                continue;
            }
            let key = if let Some(ka) = key_arg {
                let Vector::Flat(FlatVector::Utf8 { views: kv, buffers: kb, nulls: kn, .. }) = ka
                else {
                    return Err(UdfFatalError::ContractViolation("parse_url expected Utf8 arg2".into()).into());
                };
                if kn.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                    out.append_null();
                    continue;
                }
                Some(kv[i].as_str(kb))
            } else {
                None
            };
            let raw = uv[i].as_str(ub);
            match eval_parse_url(raw, pv[i].as_str(pb), key, &mut self.key_cache) {
                Ok(Some(val)) => out
                    .try_append_str(&val)
                    .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?,
                Ok(None) => out.append_null(),
                Err(ParseUrlErr::InvalidUrl) if self.ansi => return Err(invalid_url_error(raw).into()),
                Err(ParseUrlErr::InvalidUrl) => out.append_null(),
                Err(ParseUrlErr::Regex(err)) => return Err(err.into()),
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// 2. spark.url_encode@1 & spark.url_decode@1
// ---------------------------------------------------------------------------

fn java_url_encode(s: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    out.clear();
    out.reserve(s.len());
    for &b in s.as_bytes() {
        match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'.' | b'-' | b'*' | b'_' => {
                out.push(b as char);
            }
            b' ' => out.push('+'),
            _ => {
                out.push('%');
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0F) as usize] as char);
            }
        }
    }
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decodes UTF-8 bytes with Java `CharsetDecoder` replacement semantics:
/// 3-byte UTF-16 surrogate sequences (`0xED [0xA0..=0xBF] [0x80..=0xBF]`) map to a SINGLE
/// U+FFFD replacement character (unlike WHATWG/Rust `from_utf8_lossy` which emits three).
fn java_utf8_decode_lossy(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        match std::str::from_utf8(&bytes[i..]) {
            Ok(valid) => {
                out.push_str(valid);
                break;
            }
            Err(e) => {
                let valid_len = e.valid_up_to();
                if valid_len > 0 {
                    out.push_str(std::str::from_utf8(&bytes[i..i + valid_len]).unwrap());
                    i += valid_len;
                }
                // Check for 3-byte UTF-16 surrogate sequence (0xED 0xA0..=0xBF 0x80..=0xBF) or
                // truncated 2-byte surrogate prefix (0xED 0xA0..=0xBF) -> single U+FFFD in Java.
                if bytes[i] == 0xED
                    && i + 1 < bytes.len()
                    && (0xA0..=0xBF).contains(&bytes[i + 1])
                {
                    out.push('\u{FFFD}');
                    if i + 2 < bytes.len() && (0x80..=0xBF).contains(&bytes[i + 2]) {
                        i += 3;
                    } else {
                        i += 2;
                    }
                } else {
                    let err_len = e.error_len().unwrap_or(bytes.len() - i);
                    out.push('\u{FFFD}');
                    i += err_len.max(1);
                }
            }
        }
    }
    out
}

fn java_url_decode(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' => {
                if i + 2 >= bytes.len() {
                    return None;
                }
                let hi = hex_nibble(bytes[i + 1])?;
                let lo = hex_nibble(bytes[i + 2])?;
                out.push((hi << 4) | lo);
                i += 3;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    Some(java_utf8_decode_lossy(&out))
}

struct SparkUrlEncodeUdf;

impl ScalarUdf for SparkUrlEncodeUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "url_encode", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("url_encode expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Utf8] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        _arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkUrlEncodeBound),
        ))
    }
}

struct SparkUrlEncodeBound;
impl BoundUdf for SparkUrlEncodeBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkUrlEncodeState))
    }
}
struct SparkUrlEncodeState;
impl UdfState for SparkUrlEncodeState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls, .. }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("url_encode expected Utf8".into()).into());
        };
        let mut out = StringViewBuilder::with_capacity(n);
        let mut buf = String::new();
        for i in 0..n {
            if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.append_null();
                continue;
            }
            java_url_encode(views[i].as_str(buffers), &mut buf);
            out.try_append_str(&buf)
                .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
        }
        Ok(Vector::Flat(out.finish()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TryPayload {
    pub try_mode: bool,
}

impl TryPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize try payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid try payload: {e}"))
    }
}

struct SparkUrlDecodeUdf;

impl ScalarUdf for SparkUrlDecodeUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "url_decode", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("url_decode expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Utf8] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = TryPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                fallibility: if cfg.try_mode { Fallibility::Infallible } else { Fallibility::Fallible },
                nullable: cfg.try_mode,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkUrlDecodeBound { try_mode: cfg.try_mode }),
        ))
    }
}

struct SparkUrlDecodeBound {
    try_mode: bool,
}
impl BoundUdf for SparkUrlDecodeBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkUrlDecodeState { try_mode: self.try_mode }))
    }
}
struct SparkUrlDecodeState {
    try_mode: bool,
}
impl UdfState for SparkUrlDecodeState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls, .. }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("url_decode expected Utf8".into()).into());
        };
        let mut out = StringViewBuilder::with_capacity(n);
        for i in 0..n {
            if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.append_null();
                continue;
            }
            let raw = views[i].as_str(buffers);
            match java_url_decode(raw) {
                Some(dec) => out
                    .try_append_str(&dec)
                    .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?,
                None if self.try_mode => out.append_null(),
                None => {
                    let spark = SparkErrorSite::new(
                        "CANNOT_DECODE_URL",
                        SparkExceptionKind::SparkIllegalArgument,
                    )
                    .error(vec![raw.to_string()]);
                    return Err(UdfValueError::Structured {
                        code: ErrorCode::UserError,
                        message: spark.to_string(),
                        detail: UserErrorDetail {
                            error_class: "CANNOT_DECODE_URL".into(),
                            sqlstate: Some("22546".into()),
                            exception_kind: Some(
                                SparkExceptionKind::SparkIllegalArgument.wire_name().into(),
                            ),
                            parameters: spark
                                .params
                                .into_iter()
                                .map(|(k, v)| (k.into_owned(), v))
                                .collect(),
                        },
                    }
                    .into());
                }
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// 3. spark.encode@1 (`encode(str, charset)`)
// ---------------------------------------------------------------------------

fn invalid_charset_error(func_name: &str, charset: &str) -> UdfValueError {
    let spark = SparkErrorSite::new(
        "INVALID_PARAMETER_VALUE.CHARSET",
        SparkExceptionKind::SparkIllegalArgument,
    )
    .error(vec![
        format!("`{func_name}`"),
        "`charset`".into(),
        "iso-8859-1, us-ascii, utf-16, utf-16be, utf-16le, utf-32, utf-8".into(),
        charset.to_string(),
    ]);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "INVALID_PARAMETER_VALUE.CHARSET".into(),
            sqlstate: Some("22023".into()),
            exception_kind: Some(SparkExceptionKind::SparkIllegalArgument.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

fn malformed_character_coding_error(func_name: &str, charset: &str) -> UdfValueError {
    let spark = SparkErrorSite::new("MALFORMED_CHARACTER_CODING", SparkExceptionKind::Runtime)
        .error(vec![format!("`{func_name}`"), charset.to_string()]);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "MALFORMED_CHARACTER_CODING".into(),
            sqlstate: Some("22000".into()),
            exception_kind: Some(SparkExceptionKind::Runtime.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

struct SparkEncodeUdf;

impl ScalarUdf for SparkEncodeUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "encode", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument("encode expects 2 args".into()).into());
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
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Utf8, DataType::Utf8] {
            return Err(UdfFatalError::InvalidPayload("encode expects (Utf8, Utf8)".into()).into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Binary,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkEncodeBound),
        ))
    }
}

struct SparkEncodeBound;
impl BoundUdf for SparkEncodeBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkEncodeState))
    }
}
struct SparkEncodeState;
impl UdfState for SparkEncodeState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views: sv, buffers: sb, nulls: sn, .. }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("encode expected Utf8 arg0".into()).into());
        };
        let Vector::Flat(FlatVector::Utf8 { views: cv, buffers: cb, nulls: cn, .. }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation("encode expected Utf8 arg1".into()).into());
        };
        let mut out = BinaryViewBuilder::with_capacity(n);
        for i in 0..n {
            if sn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || cn.as_ref().is_some_and(|bm| !bm.is_set(i))
            {
                out.append_null();
                continue;
            }
            let s = sv[i].as_str(sb);
            let raw_cs = cv[i].as_str(cb);
            let cs = raw_cs.to_ascii_uppercase();
            let bytes: Vec<u8> = match cs.as_str() {
                "UTF-8" => s.as_bytes().to_vec(),
                "US-ASCII" => {
                    let mut v = Vec::with_capacity(s.len());
                    for c in s.chars() {
                        if !c.is_ascii() {
                            return Err(malformed_character_coding_error("encode", raw_cs).into());
                        }
                        v.push(c as u8);
                    }
                    v
                }
                "ISO-8859-1" => {
                    let mut v = Vec::with_capacity(s.len());
                    for c in s.chars() {
                        if (c as u32) > 0xFF {
                            return Err(malformed_character_coding_error("encode", raw_cs).into());
                        }
                        v.push(c as u8);
                    }
                    v
                }
                "UTF-16BE" => s.encode_utf16().flat_map(u16::to_be_bytes).collect(),
                "UTF-16LE" => s.encode_utf16().flat_map(u16::to_le_bytes).collect(),
                "UTF-16" => {
                    if s.is_empty() {
                        Vec::new()
                    } else {
                        let mut v = vec![0xFE, 0xFF];
                        for u in s.encode_utf16() {
                            v.extend_from_slice(&u.to_be_bytes());
                        }
                        v
                    }
                }
                "UTF-32" => s.chars().flat_map(|c| (c as u32).to_be_bytes()).collect(),
                _ => return Err(invalid_charset_error("encode", raw_cs).into()),
            };
            out.try_append(&bytes)
                .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// 4. spark.locate@1 (`locate` / `position(substr, str[, pos])`)
// ---------------------------------------------------------------------------

struct SparkLocateUdf;

impl ScalarUdf for SparkLocateUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "locate", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 3 {
            return Err(UdfValueError::InvalidArgument("locate expects 3 args".into()).into());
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
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Utf8, DataType::Utf8, DataType::Int32] {
            return Err(
                UdfFatalError::InvalidPayload("locate expects (Utf8, Utf8, Int32)".into()).into(),
            );
        }
        Ok((
            UdfFacts {
                return_type: DataType::Int32,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: true,
                // Spark StringLocate returns 0 when pos is NULL (Hive compat), and NULL when substr or str is NULL.
                null_handling: NullHandling::CalledOnNullInput,
            },
            Arc::new(SparkLocateBound),
        ))
    }
}

struct SparkLocateBound;
impl BoundUdf for SparkLocateBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkLocateState))
    }
}
struct SparkLocateState;
impl UdfState for SparkLocateState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views: sub_v, buffers: sub_b, nulls: sub_n, .. }) =
            &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("locate expected Utf8 arg0".into()).into());
        };
        let Vector::Flat(FlatVector::Utf8 { views: str_v, buffers: str_b, nulls: str_n, .. }) =
            &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation("locate expected Utf8 arg1".into()).into());
        };
        let Vector::Flat(FlatVector::Int32 { values: poss, nulls: pos_n }) = &batch.args()[2]
        else {
            return Err(UdfFatalError::ContractViolation("locate expected Int32 arg2".into()).into());
        };
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            // Spark StringLocate.eval checks `start == null` FIRST -> returns 0 even if substr/str is NULL.
            if pos_n.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.push(0);
                continue;
            }
            if sub_n.as_ref().is_some_and(|bm| !bm.is_set(i))
                || str_n.as_ref().is_some_and(|bm| !bm.is_set(i))
            {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            let sub = sub_v[i].as_str(sub_b);
            let s = str_v[i].as_str(str_b);
            let pos = poss[i];
            if pos <= 0 {
                out.push(0);
                continue;
            }
            // Spark UTF8String.indexOf("", start) returns 0 for any start >= 0 -> 1-based result is 1.
            if sub.is_empty() {
                out.push(1);
                continue;
            }
            let start_char = (pos - 1) as usize;
            let char_len = s.chars().count();
            if start_char > char_len {
                out.push(0);
                continue;
            }
            let byte_off = s.char_indices().nth(start_char).map(|(b, _)| b).unwrap_or(s.len());
            let found = s[byte_off..]
                .find(sub)
                .map(|rel_b| (start_char + s[byte_off..byte_off + rel_b].chars().count() + 1) as i32)
                .unwrap_or(0);
            out.push(found);
        }
        Ok(Vector::Flat(FlatVector::Int32 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 5. spark.case_convert@1 (`lower` / `upper`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaseConvertPayload {
    pub upper: bool,
}

impl CaseConvertPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize case_convert payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid case_convert payload: {e}"))
    }
}

struct SparkCaseConvertUdf;

impl ScalarUdf for SparkCaseConvertUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "case_convert", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument("case_convert expects 1 arg".into()).into());
        }
        Ok(ResolvedSignature { argument_types: vec![DataType::Utf8] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let cfg = CaseConvertPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkCaseConvertBound { upper: cfg.upper }),
        ))
    }
}

struct SparkCaseConvertBound {
    upper: bool,
}
impl BoundUdf for SparkCaseConvertBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkCaseConvertState { upper: self.upper }))
    }
}
struct SparkCaseConvertState {
    upper: bool,
}
impl UdfState for SparkCaseConvertState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views, buffers, nulls, .. }) = &batch.args()[0] else {
            return Err(UdfFatalError::ContractViolation("case_convert expected Utf8".into()).into());
        };
        let mut out = StringViewBuilder::with_capacity(n);
        for i in 0..n {
            if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.append_null();
                continue;
            }
            let s = views[i].as_str(buffers);
            let converted = if self.upper { s.to_uppercase() } else { s.to_lowercase() };
            out.try_append_str(&converted)
                .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// 6. spark.uuid@1 (`uuid()`)
// ---------------------------------------------------------------------------

struct SparkUuidUdf;

impl ScalarUdf for SparkUuidUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "uuid", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if !req.argument_types.is_empty() {
            return Err(UdfValueError::InvalidArgument("uuid expects 0 args".into()).into());
        }
        Ok(ResolvedSignature { argument_types: Vec::new() })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        _arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Volatile,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::CalledOnNullInput,
            },
            Arc::new(SparkUuidBound),
        ))
    }
}

struct SparkUuidBound;
impl BoundUdf for SparkUuidBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkUuidState))
    }
}
struct SparkUuidState;
impl UdfState for SparkUuidState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let mut out = StringViewBuilder::with_capacity(n);
        let mut buf = Uuid::encode_buffer();
        for _ in 0..n {
            let u = Uuid::new_v4();
            let s = u.hyphenated().encode_lower(&mut buf);
            out.try_append_str(s)
                .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
        }
        Ok(Vector::Flat(out.finish()))
    }
}
