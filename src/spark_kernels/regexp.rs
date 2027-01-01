//! Vectorized Spark regular-expression scalar kernels:
//! - `spark.regexp_extract@1` (`regexp_extract(str, regexp[, idx])`)
//! - `spark.regexp_replace@1` (`regexp_replace(str, regexp, rep[, pos])`)
//! - `spark.regexp_like@1` (`regexp_like` / `regexp` / `rlike`)
//! - `spark.regexp_count@1` (`regexp_count`)
//! - `spark.regexp_substr@1` (`regexp_substr`)
//! - `spark.regexp_instr@1` (`regexp_instr(str, regexp[, idx])`)

use std::sync::Arc;

use goose_common::{ErrorCode, UserErrorDetail};
use goose_function::{
    BoundUdf, DriverContext, EvalContext, FunctionError, FunctionId, NullHandling, ResolveRequest,
    ResolvedSignature, ScalarBatch, ScalarUdf, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{Fallibility, Volatility};
use goose_types::DataType;
use goose_vector::{FlatVector, MutableBitmap, MutableBuffer, StringViewBuilder, Vector};
use regex::{Captures, Regex, RegexBuilder};

use crate::errors::{SparkErrorSite, SparkExceptionKind};

use super::{KERNEL_VERSION, SPARK_NAMESPACE};

/// Per-row and per-batch output caps for `regexp_replace` to prevent memory DoS.
const MAX_REPLACE_ROW_BYTES: usize = 16 * 1024 * 1024;
const MAX_REPLACE_BATCH_BYTES: usize = 64 * 1024 * 1024;
/// Raw pattern byte length cap enforced before translation/allocation.
const MAX_REGEX_PATTERN_LEN: usize = 4096;
/// Compiled regex DFA/NFA size limit per pattern.
const REGEX_SIZE_LIMIT: usize = 10 * 1024 * 1024;

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkRegexpExtractUdf))?;
    builder.register_scalar(Arc::new(SparkRegexpReplaceUdf))?;
    builder.register_scalar(Arc::new(SparkRegexpLikeUdf))?;
    builder.register_scalar(Arc::new(SparkRegexpCountUdf))?;
    builder.register_scalar(Arc::new(SparkRegexpSubstrUdf))?;
    builder.register_scalar(Arc::new(SparkRegexpInstrUdf))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Spark structured regex errors
// ---------------------------------------------------------------------------

fn invalid_pattern_error(func_name: &str, pattern: &str) -> UdfValueError {
    let spark = SparkErrorSite::new("INVALID_PARAMETER_VALUE.PATTERN", SparkExceptionKind::Runtime)
        .error(vec![
            format!("`{func_name}`"),
            "`regexp`".into(),
            format!("'{pattern}'"),
        ]);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "INVALID_PARAMETER_VALUE.PATTERN".into(),
            sqlstate: Some("22023".into()),
            exception_kind: Some(SparkExceptionKind::Runtime.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

fn invalid_group_index_error(func_name: &str, idx: i32, group_count: usize) -> UdfValueError {
    let spark =
        SparkErrorSite::new("INVALID_PARAMETER_VALUE.REGEX_GROUP_INDEX", SparkExceptionKind::Runtime)
            .error(vec![
                format!("`{func_name}`"),
                "`idx`".into(),
                idx.to_string(),
                group_count.to_string(),
            ]);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "INVALID_PARAMETER_VALUE.REGEX_GROUP_INDEX".into(),
            sqlstate: Some("22023".into()),
            exception_kind: Some(SparkExceptionKind::Runtime.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

fn invalid_regexp_replace_error(
    source: &str,
    pattern: &str,
    replacement: &str,
    position: i32,
) -> UdfValueError {
    let spark = SparkErrorSite::new("INVALID_REGEXP_REPLACE", SparkExceptionKind::Runtime).error(
        vec![
            source.to_string(),
            pattern.to_string(),
            replacement.to_string(),
            position.to_string(),
        ],
    );
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "INVALID_REGEXP_REPLACE".into(),
            sqlstate: Some("22023".into()),
            exception_kind: Some(SparkExceptionKind::Runtime.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

pub(crate) fn unsupported_regexp_error(reason: &str) -> UdfValueError {
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: format!("[U-regexp] {reason}"),
        detail: UserErrorDetail {
            error_class: "U-regexp".into(),
            sqlstate: None,
            exception_kind: None,
            parameters: Vec::new(),
        },
    }
}

// ---------------------------------------------------------------------------
// Java-to-Rust regex dialect translator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum RegexpTranslateErr {
    Unsupported(String),
    InvalidPattern,
}

#[derive(Debug, Clone, Copy, Default)]
struct JavaFlags {
    dotall: bool,
    multiline: bool,
    unicode_cc: bool,
    unicode_case: bool,
    case_insensitive: bool,
    unix_lines: bool,
}

impl JavaFlags {
    #[inline]
    fn ascii_case_insensitive(self) -> bool {
        self.case_insensitive && !(self.unicode_case || self.unicode_cc)
    }

    #[inline]
    fn unicode_case_insensitive(self) -> bool {
        self.case_insensitive && (self.unicode_case || self.unicode_cc)
    }
}

#[derive(Debug, Clone)]
pub struct TranslatedJavaRegex {
    pub rust_pattern: String,
    pub has_non_multiline_dollar: bool,
    pub unix_lines_on_dollar: bool,
    pub can_match_line_terminator: bool,
    pub has_multiline_non_unix: bool,
    pub has_multiline_caret: bool,
    pub has_backslash_z: bool,
    pub has_word_boundary: bool,
}

fn translate_java_posix_class(name: &str, negated: bool, unicode_cc: bool) -> Option<&'static str> {
    if unicode_cc {
        return None;
    }
    Some(match (name, negated) {
        ("Lower", false) => "[a-z]",
        ("Lower", true) => "[^a-z]",
        ("Upper", false) => "[A-Z]",
        ("Upper", true) => "[^A-Z]",
        ("ASCII", false) => "[\\x00-\\x7F]",
        ("ASCII", true) => "[^\\x00-\\x7F]",
        ("Alpha", false) => "[A-Za-z]",
        ("Alpha", true) => "[^A-Za-z]",
        ("Digit", false) => "[0-9]",
        ("Digit", true) => "[^0-9]",
        ("Alnum", false) => "[A-Za-z0-9]",
        ("Alnum", true) => "[^A-Za-z0-9]",
        ("Punct", false) => "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~]",
        ("Punct", true) => "[^!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~]",
        ("Graph", false) => "[\\x21-\\x7E]",
        ("Graph", true) => "[^\\x21-\\x7E]",
        ("Print", false) => "[\\x20-\\x7E]",
        ("Print", true) => "[^\\x20-\\x7E]",
        ("Blank", false) => "[ \\t]",
        ("Blank", true) => "[^ \\t]",
        ("Cntrl", false) => "[\\x00-\\x1F\\x7F]",
        ("Cntrl", true) => "[^\\x00-\\x1F\\x7F]",
        ("XDigit", false) => "[0-9A-Fa-f]",
        ("XDigit", true) => "[^0-9A-Fa-f]",
        ("Space", false) => "[ \\t\\n\\x0B\\x0C\\r]",
        ("Space", true) => "[^ \\t\\n\\x0B\\x0C\\r]",
        _ => return None,
    })
}

/// Checks whether a non-multiline `$` at index `dollar_idx` in `chars` is strictly in tail position
/// (i.e. only followed by closing parens `)` or alternation `|` or end-of-pattern, never another
/// matching token like `\n` in `a$\n`).
fn dollar_is_at_tail(chars: &[char], dollar_idx: usize) -> bool {
    let mut j = dollar_idx + 1;
    while j < chars.len() {
        match chars[j] {
            ')' => j += 1,
            '|' => return true,
            _ => return false,
        }
    }
    true
}

fn push_quoted_literal(out: &mut String, literal: &str, ascii_ci: bool, in_class: bool) {
    for ch in literal.chars() {
        if ascii_ci && ch.is_ascii_alphabetic() {
            let lo = ch.to_ascii_lowercase();
            let hi = ch.to_ascii_uppercase();
            if in_class {
                out.push(lo);
                out.push(hi);
            } else {
                out.push('[');
                out.push(hi);
                out.push(lo);
                out.push(']');
            }
        } else {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            out.push_str(&regex::escape(s));
        }
    }
}

fn is_case_asymmetric_posix_or_unicode_prop(prop: &str) -> bool {
    matches!(
        prop,
        "Lower"
            | "Upper"
            | "Lu"
            | "Ll"
            | "Lt"
            | "LC"
            | "L&"
            | "IsLowercase"
            | "IsUppercase"
            | "IsTitlecase"
            | "Uppercase_Letter"
            | "Lowercase_Letter"
            | "Titlecase_Letter"
            | "Cased_Letter"
    )
}

fn range_spans_line_terminator(start: char, end: char) -> bool {
    if start > end {
        return false;
    }
    ['\n', '\r', '\u{0085}', '\u{2028}', '\u{2029}']
        .iter()
        .any(|&t| (start..=end).contains(&t))
}

/// Translates a Java `java.util.regex.Pattern` string into a Rust `regex` string.
///
/// Key dialect differences handled explicitly:
/// - Raw pattern length cap (`MAX_REGEX_PATTERN_LEN`) enforced before translation/allocation.
/// - Default ASCII character classes (`\w`, `\W`, `\d`, `\D`, `\s`, `\S`, `\b`, `\B`) unless `(?U)` is active.
/// - Java `(?i)` uses ASCII-only case folding unless `(?u)` or `(?U)` is also active.
/// - Java `\Q...\E` literal quoting is escaped into Rust `regex` literals.
/// - Java `.` excludes `\r`, `\n`, `\u{0085}`, `\u{2028}`, `\u{2029}` unless `(?s)` is active (`[^\n]` under `(?d)`).
/// - Java non-multiline `$` is rejected with `U-regexp` when not at tail position (e.g. `a$\n`),
///   or at runtime when the subject ends with a line terminator and the pattern can match one.
/// - Unsupported Java regex features (lookarounds, atomic groups, possessive quantifiers, backreferences,
///   `\k<name>`, `\Z`, `\G`, `\X`, `\R`, `\h`/`\H`, `\v`/`\V`, `\0nn`, `\cX`) fail closed with `U-regexp`.
pub fn translate_java_regex(pattern: &str) -> Result<TranslatedJavaRegex, RegexpTranslateErr> {
    if pattern.len() > MAX_REGEX_PATTERN_LEN {
        return Err(RegexpTranslateErr::Unsupported(format!(
            "regex pattern length {} exceeds limit {MAX_REGEX_PATTERN_LEN}",
            pattern.len()
        )));
    }
    let chars: Vec<char> = pattern.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut out = String::with_capacity(pattern.len() + 16);
    let mut flag_stack: Vec<JavaFlags> = vec![JavaFlags::default()];
    let mut class_depth = 0usize;
    let mut class_start = false;
    let mut has_non_multiline_dollar = false;
    let mut unix_lines_on_dollar = false;
    let mut can_match_line_terminator = false;
    let mut has_multiline_non_unix = false;
    let mut has_multiline_caret = false;
    let mut has_backslash_z = false;
    let mut has_word_boundary = false;
    let mut prev_was_quantifier = false;

    while i < n {
        let ch = chars[i];
        let flags = *flag_stack.last().unwrap();

        if ch == '\\' {
            prev_was_quantifier = false;
            if i + 1 >= n {
                return Err(RegexpTranslateErr::InvalidPattern);
            }
            let next = chars[i + 1];
            if next == 'Q' {
                if class_depth > 0 && flags.ascii_case_insensitive() {
                    return Err(RegexpTranslateErr::Unsupported(
                        "\\Q...\\E inside character class under ASCII-only (?i) is not supported".into(),
                    ));
                }
                // Escape literal text between \Q and \E (or end of pattern) for Rust regex.
                let mut j = i + 2;
                let mut quoted = String::new();
                while j < n {
                    if chars[j] == '\\' && j + 1 < n && chars[j + 1] == 'E' {
                        j += 2;
                        break;
                    }
                    if matches!(chars[j], '\n' | '\r' | '\u{0085}' | '\u{2028}' | '\u{2029}') {
                        can_match_line_terminator = true;
                    }
                    quoted.push(chars[j]);
                    j += 1;
                }
                push_quoted_literal(&mut out, &quoted, flags.ascii_case_insensitive(), class_depth > 0);
                if class_depth > 0 && !quoted.is_empty() {
                    class_start = false;
                }
                i = j;
                continue;
            }
            if next == 'E' {
                // Stray \E outside \Q is a no-op in Java.
                i += 2;
                continue;
            }
            if next == '0' {
                return Err(RegexpTranslateErr::Unsupported(
                    "Java octal regex escapes (\\0nn) are not supported".into(),
                ));
            }
            if next == 'c' {
                return Err(RegexpTranslateErr::Unsupported(
                    "Java control regex escapes (\\cX) are not supported".into(),
                ));
            }
            if matches!(next, 'n' | 'r' | 'x' | 'u') {
                can_match_line_terminator = true;
            }
            if flags.ascii_case_insensitive() && matches!(next, 'x' | 'u') {
                return Err(RegexpTranslateErr::Unsupported(format!(
                    "hex/unicode escape \\{next} under ASCII-only (?i) is not supported"
                )));
            }
            if class_depth == 0 {
                match next {
                    '1'..='9' => {
                        return Err(RegexpTranslateErr::Unsupported(
                            "regex backreferences (\\1..\\9) are not supported".into(),
                        ));
                    }
                    'k' if i + 2 < n && chars[i + 2] == '<' => {
                        return Err(RegexpTranslateErr::Unsupported(
                            "named regex backreferences (\\k<name>) are not supported".into(),
                        ));
                    }
                    'Z' => {
                        return Err(RegexpTranslateErr::Unsupported(
                            "regex anchor \\Z is not supported".into(),
                        ));
                    }
                    'z' => {
                        has_backslash_z = true;
                        out.push_str("\\z");
                        i += 2;
                        continue;
                    }
                    'G' | 'X' | 'R' | 'h' | 'H' | 'v' | 'V' => {
                        return Err(RegexpTranslateErr::Unsupported(format!(
                            "Java regex escape \\{next} is not supported"
                        )));
                    }
                    'd' => {
                        out.push_str(if flags.unicode_cc { "\\d" } else { "[0-9]" });
                        i += 2;
                        continue;
                    }
                    'D' => {
                        can_match_line_terminator = true;
                        out.push_str(if flags.unicode_cc { "\\D" } else { "[^0-9]" });
                        i += 2;
                        continue;
                    }
                    'w' => {
                        out.push_str(if flags.unicode_cc { "\\w" } else { "[A-Za-z0-9_]" });
                        i += 2;
                        continue;
                    }
                    'W' => {
                        can_match_line_terminator = true;
                        out.push_str(if flags.unicode_cc { "\\W" } else { "[^A-Za-z0-9_]" });
                        i += 2;
                        continue;
                    }
                    's' => {
                        can_match_line_terminator = true;
                        out.push_str(if flags.unicode_cc { "\\s" } else { "[ \\t\\n\\x0B\\x0C\\r]" });
                        i += 2;
                        continue;
                    }
                    'S' => {
                        can_match_line_terminator = true;
                        out.push_str(if flags.unicode_cc { "\\S" } else { "[^ \\t\\n\\x0B\\x0C\\r]" });
                        i += 2;
                        continue;
                    }
                    'b' => {
                        // JDK 17 `\b`/`\B` word-char classification differs from Rust's Unicode `\b`
                        // on non-ASCII code points (e.g. U+203F); fail closed at runtime on non-ASCII.
                        has_word_boundary = true;
                        out.push_str("\\b");
                        i += 2;
                        continue;
                    }
                    'B' => {
                        has_word_boundary = true;
                        out.push_str("\\B");
                        i += 2;
                        continue;
                    }
                    'p' | 'P' if i + 2 < n && chars[i + 2] == '{' => {
                        // Bounded property name scan (<= 64 chars) avoids O(n^2) on unclosed `\p{`.
                        let limit = (i + 3 + 64).min(n);
                        if let Some(close) = chars[i + 3..limit].iter().position(|&c| c == '}') {
                            let prop: String = chars[i + 3..i + 3 + close].iter().collect();
                            if next == 'P'
                                || matches!(prop.as_str(), "Space" | "ASCII" | "Cntrl" | "C" | "Cc" | "Z" | "Zl" | "Zp")
                            {
                                can_match_line_terminator = true;
                            }
                            if flags.ascii_case_insensitive()
                                && (is_case_asymmetric_posix_or_unicode_prop(&prop)
                                    || translate_java_posix_class(&prop, next == 'P', flags.unicode_cc)
                                        .is_none())
                            {
                                return Err(RegexpTranslateErr::Unsupported(format!(
                                    "character property \\{next}{{{prop}}} under ASCII-only (?i) is not supported"
                                )));
                            }
                            if let Some(repl) =
                                translate_java_posix_class(&prop, next == 'P', flags.unicode_cc)
                            {
                                out.push_str(repl);
                                i = i + 3 + close + 1;
                                continue;
                            }
                            if prop.starts_with("java") || prop.starts_with("In") {
                                return Err(RegexpTranslateErr::Unsupported(format!(
                                    "Java regex character property \\{next}{{{prop}}} is not supported"
                                )));
                            }
                        }
                    }
                    _ => {}
                }
            } else {
                // Inside character class `[...]`.
                class_start = false;
                match next {
                    'h' | 'H' | 'v' | 'V' => {
                        return Err(RegexpTranslateErr::Unsupported(format!(
                            "Java regex escape \\{next} in character class is not supported"
                        )));
                    }
                    'd' => {
                        out.push_str(if flags.unicode_cc { "\\d" } else { "0-9" });
                        i += 2;
                        continue;
                    }
                    'D' => {
                        can_match_line_terminator = true;
                        out.push_str(if flags.unicode_cc { "\\D" } else { "[^0-9]" });
                        i += 2;
                        continue;
                    }
                    'w' => {
                        out.push_str(if flags.unicode_cc { "\\w" } else { "A-Za-z0-9_" });
                        i += 2;
                        continue;
                    }
                    'W' => {
                        can_match_line_terminator = true;
                        out.push_str(if flags.unicode_cc { "\\W" } else { "[^A-Za-z0-9_]" });
                        i += 2;
                        continue;
                    }
                    's' => {
                        can_match_line_terminator = true;
                        out.push_str(if flags.unicode_cc { "\\s" } else { " \\t\\n\\x0B\\x0C\\r" });
                        i += 2;
                        continue;
                    }
                    'S' => {
                        can_match_line_terminator = true;
                        out.push_str(if flags.unicode_cc { "\\S" } else { "[^ \\t\\n\\x0B\\x0C\\r]" });
                        i += 2;
                        continue;
                    }
                    'p' | 'P' if i + 2 < n && chars[i + 2] == '{' => {
                        let limit = (i + 3 + 64).min(n);
                        if let Some(close) = chars[i + 3..limit].iter().position(|&c| c == '}') {
                            let prop: String = chars[i + 3..i + 3 + close].iter().collect();
                            if next == 'P'
                                || matches!(prop.as_str(), "Space" | "ASCII" | "Cntrl" | "C" | "Cc" | "Z" | "Zl" | "Zp")
                            {
                                can_match_line_terminator = true;
                            }
                            if flags.ascii_case_insensitive()
                                && (is_case_asymmetric_posix_or_unicode_prop(&prop)
                                    || translate_java_posix_class(&prop, next == 'P', flags.unicode_cc)
                                        .is_none())
                            {
                                return Err(RegexpTranslateErr::Unsupported(format!(
                                    "character property \\{next}{{{prop}}} under ASCII-only (?i) is not supported"
                                )));
                            }
                            if let Some(repl) =
                                translate_java_posix_class(&prop, next == 'P', flags.unicode_cc)
                            {
                                out.push_str(repl);
                                i = i + 3 + close + 1;
                                continue;
                            }
                            if prop.starts_with("java") || prop.starts_with("In") {
                                return Err(RegexpTranslateErr::Unsupported(format!(
                                    "Java regex character property \\{next}{{{prop}}} is not supported"
                                )));
                            }
                        }
                    }
                    _ => {}
                }
                // Check if this escaped character is the left endpoint of a range (`\x-y`).
                if i + 3 < n && chars[i + 2] == '-' && chars[i + 3] != ']' {
                    can_match_line_terminator = true;
                    if flags.ascii_case_insensitive() {
                        return Err(RegexpTranslateErr::Unsupported(
                            "escaped character class range under ASCII-only (?i) is not supported"
                                .into(),
                        ));
                    }
                }
            }
            out.push('\\');
            out.push(next);
            i += 2;
            continue;
        }

        if class_depth > 0 {
            if ch == '[' {
                class_depth += 1;
                class_start = true;
                out.push('[');
                i += 1;
                continue;
            }
            if ch == ']' && !class_start {
                class_depth -= 1;
                out.push(']');
                i += 1;
                continue;
            }
            if class_start && ch == '^' {
                can_match_line_terminator = true;
                out.push('^');
                i += 1;
                continue;
            }
            if matches!(ch, '\n' | '\r' | '\u{0085}' | '\u{2028}' | '\u{2029}') {
                can_match_line_terminator = true;
            }
            class_start = false;
            // Handle character class ranges `ch-end` (for both line-terminator tracking and ASCII (?i)).
            if i + 2 < n && chars[i + 1] == '-' && chars[i + 2] != ']' {
                let end = chars[i + 2];
                if end == '\\' {
                    can_match_line_terminator = true;
                    if flags.ascii_case_insensitive() {
                        return Err(RegexpTranslateErr::Unsupported(
                            "escaped character class range under ASCII-only (?i) is not supported".into(),
                        ));
                    }
                    out.push(ch);
                    i += 1;
                    continue;
                }
                if ch > end {
                    return Err(RegexpTranslateErr::InvalidPattern);
                }
                if range_spans_line_terminator(ch, end) {
                    can_match_line_terminator = true;
                }
                if flags.ascii_case_insensitive() {
                    let same_lower = ch.is_ascii_lowercase() && end.is_ascii_lowercase();
                    let same_upper = ch.is_ascii_uppercase() && end.is_ascii_uppercase();
                    if same_lower || same_upper {
                        out.push(ch.to_ascii_lowercase());
                        out.push('-');
                        out.push(end.to_ascii_lowercase());
                        out.push(ch.to_ascii_uppercase());
                        out.push('-');
                        out.push(end.to_ascii_uppercase());
                        i += 3;
                        continue;
                    }
                    let overlaps_ascii_alpha =
                        (ch as u32) <= (b'z' as u32) && (end as u32) >= (b'A' as u32);
                    if overlaps_ascii_alpha {
                        return Err(RegexpTranslateErr::Unsupported(
                            "mixed-case or non-letter character class range under ASCII-only (?i) is not supported"
                                .into(),
                        ));
                    }
                }
                out.push(ch);
                out.push('-');
                out.push(end);
                i += 3;
                continue;
            }
            if flags.ascii_case_insensitive() && ch.is_ascii_alphabetic() {
                out.push(ch.to_ascii_lowercase());
                out.push(ch.to_ascii_uppercase());
                i += 1;
                continue;
            }
            out.push(ch);
            i += 1;
            continue;
        }

        // Outside character class:
        match ch {
            '[' => {
                prev_was_quantifier = false;
                class_depth = 1;
                class_start = true;
                out.push('[');
                i += 1;
            }
            '(' => {
                prev_was_quantifier = false;
                if i + 1 < n && chars[i + 1] == '?' {
                    if i + 2 >= n {
                        return Err(RegexpTranslateErr::InvalidPattern);
                    }
                    match chars[i + 2] {
                        '=' | '!' => {
                            return Err(RegexpTranslateErr::Unsupported(
                                "regex lookahead assertions are not supported".into(),
                            ));
                        }
                        '>' => {
                            return Err(RegexpTranslateErr::Unsupported(
                                "atomic regex groups (?>...) are not supported".into(),
                            ));
                        }
                        '<' => {
                            if i + 3 < n && matches!(chars[i + 3], '=' | '!') {
                                return Err(RegexpTranslateErr::Unsupported(
                                    "regex lookbehind assertions are not supported".into(),
                                ));
                            }
                            // Named capturing group `(?<name>...)`: validate Java `Pattern.groupname`
                            // (`[A-Za-z][A-Za-z0-9]*`) and emit directly so ASCII `(?i)` never
                            // expands its letters.
                            let Some(rel_close) = chars[i + 3..].iter().position(|&c| c == '>') else {
                                return Err(RegexpTranslateErr::InvalidPattern);
                            };
                            let close = i + 3 + rel_close;
                            let gname = &chars[i + 3..close];
                            if gname.is_empty()
                                || !gname[0].is_ascii_alphabetic()
                                || !gname[1..].iter().all(|c| c.is_ascii_alphanumeric())
                            {
                                return Err(RegexpTranslateErr::InvalidPattern);
                            }
                            let cur = *flag_stack.last().unwrap();
                            flag_stack.push(cur);
                            out.push_str("(?<");
                            for &c in gname {
                                out.push(c);
                            }
                            out.push('>');
                            i = close + 1;
                        }
                        ':' => {
                            let cur = *flag_stack.last().unwrap();
                            flag_stack.push(cur);
                            out.push_str("(?:");
                            i += 3;
                        }
                        c if matches!(c, 'i' | 'd' | 'm' | 's' | 'u' | 'x' | 'U' | '-') => {
                            let mut j = i + 2;
                            let old_flags = *flag_stack.last().unwrap();
                            let mut new_flags = old_flags;
                            let mut enabling = true;
                            let mut rust_on = String::new();
                            let mut rust_off = String::new();
                            while j < n && chars[j] != ')' && chars[j] != ':' {
                                let fc = chars[j];
                                match fc {
                                    '-' => {
                                        if !enabling {
                                            return Err(RegexpTranslateErr::InvalidPattern);
                                        }
                                        enabling = false;
                                    }
                                    'i' => {
                                        new_flags.case_insensitive = enabling;
                                    }
                                    'm' => {
                                        new_flags.multiline = enabling;
                                        if enabling {
                                            rust_on.push('m');
                                        } else {
                                            rust_off.push('m');
                                        }
                                    }
                                    's' => {
                                        new_flags.dotall = enabling;
                                    }
                                    'x' => {
                                        if enabling {
                                            return Err(RegexpTranslateErr::Unsupported(
                                                "regex comments mode (?x) is not supported".into(),
                                            ));
                                        }
                                    }
                                    'U' => {
                                        new_flags.unicode_cc = enabling;
                                    }
                                    'd' => {
                                        new_flags.unix_lines = enabling;
                                    }
                                    'u' => {
                                        new_flags.unicode_case = enabling;
                                    }
                                    _ => return Err(RegexpTranslateErr::InvalidPattern),
                                }
                                j += 1;
                            }
                            if j >= n {
                                return Err(RegexpTranslateErr::InvalidPattern);
                            }
                            // Only enable Rust's Unicode `(?i)` when Java UNICODE_CASE (`(?u)` or `(?U)`) is active.
                            if new_flags.unicode_case_insensitive() && !old_flags.unicode_case_insensitive() {
                                rust_on.push('i');
                            } else if !new_flags.unicode_case_insensitive()
                                && old_flags.unicode_case_insensitive()
                            {
                                rust_off.push('i');
                            }
                            if new_flags.multiline && !new_flags.unix_lines {
                                has_multiline_non_unix = true;
                            }
                            let is_scoped = chars[j] == ':';
                            if is_scoped {
                                flag_stack.push(new_flags);
                                if rust_on.is_empty() && rust_off.is_empty() {
                                    out.push_str("(?:");
                                } else {
                                    out.push_str("(?");
                                    out.push_str(&rust_on);
                                    if !rust_off.is_empty() {
                                        out.push('-');
                                        out.push_str(&rust_off);
                                    }
                                    out.push(':');
                                }
                            } else {
                                *flag_stack.last_mut().unwrap() = new_flags;
                                if !rust_on.is_empty() || !rust_off.is_empty() {
                                    out.push_str("(?");
                                    out.push_str(&rust_on);
                                    if !rust_off.is_empty() {
                                        out.push('-');
                                        out.push_str(&rust_off);
                                    }
                                    out.push(')');
                                }
                            }
                            i = j + 1;
                        }
                        _ => return Err(RegexpTranslateErr::InvalidPattern),
                    }
                } else {
                    let cur = *flag_stack.last().unwrap();
                    flag_stack.push(cur);
                    out.push('(');
                    i += 1;
                }
            }
            ')' => {
                prev_was_quantifier = false;
                if flag_stack.len() > 1 {
                    flag_stack.pop();
                }
                out.push(')');
                i += 1;
            }
            '.' => {
                prev_was_quantifier = false;
                if flags.dotall {
                    can_match_line_terminator = true;
                    out.push_str("(?s:.)");
                } else if flags.unix_lines {
                    out.push_str("[^\\n]");
                } else {
                    out.push_str("[^\\n\\r\\u{0085}\\u{2028}\\u{2029}]");
                }
                i += 1;
            }
            '^' => {
                prev_was_quantifier = false;
                if flags.multiline {
                    has_multiline_caret = true;
                }
                out.push('^');
                i += 1;
            }
            '$' => {
                prev_was_quantifier = false;
                if !flags.multiline {
                    if !dollar_is_at_tail(&chars, i) {
                        return Err(RegexpTranslateErr::Unsupported(
                            "non-terminal Java `$` anchor before trailing tokens (e.g. `a$\\n`) is not supported"
                                .into(),
                        ));
                    }
                    has_non_multiline_dollar = true;
                    unix_lines_on_dollar = flags.unix_lines;
                }
                out.push('$');
                i += 1;
            }
            '*' | '+' | '?' => {
                if ch == '+' && prev_was_quantifier {
                    return Err(RegexpTranslateErr::Unsupported(
                        "possessive regex quantifiers (*+, ++, ?+, {n,m}+) are not supported".into(),
                    ));
                }
                if i + 1 < n && chars[i + 1] == '+' {
                    return Err(RegexpTranslateErr::Unsupported(
                        "possessive regex quantifiers (*+, ++, ?+, {n,m}+) are not supported".into(),
                    ));
                }
                out.push(ch);
                prev_was_quantifier = true;
                i += 1;
            }
            '{' => {
                let mut j = i + 1;
                let mut has_digits = false;
                while j < n && chars[j].is_ascii_digit() {
                    has_digits = true;
                    j += 1;
                }
                if has_digits && j < n && chars[j] == ',' {
                    j += 1;
                    while j < n && chars[j].is_ascii_digit() {
                        j += 1;
                    }
                }
                if has_digits && j < n && chars[j] == '}' {
                    for &c in &chars[i..=j] {
                        out.push(c);
                    }
                    prev_was_quantifier = true;
                    i = j + 1;
                } else {
                    prev_was_quantifier = false;
                    out.push('{');
                    i += 1;
                }
            }
            _ => {
                prev_was_quantifier = false;
                if matches!(ch, '\n' | '\r' | '\u{0085}' | '\u{2028}' | '\u{2029}') {
                    can_match_line_terminator = true;
                }
                if flags.ascii_case_insensitive() && ch.is_ascii_alphabetic() {
                    out.push('[');
                    out.push(ch.to_ascii_uppercase());
                    out.push(ch.to_ascii_lowercase());
                    out.push(']');
                } else {
                    out.push(ch);
                }
                i += 1;
            }
        }
    }

    Ok(TranslatedJavaRegex {
        rust_pattern: out,
        has_non_multiline_dollar,
        unix_lines_on_dollar,
        can_match_line_terminator,
        has_multiline_non_unix,
        has_multiline_caret,
        has_backslash_z,
        has_word_boundary,
    })
}

#[derive(Clone)]
pub(crate) struct CompiledSparkRegex {
    re: Regex,
    has_non_multiline_dollar: bool,
    unix_lines_on_dollar: bool,
    can_match_line_terminator: bool,
    has_multiline_non_unix: bool,
    has_multiline_caret: bool,
    has_backslash_z: bool,
    has_word_boundary: bool,
}

fn compile_spark_regex(func_name: &str, pattern: &str) -> Result<CompiledSparkRegex, UdfValueError> {
    let translated = translate_java_regex(pattern).map_err(|e| match e {
        RegexpTranslateErr::Unsupported(reason) => unsupported_regexp_error(&reason),
        RegexpTranslateErr::InvalidPattern => invalid_pattern_error(func_name, pattern),
    })?;
    let re = RegexBuilder::new(&translated.rust_pattern)
        .size_limit(REGEX_SIZE_LIMIT)
        .build()
        .map_err(|_| invalid_pattern_error(func_name, pattern))?;
    Ok(CompiledSparkRegex {
        re,
        has_non_multiline_dollar: translated.has_non_multiline_dollar,
        unix_lines_on_dollar: translated.unix_lines_on_dollar,
        can_match_line_terminator: translated.can_match_line_terminator,
        has_multiline_non_unix: translated.has_multiline_non_unix,
        has_multiline_caret: translated.has_multiline_caret,
        has_backslash_z: translated.has_backslash_z,
        has_word_boundary: translated.has_word_boundary,
    })
}

/// Compiles a Java regex for `parse_url` QUERY key extraction.
/// Unsupported Java regex constructs fail closed with `U-regexp`; invalid syntax raises
/// Java `PatternSyntaxException` (plain `IllegalArgumentException`) matching Spark 4.3.0.
pub(crate) fn compile_parse_url_query_regex(pattern: &str) -> Result<CompiledSparkRegex, UdfValueError> {
    let translated = translate_java_regex(pattern).map_err(|e| match e {
        RegexpTranslateErr::Unsupported(reason) => unsupported_regexp_error(&reason),
        RegexpTranslateErr::InvalidPattern => UdfValueError::Structured {
            code: ErrorCode::UserError,
            message: format!("java.util.regex.PatternSyntaxException: Invalid regex pattern: {pattern}"),
            detail: UserErrorDetail {
                error_class: String::new(),
                sqlstate: None,
                exception_kind: Some(SparkExceptionKind::PlainIllegalArgument.wire_name().into()),
                parameters: Vec::new(),
            },
        },
    })?;
    let re = RegexBuilder::new(&translated.rust_pattern)
        .size_limit(REGEX_SIZE_LIMIT)
        .build()
        .map_err(|e| UdfValueError::Structured {
            code: ErrorCode::UserError,
            message: format!("java.util.regex.PatternSyntaxException: {e}"),
            detail: UserErrorDetail {
                error_class: String::new(),
                sqlstate: None,
                exception_kind: Some(SparkExceptionKind::PlainIllegalArgument.wire_name().into()),
                parameters: Vec::new(),
            },
        })?;
    Ok(CompiledSparkRegex {
        re,
        has_non_multiline_dollar: translated.has_non_multiline_dollar,
        unix_lines_on_dollar: translated.unix_lines_on_dollar,
        can_match_line_terminator: translated.can_match_line_terminator,
        has_multiline_non_unix: translated.has_multiline_non_unix,
        has_multiline_caret: translated.has_multiline_caret,
        has_backslash_z: translated.has_backslash_z,
        has_word_boundary: translated.has_word_boundary,
    })
}

/// Returns the byte index immediately before a single trailing Java line terminator, if present.
fn trailing_line_terminator_cut(s: &str, unix_lines: bool) -> Option<usize> {
    if unix_lines {
        return s.strip_suffix('\n').map(str::len);
    }
    if let Some(prefix) = s.strip_suffix("\r\n") {
        return Some(prefix.len());
    }
    for term in ['\n', '\r', '\u{0085}', '\u{2028}', '\u{2029}'] {
        if let Some(prefix) = s.strip_suffix(term) {
            return Some(prefix.len());
        }
    }
    None
}

impl CompiledSparkRegex {
    pub(crate) fn captures_len(&self) -> usize {
        self.re.captures_len()
    }

    fn check_multiline_runtime(&self, s: &str) -> Result<(), UdfValueError> {
        if self.has_word_boundary && !s.is_ascii() {
            return Err(unsupported_regexp_error(
                "word boundary \\b/\\B on non-ASCII input differs between JDK 17 and Rust regex",
            ));
        }
        if self.has_multiline_non_unix
            && s.chars().any(|c| matches!(c, '\r' | '\u{0085}' | '\u{2028}' | '\u{2029}'))
        {
            return Err(unsupported_regexp_error(
                "multiline (?m) without (?d) on input containing CR or Unicode line terminators",
            ));
        }
        if self.has_multiline_caret && (s.is_empty() || s.ends_with('\n')) {
            return Err(unsupported_regexp_error(
                "multiline (?m) `^` on empty or newline-terminated input",
            ));
        }
        Ok(())
    }

    /// Checks whether evaluating `self` on `s` requires exact Java lookahead `$` interaction
    /// with a trailing line terminator that cannot be emulated safely without risking silent
    /// divergence. Returns `Ok(Some(cut))` when safe truncation applies, `Ok(None)` when
    /// standard Rust `$` matches Java identically, or `Err(U-regexp)` when unsafe.
    fn trailing_dollar_cut(&self, s: &str) -> Result<Option<usize>, UdfValueError> {
        self.check_multiline_runtime(s)?;
        if !self.has_non_multiline_dollar {
            return Ok(None);
        }
        let Some(cut) = trailing_line_terminator_cut(s, self.unix_lines_on_dollar) else {
            return Ok(None);
        };
        if self.has_backslash_z {
            return Err(unsupported_regexp_error(
                "non-multiline `$` combined with `\\z` on a newline-terminated string",
            ));
        }
        if self.can_match_line_terminator {
            return Err(unsupported_regexp_error(
                "non-multiline `$` with pattern matching line terminators on a newline-terminated string",
            ));
        }
        if !self.unix_lines_on_dollar && s.ends_with("\r\n") && self.re.is_match("") {
            return Err(unsupported_regexp_error(
                "non-multiline `$` with empty-matching pattern on CRLF-terminated string",
            ));
        }
        Ok(Some(cut))
    }

    fn is_match(&self, s: &str) -> Result<bool, UdfValueError> {
        if let Some(cut) = self.trailing_dollar_cut(s)? {
            return Ok(self.re.is_match(s) || self.re.is_match(&s[..cut]));
        }
        Ok(self.re.is_match(s))
    }

    pub(crate) fn first_captures<'a>(&self, s: &'a str) -> Result<Option<Captures<'a>>, UdfValueError> {
        if let Some(cut) = self.trailing_dollar_cut(s)? {
            let before = self.re.captures(&s[..cut]);
            let full = self.re.captures(s);
            return Ok(match (before, full) {
                (Some(b), Some(f)) => {
                    let bs = b.get(0).map_or(usize::MAX, |m| m.start());
                    let fs = f.get(0).map_or(usize::MAX, |m| m.start());
                    if bs <= fs { Some(b) } else { Some(f) }
                }
                (Some(b), None) => Some(b),
                (None, Some(f)) => Some(f),
                (None, None) => None,
            });
        }
        Ok(self.re.captures(s))
    }

    fn find_first<'a>(&self, s: &'a str) -> Result<Option<regex::Match<'a>>, UdfValueError> {
        if let Some(cut) = self.trailing_dollar_cut(s)? {
            let before = self.re.find(&s[..cut]);
            let full = self.re.find(s);
            return Ok(match (before, full) {
                (Some(b), Some(f)) => if b.start() <= f.start() { Some(b) } else { Some(f) },
                (Some(b), None) => Some(b),
                (None, Some(f)) => Some(f),
                (None, None) => None,
            });
        }
        Ok(self.re.find(s))
    }

    /// Counts matches using exact Java `Matcher.find()` stepping (empty match allowed immediately
    /// after a non-empty match, e.g. `regexp_count('a', 'a*') == 2`).
    /// Fails closed with `U-regexp` when an empty match must advance past a non-BMP character
    /// because Java's UTF-16 stepping splits surrogate pairs.
    fn count_matches_java(&self, target: &str) -> Result<usize, UdfValueError> {
        let mut count = 0usize;
        let mut pos = 0usize;
        while pos <= target.len() {
            let Some(m) = self.re.find_at(target, pos) else {
                break;
            };
            count += 1;
            if m.end() > m.start() {
                pos = m.end();
            } else {
                if m.end() >= target.len() {
                    break;
                }
                let next_ch = target[m.end()..].chars().next().unwrap();
                if next_ch as u32 > 0xFFFF {
                    return Err(unsupported_regexp_error(
                        "zero-length regex match stepping across non-BMP surrogate pairs",
                    ));
                }
                pos = m.end() + next_ch.len_utf8();
            }
        }
        Ok(count)
    }

    fn count_matches(&self, s: &str) -> Result<usize, UdfValueError> {
        if let Some(cut) = self.trailing_dollar_cut(s)? {
            let before_cnt = self.count_matches_java(&s[..cut])?;
            if before_cnt > 0 {
                let tail_empty = self
                    .re
                    .find_at(s, s.len())
                    .is_some_and(|m| m.start() == s.len() && m.end() == s.len());
                return Ok(before_cnt + usize::from(tail_empty));
            }
        }
        self.count_matches_java(s)
    }
}

/// Validates a literal pattern at bind time (returning `Err(RegexpTranslateErr::Unsupported(..))`
/// for unsupported Java regex constructs).
pub fn validate_java_regex_pattern(pattern: &str) -> Result<(), RegexpTranslateErr> {
    let _ = translate_java_regex(pattern)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Java Matcher.appendReplacement (Unicode-safe, bounded, exact error semantics)
// ---------------------------------------------------------------------------

enum ReplaceErr {
    InvalidReplacement,
    OutputLimitExceeded,
    Unsupported(UdfValueError),
}

fn push_bounded(out: &mut String, s: &str, max_len: usize) -> Result<(), ReplaceErr> {
    if out.len().saturating_add(s.len()) > max_len {
        return Err(ReplaceErr::OutputLimitExceeded);
    }
    out.push_str(s);
    Ok(())
}

fn push_char_bounded(out: &mut String, c: char, max_len: usize) -> Result<(), ReplaceErr> {
    if out.len().saturating_add(c.len_utf8()) > max_len {
        return Err(ReplaceErr::OutputLimitExceeded);
    }
    out.push(c);
    Ok(())
}

fn append_java_replacement(
    re: &Regex,
    caps: &Captures<'_>,
    rep: &str,
    out: &mut String,
    max_len: usize,
) -> Result<(), ReplaceErr> {
    let group_count = re.captures_len().saturating_sub(1);
    let mut chars = rep.char_indices().peekable();
    while let Some((_, ch)) = chars.next() {
        if ch == '\\' {
            let Some((_, escaped)) = chars.next() else {
                return Err(ReplaceErr::InvalidReplacement);
            };
            push_char_bounded(out, escaped, max_len)?;
        } else if ch == '$' {
            let Some((_, next)) = chars.next() else {
                return Err(ReplaceErr::InvalidReplacement);
            };
            if next == '{' {
                let Some((name_start, first_ch)) = chars.next() else {
                    return Err(ReplaceErr::InvalidReplacement);
                };
                if !first_ch.is_ascii_alphabetic() {
                    return Err(ReplaceErr::InvalidReplacement);
                }
                let mut name_end = name_start + first_ch.len_utf8();
                let mut closed = false;
                for (idx, c) in chars.by_ref() {
                    if c == '}' {
                        name_end = idx;
                        closed = true;
                        break;
                    }
                    if !c.is_ascii_alphanumeric() {
                        return Err(ReplaceErr::InvalidReplacement);
                    }
                }
                if !closed {
                    return Err(ReplaceErr::InvalidReplacement);
                }
                let gname = &rep[name_start..name_end];
                if !re.capture_names().flatten().any(|n| n == gname) {
                    return Err(ReplaceErr::InvalidReplacement);
                }
                if let Some(m) = caps.name(gname) {
                    push_bounded(out, m.as_str(), max_len)?;
                }
            } else if next.is_ascii_digit() {
                let mut ref_num = (next as u8 - b'0') as usize;
                if ref_num > group_count {
                    return Err(ReplaceErr::InvalidReplacement);
                }
                while let Some(&(_, dch)) = chars.peek() {
                    if !dch.is_ascii_digit() {
                        break;
                    }
                    let d = (dch as u8 - b'0') as usize;
                    let candidate = ref_num.saturating_mul(10).saturating_add(d);
                    if candidate > group_count {
                        break;
                    }
                    ref_num = candidate;
                    chars.next();
                }
                if let Some(m) = caps.get(ref_num) {
                    push_bounded(out, m.as_str(), max_len)?;
                }
            } else {
                return Err(ReplaceErr::InvalidReplacement);
            }
        } else {
            push_char_bounded(out, ch, max_len)?;
        }
    }
    Ok(())
}

fn eval_java_replace_all(
    compiled: &CompiledSparkRegex,
    subject: &str,
    rep: &str,
    prefix: &str,
    max_len: usize,
) -> Result<String, ReplaceErr> {
    let mut out = String::with_capacity(prefix.len().saturating_add(subject.len()).min(max_len));
    push_bounded(&mut out, prefix, max_len)?;

    // Exact Java Matcher.replaceAll stepping: after a non-empty match, an empty match at
    // `m.end()` IS allowed (e.g. `regexp_replace('a', 'a*', 'X') == 'XX'`).
    let run_slice = |target: &str, out: &mut String| -> Result<(), ReplaceErr> {
        let mut last = 0usize;
        let mut search_pos = 0usize;
        while search_pos <= target.len() {
            let Some(caps) = compiled.re.captures_at(target, search_pos) else {
                break;
            };
            let m = caps.get(0).unwrap();
            push_bounded(out, &target[last..m.start()], max_len)?;
            append_java_replacement(&compiled.re, &caps, rep, out, max_len)?;
            last = m.end();
            if m.end() > m.start() {
                search_pos = m.end();
            } else {
                if m.end() >= target.len() {
                    break;
                }
                let next_ch = target[m.end()..].chars().next().unwrap();
                if next_ch as u32 > 0xFFFF {
                    return Err(ReplaceErr::Unsupported(unsupported_regexp_error(
                        "zero-length regex match stepping across non-BMP surrogate pairs",
                    )));
                }
                search_pos = m.end() + next_ch.len_utf8();
            }
        }
        push_bounded(out, &target[last..], max_len)?;
        Ok(())
    };

    if let Some(cut) = compiled.trailing_dollar_cut(subject).map_err(ReplaceErr::Unsupported)? {
        if compiled.re.is_match(&subject[..cut]) {
            run_slice(&subject[..cut], &mut out)?;
            push_bounded(&mut out, &subject[cut..], max_len)?;
            if let Some(caps) = compiled.re.captures_at(subject, subject.len())
                && caps.get(0).is_some_and(|m| m.start() == subject.len() && m.end() == subject.len())
            {
                append_java_replacement(&compiled.re, &caps, rep, &mut out, max_len)?;
            }
            return Ok(out);
        }
    }

    run_slice(subject, &mut out)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// 1. spark.regexp_extract@1
// ---------------------------------------------------------------------------

struct SparkRegexpExtractUdf;

impl ScalarUdf for SparkRegexpExtractUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "regexp_extract", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 3 {
            return Err(UdfValueError::InvalidArgument("regexp_extract expects 3 args".into()).into());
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
                UdfFatalError::InvalidPayload("regexp_extract expects (Utf8, Utf8, Int32)".into())
                    .into(),
            );
        }
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkRegexpExtractBound),
        ))
    }
}

struct SparkRegexpExtractBound;
impl BoundUdf for SparkRegexpExtractBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkRegexpExtractState { cache: None }))
    }
}
struct SparkRegexpExtractState {
    cache: Option<(String, CompiledSparkRegex)>,
}
impl UdfState for SparkRegexpExtractState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views: sv, buffers: sb, nulls: sn, .. }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("regexp_extract expected Utf8 arg0".into()).into());
        };
        let Vector::Flat(FlatVector::Utf8 { views: pv, buffers: pb, nulls: pn, .. }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation("regexp_extract expected Utf8 arg1".into()).into());
        };
        let Vector::Flat(FlatVector::Int32 { values: idxs, nulls: in_nulls }) = &batch.args()[2]
        else {
            return Err(UdfFatalError::ContractViolation("regexp_extract expected Int32 arg2".into()).into());
        };

        let mut out = StringViewBuilder::with_capacity(n);
        for i in 0..n {
            if sn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || pn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i))
            {
                out.append_null();
                continue;
            }
            let s = sv[i].as_str(sb);
            let pat = pv[i].as_str(pb);
            let idx = idxs[i];
            if self.cache.as_ref().is_none_or(|(k, _)| k != pat) {
                let compiled = compile_spark_regex("regexp_extract", pat)?;
                self.cache = Some((pat.to_owned(), compiled));
            }
            let compiled = &self.cache.as_ref().unwrap().1;
            let group_count = compiled.re.captures_len().saturating_sub(1);
            // Spark RegExpExtractBase.extract checks group index ONLY after matcher.find() succeeds.
            let matched = match compiled.first_captures(s)? {
                Some(caps) => {
                    if idx < 0 || (idx as usize) > group_count {
                        return Err(
                            invalid_group_index_error("regexp_extract", idx, group_count).into()
                        );
                    }
                    caps.get(idx as usize).map(|m| m.as_str()).unwrap_or("")
                }
                None => "",
            };
            out.try_append_str(matched)
                .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// 2. spark.regexp_replace@1
// ---------------------------------------------------------------------------

struct SparkRegexpReplaceUdf;

impl ScalarUdf for SparkRegexpReplaceUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "regexp_replace", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 4 {
            return Err(UdfValueError::InvalidArgument("regexp_replace expects 4 args".into()).into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Utf8, DataType::Utf8, DataType::Utf8, DataType::Int32],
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
        if arg_types != [DataType::Utf8, DataType::Utf8, DataType::Utf8, DataType::Int32] {
            return Err(UdfFatalError::InvalidPayload(
                "regexp_replace expects (Utf8, Utf8, Utf8, Int32)".into(),
            )
            .into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkRegexpReplaceBound),
        ))
    }
}

struct SparkRegexpReplaceBound;
impl BoundUdf for SparkRegexpReplaceBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkRegexpReplaceState { cache: None }))
    }
}
struct SparkRegexpReplaceState {
    cache: Option<(String, CompiledSparkRegex)>,
}
impl UdfState for SparkRegexpReplaceState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views: sv, buffers: sb, nulls: sn, .. }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("regexp_replace expected Utf8 arg0".into()).into());
        };
        let Vector::Flat(FlatVector::Utf8 { views: pv, buffers: pb, nulls: pn, .. }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation("regexp_replace expected Utf8 arg1".into()).into());
        };
        let Vector::Flat(FlatVector::Utf8 { views: rv, buffers: rb, nulls: rn, .. }) = &batch.args()[2]
        else {
            return Err(UdfFatalError::ContractViolation("regexp_replace expected Utf8 arg2".into()).into());
        };
        let Vector::Flat(FlatVector::Int32 { values: poss, nulls: posn }) = &batch.args()[3]
        else {
            return Err(UdfFatalError::ContractViolation("regexp_replace expected Int32 arg3".into()).into());
        };

        let mut out = StringViewBuilder::with_capacity(n);
        let mut batch_bytes = 0usize;
        for i in 0..n {
            if sn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || pn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || rn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || posn.as_ref().is_some_and(|bm| !bm.is_set(i))
            {
                out.append_null();
                continue;
            }
            let s = sv[i].as_str(sb);
            let pat = pv[i].as_str(pb);
            let rep = rv[i].as_str(rb);
            let pos = poss[i];
            if pos <= 0 {
                return Err(invalid_regexp_replace_error(s, pat, rep, pos).into());
            }
            if self.cache.as_ref().is_none_or(|(k, _)| k != pat) {
                let compiled = compile_spark_regex("regexp_replace", pat)?;
                self.cache = Some((pat.to_owned(), compiled));
            }
            let compiled = &self.cache.as_ref().unwrap().1;
            let char_idx = (pos - 1) as usize;
            let byte_offset = if char_idx == 0 {
                0
            } else {
                match s.char_indices().nth(char_idx) {
                    Some((off, _)) => off,
                    None => {
                        if s.len() > MAX_REPLACE_ROW_BYTES
                            || batch_bytes.saturating_add(s.len()) > MAX_REPLACE_BATCH_BYTES
                        {
                            return Err(UdfValueError::InvalidArgument(
                                "regexp_replace output exceeded memory limit".into(),
                            )
                            .into());
                        }
                        batch_bytes = batch_bytes.saturating_add(s.len());
                        out.try_append_str(s)
                            .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
                        continue;
                    }
                }
            };
            let remaining_batch = MAX_REPLACE_BATCH_BYTES.saturating_sub(batch_bytes);
            let row_cap = MAX_REPLACE_ROW_BYTES.min(remaining_batch);
            let replaced = eval_java_replace_all(
                compiled,
                &s[byte_offset..],
                rep,
                &s[..byte_offset],
                row_cap,
            )
            .map_err(|e| match e {
                ReplaceErr::InvalidReplacement => invalid_regexp_replace_error(s, pat, rep, pos),
                ReplaceErr::OutputLimitExceeded => UdfValueError::InvalidArgument(
                    "regexp_replace output exceeded size limit".into(),
                ),
                ReplaceErr::Unsupported(u) => u,
            })?;
            batch_bytes = batch_bytes.saturating_add(replaced.len());
            out.try_append_str(&replaced)
                .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?;
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// 3. spark.regexp_like@1 (`regexp_like`, `regexp`, `rlike`)
// ---------------------------------------------------------------------------

struct SparkRegexpLikeUdf;

impl ScalarUdf for SparkRegexpLikeUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "regexp_like", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument("regexp_like expects 2 args".into()).into());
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
            return Err(
                UdfFatalError::InvalidPayload("regexp_like expects (Utf8, Utf8)".into()).into(),
            );
        }
        Ok((
            UdfFacts {
                return_type: DataType::Boolean,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkRegexpLikeBound),
        ))
    }
}

struct SparkRegexpLikeBound;
impl BoundUdf for SparkRegexpLikeBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkRegexpLikeState { cache: None }))
    }
}
struct SparkRegexpLikeState {
    cache: Option<(String, CompiledSparkRegex)>,
}
impl UdfState for SparkRegexpLikeState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views: sv, buffers: sb, nulls: sn, .. }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("regexp_like expected Utf8 arg0".into()).into());
        };
        let Vector::Flat(FlatVector::Utf8 { views: pv, buffers: pb, nulls: pn, .. }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation("regexp_like expected Utf8 arg1".into()).into());
        };
        let mut values = MutableBitmap::new_all_unset(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if sn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || pn.as_ref().is_some_and(|bm| !bm.is_set(i))
            {
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            let s = sv[i].as_str(sb);
            let pat = pv[i].as_str(pb);
            if self.cache.as_ref().is_none_or(|(k, _)| k != pat) {
                let compiled = compile_spark_regex("rlike", pat)?;
                self.cache = Some((pat.to_owned(), compiled));
            }
            if self.cache.as_ref().unwrap().1.is_match(s)? {
                values.set(i);
            }
        }
        Ok(Vector::Flat(FlatVector::Boolean {
            values: values.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 4. spark.regexp_count@1
// ---------------------------------------------------------------------------

struct SparkRegexpCountUdf;

impl ScalarUdf for SparkRegexpCountUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "regexp_count", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument("regexp_count expects 2 args".into()).into());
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
            return Err(
                UdfFatalError::InvalidPayload("regexp_count expects (Utf8, Utf8)".into()).into(),
            );
        }
        Ok((
            UdfFacts {
                return_type: DataType::Int32,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkRegexpCountBound),
        ))
    }
}

struct SparkRegexpCountBound;
impl BoundUdf for SparkRegexpCountBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkRegexpCountState { cache: None }))
    }
}
struct SparkRegexpCountState {
    cache: Option<(String, CompiledSparkRegex)>,
}
impl UdfState for SparkRegexpCountState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views: sv, buffers: sb, nulls: sn, .. }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("regexp_count expected Utf8 arg0".into()).into());
        };
        let Vector::Flat(FlatVector::Utf8 { views: pv, buffers: pb, nulls: pn, .. }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation("regexp_count expected Utf8 arg1".into()).into());
        };
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if sn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || pn.as_ref().is_some_and(|bm| !bm.is_set(i))
            {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            let s = sv[i].as_str(sb);
            let pat = pv[i].as_str(pb);
            if self.cache.as_ref().is_none_or(|(k, _)| k != pat) {
                let compiled = compile_spark_regex("regexp_count", pat)?;
                self.cache = Some((pat.to_owned(), compiled));
            }
            let cnt = self.cache.as_ref().unwrap().1.count_matches(s)?;
            out.push(cnt as i32);
        }
        Ok(Vector::Flat(FlatVector::Int32 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 5. spark.regexp_substr@1
// ---------------------------------------------------------------------------

struct SparkRegexpSubstrUdf;

impl ScalarUdf for SparkRegexpSubstrUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "regexp_substr", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument("regexp_substr expects 2 args".into()).into());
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
            return Err(
                UdfFatalError::InvalidPayload("regexp_substr expects (Utf8, Utf8)".into()).into(),
            );
        }
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkRegexpSubstrBound),
        ))
    }
}

struct SparkRegexpSubstrBound;
impl BoundUdf for SparkRegexpSubstrBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkRegexpSubstrState { cache: None }))
    }
}
struct SparkRegexpSubstrState {
    cache: Option<(String, CompiledSparkRegex)>,
}
impl UdfState for SparkRegexpSubstrState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views: sv, buffers: sb, nulls: sn, .. }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("regexp_substr expected Utf8 arg0".into()).into());
        };
        let Vector::Flat(FlatVector::Utf8 { views: pv, buffers: pb, nulls: pn, .. }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation("regexp_substr expected Utf8 arg1".into()).into());
        };
        let mut out = StringViewBuilder::with_capacity(n);
        for i in 0..n {
            if sn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || pn.as_ref().is_some_and(|bm| !bm.is_set(i))
            {
                out.append_null();
                continue;
            }
            let s = sv[i].as_str(sb);
            let pat = pv[i].as_str(pb);
            if self.cache.as_ref().is_none_or(|(k, _)| k != pat) {
                let compiled = compile_spark_regex("regexp_substr", pat)?;
                self.cache = Some((pat.to_owned(), compiled));
            }
            let compiled = &self.cache.as_ref().unwrap().1;
            // Spark RegExpSubStr = NullIf(RegExpExtract(s, pat, 0), "").
            match compiled.find_first(s)? {
                Some(m) if !m.as_str().is_empty() => out
                    .try_append_str(m.as_str())
                    .map_err(|e| UdfFatalError::ContractViolation(format!("{e:?}")))?,
                _ => out.append_null(),
            }
        }
        Ok(Vector::Flat(out.finish()))
    }
}

// ---------------------------------------------------------------------------
// 6. spark.regexp_instr@1
// ---------------------------------------------------------------------------

struct SparkRegexpInstrUdf;

impl ScalarUdf for SparkRegexpInstrUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "regexp_instr", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 3 {
            return Err(UdfValueError::InvalidArgument("regexp_instr expects 3 args".into()).into());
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
                UdfFatalError::InvalidPayload("regexp_instr expects (Utf8, Utf8, Int32)".into())
                    .into(),
            );
        }
        Ok((
            UdfFacts {
                return_type: DataType::Int32,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkRegexpInstrBound),
        ))
    }
}

struct SparkRegexpInstrBound;
impl BoundUdf for SparkRegexpInstrBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkRegexpInstrState { cache: None }))
    }
}
struct SparkRegexpInstrState {
    cache: Option<(String, CompiledSparkRegex)>,
}
impl UdfState for SparkRegexpInstrState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Utf8 { views: sv, buffers: sb, nulls: sn, .. }) = &batch.args()[0]
        else {
            return Err(UdfFatalError::ContractViolation("regexp_instr expected Utf8 arg0".into()).into());
        };
        let Vector::Flat(FlatVector::Utf8 { views: pv, buffers: pb, nulls: pn, .. }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation("regexp_instr expected Utf8 arg1".into()).into());
        };
        let Vector::Flat(FlatVector::Int32 { nulls: in_nulls, .. }) = &batch.args()[2] else {
            return Err(UdfFatalError::ContractViolation("regexp_instr expected Int32 arg2".into()).into());
        };
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if sn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || pn.as_ref().is_some_and(|bm| !bm.is_set(i))
                || in_nulls.as_ref().is_some_and(|bm| !bm.is_set(i))
            {
                out.push(0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            let s = sv[i].as_str(sb);
            let pat = pv[i].as_str(pb);
            if self.cache.as_ref().is_none_or(|(k, _)| k != pat) {
                let compiled = compile_spark_regex("regexp_instr", pat)?;
                self.cache = Some((pat.to_owned(), compiled));
            }
            let compiled = &self.cache.as_ref().unwrap().1;
            // Spark 4.3.0 RegExpInStr returns 1-based Unicode code-point index of the whole match start.
            let pos1 = compiled
                .find_first(s)?
                .map(|m| (s[..m.start()].chars().count() + 1) as i32)
                .unwrap_or(0);
            out.push(pos1);
        }
        Ok(Vector::Flat(FlatVector::Int32 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}
