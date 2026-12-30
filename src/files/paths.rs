//! Local Spark file discovery. Only canonical, literal file names reach the engine.
use super::LocalFile;
use crate::{backend::check_cancelled, errors::plain_analysis, logical::Result, unsupported};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};
use tonic::Status;

fn local(input: &str) -> Result<PathBuf> {
    let path = match input.split_once(':') {
        Some((scheme, rest)) if scheme.eq_ignore_ascii_case("file") => {
            if !rest.starts_with('/') || rest.starts_with("//") && !rest.starts_with("///") {
                return Err(unsupported("source-uri", input));
            }
            format!("/{}", rest.trim_start_matches('/'))
        }
        Some((scheme, _)) if !scheme.contains('/') => return Err(unsupported("source-uri", input)),
        _ => input.to_owned(),
    };
    if path.is_empty() || path.contains('\0') {
        return Err(unsupported("scan-path", input));
    }
    // Hadoop Path cancels components before even deciding whether to glob.
    let mut normalized = PathBuf::new();
    for part in std::path::absolute(path).map_err(io_error)?.components() {
        if part == std::path::Component::ParentDir {
            normalized.pop();
        } else {
            normalized.push(part);
        }
    }
    if name(&normalized)?.contains(['{', '\\']) {
        return Err(unsupported("scan-glob", input));
    }
    Ok(normalized)
}

fn io_error(e: io::Error) -> Status {
    unsupported("scan-path", e)
}

fn checked(path: &Path, root: Option<&Path>) -> Result<PathBuf> {
    let resolved = path.canonicalize().map_err(|e| match e.kind() {
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory => missing(path),
        _ => io_error(e),
    })?;
    if root.is_some_and(|r| !resolved.starts_with(r)) {
        return Err(unsupported("source-root", path.display()));
    }
    Ok(resolved)
}

fn missing(path: &Path) -> Status {
    plain_analysis("PATH_NOT_FOUND", [format!("file:{}", path.display())])
}

fn name(path: &Path) -> Result<&str> {
    path.to_str().ok_or_else(|| unsupported("scan-path", "non-UTF-8 file name"))
}

// Match one path component. Backtrack only to the last star, so patterns
// with many stars cannot produce exponentially many candidate splits.
fn matches(pattern: &str, text: &str) -> Result<bool> {
    fn class(s: &str, ch: char) -> Result<(bool, &str)> {
        let (body, tail) = s.split_once(']').ok_or_else(|| unsupported("scan-glob", "unclosed class"))?;
        let negated = body.starts_with(['!', '^']);
        let mut chars = body[usize::from(negated)..].chars().peekable();
        let mut hit = false;
        while let Some(lo) = chars.next() {
            if chars.peek() == Some(&'-') && chars.clone().nth(1).is_some() {
                chars.next();
                let hi = chars.next().unwrap();
                hit |= (lo..=hi).contains(&ch);
            } else {
                hit |= lo == ch;
            }
        }
        Ok((hit != negated, tail))
    }
    let (mut p, mut t) = (pattern, text);
    let mut star: Option<(&str, &str)> = None;
    while let Some(ch) = t.chars().next() {
        if let Some(rest) = p.strip_prefix('*') {
            p = rest;
            star = Some((p, t));
            continue;
        }
        let (hit, next) = if let Some(rest) = p.strip_prefix('[') {
            class(rest, ch)?
        } else if let Some(token) = p.chars().next() {
            (token == '?' || token == ch, &p[token.len_utf8()..])
        } else {
            (false, p)
        };
        if hit {
            p = next;
            t = &t[ch.len_utf8()..];
        } else if let Some((suffix, from)) = star {
            p = suffix;
            t = &from[from.chars().next().unwrap().len_utf8()..];
            star = Some((p, t));
        } else {
            return Ok(false);
        }
    }
    Ok(p.trim_start_matches('*').is_empty())
}

fn expand(path: &Path, root: Option<&Path>, cancelled: &AtomicBool) -> Result<Vec<PathBuf>> {
    let mut paths = vec![PathBuf::new()];
    for part in path.components() {
        let pattern = name(Path::new(part.as_os_str()))?;
        if !pattern.contains(['*', '?', '[']) {
            for p in &mut paths {
                check_cancelled(cancelled)?;
                p.push(part);
            }
            continue;
        }
        let mut next = vec![];
        for p in paths {
            check_cancelled(cancelled)?;
            match fs::metadata(&p) {
                Ok(meta) if meta.is_dir() => {}
                Ok(_) => continue,
                Err(e) if matches!(e.kind(), io::ErrorKind::NotFound | io::ErrorKind::NotADirectory) => {
                    continue;
                }
                Err(e) => return Err(io_error(e)),
            }
            checked(&p, root)?;
            for entry in fs::read_dir(&p).map_err(io_error)? {
                check_cancelled(cancelled)?;
                let entry = entry.map_err(io_error)?;
                if matches(pattern, name(Path::new(&entry.file_name()))?)? {
                    next.push(entry.path());
                }
            }
        }
        paths = next;
    }
    let mut found = vec![];
    for p in paths {
        check_cancelled(cancelled)?;
        match fs::metadata(&p) {
            Ok(_) => found.push(p),
            // A literal suffix following a wildcard need not exist in every branch.
            Err(e) if matches!(e.kind(), io::ErrorKind::NotFound | io::ErrorKind::NotADirectory) => {}
            Err(e) => return Err(io_error(e)),
        }
    }
    if found.is_empty() {
        return Err(missing(path));
    }
    found.sort();
    Ok(found)
}

fn add(
    path: &Path,
    root: Option<&Path>,
    input: bool,
    files: &mut Vec<LocalFile>,
    cancelled: &AtomicBool,
) -> Result<()> {
    // Check every match and directory child, including hidden and zero-byte files.
    check_cancelled(cancelled)?;
    let base = name(Path::new(path.file_name().unwrap_or_default()))?;
    if base.starts_with("_metadata") || base.starts_with("_common_metadata") || base == "_spark_metadata" {
        return Err(unsupported("parquet-summary", path.display()));
    }
    let hidden =
        base.starts_with('.') || base.starts_with('_') && !base.contains('=') || base.ends_with("._COPYING_");
    // Children such as editor lock symlinks must never be followed. An explicit
    // directory, even a hidden one, is itself a listing root.
    if hidden && (!input || !fs::metadata(path).map_err(io_error)?.is_dir()) {
        return Ok(());
    }
    let real = checked(path, root)?;
    let meta = fs::metadata(&real).map_err(io_error)?;
    if meta.is_dir() {
        if !input {
            return Err(if base.contains('=') {
                unsupported("hive-partition", path.display())
            } else {
                unsupported("scan-subdir", path.display())
            });
        }
        let start = files.len();
        for entry in fs::read_dir(path).map_err(io_error)? {
            add(&entry.map_err(io_error)?.path(), root, false, files, cancelled)?;
        }
        files[start..].sort_by(|a, b| a.listed.cmp(&b.listed));
        return Ok(());
    }
    let real = name(&real)?;
    if !meta.is_file() || [name(path)?, real].iter().any(|p| p.contains(['*', '?', '[', '{', '\\'])) {
        return Err(unsupported("scan-path", path.display()));
    }
    if meta.len() != 0 {
        if files.len() == 128 {
            return Err(unsupported("scan-files", "more than 128 data files"));
        }
        files.push(LocalFile {
            path: real.into(),
            known_empty: false,
            listed: path.into(),
            fingerprint: super::Fingerprint::read(&meta).map_err(io_error)?,
        });
    }
    Ok(())
}

pub(super) fn resolve(
    inputs: &[String],
    root: Option<&Path>,
    cancelled: &AtomicBool,
) -> Result<Vec<LocalFile>> {
    let inputs = inputs
        .iter()
        .map(|input| {
            check_cancelled(cancelled)?;
            local(input)
        })
        .collect::<Result<Vec<_>>>()?;
    let root = root.map(|p| p.canonicalize().map_err(|e| unsupported("source-root", e))).transpose()?;
    let root = root.as_deref();
    let mut targets = vec![];
    for input in inputs {
        targets.extend(expand(&input, root, cancelled)?);
    }
    // Each root and glob match contributes its own scan, including aliases.
    let mut files = vec![];
    for path in targets {
        add(&path, root, true, &mut files, cancelled)?;
    }
    Ok(files)
}
