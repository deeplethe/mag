//! Where uploaded files live: the local file system by default, or any S3-compatible object store
//! (AWS S3, Alibaba OSS, MinIO, ...) through `object_store`. The file API sees one flat key space
//! with `/` as the folder separator; folders exist while something is under them (an empty folder
//! is kept by a zero-byte `.keep` object, hidden from listings).

use std::sync::Arc;

use object_store::{
    ObjectStore,
    aws::AmazonS3Builder,
    local::LocalFileSystem,
    memory::InMemory,
    path::{Path, PathPart},
    prefix::PrefixStore,
};
use percent_encoding::{AsciiSet, CONTROLS, percent_decode_str, percent_encode};

use crate::error::{ApiError, ApiResult};

/// Marker object that keeps an empty folder alive.
pub const KEEP: &str = ".keep";
const MAX_SEGMENT: usize = 255;
const MAX_PATH: usize = 1024;

/// Characters stored percent-encoded in object keys: what S3 advises against, `%` itself (so the
/// mapping is reversible) and `#` (the local backend treats `name#123` as an upload in progress).
const ENCODE: &AsciiSet = &CONTROLS
    .add(b'/')
    .add(b'\\')
    .add(b'{')
    .add(b'}')
    .add(b'^')
    .add(b'%')
    .add(b'`')
    .add(b'[')
    .add(b']')
    .add(b'"')
    .add(b'<')
    .add(b'>')
    .add(b'~')
    .add(b'|')
    .add(b'#');

#[derive(Clone)]
pub struct Storage {
    pub store: Arc<dyn ObjectStore>,
    /// Human-readable backend description for logs and the health endpoint (no credentials).
    pub describe: String,
    /// The local backend, when files are on disk: directories emptied by a move or delete are
    /// removed so folders behave as on an object store (gone once nothing is under them).
    local: Option<(Arc<LocalFileSystem>, std::path::PathBuf)>,
}

/// A storage error that only means "nothing there": not found, or (local disk) a path that runs
/// through a file (`a.txt/b`).
pub fn is_missing(e: &object_store::Error) -> bool {
    if matches!(e, object_store::Error::NotFound { .. }) {
        return true;
    }
    let mut src: Option<&(dyn std::error::Error + 'static)> = std::error::Error::source(e);
    while let Some(s) = src {
        if let Some(io) = s.downcast_ref::<std::io::Error>() {
            return matches!(io.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory);
        }
        src = s.source();
    }
    false
}

impl Storage {
    /// `spec`: a local directory (plain path or `file:///abs/dir`), `memory://` (tests), or
    /// `s3://bucket[/prefix]` with credentials and endpoint from the usual `AWS_*` variables
    /// (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `AWS_ENDPOINT` for OSS / MinIO).
    pub fn open(spec: &str) -> Result<Self, String> {
        if spec == "memory://" {
            return Ok(Self { store: Arc::new(InMemory::new()), describe: "memory".into(), local: None });
        }
        if let Some(rest) = spec.strip_prefix("s3://") {
            let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
            if bucket.is_empty() {
                return Err("s3 storage needs a bucket: s3://bucket[/prefix]".into());
            }
            let s3 = AmazonS3Builder::from_env().with_bucket_name(bucket).build().map_err(|e| format!("s3 storage: {e}"))?;
            let prefix = prefix.trim_matches('/');
            let endpoint = std::env::var("AWS_ENDPOINT").or_else(|_| std::env::var("AWS_ENDPOINT_URL")).unwrap_or_else(|_| "aws".into());
            let describe = format!("s3://{bucket}/{prefix} ({endpoint})");
            let store: Arc<dyn ObjectStore> =
                if prefix.is_empty() { Arc::new(s3) } else { Arc::new(PrefixStore::new(s3, Path::from(prefix))) };
            return Ok(Self { store, describe, local: None });
        }
        let dir = match spec.strip_prefix("file://") {
            Some(p) => std::path::PathBuf::from(p),
            None if spec.contains("://") => {
                return Err(format!("unsupported storage {spec:?} (use a directory, s3://bucket/prefix or memory://)"));
            }
            None => std::path::PathBuf::from(spec),
        };
        std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        let dir = dir.canonicalize().map_err(|e| format!("{}: {e}", dir.display()))?;
        let local = Arc::new(
            LocalFileSystem::new_with_prefix(&dir)
                .map_err(|e| format!("local storage {}: {e}", dir.display()))?
                .with_automatic_cleanup(true),
        );
        Ok(Self { store: local.clone(), describe: format!("local {}", dir.display()), local: Some((local, dir)) })
    }

    /// After objects under `key` were moved or deleted: on local disk, remove the directories that
    /// are now empty, from `key` down (bottom-up) and then up its parents. No-op on object stores.
    pub fn prune(&self, key: &Path) {
        let Some((local, root)) = &self.local else { return };
        let Ok(start) = local.path_to_filesystem(key) else { return };
        fn below(dir: &std::path::Path) {
            let Ok(entries) = std::fs::read_dir(dir) else { return };
            for e in entries.flatten() {
                if e.file_type().is_ok_and(|t| t.is_dir()) {
                    below(&e.path());
                }
            }
            let _ = std::fs::remove_dir(dir); // fails (and is kept) unless empty
        }
        if start.is_dir() {
            below(&start);
        }
        let mut dir = start.parent();
        while let Some(d) = dir {
            if !d.starts_with(root) || d == root.as_path() || std::fs::remove_dir(d).is_err() {
                break;
            }
            dir = d.parent();
        }
    }
}

/// A path from the API (`docs/2024/report.pdf`, leading / trailing `/` ignored) as an object key.
/// `None` is the root folder. Rejects empty, `.` and `..` segments, control characters, the
/// reserved `.keep` name and over-long names.
pub fn to_key(user: &str) -> ApiResult<Option<Path>> {
    let trimmed = user.trim_matches('/');
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.len() > MAX_PATH {
        return Err(ApiError::bad_request(format!("path longer than {MAX_PATH} bytes")));
    }
    let mut parts = Vec::new();
    for seg in trimmed.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(ApiError::bad_request(format!("invalid path {user:?}")));
        }
        if seg.chars().any(char::is_control) {
            return Err(ApiError::bad_request("control characters are not allowed in paths"));
        }
        if seg.len() > MAX_SEGMENT {
            return Err(ApiError::bad_request(format!("name longer than {MAX_SEGMENT} bytes: {seg:?}")));
        }
        if seg == KEEP {
            return Err(ApiError::bad_request(format!("{KEEP} is a reserved name")));
        }
        let encoded = percent_encode(seg.as_bytes(), ENCODE).to_string();
        PathPart::parse(&encoded).map_err(|e| ApiError::bad_request(format!("invalid path {user:?}: {e}")))?;
        parts.push(encoded);
    }
    // the parts are already valid and encoded: join them without a second round of encoding
    Path::parse(parts.join("/")).map(Some).map_err(|e| ApiError::bad_request(format!("invalid path {user:?}: {e}")))
}

/// One key segment as the user's name.
pub fn decode(part: &str) -> String {
    percent_decode_str(part).decode_utf8_lossy().into_owned()
}

/// An object key as the API path (`docs/2024/report.pdf`).
pub fn to_user(key: &Path) -> String {
    key.parts().map(|p| decode(p.as_ref())).collect::<Vec<_>>().join("/")
}

/// The last segment of a key, decoded.
pub fn name_of(key: &Path) -> String {
    key.filename().map(decode).unwrap_or_default()
}

/// `base` + the segments of `key` below `prefix` (for moving a folder).
pub fn rebase(key: &Path, prefix: &Path, base: &Path) -> Option<Path> {
    let rest: Vec<String> = key.prefix_match(prefix)?.map(|p| p.as_ref().to_string()).collect();
    let mut all: Vec<String> = base.parts().map(|p| p.as_ref().to_string()).collect();
    all.extend(rest);
    Path::parse(all.join("/")).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_round_trip() {
        for p in ["a.txt", "docs/报告 2024.pdf", "x/50% [final] #1.md", "a/b~c/d{e}"] {
            let key = to_key(p).unwrap().unwrap();
            assert_eq!(to_user(&key), p, "{p} -> {key}");
        }
        assert_eq!(to_user(&to_key("/a/b/").unwrap().unwrap()), "a/b");
        assert!(to_key("").unwrap().is_none());
        assert!(to_key("/").unwrap().is_none());
    }

    #[test]
    fn hash_digits_are_encoded() {
        // the local backend hides `name#123` (its upload staging files); ours never look like that
        let key = to_key("notes#123").unwrap().unwrap();
        assert!(!key.as_ref().contains('#'), "{key}");
    }

    #[test]
    fn bad_paths_rejected() {
        for p in ["../etc/passwd", "a/../b", "a//b", "a/./b", "a/.keep", "a\u{0}b", &"x".repeat(300)] {
            assert!(to_key(p).is_err(), "{p:?} should be rejected");
        }
    }

    #[test]
    fn rebase_moves_under_new_base() {
        let k = to_key("a/b/c.txt").unwrap().unwrap();
        let out = rebase(&k, &to_key("a").unwrap().unwrap(), &to_key("z/y").unwrap().unwrap()).unwrap();
        assert_eq!(to_user(&out), "z/y/b/c.txt");
    }
}
