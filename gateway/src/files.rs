//! File manager API under `/api/files` (see API.md, "Files").
//!
//!   GET    /api/files?path=DIR                  list a folder (folders first, then files, by name)
//!   GET    /api/files/stat?path=P               one file or folder
//!   POST   /api/files/mkdir   {"path"}          create a folder
//!   POST   /api/files/move    {"from","to","overwrite"?}   rename / move a file or a folder
//!   DELETE /api/files?path=P[&recursive=true]   delete a file, or a folder (non-empty needs recursive)
//!   PUT    /api/files/content/{path}[?overwrite=true]   upload: the request body is the file, streamed
//!   GET    /api/files/content/{path}[?download=true]    download, streamed; supports one `Range`

use axum::{
    Json,
    body::Body,
    extract::{Path as UrlPath, Query, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use chrono::{DateTime, Utc};
use futures::{StreamExt, TryStreamExt};
use object_store::{GetOptions, GetRange, ObjectMeta, ObjectStore, ObjectStoreExt, PutPayload, WriteMultipart, path::Path};
use serde::{Deserialize, Serialize};

use crate::{
    AppState,
    error::{ApiError, ApiResult},
    storage::{KEEP, is_missing, name_of, rebase, to_key, to_user},
};

const UPLOAD_CHUNK: usize = 8 << 20; // multipart part size (S3 needs >= 5 MiB)
const UPLOAD_CONCURRENCY: usize = 4;

#[derive(Serialize)]
pub struct Entry {
    pub name: String,
    pub path: String,
    pub kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modified: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub etag: Option<String>,
}

impl Entry {
    fn file(m: &ObjectMeta) -> Self {
        Self {
            name: name_of(&m.location),
            path: to_user(&m.location),
            kind: "file",
            size: Some(m.size),
            modified: Some(m.last_modified),
            etag: m.e_tag.clone(),
        }
    }
    fn dir(key: &Path) -> Self {
        Self { name: name_of(key), path: to_user(key), kind: "dir", size: None, modified: None, etag: None }
    }
    fn root() -> Self {
        Self { name: String::new(), path: String::new(), kind: "dir", size: None, modified: None, etag: None }
    }
}

#[derive(Deserialize)]
pub struct PathQuery {
    #[serde(default)]
    path: String,
    #[serde(default)]
    recursive: bool,
}

fn is_keep(key: &Path) -> bool {
    key.filename() == Some(KEEP)
}

fn required(user: &str) -> ApiResult<Path> {
    to_key(user)?.ok_or_else(|| ApiError::bad_request("path is empty (the root folder cannot be used here)"))
}

/// The file at `key`, if there is one.
async fn head(store: &dyn ObjectStore, key: &Path) -> ApiResult<Option<ObjectMeta>> {
    match store.head(key).await {
        Ok(m) => Ok(Some(m)),
        Err(e) if is_missing(&e) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Whether anything (a file or a `.keep`) lives under `key/`.
async fn dir_exists(store: &dyn ObjectStore, key: &Path) -> ApiResult<bool> {
    match store.list(Some(key)).next().await {
        Some(Ok(_)) => Ok(true),
        Some(Err(e)) if is_missing(&e) => Ok(false),
        Some(Err(e)) => Err(e.into()),
        None => Ok(false),
    }
}

/// Every object under `key/`.
async fn under(store: &dyn ObjectStore, key: &Path) -> ApiResult<Vec<ObjectMeta>> {
    match store.list(Some(key)).try_collect().await {
        Ok(v) => Ok(v),
        Err(e) if is_missing(&e) => Ok(Vec::new()),
        Err(e) => Err(e.into()),
    }
}

/// A file cannot sit where a folder of `key` would be (`a.txt/b` when `a.txt` is a file).
async fn no_file_above(store: &dyn ObjectStore, key: &Path) -> ApiResult<()> {
    let parts: Vec<_> = key.parts().collect();
    for i in 1..parts.len() {
        let parent = Path::from_iter(parts[..i].iter().cloned());
        if head(store, &parent).await?.is_some() {
            return Err(ApiError::conflict(format!("{} is a file", to_user(&parent))));
        }
    }
    Ok(())
}

#[derive(Serialize)]
pub struct Listing {
    path: String,
    entries: Vec<Entry>,
}

pub async fn list(State(st): State<AppState>, Query(q): Query<PathQuery>) -> ApiResult<Json<Listing>> {
    let store = st.storage.store.as_ref();
    let key = to_key(&q.path)?;
    let (prefixes, objects) = match store.list_with_delimiter(key.as_ref()).await {
        Ok(r) => (r.common_prefixes, r.objects),
        Err(e) if is_missing(&e) => (vec![], vec![]),
        Err(e) => return Err(e.into()),
    };
    if let Some(k) = &key
        && objects.is_empty()
        && prefixes.is_empty()
    {
        return Err(match head(store, k).await? {
            Some(_) => ApiError::bad_request(format!("{} is a file", to_user(k))),
            None => ApiError::not_found(format!("no folder {}", to_user(k))),
        });
    }
    let mut dirs: Vec<Entry> = prefixes.iter().map(Entry::dir).collect();
    let mut files: Vec<Entry> = objects.iter().filter(|m| !is_keep(&m.location)).map(Entry::file).collect();
    dirs.sort_by(|a, b| a.name.cmp(&b.name));
    files.sort_by(|a, b| a.name.cmp(&b.name));
    dirs.extend(files);
    Ok(Json(Listing { path: key.as_ref().map(to_user).unwrap_or_default(), entries: dirs }))
}

pub async fn stat(State(st): State<AppState>, Query(q): Query<PathQuery>) -> ApiResult<Json<Entry>> {
    let store = st.storage.store.as_ref();
    let Some(key) = to_key(&q.path)? else { return Ok(Json(Entry::root())) };
    if let Some(m) = head(store, &key).await? {
        return Ok(Json(Entry::file(&m)));
    }
    if dir_exists(store, &key).await? {
        return Ok(Json(Entry::dir(&key)));
    }
    Err(ApiError::not_found(format!("no file or folder {}", to_user(&key))))
}

#[derive(Deserialize)]
pub struct MkdirBody {
    path: String,
}

pub async fn mkdir(State(st): State<AppState>, Json(b): Json<MkdirBody>) -> ApiResult<(StatusCode, Json<Entry>)> {
    let store = st.storage.store.as_ref();
    let key = required(&b.path)?;
    no_file_above(store, &key).await?;
    if head(store, &key).await?.is_some() {
        return Err(ApiError::conflict(format!("{} is a file", to_user(&key))));
    }
    store.put(&key.clone().join(KEEP), PutPayload::default()).await?;
    Ok((StatusCode::CREATED, Json(Entry::dir(&key))))
}

#[derive(Deserialize)]
pub struct MoveBody {
    from: String,
    to: String,
    #[serde(default)]
    overwrite: bool,
}

#[derive(Serialize)]
pub struct Count {
    count: usize,
}

pub async fn rename(State(st): State<AppState>, Json(b): Json<MoveBody>) -> ApiResult<Json<Count>> {
    let store = st.storage.store.as_ref();
    let (from, to) = (required(&b.from)?, required(&b.to)?);
    if from == to {
        return Ok(Json(Count { count: 0 }));
    }
    if to.prefix_matches(&from) {
        return Err(ApiError::bad_request("cannot move a folder into itself"));
    }
    no_file_above(store, &to).await?;
    if head(store, &from).await?.is_some() {
        if dir_exists(store, &to).await? {
            return Err(ApiError::conflict(format!("{} is a folder", to_user(&to))));
        }
        if !b.overwrite && head(store, &to).await?.is_some() {
            return Err(ApiError::conflict(format!("{} exists (pass overwrite=true to replace it)", to_user(&to))));
        }
        store.rename(&from, &to).await?;
        st.storage.prune(&from);
        st.changed.notify_one();
        return Ok(Json(Count { count: 1 }));
    }
    let objects = under(store, &from).await?;
    if objects.is_empty() {
        return Err(ApiError::not_found(format!("no file or folder {}", to_user(&from))));
    }
    if head(store, &to).await?.is_some() || dir_exists(store, &to).await? {
        return Err(ApiError::conflict(format!("{} exists", to_user(&to))));
    }
    for m in &objects {
        let target = rebase(&m.location, &from, &to).ok_or_else(|| ApiError::bad_request("cannot move here"))?;
        store.rename(&m.location, &target).await?;
    }
    st.storage.prune(&from);
    st.changed.notify_one();
    Ok(Json(Count { count: objects.iter().filter(|m| !is_keep(&m.location)).count() }))
}

pub async fn delete(State(st): State<AppState>, Query(q): Query<PathQuery>) -> ApiResult<Json<Count>> {
    let store = st.storage.store.as_ref();
    let key = required(&q.path)?;
    if head(store, &key).await?.is_some() {
        store.delete(&key).await?;
        st.storage.prune(&key);
        st.changed.notify_one();
        return Ok(Json(Count { count: 1 }));
    }
    let objects = under(store, &key).await?;
    if objects.is_empty() {
        return Err(ApiError::not_found(format!("no file or folder {}", to_user(&key))));
    }
    let files = objects.iter().filter(|m| !is_keep(&m.location)).count();
    if files > 0 && !q.recursive {
        return Err(ApiError::conflict(format!("folder {} holds {files} files (pass recursive=true)", to_user(&key))));
    }
    let locations = futures::stream::iter(objects.into_iter().map(|m| Ok(m.location))).boxed();
    store.delete_stream(locations).try_collect::<Vec<_>>().await?;
    st.storage.prune(&key);
    st.changed.notify_one();
    Ok(Json(Count { count: files }))
}

#[derive(Deserialize)]
pub struct UploadQuery {
    #[serde(default)]
    overwrite: bool,
}

#[derive(Serialize)]
pub struct Uploaded {
    path: String,
    size: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    etag: Option<String>,
}

pub async fn upload(
    State(st): State<AppState>,
    UrlPath(path): UrlPath<String>,
    Query(q): Query<UploadQuery>,
    body: Body,
) -> ApiResult<(StatusCode, Json<Uploaded>)> {
    let store = st.storage.store.as_ref();
    let key = required(&path)?;
    no_file_above(store, &key).await?;
    if dir_exists(store, &key).await? {
        return Err(ApiError::conflict(format!("{} is a folder", to_user(&key))));
    }
    if !q.overwrite && head(store, &key).await?.is_some() {
        return Err(ApiError::conflict(format!("{} exists (pass overwrite=true to replace it)", to_user(&key))));
    }
    let mut writer = WriteMultipart::new_with_chunk_size(store.put_multipart(&key).await?, UPLOAD_CHUNK);
    let mut stream = body.into_data_stream();
    let mut size: u64 = 0;
    while let Some(chunk) = stream.next().await {
        let chunk = match chunk {
            Ok(c) => c,
            Err(e) => {
                let _ = writer.abort().await;
                return Err(ApiError::bad_request(format!("upload interrupted: {e}")));
            }
        };
        size += chunk.len() as u64;
        if size > st.max_upload {
            let _ = writer.abort().await;
            return Err(ApiError::new(StatusCode::PAYLOAD_TOO_LARGE, format!("file larger than {} bytes", st.max_upload)));
        }
        if let Err(e) = writer.wait_for_capacity(UPLOAD_CONCURRENCY).await {
            let _ = writer.abort().await;
            return Err(e.into());
        }
        writer.put(chunk);
    }
    let done = writer.finish().await?;
    st.changed.notify_one();
    Ok((StatusCode::CREATED, Json(Uploaded { path: to_user(&key), size, etag: done.e_tag })))
}

#[derive(Deserialize)]
pub struct DownloadQuery {
    #[serde(default)]
    download: bool,
}

/// `Range: bytes=a-b | a- | -n` (one range) as [start, end) of an object of `size` bytes.
fn parse_range(h: &str, size: u64) -> Option<Result<(u64, u64), ()>> {
    let spec = h.strip_prefix("bytes=")?.trim();
    if spec.contains(',') {
        return None; // several ranges: answer with the whole file
    }
    let (a, b) = spec.split_once('-')?;
    let r = match (a.trim(), b.trim()) {
        ("", n) => n.parse::<u64>().ok().filter(|&n| n > 0).map(|n| (size.saturating_sub(n), size)),
        (s, "") => s.parse::<u64>().ok().map(|s| (s, size)),
        (s, e) => match (s.parse::<u64>(), e.parse::<u64>()) {
            (Ok(s), Ok(e)) if e >= s => Some((s, (e + 1).min(size))),
            _ => None,
        },
    };
    Some(match r {
        Some((s, e)) if s < e && s < size => Ok((s, e)),
        _ => Err(()),
    })
}

fn http_date(t: &DateTime<Utc>) -> String {
    t.format("%a, %d %b %Y %H:%M:%S GMT").to_string()
}

/// Types a browser would run as a page or script on our origin: always served as a download.
fn active_content(mime: &str) -> bool {
    matches!(
        mime.split(';').next().unwrap_or("").trim(),
        "text/html"
            | "application/xhtml+xml"
            | "image/svg+xml"
            | "text/xml"
            | "application/xml"
            | "text/javascript"
            | "application/javascript"
    )
}

pub async fn download(
    State(st): State<AppState>,
    UrlPath(path): UrlPath<String>,
    Query(q): Query<DownloadQuery>,
    headers: HeaderMap,
) -> ApiResult<Response> {
    let store = st.storage.store.as_ref();
    let key = required(&path)?;
    let meta = head(store, &key).await?.ok_or_else(|| ApiError::not_found(format!("no file {}", to_user(&key))))?;
    let range = match headers.get(header::RANGE).and_then(|v| v.to_str().ok()).and_then(|h| parse_range(h, meta.size)) {
        Some(Ok(r)) => Some(r),
        Some(Err(())) => {
            let mut resp = ApiError::new(StatusCode::RANGE_NOT_SATISFIABLE, "range not satisfiable").into_response();
            resp.headers_mut().insert(header::CONTENT_RANGE, HeaderValue::from_str(&format!("bytes */{}", meta.size)).unwrap());
            return Ok(resp);
        }
        None => None,
    };
    let opts = GetOptions { range: range.map(|(s, e)| GetRange::Bounded(s..e)), ..Default::default() };
    let got = store.get_opts(&key, opts).await?;
    let (start, end) = (got.range.start, got.range.end);

    let name = name_of(&key);
    let mut mime = mime_guess::from_path(&name).first_or_octet_stream().essence_str().to_string();
    if mime.starts_with("text/") {
        mime.push_str("; charset=utf-8");
    }
    let disposition = if q.download || active_content(&mime) { "attachment" } else { "inline" };
    let encoded_name = percent_encoding::utf8_percent_encode(&name, percent_encoding::NON_ALPHANUMERIC);

    let mut resp = Response::builder()
        .status(if range.is_some() { StatusCode::PARTIAL_CONTENT } else { StatusCode::OK })
        .header(header::CONTENT_TYPE, mime)
        .header(header::CONTENT_LENGTH, end - start)
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::LAST_MODIFIED, http_date(&meta.last_modified))
        .header(header::CONTENT_DISPOSITION, format!("{disposition}; filename*=UTF-8''{encoded_name}"))
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff")
        .header(header::CACHE_CONTROL, "no-cache");
    if let Some(tag) = &meta.e_tag {
        resp = resp.header(header::ETAG, format!("\"{}\"", tag.trim_matches('"')));
    }
    if range.is_some() {
        resp = resp.header(header::CONTENT_RANGE, format!("bytes {}-{}/{}", start, end - 1, meta.size));
    }
    let body = Body::from_stream(got.into_stream().map_err(std::io::Error::other));
    resp.body(body).map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::parse_range;

    #[test]
    fn ranges() {
        assert_eq!(parse_range("bytes=0-9", 100), Some(Ok((0, 10))));
        assert_eq!(parse_range("bytes=90-", 100), Some(Ok((90, 100))));
        assert_eq!(parse_range("bytes=-5", 100), Some(Ok((95, 100))));
        assert_eq!(parse_range("bytes=95-200", 100), Some(Ok((95, 100))));
        assert_eq!(parse_range("bytes=100-", 100), Some(Err(())));
        assert_eq!(parse_range("bytes=5-1", 100), Some(Err(())));
        assert_eq!(parse_range("bytes=0-1,5-6", 100), None);
        assert_eq!(parse_range("items=0-1", 100), None);
    }
}
