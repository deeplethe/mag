//! MAG gateway: the public HTTP side of MAG. Serves the file manager (local disk or an S3-compatible
//! object store) and the built frontend itself, and forwards every other `/api/*` request to the
//! Python engine, which keeps the models and the search pipeline.

pub mod engine;
pub mod error;
pub mod files;
pub mod storage;

use std::path::PathBuf;

use axum::http::{HeaderValue, header};
use axum::{
    Json, Router,
    extract::State,
    response::IntoResponse,
    routing::{any, get, post},
};
use tower_http::{
    services::{ServeDir, ServeFile},
    set_header::SetResponseHeader,
    trace::TraceLayer,
};

pub use storage::Storage;

#[derive(Clone)]
pub struct AppState {
    pub storage: Storage,
    /// Base URL of the Python engine, e.g. `http://127.0.0.1:9603`.
    pub engine: String,
    pub http: reqwest::Client,
    /// Largest accepted upload, in bytes.
    pub max_upload: u64,
    /// Rung after every change to the files: the engine's file library catches up (see `spawn_library_sync`).
    pub changed: std::sync::Arc<tokio::sync::Notify>,
}

impl AppState {
    pub fn new(storage: Storage, engine: impl Into<String>, max_upload: u64) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(5))
            .no_proxy() // the engine is local / internal: never route it through HTTP(S)_PROXY
            .build()
            .expect("http client");
        Self { storage, engine: engine.into(), http, max_upload, changed: Default::default() }
    }
}

/// Keeps the engine's file library in line with the files: once the files have been quiet for 1.5 s after a
/// change (and once at start), asks the engine to sync (`POST /api/library/sync {"gateway": url}`); the engine then
/// lists and downloads what changed through this gateway's own file API. `url`: how the engine reaches this gateway.
pub fn spawn_library_sync(state: AppState, url: String) {
    tokio::spawn(async move {
        state.changed.notify_one();
        loop {
            state.changed.notified().await;
            loop {
                tokio::select! {
                    _ = state.changed.notified() => continue,
                    _ = tokio::time::sleep(std::time::Duration::from_millis(1500)) => break,
                }
            }
            let body = serde_json::to_vec(&serde_json::json!({ "gateway": url })).unwrap_or_default();
            let sent = state
                .http
                .post(format!("{}/api/library/sync", state.engine))
                .header(header::CONTENT_TYPE, "application/json")
                .timeout(std::time::Duration::from_secs(10))
                .body(body)
                .send()
                .await;
            match sent {
                Ok(r) if r.status().is_success() => tracing::info!("library sync requested"),
                Ok(r) => tracing::warn!("library sync: engine answered {}", r.status()),
                Err(e) => tracing::warn!("library sync: engine unreachable: {e}"),
            }
        }
    });
}

async fn health(State(st): State<AppState>) -> impl IntoResponse {
    let engine_ok = engine::engine_ok(&st).await;
    Json(serde_json::json!({
        "ok": true,
        "storage": st.storage.describe,
        "engine": st.engine,
        "engine_ok": engine_ok,
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

async fn no_frontend() -> impl IntoResponse {
    error::ApiError::not_found("no frontend (start with --dist)")
}

/// All routes. `dist`: the built frontend (index.html + assets); unknown paths get index.html so
/// client-side routes work.
pub fn router(state: AppState, dist: Option<PathBuf>) -> Router {
    let api = Router::new()
        .route("/api/gateway/health", get(health))
        .route("/api/files", get(files::list).delete(files::delete))
        .route("/api/files/stat", get(files::stat))
        .route("/api/files/mkdir", post(files::mkdir))
        .route("/api/files/move", post(files::rename))
        .route("/api/files/content/{*path}", get(files::download).put(files::upload))
        .route("/api", any(engine::proxy))
        .route("/api/{*rest}", any(engine::proxy));
    let app = match dist {
        Some(dir) => {
            let index = dir.join("index.html");
            // no-cache: browsers revalidate (304 when unchanged), so a new deployment shows on the next reload
            let files = ServeDir::new(dir).fallback(ServeFile::new(index));
            let files = SetResponseHeader::if_not_present(files, header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
            api.fallback_service(files)
        }
        None => api.fallback(no_frontend),
    };
    app.layer(TraceLayer::new_for_http()).with_state(state)
}
