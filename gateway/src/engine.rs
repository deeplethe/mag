//! Every `/api/*` route the gateway does not serve itself goes to the Python engine (`mag serve`):
//! search (Server-Sent Events, streamed through unbuffered), indexes, history, health.

use axum::{
    body::Body,
    extract::{Request, State},
    http::{HeaderName, StatusCode, header},
    response::{IntoResponse, Response},
};
use futures::TryStreamExt;

use crate::{AppState, error::ApiError};

/// Connection-level headers that must not be forwarded (RFC 9110 7.6.1).
fn hop_by_hop(name: &HeaderName) -> bool {
    matches!(name.as_str(), "connection" | "keep-alive" | "proxy-connection" | "transfer-encoding" | "te" | "trailer" | "upgrade" | "host")
}

pub async fn proxy(State(st): State<AppState>, req: Request) -> Response {
    let path = req.uri().path_and_query().map(|p| p.as_str()).unwrap_or("/");
    let url = format!("{}{}", st.engine.trim_end_matches('/'), path);
    let (parts, body) = req.into_parts();
    let mut out = st.http.request(parts.method, &url);
    for (name, value) in &parts.headers {
        if !hop_by_hop(name) {
            out = out.header(name, value);
        }
    }
    let out = out.body(reqwest::Body::wrap_stream(body.into_data_stream()));
    let resp = match out.send().await {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!("engine {url}: {e}");
            return ApiError::new(StatusCode::BAD_GATEWAY, format!("engine unreachable at {}", st.engine)).into_response();
        }
    };
    let mut builder = Response::builder().status(resp.status());
    for (name, value) in resp.headers() {
        if !hop_by_hop(name) {
            builder = builder.header(name, value);
        }
    }
    if resp.headers().get(header::CONTENT_TYPE).is_some_and(|v| v.as_bytes().starts_with(b"text/event-stream")) {
        builder = builder.header("x-accel-buffering", "no"); // keep reverse proxies in front of us from buffering events
    }
    let stream = resp.bytes_stream().map_err(std::io::Error::other);
    builder.body(Body::from_stream(stream)).unwrap_or_else(|e| ApiError::new(StatusCode::BAD_GATEWAY, e.to_string()).into_response())
}

/// Whether the engine answers `/api/health` within two seconds.
pub async fn engine_ok(st: &AppState) -> bool {
    let url = format!("{}/api/health", st.engine.trim_end_matches('/'));
    matches!(st.http.get(url).timeout(std::time::Duration::from_secs(2)).send().await, Ok(r) if r.status().is_success())
}
