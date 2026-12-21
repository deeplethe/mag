//! End-to-end tests of the gateway router: the file API on the in-memory and the local-disk
//! backends, and the forwarding to a mock Python engine.

use std::time::Duration;

use axum::{
    Router,
    body::Body,
    http::{Method, Request, StatusCode, header},
    response::IntoResponse,
    routing::{get, post},
};
use http_body_util::BodyExt;
use mag_gateway::{AppState, Storage, router};
use serde_json::{Value, json};
use tower::ServiceExt;

struct Env {
    app: Router,
    _dir: Option<tempfile::TempDir>,
}

fn env_with(storage: &str, engine: &str, max_upload: u64) -> Env {
    let (spec, dir) = if storage == "local" {
        let d = tempfile::tempdir().unwrap();
        (d.path().join("files").to_string_lossy().into_owned(), Some(d))
    } else {
        ("memory://".to_string(), None)
    };
    let state = AppState::new(Storage::open(&spec).unwrap(), engine, max_upload);
    Env { app: router(state, None), _dir: dir }
}

fn backends() -> Vec<Env> {
    vec![env_with("memory", "http://127.0.0.1:9", 1 << 30), env_with("local", "http://127.0.0.1:9", 1 << 30)]
}

async fn call(
    app: &Router,
    method: Method,
    uri: &str,
    body: Body,
    headers: &[(&str, &str)],
) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
    let mut req = Request::builder().method(method).uri(uri);
    for (k, v) in headers {
        req = req.header(*k, *v);
    }
    let resp = app.clone().oneshot(req.body(body).unwrap()).await.unwrap();
    let (parts, body) = resp.into_parts();
    (parts.status, parts.headers, body.collect().await.unwrap().to_bytes().to_vec())
}

async fn put(app: &Router, path: &str, data: &[u8]) -> StatusCode {
    call(app, Method::PUT, &format!("/api/files/content/{path}"), Body::from(data.to_vec()), &[]).await.0
}

async fn json_call(app: &Router, method: Method, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
    let (b, h) = match body {
        Some(v) => (Body::from(v.to_string()), vec![("content-type", "application/json")]),
        None => (Body::empty(), vec![]),
    };
    let (s, _, bytes) = call(app, method, uri, b, &h).await;
    (s, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

fn names(listing: &Value) -> Vec<String> {
    listing["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| format!("{}:{}", e["kind"].as_str().unwrap(), e["name"].as_str().unwrap()))
        .collect()
}

/// `报告` and spaces are percent-encoded in the URL, as a browser would send them.
const CN_URL: &str = "docs/%E6%8A%A5%E5%91%8A%202024.txt";
const CN: &str = "docs/报告 2024.txt";

#[tokio::test]
async fn upload_download_round_trip() {
    for e in backends() {
        assert_eq!(put(&e.app, CN_URL, "你好 world".as_bytes()).await, StatusCode::CREATED);
        let (s, h, body) = call(&e.app, Method::GET, &format!("/api/files/content/{CN_URL}"), Body::empty(), &[]).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(body, "你好 world".as_bytes());
        assert_eq!(h[header::CONTENT_TYPE], "text/plain; charset=utf-8");
        assert_eq!(h[header::CONTENT_LENGTH], "12");
        assert_eq!(h[header::ACCEPT_RANGES], "bytes");
        assert!(h[header::CONTENT_DISPOSITION].to_str().unwrap().starts_with("inline; filename*=UTF-8''"));
        let (s, st) = json_call(&e.app, Method::GET, &format!("/api/files/stat?path={CN_URL}"), None).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(st["path"], CN);
        assert_eq!(st["kind"], "file");
        assert_eq!(st["size"], 12);
    }
}

#[tokio::test]
async fn special_characters_in_names() {
    for e in backends() {
        // 50% [final] #1~.md, percent-encoded in the URL
        let url = "a/50%25%20%5Bfinal%5D%20%231~.md";
        assert_eq!(put(&e.app, url, b"x").await, StatusCode::CREATED);
        let (_, l) = json_call(&e.app, Method::GET, "/api/files?path=a", None).await;
        assert_eq!(names(&l), vec!["file:50% [final] #1~.md"]);
        assert_eq!(l["entries"][0]["path"], "a/50% [final] #1~.md");
        let (s, _, body) = call(&e.app, Method::GET, &format!("/api/files/content/{url}"), Body::empty(), &[]).await;
        assert_eq!((s, body), (StatusCode::OK, b"x".to_vec()));
    }
}

#[tokio::test]
async fn overwrite_needs_flag() {
    for e in backends() {
        assert_eq!(put(&e.app, "a.txt", b"one").await, StatusCode::CREATED);
        assert_eq!(put(&e.app, "a.txt", b"two").await, StatusCode::CONFLICT);
        let s = call(&e.app, Method::PUT, "/api/files/content/a.txt?overwrite=true", Body::from("two"), &[]).await.0;
        assert_eq!(s, StatusCode::CREATED);
        let (_, _, body) = call(&e.app, Method::GET, "/api/files/content/a.txt", Body::empty(), &[]).await;
        assert_eq!(body, b"two");
    }
}

#[tokio::test]
async fn listing_folders_first_and_errors() {
    for e in backends() {
        for p in ["b.txt", "a.txt", "z/1.txt", "c/d/2.txt"] {
            assert_eq!(put(&e.app, p, b"x").await, StatusCode::CREATED);
        }
        let (s, l) = json_call(&e.app, Method::GET, "/api/files", None).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(names(&l), vec!["dir:c", "dir:z", "file:a.txt", "file:b.txt"]);
        assert_eq!(l["path"], "");
        let (_, l) = json_call(&e.app, Method::GET, "/api/files?path=c/", None).await;
        assert_eq!(names(&l), vec!["dir:d"]);
        assert_eq!(l["entries"][0]["path"], "c/d");
        assert_eq!(json_call(&e.app, Method::GET, "/api/files?path=nope", None).await.0, StatusCode::NOT_FOUND);
        assert_eq!(json_call(&e.app, Method::GET, "/api/files?path=a.txt", None).await.0, StatusCode::BAD_REQUEST);
    }
}

#[tokio::test]
async fn mkdir_empty_folder() {
    for e in backends() {
        let (s, d) = json_call(&e.app, Method::POST, "/api/files/mkdir", Some(json!({"path": "new/sub"}))).await;
        assert_eq!(s, StatusCode::CREATED);
        assert_eq!(d["kind"], "dir");
        let (_, l) = json_call(&e.app, Method::GET, "/api/files?path=new", None).await;
        assert_eq!(names(&l), vec!["dir:sub"]);
        let (s, l) = json_call(&e.app, Method::GET, "/api/files?path=new/sub", None).await;
        assert_eq!((s, names(&l)), (StatusCode::OK, Vec::<String>::new()), ".keep must be hidden");
        assert_eq!(json_call(&e.app, Method::GET, "/api/files/stat?path=new/sub", None).await.1["kind"], "dir");
        // a file in the way
        put(&e.app, "f.txt", b"x").await;
        assert_eq!(json_call(&e.app, Method::POST, "/api/files/mkdir", Some(json!({"path": "f.txt"}))).await.0, StatusCode::CONFLICT);
        assert_eq!(json_call(&e.app, Method::POST, "/api/files/mkdir", Some(json!({"path": "f.txt/x"}))).await.0, StatusCode::CONFLICT);
        assert_eq!(put(&e.app, "f.txt/inner.txt", b"x").await, StatusCode::CONFLICT);
        assert_eq!(put(&e.app, "new", b"x").await, StatusCode::CONFLICT, "cannot upload over a folder");
    }
}

#[tokio::test]
async fn ranges() {
    for e in backends() {
        put(&e.app, "r.bin", b"0123456789").await;
        let (s, h, body) = call(&e.app, Method::GET, "/api/files/content/r.bin", Body::empty(), &[("range", "bytes=2-5")]).await;
        assert_eq!((s, body), (StatusCode::PARTIAL_CONTENT, b"2345".to_vec()));
        assert_eq!(h[header::CONTENT_RANGE], "bytes 2-5/10");
        assert_eq!(h[header::CONTENT_LENGTH], "4");
        let (s, _, body) = call(&e.app, Method::GET, "/api/files/content/r.bin", Body::empty(), &[("range", "bytes=-3")]).await;
        assert_eq!((s, body), (StatusCode::PARTIAL_CONTENT, b"789".to_vec()));
        let (s, h, _) = call(&e.app, Method::GET, "/api/files/content/r.bin", Body::empty(), &[("range", "bytes=20-")]).await;
        assert_eq!(s, StatusCode::RANGE_NOT_SATISFIABLE);
        assert_eq!(h[header::CONTENT_RANGE], "bytes */10");
    }
}

#[tokio::test]
async fn move_files_and_folders() {
    for e in backends() {
        put(&e.app, "a.txt", b"A").await;
        put(&e.app, "b.txt", b"B").await;
        let mv = |from: &str, to: &str, ow: bool| json!({"from": from, "to": to, "overwrite": ow});
        assert_eq!(json_call(&e.app, Method::POST, "/api/files/move", Some(mv("a.txt", "b.txt", false))).await.0, StatusCode::CONFLICT);
        assert_eq!(json_call(&e.app, Method::POST, "/api/files/move", Some(mv("a.txt", "x/y/a2.txt", false))).await.0, StatusCode::OK);
        let (_, _, body) = call(&e.app, Method::GET, "/api/files/content/x/y/a2.txt", Body::empty(), &[]).await;
        assert_eq!(body, b"A");
        assert_eq!(json_call(&e.app, Method::GET, "/api/files/stat?path=a.txt", None).await.0, StatusCode::NOT_FOUND);
        // a folder, with nested files and an empty subfolder
        put(&e.app, "x/z.txt", b"Z").await;
        json_call(&e.app, Method::POST, "/api/files/mkdir", Some(json!({"path": "x/empty"}))).await;
        let (s, n) = json_call(&e.app, Method::POST, "/api/files/move", Some(mv("x", "moved", false))).await;
        assert_eq!((s, n["count"].as_u64()), (StatusCode::OK, Some(2)));
        let (_, l) = json_call(&e.app, Method::GET, "/api/files?path=moved", None).await;
        assert_eq!(names(&l), vec!["dir:empty", "dir:y", "file:z.txt"]);
        assert_eq!(json_call(&e.app, Method::GET, "/api/files?path=x", None).await.0, StatusCode::NOT_FOUND);
        assert_eq!(
            json_call(&e.app, Method::POST, "/api/files/move", Some(mv("moved", "moved/inner", false))).await.0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(json_call(&e.app, Method::POST, "/api/files/move", Some(mv("nothing", "else", false))).await.0, StatusCode::NOT_FOUND);
        // overwrite a file
        assert_eq!(json_call(&e.app, Method::POST, "/api/files/move", Some(mv("b.txt", "moved/z.txt", true))).await.0, StatusCode::OK);
        let (_, _, body) = call(&e.app, Method::GET, "/api/files/content/moved/z.txt", Body::empty(), &[]).await;
        assert_eq!(body, b"B");
    }
}

#[tokio::test]
async fn delete_files_and_folders() {
    for e in backends() {
        put(&e.app, "d/1.txt", b"1").await;
        put(&e.app, "d/sub/2.txt", b"2").await;
        put(&e.app, "single.txt", b"s").await;
        assert_eq!(json_call(&e.app, Method::DELETE, "/api/files?path=single.txt", None).await, (StatusCode::OK, json!({"count": 1})));
        assert_eq!(json_call(&e.app, Method::DELETE, "/api/files?path=d", None).await.0, StatusCode::CONFLICT);
        assert_eq!(
            json_call(&e.app, Method::DELETE, "/api/files?path=d&recursive=true", None).await,
            (StatusCode::OK, json!({"count": 2}))
        );
        assert_eq!(json_call(&e.app, Method::GET, "/api/files?path=d", None).await.0, StatusCode::NOT_FOUND);
        json_call(&e.app, Method::POST, "/api/files/mkdir", Some(json!({"path": "hollow"}))).await;
        assert_eq!(
            json_call(&e.app, Method::DELETE, "/api/files?path=hollow", None).await.0,
            StatusCode::OK,
            "empty folder needs no recursive"
        );
        assert_eq!(json_call(&e.app, Method::DELETE, "/api/files?path=hollow", None).await.0, StatusCode::NOT_FOUND);
        assert_eq!(json_call(&e.app, Method::DELETE, "/api/files?path=", None).await.0, StatusCode::BAD_REQUEST, "never the root");
        let (_, l) = json_call(&e.app, Method::GET, "/api/files", None).await;
        assert_eq!(names(&l), Vec::<String>::new());
    }
}

#[tokio::test]
async fn bad_paths_rejected() {
    for e in backends() {
        for url in ["a/%2E%2E/b.txt", "%2E%2E/x", "a//b", "a/.keep"] {
            assert_eq!(put(&e.app, url, b"x").await, StatusCode::BAD_REQUEST, "{url}");
        }
        assert_eq!(json_call(&e.app, Method::GET, "/api/files?path=../etc", None).await.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            json_call(&e.app, Method::POST, "/api/files/mkdir", Some(json!({"path": "a/../../b"}))).await.0,
            StatusCode::BAD_REQUEST
        );
    }
}

#[tokio::test]
async fn active_content_is_downloaded() {
    for e in backends() {
        put(&e.app, "page.html", b"<script>alert(1)</script>").await;
        let (_, h, _) = call(&e.app, Method::GET, "/api/files/content/page.html", Body::empty(), &[]).await;
        assert!(h[header::CONTENT_DISPOSITION].to_str().unwrap().starts_with("attachment"));
        assert_eq!(h[header::X_CONTENT_TYPE_OPTIONS], "nosniff");
    }
}

#[tokio::test]
async fn upload_size_limit() {
    let e = env_with("local", "http://127.0.0.1:9", 16);
    let s = call(&e.app, Method::PUT, "/api/files/content/big.bin", Body::from(vec![0u8; 64]), &[]).await.0;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(
        json_call(&e.app, Method::GET, "/api/files/stat?path=big.bin", None).await.0,
        StatusCode::NOT_FOUND,
        "aborted upload leaves nothing"
    );
}

#[tokio::test]
async fn large_upload_streams_in_parts() {
    let e = env_with("local", "http://127.0.0.1:9", 1 << 30);
    let data: Vec<u8> = (0..20u32 << 20).map(|i| (i % 251) as u8).collect(); // 20 MiB: several 8 MiB parts
    let chunks: Vec<Result<Vec<u8>, std::io::Error>> = data.chunks(1 << 20).map(|c| Ok(c.to_vec())).collect();
    let s = call(&e.app, Method::PUT, "/api/files/content/big.bin", Body::from_stream(futures::stream::iter(chunks)), &[]).await.0;
    assert_eq!(s, StatusCode::CREATED);
    let (_, _, body) = call(&e.app, Method::GET, "/api/files/content/big.bin", Body::empty(), &[]).await;
    assert_eq!(body.len(), data.len());
    assert!(body == data);
}

// ---- forwarding to the engine

async fn mock_engine() -> String {
    async fn search(body: String) -> impl IntoResponse {
        let q: Value = serde_json::from_str(&body).unwrap();
        let events = futures::stream::unfold(0, move |i| {
            let q = q.clone();
            async move {
                if i == 3 {
                    return None;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
                let ev = format!("event: turn\ndata: {}\n\n", json!({"type": "turn", "turn": i, "question": q["question"]}));
                Some((Ok::<_, std::io::Error>(ev), i + 1))
            }
        });
        ([(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")], Body::from_stream(events))
    }
    let app = Router::new()
        .route("/api/health", get(|| async { axum::Json(json!({"ok": true, "index": "musique_dev"})) }))
        .route("/api/history", get(|q: axum::extract::RawQuery| async move { axum::Json(json!({"query": q.0})) }))
        .route("/api/search", post(search));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}")
}

#[tokio::test]
async fn proxies_engine_routes() {
    let engine = mock_engine().await;
    let e = env_with("memory", &engine, 1 << 20);
    let (s, h) = json_call(&e.app, Method::GET, "/api/health", None).await;
    assert_eq!((s, h["index"].as_str()), (StatusCode::OK, Some("musique_dev")));
    let (_, q) = json_call(&e.app, Method::GET, "/api/history?limit=5", None).await;
    assert_eq!(q["query"], "limit=5");
    let (s, hd, body) = call(
        &e.app,
        Method::POST,
        "/api/search",
        Body::from(json!({"question": "q?"}).to_string()),
        &[("content-type", "application/json")],
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert!(hd[header::CONTENT_TYPE].to_str().unwrap().starts_with("text/event-stream"));
    let text = String::from_utf8(body).unwrap();
    assert_eq!(text.matches("event: turn").count(), 3, "{text}");
    assert!(text.contains("\"question\":\"q?\""));
    let (_, g) = json_call(&e.app, Method::GET, "/api/gateway/health", None).await;
    assert_eq!((g["ok"].as_bool(), g["engine_ok"].as_bool(), g["storage"].as_str()), (Some(true), Some(true), Some("memory")));
}

#[tokio::test]
async fn engine_down_is_502() {
    let e = env_with("memory", "http://127.0.0.1:9", 1 << 20); // nothing listens on port 9
    let (s, v) = json_call(&e.app, Method::GET, "/api/indexes", None).await;
    assert_eq!(s, StatusCode::BAD_GATEWAY);
    assert!(v["error"].as_str().unwrap().contains("engine unreachable"));
    let (_, g) = json_call(&e.app, Method::GET, "/api/gateway/health", None).await;
    assert_eq!(g["engine_ok"], false);
}

#[tokio::test]
async fn no_frontend_404_and_static_fallback() {
    let e = env_with("memory", "http://127.0.0.1:9", 1 << 20);
    assert_eq!(json_call(&e.app, Method::GET, "/some/page", None).await.0, StatusCode::NOT_FOUND);
    let dist = tempfile::tempdir().unwrap();
    std::fs::write(dist.path().join("index.html"), "<html>MAG</html>").unwrap();
    std::fs::create_dir(dist.path().join("assets")).unwrap();
    std::fs::write(dist.path().join("assets/app.js"), "console.log(1)").unwrap();
    let app = router(AppState::new(Storage::open("memory://").unwrap(), "http://127.0.0.1:9", 1 << 20), Some(dist.path().to_path_buf()));
    let (s, _, body) = call(&app, Method::GET, "/assets/app.js", Body::empty(), &[]).await;
    assert_eq!((s, body), (StatusCode::OK, b"console.log(1)".to_vec()));
    let (s, _, body) = call(&app, Method::GET, "/q/abc123", Body::empty(), &[]).await;
    assert_eq!((s, body), (StatusCode::OK, b"<html>MAG</html>".to_vec()), "client routes get index.html");
}

#[tokio::test]
async fn paths_through_a_file_are_404() {
    for e in backends() {
        put(&e.app, "f.txt", b"x").await;
        assert_eq!(json_call(&e.app, Method::GET, "/api/files/stat?path=f.txt/x", None).await.0, StatusCode::NOT_FOUND);
        assert_eq!(json_call(&e.app, Method::GET, "/api/files?path=f.txt/x", None).await.0, StatusCode::NOT_FOUND);
        assert_eq!(json_call(&e.app, Method::DELETE, "/api/files?path=f.txt/x", None).await.0, StatusCode::NOT_FOUND);
        assert_eq!(call(&e.app, Method::GET, "/api/files/content/f.txt/x", Body::empty(), &[]).await.0, StatusCode::NOT_FOUND);
    }
}

#[tokio::test]
async fn local_disk_keeps_no_empty_directories() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("files");
    let app = router(AppState::new(Storage::open(root.to_str().unwrap()).unwrap(), "http://127.0.0.1:9", 1 << 20), None);
    put(&app, "a/b/c.txt", b"x").await;
    json_call(&app, Method::POST, "/api/files/move", Some(json!({"from": "a/b/c.txt", "to": "z.txt"}))).await;
    assert!(!root.join("a").exists(), "a/ and a/b/ should be gone after the move");
    put(&app, "d/e/f.txt", b"x").await;
    json_call(&app, Method::POST, "/api/files/mkdir", Some(json!({"path": "d/keepme"}))).await;
    json_call(&app, Method::DELETE, "/api/files?path=d/e/f.txt", None).await;
    assert!(!root.join("d/e").exists());
    assert!(root.join("d/keepme").exists(), "a folder the user made stays");
}

#[tokio::test]
async fn frontend_is_not_cached() {
    let dist = tempfile::tempdir().unwrap();
    std::fs::write(dist.path().join("index.html"), "<html>MAG</html>").unwrap();
    let app = router(AppState::new(Storage::open("memory://").unwrap(), "http://127.0.0.1:9", 1 << 20), Some(dist.path().to_path_buf()));
    for path in ["/", "/files"] {
        let (s, h, _) = call(&app, Method::GET, path, Body::empty(), &[]).await;
        assert_eq!((s, h[header::CACHE_CONTROL].to_str().unwrap()), (StatusCode::OK, "no-cache"), "{path}");
    }
}
