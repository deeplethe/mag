use std::{net::SocketAddr, path::PathBuf};

use clap::Parser;
use mag_gateway::{AppState, Storage, router, spawn_library_sync};

/// MAG gateway: file manager + frontend + proxy to the Python engine (`mag serve`).
#[derive(Parser)]
#[command(name = "mag-gateway", version)]
struct Args {
    /// Address to listen on. Keep it on 127.0.0.1 and reach it over an SSH tunnel: there is no authentication yet.
    #[arg(long, env = "MAG_LISTEN", default_value = "127.0.0.1:9610")]
    listen: SocketAddr,
    /// Data directory (local file storage defaults to DATA/files).
    #[arg(long, env = "MAG_DATA", default_value = "./mag_data")]
    data: PathBuf,
    /// Where files are stored: a directory, s3://bucket/prefix (credentials and endpoint from AWS_* variables), or memory://.
    #[arg(long, env = "MAG_STORAGE")]
    storage: Option<String>,
    /// The Python engine (`mag serve`), which runs searches and builds indexes.
    #[arg(long, env = "MAG_ENGINE", default_value = "http://127.0.0.1:9603")]
    engine: String,
    /// Built frontend to serve (index.html + assets).
    #[arg(long, env = "MAG_DIST")]
    dist: Option<PathBuf>,
    /// Largest upload, in MiB.
    #[arg(long, env = "MAG_MAX_UPLOAD_MB", default_value_t = 10240)]
    max_upload_mb: u64,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info,tower_http=info".into()))
        .init();
    let a = Args::parse();
    let spec = a.storage.clone().unwrap_or_else(|| a.data.join("files").to_string_lossy().into_owned());
    let storage = match Storage::open(&spec) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("mag-gateway: {e}");
            std::process::exit(2);
        }
    };
    if let Some(d) = &a.dist
        && !d.join("index.html").is_file()
    {
        eprintln!("mag-gateway: {} has no index.html", d.display());
        std::process::exit(2);
    }
    let state = AppState::new(storage, a.engine.clone(), a.max_upload_mb << 20);
    tracing::info!("storage: {}", state.storage.describe);
    tracing::info!("engine: {}", a.engine);
    let listener = match tokio::net::TcpListener::bind(a.listen).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("mag-gateway: cannot listen on {}: {e}", a.listen);
            std::process::exit(2);
        }
    };
    // the engine reaches this gateway's file API at the same address (loopback when listening on all interfaces)
    let me = if a.listen.ip().is_unspecified() { SocketAddr::from(([127, 0, 0, 1], a.listen.port())) } else { a.listen };
    spawn_library_sync(state.clone(), format!("http://{me}"));
    println!("MAG-GATEWAY-UP http://{}", a.listen);
    axum::serve(listener, router(state, a.dist)).with_graceful_shutdown(shutdown()).await.expect("server");
}

async fn shutdown() {
    let ctrl_c = async { tokio::signal::ctrl_c().await.ok() };
    #[cfg(unix)]
    let term = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("signal").recv().await;
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! { _ = ctrl_c => {}, _ = term => {} }
}
