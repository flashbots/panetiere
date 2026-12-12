use std::net::SocketAddr;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::DefaultBodyLimit;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Router;
use eyre::{bail, WrapErr as _};
use panetiere::protocol::SessionId;
use serde::de::DeserializeOwned;
use tokio::net::{TcpListener, TcpSocket};
use tokio::task::JoinSet;

use crate::metrics::{Span, Timer};

/// Handler error: answers 500 with the whole error chain as the body.
pub(crate) struct Error(eyre::Report);

impl IntoResponse for Error {
    fn into_response(self) -> Response {
        (StatusCode::INTERNAL_SERVER_ERROR, format!("{:#}", self.0)).into_response()
    }
}

impl<E: Into<eyre::Report>> From<E> for Error {
    fn from(e: E) -> Self {
        Self(e.into())
    }
}

// how many new connections may wait to be accepted. many nodes connect to the
// bulletin at once (every server fetches every client's commitment), and past
// this queue linux drops the connection, which then retries only after seconds
// to minutes. linux caps it at net.core.somaxconn, 4096 by default.
const BACKLOG: u32 = 4096;

pub(crate) fn bind(addr: SocketAddr) -> eyre::Result<TcpListener> {
    let socket = if addr.is_ipv4() {
        TcpSocket::new_v4()
    } else {
        TcpSocket::new_v6()
    }
    .wrap_err("failed to create socket")?;
    socket
        .set_reuseaddr(true)
        .wrap_err("failed to set address reuse")?;
    socket
        .bind(addr)
        .wrap_err_with(|| format!("failed to bind {addr}"))?;
    socket
        .listen(BACKLOG)
        .wrap_err_with(|| format!("failed to listen on {addr}"))
}

pub(crate) async fn serve(listener: TcpListener, router: Router) -> eyre::Result<()> {
    let addr = listener
        .local_addr()
        .wrap_err("failed to read listen address")?;
    tracing::info!(%addr, "listening");
    // client posts are megabytes, far past axum's default limit
    let router = router
        .route("/health", axum::routing::get(|| async { "ok" }))
        .layer(DefaultBodyLimit::disable());
    axum::serve(listener, router)
        .await
        .wrap_err("http server stopped")
}

/// How long to wait for a connection to open.
pub(crate) const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// How long a transfer between nodes may go without a single byte arriving.
/// Large bodies on slow links still work, since only silence counts, but a
/// stalled connection fails the round instead of hanging it.
const READ_TIMEOUT: Duration = Duration::from_secs(30);

/// The client nodes move data with. Not for the coordinator, whose requests
/// are silent for the whole step a node runs.
pub(crate) fn client() -> eyre::Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .read_timeout(READ_TIMEOUT)
        .build()
        .wrap_err("failed to build http client")
}

pub(crate) fn parse_session(hex: &str) -> eyre::Result<SessionId> {
    let bytes = hex::decode(hex).wrap_err("session id is not hex")?;
    let id: [u8; 32] = bytes
        .try_into()
        .map_err(|_| eyre::eyre!("session id is not 32 bytes"))?;
    Ok(SessionId::new(id))
}

async fn check(response: reqwest::Response, url: &str) -> eyre::Result<reqwest::Response> {
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        bail!("{url} answered {status}: {body}");
    }
    Ok(response)
}

pub(crate) async fn get_bytes(http: &reqwest::Client, url: String) -> eyre::Result<Bytes> {
    let response = http
        .get(&url)
        .send()
        .await
        .wrap_err_with(|| format!("failed to send request to {url}"))?;
    let mut response = check(response, &url).await?;
    // filled chunk by chunk so a large body is never held twice
    let mut body = Vec::with_capacity(response.content_length().unwrap_or(0) as usize);
    while let Some(chunk) = response
        .chunk()
        .await
        .wrap_err_with(|| format!("failed to read body from {url}"))?
    {
        body.extend_from_slice(&chunk);
    }
    Ok(Bytes::from(body))
}

pub(crate) async fn post_bytes(
    http: &reqwest::Client,
    url: String,
    body: Vec<u8>,
) -> eyre::Result<()> {
    let response = http
        .post(&url)
        .body(body)
        .send()
        .await
        .wrap_err_with(|| format!("failed to send request to {url}"))?;
    check(response, &url).await?;
    Ok(())
}

/// Empty POST, JSON answer. The coordinator's way to start a step on a node.
pub(crate) async fn post_for_json<T: DeserializeOwned>(
    http: &reqwest::Client,
    url: String,
) -> eyre::Result<T> {
    let response = http
        .post(&url)
        .send()
        .await
        .wrap_err_with(|| format!("failed to send request to {url}"))?;
    let bytes = check(response, &url)
        .await?
        .bytes()
        .await
        .wrap_err_with(|| format!("failed to read body from {url}"))?;
    serde_json::from_slice(&bytes).wrap_err_with(|| format!("bad json from {url}"))
}

/// GETs every url at once. Returns each body in request order, with a span
/// named after the request.
pub(crate) async fn get_all(
    http: &reqwest::Client,
    requests: Vec<(String, String)>,
) -> eyre::Result<Vec<(Bytes, Span)>> {
    let mut tasks = JoinSet::new();
    let n = requests.len();
    for (i, (name, url)) in requests.into_iter().enumerate() {
        let http = http.clone();
        tasks.spawn(async move {
            let timer = Timer::start(name);
            let body = get_bytes(&http, url).await;
            (
                i,
                body.map(|b| {
                    let span = timer.finish_bytes(b.len());
                    (b, span)
                }),
            )
        });
    }
    let mut out: Vec<Option<(Bytes, Span)>> = (0..n).map(|_| None).collect();
    while let Some(joined) = tasks.join_next().await {
        let (i, body) = joined.wrap_err("download task panicked")?;
        out[i] = Some(body?);
    }
    Ok(out.into_iter().flatten().collect())
}
