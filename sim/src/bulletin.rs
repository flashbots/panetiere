use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use eyre::WrapErr as _;
use tokio::net::TcpListener;
use tokio::sync::Mutex;

use crate::http;
use crate::metrics::{self, Window};
use crate::report::NodeReport;
use crate::setup::Setup;

#[derive(clap::Args)]
pub(crate) struct Args {
    #[arg(long, env = "SIM_LISTEN", default_value = "0.0.0.0:8080")]
    pub(crate) listen: SocketAddr,
}

/// Everything published for one session, kept as the bytes that were posted,
/// and when posts and entries arrived. Serving is not timed here: a handler
/// returns long before its response finishes sending, so the recipient and
/// servers time their own downloads instead.
#[derive(Default)]
struct Session {
    clients: HashMap<u32, Bytes>,
    commitments: HashMap<u32, Bytes>,
    servers: HashMap<u32, Bytes>,
    canonical: Option<Vec<u32>>,
    received_posts: Window,
    received_entries: Window,
}

type Sessions = Arc<Mutex<HashMap<String, Session>>>;

/// The lengths of a client's post, from the parameters.
#[derive(Clone, Copy)]
struct PostLen {
    ciphertext: usize,
    commitment: usize,
}

pub(crate) async fn run(listener: TcpListener, setup: Setup) -> eyre::Result<()> {
    let pp = setup
        .params()
        .wrap_err("failed to derive parameters")?
        .protocol;
    let len = PostLen {
        ciphertext: pp.ciphertext_len(),
        commitment: pp.commitment_len(),
    };
    let router = Router::new()
        .route(
            "/{session}/client/{id}",
            post(
                move |sessions: State<Sessions>, path: Path<(String, u32)>, body: Bytes| {
                    post_client(sessions, path, body, len)
                },
            )
            .get(get_client),
        )
        .route("/{session}/commitment/{id}", get(get_commitment))
        .route("/{session}/server/{id}", post(post_server).get(get_server))
        .route(
            "/{session}/canonical",
            post(post_canonical).get(get_canonical),
        )
        .route("/{session}/report", get(report))
        .with_state(Sessions::default());
    http::serve(listener, router).await
}

/// A client's post: its ciphertext followed by its commitment of
/// `commitment_len` bytes. A post shorter than a commitment gives an empty
/// ciphertext and a commitment of the wrong length, which whoever parses it
/// rejects.
pub(crate) fn split_post(post: &[u8], commitment_len: usize) -> (&[u8], &[u8]) {
    post.split_at(post.len().saturating_sub(commitment_len))
}

/// Servers only need the commitment, so it is split out here and served on
/// its own instead of making every server download every ciphertext. The
/// servers and the recipient parse what they download.
async fn post_client(
    State(sessions): State<Sessions>,
    Path((session, id)): Path<(String, u32)>,
    body: Bytes,
    len: PostLen,
) -> Result<(), (StatusCode, String)> {
    if body.len() != len.ciphertext + len.commitment {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "post from client {id} is {} bytes, not a ciphertext and a commitment",
                body.len()
            ),
        ));
    }
    let (_, commitment) = split_post(&body, len.commitment);
    let commitment = Bytes::copy_from_slice(commitment);
    let mut sessions = sessions.lock().await;
    let s = sessions.entry(session).or_default();
    s.received_posts.record(body.len());
    s.clients.insert(id, body);
    s.commitments.insert(id, commitment);
    Ok(())
}

async fn get_client(
    State(sessions): State<Sessions>,
    Path((session, id)): Path<(String, u32)>,
) -> Result<Bytes, StatusCode> {
    let sessions = sessions.lock().await;
    sessions
        .get(&session)
        .and_then(|s| s.clients.get(&id).cloned())
        .ok_or(StatusCode::NOT_FOUND)
}

async fn get_commitment(
    State(sessions): State<Sessions>,
    Path((session, id)): Path<(String, u32)>,
) -> Result<Bytes, StatusCode> {
    let sessions = sessions.lock().await;
    sessions
        .get(&session)
        .and_then(|s| s.commitments.get(&id).cloned())
        .ok_or(StatusCode::NOT_FOUND)
}

async fn post_server(
    State(sessions): State<Sessions>,
    Path((session, id)): Path<(String, u32)>,
    body: Bytes,
) {
    let mut sessions = sessions.lock().await;
    let s = sessions.entry(session).or_default();
    s.received_entries.record(body.len());
    s.servers.insert(id, body);
}

async fn get_server(
    State(sessions): State<Sessions>,
    Path((session, id)): Path<(String, u32)>,
) -> Result<Bytes, StatusCode> {
    let sessions = sessions.lock().await;
    sessions
        .get(&session)
        .and_then(|s| s.servers.get(&id).cloned())
        .ok_or(StatusCode::NOT_FOUND)
}

async fn post_canonical(
    State(sessions): State<Sessions>,
    Path(session): Path<String>,
    Json(set): Json<Vec<u32>>,
) {
    let mut sessions = sessions.lock().await;
    sessions.entry(session).or_default().canonical = Some(set);
}

async fn get_canonical(
    State(sessions): State<Sessions>,
    Path(session): Path<String>,
) -> Result<Json<Vec<u32>>, StatusCode> {
    let sessions = sessions.lock().await;
    sessions
        .get(&session)
        .and_then(|s| s.canonical.clone())
        .map(Json)
        .ok_or(StatusCode::NOT_FOUND)
}

/// The coordinator asks for this last in each round, so it also forgets the
/// session: otherwise every round's posts stay in memory, and each round's
/// usage counts all the rounds before it. A second request gets 404.
async fn report(
    State(sessions): State<Sessions>,
    Path(session): Path<String>,
) -> Result<Json<NodeReport>, StatusCode> {
    // removed, but held until the usage below is measured, so the round's
    // own memory is still counted
    let s = sessions
        .lock()
        .await
        .remove(&session)
        .ok_or(StatusCode::NOT_FOUND)?;
    let spans = [
        s.received_posts.span("receive_posts"),
        s.received_entries.span("receive_entries"),
    ];
    Ok(Json(NodeReport {
        node: "bulletin".into(),
        spans: spans.into_iter().flatten().collect(),
        usage: metrics::take_usage(),
        link: metrics::Link::from_env(),
    }))
}
