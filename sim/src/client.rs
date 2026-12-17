use std::net::SocketAddr;
use std::sync::{Arc, OnceLock};

use axum::extract::{Path, State};
use axum::routing::post;
use axum::{Json, Router};
use eyre::WrapErr as _;
use panetiere::pke;
use panetiere::protocol::client::Client;
use panetiere::protocol::ClientId;
use rand::SeedableRng as _;
use rand_chacha::ChaCha20Rng;
use tokio::net::TcpListener;
use tokio::task::JoinSet;

use crate::http;
use crate::metrics::{self, Span, Timer};
use crate::report::NodeReport;
use crate::setup::{Params, Setup};

#[derive(clap::Args)]
pub(crate) struct Args {
    #[arg(long, env = "SIM_LISTEN", default_value = "0.0.0.0:8080")]
    pub(crate) listen: SocketAddr,
    /// This client's id. Decides whether it sends a message or cover.
    #[arg(long, env = "SIM_INDEX")]
    pub(crate) index: u32,
    #[arg(long, env = "SIM_BULLETIN")]
    pub(crate) bulletin: String,
    /// Server urls, in server id order.
    #[arg(long, env = "SIM_SERVER_URLS", value_delimiter = ',')]
    pub(crate) server_urls: Vec<String>,
}

struct Node {
    setup: Setup,
    params: Params,
    args: Args,
    http: reqwest::Client,
    /// The servers' public keys, fetched in the first round. They are
    /// long-lived, so a real client has them before a round starts.
    keys: OnceLock<Vec<pke::PublicKey>>,
}

pub(crate) async fn run(listener: TcpListener, setup: Setup, args: Args) -> eyre::Result<()> {
    let params = setup.params().wrap_err("failed to derive parameters")?;
    // Expand the CRS at startup, so that the first round doesn't time it.
    params.protocol.expand();
    let node = Arc::new(Node {
        params,
        setup,
        args,
        http: http::client()?,
        keys: OnceLock::new(),
    });
    let router = Router::new()
        .route("/round/{session}", post(round))
        .with_state(node);
    http::serve(listener, router).await
}

async fn round(
    State(node): State<Arc<Node>>,
    Path(session): Path<String>,
) -> Result<Json<NodeReport>, http::Error> {
    let sid = http::parse_session(&session)?;
    let index = node.args.index;
    let mut spans = Vec::new();

    // only the first round downloads the keys, so later rounds time the
    // protocol alone; rounds run one at a time, so no two rounds race here
    if node.keys.get().is_none() {
        let (keys, span) = download_keys(&node).await?;
        spans.push(span);
        let _ = node.keys.set(keys);
    }

    let timer = Timer::start_cpu("client_round");
    let worker = node.clone();
    let output = tokio::task::spawn_blocking(move || -> eyre::Result<_> {
        let mut rng = ChaCha20Rng::from_entropy();
        let pp = &worker.params.protocol;
        let message = worker.setup.message(index);
        let servers = worker.keys.get().expect("downloaded above");
        Client::new(&mut rng, pp, &sid, ClientId::new(index), servers)
            .finalize(&mut rng, message.as_deref())
            .map_err(|e| eyre::eyre!("failed to encode message: {e:?}"))
    })
    .await
    .wrap_err("client round task panicked")??;
    spans.push(timer.finish());

    // the post and every opening share this client's uplink, so send them together
    let mut uploads = JoinSet::new();
    let (mut post, commitment, sealed_openings) = output.into_parts();
    // one post, the ciphertext followed by the commitment: the bulletin splits them
    post.extend_from_slice(&commitment);
    let url = format!("{}/{session}/client/{index}", node.args.bulletin);
    uploads.spawn(upload(node.http.clone(), "upload_post".into(), url, post));
    for (server, sealed) in sealed_openings.into_iter().enumerate() {
        let url = format!(
            "{}/opening/{session}/{index}",
            node.args.server_urls[server]
        );
        let name = format!("upload_opening_{server}");
        uploads.spawn(upload(node.http.clone(), name, url, sealed));
    }
    while let Some(joined) = uploads.join_next().await {
        spans.push(joined.wrap_err("upload task panicked")??);
    }

    Ok(Json(NodeReport {
        node: format!("client-{index}"),
        spans,
        usage: metrics::take_usage(),
        link: metrics::Link::from_env(),
    }))
}

async fn upload(
    http: reqwest::Client,
    name: String,
    url: String,
    body: Vec<u8>,
) -> eyre::Result<Span> {
    let timer = Timer::start(name);
    let len = body.len();
    http::post_bytes(&http, url, body).await?;
    Ok(timer.finish_bytes(len))
}

/// Every server's public key, in server id order, and one span for the
/// downloads.
async fn download_keys(node: &Node) -> eyre::Result<(Vec<pke::PublicKey>, Span)> {
    let requests = node
        .args
        .server_urls
        .iter()
        .enumerate()
        .map(|(i, s)| (format!("download_key_{i}"), format!("{s}/key")))
        .collect();
    let downloads = http::get_all(&node.http, requests).await?;
    let keys = downloads
        .iter()
        .enumerate()
        .map(|(i, (bytes, _))| {
            pke::PublicKey::try_from_bytes(bytes)
                .map_err(|e| eyre::eyre!("key of server {i} does not parse: {e:?}"))
        })
        .collect::<eyre::Result<Vec<_>>>()?;
    let spans: Vec<Span> = downloads.into_iter().map(|(_, span)| span).collect();
    Ok((keys, metrics::merge("download_keys", &spans)))
}
