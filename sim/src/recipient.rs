use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::{Path, State};
use axum::routing::post;
use axum::{Json, Router};
use eyre::{ensure, eyre, WrapErr as _};
use panetiere::protocol::recipient::{Recipient, RecipientInput};
use tokio::net::TcpListener;

use crate::bulletin::split_post;
use crate::http;
use crate::metrics::{self, Span, Timer};
use crate::report::{NodeReport, RecipientReport};
use crate::setup::{Params, Setup};

#[derive(clap::Args)]
pub(crate) struct Args {
    #[arg(long, env = "SIM_LISTEN", default_value = "0.0.0.0:8080")]
    pub(crate) listen: SocketAddr,
    #[arg(long, env = "SIM_BULLETIN")]
    pub(crate) bulletin: String,
}

struct Node {
    setup: Setup,
    params: Params,
    bulletin: String,
    http: reqwest::Client,
}

pub(crate) async fn run(listener: TcpListener, setup: Setup, args: Args) -> eyre::Result<()> {
    let params = setup.params().wrap_err("failed to derive parameters")?;
    // Expand the CRS at startup, so that the first round doesn't time it.
    params.protocol.expand();
    let node = Arc::new(Node {
        params,
        setup,
        bulletin: args.bulletin,
        http: http::client()?,
    });
    let router = Router::new()
        .route("/round/{session}", post(round))
        .with_state(node);
    http::serve(listener, router).await
}

async fn round(
    State(node): State<Arc<Node>>,
    Path(session): Path<String>,
) -> Result<Json<RecipientReport>, http::Error> {
    let sid = http::parse_session(&session)?;
    let base = format!("{}/{session}", node.bulletin);
    let mut spans = Vec::new();

    let timer = Timer::start("download_canonical");
    let body = http::get_bytes(&node.http, format!("{base}/canonical")).await?;
    spans.push(timer.finish_bytes(body.len()));
    let canonical: Vec<u32> =
        serde_json::from_slice(&body).wrap_err("canonical set is not json")?;

    // one span per download, so the timeline shows when each post arrived
    let server_requests = (0..node.setup.servers)
        .map(|i| (format!("download_entry_{i}"), format!("{base}/server/{i}")))
        .collect();
    let client_requests = canonical
        .iter()
        .map(|c| (format!("download_post_{c}"), format!("{base}/client/{c}")))
        .collect();
    let (server_downloads, client_downloads) = tokio::try_join!(
        http::get_all(&node.http, server_requests),
        http::get_all(&node.http, client_requests),
    )?;
    let (server_bytes, server_spans): (Vec<_>, Vec<_>) = server_downloads.into_iter().unzip();
    let (client_bytes, client_spans): (Vec<_>, Vec<_>) = client_downloads.into_iter().unzip();
    spans.extend(server_spans);
    spans.extend(client_spans);

    let worker = node.clone();
    let (messages, compute_spans) =
        tokio::task::spawn_blocking(move || -> eyre::Result<(Vec<Vec<u8>>, Vec<Span>)> {
            let timer = Timer::start_cpu("recover");
            let pp = &worker.params.protocol;
            // one slot per client, filled for the canonical ones
            let mut posts: Vec<Option<RecipientInput<&[u8]>>> = vec![None; worker.setup.clients];
            for (&c, post) in canonical.iter().zip(&client_bytes) {
                let (ciphertext, commitment) = split_post(post, pp.commitment_len());
                let slot = posts
                    .get_mut(c as usize)
                    .ok_or_else(|| eyre!("client {c} is not in the round"))?;
                *slot = Some(RecipientInput {
                    ciphertext,
                    commitment,
                });
            }
            let entries: Vec<Option<&[u8]>> =
                server_bytes.iter().map(|b| Some(b.as_ref())).collect();
            let output = Recipient::new(pp)
                .run(&sid, &posts, &entries)
                .wrap_err("the round failed")?;
            ensure!(
                output.bad_entries().is_empty(),
                "entries were left out: {}",
                output
                    .bad_entries()
                    .iter()
                    .map(|entry| format!("{entry}: {}", entry.reason))
                    .collect::<Vec<_>>()
                    .join("; ")
            );
            Ok((output.into_messages(), vec![timer.finish()]))
        })
        .await
        .wrap_err("recovery task panicked")??;
    spans.extend(compute_spans);

    Ok(Json(RecipientReport {
        report: NodeReport {
            node: "recipient".into(),
            spans,
            usage: metrics::take_usage(),
            link: metrics::Link::from_env(),
        },
        messages: messages.iter().map(|m| Setup::unpadded(m)).collect(),
    }))
}
