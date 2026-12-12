use std::time::{Duration, Instant};

use eyre::{bail, ensure, eyre, WrapErr as _};
use serde::de::DeserializeOwned;
use tokio::task::JoinSet;

use crate::http;
use crate::metrics::Timer;
use crate::report::{NodeReport, RecipientReport, RoundReport};
use crate::setup::Setup;

#[derive(clap::Args)]
pub(crate) struct Args {
    #[arg(long, env = "SIM_BULLETIN")]
    pub(crate) bulletin: String,
    /// Server urls, in server id order.
    #[arg(long, env = "SIM_SERVER_URLS", value_delimiter = ',')]
    pub(crate) server_urls: Vec<String>,
    /// Client urls, in client id order.
    #[arg(long, env = "SIM_CLIENT_URLS", value_delimiter = ',')]
    pub(crate) client_urls: Vec<String>,
    #[arg(long, env = "SIM_RECIPIENT")]
    pub(crate) recipient: String,
    /// Free text copied into every report, to tell runs of a sweep apart.
    #[arg(long, env = "SIM_LABEL", default_value = "")]
    pub(crate) label: String,
    #[arg(long, env = "SIM_ROUNDS", default_value_t = 1)]
    pub(crate) rounds: usize,
    /// How long to wait for every node to come up.
    #[arg(long, env = "SIM_READY_TIMEOUT_SECS", default_value_t = 120)]
    pub(crate) ready_timeout_secs: u64,
    /// How long one round may take before the run fails. Nodes give up on a
    /// silent connection by themselves, but the coordinator waits for each
    /// node's whole step, so this is what stops a stalled round.
    #[arg(long, env = "SIM_ROUND_TIMEOUT_SECS", default_value_t = 600)]
    pub(crate) round_timeout_secs: u64,
}

/// Runs `args.rounds` rounds one after another, printing one json line per
/// round to stdout.
pub(crate) async fn run(setup: &Setup, args: &Args) -> eyre::Result<Vec<RoundReport>> {
    ensure!(
        args.server_urls.len() == setup.servers,
        "got {} server urls for {} servers",
        args.server_urls.len(),
        setup.servers,
    );
    ensure!(
        args.client_urls.len() == setup.clients,
        "got {} client urls for {} clients",
        args.client_urls.len(),
        setup.clients,
    );
    // no read timeout: a node answers only when its whole step is done
    let http = reqwest::Client::builder()
        .connect_timeout(http::CONNECT_TIMEOUT)
        .build()
        .wrap_err("failed to build http client")?;
    wait_ready(&http, args).await?;

    let mut expected: Vec<String> = (0..setup.clients as u32)
        .filter_map(|i| setup.message(i))
        .map(|m| Setup::unpadded(&m))
        .collect();
    expected.sort();

    let mut reports = Vec::with_capacity(args.rounds);
    let round_timeout = Duration::from_secs(args.round_timeout_secs);
    for round in 0..args.rounds {
        let report = tokio::time::timeout(
            round_timeout,
            run_round(&http, setup, args, round, &expected),
        )
        .await
        .map_err(|_| {
            eyre!(
                "round {round} took longer than {} s",
                args.round_timeout_secs
            )
        })??;
        println!(
            "{}",
            serde_json::to_string(&report).wrap_err("failed to encode report")?
        );
        reports.push(report);
    }
    Ok(reports)
}

/// One round, phase by phase. Fails if the recipient recovers anything other
/// than `expected`.
async fn run_round(
    http: &reqwest::Client,
    setup: &Setup,
    args: &Args,
    round: usize,
    expected: &[String],
) -> eyre::Result<RoundReport> {
    let session = hex::encode(rand::random::<[u8; 32]>());
    tracing::info!(round, %session, "starting round");
    let mut phases = Vec::new();

    let timer = Timer::start("clients");
    let mut nodes: Vec<NodeReport> = start_all(http, &args.client_urls, &session)
        .await
        .wrap_err("client phase failed")?;
    phases.push(timer.finish());

    // every client is honest here, so all of them make the canonical set
    let timer = Timer::start("canonical");
    let canonical: Vec<u32> = (0..setup.clients as u32).collect();
    let url = format!("{}/{session}/canonical", args.bulletin);
    let response = http
        .post(&url)
        .header("content-type", "application/json")
        .body(serde_json::to_vec(&canonical).wrap_err("failed to encode canonical set")?)
        .send()
        .await
        .wrap_err_with(|| format!("failed to send request to {url}"))?;
    ensure!(
        response.status().is_success(),
        "{url} answered {}",
        response.status()
    );
    phases.push(timer.finish());

    let timer = Timer::start("servers");
    let servers: Vec<NodeReport> = start_all(http, &args.server_urls, &session)
        .await
        .wrap_err("server phase failed")?;
    phases.push(timer.finish());
    nodes.extend(servers);

    let timer = Timer::start("recipient");
    let recipient: RecipientReport =
        http::post_for_json(http, format!("{}/round/{session}", args.recipient))
            .await
            .wrap_err("recipient phase failed")?;
    phases.push(timer.finish());

    if recipient.messages != expected {
        bail!(
            "round {round} recovered {:?}, expected {:?}",
            recipient.messages,
            expected
        );
    }
    nodes.push(recipient.report);

    let bulletin = http::get_bytes(http, format!("{}/{session}/report", args.bulletin))
        .await
        .wrap_err("failed to fetch bulletin report")?;
    nodes.push(serde_json::from_slice(&bulletin).wrap_err("bulletin report is not json")?);

    Ok(RoundReport {
        label: args.label.clone(),
        round,
        session,
        setup: setup.clone(),
        phases,
        nodes,
    })
}

async fn wait_ready(http: &reqwest::Client, args: &Args) -> eyre::Result<()> {
    let nodes: Vec<&String> = std::iter::once(&args.bulletin)
        .chain(&args.server_urls)
        .chain(&args.client_urls)
        .chain(std::iter::once(&args.recipient))
        .collect();
    let deadline = Instant::now() + Duration::from_secs(args.ready_timeout_secs);
    for node in nodes {
        let url = format!("{node}/health");
        while !http
            .get(&url)
            .send()
            .await
            .is_ok_and(|response| response.status().is_success())
        {
            ensure!(Instant::now() < deadline, "{node} did not come up in time");
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
    tracing::info!("all nodes are up");
    Ok(())
}

/// Starts the round on every node at once and collects the reports in node order.
async fn start_all<T: DeserializeOwned + Send + 'static>(
    http: &reqwest::Client,
    nodes: &[String],
    session: &str,
) -> eyre::Result<Vec<T>> {
    let mut tasks = JoinSet::new();
    for (i, node) in nodes.iter().enumerate() {
        let http = http.clone();
        let url = format!("{node}/round/{session}");
        tasks.spawn(async move { (i, http::post_for_json::<T>(&http, url).await) });
    }
    let mut out: Vec<Option<T>> = (0..nodes.len()).map(|_| None).collect();
    while let Some(joined) = tasks.join_next().await {
        let (i, report) = joined.wrap_err("round task panicked")?;
        out[i] = Some(report?);
    }
    Ok(out.into_iter().flatten().collect())
}
