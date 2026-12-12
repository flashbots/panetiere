use std::future::Future;

use tokio::net::TcpListener;

use crate::setup::{Encoding, Setup};
use crate::{bulletin, client, coordinator, recipient, server};

async fn spawn<F>(start: impl FnOnce(TcpListener) -> F) -> eyre::Result<String>
where
    F: Future<Output = eyre::Result<()>> + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}", listener.local_addr()?);
    tokio::spawn(start(listener));
    Ok(url)
}

#[tokio::test(flavor = "multi_thread")]
async fn every_role_over_localhost_recovers_the_messages_with_iblt() -> eyre::Result<()> {
    round_over_localhost(Encoding::Iblt).await
}

#[tokio::test(flavor = "multi_thread")]
async fn every_role_over_localhost_recovers_the_messages_with_ng() -> eyre::Result<()> {
    round_over_localhost(Encoding::Ng).await
}

async fn round_over_localhost(encoding: Encoding) -> eyre::Result<()> {
    let setup = Setup {
        seed: 7,
        servers: 3,
        clients: 4,
        messages: 3,
        message_bytes: 32,
        encoding,
    };
    let any = "127.0.0.1:0".parse()?;

    let s = setup.clone();
    let bulletin = spawn(move |l| bulletin::run(l, s)).await?;
    let mut server_urls = Vec::new();
    for index in 0..setup.servers as u32 {
        let args = server::Args {
            listen: any,
            index,
            bulletin: bulletin.clone(),
        };
        let s = setup.clone();
        server_urls.push(spawn(move |l| server::run(l, s, args)).await?);
    }
    let mut client_urls = Vec::new();
    for index in 0..setup.clients as u32 {
        let args = client::Args {
            listen: any,
            index,
            bulletin: bulletin.clone(),
            server_urls: server_urls.clone(),
        };
        let s = setup.clone();
        client_urls.push(spawn(move |l| client::run(l, s, args)).await?);
    }
    let args = recipient::Args {
        listen: any,
        bulletin: bulletin.clone(),
    };
    let s = setup.clone();
    let recipient = spawn(move |l| recipient::run(l, s, args)).await?;

    let reports = coordinator::run(
        &setup,
        &coordinator::Args {
            bulletin,
            server_urls,
            client_urls,
            recipient,
            label: "test".into(),
            rounds: 2,
            ready_timeout_secs: 30,
            round_timeout_secs: 60,
        },
    )
    .await?;

    assert_eq!(reports.len(), 2);
    for r in &reports {
        // clients, servers, recipient and bulletin each report once
        assert_eq!(r.nodes.len(), setup.clients + setup.servers + 2);
        assert_eq!(r.phases.len(), 4);
        let recipient = r
            .nodes
            .iter()
            .find(|n| n.node == "recipient")
            .ok_or_else(|| eyre::eyre!("no recipient report"))?;
        let posts = recipient
            .spans
            .iter()
            .filter(|s| s.name.starts_with("download_post_"))
            .count();
        assert_eq!(posts, setup.clients);
    }
    Ok(())
}
