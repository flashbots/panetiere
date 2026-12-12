//! Runs one Panetière role as a networked node, so a round can be timed over
//! real (or shaped) links instead of in one process.

mod bulletin;
mod client;
mod coordinator;
mod http;
mod metrics;
mod recipient;
mod report;
mod server;
mod setup;
#[cfg(test)]
mod tests;

use clap::{Parser, Subcommand};
use eyre::WrapErr as _;
use tracing_subscriber::EnvFilter;

use setup::Setup;

/// Runs one Panetière role as a networked node. Start a bulletin, the
/// servers, the clients and a recipient, then a coordinator that drives the
/// rounds. sim/run.sh does all of this in Docker.
#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    setup: Setup,
    #[command(subcommand)]
    role: Role,
}

#[derive(Subcommand)]
enum Role {
    /// Stores client posts, server entries and the canonical set per session.
    Bulletin(bulletin::Args),
    /// Collects sealed openings, runs the server round and posts its entry.
    Server(server::Args),
    /// Encodes its message or cover, runs the client round, uploads the post and openings.
    Client(client::Args),
    /// Downloads every entry and post, recovers and decodes the messages.
    Recipient(recipient::Args),
    /// Waits for every node, drives each round and checks the recovered messages.
    Coordinator(coordinator::Args),
}

#[tokio::main]
async fn main() -> eyre::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    match cli.role {
        Role::Bulletin(args) => bulletin::run(http::bind(args.listen)?, cli.setup).await,
        Role::Server(args) => server::run(http::bind(args.listen)?, cli.setup, args).await,
        Role::Client(args) => client::run(http::bind(args.listen)?, cli.setup, args).await,
        Role::Recipient(args) => recipient::run(http::bind(args.listen)?, cli.setup, args).await,
        Role::Coordinator(args) => coordinator::run(&cli.setup, &args)
            .await
            .map(|_| ())
            .wrap_err("coordinator failed"),
    }
}
