use clap::{Args, ValueEnum};
use eyre::ensure;
use panetiere::protocol::{self, ProtocolParams};
use rand::SeedableRng as _;
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};

/// Round shape shared by every node. Every node must get the same values,
/// since each one derives the public parameters from them on its own.
#[derive(Args, Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Setup {
    /// Seed for the shared public parameters.
    #[arg(long, env = "SIM_SEED", default_value_t = 0)]
    pub(crate) seed: u64,
    #[arg(long, env = "SIM_SERVERS", default_value_t = 4)]
    pub(crate) servers: usize,
    #[arg(long, env = "SIM_CLIENTS", default_value_t = 8)]
    pub(crate) clients: usize,
    /// Clients `0..messages` send a real message, the rest send cover traffic.
    #[arg(long, env = "SIM_MESSAGES", default_value_t = 6)]
    pub(crate) messages: usize,
    /// Length of every message. Each one is padded to this length with zeros.
    #[arg(long, env = "SIM_MESSAGE_BYTES", default_value_t = 32)]
    pub(crate) message_bytes: usize,
    #[arg(long, env = "SIM_ENCODING", value_enum, default_value_t = Encoding::Iblt)]
    pub(crate) encoding: Encoding,
    /// Smallest client set the recipient will decrypt over.
    #[arg(long, env = "SIM_MIN_CLIENTS", default_value_t = 1)]
    pub(crate) min_clients: usize,
}

/// How messages are packed into the sum.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Encoding {
    Iblt,
    Ng,
}

impl From<Encoding> for protocol::Encoding {
    fn from(encoding: Encoding) -> Self {
        match encoding {
            Encoding::Iblt => Self::Iblt,
            Encoding::Ng => Self::NewtonGirard,
        }
    }
}

pub(crate) struct Params {
    pub(crate) protocol: ProtocolParams,
}

impl Setup {
    pub(crate) fn params(&self) -> eyre::Result<Params> {
        ensure!(self.servers > 0, "need at least one server");
        ensure!(self.messages > 0, "need at least one message");
        ensure!(
            self.messages <= self.clients,
            "{} messages but only {} clients",
            self.messages,
            self.clients,
        );
        let longest = Self::text(self.clients.saturating_sub(1)).len();
        ensure!(
            longest <= self.message_bytes,
            "messages need at least {longest} bytes to fit the client's text",
        );

        let mut seed = [0u8; 32];
        seed[..8].copy_from_slice(&self.seed.to_le_bytes());
        let mut rng = ChaCha20Rng::from_seed(seed);
        // a frame also holds the message's length in 4 bytes.
        let protocol = ProtocolParams::setup(
            &mut rng,
            self.servers,
            self.encoding.into(),
            self.messages,
            self.message_bytes + 4,
        )
        .with_min_clients(self.min_clients);
        ensure!(
            self.clients <= protocol.max_clients(),
            "{} clients is more than the {} these parameters can sum",
            self.clients,
            protocol.max_clients(),
        );
        Ok(Params { protocol })
    }

    /// The payload client `index` sends, or `None` if it only sends cover.
    pub(crate) fn message(&self, index: u32) -> Option<Vec<u8>> {
        ((index as usize) < self.messages).then(|| {
            let mut message = Self::text(index as usize).into_bytes();
            message.resize(self.message_bytes, 0);
            message
        })
    }

    /// A message as text without its zero padding. The recipient sends messages
    /// back in this form, since the padding would make its answer much larger
    /// and slow down the recipient phase.
    pub(crate) fn unpadded(message: &[u8]) -> String {
        let end = message.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        String::from_utf8_lossy(&message[..end]).into_owned()
    }

    fn text(index: usize) -> String {
        format!("message from client {index}")
    }
}
