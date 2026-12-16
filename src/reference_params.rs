//! Checks the crate's constants against the paper's reference parameter set,
//! `scripts/params/reference.json`, which CI checks against every condition of
//! the paper's theorems, and, for a grid of settings, the parameters the code
//! derives against the same conditions (`derived_parameters_satisfy_the_paper`).

use std::process::Command;

use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::cs::{beta_agg_hvc, HidingMerkleCommitment, BETA_CS, KAPPA_CS, MU_CS, R_BOUND};
use crate::iblt::IBLT_OMEGA;
use crate::kahe::SIGMA;
use crate::mse::{Mse, MultisetEncoding, EPS_MSE, KEY_BYTES};
use crate::ng::NG_OMEGA;
use crate::protocol::{
    element_bytes, setup_one_poly, Encoding, ProtocolParams, LENGTH_BYTES, NONCE_BYTES,
    SECURITY_BITS,
};
use crate::rings::{
    BITS_PER_CHUNK, CS_MODULUS, ETA, HVC_MODULUS, HVC_WIDTH, KAHE_MODULUS, MU_MAX,
    PLAINTEXT_MODULUS, RHO_MAX,
};
use crate::N;

pub(crate) fn reference() -> Value {
    serde_json::from_str(include_str!("../scripts/params/reference.json"))
        .expect("reference parameter set is valid json")
}

/// the integer at `pointer` (e.g. `/kahe/t`) of the reference set.
pub(crate) fn int(reference: &Value, pointer: &str) -> u64 {
    reference
        .pointer(pointer)
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("reference parameter set has an integer at {pointer}"))
}

#[test]
fn constants_match_reference() {
    let r = reference();

    assert_eq!(int(&r, "/setting/rho"), u64::from(RHO_MAX));
    assert_eq!(int(&r, "/setting/n"), N as u64);

    assert_eq!(int(&r, "/kahe/t"), PLAINTEXT_MODULUS);
    assert_eq!(int(&r, "/kahe/q"), KAHE_MODULUS as u64);
    assert_eq!(int(&r, "/kahe/mu"), MU_MAX as u64);
    let sigma = r.pointer("/kahe/sigma").and_then(Value::as_f64);
    assert_eq!(sigma, Some(SIGMA));
    assert_eq!(int(&r, "/kahe/mse/rho"), u64::from(RHO_MAX));
    assert_eq!(int(&r, "/kahe/mse/chunk_bits"), BITS_PER_CHUNK as u64);

    assert_eq!(int(&r, "/leaf/p"), CS_MODULUS as u64);
    assert_eq!(int(&r, "/leaf/beta"), u64::from(BETA_CS));
    assert_eq!(int(&r, "/leaf/beta_agg"), u64::from(R_BOUND));
    assert_eq!(int(&r, "/leaf/kappa"), KAPPA_CS as u64);
    assert_eq!(int(&r, "/leaf/mu"), MU_CS as u64);

    assert_eq!(int(&r, "/chipmunk/q"), HVC_MODULUS as u64);
    assert_eq!(int(&r, "/chipmunk/eta"), u64::from(ETA));
    // the code decomposes both chipmunk and leaf elements into `HVC_WIDTH`
    // digits
    assert_eq!(int(&r, "/chipmunk/kappa"), HVC_WIDTH as u64);
    assert_eq!(int(&r, "/chipmunk/kappa_prime"), HVC_WIDTH as u64);
    assert_eq!(int(&r, "/chipmunk/beta_agg"), u64::from(beta_agg_hvc()));

    let gamma = int(&r, "/setting/gamma") as usize;
    let cs = HidingMerkleCommitment::setup_with_dims(
        &mut ChaCha20Rng::from_seed([0; 32]),
        gamma,
        MU_CS,
        KAPPA_CS,
    );
    assert_eq!(int(&r, "/chipmunk/xi"), cs.xi() as u64);
    assert_eq!(int(&r, "/chipmunk/tau"), cs.depth() as u64);
}

/// The protocol parameters report the reference set's `t`, `q` and `σ`.
#[test]
fn protocol_params_report_the_reference_values() {
    let r = reference();
    let pp = setup_one_poly(&mut ChaCha20Rng::from_seed([0; 32]), 8);
    assert_eq!(pp.plaintext_modulus(), int(&r, "/kahe/t"));
    assert_eq!(pp.ciphertext_modulus(), int(&r, "/kahe/q"));
    let sigma = r.pointer("/kahe/sigma").and_then(Value::as_f64);
    assert_eq!(Some(pp.sigma()), sigma);
}

/// One setting the derived parameters are checked for.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setting {
    encoding: Encoding,
    capacity: usize,
    n_servers: usize,
    frame_bytes: usize,
}

/// The parameter file of what the code derives for `setting`, in the format
/// `scripts/params/generate_params.py --check-only` reads. Every value is the
/// one the code uses, except `ν` and `ε_KAHE`, which only the analysis has.
fn parameter_file(r: &Value, setting: &Setting) -> Value {
    let Setting {
        encoding,
        capacity,
        n_servers,
        frame_bytes,
    } = *setting;
    let mut rng = ChaCha20Rng::from_seed([0; 32]);
    let pp = ProtocolParams::setup(&mut rng, n_servers, encoding, capacity, frame_bytes);
    let mse = match &pp.mse {
        Mse::Iblt(iblt) => {
            let (theta, delta) = iblt.shape();
            json!({
                "theta": theta,
                "delta": delta,
                "omega": IBLT_OMEGA,
                "xi": iblt.element_symbols(),
                "chunk_bits": BITS_PER_CHUNK,
                "nonce_bits": 8 * NONCE_BYTES,
            })
        }
        Mse::Ng(ng) => json!({
            "rho": capacity,
            "omega": NG_OMEGA,
            "xi": ng.xi(),
            "chunk_bits": BITS_PER_CHUNK,
            "nonce_bits": 8 * NONCE_BYTES,
        }),
    };
    json!({
        "setting": {
            "rho": pp.max_clients(),
            "capacity": capacity,
            "gamma": n_servers,
            "n": N,
            "secpar": SECURITY_BITS,
            "msg_bytes": frame_bytes,
            "eps_kahe": int(r, "/setting/eps_kahe"),
            "eps_mse": EPS_MSE,
            "mse": match encoding {
                Encoding::Iblt => "IBLT",
                Encoding::NewtonGirard => "NG",
            },
        },
        "kahe": {
            "t": pp.plaintext_modulus(),
            "q": pp.ciphertext_modulus(),
            "mu": pp.message_polys(),
            "sigma": pp.sigma(),
            "nu": int(r, "/kahe/nu"),
            "mse": mse,
        },
        "leaf": {
            "p": CS_MODULUS,
            "beta": pp.cs.beta_cs,
            "beta_agg": pp.cs.r_bound,
            "kappa": KAPPA_CS,
            "mu": MU_CS,
        },
        "chipmunk": {
            "q": HVC_MODULUS,
            "eta": ETA,
            "kappa": HVC_WIDTH,
            "kappa_prime": HVC_WIDTH,
            "beta_agg": pp.cs.beta_agg_hvc,
            "tau": pp.cs.depth(),
            "xi": pp.cs.xi(),
        },
    })
}

/// The longest frame whose encoding fits `MU_MAX` polynomials.
fn largest_frame(encoding: Encoding, capacity: usize) -> usize {
    let fits = |frame: usize| {
        let mse = Mse::new(encoding, capacity, element_bytes(frame), [0; KEY_BYTES]);
        mse.n_scalars().div_ceil(N) <= MU_MAX
    };
    let (mut fitting, mut too_long) = (LENGTH_BYTES, 2 * LENGTH_BYTES);
    while fits(too_long) {
        fitting = too_long;
        too_long *= 2;
    }
    while too_long - fitting > 1 {
        let mid = fitting.midpoint(too_long);
        if fits(mid) {
            fitting = mid;
        } else {
            too_long = mid;
        }
    }
    fitting
}

/// The settings the derived parameters are checked for: both encodings, small
/// to the largest capacity, frames from one byte of message to the longest
/// that fits, and from 2 servers to the most the Shamir sharing allows. The
/// reference setting is among them. C = 1 is left out: the parameter files'
/// schema requires C ≥ 2.
fn settings(r: &Value) -> Vec<Setting> {
    let mut settings = vec![];
    for encoding in [Encoding::Iblt, Encoding::NewtonGirard] {
        for capacity in [2, 100, RHO_MAX as usize] {
            let frames = [
                LENGTH_BYTES + 1,
                LENGTH_BYTES + 4096,
                LENGTH_BYTES + 16384,
                largest_frame(encoding, capacity),
            ];
            for frame in frames {
                for n_servers in [2, 16, 8192, CS_MODULUS as usize - 1] {
                    settings.push(Setting {
                        encoding,
                        capacity,
                        n_servers,
                        frame_bytes: frame,
                    });
                }
            }
        }
    }
    // reference.json has no `capacity` field, so its capacity is ρ.
    let reference_setting = Setting {
        encoding: Encoding::NewtonGirard,
        capacity: int(r, "/setting/rho") as usize,
        n_servers: int(r, "/setting/gamma") as usize,
        frame_bytes: int(r, "/setting/msg_bytes") as usize,
    };
    if !settings.contains(&reference_setting) {
        settings.push(reference_setting);
    }
    settings
}

/// What the code derives for each setting satisfies every condition of the
/// paper's theorems, as `generate_params.py --check-only` checks them.
#[test]
#[ignore = "needs python3 with the packages in scripts/params/requirements.txt"]
fn derived_parameters_satisfy_the_paper() {
    let r = reference();
    let script = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/scripts/params/generate_params.py"
    );
    let settings = settings(&r);
    let failures: Vec<String> = settings
        .par_iter()
        .filter_map(|setting| {
            let file = parameter_file(&r, setting);
            let Setting {
                encoding,
                capacity,
                n_servers,
                frame_bytes,
            } = setting;
            let path = std::env::temp_dir().join(format!(
                "panetiere-params-{}-{encoding:?}-{capacity}-{n_servers}-{frame_bytes}.json",
                std::process::id()
            ));
            std::fs::write(&path, file.to_string()).expect("the parameter file should be written");
            let out = Command::new("python3")
                .arg(script)
                .arg("--check-only")
                .arg(&path)
                .output()
                .expect("python3 should start");
            std::fs::remove_file(&path).expect("the parameter file should be removed");
            (!out.status.success()).then(|| {
                format!(
                    "{setting:?}:\n{}{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                )
            })
        })
        .collect();
    assert!(
        failures.is_empty(),
        "{} of {} settings fail the paper's conditions:\n{}",
        failures.len(),
        settings.len(),
        failures.join("\n")
    );
}
