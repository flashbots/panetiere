//! The common reference string (CRS), derived from a public seed.
//!
//! Each scheme derives its parameters from a seed of its own: the child
//! `label` of a seed `parent` is the first 32 bytes of
//! `ChildSeed(parent, label) = SHAKE256("panetiere/common-reference-string/v1/seed/"
//! ‖ label ‖ parent)`
//! (`child_seed`). Within a scheme, polynomial `i` of the part labeled `label` is
//! read from the stream
//! `Expander(seed, label, i) = SHAKE256("panetiere/common-reference-string/v1/part/"
//! ‖ label ‖ seed ‖ i)`
//! (`Expander::new`): the coefficient of `X^j`, in
//! coefficient form, is the `j`-th value read, a residue mod `m` sampled
//! uniformly in `[0, m)` by rejection (`Expander::fill_below`). A key is the
//! first bytes of `Expander(seed, label, 0)`. Every number in an input, `i` included,
//! is 4 little-endian bytes. Labels are byte strings and only have to differ
//! among the children of one seed, and among its parts; each scheme chooses
//! its own.
//!
//! Child seeds and parts start with different domains, so a child seed and a
//! part never share an input, even with the same label. After the label,
//! every input has a fixed length: the seed, and for a part the 4-byte index.
//! So inputs with different labels differ, and so do inputs with the same
//! label and different seeds or indices.
//!
//! The whole derivation, from the root seed:
//!
//! | Seed | Child or part | Label | Contents |
//! |---|---|---|---|
//! | root | child | `config ‖ e ‖ γ ‖ C ‖ L` | the configuration's seed: `e` is 0 for the IBLT and 1 for NG, `γ` the number of servers, `C` the capacity, `L` the frame length |
//! | configuration | child | `kahe`, `hiding_vector_commitment`, `mse` | the seeds of KAHE, the hiding vector commitment and the MSE |
//! | KAHE | part | `a` | `a`: `μ` polynomials mod `q` |
//! | hiding vector commitment | child | `leaf_commitment`, `chipmunk_vector_commitment` | the seeds of the leaf commitment and the Chipmunk vector commitment |
//! | leaf commitment | part | `a` | `a`: `κ_cs` polynomials mod `p` |
//! | leaf commitment | part | `b` | `B`: `μ_cs·κ_cs` polynomials mod `p`; entry `(k, j)` is polynomial `k·κ_cs + j` |
//! | Chipmunk vector commitment | part | `g` | `g`: `ξ·κ′` polynomials mod `q_hvc`, `ξ = 1 + μ_cs`; `g_i` multiplies digit `d` of leaf element `k` for `i = k·κ′ + d`, where element 0 is `c¹ = aᵀr`, elements 1 to `μ_cs` are the entries of `c² = Br + s` in order, and digit 0 is the least significant of the base-`(2η+1)` decomposition |
//! | Chipmunk vector commitment | part | `h` | `h₀ ‖ h₁`: `2κ′` polynomials mod `q_hvc`; polynomial `d` of `h₀` multiplies digit `d` of the left child, and polynomial `d` of `h₁` digit `d` of the right child |
//! | MSE (IBLT only) | part | `key` | the IBLT's PRF key: 16 bytes |
//!
//! `μ = ⌈s/N⌉`, where `s` is the number of plaintext scalars the
//! configuration's encoding takes (`Mse::n_scalars`).
//!
//! The version `v1` in the domains names the reference parameter set:
//! `N = 2048`, `q = 70,230,058,844,161`, `p = 150,413`, `q_hvc = 557,057`,
//! `2η+1 = 791`, `κ_cs = 5`, `μ_cs = 1` and `κ′ = 2`. The labels don't encode
//! these, so with others the same seed would give overlapping parts: for
//! example, the leaf commitment's `a` for a larger `κ_cs` starts with the one
//! for a smaller `κ_cs`. So the version has to change with any of them. Only
//! the seed and the configuration have to be distributed; every party
//! recomputes the same CRS from them.
//!
//! The security analysis models SHAKE256 as a random oracle. The seed has to be
//! unpredictable, and no party may choose it. An adversary that makes `Q`
//! queries to the oracle has queried a seed with `k` bits of min-entropy, given
//! what it knows before the seed is fixed, with probability at most `Q·2^−k`.
//! With the paper's bound of `2^64` queries and a target of `2^−128`, `k` has
//! to be at least 192. A party that can choose the seed can try many seeds
//! until it gets a CRS it likes. A seed that a trusted party draws uniformly at
//! random qualifies, and so does the output of a public randomness beacon if
//! the round is fixed before its output is published. A longer source that
//! isn't uniform, but has enough min-entropy given what is known before it is
//! fixed, can be hashed to 32 bytes with SHAKE256. Everything else that goes
//! into the derivation, such as the protocol's configuration, has to be fixed
//! before the seed is drawn too; otherwise a party could try many of them
//! instead of many seeds.

use sha3::digest::{ExtendableOutput as _, Update as _, XofReader as _};
use sha3::Shake256;

/// Length of the seed in bytes.
pub const SEED_BYTES: usize = 32;

/// The seed the CRS, or a scheme's part of it, is derived from.
pub type Seed = [u8; SEED_BYTES];

const SEED_DOMAIN: &[u8] = b"panetiere/common-reference-string/v1/seed/";

const PART_DOMAIN: &[u8] = b"panetiere/common-reference-string/v1/part/";

/// The seed of the child `label` of `parent`: the first 32 bytes of
/// `ChildSeed(parent, label) = SHAKE256("panetiere/common-reference-string/v1/seed/"
/// ‖ label ‖ parent)`.
pub(crate) fn child_seed(parent: &Seed, label: &[u8]) -> Seed {
    let mut hasher = Shake256::default();
    hasher.update(SEED_DOMAIN);
    hasher.update(label);
    hasher.update(parent);
    let mut child = [0u8; SEED_BYTES];
    hasher.finalize_xof().read(&mut child);
    child
}

/// The stream
/// `Expander(seed, label, i) = SHAKE256("panetiere/common-reference-string/v1/part/"
/// ‖ label ‖ seed ‖ i)`
/// of a part, with `i` as 4 little-endian bytes.
pub(crate) struct Expander(<Shake256 as sha3::digest::ExtendableOutput>::Reader);

impl Expander {
    pub(crate) fn new(seed: &Seed, label: &[u8], index: usize) -> Self {
        let index = u32::try_from(index).expect("a CRS index should fit in 32 bits");
        let mut hasher = Shake256::default();
        hasher.update(PART_DOMAIN);
        hasher.update(label);
        hasher.update(seed);
        hasher.update(&index.to_le_bytes());
        Expander(hasher.finalize_xof())
    }

    pub(crate) fn fill(&mut self, out: &mut [u8]) {
        self.0.read(out);
    }

    /// Fills `out` with uniform values in `[0, m)`, one after another: each
    /// reads the next `⌈b/8⌉` bytes as a little-endian integer, keeps its low
    /// `b` bits, where `b` is the bit length of `m − 1`, and starts over if the
    /// result is at least `m`.
    pub(crate) fn fill_below(&mut self, m: u64, out: &mut [u64]) {
        debug_assert!(m >= 2);
        let bits = u64::BITS - (m - 1).leading_zeros();
        let bytes = bits.div_ceil(8) as usize;
        let mask = u64::MAX >> (u64::BITS - bits);
        for value in out {
            *value = loop {
                let mut buffer = [0u8; 8];
                self.0.read(&mut buffer[..bytes]);
                let candidate = u64::from_le_bytes(buffer) & mask;
                if candidate < m {
                    break candidate;
                }
            };
        }
    }
}

#[cfg(test)]
pub(crate) mod known_answers {
    use sha3::Digest as _;

    // The known answers, which
    // `scripts/common_reference_string_known_answers.py` writes.
    include!("common_reference_string_known_answers.rs");

    /// The SHA3-256 digest of the polynomials' coefficients, polynomial by
    /// polynomial, each coefficient as 8 little-endian bytes, in hex. The
    /// callers lift the coefficients to `[0, m)` for their modulus `m` first,
    /// as the script does.
    pub(crate) fn digest<P: IntoIterator<Item = Vec<u64>>>(polys: P) -> String {
        let mut hasher = sha3::Sha3_256::new();
        for poly in polys {
            for coefficient in poly {
                hasher.update(coefficient.to_le_bytes());
            }
        }
        hex(&hasher.finalize())
    }

    pub(crate) fn digest_bytes(bytes: &[u8]) -> String {
        hex(&sha3::Sha3_256::digest(bytes))
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_below_is_in_range_and_covers_small_moduli() {
        let mut values = [0u64; 1000];
        Expander::new(&[7; SEED_BYTES], b"a", 0).fill_below(5, &mut values);
        assert!(values.iter().all(|&value| value < 5));
        assert!((0..5).all(|value| values.contains(&value)));
    }

    #[test]
    fn fill_below_reads_little_endian_and_rejects() {
        // Recompute the first values by hand from the raw stream.
        let seed = [3; SEED_BYTES];
        let m = 150_413u64; // 18 bits, read from 3 bytes
        let mut raw = Expander::new(&seed, b"a", 5);
        let mut expected = Vec::new();
        while expected.len() < 20 {
            let mut buffer = [0u8; 3];
            raw.fill(&mut buffer);
            let value =
                (u32::from_le_bytes([buffer[0], buffer[1], buffer[2], 0]) & ((1 << 18) - 1)) as u64;
            if value < m {
                expected.push(value);
            }
        }
        let mut got = [0u64; 20];
        Expander::new(&seed, b"a", 5).fill_below(m, &mut got);
        assert_eq!(got.to_vec(), expected);
    }

    #[test]
    fn streams_differ_by_label_seed_and_index() {
        let first = |seed: &Seed, label: &[u8], i| {
            let mut out = [0u8; 16];
            Expander::new(seed, label, i).fill(&mut out);
            out
        };
        let base = first(&[0; SEED_BYTES], b"a", 0);
        assert_ne!(base, first(&[0; SEED_BYTES], b"b", 0));
        assert_ne!(base, first(&[1; SEED_BYTES], b"a", 0));
        assert_ne!(base, first(&[0; SEED_BYTES], b"a", 1));
        assert_eq!(base, first(&[0; SEED_BYTES], b"a", 0));
    }

    #[test]
    fn a_child_and_a_part_with_the_same_label_differ() {
        let mut part = [0u8; SEED_BYTES];
        Expander::new(&[2; SEED_BYTES], b"a", 0).fill(&mut part);
        assert_ne!(child_seed(&[2; SEED_BYTES], b"a"), part);
    }

    #[test]
    fn child_seeds_differ_by_label_and_parent() {
        let base = child_seed(&[0; SEED_BYTES], b"kahe");
        assert_ne!(
            base,
            child_seed(&[0; SEED_BYTES], b"hiding_vector_commitment")
        );
        assert_ne!(base, child_seed(&[1; SEED_BYTES], b"kahe"));
        assert_eq!(base, child_seed(&[0; SEED_BYTES], b"kahe"));
    }
}
