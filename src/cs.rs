//! Hiding-vector-commitment composition.
//!
//! `BDLOP_Leaf(s; r) = (c¹, c²) = (a^T r,  B r + s)` is a hiding commitment
//! to a `μ_cs`-component share vector `s ∈ R_{q_cs}^{μ_cs}` under randomness
//! `r ∈ B^{κ_cs}_{β_cs,q_cs}`. `a` is a length-`κ_cs` row vector, `B` is a
//! `μ_cs × κ_cs` matrix. All BDLOP arithmetic lives on the **CS ring**
//! `R_{q_cs}` (`CsPoly`, q_cs = 150413), decoupled from the HVC
//! Merkle-tree hash ring `R_{q_hvc}` (q_hvc = 557057).
//!
//! **CS → HVC bridge.** A BDLOP leaf is a `CsPoly` whose coefficients span
//! `[-q_cs/2, q_cs/2]`, larger than `q_hvc`. To feed it into the HVC tree hash
//! we base-`(2ζ+1)=791` decompose each leaf element into `HVC_WIDTH = 2`
//! `HVCPoly` digits (`CsPoly::decompose_r_to_hvc`); the digits are tiny
//! (`|·| ≤ ζ = 395 ≪ q_hvc`) so they embed losslessly. The left-inverse
//! `CsPoly::project_r_from_hvc` is linear in the digits, so summed opening
//! digits project to the summed leaf — keeping `sum_openings` correct.
//!
//! **Leaf label.** The `ξ = 1 + μ_cs` raw leaf elements are bridged into
//! `u = dec_{q_cs}(m) ∈ R^{ξ·HVC_WIDTH}` and hashed in one shot by [`LeafHash`]:
//! `label = g^T · u`. One flat Ajtai hash, no intermediate levels.
//!
//! The chipmunk Merkle tree is the (non-hiding) vector commitment over the
//! `n_servers` per-server **leaf labels** (each an `HVCPoly`); their
//! composition is statistically `ρ`-addition hiding + position binding.
//!
//! Each opening stores:
//! 1. `r` (length `κ_cs`), as `CsPoly`.
//! 2. `u` — the bridged leaf digits, `ξ·HVC_WIDTH` `HVCPoly`.
//! 3. The chipmunk Merkle path above the leaf label — `τ` (the depth)
//!    `(left, right)` sibling pairs in decomposed (`HVC`) form.
//!
//! The share vector `s` itself is not stored: verification recovers it as
//! `c² − B r`, with `c²` projected from the digits.
//!
//! Why store `u` rather than the raw leaf?  Decomposition is *non-linear* in
//! raw values, so we cannot recompute the decomposition of a summed leaf
//! from scratch. But `LeafHash::hash` is linear over its digit inputs and the
//! projections are linear, so summing stored digits pointwise keeps
//! `sum_openings` correct.

use std::borrow::Borrow;

use crate::hvc_stream::StreamingHvcDot;
#[cfg(test)]
use crate::hvc_sum::sum_hvc_polys;
use crate::rings::{center_i32, center_i64, RHO_MAX};
use crate::{pointwise_dot_cs, CsNTTPoly, CsPoly, CS_MODULUS, KAHE_MODULUS, N as POLY_N};
use chipmunk_code::{HVCHash, HVCPoly, Tree, HVC_MODULUS, HVC_WIDTH, TWO_ZETA_PLUS_ONE};
use negacyclic_rings::arithmetic;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

pub(crate) trait Cs {
    type Params;
    type Secret;
    type Commitment: Clone;
    type FreshOpening: Clone;
    type AggregatedOpening: Clone;

    fn commit<R: Rng>(
        rng: &mut R,
        pp: &Self::Params,
        shares: &[Self::Secret],
    ) -> (Self::Commitment, Vec<Self::FreshOpening>);
    /// Verify one client's opening `o` at `position` of `c`, within the fresh
    /// bounds; on success, the committed share it opens to. Panics unless
    /// `position` is one of the parameters' servers and `o` has their shape.
    fn verify_fresh(
        pp: &Self::Params,
        c: &Self::Commitment,
        position: usize,
        o: &Self::FreshOpening,
    ) -> Option<Self::Secret>;
    /// Verify a sum of openings `o` at `position` of `c`, within the bounds
    /// of a sum of as many openings as `o` is a sum of; on success, the
    /// committed share it opens to. Panics unless `position` is one of the
    /// parameters' servers and `o` has their shape.
    fn verify(
        pp: &Self::Params,
        c: &Self::Commitment,
        position: usize,
        o: &Self::AggregatedOpening,
    ) -> Option<Self::Secret>;
    /// Sum of fresh openings of one position; the empty sum is the zero
    /// opening. Panics unless every opening has the parameters' shape.
    fn sum_openings(pp: &Self::Params, os: &[&Self::FreshOpening]) -> Self::AggregatedOpening;
}

/// Bounds on the infinity norms of an opening's parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bounds {
    /// On the leaf randomness `r`, on the CS ring.
    pub(crate) r: u32,
    /// On the leaf digits and the path, on the HVC ring.
    pub(crate) digits: u32,
}

/// `g ∈ R_{q_hvc}^{ξ·HVC_WIDTH}`: the Ajtai hash labelling one vector-commitment
/// leaf, over `ξ = 1 + μ_cs` elements of `HVC_WIDTH` digits each.
pub(crate) struct LeafHash {
    dot: StreamingHvcDot,
}

impl LeafHash {
    fn init<R: Rng>(rng: &mut R, xi: usize) -> Self {
        LeafHash {
            dot: StreamingHvcDot::init(rng, xi * HVC_WIDTH),
        }
    }

    /// `g^T · u`, linear in `u` — that linearity is what lets `sum_openings` add
    /// stored digits pointwise. Defer to SIMD `pointwise_dot`; a hand-rolled
    /// mul/add loop costs ~2×.
    fn hash(&self, u: &[HVCPoly]) -> HVCPoly {
        self.dot.hash(u)
    }
}

/// BDLOP matrix-form public parameters. `a`/`B` live on the CS ring.
pub(crate) struct CsParams {
    pub a_ntt: Vec<CsNTTPoly>,
    pub b_matrix_ntt: Vec<Vec<CsNTTPoly>>,
    pub mu_cs: usize,
    pub kappa_cs: usize,
    /// Fresh per-opening randomness ∞-norm bound β_cs (sampling radius).
    pub beta_cs: u32,
    /// Aggregated-opening randomness ∞-norm bound β_agg (verify-time check).
    /// `β_agg ≥ ρ·β_cs` ⇒ supports ρ ≤ β_agg/β_cs aggregations.
    pub r_bound: u32,
    /// Aggregated bound on the base-(2η+1) decomposition digits of the HVC
    /// tree opening. Each digit-coefficient ∈ [−η, η] fresh, [−ρη, ρη] after
    /// summing ρ openings, so `β_agg_hvc = ρ_max·η` (= 300·395 = 118500). Checked
    /// in `verify` so a forged opening can't use out-of-range digits.
    pub beta_agg_hvc: u32,
    /// Labels a leaf from its `ξ·HVC_WIDTH` bridged digits.
    pub leaf_hash: LeafHash,
    /// Hashes sibling pairs in the tree above the leaves.
    pub hasher: HVCHash,
    pub n_servers: usize,
    pub n_leaves: usize,
}

impl CsParams {
    /// Leaf vector width: `c¹` plus the `μ_cs` components of `c²`.
    pub(crate) fn xi(&self) -> usize {
        1 + self.mu_cs
    }

    /// Depth `τ` of the chipmunk tree over the per-server leaf labels: the
    /// number of levels an opening's path holds.
    pub(crate) fn depth(&self) -> usize {
        self.n_leaves.trailing_zeros() as usize
    }
}

#[derive(Clone)]
pub struct Commitment {
    pub(crate) root: HVCPoly,
}

/// The data of an opening, fresh or aggregated, in the shape of the
/// parameters.
#[derive(Clone)]
struct Opening {
    /// The leaf randomness `r`, `κ_cs` polynomials on the CS ring. The share
    /// is not stored: verification recomputes it from the leaf digits.
    r: Box<[CsPoly]>,
    /// The bridged leaf digits `u = dec_{q_cs}(m)`: `HVC_WIDTH` digits for
    /// each of the `ξ` leaf elements, `c¹` first.
    u: Box<[HVCPoly]>,
    /// The path above the leaf label, decomposed: per level, top to bottom,
    /// both children, left first, `HVC_WIDTH` digits each.
    path: Box<[HVCPoly]>,
}

/// One client's opening of one position, as [`Cs::commit`] makes it.
#[derive(Clone)]
pub(crate) struct FreshOpening(Opening);

/// The sum of the fresh openings of exactly `clients` clients at one
/// position, as [`Cs::sum_openings`] makes it.
///
/// It is checked and packed within `clients` times the fresh bounds, capped
/// at the parameters' aggregate bounds ([`AggregatedOpening::bounds`]).
/// Verification checks the same bounds as the packing. That is stricter than
/// the aggregate bounds, which binding needs, and an honest sum meets it as
/// long as `clients` times the fresh bounds stays within the aggregate
/// bounds, which the protocol's most clients per round ensures.
#[derive(Clone)]
pub(crate) struct AggregatedOpening {
    opening: Opening,
    clients: usize,
}

/// Number of `HVCPoly` in an opening's leaf digits and path together.
fn opening_digit_polys(xi: usize, depth: usize) -> usize {
    xi * HVC_WIDTH + path_polys(depth)
}

/// Number of `HVCPoly` in the path of a tree of `depth` levels.
fn path_polys(depth: usize) -> usize {
    depth * 2 * HVC_WIDTH
}

impl Opening {
    /// Digits of leaf element `k ∈ [0, ξ)`.
    fn u_element(&self, k: usize) -> &[HVCPoly] {
        &self.u[k * HVC_WIDTH..(k + 1) * HVC_WIDTH]
    }

    /// The leaf digits, then the path: every digit polynomial of the opening.
    fn digits(&self) -> impl Iterator<Item = &HVCPoly> {
        self.u.iter().chain(self.path.iter())
    }

    /// Whether the parts have the lengths the parameters prescribe.
    fn has_shape(&self, pp: &CsParams) -> bool {
        self.r.len() == pp.kappa_cs
            && self.u.len() == pp.xi() * HVC_WIDTH
            && self.path.len() == path_polys(pp.depth())
    }
}

impl FreshOpening {
    /// The bounds of a fresh opening: `β_cs` on `r`, `ζ` on the digits.
    pub(crate) fn bounds(pp: &CsParams) -> Bounds {
        Bounds {
            r: pp.beta_cs,
            digits: chipmunk_code::ZETA,
        }
    }

    /// Length of the wire form, [`Self::to_bytes`].
    #[cfg(test)]
    pub(crate) fn wire_len(pp: &CsParams) -> usize {
        Opening::len_within(pp, Self::bounds(pp))
    }

    /// The wire form: `r`, the leaf digits and the path, every coefficient in
    /// the fewest bits that hold the fresh bounds. There is no header: the
    /// receiver knows the parameters.
    pub(crate) fn to_bytes(&self, pp: &CsParams) -> Vec<u8> {
        self.0.to_bytes_within(pp, Self::bounds(pp))
    }

    /// The fresh opening in `bytes`, its wire form ([`Self::to_bytes`]).
    ///
    /// # Errors
    ///
    /// [`OpeningDecodeError::WrongLength`] if `bytes` is not as long as the
    /// parameters prescribe, and [`OpeningDecodeError::OutOfRange`] if a
    /// coefficient lies outside the fresh bounds.
    pub(crate) fn from_bytes(pp: &CsParams, bytes: &[u8]) -> Result<Self, OpeningDecodeError> {
        Opening::from_bytes_within(pp, Self::bounds(pp), bytes).map(Self)
    }

    #[cfg(test)]
    pub(crate) fn r(&self) -> &[CsPoly] {
        &self.0.r
    }

    #[cfg(test)]
    pub(crate) fn r_mut(&mut self) -> &mut [CsPoly] {
        &mut self.0.r
    }
}

impl AggregatedOpening {
    /// The bounds of a sum of at most `clients` fresh openings: `clients`
    /// times the fresh bounds, capped at the parameters' aggregate bounds.
    pub(crate) fn bounds(pp: &CsParams, clients: usize) -> Bounds {
        aggregated_bounds(pp.beta_cs, pp.r_bound, pp.beta_agg_hvc, clients)
    }

    /// Length of the wire form of a sum of at most `clients` openings,
    /// [`Self::to_bytes`].
    #[cfg(test)]
    pub(crate) fn wire_len(pp: &CsParams, clients: usize) -> usize {
        Opening::len_within(pp, Self::bounds(pp, clients))
    }

    /// The wire form: as [`FreshOpening::to_bytes`], at the widths of
    /// [`Self::bounds`] for the number of openings this is a sum of.
    pub(crate) fn to_bytes(&self, pp: &CsParams) -> Vec<u8> {
        self.opening
            .to_bytes_within(pp, Self::bounds(pp, self.clients))
    }

    /// The sum of `clients` openings in `bytes`, its wire form
    /// ([`Self::to_bytes`]). `clients` must be the number of openings the
    /// sender summed, as both sides know it (in the protocol, the complete
    /// posts): with any other count, the bytes don't parse or the opening
    /// doesn't verify.
    ///
    /// # Errors
    ///
    /// [`OpeningDecodeError::WrongLength`] if `bytes` is not as long as the
    /// parameters and `clients` prescribe, and
    /// [`OpeningDecodeError::OutOfRange`] if a coefficient lies outside
    /// [`Self::bounds`].
    pub(crate) fn from_bytes(
        pp: &CsParams,
        clients: usize,
        bytes: &[u8],
    ) -> Result<Self, OpeningDecodeError> {
        Opening::from_bytes_within(pp, Self::bounds(pp, clients), bytes)
            .map(|opening| Self { opening, clients })
    }

    #[cfg(test)]
    pub(crate) fn r_mut(&mut self) -> &mut [CsPoly] {
        &mut self.opening.r
    }
}

pub(crate) struct HidingMerkleCommitment;

/// The first leaf element `c¹ = a^T r`, on the CS ring.
fn leaf_c1(a_ntt: &[CsNTTPoly], r: &[CsPoly]) -> CsPoly {
    let r_ntt: Vec<CsNTTPoly> = r.iter().map(CsNTTPoly::from).collect();
    CsPoly::from(&pointwise_dot_cs(a_ntt, &r_ntt))
}

/// The BDLOP leaf of the zero share under randomness `r`, on the CS ring:
/// `c¹ = a^T r` (as [`leaf_c1`]) and `B·r` (one element per share component).
/// Transforms `r` once for both.
fn commit_zero(
    a_ntt: &[CsNTTPoly],
    b_matrix_ntt: &[Vec<CsNTTPoly>],
    r: &[CsPoly],
) -> (CsPoly, Vec<CsPoly>) {
    let r_ntt: Vec<CsNTTPoly> = r.iter().map(CsNTTPoly::from).collect();
    let c1 = CsPoly::from(&pointwise_dot_cs(a_ntt, &r_ntt));
    let b_r = b_matrix_ntt
        .iter()
        .map(|row| CsPoly::from(&pointwise_dot_cs(row, &r_ntt)))
        .collect();
    (c1, b_r)
}

/// Compute the `(1 + μ_cs)` raw BDLOP leaf-block elements (on the CS ring):
/// `[c¹, c²_0, c²_1, ..., c²_{μ-1}]` where `c¹ = a^T r`, `c²_k = B[k]·r + s[k]`.
fn leaf_block(
    a_ntt: &[CsNTTPoly],
    b_matrix_ntt: &[Vec<CsNTTPoly>],
    r: &[CsPoly],
    s: &[CsPoly],
) -> Vec<CsPoly> {
    debug_assert_eq!(s.len(), b_matrix_ntt.len());
    let (c1, b_r) = commit_zero(a_ntt, b_matrix_ntt, r);
    let mut leaves = Vec::with_capacity(1 + s.len());
    leaves.push(c1);
    leaves.extend(b_r.into_iter().zip(s).map(|(b_r, s)| b_r + *s));
    leaves
}

/// Bridge the `ξ` raw CS leaf elements into their HVC digits `u = dec_{q_cs}(m)`.
fn bridge_leaf(raw_leaves: &[CsPoly]) -> Vec<HVCPoly> {
    raw_leaves
        .iter()
        .flat_map(|leaf| leaf.decompose_r_to_hvc())
        .collect()
}

pub(crate) fn position_list(index: usize, depth: usize) -> Vec<bool> {
    (0..=depth).map(|i| ((index >> i) & 1) != 0).rev().collect()
}

impl HidingMerkleCommitment {
    /// Whether `o` is within the fresh norm bounds, the part of verifying a
    /// fresh opening that a linear combination can't check. No ring
    /// arithmetic. What [`Self::verify_fresh_batch`] assumes of every opening
    /// it is handed.
    pub(crate) fn check_fresh_norms(pp: &CsParams, o: &FreshOpening) -> bool {
        opening_within(pp, &o.0, FreshOpening::bounds(pp))
    }

    /// Fresh verification of openings of `position` ([`Cs::verify_fresh`])
    /// over a whole batch at once. Every equation the per-opening check tests
    /// is linear in the opening and its root, so a random weighted sum of the
    /// batch is checked in place of each member: `weights[combo][i]` scales
    /// opening `i` (and its commitment) in combination `combo`, and the batch
    /// passes iff every combination does.
    ///
    /// The weights must be drawn after the openings are fixed. Then a batch
    /// containing an opening that fails on its own passes a combination with
    /// probability at most `2^-15` (the weight has to hit the one value that
    /// cancels the defect, out of `2^15`), independently per combination;
    /// nine rows give `2^-135`, past the 128-bit target. The weight range has
    /// to fit below both moduli for that to hold, which
    /// [`BATCH_WEIGHT_BOUND`] asserts at compile time. A pass says nothing
    /// about which member would fail, so a failing batch is re-checked member
    /// by member.
    ///
    /// Every opening must have passed [`Self::check_fresh_norms`] (as the
    /// server's per-client gate does): the norm bounds are the part a linear
    /// combination can't check, so skipping them on openings nobody has
    /// checked is unsound.
    ///
    /// # Panics
    ///
    /// Unless the batch is at most `batch_capacity(pp)` long,
    /// there are as many commitments as openings, at least one row of
    /// weights, one weight per opening in each row, every weight below
    /// [`BATCH_WEIGHT_BOUND`], and `position` below the number of servers.
    pub(crate) fn verify_fresh_batch(
        pp: &CsParams,
        position: usize,
        comms: &[&Commitment],
        openings: &[&FreshOpening],
        weights: &[Vec<u16>],
    ) -> bool {
        assert!(
            openings.len() <= batch_capacity(pp),
            "the batch should hold at most the capacity"
        );
        assert!(
            openings.iter().all(|o| o.0.has_shape(pp)),
            "every opening should have the shape of the parameters"
        );
        assert_eq!(
            comms.len(),
            openings.len(),
            "there should be one commitment per opening"
        );
        assert!(
            !weights.is_empty(),
            "there should be at least one row of weights"
        );
        assert!(
            weights.iter().all(|row| row.len() == openings.len()),
            "every row should have one weight per opening"
        );
        assert!(
            weights.iter().flatten().all(|&w| w < BATCH_WEIGHT_BOUND),
            "every weight should be below the bound"
        );
        assert_position(pp, position);
        if openings.is_empty() {
            // nothing to check, as for an empty set of openings in the paper
            return true;
        }
        let acc = BatchAcc::accumulate(pp, comms, openings, weights);
        (0..acc.combos)
            .into_par_iter()
            .all(|combo| acc.verify_combo(pp, combo, position))
    }

    #[cfg(test)]
    pub(crate) fn sum_commitment_refs(cs: &[&Commitment]) -> Commitment {
        let roots: Vec<&HVCPoly> = cs.iter().map(|c| &c.root).collect();
        Commitment {
            root: sum_hvc_polys(&roots),
        }
    }

    /// Inherent variant accepting `μ_cs` and `κ_cs` directly.
    pub(crate) fn setup_with_dims<R: Rng>(
        rng: &mut R,
        num_servers: usize,
        mu_cs: usize,
        kappa_cs: usize,
    ) -> CsParams {
        assert!(mu_cs >= 1, "μ_cs must be ≥ 1");
        assert!(kappa_cs >= 1, "κ_cs must be ≥ 1");
        let (beta_cs, r_bound, beta_agg_hvc) = (BETA_CS, R_BOUND, beta_agg_hvc());
        let a_ntt: Vec<CsNTTPoly> = (0..kappa_cs)
            .map(|_| CsNTTPoly::from(&CsPoly::rand_poly(rng)))
            .collect();
        let b_matrix_ntt: Vec<Vec<CsNTTPoly>> = (0..mu_cs)
            .map(|_| {
                (0..kappa_cs)
                    .map(|_| CsNTTPoly::from(&CsPoly::rand_poly(rng)))
                    .collect()
            })
            .collect();
        let leaf_hash = LeafHash::init(rng, 1 + mu_cs);
        let hasher = HVCHash::init(rng);
        // Chipmunk tree is over the per-server leaf labels.
        let n_leaves = num_servers.next_power_of_two().max(2);
        CsParams {
            a_ntt,
            b_matrix_ntt,
            mu_cs,
            kappa_cs,
            beta_cs,
            r_bound,
            beta_agg_hvc,
            leaf_hash,
            hasher,
            n_servers: num_servers,
            n_leaves,
        }
    }
}

/// Panics unless `position` is one of the parameters' servers.
fn assert_position(pp: &CsParams, position: usize) {
    assert!(
        position < pp.n_servers,
        "the position should be one of the parameters' servers"
    );
}

/// Verify reverses `commit` and returns the opened share, as in the paper's
/// verification algorithm:
/// 1. Norm checks within `bounds` (`r` on the CS ring, the digits on the HVC
///    ring).
/// 2. The first digit group must project to `c¹ = a^T r`
///    (`project_r_from_hvc`). The other groups project to `c²_k`, and the
///    share is `s_k = c²_k − B[k]·r`.
/// 3. Label the leaf from its digits: `g^T · u`.
/// 4. Walk the chipmunk path above the leaf label, at `position`, to the
///    commitment root.
///
/// Panics unless `position` is one of the parameters' servers and `o` has
/// their shape.
fn verify_within(
    pp: &CsParams,
    c: &Commitment,
    position: usize,
    o: &Opening,
    bounds: Bounds,
) -> Option<Vec<CsPoly>> {
    assert_position(pp, position);
    // Step 1
    if !opening_within(pp, o, bounds) {
        return None;
    }

    // Step 2: c¹ against the leaf digits, then the share.
    let (c1, b_r) = commit_zero(&pp.a_ntt, &pp.b_matrix_ntt, &o.r);
    if CsPoly::project_r_from_hvc(o.u_element(0)) != c1 {
        return None;
    }
    let share: Vec<CsPoly> = b_r
        .iter()
        .enumerate()
        .map(|(k, b_r)| CsPoly::project_r_from_hvc(o.u_element(k + 1)) - *b_r)
        .collect();

    // Step 3: one flat Ajtai hash over the leaf digits.
    let leaf_label = pp.leaf_hash.hash(&o.u);

    // Step 4: chipmunk path above the leaf label.
    walk_path(pp, &c.root, &o.path, position, &leaf_label).then_some(share)
}

/// `‖r‖∞ ≤ bounds.r` on the CS ring and `‖digits‖∞ ≤ bounds.digits` on the
/// HVC ring. Panics unless `o` has the shape of the parameters.
fn opening_within(pp: &CsParams, o: &Opening, bounds: Bounds) -> bool {
    assert!(
        o.has_shape(pp),
        "the opening should have the shape of the parameters"
    );
    if !o.r.iter().all(|p| norm_within(p.coeffs(), bounds.r)) {
        return false;
    }
    // Bound the base-(2ζ+1) decomposition digits (leaf digits and path), so
    // a forged opening can't substitute out-of-range digits that still
    // project and hash correctly. Honest digits are ζ-bounded, and a sum of
    // `clients` of them `clients`·ζ-bounded, which is the bound an aggregated
    // opening is checked against.
    o.digits().all(|p| norm_within(p.coeffs(), bounds.digits))
}

/// `‖coeffs‖∞ ≤ bound`, as a full reduction rather than an early-exit scan
/// so it compiles to vector absolute-value and max instructions.
fn norm_within(coeffs: &[i32; POLY_N], bound: u32) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { infinity_norm_avx2(coeffs) } <= bound;
        }
    }
    arithmetic::infinity_norm_i32(coeffs) <= bound
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn infinity_norm_avx2(coeffs: &[i32; POLY_N]) -> u32 {
    use std::arch::x86_64::*;
    debug_assert_eq!(POLY_N % 8, 0);
    let mut m = _mm256_setzero_si256();
    let mut k = 0;
    while k < POLY_N {
        let x = _mm256_loadu_si256(coeffs.as_ptr().add(k) as *const __m256i);
        m = _mm256_max_epu32(m, _mm256_abs_epi32(x));
        k += 8;
    }
    let mut lanes = [0u32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, m);
    lanes.into_iter().max().unwrap_or(0)
}

/// Walk `path`, laid out as an opening's, from `leaf_label` at `position`
/// up to `root`.
fn walk_path(
    pp: &CsParams,
    root: &HVCPoly,
    path: &[HVCPoly],
    position: usize,
    leaf_label: &HVCPoly,
) -> bool {
    let depth = pp.depth();
    let node = |level: usize| {
        let base = level * 2 * HVC_WIDTH;
        (
            &path[base..base + HVC_WIDTH],
            &path[base + HVC_WIDTH..base + 2 * HVC_WIDTH],
        )
    };
    if depth == 0 {
        return root == leaf_label;
    }

    let (top_l, top_r) = node(0);
    if pp.hasher.hash_separate_inputs(top_l, top_r) != *root {
        return false;
    }

    let pos = position_list(position, depth);
    for i in 1..depth {
        let (cur_l, cur_r) = node(i);
        let parent = pp.hasher.hash_separate_inputs(cur_l, cur_r);
        let (prev_l, prev_r) = node(i - 1);
        let expected = if pos[i] {
            HVCPoly::projection_r(prev_r)
        } else {
            HVCPoly::projection_r(prev_l)
        };
        if parent != expected {
            return false;
        }
    }

    let last = depth - 1;
    let (last_l, last_r) = node(last);
    let stored_running = if pos[depth] {
        HVCPoly::projection_r(last_r)
    } else {
        HVCPoly::projection_r(last_l)
    };
    stored_running == *leaf_label
}

/// Exclusive upper bound on a batch combination weight: weights are uniform
/// in `[0, 2^15)`, the paper's `W`. A defective opening cancels out of a
/// combination only for one weight value (zero, if it is the only defective
/// one), and only if distinct weights stay distinct modulo both `q_cs` and
/// `q_hvc`, so the whole range has to sit below the smaller modulus. The one
/// value is unique because both moduli are prime, so a non-zero defect is
/// invertible. The bound also keeps the i32 accumulation of
/// [`batch_capacity`] exact.
pub(crate) const BATCH_WEIGHT_BOUND: u16 = 1 << 15;

/// Whether the weights in `[0, bound)` are pairwise distinct modulo both
/// moduli: the largest weight, `bound − 1`, has to stay below the smaller
/// one, or two weights would share a residue and the cancelling residue
/// could be hit twice.
const fn batch_weights_distinct(bound: u16, q_cs: i32, q_hvc: i32) -> bool {
    let smaller = if q_cs < q_hvc { q_cs } else { q_hvc };
    (bound as i32) - 1 < smaller
}

const _: () = assert!(
    batch_weights_distinct(BATCH_WEIGHT_BOUND, CS_MODULUS, HVC_MODULUS),
    "batch weights must be distinct modulo both q_cs and q_hvc"
);

const fn is_prime(n: i32) -> bool {
    let mut d = 2;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 1;
    }
    n > 1
}

const _: () = assert!(
    is_prime(CS_MODULUS) && is_prime(HVC_MODULUS),
    "the batch soundness argument needs prime moduli"
);

/// Largest batch the fresh check can accumulate in i32: every combination
/// weight is below [`BATCH_WEIGHT_BOUND`] and every accumulated coefficient is
/// bounded by `max(β_cs, ζ)`, so `ρ · (BATCH_WEIGHT_BOUND − 1) · max(β_cs, ζ)`
/// has to stay within `i32::MAX`.
pub(crate) fn batch_capacity(pp: &CsParams) -> usize {
    let largest_term =
        (BATCH_WEIGHT_BOUND as usize - 1) * pp.beta_cs.max(chipmunk_code::ZETA) as usize;
    i32::MAX as usize / largest_term
}

/// Weights for one batched fresh check: `combos` independent rows, one
/// weight per opening, each uniform in `[0, BATCH_WEIGHT_BOUND)`.
pub(crate) fn batch_weights<R: Rng>(rng: &mut R, combos: usize, openings: usize) -> Vec<Vec<u16>> {
    (0..combos)
        .map(|_| {
            (0..openings)
                .map(|_| rng.gen_range(0..BATCH_WEIGHT_BOUND))
                .collect()
        })
        .collect()
}

/// Weighted sums of a batch of openings, every slot holding one accumulator
/// per combination (slot-major). `r`, the digits and the roots stay in i32 or
/// i64 unreduced; the capacity bound keeps them exact.
struct BatchAcc {
    combos: usize,
    r: Vec<[i32; POLY_N]>,
    u: Vec<[i32; POLY_N]>,
    path: Vec<[i32; POLY_N]>,
    root: Vec<[i64; POLY_N]>,
}

impl BatchAcc {
    /// Each slot is accumulated on its own, over every opening and every
    /// combination at once, so an opening's poly is read from memory once
    /// and there is nothing to merge afterwards.
    fn accumulate(
        pp: &CsParams,
        comms: &[&Commitment],
        openings: &[&FreshOpening],
        weights: &[Vec<u16>],
    ) -> Self {
        // the parts have few slots each, so they run side by side to keep
        // every thread busy
        let u_len = pp.xi() * HVC_WIDTH;
        let path_len = path_polys(pp.depth());
        let ((r, u), (path, root)) = rayon::join(
            || {
                rayon::join(
                    || accumulate_part(openings, |o, p| o.r[p].coeffs(), pp.kappa_cs, weights),
                    || accumulate_part(openings, |o, p| o.u[p].coeffs(), u_len, weights),
                )
            },
            || {
                rayon::join(
                    || accumulate_part(openings, |o, p| o.path[p].coeffs(), path_len, weights),
                    || slot_i64(comms.iter().map(|c| c.root.coeffs()), weights),
                )
            },
        );
        Self {
            combos: weights.len(),
            r,
            u,
            path,
            root,
        }
    }

    /// Run the fresh check's algebra on combination `combo`: the weighted
    /// sum of the first digit group must project to `a^T` times the weighted
    /// `r` over the integers, and the weighted digits, reduced mod `q_hvc`,
    /// must hash and walk to the weighted root.
    fn verify_combo(&self, pp: &CsParams, combo: usize, position: usize) -> bool {
        let c = self.combos;
        let r: Vec<CsPoly> = (0..pp.kappa_cs)
            .map(|p| CsPoly::from_coeffs(self.r[p * c + combo].map(|x| center_i32(x, CS_MODULUS))))
            .collect();
        let c1 = leaf_c1(&pp.a_ntt, &r);
        let digit = |p: usize| &self.u[p * c + combo];
        // the projection is linear over the integers, so it is taken on the
        // unreduced sums; the hash and the path live mod q_hvc
        let mut projected = [0i32; POLY_N];
        for (j, out) in projected.iter_mut().enumerate() {
            let mut acc = 0i64;
            for w in (0..HVC_WIDTH).rev() {
                acc = acc * TWO_ZETA_PLUS_ONE as i64 + digit(w)[j] as i64;
            }
            *out = center_i64(acc, CS_MODULUS as i64) as i32;
        }
        if CsPoly::from_coeffs(projected) != c1 {
            return false;
        }
        let reduce = |part: &[[i32; POLY_N]]| -> Vec<HVCPoly> {
            part.iter()
                .skip(combo)
                .step_by(c)
                .map(|acc| HVCPoly::from_coeffs(acc.map(|x| center_i32(x, HVC_MODULUS))))
                .collect()
        };
        let root = HVCPoly::from_coeffs(
            self.root[combo].map(|x| center_i64(x, HVC_MODULUS as i64) as i32),
        );
        let leaf_label = pp.leaf_hash.hash(&reduce(&self.u));
        walk_path(pp, &root, &reduce(&self.path), position, &leaf_label)
    }
}

/// The accumulators of one part of the openings, `len` polynomials long,
/// `coeffs(o, p)` giving polynomial `p` of that part of opening `o`:
/// slot-major, one accumulator per combination in each slot.
fn accumulate_part(
    openings: &[&FreshOpening],
    coeffs: impl Fn(&Opening, usize) -> &[i32; POLY_N] + Sync,
    len: usize,
    weights: &[Vec<u16>],
) -> Vec<[i32; POLY_N]> {
    (0..len)
        .into_par_iter()
        .flat_map_iter(|p| slot_i32(openings.iter().map(|o| coeffs(&o.0, p)), weights))
        .collect()
}

/// One slot's accumulators, one per combination, over that slot's poly in
/// every opening (or commitment), in batch order.
fn slot_i32<'a>(
    polys: impl Iterator<Item = &'a [i32; POLY_N]>,
    weights: &[Vec<u16>],
) -> Vec<[i32; POLY_N]> {
    let mut accs = vec![[0i32; POLY_N]; weights.len()];
    for (i, coeffs) in polys.enumerate() {
        for (acc, row) in accs.iter_mut().zip(weights) {
            mac_i32(acc, coeffs, row[i] as i32);
        }
    }
    accs
}

/// [`slot_i32`] with i64 accumulators, for the full-range roots.
fn slot_i64<'a>(
    polys: impl Iterator<Item = &'a [i32; POLY_N]>,
    weights: &[Vec<u16>],
) -> Vec<[i64; POLY_N]> {
    let mut accs = vec![[0i64; POLY_N]; weights.len()];
    for (i, coeffs) in polys.enumerate() {
        for (acc, row) in accs.iter_mut().zip(weights) {
            mac_i64(acc, coeffs, row[i] as i64);
        }
    }
    accs
}

/// `acc[i] += v[i] · weight`; the caller's bounds keep it in range. AVX2 when
/// available, as the auto-vectoriser only reaches SSE2 on the baseline target.
#[inline(always)]
fn mac_i32(acc: &mut [i32; POLY_N], v: &[i32; POLY_N], weight: i32) {
    #[cfg(target_arch = "x86_64")]
    {
        // checking per call is cheap: each call covers all `POLY_N`
        // coefficients, so the check and the call into the non-inlinable
        // avx2 kernel are noise. measurements and disassembly:
        // https://gist.github.com/come-maiz/276e95df72c33c8ff47466e808998b1b
        if std::is_x86_feature_detected!("avx2") {
            unsafe { mac_i32_avx2(acc, v, weight) };
            return;
        }
    }
    mac_i32_scalar(acc, v, weight);
}

fn mac_i32_scalar(acc: &mut [i32; POLY_N], v: &[i32; POLY_N], weight: i32) {
    for (a, &x) in acc.iter_mut().zip(v) {
        *a += x * weight;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mac_i32_avx2(acc: &mut [i32; POLY_N], v: &[i32; POLY_N], weight: i32) {
    use std::arch::x86_64::*;
    debug_assert_eq!(POLY_N % 8, 0);
    let w = _mm256_set1_epi32(weight);
    let mut k = 0;
    while k < POLY_N {
        let a_ptr = acc.as_mut_ptr().add(k) as *mut __m256i;
        let av = _mm256_loadu_si256(a_ptr as *const __m256i);
        let xv = _mm256_loadu_si256(v.as_ptr().add(k) as *const __m256i);
        _mm256_storeu_si256(a_ptr, _mm256_add_epi32(av, _mm256_mullo_epi32(xv, w)));
        k += 8;
    }
}

fn mac_i64(acc: &mut [i64; POLY_N], v: &[i32; POLY_N], weight: i64) {
    for (a, &x) in acc.iter_mut().zip(v) {
        *a += x as i64 * weight;
    }
}

impl Cs for HidingMerkleCommitment {
    type Params = CsParams;
    /// A "share" is a `μ_cs`-component vector — the per-server slice of the
    /// committed message, on the CS ring.
    type Secret = Vec<CsPoly>;
    type Commitment = Commitment;
    type FreshOpening = FreshOpening;
    type AggregatedOpening = AggregatedOpening;

    /// Commit per-server share vectors and emit one opening per server.
    ///
    /// 1. **Per-server BDLOP leaf + label.** Draw fresh randomness
    ///    `r_i ∈ B^{κ_cs}_{β_cs,q_cs}` (uniform `[-β_cs, β_cs]`), compute the
    ///    `ξ = 1 + μ_cs` raw CS leaf elements `(a^T r_i, B r_i + s_i)`, bridge
    ///    them to digits `u_i`, and label the leaf with the single Ajtai hash
    ///    `g^T · u_i` (an `HVCPoly`). `u_i` is the opening body.
    /// 2. **Chipmunk Merkle tree over leaf labels.** Build a standard chipmunk
    ///    `Tree` over `n_leaves = next_pow2(n_servers)` labels. Its `root`
    ///    is the commitment.
    /// 3. **Openings.** `r` (CS ring), `u` and the decomposed tree path above
    ///    the leaf label.
    fn commit<R: Rng>(
        rng: &mut R,
        pp: &CsParams,
        shares: &[Vec<CsPoly>],
    ) -> (Commitment, Vec<FreshOpening>) {
        assert_eq!(shares.len(), pp.n_servers);
        for s in shares {
            assert_eq!(s.len(), pp.mu_cs, "each share must have μ_cs components");
        }
        let depth = pp.depth();

        // Step 1: per-server leaf digits + label. Independent per server; `r`'s
        // randomness is forked into per-server seeds so the result is
        // deterministic regardless of thread schedule.
        let seeds = crate::fork_seeds(rng, pp.n_servers);
        let per_server: Vec<(HVCPoly, Vec<HVCPoly>, Vec<CsPoly>)> = shares
            .par_iter()
            .zip(seeds.par_iter())
            .map(|(s_vec, seed)| {
                let mut item_rng = ChaCha20Rng::from_seed(*seed);
                let r: Vec<CsPoly> = (0..pp.kappa_cs)
                    .map(|_| CsPoly::rand_mod_p(&mut item_rng, pp.beta_cs))
                    .collect();
                let u = bridge_leaf(&leaf_block(&pp.a_ntt, &pp.b_matrix_ntt, &r, s_vec));
                let label = pp.leaf_hash.hash(&u);
                (label, u, r)
            })
            .collect();

        let mut labels = vec![HVCPoly::default(); pp.n_leaves];
        let mut server_u: Vec<Vec<HVCPoly>> = Vec::with_capacity(pp.n_servers);
        let mut server_r: Vec<Vec<CsPoly>> = Vec::with_capacity(pp.n_servers);
        for (i, (label, u, r)) in per_server.into_iter().enumerate() {
            labels[i] = label;
            server_u.push(u);
            server_r.push(r);
        }

        // Step 2: chipmunk tree over the leaf labels.
        let tree = Tree::new_with_leaf_nodes(&labels, &pp.hasher);
        let root = tree.root();

        // Step 3: the openings (leaf digits already built; add the path).
        let openings: Vec<FreshOpening> = server_r
            .into_par_iter()
            .zip(server_u)
            .enumerate()
            .map(|(i, (r, u))| {
                let raw_path = tree.gen_proof(i);
                debug_assert_eq!(raw_path.nodes.len(), depth);
                debug_assert_eq!(raw_path.index, i);
                let mut path = Vec::with_capacity(path_polys(depth));
                for (l, r) in raw_path.nodes.iter() {
                    path.extend_from_slice(&l.decompose_r());
                    path.extend_from_slice(&r.decompose_r());
                }
                FreshOpening(Opening {
                    r: r.into_boxed_slice(),
                    u: u.into_boxed_slice(),
                    path: path.into_boxed_slice(),
                })
            })
            .collect();

        (Commitment { root }, openings)
    }

    /// Verify `o` within the fresh bounds ([`FreshOpening::bounds`]), and
    /// return the share it opens to. See [`verify_within`] for the steps.
    fn verify_fresh(
        pp: &CsParams,
        c: &Commitment,
        position: usize,
        o: &FreshOpening,
    ) -> Option<Vec<CsPoly>> {
        verify_within(pp, c, position, &o.0, FreshOpening::bounds(pp))
    }

    /// Verify `o` within the bounds of a sum of as many openings as `o` is a
    /// sum of ([`AggregatedOpening::bounds`]), and return the share it opens
    /// to. See [`verify_within`] for the steps.
    fn verify(
        pp: &CsParams,
        c: &Commitment,
        position: usize,
        o: &AggregatedOpening,
    ) -> Option<Vec<CsPoly>> {
        verify_within(
            pp,
            c,
            position,
            &o.opening,
            AggregatedOpening::bounds(pp, o.clients),
        )
    }

    fn sum_openings(pp: &CsParams, os: &[&FreshOpening]) -> AggregatedOpening {
        let kappa_cs = pp.kappa_cs;
        assert!(
            os.iter().all(|o| o.0.has_shape(pp)),
            "every opening should have the shape of the parameters"
        );

        // --- CS-ring r: small, accumulate coeff-wise then center. ---
        let mut r_acc: Vec<[i32; POLY_N]> = vec![[0i32; POLY_N]; kappa_cs];
        for o in os {
            for (acc, poly) in r_acc.iter_mut().zip(o.0.r.iter()) {
                let c = poly.coeffs();
                for k in 0..POLY_N {
                    acc[k] += c[k];
                }
            }
        }
        let r: Vec<CsPoly> = r_acc
            .into_iter()
            .map(|mut c| {
                for x in c.iter_mut() {
                    *x = center_i32(*x, CS_MODULUS);
                }
                CsPoly::from_coeffs(c)
            })
            .collect();

        // --- HVC-ring digits: the leaf digits and the path, each summed slot
        // by slot. ---
        let u: Vec<&[HVCPoly]> = os.iter().map(|o| &*o.0.u).collect();
        let path: Vec<&[HVCPoly]> = os.iter().map(|o| &*o.0.path).collect();
        AggregatedOpening {
            opening: Opening {
                r: r.into_boxed_slice(),
                u: sum_digits(&u, pp.xi() * HVC_WIDTH),
                path: sum_digits(&path, path_polys(pp.depth())),
            },
            clients: os.len(),
        }
    }
}

/// The slot-wise sum of `parts`, each `len` digit polynomials long, in
/// centered representatives mod `q_hvc`.
fn sum_digits(parts: &[&[HVCPoly]], len: usize) -> Box<[HVCPoly]> {
    // Allocate the output up front and accumulate directly into its
    // coefficients (avoids acc → output transcription). Part-major loop
    // preserves the HW prefetcher's stream over each part's contiguous data.
    // i32 accumulator suffices: each input coeff ∈ (-q/2, q/2]; summing ρ
    // stays within i32 for ρ up to ~280k.
    assert!(len > 0, "a part should hold at least one polynomial");
    let mut sum: Vec<HVCPoly> = unsafe {
        let layout = std::alloc::Layout::array::<HVCPoly>(len).unwrap();
        let ptr = std::alloc::alloc_zeroed(layout) as *mut HVCPoly;
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Vec::from_raw_parts(ptr, len, len)
    };
    for i in 0..parts.len() {
        // Software prefetch part i+1's leading cachelines into L2.
        #[cfg(target_arch = "x86_64")]
        if i + 1 < parts.len() {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T1};
            unsafe {
                let next = parts[i + 1].as_ptr() as *const i8;
                _mm_prefetch(next, _MM_HINT_T1);
                _mm_prefetch(next.add(64), _MM_HINT_T1);
                _mm_prefetch(next.add(128), _MM_HINT_T1);
                _mm_prefetch(next.add(192), _MM_HINT_T1);
            }
        }

        for (slot, poly) in parts[i].iter().enumerate() {
            wrapping_add_avx2(sum[slot].coeffs_mut(), poly.coeffs());
        }
    }

    // In-place mod-q centering pass on the output buffer.
    for poly in sum.iter_mut() {
        let coeffs = poly.coeffs_mut();
        for k in 0..POLY_N {
            coeffs[k] = center_i32(coeffs[k], HVC_MODULUS);
        }
    }
    sum.into_boxed_slice()
}

/// SIMD wrapping i32 add: `acc[i] = acc[i].wrapping_add(v[i])`. Dispatches to
/// AVX2 when available (8 i32 lanes/iter); falls back to scalar otherwise.
/// The AVX2 specialization is x86-only by design; other targets use the scalar
/// fallback and should not treat this loop as part of the portable NTT backend.
#[inline(always)]
pub(crate) fn wrapping_add_avx2(acc: &mut [i32; POLY_N], v: &[i32; POLY_N]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe { wrapping_add_avx2_impl(acc, v) };
            return;
        }
    }
    for k in 0..POLY_N {
        acc[k] = acc[k].wrapping_add(v[k]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn wrapping_add_avx2_impl(acc: &mut [i32; POLY_N], v: &[i32; POLY_N]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(POLY_N % 8, 0);
    let mut k = 0;
    while k < POLY_N {
        let a_ptr = acc.as_mut_ptr().add(k) as *mut __m256i;
        let av = _mm256_loadu_si256(a_ptr as *const __m256i);
        let bv = _mm256_loadu_si256(v.as_ptr().add(k) as *const __m256i);
        let s = _mm256_add_epi32(av, bv);
        _mm256_storeu_si256(a_ptr, s);
        k += 8;
    }
}

// ============================================================
// Tight bit-packing for Openings (wire-format compaction).
// ============================================================
//
// An opening has 3 regions, packed at the bounds of the opening's type
// (`FreshOpening::bounds`, `AggregatedOpening::bounds`):
//   r            (κ_cs CS polys, at the bound on r)
//   leaf digits  (ξ · HVC_WIDTH HVC polys, at the bound on the digits)
//   path         (τ · 2 · HVC_WIDTH HVC polys, at the bound on the digits)
//
// Tight pack uses just enough bits per coefficient for each region's bound b,
// ⌈log₂(2b + 1)⌉: for a fresh opening 8 bits for r (β_cs = 120) and
// ⌈log₂(2·ZETA + 1)⌉ = ⌈log₂(791)⌉ = 10 bits for the digits.

/// Number of bits to encode signed values in [-bound, bound].
#[inline]
pub(crate) fn bits_for_signed(bound: u32) -> u32 {
    let n = 2u64 * bound as u64 + 1;
    (64 - n.leading_zeros()).max(1)
}

/// Pack signed values in [-bound, bound] into `out` at `bits` bits each
/// (LSB-first within each byte), offset by `bound` to become unsigned.
/// Takes a slice or any iterator, so callers can transform values on the fly.
fn pack_bits<V: Borrow<i32>>(
    out: &mut Vec<u8>,
    values: impl IntoIterator<Item = V>,
    bound: u32,
    bits: u32,
) {
    assert!(bits <= 32, "u64 accumulator supports up to 32-bit values");
    let offset = bound as i64;
    let max_u: u64 = (1u64 << bits) - 1;
    let mut acc: u64 = 0;
    let mut acc_bits: u32 = 0;
    for v in values {
        let v = *v.borrow();
        debug_assert!(
            v >= -(bound as i32) && v <= bound as i32,
            "pack_bits: value {} outside [{}, {}]",
            v,
            -(bound as i32),
            bound as i32
        );
        let u = ((v as i64) + offset) as u64;
        debug_assert!(u <= max_u);
        acc |= u << acc_bits;
        acc_bits += bits;
        while acc_bits >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            acc_bits -= 8;
        }
    }
    if acc_bits > 0 {
        out.push(acc as u8);
    }
}

/// Inverse of `pack_bits`. Reads `values.len()` signed integers each `bits`
/// wide from `input` starting at `start_byte`; returns the next byte index,
/// or `None` if a value lies outside `[-bound, bound]`, which `pack_bits`
/// never writes. Either way, `values` holds every decoded value. Panics if
/// `input` ends before the last value.
fn unpack_bits(
    input: &[u8],
    start_byte: usize,
    values: &mut [i32],
    bound: u32,
    bits: u32,
) -> Option<usize> {
    assert!(
        (1..=32).contains(&bits),
        "unpack_bits: width {bits} outside 1..=32"
    );
    let offset = bound as i64;
    unpack_fields(input, start_byte, values, bound as u64, bits, |v, u| {
        *v = (u as i64 - offset) as i32
    })
}

/// Shared body of [`unpack_bits`] and [`unpack_bits64`]: decodes each field
/// `u` of up to 56 bits, checks `u <= 2 * bound` and hands `u` to `apply`
/// with its slot in `values`, which stores it there or adds it in.
///
/// Every field is read with one unaligned 8-byte little-endian load at its
/// byte, shifted down by its bit offset and masked; a field of up to 56 bits
/// starting at bit `bit % 8 < 8` always fits in that word. The window may
/// extend past `end` into whatever follows in `input`; those bits are masked
/// off. Only fields whose window would run past the end of `input` itself
/// read from a zero-padded copy of its last bytes.
#[inline(always)]
fn unpack_fields<T>(
    input: &[u8],
    start_byte: usize,
    values: &mut [T],
    bound: u64,
    bits: u32,
    apply: impl Fn(&mut T, u64),
) -> Option<usize> {
    let end = start_byte + (values.len() * bits as usize).div_ceil(8);
    assert!(end <= input.len(), "input ends before the last value");
    let bytes = &input[start_byte..];
    // Fields whose whole window lies inside `bytes`: field i starts at byte
    // ⌊i·bits/8⌋, which must be at most `bytes.len() - 8`.
    let direct = bytes.len().checked_sub(8).map_or(0, |room| {
        ((room * 8 + 7) / bits as usize + 1).min(values.len())
    });
    let (head, tail) = values.split_at_mut(direct);
    let mut in_range = decode_fields(bytes, 0, head, bound, bits, &apply);
    if !tail.is_empty() {
        let first = direct * bits as usize;
        // The rest of `input` from the first such field: at most 7 bytes, and
        // every window then starts within the first 8 bytes of `padded`.
        let rest = &bytes[first / 8..];
        let mut padded = [0u8; 16];
        padded[..rest.len()].copy_from_slice(rest);
        in_range &= decode_fields(&padded, first % 8, tail, bound, bits, &apply);
    }
    in_range.then_some(end)
}

/// Decode `values.len()` fields of `bits` bits from `bytes`, the first at bit
/// `bit0`, into `apply`. Each field's 8-byte window must lie inside
/// `bytes`. Returns whether every field is at most `2 * bound`.
#[inline(always)]
fn decode_fields<T>(
    bytes: &[u8],
    bit0: usize,
    values: &mut [T],
    bound: u64,
    bits: u32,
    apply: &impl Fn(&mut T, u64),
) -> bool {
    let mask = (1u64 << bits) - 1;
    let max_u = 2 * bound;
    let mut in_range = true;
    for (i, v) in values.iter_mut().enumerate() {
        let bit = bit0 + i * bits as usize;
        let window: [u8; 8] = bytes[bit / 8..bit / 8 + 8].try_into().expect("8 bytes");
        let u = (u64::from_le_bytes(window) >> (bit % 8)) & mask;
        in_range &= u <= max_u;
        apply(v, u);
    }
    in_range
}

// Centered packing (`pack_poly`, `pack_poly64`, `poly_packed_len*`) is exact
// only for an odd modulus: then every residue has exactly one centered
// representative in `[-(m-1)/2, (m-1)/2]`. Every caller passes one of these.
const _: () = assert!(
    CS_MODULUS % 2 == 1 && HVC_MODULUS % 2 == 1 && KAHE_MODULUS % 2 == 1,
    "centered packing needs odd moduli"
);

/// Bytes one polynomial occupies when bit-packed against an odd `modulus` —
/// each of the `N` coefficients as its centered representative in
/// `[-(modulus-1)/2, (modulus-1)/2]`, i.e. in `⌈log₂ modulus⌉` bits.
pub(crate) fn poly_packed_len(modulus: i32) -> usize {
    (POLY_N * bits_for_signed((modulus / 2) as u32) as usize).div_ceil(8)
}

/// 64-bit variants for the KAHE ring.
#[inline]
const fn bits_for_signed64(bound: u64) -> u32 {
    let n = 2u128 * bound as u128 + 1;
    let bits = 128 - n.leading_zeros();
    if bits == 0 {
        1
    } else {
        bits
    }
}

/// Widest value the 64-bit packers support: `pack_bits64` keeps up to 7
/// leftover bits in a `u64` next to the incoming value.
const MAX_BITS64: u32 = 56;

/// KAHE coefficients are packed as centered representatives, with bound
/// `(q-1)/2`, so they must fit the 64-bit packers: `q < 2^56`.
const _: () = assert!(
    bits_for_signed64((KAHE_MODULUS / 2) as u64) <= MAX_BITS64,
    "KAHE_MODULUS is too large to pack: coefficients would need more than 56 bits"
);

pub(crate) fn poly_packed_len64(modulus: i64) -> usize {
    (POLY_N * bits_for_signed64((modulus / 2) as u64) as usize).div_ceil(8)
}

/// [`pack_bits`] for `i64` values.
fn pack_bits64<V: Borrow<i64>>(
    out: &mut Vec<u8>,
    values: impl IntoIterator<Item = V>,
    bound: u64,
    bits: u32,
) {
    assert!(
        bits <= MAX_BITS64,
        "u64 accumulator supports up to 56-bit values"
    );
    let offset = bound as i64;
    let max_u: u64 = (1u64 << bits) - 1;
    let mut acc: u64 = 0;
    let mut acc_bits: u32 = 0;
    for v in values {
        let v = *v.borrow();
        debug_assert!(
            v >= -(bound as i64) && v <= bound as i64,
            "pack_bits64: value {v} outside [-{bound}, {bound}]"
        );
        let u = (v + offset) as u64;
        debug_assert!(u <= max_u);
        acc |= u << acc_bits;
        acc_bits += bits;
        while acc_bits >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            acc_bits -= 8;
        }
    }
    if acc_bits > 0 {
        out.push(acc as u8);
    }
}

/// [`unpack_bits`] for `i64` values of up to 56 bits.
#[cfg(test)]
fn unpack_bits64(
    input: &[u8],
    start_byte: usize,
    values: &mut [i64],
    bound: u64,
    bits: u32,
) -> Option<usize> {
    assert!(
        (1..=MAX_BITS64).contains(&bits),
        "unpack_bits64: width {bits} outside 1..=56"
    );
    let offset = bound as i64;
    unpack_fields(input, start_byte, values, bound, bits, |v, u| {
        *v = u as i64 - offset
    })
}

/// [`pack_poly`] for i64 coefficient arrays (KAHE ring).
pub(crate) fn pack_poly64(coeffs: &[i64], modulus: i64, out: &mut Vec<u8>) {
    let bound = (modulus / 2) as u64;
    let centered = coeffs.iter().map(|&x| center_i64(x, modulus));
    pack_bits64(out, centered, bound, bits_for_signed64(bound));
}

/// [`unpack_poly`] for i64 coefficient arrays (KAHE ring).
#[cfg(test)]
pub(crate) fn unpack_poly64(
    input: &[u8],
    start: usize,
    modulus: i64,
) -> Option<([i64; POLY_N], usize)> {
    let bound = (modulus / 2) as u64;
    let mut coeffs = [0i64; POLY_N];
    let next = unpack_bits64(input, start, &mut coeffs, bound, bits_for_signed64(bound))?;
    Some((coeffs, next))
}

/// [`unpack_poly64`], but adding each coefficient into `acc` instead of
/// returning the polynomial, so a sum of packed polynomials never holds them
/// individually. `None` under the same condition as [`unpack_poly64`]; `acc`
/// then already holds the sum including this polynomial's decoded values.
pub(crate) fn add_unpacked_poly64(
    input: &[u8],
    start: usize,
    modulus: i64,
    acc: &mut [i64; POLY_N],
) -> Option<usize> {
    let bound = (modulus / 2) as u64;
    let offset = bound as i64;
    unpack_fields(
        input,
        start,
        acc,
        bound,
        bits_for_signed64(bound),
        |x, u| *x += u as i64 - offset,
    )
}

/// Append one polynomial's coefficients to `out`, packed against an odd
/// `modulus`. Each coefficient is first reduced to its centered representative
/// in `[-(modulus-1)/2, (modulus-1)/2]`, so it takes `⌈log₂ modulus⌉` bits and
/// any input representative is accepted. The wire bytes therefore depend only
/// on the residues, and unpacking returns the centered representatives, which
/// compare equal (mod `modulus`) to the packed polynomial.
pub(crate) fn pack_poly(coeffs: &[i32], modulus: i32, out: &mut Vec<u8>) {
    let bound = (modulus / 2) as u32;
    let centered = coeffs.iter().map(|&x| center_i32(x, modulus));
    pack_bits(out, centered, bound, bits_for_signed(bound));
}

/// Inverse of [`pack_poly`]: read one polynomial's `N` coefficients starting at
/// `start`, returning them (centered) and the next byte index. `None` if a
/// field holds a value above `modulus - 1`, i.e. a second encoding of a
/// residue, so every polynomial has exactly one encoding.
pub(crate) fn unpack_poly(
    input: &[u8],
    start: usize,
    modulus: i32,
) -> Option<([i32; POLY_N], usize)> {
    let bound = (modulus / 2) as u32;
    let mut coeffs = [0i32; POLY_N];
    let next = unpack_bits(input, start, &mut coeffs, bound, bits_for_signed(bound))?;
    Some((coeffs, next))
}

pub(crate) fn commitment_len() -> usize {
    poly_packed_len(HVC_MODULUS)
}

impl Commitment {
    /// Bit-packed wire form: the single HVC root packed against `HVC_MODULUS`.
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(commitment_len());
        pack_poly(self.root.coeffs(), HVC_MODULUS, &mut out);
        out
    }

    /// The commitment from its wire form, as
    /// [`ClientOutput::commitment`](crate::protocol::client::ClientOutput::commitment)
    /// gives it; `None` unless `bytes` is exactly one packed HVC polynomial.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != commitment_len() {
            return None;
        }
        let (coeffs, _) = unpack_poly(bytes, 0, HVC_MODULUS)?;
        Some(Commitment {
            root: HVCPoly::from_coeffs(coeffs),
        })
    }
}

/// Byte length of the wire form of an opening with `kappa_cs` polynomials
/// in `r` and `xi` leaf elements under a path of `depth` levels, packed at the
/// widths for `bounds`.
fn opening_len(kappa_cs: usize, xi: usize, depth: usize, bounds: Bounds) -> usize {
    ((kappa_cs * POLY_N) * bits_for_signed(bounds.r) as usize
        + (opening_digit_polys(xi, depth) * POLY_N) * bits_for_signed(bounds.digits) as usize)
        .div_ceil(8)
}

/// Why bytes are not the wire form of an opening.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum OpeningDecodeError {
    /// The bytes are not as long as the parameters prescribe.
    WrongLength,
    /// A coefficient lies outside its bound, which the encoder never writes.
    OutOfRange,
}

impl Opening {
    /// Length of the wire form at the widths for `bounds`.
    fn len_within(pp: &CsParams, bounds: Bounds) -> usize {
        opening_len(pp.kappa_cs, pp.xi(), pp.depth(), bounds)
    }

    /// `r`, the leaf digits and the path, every coefficient in the fewest bits
    /// that hold `bounds`. The format of both [`FreshOpening::to_bytes`] and
    /// [`AggregatedOpening::to_bytes`].
    fn to_bytes_within(&self, pp: &CsParams, bounds: Bounds) -> Vec<u8> {
        let (r_bits, digit_bits) = (bits_for_signed(bounds.r), bits_for_signed(bounds.digits));
        let mut bytes = Vec::with_capacity(Self::len_within(pp, bounds));
        for poly in self.r.iter() {
            pack_bits(&mut bytes, poly.coeffs(), bounds.r, r_bits);
        }
        for poly in self.digits() {
            pack_bits(&mut bytes, poly.coeffs(), bounds.digits, digit_bits);
        }
        bytes
    }

    /// Inverse of [`Self::to_bytes_within`], with the shape the parameters
    /// prescribe.
    fn from_bytes_within(
        pp: &CsParams,
        bounds: Bounds,
        bytes: &[u8],
    ) -> Result<Opening, OpeningDecodeError> {
        if bytes.len() != Self::len_within(pp, bounds) {
            return Err(OpeningDecodeError::WrongLength);
        }
        let (r_bits, digit_bits) = (bits_for_signed(bounds.r), bits_for_signed(bounds.digits));
        let mut r = vec![CsPoly::default(); pp.kappa_cs];
        let mut u = vec![HVCPoly::default(); pp.xi() * HVC_WIDTH];
        let mut path = vec![HVCPoly::default(); path_polys(pp.depth())];
        let mut byte_idx = 0usize;
        let mut tmp = [0i32; POLY_N];
        for poly in r.iter_mut() {
            byte_idx = unpack_bits(bytes, byte_idx, &mut tmp, bounds.r, r_bits)
                .ok_or(OpeningDecodeError::OutOfRange)?;
            *poly = CsPoly::from_coeffs(tmp);
        }
        for poly in u.iter_mut().chain(path.iter_mut()) {
            byte_idx = unpack_bits(
                bytes,
                byte_idx,
                poly.coeffs_mut(),
                bounds.digits,
                digit_bits,
            )
            .ok_or(OpeningDecodeError::OutOfRange)?;
        }
        debug_assert_eq!(byte_idx, bytes.len());
        Ok(Opening {
            r: r.into_boxed_slice(),
            u: u.into_boxed_slice(),
            path: path.into_boxed_slice(),
        })
    }
}

/// Bounds for a sum of the openings of at most `clients` clients: `clients`
/// times the fresh bounds, capped at the aggregate bounds.
fn aggregated_bounds(beta_cs: u32, r_bound: u32, beta_agg_hvc: u32, clients: usize) -> Bounds {
    let clients = u32::try_from(clients).unwrap_or(u32::MAX);
    Bounds {
        r: clients.saturating_mul(beta_cs).min(r_bound),
        digits: clients
            .saturating_mul(chipmunk_code::ZETA)
            .min(beta_agg_hvc),
    }
}

/// One committed value per server: the Shamir share of the single KAHE key
pub(crate) const MU_CS: usize = 1;
/// BDLOP randomness width
pub(crate) const KAPPA_CS: usize = 5;
/// Fresh per-opening randomness radius.
pub(crate) const BETA_CS: u32 = 120;
/// Aggregate verify bound: `ρ_max·β_cs` at `ρ_max = 300`.
pub(crate) const R_BOUND: u32 = RHO_MAX * BETA_CS;
/// Aggregated HVC digit bound: `ρ_max·ζ`.
pub(crate) fn beta_agg_hvc() -> u32 {
    RHO_MAX * chipmunk_code::ZETA
}

/// Length of a server's entry, the aggregated opening of at most `clients`
/// clients, from the dimensions alone, so a caller sizing a wire budget does
/// not have to sample a CRS to ask.
pub(crate) fn aggregated_opening_len_for(
    n_servers: usize,
    mu_cs: usize,
    kappa_cs: usize,
    clients: usize,
) -> usize {
    let depth = n_servers.next_power_of_two().max(2).trailing_zeros() as usize;
    let bounds = aggregated_bounds(BETA_CS, R_BOUND, beta_agg_hvc(), clients);
    opening_len(kappa_cs, 1 + mu_cs, depth, bounds)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the server's gate does: the per-opening norm check, then the
    /// batched equations.
    fn gate_and_batch(
        pp: &CsParams,
        position: usize,
        comms: &[&Commitment],
        openings: &[&FreshOpening],
        weights: &[Vec<u16>],
    ) -> bool {
        openings
            .iter()
            .all(|o| HidingMerkleCommitment::check_fresh_norms(pp, o))
            && HidingMerkleCommitment::verify_fresh_batch(pp, position, comms, openings, weights)
    }

    /// Whether `o` opens `c` at `position` within the fresh bounds.
    fn verify_fresh(pp: &CsParams, c: &Commitment, position: usize, o: &FreshOpening) -> bool {
        HidingMerkleCommitment::verify_fresh(pp, c, position, o).is_some()
    }
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    fn rand_share_vec<R: Rng>(rng: &mut R, mu: usize) -> Vec<CsPoly> {
        (0..mu).map(|_| CsPoly::rand_poly(rng)).collect()
    }

    fn rand_shares<R: Rng>(rng: &mut R, n: usize, mu: usize) -> Vec<Vec<CsPoly>> {
        (0..n).map(|_| rand_share_vec(rng, mu)).collect()
    }

    /// The byte-at-a-time decoder `unpack_bits` and `unpack_bits64` used to
    /// be, kept as the reference they must agree with.
    fn unpack_reference(
        input: &[u8],
        start: usize,
        n: usize,
        bound: u64,
        bits: u32,
    ) -> (Vec<i64>, usize) {
        let mut out = Vec::with_capacity(n);
        let (mut acc, mut acc_bits, mut idx) = (0u128, 0u32, start);
        for _ in 0..n {
            while acc_bits < bits {
                acc |= (input[idx] as u128) << acc_bits;
                idx += 1;
                acc_bits += 8;
            }
            out.push((acc & ((1u128 << bits) - 1)) as i64 - bound as i64);
            acc >>= bits;
            acc_bits -= bits;
        }
        (out, idx)
    }

    /// The word-at-a-time decoders agree with the byte-at-a-time reference at
    /// every width, start offset and length: when the region ends exactly at
    /// the end of the input, so its last values go through the zero-padded
    /// copy, and when other bytes follow it, which the 8-byte windows read
    /// into but must not affect the result.
    #[test]
    fn unpack_matches_the_bytewise_reference() {
        let mut rng = ChaCha20Rng::from_seed([105u8; 32]);
        for bits in [1u32, 7, 8, 9, 17, 31, 32, 33, 46, 47, 55, 56] {
            for start in [0usize, 1, 3] {
                for n in [0usize, 1, 7, 8, 9, 2048] {
                    let len = start + (n * bits as usize).div_ceil(8);
                    let input: Vec<u8> = (0..len).map(|_| rng.gen()).collect();
                    let bound = (1u64 << (bits - 1)) - 1;
                    let (expected, end) = unpack_reference(&input, start, n, bound, bits);
                    // The decoders reject any value outside [-bound, bound].
                    let expected_end = expected.iter().all(|&v| v <= bound as i64).then_some(end);

                    for trailing in [0usize, 1, 7, 8, 20] {
                        let mut buf = input.clone();
                        buf.extend((0..trailing).map(|_| rng.gen::<u8>()));
                        let case = format!("bits={bits} start={start} n={n} trailing={trailing}");

                        let mut got64 = vec![0i64; n];
                        let end = unpack_bits64(&buf, start, &mut got64, bound, bits);
                        assert_eq!((got64, end), (expected.clone(), expected_end), "64: {case}");

                        if bits <= 32 {
                            let mut got32 = vec![0i32; n];
                            let end = unpack_bits(&buf, start, &mut got32, bound as u32, bits);
                            let got32: Vec<i64> = got32.into_iter().map(i64::from).collect();
                            assert_eq!(
                                (got32, end),
                                (expected.clone(), expected_end),
                                "32: {case}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Input that ends before the last value panics before decoding.
    #[test]
    #[should_panic(expected = "input ends before the last value")]
    fn unpack_panics_on_short_input() {
        let mut values = [0i64; 4];
        unpack_bits64(&[0u8; 22], 0, &mut values, 1 << 44, 46);
    }

    /// Adding a packed polynomial into a sum gives the same sum as unpacking
    /// it and adding the result, ends at the same byte, and rejects the same
    /// non-canonical field.
    #[test]
    fn add_unpacked_matches_unpack_then_add() {
        let mut rng = ChaCha20Rng::from_seed([109u8; 32]);
        let q = KAHE_MODULUS;
        let polys: Vec<[i64; POLY_N]> = (0..3)
            .map(|_| core::array::from_fn(|_| rng.gen_range(-q..=q)))
            .collect();
        let mut bytes = vec![0xA5u8; 3];
        for p in &polys {
            pack_poly64(p, q, &mut bytes);
        }
        let (mut want, mut got) = ([0i64; POLY_N], [0i64; POLY_N]);
        let (mut s1, mut s2) = (3, 3);
        for _ in &polys {
            let (p, next) = unpack_poly64(&bytes, s1, q).unwrap();
            for (w, c) in want.iter_mut().zip(p) {
                *w += c;
            }
            s1 = next;
            s2 = add_unpacked_poly64(&bytes, s2, q, &mut got).unwrap();
        }
        assert_eq!(got, want);
        assert_eq!((s1, s2), (bytes.len(), bytes.len()));

        // A field holding q decodes to (q + 1) / 2 ≡ -(q - 1) / 2 and is rejected.
        let bits = bits_for_signed64((q / 2) as u64);
        set_field(&mut bytes, 3 * 8 + 7 * bits as usize, bits, q as u64);
        assert!(unpack_poly64(&bytes, 3, q).is_none());
        assert!(add_unpacked_poly64(&bytes, 3, q, &mut [0; POLY_N]).is_none());
    }

    #[test]
    fn commitment_round_trip() {
        let mut rng = ChaCha20Rng::from_seed([10u8; 32]);
        let comm = Commitment {
            root: HVCPoly::rand_poly(&mut rng),
        };
        let bytes = comm.to_bytes();
        assert_eq!(bytes.len(), poly_packed_len(HVC_MODULUS));
        assert!(bytes.len() < POLY_N * 4);
        assert_eq!(Commitment::from_bytes(&bytes).unwrap().root, comm.root);
        assert!(Commitment::from_bytes(&[0u8; 3]).is_none());
    }

    /// The top weight may be one below the smaller modulus, never equal to it.
    #[test]
    fn batch_weight_bound_stays_below_both_moduli() {
        assert!(batch_weights_distinct(
            BATCH_WEIGHT_BOUND,
            CS_MODULUS,
            HVC_MODULUS
        ));
        assert!(batch_weights_distinct(8, 8, 100));
        assert!(!batch_weights_distinct(9, 8, 100));
        assert!(batch_weights_distinct(8, 100, 8));
        assert!(!batch_weights_distinct(9, 100, 8));
        assert!(is_prime(2) && is_prime(40961) && is_prime(139301));
        assert!(!is_prime(1) && !is_prime(4) && !is_prime(40962));
    }

    /// A batch of honest openings at one position passes with any weights;
    /// a single tampered member — a digit of c², a coefficient of r, a digit of
    /// c¹, a path digit or the root — fails it.
    #[test]
    fn batched_fresh_check_accepts_honest_and_catches_one_bad_member() {
        let mut rng = ChaCha20Rng::from_seed([77u8; 32]);
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, 4, 1, 5);
        let position = 2;
        let rounds: Vec<(Commitment, FreshOpening)> = (0..12)
            .map(|_| {
                let shares = rand_shares(&mut rng, 4, 1);
                let (c, mut os) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
                (c, os.swap_remove(position))
            })
            .collect();
        let comms: Vec<&Commitment> = rounds.iter().map(|(c, _)| c).collect();
        let opens: Vec<&FreshOpening> = rounds.iter().map(|(_, o)| o).collect();
        let weights = batch_weights(&mut rng, 3, rounds.len());
        assert!(gate_and_batch(&pp, position, &comms, &opens, &weights));

        fn unit(i: usize) -> CsPoly {
            let mut c = [0i32; POLY_N];
            c[i] = 1;
            CsPoly::from_coeffs(c)
        }
        let tamper: [fn(&mut Commitment, &mut FreshOpening); 5] = [
            |_, o| o.0.u[HVC_WIDTH].coeffs_mut()[0] += 1,
            |_, o| o.r_mut()[1] += unit(5),
            |_, o| o.0.u[0].coeffs_mut()[0] += 1,
            |_, o| o.0.path[o.0.path.len() - 1].coeffs_mut()[7] -= 1,
            |c, _| c.root.coeffs_mut()[3] += 1,
        ];
        for (which, t) in tamper.iter().enumerate() {
            let mut bad = rounds.clone();
            let (c, o) = &mut bad[5];
            t(c, o);
            assert!(!verify_fresh(&pp, c, position, o), "tamper {which}");
            let comms: Vec<&Commitment> = bad.iter().map(|(c, _)| c).collect();
            let opens: Vec<&FreshOpening> = bad.iter().map(|(_, o)| o).collect();
            assert!(
                !gate_and_batch(&pp, position, &comms, &opens, &weights),
                "tamper {which} slipped through the batch"
            );
        }
    }

    #[test]
    fn simd_kernels_match_scalar() {
        #[cfg(target_arch = "x86_64")]
        let avx2 = std::is_x86_feature_detected!("avx2");
        let mut rng = ChaCha20Rng::from_seed([78u8; 32]);
        let random = |rng: &mut ChaCha20Rng, bound: u32| {
            let mut coeffs = [0i32; POLY_N];
            for c in coeffs.iter_mut() {
                *c = rng.gen_range(-(bound as i64)..=bound as i64) as i32;
            }
            coeffs
        };

        // the norm gate sees any i32, forged openings included
        let extreme = [i32::MIN; POLY_N];
        for coeffs in [1u32, 34, 116, 20_480, 1 << 30]
            .map(|bound| random(&mut rng, bound))
            .into_iter()
            .chain([extreme])
        {
            let norm = arithmetic::infinity_norm_i32(&coeffs);
            assert!(norm_within(&coeffs, norm));
            assert_eq!(norm_within(&coeffs, norm.saturating_sub(1)), norm == 0);
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                assert_eq!(unsafe { infinity_norm_avx2(&coeffs) }, norm);
            }
        }

        // the accumulation only ever sees inputs the batch bounds keep exact
        // in i32, so neither kernel may overflow here
        for bound in [1u32, 34, 116, 20_480] {
            let coeffs = random(&mut rng, bound);
            let mut expected = [0i32; POLY_N];
            let mut dispatched = [0i32; POLY_N];
            #[cfg(target_arch = "x86_64")]
            let mut vectorised = [0i32; POLY_N];
            for weight in [0i32, 1, 7, BATCH_WEIGHT_BOUND as i32 - 1] {
                mac_i32_scalar(&mut expected, &coeffs, weight);
                mac_i32(&mut dispatched, &coeffs, weight);
                #[cfg(target_arch = "x86_64")]
                if avx2 {
                    unsafe { mac_i32_avx2(&mut vectorised, &coeffs, weight) };
                }
            }
            assert_eq!(dispatched, expected);
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                assert_eq!(vectorised, expected);
            }
        }
    }

    #[test]
    fn commit_verify_mu_1() {
        let mut rng = ChaCha20Rng::from_seed([1u8; 32]);
        for n_servers in [1usize, 2, 3, 4, 7] {
            let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, n_servers, MU_CS, KAPPA_CS);
            assert_eq!(pp.mu_cs, 1);
            let shares = rand_shares(&mut rng, n_servers, pp.mu_cs);
            let (comm, openings) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
            assert_eq!(openings.len(), n_servers);
            for (i, (o, share)) in openings.iter().zip(&shares).enumerate() {
                assert_eq!(
                    HidingMerkleCommitment::verify_fresh(&pp, &comm, i, o).as_ref(),
                    Some(share)
                );
            }
        }
    }

    #[test]
    fn commit_verify_mu_3() {
        let mut rng = ChaCha20Rng::from_seed([10u8; 32]);
        for n_servers in [1usize, 2, 3, 5, 7] {
            let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, n_servers, 3, 5);
            assert_eq!(pp.mu_cs, 3);
            assert_eq!(pp.xi(), 4);
            let shares = rand_shares(&mut rng, n_servers, pp.mu_cs);
            let (comm, openings) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
            for (i, (o, share)) in openings.iter().zip(&shares).enumerate() {
                assert_eq!(
                    HidingMerkleCommitment::verify_fresh(&pp, &comm, i, o).as_ref(),
                    Some(share),
                    "verify failed for n_servers={}",
                    n_servers
                );
            }
        }
    }

    #[test]
    fn commit_verify_mu_4() {
        let mut rng = ChaCha20Rng::from_seed([11u8; 32]);
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, 4, 4, 5);
        assert_eq!(pp.xi(), 5);
        let shares = rand_shares(&mut rng, 4, 4);
        let (comm, openings) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
        for (i, (o, share)) in openings.iter().zip(&shares).enumerate() {
            assert_eq!(
                HidingMerkleCommitment::verify_fresh(&pp, &comm, i, o).as_ref(),
                Some(share)
            );
        }
    }

    #[test]
    fn high_norm_r_rejected() {
        let mut rng = ChaCha20Rng::from_seed([2u8; 32]);
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, 4, MU_CS, KAPPA_CS);
        let shares = rand_shares(&mut rng, 4, pp.mu_cs);
        let (comm, mut openings) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
        // A uniform CS poly has ‖·‖∞ ≈ q_cs/2 = 75206 ≫ β_cs = 120.
        openings[1].r_mut()[0] = CsPoly::rand_poly(&mut rng);
        assert!(!verify_fresh(&pp, &comm, 1, &openings[1]));
    }

    #[test]
    fn high_norm_hvc_digit_rejected() {
        let mut rng = ChaCha20Rng::from_seed([12u8; 32]);
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, 4, MU_CS, KAPPA_CS);
        let shares = rand_shares(&mut rng, 4, pp.mu_cs);
        let (comm, mut openings) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
        assert!(verify_fresh(&pp, &comm, 0, &openings[0]));
        // Push a single decomposition digit past ζ (still < q_hvc/2 so it's a
        // valid HVCPoly coefficient, just out of the honest digit range).
        let over = chipmunk_code::ZETA as i32 + 1;
        openings[0].0.u[0] = HVCPoly::from_coeffs([over; POLY_N]);
        assert!(!verify_fresh(&pp, &comm, 0, &openings[0]));
    }

    #[test]
    fn fresh_verify_rejects_oversized_randomness() {
        let mut rng = ChaCha20Rng::from_seed([13u8; 32]);
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, 4, MU_CS, KAPPA_CS);
        let shares = rand_shares(&mut rng, 4, pp.mu_cs);
        let (comm, openings) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
        assert!(verify_fresh(&pp, &comm, 0, &openings[0]));

        // a cheating client commits with r drawn at the aggregate bound instead
        // of β_cs: the opening is algebraically valid, but the fresh check
        // rejects it
        let r: Vec<CsPoly> = (0..pp.kappa_cs)
            .map(|_| CsPoly::rand_mod_p(&mut rng, pp.r_bound))
            .collect();
        let u = bridge_leaf(&leaf_block(&pp.a_ntt, &pp.b_matrix_ntt, &r, &shares[0]));
        let mut labels = vec![HVCPoly::default(); pp.n_leaves];
        labels[0] = pp.leaf_hash.hash(&u);
        let tree = Tree::new_with_leaf_nodes(&labels, &pp.hasher);
        let comm = Commitment { root: tree.root() };
        let raw_path = tree.gen_proof(0);
        let mut path = Vec::new();
        for (l, r) in raw_path.nodes.iter() {
            path.extend_from_slice(&l.decompose_r());
            path.extend_from_slice(&r.decompose_r());
        }
        let opening = FreshOpening(Opening {
            r: r.into_boxed_slice(),
            u: u.into_boxed_slice(),
            path: path.into_boxed_slice(),
        });
        assert!(!verify_fresh(&pp, &comm, 0, &opening));

        // the batch algebra can't see the norm: only the norm gate keeps this
        // opening out of a batch
        let weights = batch_weights(&mut rng, 1, 1);
        assert!(HidingMerkleCommitment::verify_fresh_batch(
            &pp,
            0,
            &[&comm],
            &[&opening],
            &weights
        ));
        assert!(!gate_and_batch(&pp, 0, &[&comm], &[&opening], &weights));
    }

    /// The share is read off the second digit group, so changing those digits
    /// changes the leaf's label and the path no longer reaches the root; and
    /// an `r` that does not match the first group is rejected outright.
    #[test]
    fn wrong_share_digits_or_r_rejected() {
        let mut rng = ChaCha20Rng::from_seed([4u8; 32]);
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, 4, MU_CS, KAPPA_CS);
        let shares = rand_shares(&mut rng, 4, pp.mu_cs);
        let (comm, openings) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
        let mut digits = openings[0].clone();
        digits.0.u[HVC_WIDTH].coeffs_mut()[0] += 1;
        assert!(!verify_fresh(&pp, &comm, 0, &digits));
        let mut r = openings[0].clone();
        r.r_mut().swap(0, 1);
        assert!(!verify_fresh(&pp, &comm, 0, &r));
    }

    #[test]
    fn sum_homomorphism_mu_1() {
        let mut rng = ChaCha20Rng::from_seed([5u8; 32]);
        let n_servers = 4;
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, n_servers, MU_CS, KAPPA_CS);
        let shares_a = rand_shares(&mut rng, n_servers, pp.mu_cs);
        let shares_b = rand_shares(&mut rng, n_servers, pp.mu_cs);
        let (comm_a, opens_a) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares_a);
        let (comm_b, opens_b) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares_b);
        let comm_sum = HidingMerkleCommitment::sum_commitment_refs(&[&comm_a, &comm_b]);
        for i in 0..n_servers {
            let summed = HidingMerkleCommitment::sum_openings(&pp, &[&opens_a[i], &opens_b[i]]);
            assert_eq!(
                HidingMerkleCommitment::verify(&pp, &comm_sum, i, &summed),
                Some(vec![shares_a[i][0] + shares_b[i][0]])
            );
        }
    }

    /// Openings of another shape are a bug of the caller, which built them
    /// with other parameters, not something a client can send: decoding
    /// gives every opening the parameters' shape.
    #[test]
    #[should_panic(expected = "the shape of the parameters")]
    fn sum_of_openings_of_another_shape_panics() {
        let mut rng = ChaCha20Rng::from_seed([9u8; 32]);
        let n_servers = 4;
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, n_servers, MU_CS, KAPPA_CS);
        let other =
            HidingMerkleCommitment::setup_with_dims(&mut rng, n_servers, MU_CS + 1, KAPPA_CS);
        let shares_a = rand_shares(&mut rng, n_servers, pp.mu_cs);
        let shares_b = rand_shares(&mut rng, n_servers, other.mu_cs);
        let (_, opens_a) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares_a);
        let (_, opens_b) = HidingMerkleCommitment::commit(&mut rng, &other, &shares_b);
        HidingMerkleCommitment::sum_openings(&pp, &[&opens_a[0], &opens_b[0]]);
    }

    /// The empty sum is the zero opening, which opens the empty sum of
    /// commitments (the zero commitment) to the zero share.
    #[test]
    fn empty_sum_is_the_zero_opening() {
        let mut rng = ChaCha20Rng::from_seed([10u8; 32]);
        let n_servers = 4;
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, n_servers, MU_CS, KAPPA_CS);
        for position in 0..n_servers {
            let zero = HidingMerkleCommitment::sum_openings(&pp, &[]);
            let empty = HidingMerkleCommitment::sum_commitment_refs(&[]);
            assert_eq!(
                HidingMerkleCommitment::verify(&pp, &empty, position, &zero),
                Some(vec![CsPoly::default(); pp.mu_cs])
            );
        }
        // but it does not open an actual commitment
        let shares = rand_shares(&mut rng, n_servers, pp.mu_cs);
        let (comm, _) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
        let zero = HidingMerkleCommitment::sum_openings(&pp, &[]);
        assert!(HidingMerkleCommitment::verify(&pp, &comm, 0, &zero).is_none());
    }

    #[test]
    fn sum_homomorphism_mu_4() {
        let mut rng = ChaCha20Rng::from_seed([6u8; 32]);
        let n_servers = 4;
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, n_servers, 4, 5);
        let shares_a = rand_shares(&mut rng, n_servers, pp.mu_cs);
        let shares_b = rand_shares(&mut rng, n_servers, pp.mu_cs);
        let (comm_a, opens_a) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares_a);
        let (comm_b, opens_b) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares_b);
        let comm_sum = HidingMerkleCommitment::sum_commitment_refs(&[&comm_a, &comm_b]);
        for i in 0..n_servers {
            let summed = HidingMerkleCommitment::sum_openings(&pp, &[&opens_a[i], &opens_b[i]]);
            let want: Vec<CsPoly> = (0..pp.mu_cs)
                .map(|k| shares_a[i][k] + shares_b[i][k])
                .collect();
            assert_eq!(
                HidingMerkleCommitment::verify(&pp, &comm_sum, i, &summed),
                Some(want)
            );
        }
    }

    /// Polynomials are packed as centered representatives: any input
    /// representative in (-m, m) round-trips to an equal residue, in
    /// ⌈log₂ m⌉ bits per coefficient.
    #[test]
    fn poly_packing_is_centered_and_tight() {
        // edge cases of the centering, and inputs outside (-m, m)
        for m in [CS_MODULUS, HVC_MODULUS] {
            let h = m / 2;
            for extra in [0, 3 * m + 5, i32::MIN + 1] {
                let mut coeffs = [0i32; POLY_N];
                for (c, x) in coeffs
                    .iter_mut()
                    .zip([h, h + 1, -h, -h - 1, m - 1, -(m - 1), extra])
                {
                    *c = x;
                }
                let mut out = Vec::new();
                pack_poly(&coeffs, m, &mut out);
                let (back, _) = unpack_poly(&out, 0, m).unwrap();
                for (&a, &b) in coeffs.iter().zip(&back) {
                    assert_eq!(a.rem_euclid(m), b.rem_euclid(m));
                    assert!(2 * b.abs() < m);
                }
            }
        }
        let (m, h) = (KAHE_MODULUS, KAHE_MODULUS / 2);
        for extra in [0, 3 * m + 5, i64::MIN + 1] {
            let mut coeffs = [0i64; POLY_N];
            for (c, x) in coeffs
                .iter_mut()
                .zip([h, h + 1, -h, -h - 1, m - 1, -(m - 1), extra])
            {
                *c = x;
            }
            let mut out = Vec::new();
            pack_poly64(&coeffs, m, &mut out);
            let (back, _) = unpack_poly64(&out, 0, m).unwrap();
            for (&a, &b) in coeffs.iter().zip(&back) {
                assert_eq!(a.rem_euclid(m), b.rem_euclid(m));
                assert!(2 * b.abs() < m);
            }
        }
        let mut rng = ChaCha20Rng::from_seed([9u8; 32]);
        for modulus in [CS_MODULUS, HVC_MODULUS] {
            let coeffs: [i32; POLY_N] =
                std::array::from_fn(|_| rng.gen_range(-(modulus - 1)..modulus));
            let mut out = Vec::new();
            pack_poly(&coeffs, modulus, &mut out);
            let bits = 32 - ((modulus - 1) as u32).leading_zeros();
            assert_eq!(out.len(), (POLY_N * bits as usize).div_ceil(8));
            assert_eq!(out.len(), poly_packed_len(modulus));
            let (back, next) = unpack_poly(&out, 0, modulus).unwrap();
            assert_eq!(next, out.len());
            for (&a, &b) in coeffs.iter().zip(&back) {
                assert_eq!(a.rem_euclid(modulus), b.rem_euclid(modulus));
                assert!(2 * b.abs() < modulus);
            }
        }
        let coeffs: [i64; POLY_N] =
            std::array::from_fn(|_| rng.gen_range(-(KAHE_MODULUS - 1)..KAHE_MODULUS));
        let mut out = Vec::new();
        pack_poly64(&coeffs, KAHE_MODULUS, &mut out);
        let bits = 64 - ((KAHE_MODULUS - 1) as u64).leading_zeros();
        assert_eq!(out.len(), (POLY_N * bits as usize).div_ceil(8));
        assert_eq!(out.len(), poly_packed_len64(KAHE_MODULUS));
        let (back, next) = unpack_poly64(&out, 0, KAHE_MODULUS).unwrap();
        assert_eq!(next, out.len());
        for (&a, &b) in coeffs.iter().zip(&back) {
            assert_eq!(a.rem_euclid(KAHE_MODULUS), b.rem_euclid(KAHE_MODULUS));
            assert!(2 * b.abs() < KAHE_MODULUS);
        }
    }

    #[test]
    fn pack_round_trip_fresh_opening() {
        let mut rng = ChaCha20Rng::from_seed([100u8; 32]);
        let n_servers = 4;
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, n_servers, 5, 5);
        let shares = rand_shares(&mut rng, n_servers, pp.mu_cs);
        let (_, openings) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
        for o in &openings {
            let bytes = o.to_bytes(&pp);
            assert_eq!(bytes.len(), FreshOpening::wire_len(&pp));
            let unpacked = FreshOpening::from_bytes(&pp, &bytes).unwrap();
            assert_eq!(o.0.r, unpacked.0.r);
            assert_eq!(o.0.u, unpacked.0.u);
            assert_eq!(o.0.path, unpacked.0.path);
        }
    }

    /// An opening decodes only from exactly as many bytes as its type takes:
    /// one byte fewer or one byte more is rejected, and so are the bytes of
    /// a fresh opening read as a sum of two.
    #[test]
    fn unpack_requires_the_exact_length() {
        let mut rng = ChaCha20Rng::from_seed([104u8; 32]);
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, 4, MU_CS, KAPPA_CS);
        let shares = rand_shares(&mut rng, 4, pp.mu_cs);
        let (_, openings) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
        let bytes = openings[0].to_bytes(&pp);
        let decode = |bytes: &[u8]| FreshOpening::from_bytes(&pp, bytes).err();
        assert_eq!(decode(&bytes), None);
        assert_eq!(
            decode(&bytes[..bytes.len() - 1]),
            Some(OpeningDecodeError::WrongLength)
        );
        let mut long = bytes.clone();
        long.push(0);
        assert_eq!(decode(&long), Some(OpeningDecodeError::WrongLength));
        assert_eq!(
            AggregatedOpening::from_bytes(&pp, 2, &bytes).err(),
            Some(OpeningDecodeError::WrongLength)
        );
    }

    /// Overwrite the `bits`-wide field at bit offset `at` of `bytes` with `u`.
    fn set_field(bytes: &mut [u8], at: usize, bits: u32, u: u64) {
        for k in 0..bits as usize {
            let (byte, bit) = ((at + k) / 8, (at + k) % 8);
            bytes[byte] = (bytes[byte] & !(1 << bit)) | ((((u >> k) & 1) as u8) << bit);
        }
    }

    /// A field holding `u + m` instead of `u` decodes to the same residue, so
    /// without a range check a polynomial would have several encodings. The
    /// decoders accept the largest canonical value `m - 1` and reject `m`.
    #[test]
    fn unpack_poly_rejects_non_canonical_encodings() {
        let mut rng = ChaCha20Rng::from_seed([107u8; 32]);
        for m in [CS_MODULUS, HVC_MODULUS] {
            let h = m / 2;
            let bits = bits_for_signed(h as u32);
            let mut coeffs: [i32; POLY_N] = std::array::from_fn(|_| rng.gen_range(-h..=h));
            coeffs[5] = -h; // field value u = 0, whose second encoding is m
            let mut good = Vec::new();
            pack_poly(&coeffs, m, &mut good);
            assert!(unpack_poly(&good, 0, m).is_some());

            let mut largest = good.clone();
            set_field(&mut largest, 5 * bits as usize, bits, (m - 1) as u64);
            let (back, _) = unpack_poly(&largest, 0, m).expect("m - 1 is canonical");
            assert_eq!(back[5], h);

            let mut second = good.clone();
            set_field(&mut second, 5 * bits as usize, bits, m as u64);
            assert!(unpack_poly(&second, 0, m).is_none(), "m = {m}");
        }
        let (m, h) = (KAHE_MODULUS, KAHE_MODULUS / 2);
        let bits = bits_for_signed64(h as u64);
        let mut coeffs: [i64; POLY_N] = std::array::from_fn(|_| rng.gen_range(-h..=h));
        coeffs[5] = -h;
        let mut good = Vec::new();
        pack_poly64(&coeffs, m, &mut good);
        assert!(unpack_poly64(&good, 0, m).is_some());
        let mut largest = good.clone();
        set_field(&mut largest, 5 * bits as usize, bits, (m - 1) as u64);
        assert_eq!(
            unpack_poly64(&largest, 0, m).expect("m - 1 is canonical").0[5],
            h
        );
        let mut second = good;
        set_field(&mut second, 5 * bits as usize, bits, m as u64);
        assert!(unpack_poly64(&second, 0, m).is_none());

        // The public decoders pass the rejection on.
        let comm = Commitment {
            root: HVCPoly::from_coeffs(std::array::from_fn(|i| {
                if i == 0 {
                    -(HVC_MODULUS / 2)
                } else {
                    0
                }
            })),
        };
        let mut bytes = comm.to_bytes();
        assert!(Commitment::from_bytes(&bytes).is_some());
        set_field(
            &mut bytes,
            0,
            bits_for_signed((HVC_MODULUS / 2) as u32),
            HVC_MODULUS as u64,
        );
        assert!(Commitment::from_bytes(&bytes).is_none());
    }

    /// An opening's coefficients lie within its bounds; a field
    /// above `2 · bound` is rejected instead of decoded.
    #[test]
    fn unpack_rejects_opening_values_outside_the_bounds() {
        let mut rng = ChaCha20Rng::from_seed([108u8; 32]);
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, 4, MU_CS, KAPPA_CS);
        let shares = rand_shares(&mut rng, 4, pp.mu_cs);
        let (_, openings) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
        let r_b = FreshOpening::bounds(&pp).r;
        let bytes = openings[0].to_bytes(&pp);
        assert!(FreshOpening::from_bytes(&pp, &bytes).is_ok());
        let r_bits = bits_for_signed(r_b);
        let all_ones = (1u64 << r_bits) - 1;
        assert!(
            all_ones > 2 * r_b as u64,
            "the field should have room above 2 · r_bound"
        );
        let mut bad = bytes;
        set_field(&mut bad, 0, r_bits, all_ones);
        assert_eq!(
            FreshOpening::from_bytes(&pp, &bad).err(),
            Some(OpeningDecodeError::OutOfRange)
        );
    }

    // the same for a sum, whose bounds grow with the number of openings
    #[test]
    fn unpack_rejects_aggregated_values_outside_the_bounds() {
        const CLIENTS: usize = 2;
        let (pp, _, openings) = setup_and_commit(109, MU_CS);
        let sum = HidingMerkleCommitment::sum_openings(&pp, &[&openings[0], &openings[1]]);
        let bytes = sum.to_bytes(&pp);
        assert!(AggregatedOpening::from_bytes(&pp, CLIENTS, &bytes).is_ok());
        let r_b = AggregatedOpening::bounds(&pp, CLIENTS).r;
        let r_bits = bits_for_signed(r_b);
        let all_ones = (1u64 << r_bits) - 1;
        assert!(
            all_ones > 2 * r_b as u64,
            "the field should have room above 2 · r_bound"
        );
        let mut bad = bytes;
        set_field(&mut bad, 0, r_bits, all_ones);
        assert_eq!(
            AggregatedOpening::from_bytes(&pp, CLIENTS, &bad).err(),
            Some(OpeningDecodeError::OutOfRange)
        );
    }

    // a sum is checked within the bounds for its number of openings, not just
    // the aggregate bounds: a valid opening of a sum whose r is too large for
    // two openings fails as a sum of two, and passes as a sum of four
    #[test]
    fn sum_is_checked_within_the_bounds_for_its_openings() {
        const POSITION: usize = 0;
        let mut rng = ChaCha20Rng::from_seed([107u8; 32]);
        let mut pp = HidingMerkleCommitment::setup_with_dims(&mut rng, 4, MU_CS, KAPPA_CS);
        // each opening's r within twice the fresh bound, so their sum's within
        // four times
        let fresh = pp.beta_cs;
        pp.beta_cs = 2 * fresh;
        let (comms, opens): (Vec<Commitment>, Vec<FreshOpening>) = (0..2)
            .map(|_| {
                let shares = rand_shares(&mut rng, 4, MU_CS);
                let (c, mut os) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
                (c, os.swap_remove(POSITION))
            })
            .unzip();
        pp.beta_cs = fresh;
        let comm = HidingMerkleCommitment::sum_commitment_refs(&[&comms[0], &comms[1]]);
        let sum = HidingMerkleCommitment::sum_openings(&pp, &[&opens[0], &opens[1]]);
        assert_eq!(sum.clients, 2);
        assert!(HidingMerkleCommitment::verify(&pp, &comm, POSITION, &sum).is_none());
        let as_four = AggregatedOpening { clients: 4, ..sum };
        assert!(HidingMerkleCommitment::verify(&pp, &comm, POSITION, &as_four).is_some());
    }

    #[test]
    fn pack_round_trip_aggregated_opening() {
        let mut rng = ChaCha20Rng::from_seed([101u8; 32]);
        let n_servers = 4;
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, n_servers, 5, 5);
        let shares_a = rand_shares(&mut rng, n_servers, pp.mu_cs);
        let shares_b = rand_shares(&mut rng, n_servers, pp.mu_cs);
        let (_, opens_a) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares_a);
        let (_, opens_b) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares_b);
        for i in 0..n_servers {
            let agg = HidingMerkleCommitment::sum_openings(&pp, &[&opens_a[i], &opens_b[i]]);
            assert_eq!(agg.clients, 2);
            let bytes = agg.to_bytes(&pp);
            assert_eq!(bytes.len(), AggregatedOpening::wire_len(&pp, 2));
            let unpacked = AggregatedOpening::from_bytes(&pp, 2, &bytes).unwrap();
            assert_eq!(agg.opening.r, unpacked.opening.r);
            assert_eq!(agg.opening.u, unpacked.opening.u);
            assert_eq!(agg.opening.path, unpacked.opening.path);
        }
    }

    /// `sum_openings` needs the label of a sum to be the sum of the labels.
    #[test]
    fn leaf_hash_is_linear() {
        let mut rng = ChaCha20Rng::from_seed([103u8; 32]);
        for xi in [1usize, 2, 5] {
            let lh = LeafHash::init(&mut rng, xi);
            let len = xi * HVC_WIDTH;
            let a: Vec<HVCPoly> = (0..len).map(|_| HVCPoly::rand_poly(&mut rng)).collect();
            let b: Vec<HVCPoly> = (0..len).map(|_| HVCPoly::rand_poly(&mut rng)).collect();
            let summed: Vec<HVCPoly> = a.iter().zip(&b).map(|(x, y)| *x + *y).collect();
            assert_eq!(lh.hash(&summed), lh.hash(&a) + lh.hash(&b), "xi={xi}");
        }
    }

    /// The flat leaf hash must not move the wire size at the deployed μ_cs = 1.
    #[test]
    fn opening_size_unchanged_at_mu_1() {
        for path in 0usize..5 {
            assert_eq!(
                opening_digit_polys(2, path),
                2 * HVC_WIDTH + 2 * HVC_WIDTH * path
            );
        }
    }

    /// ξ = 1 + μ_cs is no longer rounded up to a power of two, so odd widths are
    /// first-class.
    #[test]
    fn commit_verify_sum_across_widths() {
        let mut rng = ChaCha20Rng::from_seed([104u8; 32]);
        for mu_cs in [1usize, 2, 3, 4, 5] {
            let n_servers = 4;
            let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, n_servers, mu_cs, 5);
            assert_eq!(pp.xi(), 1 + mu_cs);
            let shares_a = rand_shares(&mut rng, n_servers, mu_cs);
            let shares_b = rand_shares(&mut rng, n_servers, mu_cs);
            let (comm_a, opens_a) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares_a);
            let (comm_b, opens_b) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares_b);
            for (i, (o, share)) in opens_a.iter().zip(&shares_a).enumerate() {
                assert_eq!(
                    HidingMerkleCommitment::verify_fresh(&pp, &comm_a, i, o).as_ref(),
                    Some(share),
                    "fresh opening failed at μ_cs={mu_cs}"
                );
                assert_eq!(o.0.u.len(), pp.xi() * HVC_WIDTH);
            }
            let comm_sum = HidingMerkleCommitment::sum_commitment_refs(&[&comm_a, &comm_b]);
            for i in 0..n_servers {
                let summed = HidingMerkleCommitment::sum_openings(&pp, &[&opens_a[i], &opens_b[i]]);
                let want: Vec<CsPoly> = (0..mu_cs)
                    .map(|k| shares_a[i][k] + shares_b[i][k])
                    .collect();
                assert_eq!(
                    HidingMerkleCommitment::verify(&pp, &comm_sum, i, &summed),
                    Some(want),
                    "aggregate opening failed at μ_cs={mu_cs}"
                );
            }
        }
    }

    /// `N = 2048` is a multiple of 8, so no region pads and the body is exactly
    /// its bit budget — a tighter pin than a ratio, which moves with the region
    /// mix (digits pack 10/32).
    #[test]
    fn pack_size_reduction() {
        let mut rng = ChaCha20Rng::from_seed([102u8; 32]);
        for mu_cs in [1usize, 5] {
            let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, 4, mu_cs, 5);
            let shares = rand_shares(&mut rng, 4, pp.mu_cs);
            let (_, openings) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
            let o = &openings[0];
            let data_polys = opening_digit_polys(pp.xi(), pp.depth());
            let in_mem_bytes = data_polys * std::mem::size_of::<HVCPoly>()
                + pp.kappa_cs * std::mem::size_of::<CsPoly>();
            let packed_bytes = o.to_bytes(&pp).len();

            let expected = (pp.kappa_cs * POLY_N * bits_for_signed(pp.beta_cs) as usize
                + data_polys * POLY_N * bits_for_signed(chipmunk_code::ZETA) as usize)
                / 8;
            assert_eq!(packed_bytes, expected, "μ_cs={mu_cs}");
            assert!(
                packed_bytes * 2 <= in_mem_bytes,
                "μ_cs={mu_cs}: packed {packed_bytes} not ≤ in_mem {in_mem_bytes} / 2"
            );
        }
    }

    fn setup_and_commit(seed: u8, mu_cs: usize) -> (CsParams, Commitment, Vec<FreshOpening>) {
        const SERVERS: usize = 4;
        let mut rng = ChaCha20Rng::from_seed([seed; 32]);
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, SERVERS, mu_cs, KAPPA_CS);
        let shares = rand_shares(&mut rng, SERVERS, mu_cs);
        let (comm, openings) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
        (pp, comm, openings)
    }

    fn with_extra<T: Clone + Default>(polys: &[T]) -> Box<[T]> {
        let mut v = polys.to_vec();
        v.push(T::default());
        v.into_boxed_slice()
    }

    // the paper's leaf block is `c¹ = a^T r` followed by `c²_k = B[k]·r + s[k]`,
    // so with zero randomness it is zero followed by the shares themselves
    #[test]
    fn leaf_block_with_zero_randomness_is_the_shares() {
        // leaf_block doesn't use the tree, so any number of servers will do
        const DUMMY_SERVERS: usize = 4;
        // more than one committed value, so the loop over them runs more than once
        const TEST_MU_CS: usize = 3;
        let mut rng = ChaCha20Rng::from_seed([110u8; 32]);
        let pp =
            HidingMerkleCommitment::setup_with_dims(&mut rng, DUMMY_SERVERS, TEST_MU_CS, KAPPA_CS);
        let r = vec![CsPoly::default(); pp.kappa_cs];
        let s = rand_share_vec(&mut rng, pp.mu_cs);
        let block = leaf_block(&pp.a_ntt, &pp.b_matrix_ntt, &r, &s);
        assert_eq!(block.len(), 1 + pp.mu_cs);
        assert_eq!(block[0], CsPoly::default());
        assert_eq!(&block[1..], &s[..]);
    }

    // an opening of another shape than the parameters' is a bug of whoever
    // built it, so every check of it panics
    #[test]
    #[should_panic(expected = "the shape of the parameters")]
    fn verifying_an_opening_of_another_shape_panics() {
        const ANY_POSITION: usize = 1;
        let (pp, comm, mut openings) = setup_and_commit(111, MU_CS);
        let o = &mut openings[ANY_POSITION].0;
        o.r = o.r[..o.r.len() - 1].into();
        verify_fresh(&pp, &comm, ANY_POSITION, &openings[ANY_POSITION]);
    }

    #[test]
    #[should_panic(expected = "the shape of the parameters")]
    fn the_norm_check_of_an_opening_of_another_shape_panics() {
        let (pp, _, mut openings) = setup_and_commit(111, MU_CS);
        openings[0].0.u = with_extra(&openings[0].0.u);
        HidingMerkleCommitment::check_fresh_norms(&pp, &openings[0]);
    }

    #[test]
    #[should_panic(expected = "the shape of the parameters")]
    fn verifying_a_sum_of_another_shape_panics() {
        const ANY_POSITION: usize = 2;
        let (pp, comm, openings) = setup_and_commit(111, MU_CS);
        let mut sum = HidingMerkleCommitment::sum_openings(&pp, &[&openings[ANY_POSITION]]);
        sum.opening.path = sum.opening.path[1..].into();
        HidingMerkleCommitment::verify(&pp, &comm, ANY_POSITION, &sum);
    }

    // an opening verifies only at the position it was made for
    #[test]
    fn opening_verifies_only_at_its_position() {
        let (pp, comm, openings) = setup_and_commit(113, MU_CS);
        for (i, o) in openings.iter().enumerate() {
            for position in 0..pp.n_servers {
                assert_eq!(
                    verify_fresh(&pp, &comm, position, o),
                    position == i,
                    "opening {i} should verify at position {position} iff it was made for it"
                );
            }
        }
    }

    // a position the parameters don't have is a bug of the caller
    #[test]
    #[should_panic(expected = "one of the parameters' servers")]
    fn verifying_at_a_position_the_parameters_lack_panics() {
        let (pp, comm, openings) = setup_and_commit(113, MU_CS);
        verify_fresh(&pp, &comm, pp.n_servers, &openings[0]);
    }

    /// A batch of `CLIENTS` honest openings at `BATCH_POSITION` with their
    /// commitments, the same clients' openings at `OTHER_POSITION`, and
    /// `COMBINATIONS` rows of weights for the batch.
    #[allow(clippy::type_complexity)]
    fn batch_setup() -> (
        CsParams,
        Vec<(Commitment, FreshOpening)>,
        Vec<FreshOpening>,
        Vec<Vec<u16>>,
    ) {
        const SERVERS: usize = 4;
        // each client's commitment adds one opening to the batch
        const CLIENTS: usize = 4;
        // random weightings of the batch that the batch check tries
        const COMBINATIONS: usize = 3;
        let mut rng = ChaCha20Rng::from_seed([114u8; 32]);
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, SERVERS, MU_CS, KAPPA_CS);
        let mut rounds = Vec::new();
        let mut elsewhere = Vec::new();
        for _ in 0..CLIENTS {
            let shares = rand_shares(&mut rng, SERVERS, MU_CS);
            let (c, os) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
            elsewhere.push(os[OTHER_POSITION].clone());
            rounds.push((c, os[BATCH_POSITION].clone()));
        }
        let weights = batch_weights(&mut rng, COMBINATIONS, rounds.len());
        (pp, rounds, elsewhere, weights)
    }

    /// The position of [`batch_setup`]'s batch, and the one the other
    /// openings are for.
    const BATCH_POSITION: usize = 3;
    const OTHER_POSITION: usize = 1;

    /// The batch check of [`batch_setup`]'s batch, changed by `change`.
    fn check_changed_batch(
        change: impl FnOnce(&mut Vec<&Commitment>, &mut Vec<&FreshOpening>, &mut Vec<Vec<u16>>),
    ) -> bool {
        let (pp, rounds, _, mut weights) = batch_setup();
        let mut comms: Vec<&Commitment> = rounds.iter().map(|(c, _)| c).collect();
        let mut opens: Vec<&FreshOpening> = rounds.iter().map(|(_, o)| o).collect();
        change(&mut comms, &mut opens, &mut weights);
        gate_and_batch(&pp, BATCH_POSITION, &comms, &opens, &weights)
    }

    // openings that each verify alone, but not all at the batch's position
    #[test]
    fn batch_check_rejects_mixed_positions() {
        const ANY_MEMBER: usize = 2;
        let (pp, rounds, elsewhere, weights) = batch_setup();
        let comms: Vec<&Commitment> = rounds.iter().map(|(c, _)| c).collect();
        let mut opens: Vec<&FreshOpening> = rounds.iter().map(|(_, o)| o).collect();
        assert!(gate_and_batch(
            &pp,
            BATCH_POSITION,
            &comms,
            &opens,
            &weights
        ));
        let other_open = &elsewhere[ANY_MEMBER];
        assert!(verify_fresh(
            &pp,
            comms[ANY_MEMBER],
            OTHER_POSITION,
            other_open
        ));
        opens[ANY_MEMBER] = other_open;
        assert!(!gate_and_batch(
            &pp,
            BATCH_POSITION,
            &comms,
            &opens,
            &weights
        ));
    }

    // the batch check's preconditions are the caller's: breaking one panics
    #[test]
    #[should_panic(expected = "at least one row of weights")]
    fn batch_without_weights_panics() {
        check_changed_batch(|_, _, weights| weights.clear());
    }

    // an empty batch passes, as a check over the empty set of openings
    #[test]
    fn empty_batch_passes() {
        assert!(check_changed_batch(|comms, opens, weights| {
            comms.clear();
            opens.clear();
            weights.iter_mut().for_each(Vec::clear);
        }));
    }

    #[test]
    #[should_panic(expected = "at most the capacity")]
    fn batch_above_the_capacity_panics() {
        let (pp, rounds, _, _) = batch_setup();
        let one_too_many = batch_capacity(&pp) + 1;
        let comms: Vec<&Commitment> = std::iter::repeat_n(&rounds[0].0, one_too_many).collect();
        let opens: Vec<&FreshOpening> = std::iter::repeat_n(&rounds[0].1, one_too_many).collect();
        let weights = vec![vec![0; one_too_many]];
        gate_and_batch(&pp, BATCH_POSITION, &comms, &opens, &weights);
    }

    #[test]
    #[should_panic(expected = "the shape of the parameters")]
    fn batch_of_an_opening_of_another_shape_panics() {
        let (pp, rounds, _, weights) = batch_setup();
        let mut bad = rounds[0].1.clone();
        bad.0.u = with_extra(&bad.0.u);
        let comms: Vec<&Commitment> = rounds.iter().map(|(c, _)| c).collect();
        let mut opens: Vec<&FreshOpening> = rounds.iter().map(|(_, o)| o).collect();
        opens[0] = &bad;
        HidingMerkleCommitment::verify_fresh_batch(&pp, BATCH_POSITION, &comms, &opens, &weights);
    }

    #[test]
    #[should_panic(expected = "one weight per opening")]
    fn short_weight_row_panics() {
        check_changed_batch(|_, _, weights| {
            weights[1].pop();
        });
    }

    #[test]
    #[should_panic(expected = "one weight per opening")]
    fn long_weight_row_panics() {
        check_changed_batch(|_, _, weights| weights[1].push(1));
    }

    #[test]
    #[should_panic(expected = "below the bound")]
    fn weight_out_of_range_panics() {
        check_changed_batch(|_, _, weights| weights[0][0] = BATCH_WEIGHT_BOUND);
    }

    #[test]
    #[should_panic(expected = "one commitment per opening")]
    fn one_commitment_too_few_panics() {
        check_changed_batch(|comms, _, _| {
            comms.pop();
        });
    }

    #[test]
    #[should_panic(expected = "one of the parameters' servers")]
    fn batch_at_a_position_the_parameters_lack_panics() {
        let (pp, rounds, _, weights) = batch_setup();
        let comms: Vec<&Commitment> = rounds.iter().map(|(c, _)| c).collect();
        let opens: Vec<&FreshOpening> = rounds.iter().map(|(_, o)| o).collect();
        gate_and_batch(&pp, pp.n_servers, &comms, &opens, &weights);
    }

    // a batch of exactly `batch_capacity` openings is still checked as a batch
    #[test]
    fn batch_check_accepts_a_full_batch() {
        // the capacity doesn't depend on the tree, so any number of servers
        // and any position will do
        const DUMMY_SERVERS: usize = 4;
        const ANY_POSITION: usize = 0;
        const CAPACITY: usize = 2;
        // random weightings of the batch that the batch check tries
        const COMBINATIONS: usize = 3;
        let mut rng = ChaCha20Rng::from_seed([115u8; 32]);
        let mut pp =
            HidingMerkleCommitment::setup_with_dims(&mut rng, DUMMY_SERVERS, MU_CS, KAPPA_CS);
        let rounds: Vec<(Commitment, FreshOpening)> = (0..CAPACITY)
            .map(|_| {
                let shares = rand_shares(&mut rng, DUMMY_SERVERS, MU_CS);
                let (c, mut os) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
                (c, os.swap_remove(ANY_POSITION))
            })
            .collect();
        // a looser fresh bound still accepts these openings but leaves room
        // for only `CAPACITY` per batch
        pp.beta_cs = i32::MAX as u32 / (CAPACITY as u32 * (BATCH_WEIGHT_BOUND as u32 - 1));
        assert_eq!(batch_capacity(&pp), CAPACITY);
        let comms: Vec<&Commitment> = rounds.iter().map(|(c, _)| c).collect();
        let opens: Vec<&FreshOpening> = rounds.iter().map(|(_, o)| o).collect();
        let weights = batch_weights(&mut rng, COMBINATIONS, rounds.len());
        assert!(gate_and_batch(&pp, ANY_POSITION, &comms, &opens, &weights));
    }

    // packing is exact at the edges of the range, including bounds that are
    // a power of two and runs that do not end on a byte
    #[test]
    fn bit_packing32_round_trips_at_the_bound() {
        for bound in [1u32, 4, chipmunk_code::ZETA, BETA_CS, 1 << 15, R_BOUND] {
            let bits = bits_for_signed(bound);
            let b = bound as i32;
            for len in [3usize, POLY_N] {
                let values: Vec<i32> = (0..len).map(|i| [b, -b, 0, b - 1][i % 4]).collect();
                let mut bytes = Vec::new();
                pack_bits(&mut bytes, &values, bound, bits);
                assert_eq!(
                    bytes.len(),
                    (len * bits as usize).div_ceil(8),
                    "bound {bound}, len {len}"
                );
                let mut back = vec![0i32; len];
                assert_eq!(
                    unpack_bits(&bytes, 0, &mut back, bound, bits),
                    Some(bytes.len()),
                    "bound {bound}, len {len}"
                );
                assert_eq!(back, values, "bound {bound}, len {len}");
            }
        }
    }

    // the same for the 64-bit packing the KAHE ciphertexts use
    #[test]
    fn bit_packing64_round_trips_at_the_bound() {
        for bound in [1u64, 4, 1 << 40, crate::KAHE_MODULUS as u64] {
            let bits = bits_for_signed64(bound);
            let b = bound as i64;
            for len in [3usize, POLY_N] {
                let values: Vec<i64> = (0..len).map(|i| [b, -b, 0, b - 1][i % 4]).collect();
                let mut bytes = Vec::new();
                pack_bits64(&mut bytes, &values, bound, bits);
                assert_eq!(
                    bytes.len(),
                    (len * bits as usize).div_ceil(8),
                    "bound {bound}, len {len}"
                );
                let mut back = vec![0i64; len];
                assert_eq!(
                    unpack_bits64(&bytes, 0, &mut back, bound, bits),
                    Some(bytes.len()),
                    "bound {bound}, len {len}"
                );
                assert_eq!(back, values, "bound {bound}, len {len}");
            }
        }
    }

    // the aggregate bounds grow with the clients and stop at what the
    // parameters allow
    #[test]
    fn aggregated_bounds_scale_with_the_clients() {
        // the bounds don't depend on the tree, so any number of servers will do
        const DUMMY_SERVERS: usize = 4;
        let mut rng = ChaCha20Rng::from_seed([118u8; 32]);
        let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, DUMMY_SERVERS, MU_CS, KAPPA_CS);
        let zeta = chipmunk_code::ZETA;
        assert_eq!(R_BOUND, RHO_MAX * BETA_CS);
        let bounds = |r, digits| Bounds { r, digits };
        assert_eq!(FreshOpening::bounds(&pp), bounds(BETA_CS, zeta));
        let agg = |clients| AggregatedOpening::bounds(&pp, clients);
        assert_eq!(agg(0), bounds(0, 0));
        assert_eq!(agg(1), bounds(BETA_CS, zeta));
        assert_eq!(agg(7), bounds(7 * BETA_CS, 7 * zeta));
        for clients in [RHO_MAX as usize, RHO_MAX as usize + 1, usize::MAX] {
            assert_eq!(
                agg(clients),
                bounds(R_BOUND, beta_agg_hvc()),
                "{clients} clients"
            );
        }
    }

    // a sum over no clients is the zero opening, which packs in one bit per
    // coefficient and parses back to itself
    #[test]
    fn zero_opening_round_trips_over_no_clients() {
        const ANY_POSITION: usize = 2;
        let (pp, _, _) = setup_and_commit(120, MU_CS);
        let zero = HidingMerkleCommitment::sum_openings(&pp, &[]);
        assert_eq!(zero.clients, 0);
        let bytes = zero.to_bytes(&pp);
        assert_eq!(bytes.len(), AggregatedOpening::wire_len(&pp, 0));
        let polys = pp.kappa_cs + opening_digit_polys(pp.xi(), pp.depth());
        assert_eq!(bytes.len(), polys * POLY_N / 8);
        let parsed =
            AggregatedOpening::from_bytes(&pp, 0, &bytes).expect("the zero opening should parse");
        assert_eq!(parsed.opening.r, zero.opening.r);
        assert_eq!(parsed.opening.u, zero.opening.u);
        assert_eq!(parsed.opening.path, zero.opening.path);
        let empty = HidingMerkleCommitment::sum_commitment_refs(&[]);
        assert_eq!(
            HidingMerkleCommitment::verify(&pp, &empty, ANY_POSITION, &parsed),
            Some(vec![CsPoly::default(); pp.mu_cs])
        );
    }

    // the size a caller budgets for a server's entry is the size it packs to
    #[test]
    fn aggregated_size_estimate_matches_the_packed_bytes() {
        // the openings are summed at the position they were taken from
        const POSITION: usize = 0;
        let mut rng = ChaCha20Rng::from_seed([119u8; 32]);
        for (n_servers, mu_cs) in [(4usize, 1usize), (5, 2), (16, 1)] {
            let pp = HidingMerkleCommitment::setup_with_dims(&mut rng, n_servers, mu_cs, KAPPA_CS);
            let clients = 3;
            let openings: Vec<FreshOpening> = (0..clients)
                .map(|_| {
                    let shares = rand_shares(&mut rng, n_servers, mu_cs);
                    let (_, mut os) = HidingMerkleCommitment::commit(&mut rng, &pp, &shares);
                    os.swap_remove(POSITION)
                })
                .collect();
            let refs: Vec<&FreshOpening> = openings.iter().collect();
            let agg = HidingMerkleCommitment::sum_openings(&pp, &refs);
            let wire = agg.to_bytes(&pp).len();
            assert_eq!(
                AggregatedOpening::wire_len(&pp, clients),
                wire,
                "n_servers={n_servers} μ_cs={mu_cs}"
            );
            assert_eq!(
                aggregated_opening_len_for(n_servers, mu_cs, KAPPA_CS, clients),
                wire,
                "n_servers={n_servers} μ_cs={mu_cs}"
            );
        }
    }
}
