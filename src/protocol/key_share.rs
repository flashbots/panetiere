//! The KAHE key through Shamir sharing. A client shares its key over the
//! commitment's ring `R_p`, one share per server, and the recipient recovers
//! the sum of the clients' keys from the summed shares of `t` servers and
//! takes it back to KAHE's ring `R_q`.
//!
//! Both rings are `Z[X]/(X^N + 1)`, so a polynomial whose coefficients are at
//! most `(p − 1)/2` in absolute value is the same in both, each coefficient
//! taken as its centered representative. A key's coefficients are at most
//! [`dgauss::MAX_ABS`] in absolute value, so those of a sum of at most
//! [`RHO_MAX`] keys are at most `RHO_MAX · MAX_ABS`, which stays within
//! `(p − 1)/2`.

use rand::Rng;

use super::ProtocolParams;
use crate::dgauss;
use crate::kahe::{KaheAggKey, KaheKey};
use crate::rings::RHO_MAX;
use crate::sss::ShamirSharing;
use crate::{CsPoly, KahePoly, CS_MODULUS_OVER_TWO, N};

const _: () = assert!(RHO_MAX as i64 * dgauss::MAX_ABS <= CS_MODULUS_OVER_TWO as i64);

/// `key` in Shamir shares over `R_p`, server `i`'s at index `i`. The
/// protocol assumes that clients share honestly: the commitment to the shares
/// doesn't prove that they lie on a polynomial of degree below `t`.
pub(crate) fn share_key<R: Rng>(rng: &mut R, pp: &ProtocolParams, key: &KaheKey) -> Vec<CsPoly> {
    ShamirSharing::share(rng, &pp.shamir, &kahe_to_cs(key.inner()))
}

/// The sum of the clients' keys, from the sums of their shares at `t` servers
/// or more, each with its server's index.
///
/// # Panics
///
/// If there are fewer than `t` shares, or two of them have the same index.
pub(crate) fn recover_key(pp: &ProtocolParams, shares: &[(usize, CsPoly)]) -> KaheAggKey {
    let sum = ShamirSharing::recover(&pp.shamir, shares)
        .expect("there should be t shares, from distinct servers");
    KaheAggKey::from_component(cs_to_kahe(&sum))
}

/// `a` in `R_p`: each coefficient's centered representative mod `q`, read
/// mod `p`. Lossless if the coefficients are at most `(p − 1)/2` in absolute
/// value.
fn kahe_to_cs(a: &KahePoly) -> CsPoly {
    let mut a = *a;
    a.center();
    debug_assert!(
        a.coeffs()
            .iter()
            .all(|&c| c.abs() <= CS_MODULUS_OVER_TWO as i64),
        "the coefficients should be at most (p − 1)/2 in absolute value"
    );
    CsPoly::from_coeffs(core::array::from_fn(|i| a.coeffs()[i] as i32))
}

/// `a` in `R_q`: each coefficient's centered representative mod `p`, read
/// mod `q`.
fn cs_to_kahe(a: &CsPoly) -> KahePoly {
    let mut a = *a;
    a.center();
    let coeffs: [i64; N] = core::array::from_fn(|i| a.coeffs()[i] as i64);
    KahePoly::from_signed_coeffs(&coeffs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kahe::{Kahe, KaheScheme};
    use crate::protocol::setup_one_poly;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    /// Every centered representative up to `(p − 1)/2`, the bound included,
    /// comes through both conversions unchanged.
    #[test]
    fn conversions_round_trip_at_the_bound() {
        let bound = CS_MODULUS_OVER_TWO;
        let mut rng = ChaCha20Rng::from_seed([41u8; 32]);
        for i in 0..50 {
            let mut coeffs: [i32; N] = core::array::from_fn(|_| rng.gen_range(-bound..=bound));
            if i == 0 {
                (coeffs[0], coeffs[1]) = (bound, -bound);
            }
            let cs = CsPoly::from_coeffs(coeffs);
            let kahe = cs_to_kahe(&cs);
            assert!(cs
                .coeffs()
                .iter()
                .zip(kahe.coeffs())
                .all(|(&a, &b)| a as i64 == b));
            assert_eq!(kahe_to_cs(&kahe).coeffs(), cs.coeffs());
        }
    }

    /// The summed shares of any `t` servers give the sum of the keys.
    #[test]
    fn any_t_servers_recover_the_sum_of_the_keys() {
        const SERVERS: usize = 5;
        let mut rng = ChaCha20Rng::from_seed([23u8; 32]);
        let pp = setup_one_poly(&mut rng, SERVERS);
        let t = pp.shamir.t;
        let keys: Vec<KaheKey> = (0..3).map(|_| Kahe::gen(&mut rng, &pp.kahe)).collect();
        let summed: Vec<CsPoly> = keys
            .iter()
            .map(|key| share_key(&mut rng, &pp, key))
            .reduce(|sum, shares| sum.iter().zip(shares).map(|(a, b)| *a + b).collect())
            .unwrap();
        assert_eq!(summed.len(), SERVERS);
        let expected = Kahe::agg_key(&keys);
        for servers in [vec![0, 1, 2], vec![2, 3, 4], vec![4, 0, 3]] {
            assert_eq!(servers.len(), t);
            let shares: Vec<(usize, CsPoly)> = servers.iter().map(|&i| (i, summed[i])).collect();
            let key = recover_key(&pp, &shares);
            assert_eq!(key.inner(), expected.inner(), "servers {servers:?}");
        }
    }
}
