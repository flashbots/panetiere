//! Bit-packing of integer vectors and ring elements into bytes, the basis of
//! every wire form: each value in the fewest bits that hold its range, LSB
//! first, with no header.

use std::borrow::Borrow;

use crate::rings::{center_i32, center_i64};
use crate::N as POLY_N;

/// Number of bits to encode signed values in [-bound, bound].
#[inline]
pub(crate) fn bits_for_signed(bound: u32) -> u32 {
    let n = 2u64 * bound as u64 + 1;
    (64 - n.leading_zeros()).max(1)
}

/// Pack signed values in [-bound, bound] into `out` at `bits` bits each
/// (LSB-first within each byte), offset by `bound` to become unsigned.
/// Takes a slice or any iterator, so callers can transform values on the fly.
pub(crate) fn pack_bits<V: Borrow<i32>>(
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
pub(crate) fn unpack_bits(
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

/// Shared body of [`unpack_bits`] and [`add_unpacked_poly64`]: decodes each
/// field `u` of up to 56 bits, checks `u <= 2 * bound` and hands `u` to
/// `apply` with its slot in `values`, which stores it there or adds it in.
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

/// Bytes one polynomial occupies when bit-packed against an odd `modulus` —
/// each of the `N` coefficients as its centered representative in
/// `[-(modulus-1)/2, (modulus-1)/2]`, i.e. in `⌈log₂ modulus⌉` bits.
pub(crate) fn poly_packed_len(modulus: i32) -> usize {
    (POLY_N * bits_for_signed((modulus / 2) as u32) as usize).div_ceil(8)
}

/// [`bits_for_signed`] for bounds up to `u64::MAX`.
#[inline]
pub(crate) const fn bits_for_signed64(bound: u64) -> u32 {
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
pub(crate) const MAX_BITS64: u32 = 56;

/// [`poly_packed_len`] for the 64-bit ring of KAHE.
pub(crate) fn poly_packed_len64(modulus: i64) -> usize {
    coefficients_packed_len64(POLY_N, modulus)
}

/// Length in bytes of `n_coefficients` coefficients of the 64-bit ring of
/// KAHE, packed by [`pack_poly64`].
pub(crate) fn coefficients_packed_len64(n_coefficients: usize, modulus: i64) -> usize {
    (n_coefficients * bits_for_signed64((modulus / 2) as u64) as usize).div_ceil(8)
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

/// [`pack_poly`] for i64 coefficient arrays (KAHE ring).
pub(crate) fn pack_poly64(coeffs: &[i64], modulus: i64, out: &mut Vec<u8>) {
    let bound = (modulus / 2) as u64;
    let centered = coeffs.iter().map(|&x| center_i64(x, modulus));
    pack_bits64(out, centered, bound, bits_for_signed64(bound));
}

/// Read one polynomial packed by [`pack_poly64`] starting at `start`, add its
/// coefficients (centered) into `sum` and return the next byte index, so a
/// sum of packed polynomials never holds them individually. `None` if a field
/// holds a value above `modulus - 1`, as for [`unpack_poly`]; `sum` then
/// already includes this polynomial's decoded values.
// Not inlined: inlined into `Ciphertext::sum_from_bytes`, it compiles to
// more instructions per coefficient.
#[inline(never)]
pub(crate) fn add_unpacked_poly64(
    input: &[u8],
    start: usize,
    modulus: i64,
    sum: &mut [i64; POLY_N],
) -> Option<usize> {
    add_unpacked_partial_poly64(input, start, modulus, sum)
}

/// [`add_unpacked_poly64`] for the first `sum.len()` coefficients of a
/// polynomial, which may be all of them.
// Inlined, so that `add_unpacked_poly64` unpacks with the length known at
// compile time: with a length known only at run time, it is slower.
#[inline(always)]
pub(crate) fn add_unpacked_partial_poly64(
    input: &[u8],
    start: usize,
    modulus: i64,
    sum: &mut [i64],
) -> Option<usize> {
    let bound = (modulus / 2) as u64;
    let offset = bound as i64;
    unpack_fields(
        input,
        start,
        sum,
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

/// Overwrite the `bits`-wide field at bit offset `at` of `bytes` with `u`.
#[cfg(test)]
pub(crate) fn set_field(bytes: &mut [u8], at: usize, bits: u32, u: u64) {
    for k in 0..bits as usize {
        let (byte, bit) = ((at + k) / 8, (at + k) % 8);
        bytes[byte] = (bytes[byte] & !(1 << bit)) | ((((u >> k) & 1) as u8) << bit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cs::{BETA_CS, R_BOUND};
    use crate::rings::{ETA, HVC_MODULUS};
    use crate::KAHE_MODULUS;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    /// [`unpack_bits`] for `i64` values of up to 56 bits, on the decoder
    /// [`add_unpacked_poly64`] uses.
    fn unpack_bits64(
        input: &[u8],
        start_byte: usize,
        values: &mut [i64],
        bound: u64,
        bits: u32,
    ) -> Option<usize> {
        let offset = bound as i64;
        unpack_fields(input, start_byte, values, bound, bits, |v, u| {
            *v = u as i64 - offset
        })
    }

    /// One polynomial packed by [`pack_poly64`], as a sum of one.
    fn decode_one_poly64(
        input: &[u8],
        start: usize,
        modulus: i64,
    ) -> Option<([i64; POLY_N], usize)> {
        let mut coeffs = [0i64; POLY_N];
        let next = add_unpacked_poly64(input, start, modulus, &mut coeffs)?;
        Some((coeffs, next))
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

    /// Adding packed polynomials into a sum gives the sum of their centered
    /// representatives, ends at the last byte, and rejects a non-canonical
    /// field.
    #[test]
    fn add_unpacked_sums_the_packed_polynomials() {
        let mut rng = ChaCha20Rng::from_seed([109u8; 32]);
        let q = KAHE_MODULUS;
        let polys: Vec<[i64; POLY_N]> = (0..3)
            .map(|_| core::array::from_fn(|_| rng.gen_range(-q..=q)))
            .collect();
        let mut bytes = vec![0xA5u8; 3];
        for p in &polys {
            pack_poly64(p, q, &mut bytes);
        }
        let mut want = [0i64; POLY_N];
        for p in &polys {
            for (w, &c) in want.iter_mut().zip(p) {
                *w += center_i64(c, q);
            }
        }
        let (mut got, mut start) = ([0i64; POLY_N], 3);
        for _ in &polys {
            start = add_unpacked_poly64(&bytes, start, q, &mut got).unwrap();
        }
        assert_eq!(got, want);
        assert_eq!(start, bytes.len());

        // A field holding q decodes to (q + 1) / 2 ≡ -(q - 1) / 2 and is rejected.
        let bits = bits_for_signed64((q / 2) as u64);
        set_field(&mut bytes, 3 * 8 + 7 * bits as usize, bits, q as u64);
        assert!(add_unpacked_poly64(&bytes, 3, q, &mut [0; POLY_N]).is_none());
    }

    /// Polynomials are packed as centered representatives: any input
    /// representative in (-m, m) round-trips to an equal residue, in
    /// ⌈log₂ m⌉ bits per coefficient.
    #[test]
    fn poly_packing_is_centered_and_tight() {
        // edge cases of the centering, and inputs outside (-m, m)
        let m = HVC_MODULUS;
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
            let (back, _) = decode_one_poly64(&out, 0, m).unwrap();
            for (&a, &b) in coeffs.iter().zip(&back) {
                assert_eq!(a.rem_euclid(m), b.rem_euclid(m));
                assert!(2 * b.abs() < m);
            }
        }
        let mut rng = ChaCha20Rng::from_seed([9u8; 32]);
        let modulus = HVC_MODULUS;
        let coeffs: [i32; POLY_N] = std::array::from_fn(|_| rng.gen_range(-(modulus - 1)..modulus));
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
        let coeffs: [i64; POLY_N] =
            std::array::from_fn(|_| rng.gen_range(-(KAHE_MODULUS - 1)..KAHE_MODULUS));
        let mut out = Vec::new();
        pack_poly64(&coeffs, KAHE_MODULUS, &mut out);
        let bits = 64 - ((KAHE_MODULUS - 1) as u64).leading_zeros();
        assert_eq!(out.len(), (POLY_N * bits as usize).div_ceil(8));
        assert_eq!(out.len(), poly_packed_len64(KAHE_MODULUS));
        let (back, next) = decode_one_poly64(&out, 0, KAHE_MODULUS).unwrap();
        assert_eq!(next, out.len());
        for (&a, &b) in coeffs.iter().zip(&back) {
            assert_eq!(a.rem_euclid(KAHE_MODULUS), b.rem_euclid(KAHE_MODULUS));
            assert!(2 * b.abs() < KAHE_MODULUS);
        }
    }

    /// A field holding `u + m` instead of `u` decodes to the same residue, so
    /// without a range check a polynomial would have several encodings. The
    /// decoders accept the largest canonical value `m - 1` and reject `m`.
    #[test]
    fn unpack_poly_rejects_non_canonical_encodings() {
        let mut rng = ChaCha20Rng::from_seed([107u8; 32]);
        let m = HVC_MODULUS;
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
        let (m, h) = (KAHE_MODULUS, KAHE_MODULUS / 2);
        let bits = bits_for_signed64(h as u64);
        let mut coeffs: [i64; POLY_N] = std::array::from_fn(|_| rng.gen_range(-h..=h));
        coeffs[5] = -h;
        let mut good = Vec::new();
        pack_poly64(&coeffs, m, &mut good);
        assert!(decode_one_poly64(&good, 0, m).is_some());
        let mut largest = good.clone();
        set_field(&mut largest, 5 * bits as usize, bits, (m - 1) as u64);
        assert_eq!(
            decode_one_poly64(&largest, 0, m)
                .expect("m - 1 is canonical")
                .0[5],
            h
        );
        let mut second = good;
        set_field(&mut second, 5 * bits as usize, bits, m as u64);
        assert!(decode_one_poly64(&second, 0, m).is_none());
    }

    // packing is exact at the edges of the range, including bounds that are
    // a power of two and runs that do not end on a byte
    #[test]
    fn bit_packing32_round_trips_at_the_bound() {
        for bound in [1u32, 4, ETA, BETA_CS, 1 << 15, R_BOUND] {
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
}
