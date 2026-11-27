//! Chunking of byte strings into `bits`-wide symbols: the bytes are a
//! little-endian bit stream, and symbol `i` is its bits `[i·bits, (i+1)·bits)`.

#[derive(Debug, PartialEq)]
pub(crate) enum ChunkError {
    TooFew { got: usize, need: usize },
    OutOfRange { index: usize, value: u64 },
    NonzeroPadding,
}

pub(crate) fn symbols(n_bytes: usize, bits: usize) -> usize {
    (n_bytes * 8).div_ceil(bits)
}

pub(crate) fn pack(bytes: &[u8], bits: usize, n_symbols: usize) -> Vec<u64> {
    debug_assert!((1..=56).contains(&bits));
    let mask = (1u64 << bits) - 1;
    (0..n_symbols)
        .map(|i| {
            let start = i * bits;
            let at = start / 8;
            let word = match bytes.get(at..at + 8) {
                Some(word) => word.try_into().unwrap(),
                None => {
                    let mut word = [0u8; 8];
                    let tail = bytes.get(at..).unwrap_or(&[]);
                    word[..tail.len()].copy_from_slice(tail);
                    word
                }
            };
            (u64::from_le_bytes(word) >> (start % 8)) & mask
        })
        .collect()
}

pub(crate) fn unpack(chunks: &[u64], bits: usize, n_bytes: usize) -> Result<Vec<u8>, ChunkError> {
    debug_assert!((1..=56).contains(&bits));
    let need = symbols(n_bytes, bits);
    if chunks.len() < need {
        return Err(ChunkError::TooFew {
            got: chunks.len(),
            need,
        });
    }
    let mut out = vec![0u8; (chunks.len() * bits).div_ceil(8) + 8];
    let (mut acc, mut pending, mut pos, mut seen) = (0u64, 0usize, 0usize, 0u64);
    for &s in chunks {
        seen |= s;
        acc |= s << pending;
        pending += bits;
        out[pos..pos + 8].copy_from_slice(&acc.to_le_bytes());
        let done = pending / 8;
        pos += done;
        acc >>= 8 * done;
        pending -= 8 * done;
    }
    if seen >> bits != 0 {
        let (index, &value) = chunks
            .iter()
            .enumerate()
            .find(|(_, &s)| s >> bits != 0)
            .unwrap();
        return Err(ChunkError::OutOfRange { index, value });
    }
    if out[n_bytes..].iter().any(|&b| b != 0) {
        return Err(ChunkError::NonzeroPadding);
    }
    out.truncate(n_bytes);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    const WIDTHS: [usize; 9] = [1, 7, 8, 9, 31, 32, 34, 35, 56];

    #[test]
    fn round_trips_at_every_width_and_length() {
        let mut rng = ChaCha20Rng::from_seed([7u8; 32]);
        for bits in WIDTHS {
            for len in [0usize, 1, 2, 3, 7, 8, 9, 31, 100] {
                let bytes: Vec<u8> = (0..len).map(|_| rng.gen()).collect();
                let chunks = pack(&bytes, bits, symbols(len, bits));
                assert!(chunks.iter().all(|&s| s < 1 << bits));
                assert_eq!(
                    unpack(&chunks, bits, len),
                    Ok(bytes),
                    "bits={bits} len={len}"
                );
            }
        }
    }

    fn bytewise_pack(bytes: &[u8], bits: usize, n_symbols: usize) -> Vec<u64> {
        let mask = (1u64 << bits) - 1;
        (0..n_symbols)
            .map(|i| {
                let start = i * bits;
                let mut window = 0u128;
                for k in 0..(start % 8 + bits).div_ceil(8) {
                    if let Some(&b) = bytes.get(start / 8 + k) {
                        window |= u128::from(b) << (8 * k);
                    }
                }
                (window >> (start % 8)) as u64 & mask
            })
            .collect()
    }

    /// Ignores bits above the width and past `n_bytes`.
    fn bytewise_unpack(chunks: &[u64], bits: usize, n_bytes: usize) -> Vec<u8> {
        let mask = (1u64 << bits) - 1;
        let mut out = vec![0u8; n_bytes];
        for (i, &s) in chunks.iter().enumerate() {
            let start = i * bits;
            let window = u128::from(s & mask) << (start % 8);
            for k in 0..(start % 8 + bits).div_ceil(8) {
                if let Some(b) = out.get_mut(start / 8 + k) {
                    *b |= (window >> (8 * k)) as u8;
                }
            }
        }
        out
    }

    #[test]
    fn matches_the_bytewise_versions() {
        let mut rng = ChaCha20Rng::from_seed([8u8; 32]);
        for bits in WIDTHS {
            for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 100] {
                let bytes: Vec<u8> = (0..len).map(|_| rng.gen()).collect();
                let fits = symbols(len, bits);
                for n in [0, fits.saturating_sub(1), fits, fits + 3] {
                    assert_eq!(
                        pack(&bytes, bits, n),
                        bytewise_pack(&bytes, bits, n),
                        "pack bits={bits} len={len} n={n}"
                    );
                }
                let chunks = pack(&bytes, bits, fits);
                assert_eq!(
                    unpack(&chunks, bits, len),
                    Ok(bytewise_unpack(&chunks, bits, len)),
                    "unpack bits={bits} len={len}"
                );
            }
        }
    }

    #[test]
    fn short_input_reads_as_zero_padded() {
        assert_eq!(pack(&[0xFF], 31, 3), vec![0xFF, 0, 0]);
    }

    #[test]
    fn unpack_rejects_what_pack_cannot_produce() {
        let chunks = pack(&[1, 2, 3, 4, 5], 34, 2);
        assert_eq!(
            unpack(&chunks[..1], 34, 5),
            Err(ChunkError::TooFew { got: 1, need: 2 })
        );
        let mut surplus = chunks.clone();
        surplus.push(0);
        assert_eq!(unpack(&surplus, 34, 5), Ok(vec![1, 2, 3, 4, 5]));
        surplus[2] = 1;
        assert_eq!(unpack(&surplus, 34, 5), Err(ChunkError::NonzeroPadding));
        let mut wide = chunks.clone();
        wide[0] |= 1 << 34;
        assert_eq!(
            unpack(&wide, 34, 5),
            Err(ChunkError::OutOfRange {
                index: 0,
                value: chunks[0] | 1 << 34
            })
        );
        // Bit 40 of the stream, the first after the five bytes.
        let mut padded = chunks;
        padded[1] |= 1 << (40 - 34);
        assert_eq!(unpack(&padded, 34, 5), Err(ChunkError::NonzeroPadding));
    }

    #[test]
    fn unpack_accepts_exactly_what_pack_produces() {
        let mut rng = ChaCha20Rng::from_seed([9u8; 32]);
        let (mut accepted, mut rejected) = (0, 0);
        for _ in 0..2000 {
            let bits = WIDTHS[rng.gen_range(0..WIDTHS.len())];
            let len = rng.gen_range(1..40);
            let bytes: Vec<u8> = (0..len).map(|_| rng.gen()).collect();
            let mut chunks = pack(&bytes, bits, symbols(len, bits));
            for _ in 0..rng.gen_range(0..3) {
                let i = rng.gen_range(0..chunks.len());
                chunks[i] ^= 1 << rng.gen_range(0..64);
            }
            let expected = bytewise_unpack(&chunks, bits, len);
            let produced = pack(&expected, bits, chunks.len()) == chunks;
            match unpack(&chunks, bits, len) {
                Ok(got) => {
                    assert!(produced, "accepted bits={bits} len={len} {chunks:x?}");
                    assert_eq!(got, expected);
                    accepted += 1;
                }
                Err(_) => {
                    assert!(!produced, "rejected bits={bits} len={len} {chunks:x?}");
                    rejected += 1;
                }
            }
        }
        assert!(
            accepted > 500 && rejected > 500,
            "{accepted} accepted, {rejected} rejected"
        );
    }
}
