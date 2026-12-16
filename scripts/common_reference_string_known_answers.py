#!/usr/bin/env python3
# Known answers for the derivation of the common reference string (CRS) from a
# seed.
# Written by Claude (Anthropic).
#
# Usage: python3 scripts/common_reference_string_known_answers.py [--out FILE]
#        [--check]
#
# An implementation of the derivation that `src/common_reference_string.rs`,
# `config_seed` in `src/protocol/mod.rs` and the schemes' setups specify,
# independent of the Rust code and using only Python's hashlib. It writes the
# known answers that the tests check to
# `src/common_reference_string_known_answers.rs`: for the seed 0, 1, ..., 31,
# 4 servers, capacity 8 and frames of 64 bytes, with each encoding, the SHA3-256
# digest of every part of the CRS, and those of the leaf commitment's parts with
# mu_cs = 3. A part is hashed polynomial by polynomial in index order, each
# coefficient, that of X^0 first, as 8 little-endian bytes; a key is hashed as
# it is. With --check, it only checks that the file is up to date.

import argparse
import hashlib
import os
import sys

SEED_DOMAIN = b"panetiere/common-reference-string/v1/seed/"
PART_DOMAIN = b"panetiere/common-reference-string/v1/part/"

N = 2048
KAHE_MODULUS = 70_230_058_844_161
CS_MODULUS = 150_413
HVC_MODULUS = 557_057
KAPPA_CS = 5
MU_CS = 1
HVC_WIDTH = 2
KEY_BYTES = 16

ENCODING_CODES = {"Iblt": 0, "NewtonGirard": 1}

# The configurations, with the number of KAHE polynomials μ each one's encoding
# takes. μ follows from the encoding's sizing, not from the derivation, so it
# is an input here; the test checks that `from_seed` arrives at the same μ.
CONFIGS = [
    ("IBLT", "Iblt", 4, 8, 64, 2),
    ("NG", "NewtonGirard", 4, 8, 64, 1),
]


def le32(value):
    return value.to_bytes(4, "little")


def stream(seed, label, index, length):
    """The first `length` bytes of SHAKE256(PART_DOMAIN || label || seed || i),
    with i as 4 little-endian bytes: the stream of Expander::new(seed, label, i)
    in Rust."""
    return hashlib.shake_256(PART_DOMAIN + label + seed + le32(index)).digest(length)


def child_seed(parent, label):
    """The child `label` of `parent`: the first 32 bytes of
    SHAKE256(SEED_DOMAIN || label || parent), as child_seed in Rust."""
    return hashlib.shake_256(SEED_DOMAIN + label + parent).digest(32)


def poly(seed, label, index, m):
    """Polynomial `index` of the part labeled `label`: its N coefficients, each
    read as the next ceil(b/8) bytes little-endian with the low b bits kept, b
    the bit length of m - 1, and rejected if it is at least m."""
    bits = (m - 1).bit_length()
    width = (bits + 7) // 8
    mask = (1 << bits) - 1
    length = 2 * width * N
    data = stream(seed, label, index, length)
    values, position = [], 0
    while len(values) < N:
        if position + width > len(data):
            # SHAKE's output is a prefix of any longer output, so read further.
            length *= 2
            data = stream(seed, label, index, length)
        value = int.from_bytes(data[position : position + width], "little") & mask
        position += width
        if value < m:
            values.append(value)
    return values


def digest_polys(polys):
    hasher = hashlib.sha3_256()
    for polynomial in polys:
        for coefficient in polynomial:
            hasher.update(coefficient.to_bytes(8, "little"))
    return hasher.digest()


def config_seed(seed, n_servers, encoding, capacity, frame_bytes):
    label = b"config"
    for value in (ENCODING_CODES[encoding], n_servers, capacity, frame_bytes):
        label += le32(value)
    return child_seed(seed, label)


def parts(seed, encoding, n_servers, capacity, frame_bytes, mu):
    config = config_seed(seed, n_servers, encoding, capacity, frame_bytes)
    kahe, hiding_vector_commitment, mse = (
        child_seed(config, b"kahe"),
        child_seed(config, b"hiding_vector_commitment"),
        child_seed(config, b"mse"),
    )
    leaf_commitment, chipmunk_vector_commitment = (
        child_seed(hiding_vector_commitment, b"leaf_commitment"),
        child_seed(hiding_vector_commitment, b"chipmunk_vector_commitment"),
    )
    xi = 1 + MU_CS
    result = [
        ("KAHE_A", digest_polys(poly(kahe, b"a", i, KAHE_MODULUS) for i in range(mu))),
        (
            "LEAF_A",
            digest_polys(
                poly(leaf_commitment, b"a", j, CS_MODULUS) for j in range(KAPPA_CS)
            ),
        ),
        (
            "LEAF_B",
            digest_polys(
                poly(leaf_commitment, b"b", i, CS_MODULUS)
                for i in range(MU_CS * KAPPA_CS)
            ),
        ),
        (
            "CHIPMUNK_VECTOR_COMMITMENT_G",
            digest_polys(
                poly(chipmunk_vector_commitment, b"g", i, HVC_MODULUS)
                for i in range(xi * HVC_WIDTH)
            ),
        ),
        (
            "CHIPMUNK_VECTOR_COMMITMENT_H",
            digest_polys(
                poly(chipmunk_vector_commitment, b"h", i, HVC_MODULUS)
                for i in range(2 * HVC_WIDTH)
            ),
        ),
    ]
    if encoding == "Iblt":
        result.append(
            ("KEY", hashlib.sha3_256(stream(mse, b"key", 0, KEY_BYTES)).digest())
        )
    return result


def leaf_parts(hiding_vector_commitment, mu_cs, kappa_cs):
    """The leaf commitment's `a` and `B` for the hiding vector commitment's seed
    `hiding_vector_commitment`, with B's entry (k, j) at index k·κ_cs + j,
    hashed row by row."""
    leaf_commitment = child_seed(hiding_vector_commitment, b"leaf_commitment")
    return [
        (
            "A",
            digest_polys(
                poly(leaf_commitment, b"a", j, CS_MODULUS) for j in range(kappa_cs)
            ),
        ),
        (
            "B",
            digest_polys(
                poly(leaf_commitment, b"b", k * kappa_cs + j, CS_MODULUS)
                for k in range(mu_cs)
                for j in range(kappa_cs)
            ),
        ),
    ]


OUT = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "src",
        "common_reference_string_known_answers.rs",
    )
)


def constants():
    """The known answers as `(name, Rust type, value)`."""
    seed = bytes(range(32))
    result = []
    for name, encoding, n_servers, capacity, frame_bytes, mu in CONFIGS:
        result.append((f"KNOWN_{name}_MU", "usize", str(mu)))
        for part, digest in parts(seed, encoding, n_servers, capacity, frame_bytes, mu):
            result.append((f"KNOWN_{name}_{part}", "&str", f'"{digest.hex()}"'))
    # The leaf commitment with μ_cs = 3, so that B has several rows, for the hiding
    # vector commitment's seed 0, 1, ..., 31.
    for part, digest in leaf_parts(seed, 3, KAPPA_CS):
        result.append((f"KNOWN_LEAF_MU3_{part}", "&str", f'"{digest.hex()}"'))
    return result


def render():
    lines = [
        "// Generated by scripts/common_reference_string_known_answers.py. Do not edit;",
        "// run the script instead.",
        "//",
        "// Known answers for the derivation of the common reference string (CRS) from",
        "// the seed 0, 1, ..., 31: the SHA3-256 digests of the parts of the CRS for 4",
        "// servers, capacity 8 and frames of 64 bytes, with each encoding, and of the",
        "// leaf commitment's parts with mu_cs = 3.",
        "",
    ]
    for name, rust_type, literal in constants():
        line = f"pub(crate) const {name}: {rust_type} = {literal};"
        if len(line) > 100:
            # As rustfmt breaks it.
            line = f"pub(crate) const {name}: {rust_type} =\n    {literal};"
        lines.append(line)
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Generate the known answers for the CRS.")
    ap.add_argument("--out", default=OUT, help="Rust file to write")
    ap.add_argument(
        "--check", action="store_true", help="only check that --out is up to date"
    )
    args = ap.parse_args()
    text = render()
    if args.check:
        with open(args.out) as f:
            if f.read() != text:
                sys.exit(f"{args.out} is out of date; run {os.path.basename(__file__)}")
        print("up to date: " + os.path.normpath(args.out))
    else:
        with open(args.out, "w") as f:
            f.write(text)
        print("wrote " + os.path.normpath(args.out))


if __name__ == "__main__":
    main()
