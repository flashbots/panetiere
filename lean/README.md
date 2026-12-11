# Panetière in Lean

The definitions and theorems of the Panetière paper, stated and proved in
[Lean 4](https://lean-lang.org/). It builds on the Lean libraries of the
Ethereum Foundation's Verified zkEVM project instead of redefining what they
already have: [ArkLib](https://github.com/Verified-zkEVM/ArkLib) (for example
its cyclotomic ring `R_q` and Module-SIS), which brings
[CompPoly](https://github.com/Verified-zkEVM/CompPoly),
[VCV-io](https://github.com/Verified-zkEVM/VCVio) and
[Mathlib](https://github.com/leanprover-community/mathlib4) with it.

This directory is a Lake project of its own; Cargo does not see it.

## Build

Install [elan](https://github.com/leanprover/elan), the Lean toolchain
manager. It reads `lean-toolchain` and installs Lean 4.36.0 on first use.
Then, from this directory:

```sh
lake exe cache get    # download the prebuilt Mathlib
lake build
```

`lake-manifest.json` pins every dependency to an exact commit. To move
ArkLib forward, change `rev` in `lakefile.toml` and run `lake update`.
