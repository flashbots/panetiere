/-
Copyright (c) 2026 Flashbots. All rights reserved.
Released under the MIT license as described in the file LICENSE at the repository root.
Authors: Leonardo Arias Fonseca
-/
module

public import Panetiere.Shamir

/-!
# Too few Shamir shares say nothing about the secret

The paper's Theorem 6, perfect privacy (Definition 7): the shares that too few servers see have
the same distribution whatever the secret. Proved for any coalition, then shown on the four
servers of `Panetiere.Shamir`.

As in `Panetiere.Reconstruction`, cslib's `threshold` is one less than the paper's `ts`, and Lean
writes `servers.card` for the cardinality of the finite set `servers`. So the paper's `|T| < ts`
is `servers.card ≤ threshold` here.
-/

@[expose] public section

namespace Panetiere.Shamir

open Cslib.Crypto.Protocols.SecretSharing
-- cslib's uniform distribution on a finite type
open Cslib.Probability.PMF (uniformOfFintype)

variable {Scalar Party : Type} [Field Scalar] [Fintype Party]

-- Paper, Theorem 6 (perfect privacy): with uniformly random coefficients, the shares that
-- threshold servers or fewer see have the same distribution whatever the secret.
-- `viewDistOf` is that distribution: draw the coefficients, share the secret,
-- keep the shares of `servers`
theorem share_private [Fintype Scalar] (params : Shamir.Params Scalar Party)
    (servers : Finset Party) (too_few : servers.card ≤ params.threshold)
    (firstSecret secondSecret : Scalar) :
    viewDistOf (uniformOfFintype (Shamir.Randomness params))
        (Shamir.share params) servers firstSecret =
      viewDistOf (uniformOfFintype (Shamir.Randomness params))
        (Shamir.share params) servers secondSecret := by
  -- with coefficients whose distribution doesn't change when shifted, as uniform ones,
  -- a coalition that is not authorized sees the same distribution for any two secrets
  refine Shamir.view_indist_of_tailSampler params (Shamir.uniformTailSampler params)
    servers ?_ firstSecret secondSecret
  -- not authorized means ¬ (threshold + 1 ≤ servers.card)
  unfold Shamir.authorized
  -- it follows from servers.card ≤ threshold, by arithmetic on ℕ
  omega

/-! ## Example: the secrets 3 and 0, shared among `fourServers` -/

-- server 0 alone learns nothing: with a uniformly random coefficient,
-- its share of the secret 3 has the same distribution as its share of the secret 0
example :
    viewDistOf (uniformOfFintype (Shamir.Randomness fourServers))
        (Shamir.share fourServers) {0} 3 =
      viewDistOf (uniformOfFintype (Shamir.Randomness fourServers))
        (Shamir.share fourServers) {0} 0 := by
  -- threshold servers or fewer see the same distribution for any two secrets
  apply share_private
  -- 1 ≤ 1, Lean checks by computing
  decide

end Panetiere.Shamir

end
