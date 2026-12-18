/-
Copyright (c) 2026 Flashbots. All rights reserved.
Released under the MIT license as described in the file LICENSE at the repository root.
Authors: Leonardo Arias Fonseca
-/
module

public import Panetiere.Shamir

/-!
# Getting the secret back from Shamir shares

The paper's Theorem 6, correctness (Definition 7): enough servers together get the secret back,
by Lagrange interpolation. Proved for any coalition, then shown on the four servers of
`Panetiere.Shamir`.

The paper's threshold `ts` is the cardinality of a coalition that can reconstruct; cslib's
`threshold` is the degree of the polynomial, one less. The paper writes `|T|` for the cardinality
of the coalition `T`, and Lean `servers.card` for the cardinality of the finite set `servers`.
So the paper's `|T| ≥ ts` is `threshold + 1 ≤ servers.card` here.
-/

@[expose] public section

namespace Panetiere.Shamir

open Cslib.Crypto.Protocols.SecretSharing

variable {Scalar Party : Type} [Field Scalar] [Fintype Party]

-- Paper, Theorem 6 (correctness): any threshold + 1 servers together get the secret back.
-- No sampler here: how the coefficients were drawn doesn't matter for correctness
theorem reconstruct_share (params : Shamir.Params Scalar Party)
    (coefficients : Shamir.Randomness params) (secret : Scalar)
    (servers : Finset Party) (enough : params.threshold + 1 ≤ servers.card) :
    Shamir.reconstruct params servers
        (fun server => Shamir.share params coefficients secret server) = secret := by
  unfold Shamir.reconstruct Shamir.share
  -- Lagrange interpolation gets the secret back if the points are distinct
  -- and the degree is below the cardinality of the coalition
  apply Shamir.Polynomial.reconstruct_sharingPolynomial_eq_secret
  -- distinct servers of the coalition sit at distinct points
  · intro firstServer secondServer same_point
    -- two members of the coalition are equal if the servers are
    apply Subtype.ext
    -- distinct servers sit at distinct points
    exact params.point_injective same_point
  -- the degree is below the cardinality of the coalition
  · -- the cardinality of the coalition as a type is its cardinality as a set, servers.card
    rw [Fintype.card_coe]
    -- the degree is below threshold + 1
    apply lt_of_lt_of_le
      (Shamir.Polynomial.degree_sharingPolynomial_tailPolynomial_lt_succ secret _ coefficients)
    -- threshold + 1 ≤ servers.card, moved from ℕ to degrees (WithBot ℕ)
    exact_mod_cast enough

/-! ## Examples: the first client's secret 3, shared among `fourServers` -/

-- the coalition of servers 0 and 1
def firstTwoServers : Finset (Fin 4) := {0, 1}

-- servers 0 and 1 together get back the secret 3;
-- `server` is a member of `firstTwoServers`, so only their shares are used
example :
    Shamir.reconstruct fourServers firstTwoServers
        (fun server => Shamir.share fourServers firstClientCoefficients 3 server) = 3 := by
  -- threshold + 1 servers get the secret back
  apply reconstruct_share
  -- 1 + 1 ≤ 2, Lean checks by computing
  decide

-- server 0 alone is not enough: the threshold is 1, so it takes 2 servers,
-- and reconstruct_share does not apply
example : ¬ fourServers.threshold + 1 ≤ ({0} : Finset (Fin 4)).card := by
  -- ¬ (1 + 1 ≤ 1), Lean checks by computing
  decide

end Panetiere.Shamir

end
