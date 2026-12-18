/-
Copyright (c) 2026 Flashbots. All rights reserved.
Released under the MIT license as described in the file LICENSE at the repository root.
Authors: Leonardo Arias Fonseca
-/
module

public import Panetiere.Shamir

/-!
# Two Shamir sharings, added, are one sharing of the sum

The paper's Theorem 6, linearity (Definition 7): two sharings with independent random
coefficients, added share by share, have the same distribution as one sharing of the sum of the
secrets.

First, two clients share their secrets among the four servers of `Panetiere.Shamir`, and the
servers add what they get.
-/

@[expose] public section

namespace Panetiere.Shamir

open Cslib.Crypto.Protocols.SecretSharing

/-! ## Example: two clients, four servers, numbers modulo 7 -/

-- with threshold 1 the sharing polynomial is secret + (coefficient of x) × x, so a server's share
-- is secret + (the server's point) × (coefficient of x); the coefficient of x is at position 0
theorem fourServers_share (coefficients : Shamir.Randomness fourServers) (secret : ZMod 7)
    (server : Fin 4) :
    Shamir.share fourServers coefficients secret server =
      secret + fourServers.point server * coefficients ⟨0, by decide⟩ := by
  -- the tail has degree below the threshold, here 1
  have degree_below_one :
      (Shamir.Polynomial.tailPolynomial fourServers.threshold coefficients).degree < 1 :=
    Shamir.Polynomial.tailPolynomial_degree_lt _ _
  -- the tail's constant term is the coefficient of x we gave
  have coefficient_of_x :
      (Shamir.Polynomial.tailPolynomial fourServers.threshold coefficients).coeff 0 =
        coefficients ⟨0, by decide⟩ :=
    Shamir.Polynomial.tailPolynomial_coeff _ coefficients ⟨0, by decide⟩
  unfold Shamir.share
  -- the sharing polynomial at x is secret + x × (tail at x)
  rw [Shamir.Polynomial.sharingPolynomial_eval]
  -- degree < 1 means degree ≤ 0
  -- a polynomial of degree ≤ 0 is a constant: its constant term
  rw [Polynomial.eq_C_of_degree_le_zero (Nat.WithBot.lt_one_iff_le_zero.mp degree_below_one)]
  -- the tail's constant term is the coefficient of x we gave
  rw [coefficient_of_x]
  -- a constant evaluates to itself
  rw [Polynomial.eval_C]

-- the second client: secret 2, random coefficient of x 4, so the polynomial 2 + 4x
def secondClientCoefficients : Shamir.Randomness fourServers := fun _ => 4

-- server 0 sits at the point 1 and gets 2 + 1 × 4 = 6 from the second client
example : Shamir.share fourServers secondClientCoefficients 2 0 = 6 := by
  -- the share is secret + point × (coefficient of x)
  rw [fourServers_share]
  -- 2 + 1 × 4 = 6 in ZMod 7, Lean checks by computing
  decide

-- server 0 adds the first client's share, 1, and the second client's share, 6:
-- 1 + 6 = 0 modulo 7, which is server 0's share of the secret 3 + 2 = 5
-- with the coefficient of x 5 + 4 = 2, because 5 + 1 × 2 = 0 modulo 7
example :
    Shamir.share fourServers firstClientCoefficients 3 0
        + Shamir.share fourServers secondClientCoefficients 2 0 =
      Shamir.share fourServers (firstClientCoefficients + secondClientCoefficients) (3 + 2) 0 := by
  -- each share is secret + point × (coefficient of x)
  rw [fourServers_share, fourServers_share, fourServers_share]
  -- (3 + 1 × 5) + (2 + 1 × 4) = (3 + 2) + 1 × (5 + 4) in ZMod 7, Lean checks by computing
  decide

/-! ## Random coefficients: the distributions of the shares -/

-- cslib's uniform distribution on a finite type
open Cslib.Probability.PMF (uniformOfFintype)

variable {Scalar Party : Type} [Field Scalar] [Fintype Scalar] [Fintype Party]

-- the paper's Share(m): draw the coefficients uniformly, share the secret,
-- and give every server its share; a distribution on the shares of all servers
noncomputable def shareDistribution (params : Shamir.Params Scalar Party) (secret : Scalar) :
    PMF (Party → Scalar) :=
  (uniformOfFintype (Shamir.Randomness params)).map
    fun coefficients => Shamir.share params coefficients secret

-- the paper's Share(m₀) + Share(m₁) with independent coins: draw the first coefficients,
-- then, independently, the second ones, share each secret with its own coefficients,
-- and give every server the sum of its two shares
noncomputable def addedSharesDistribution (params : Shamir.Params Scalar Party)
    (firstSecret secondSecret : Scalar) : PMF (Party → Scalar) :=
  (uniformOfFintype (Shamir.Randomness params)).bind fun firstCoefficients =>
    (uniformOfFintype (Shamir.Randomness params)).map fun secondCoefficients =>
      Shamir.share params firstCoefficients firstSecret
        + Shamir.share params secondCoefficients secondSecret

-- Paper, Theorem 6 (linearity, Definition 7): two independent sharings, added,
-- have the same distribution as one sharing of the sum of the secrets
theorem share_linear (params : Shamir.Params Scalar Party) (firstSecret secondSecret : Scalar) :
    addedSharesDistribution params firstSecret secondSecret =
      shareDistribution params (firstSecret + secondSecret) := by
  -- adding two sharings gives one sharing of the sum, with the summed coefficients
  have added_is_one_sharing (firstCoefficients secondCoefficients : Shamir.Randomness params) :
      Shamir.share params firstCoefficients firstSecret
          + Shamir.share params secondCoefficients secondSecret =
        Shamir.share params (secondCoefficients + firstCoefficients)
          (firstSecret + secondSecret) := by
    funext server
    -- b + a = a + b
    rw [add_comm secondCoefficients firstCoefficients]
    -- the sharing of a sum is the sum of the sharings
    rw [share_add]
    -- the sum of two functions at a server is the sum of their values there
    rfl
  -- sharing with b + a is shifting b by a, then sharing
  have shift_then_share (firstCoefficients : Shamir.Randomness params) :
      (uniformOfFintype (Shamir.Randomness params)).map
          (fun secondCoefficients => Shamir.share params (secondCoefficients + firstCoefficients)
            (firstSecret + secondSecret)) =
        ((uniformOfFintype (Shamir.Randomness params)).map
            fun secondCoefficients => secondCoefficients + firstCoefficients).map
          fun coefficients => Shamir.share params coefficients (firstSecret + secondSecret) := by
    -- mapping twice is mapping by the composition
    rw [PMF.map_comp]
    -- the composition is the function on the left
    rfl
  -- shifting uniform coefficients by a fixed amount leaves them uniform
  have shifted_is_uniform (shift : Shamir.Randomness params) :
      (uniformOfFintype (Shamir.Randomness params)).map
          (fun coefficients => coefficients + shift) =
        uniformOfFintype (Shamir.Randomness params) :=
    (Shamir.uniformTailSampler params).map_add_eq_self shift
  unfold addedSharesDistribution shareDistribution
  -- adding two sharings gives one sharing of the sum
  simp only [added_is_one_sharing]
  -- sharing with b + a is shifting b by a, then sharing
  simp only [shift_then_share]
  -- shifting uniform coefficients leaves them uniform
  simp only [shifted_is_uniform]
  -- the first coefficients are drawn but no longer used, so drawing them changes nothing
  rw [PMF.bind_const]

/-! ## Example: the secrets 3 and 2, shared among `fourServers` -/

-- the two clients share 3 and 2 with independent uniform coefficients; what the four servers
-- hold after adding has the same distribution as one sharing of 3 + 2 = 5
example : addedSharesDistribution fourServers 3 2 = shareDistribution fourServers 5 := by
  -- two independent sharings, added, are distributed like one sharing of the sum
  rw [share_linear]
  -- 3 + 2 = 5 in ZMod 7, Lean checks by computing
  rfl

end Panetiere.Shamir

end
