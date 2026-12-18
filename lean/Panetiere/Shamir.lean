/-
Copyright (c) 2026 Flashbots. All rights reserved.
Released under the MIT license as described in the file LICENSE at the repository root.
Authors: Leonardo Arias Fonseca
-/
module

public import Mathlib
public import Cslib.Crypto.Protocols.SecretSharing.Shamir

/-!
# Shamir secret sharing is linear

The paper's Shamir sharing (§2.4), built on cslib's `Shamir.share`: adding two sharings
gives a sharing of the sum of the secrets, and an example with four servers.

The paper's linearity (Definition 7, which Theorem 6 gives Shamir's scheme) is about
distributions: two independent sharings, added, are distributed like one sharing of the sum.
`share_add` proves only its deterministic core: for fixed random coefficients, the sum of the
two sharings is the sharing of the sum with the summed coefficients.
-/

@[expose] public section

namespace Panetiere.Shamir

open Cslib.Crypto.Protocols.SecretSharing

variable {Scalar Party : Type} [Field Scalar] [Fintype Party]

-- Paper, Definition 7 (linearity) for fixed coefficients: add two sharings,
-- secrets and random coefficients alike, and you get a sharing of the sum of the secrets
theorem share_add (params : Shamir.Params Scalar Party)
    (firstCoefficients secondCoefficients : Shamir.Randomness params)
    (firstSecret secondSecret : Scalar) (party : Party) :
    Shamir.share params (firstCoefficients + secondCoefficients)
        (firstSecret + secondSecret) party =
      Shamir.share params firstCoefficients firstSecret party
        + Shamir.share params secondCoefficients secondSecret party := by
  unfold Shamir.share
  -- the tail polynomial of a + b is the sum of the tail polynomials
  simp only [Shamir.Polynomial.tailPolynomial_add]
  -- the sharing polynomial at x is secret + x × (tail at x)
  simp only [Shamir.Polynomial.sharingPolynomial_eval]
  -- (p + q) at x = p at x + q at x
  simp only [Polynomial.eval_add]
  -- ring arithmetic: s + t + x × (a + b) = (s + x × a) + (t + x × b)
  ring

/-! ## Examples: concrete servers and a client, with numbers modulo 7 -/

-- ZMod 7 is a field only because 7 is prime; this tells Lean so
-- (decide checks Nat.Prime 7 by computing it)
instance : Fact (Nat.Prime 7) := ⟨by decide⟩

-- four servers, numbered 0 to 3, at the points 1, 2, 3 and 4, numbers modulo 7;
-- threshold 1: a polynomial of degree 1, so any 2 servers can reconstruct.
-- cslib writes the sharing polynomial as secret + x × tail(x), and the random coefficients are
-- the tail's: position 0 in the list is the coefficient of x, position 1 of x², and so on.
-- With threshold 1 the list has one position, so the tail is a constant: its constant term,
-- the part without x, which Lean writes `coeff 0`. For the first client below, the tail is 5
-- and the sharing polynomial is 3 + x × 5 = 3 + 5x
def fourServers : Shamir.Params (ZMod 7) (Fin 4) where
  threshold := 1
  -- threshold < cardinality of the servers
  threshold_lt_card := by decide
  point := fun server => (server : ZMod 7) + 1
  point_injective := by
    unfold Function.Injective
    decide
  point_nonzero := by decide

-- the first client: secret 3, random coefficient of x 5, so the polynomial 3 + 5x
def firstClientCoefficients : Shamir.Randomness fourServers := fun _ => 5

-- server 0 sits at the point 1 and gets 3 + 1 × 5 = 8 = 1 modulo 7
example : Shamir.share fourServers firstClientCoefficients 3 0 = 1 := by
  -- the tail has degree below the threshold, here 1
  have degree_below_one :
      (Shamir.Polynomial.tailPolynomial fourServers.threshold firstClientCoefficients).degree < 1 :=
    Shamir.Polynomial.tailPolynomial_degree_lt _ _
  -- the tail's constant term is the coefficient of x we gave
  have coefficient_of_x :
      (Shamir.Polynomial.tailPolynomial fourServers.threshold firstClientCoefficients).coeff 0 =
        5 :=
    Shamir.Polynomial.tailPolynomial_coeff _ firstClientCoefficients ⟨0, by decide⟩
  unfold Shamir.share
  -- the sharing polynomial at x is secret + x × (tail at x)
  rw [Shamir.Polynomial.sharingPolynomial_eval]
  -- degree < 1 means degree ≤ 0
  -- a polynomial of degree ≤ 0 is a constant: its constant term
  rw [Polynomial.eq_C_of_degree_le_zero (Nat.WithBot.lt_one_iff_le_zero.mp degree_below_one)]
  -- the tail's constant term is 5
  rw [coefficient_of_x]
  -- a constant evaluates to itself
  rw [Polynomial.eval_C]
  -- 3 + 1 × 5 = 1 in ZMod 7, Lean checks by computing
  decide

end Panetiere.Shamir

end
