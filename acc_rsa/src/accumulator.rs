#![allow(dead_code)]

//! Accumulator library, built on a generic group interface.
use crate::group::UnknownOrderGroup;
use crate::hash::{hash_to_prime, GeneralHasher};
use crate::proof::{Poddh, Poe, Poke2, Poke2AggregateByPokcr};
use crate::util::{divide_and_conquer, int, prime_hash_product, shamir_trick};
use rug::Integer;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

use smtree::{error::DecodingError, traits::Serializable};

#[derive(Debug)]
/// The different types of accumulator errors.
pub enum AccError {
    /// Bad witness.
    BadWitness,

    /// Error when updating a witness.
    BadWitnessUpdate,

    /// Division by zero.
    DivisionByZero,

    /// Inexact division where exact division was expected.
    InexactDivision,

    /// Inputs not coprime when they were expected to be coprime.
    InputsNotCoprime,
}

// See https://doc.rust-lang.org/std/marker/struct.PhantomData.html#ownership-and-the-drop-check
// for recommendations regarding phantom types. Note that we disregard the suggestion to use a
// const reference in the phantom type parameter, which causes issues for the `Send` trait.
#[derive(Debug, Eq)]
/// A cryptographic accumulator. Wraps a single unknown-order group element and phantom data
/// representing the type `T` being hashed-to-prime and accumulated.
pub struct Accumulator<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> {
    pub phantom_h: PhantomData<H>,
    pub phantom_t: PhantomData<T>,
    pub value: G::Elem,
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> Hash for Accumulator<H, G, T> {
    fn hash<D: Hasher>(&self, state: &mut D) {
        self.value.hash(state);
    }
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> Default for Accumulator<H, G, T> {
    fn default() -> Self {
        Self {
            phantom_h: PhantomData,
            phantom_t: PhantomData,
            value: G::unknown_order_elem(),
        }
    }
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> PartialEq for Accumulator<H, G, T> {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

// Manual clone impl required because Rust's type inference is not good. See
// https://github.com/rust-lang/rust/issues/26925.
impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> Clone for Accumulator<H, G, T> {
    fn clone(&self) -> Self {
        Self {
            phantom_h: PhantomData,
            phantom_t: PhantomData,
            value: self.value.clone(),
        }
    }
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> Serializable
    for Accumulator<H, G, T>
where
    G::Elem: Serializable,
{
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();

        let mut value_bytes = self.value.serialize();
        vec.append(&mut value_bytes);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let value = G::Elem::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = value {
            return Err(e);
        }
        let value = value.unwrap();

        Ok(Self {
            phantom_h: PhantomData,
            phantom_t: PhantomData,
            value,
        })
    }
}

#[derive(Debug, Eq, Hash)]
/// A witness to one or more values in an accumulator, represented as an accumulator.
pub struct Witness<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash>(
    pub Accumulator<H, G, T>,
);

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> PartialEq for Witness<H, G, T> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> Clone for Witness<H, G, T> {
    fn clone(&self) -> Self {
        Witness(self.0.clone())
    }
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> Serializable for Witness<H, G, T>
where
    G::Elem: Serializable,
{
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();

        let mut value_bytes = self.0.value.serialize();
        vec.append(&mut value_bytes);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let value = G::Elem::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = value {
            return Err(e);
        }
        let value = value.unwrap();

        Ok(Self(Accumulator::<H, G, T> {
            phantom_h: PhantomData,
            phantom_t: PhantomData,
            value,
        }))
    }
}

#[derive(Clone, Debug, Eq, Hash)]
/// A succinct proof of membership (some element is in some accumulator).
pub struct MembershipProof<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> {
    /// The witness for the element in question.
    pub witness: Witness<H, G, T>,
    pub proof: Poe<H, G>,
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> PartialEq
    for MembershipProof<H, G, T>
{
    fn eq(&self, other: &Self) -> bool {
        self.witness == other.witness && self.proof == other.proof
    }
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> Serializable
    for MembershipProof<H, G, T>
where
    G::Elem: Serializable,
{
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();

        let mut witness_bytes = self.witness.serialize();
        vec.append(&mut witness_bytes);

        let mut proof_bytes = self.proof.serialize();
        vec.append(&mut proof_bytes);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let witness = Witness::<H, G, T>::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = witness {
            return Err(e);
        }
        let witness = witness.unwrap();

        let proof = Poe::<H, G>::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = proof {
            return Err(e);
        }
        let proof = proof.unwrap();

        Ok(Self { witness, proof })
    }
}

#[derive(Clone, Debug, Eq, Hash)]
/// A succinct proof of nonmembership (some element is not in some accumulator).
pub struct NonmembershipProof<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> {
    phantom: PhantomData<*const T>,
    d: G::Elem,
    v: G::Elem,
    gv_inv: G::Elem,
    poke2_proof: Poke2<H, G>,
    poe_proof: Poe<H, G>,
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> PartialEq
    for NonmembershipProof<H, G, T>
{
    fn eq(&self, other: &Self) -> bool {
        self.d == other.d
            && self.v == other.v
            && self.gv_inv == other.gv_inv
            && self.poke2_proof == other.poke2_proof
            && self.poe_proof == other.poe_proof
    }
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> Serializable
    for NonmembershipProof<H, G, T>
where
    G::Elem: Serializable,
{
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();

        let mut d_bytes = self.d.serialize();
        vec.append(&mut d_bytes);

        let mut v_bytes = self.v.serialize();
        vec.append(&mut v_bytes);

        let mut gv_inv_bytes = self.gv_inv.serialize();
        vec.append(&mut gv_inv_bytes);

        let mut poke2_proof_bytes = self.poke2_proof.serialize();
        vec.append(&mut poke2_proof_bytes);

        let mut poe_proof_bytes = self.poe_proof.serialize();
        vec.append(&mut poe_proof_bytes);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let d = G::Elem::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = d {
            return Err(e);
        }
        let d = d.unwrap();

        let v = G::Elem::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = v {
            return Err(e);
        }
        let v = v.unwrap();

        let gv_inv = G::Elem::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = gv_inv {
            return Err(e);
        }
        let gv_inv = gv_inv.unwrap();

        let poke2_proof = Poke2::<H, G>::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = poke2_proof {
            return Err(e);
        }
        let poke2_proof = poke2_proof.unwrap();

        let poe_proof = Poe::<H, G>::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = poe_proof {
            return Err(e);
        }
        let poe_proof = poe_proof.unwrap();

        Ok(Self {
            phantom: PhantomData,
            d,
            v,
            gv_inv,
            poke2_proof,
            poe_proof,
        })
    }
}

#[derive(Clone, Debug, Eq, Hash)]
/// A succinct proof of union.
pub struct UnionProof<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> {
    pub phantom: PhantomData<*const T>,
    pub poddh_proof: Poddh<H, G>,
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> PartialEq for UnionProof<H, G, T> {
    fn eq(&self, other: &Self) -> bool {
        self.poddh_proof == other.poddh_proof
    }
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> Serializable for UnionProof<H, G, T>
where
    G::Elem: Serializable,
{
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();

        let mut poddh_proof_bytes = self.poddh_proof.serialize();
        vec.append(&mut poddh_proof_bytes);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let poddh_proof = Poddh::<H, G>::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = poddh_proof {
            return Err(e);
        }
        let poddh_proof = poddh_proof.unwrap();

        Ok(Self {
            phantom: PhantomData,
            poddh_proof,
        })
    }
}

#[derive(Clone, Debug, Eq, Hash)]
/// A succinct proof of union.
pub struct DisjointnessProof<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> {
    pub phantom: PhantomData<*const T>,
    pub w1: G::Elem,
    pub w2: G::Elem,
    pub poke2_aggregate_by_pokcr_proof: Poke2AggregateByPokcr<H, G>,
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> PartialEq
    for DisjointnessProof<H, G, T>
{
    fn eq(&self, other: &Self) -> bool {
        self.w1 == other.w1
            && self.w2 == other.w2
            && self.poke2_aggregate_by_pokcr_proof == other.poke2_aggregate_by_pokcr_proof
    }
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash> Serializable
    for DisjointnessProof<H, G, T>
where
    G::Elem: Serializable,
{
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();

        let mut w1_bytes = self.w1.serialize();
        vec.append(&mut w1_bytes);

        let mut w2_bytes = self.w2.serialize();
        vec.append(&mut w2_bytes);

        let mut poke2_aggregate_by_pokcr_proof_bytes =
            self.poke2_aggregate_by_pokcr_proof.serialize();
        vec.append(&mut poke2_aggregate_by_pokcr_proof_bytes);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let w1 = G::Elem::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = w1 {
            return Err(e);
        }
        let w1 = w1.unwrap();

        let w2 = G::Elem::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = w2 {
            return Err(e);
        }
        let w2 = w2.unwrap();

        let poke2_aggregate_by_pokcr_proof =
            Poke2AggregateByPokcr::<H, G>::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = poke2_aggregate_by_pokcr_proof {
            return Err(e);
        }
        let poke2_aggregate_by_pokcr_proof = poke2_aggregate_by_pokcr_proof.unwrap();

        Ok(Self {
            phantom: PhantomData,
            w1,
            w2,
            poke2_aggregate_by_pokcr_proof,
        })
    }
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Eq + Hash> Accumulator<H, G, T> {
    /// Returns a new, empty accumulator.
    pub fn empty() -> Self {
        Self {
            phantom_h: PhantomData,
            phantom_t: PhantomData,
            value: G::unknown_order_elem(),
        }
    }

    /// Internal add method that also returns the prime hash product of added elements, enabling an
    /// efficient `add_with_proof`.
    fn add_(&self, elems: &[T]) -> (Self, Integer) {
        let x = prime_hash_product::<H, T>(elems);
        let acc_elem = G::exp(&self.value, &x);
        (
            Self {
                phantom_h: PhantomData,
                phantom_t: PhantomData,
                value: acc_elem,
            },
            x,
        )
    }

    // The conciseness of `accumulator.add()` and low probability of confusion with implementations of
    // the `Add` trait probably justify this...
    #[allow(clippy::should_implement_trait)]
    /// Adds `elems` to the accumulator. This cannot check whether the elements have already been
    /// added, so is up to clients to ensure uniqueness.
    ///
    /// Uses a move instead of a `&self` reference to prevent accidental use of the old accumulator.
    pub fn add(self, elems: &[T]) -> Self {
        self.add_(elems).0
    }

    /// A specialized version of `add` that also returns a batch membership proof for added elements.
    pub fn add_with_proof(self, elems: &[T]) -> (Self, MembershipProof<H, G, T>) {
        let (acc, x) = self.add_(elems);
        let proof = Poe::<H, G>::prove(&self.value, &x, &acc.value);
        (
            acc,
            MembershipProof {
                witness: Witness(self),
                proof,
            },
        )
    }

    /// Internal delete method that also returns the prime hash product of deleted elements, enabling
    /// an efficient `delete_with_proof`.
    ///
    /// Uses a divide-and-conquer approach to running the ShamirTrick, which keeps the average input
    /// smaller: For `[a, b, c, d]` do `S(S(a, b), S(c, d))` instead of `S(S(S(a, b), c), d)`.
    fn delete_(
        self,
        elem_witnesses: &[(T, Witness<H, G, T>)],
    ) -> Result<(Self, Integer), AccError> {
        let prime_witnesses = elem_witnesses
            .iter()
            .map(|(elem, witness)| (hash_to_prime(&H::default, elem), witness.0.value.clone()))
            .collect::<Vec<_>>();

        for (p, witness_elem) in &prime_witnesses {
            if G::exp(&witness_elem, &p) != self.value {
                return Err(AccError::BadWitness);
            }
        }

        let (prime_product, acc_elem) = divide_and_conquer(
            |(p1, v1), (p2, v2)| Ok((int(p1 * p2), shamir_trick::<G>(&v1, &v2, p1, p2).unwrap())),
            (int(1), self.value),
            &prime_witnesses[..],
        )?;

        Ok((
            Self {
                phantom_h: PhantomData,
                phantom_t: PhantomData,
                value: acc_elem.clone(),
            },
            prime_product,
        ))
    }

    /// Removes the elements in `elem_witnesses` from the accumulator.
    ///
    /// # Arguments
    ///
    /// * `elem_witnesses` - Tuples consisting of (element to delete, element's witness).
    ///
    /// Uses a move instead of a `&self` reference to prevent accidental use of the old accumulator.
    pub fn delete(self, elem_witnesses: &[(T, Witness<H, G, T>)]) -> Result<Self, AccError> {
        Ok(self.delete_(elem_witnesses)?.0)
    }

    /// A specialized version of `delete` that also returns a batch membership proof for deleted
    /// elements.
    pub fn delete_with_proof(
        self,
        elem_witnesses: &[(T, Witness<H, G, T>)],
    ) -> Result<(Self, MembershipProof<H, G, T>), AccError> {
        let (acc, prime_product) = self.clone().delete_(elem_witnesses)?;
        let proof = Poe::<H, G>::prove(&acc.value, &prime_product, &self.value);
        Ok((
            acc.clone(),
            MembershipProof {
                witness: Witness(acc),
                proof,
            },
        ))
    }

    /// Computes the batch membership proof for the elements in `elem_witnesses` w.r.t this
    /// accumulator.
    ///
    /// # Arguments
    ///
    /// * `elem_witnesses` - Tuples consisting of (element to prove, element's witness).
    pub fn prove_f(
        &self,
        elem_witnesses: &[(T, Witness<H, G, T>)],
    ) -> Result<MembershipProof<H, G, T>, AccError> {
        let witness_accum = self.clone().delete(elem_witnesses)?;
        let prod = elem_witnesses
            .iter()
            .map(|(t, _)| hash_to_prime(&H::default, t))
            .product();
        let proof = Poe::<H, G>::prove(&witness_accum.value, &prod, &self.value);
        Ok(MembershipProof {
            witness: Witness(witness_accum),
            proof,
        })
    }

    /// Verifies a membership proof against the current accumulator and an element `t` whose
    /// inclusion is being proven.
    pub fn verify_membership(
        &self,
        t: &T,
        MembershipProof { witness, proof }: &MembershipProof<H, G, T>,
    ) -> bool {
        let exp = hash_to_prime(&H::default, t);
        Poe::verify(&witness.0.value, &exp, &self.value, proof)
    }

    /// Batch version of `verify_membership` for multiple `elems`.
    pub fn verify_membership_batch(
        &self,
        elems: &[T],
        MembershipProof { witness, proof }: &MembershipProof<H, G, T>,
    ) -> bool {
        let exp = prime_hash_product::<H, T>(elems);
        Poe::verify(&witness.0.value, &exp, &self.value, proof)
    }

    /// Updates a `witness` for `tracked_elems` w.r.t the current accumulator, adding the elements in
    /// `untracked_additions` to the tracked set and removing the elements in `untracked_deletions`
    /// from the tracked set.
    ///
    /// See Section 4.2 of LLX for implementation details.
    pub fn update_membership_witness(
        &self,
        witness: Witness<H, G, T>,
        tracked_elems: &[T],
        untracked_additions: &[T],
        untracked_deletions: &[T],
    ) -> Result<Witness<H, G, T>, AccError> {
        let x = prime_hash_product::<H, T>(tracked_elems);
        let x_hat = prime_hash_product::<H, T>(untracked_deletions);

        for elem in tracked_elems {
            if untracked_additions.contains(elem) || untracked_deletions.contains(elem) {
                return Err(AccError::BadWitnessUpdate);
            }
        }

        let (gcd, a, b) = <(Integer, Integer, Integer)>::from(x.extended_gcd_ref(&x_hat));
        assert!(gcd == int(1));

        let w = witness.0.add(untracked_additions);
        let w_to_b = G::exp(&w.value, &b);
        let acc_new_to_a = G::exp(&self.value, &a);
        Ok(Witness(Self {
            phantom_h: PhantomData,
            phantom_t: PhantomData,
            value: G::op(&w_to_b, &acc_new_to_a),
        }))
    }

    /// Computes the batch non-membership proof for the elements in `elems` w.r.t this accumulator
    /// and its `acc_set`.
    ///
    /// # Arguments
    ///
    /// * `acc_set` - The set of elements committed to by this accumulator.
    /// * `elems` - The set of elements you want to prove are not in `acc_set`.
    pub fn prove_nonmembership(
        &self,
        acc_set: &[T],
        elems: &[T],
    ) -> Result<NonmembershipProof<H, G, T>, AccError> {
        let x: Integer = elems
            .iter()
            .map(|elem| hash_to_prime(&H::default, elem))
            .product();
        let s = acc_set
            .iter()
            .map(|elem| hash_to_prime(&H::default, elem))
            .product();
        let (gcd, a, b) = <(Integer, Integer, Integer)>::from(x.extended_gcd_ref(&s));

        if gcd != int(1) {
            return Err(AccError::InputsNotCoprime);
        }

        let g = G::unknown_order_elem();
        let d = G::exp(&g, &a);
        let v = G::exp(&self.value, &b);
        let gv_inv = G::op(&g, &G::inv(&v));

        let poke2_proof = Poke2::prove(&self.value, &b, &v);
        let poe_proof = Poe::prove(&d, &x, &gv_inv);
        Ok(NonmembershipProof {
            phantom: PhantomData,
            d,
            v,
            gv_inv,
            poke2_proof,
            poe_proof,
        })
    }

    /// Verifies a non-membership proof against the current accumulator and elements `elems` whose
    /// non-inclusion is being proven.
    pub fn verify_nonmembership(
        &self,
        elems: &[T],
        NonmembershipProof {
            d,
            v,
            gv_inv,
            poke2_proof,
            poe_proof,
            ..
        }: &NonmembershipProof<H, G, T>,
    ) -> bool {
        let x = elems
            .iter()
            .map(|elem| hash_to_prime(&H::default, elem))
            .product();
        Poke2::verify(&self.value, v, poke2_proof) && Poe::verify(d, &x, gv_inv, poe_proof)
    }
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Eq + Hash> From<&[T]>
    for Accumulator<H, G, T>
{
    fn from(ts: &[T]) -> Self {
        Self::empty().add(ts)
    }
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Clone + Hash> Witness<H, G, T> {
    /// Given a witness for `witness_set`, returns a witness for `witness_subset`.
    ///
    /// The `witness_subset` must be a subset of the `witness_set`.
    pub fn compute_subset_witness(
        self,
        witness_set: &[T],
        witness_subset: &[T],
    ) -> Result<Self, AccError>
    where
        T: PartialEq,
    {
        for witness in witness_subset {
            if !witness_set.contains(witness) {
                return Err(AccError::BadWitness);
            }
        }

        let numerator = prime_hash_product::<H, T>(witness_set);
        let denominator = prime_hash_product::<H, T>(witness_subset);
        let (quotient, remainder) = numerator.div_rem(denominator);

        if remainder != int(0) {
            return Err(AccError::InexactDivision);
        }

        Ok(Self(Accumulator {
            phantom_h: PhantomData,
            phantom_t: PhantomData,
            value: G::exp(&self.0.value, &quotient),
        }))
    }

    /// Given a witness for many `elems`, computes a sub-witness for each individual element in
    /// O(N log N) time.
    pub fn compute_individual_witnesses(&self, elems: &[T]) -> Vec<(T, Self)> {
        let hashes = elems
            .iter()
            .map(|elem| hash_to_prime(&H::default, elem))
            .collect::<Vec<_>>();
        elems
            .iter()
            .zip(self.root_factor(&hashes).iter())
            .map(|(x, y)| (x.clone(), y.clone()))
            .collect()
    }

    #[allow(non_snake_case)]
    pub fn root_factor(&self, elems: &[Integer]) -> Vec<Self> {
        if elems.len() == 0 {
            return vec![];
        }
        if elems.len() == 1 {
            return vec![self.clone()];
        }
        let half_n = elems.len() / 2;
        let g_l = elems[..half_n].iter().fold(self.clone(), |sum, x| {
            Self(Accumulator {
                phantom_h: PhantomData,
                phantom_t: PhantomData,
                value: G::exp(&sum.0.value, x),
            })
        });
        let g_r = elems[half_n..].iter().fold(self.clone(), |sum, x| {
            Self(Accumulator {
                phantom_h: PhantomData,
                phantom_t: PhantomData,
                value: G::exp(&sum.0.value, x),
            })
        });
        let mut L = g_r.root_factor(&Vec::from(&elems[..half_n]));
        let mut R = g_l.root_factor(&Vec::from(&elems[half_n..]));
        L.append(&mut R);
        L
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::group::Rsa2048;
    use crate::hash::blake3::Blake3;

    fn new_acc<H: Default + GeneralHasher, G: UnknownOrderGroup, T: Hash + Eq>(
        data: &[T],
    ) -> Accumulator<H, G, T> {
        Accumulator::<H, G, T>::empty().add(data)
    }

    macro_rules! test_all_groups {
    ($test_func:ident, $func_name_rsa:ident, $func_name_class:ident, $($attr:meta)*) => {
      #[test]
      $(
        #[$attr]
      )*
      fn $func_name_rsa() {
        $test_func::<Blake3, Rsa2048>();
      }

      #[test]
      $(
        #[$attr]
      )*
      fn $func_name_class() {
        $test_func::<Blake3, Rsa2048>();
        //$test_func::<Blake3, ClassGroup>();
      }
    };
  }

    test_all_groups!(test_add, test_add_rsa2048, test_add_class,);
    fn test_add<H: Default + GeneralHasher, G: UnknownOrderGroup>()
    where
        G::Elem: Serializable,
    {
        let acc = new_acc::<H, G, &'static str>(&["a", "b"]);
        let serialized_acc = acc.serialize();
        let deserialized_acc = Accumulator::<H, G, &'static str>::deserialize(&serialized_acc);
        assert!(acc == deserialized_acc.unwrap());

        let new_elems = ["c", "d"];
        let (acc_new, proof) = acc.add_with_proof(&new_elems);
        let acc_expected = G::exp(
            &G::unknown_order_elem(),
            &prime_hash_product::<H, &'static str>(&["a", "b", "c", "d"]),
        );
        assert!(acc_new.value == acc_expected);
        assert!(acc_new.verify_membership_batch(&new_elems, &proof));
    }

    test_all_groups!(test_delete, test_delete_rsa2048, test_delete_class,);
    fn test_delete<H: Default + GeneralHasher, G: UnknownOrderGroup>()
    where
        G::Elem: Serializable,
    {
        let acc_0 = new_acc::<H, G, &'static str>(&["a", "b"]);
        let (acc_1, c_proof) = acc_0.clone().add_with_proof(&["c"]);
        let (acc_2, proof) = acc_1
            .clone()
            .delete_with_proof(&[("c", c_proof.witness)])
            .expect("valid delete expected");
        assert!(acc_2 == acc_0);

        let serialized_proof = proof.serialize();
        let deserialized_proof =
            MembershipProof::<H, G, &'static str>::deserialize(&serialized_proof);
        assert!(proof == deserialized_proof.unwrap());
        assert!(acc_1.verify_membership(&"c", &proof));
    }

    test_all_groups!(
        test_delete_empty,
        test_delete_empty_rsa2048,
        test_delete_empty_class,
    );
    fn test_delete_empty<H: Default + GeneralHasher, G: UnknownOrderGroup>() {
        let acc = new_acc::<H, G, &'static str>(&["a", "b"]);
        let (acc_new, proof) = acc
            .clone()
            .delete_with_proof(&[])
            .expect("valid delete expected");
        assert!(acc_new == acc);
        assert!(acc.verify_membership_batch(&[], &proof));
    }

    test_all_groups!(
        test_delete_bad_witness,
        test_delete_bad_witness_rsa2048,
        test_delete_bad_witness_class,
        should_panic(expected = "BadWitness")
    );
    fn test_delete_bad_witness<H: Default + GeneralHasher, G: UnknownOrderGroup>()
    where
        G::Elem: Serializable,
    {
        let acc = Accumulator::<H, G, &'static str>::empty();
        let a_witness = Witness(new_acc::<H, G, &'static str>(&["b", "c"]));
        let serialized_witness = a_witness.serialize();
        let deserialized_witness = Witness::<H, G, &'static str>::deserialize(&serialized_witness);
        assert!(a_witness == deserialized_witness.unwrap());

        let b_witness = Witness(new_acc::<H, G, &'static str>(&["a", "c"]));
        acc.delete(&[("a", a_witness), ("b", b_witness)]).unwrap();
    }

    test_all_groups!(
        test_update_membership_witness,
        test_update_membership_witness_rsa2048,
        test_update_membership_witness_class,
    );
    fn test_update_membership_witness<H: Default + GeneralHasher, G: UnknownOrderGroup>() {
        let acc = new_acc::<H, G, &'static str>(&["a", "b", "c"]);
        let witness = Witness(new_acc::<H, G, &'static str>(&["c", "d"]));
        let witness_new = acc
            .update_membership_witness(witness, &["a"], &["b"], &["d"])
            .unwrap();
        assert!(witness_new.0.add(&["a"]) == acc);
    }

    test_all_groups!(
        test_update_membership_witness_failure,
        test_update_membership_witness_failure_rsa2048,
        test_update_membership_witness_failure_class,
        should_panic(expected = "BadWitnessUpdate")
    );
    fn test_update_membership_witness_failure<H: Default + GeneralHasher, G: UnknownOrderGroup>() {
        let acc = new_acc::<H, G, &'static str>(&["a", "b", "c"]);
        let witness = Witness(new_acc::<H, G, &'static str>(&["c", "d"]));
        acc.update_membership_witness(witness, &["a"], &["b"], &["a"])
            .unwrap();
    }

    test_all_groups!(
        test_prove_nonmembership,
        test_prove_nonmembership_rsa2048,
        test_prove_nonmembership_class,
    );
    fn test_prove_nonmembership<H: Default + GeneralHasher, G: UnknownOrderGroup>()
    where
        G::Elem: Serializable,
    {
        let acc_set = ["a", "b"];
        let acc = new_acc::<H, G, &'static str>(&acc_set);
        let non_members = ["c", "d"];
        let proof = acc
            .prove_nonmembership(&acc_set, &non_members)
            .expect("valid proof expected");
        let serialized_proof = proof.serialize();
        let deserialized_proof =
            NonmembershipProof::<H, G, &'static str>::deserialize(&serialized_proof);
        assert!(proof == deserialized_proof.unwrap());
        assert!(acc.verify_nonmembership(&non_members, &proof));
    }

    test_all_groups!(
        test_compute_sub_witness,
        test_compute_sub_witness_rsa2048,
        test_compute_sub_witness_class,
    );
    fn test_compute_sub_witness<H: Default + GeneralHasher, G: UnknownOrderGroup>() {
        let empty_witness = Witness(Accumulator::<H, G, &'static str>::empty());
        let sub_witness = empty_witness
            .compute_subset_witness(&["a", "b"], &["a"])
            .unwrap();
        let exp_quotient_expected = Witness(new_acc::<H, G, &'static str>(&["b"]));
        assert!(sub_witness == exp_quotient_expected);
    }

    test_all_groups!(
        test_compute_sub_witness_failure,
        test_compute_sub_witness_failure_rsa2048,
        test_compute_sub_witness_failure_class,
        should_panic(expected = "BadWitness")
    );
    fn test_compute_sub_witness_failure<H: Default + GeneralHasher, G: UnknownOrderGroup>() {
        let empty_witness = Witness(Accumulator::<H, G, &'static str>::empty());
        empty_witness
            .compute_subset_witness(&["a", "b"], &["c"])
            .unwrap();
    }

    fn test_compute_individual_witnesses<H: Default + GeneralHasher, G: UnknownOrderGroup>() {
        let acc = new_acc::<H, G, &'static str>(&["a", "b", "c"]);
        let witness_multiple = Witness(new_acc::<H, G, &'static str>(&["a"]));
        let witnesses = witness_multiple.compute_individual_witnesses(&["b", "c"]);
        for (elem, witness) in witnesses {
            assert_eq!(
                acc.value,
                G::exp(&witness.0.value, &hash_to_prime(&H::default, elem))
            );
        }
    }

    #[test]
    fn test_compute_individual_witnesses_rsa2048() {
        // Class version takes too long for a unit test.
        test_compute_individual_witnesses::<Blake3, Rsa2048>();
    }
}
