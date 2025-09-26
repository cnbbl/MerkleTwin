//! Non-Interactive Proofs of Knowledge of Exponent (NI-PoKE2). See BBF (pages 10 and 42) for
//! details.
use crate::group::UnknownOrderGroup;
use crate::hash::{hash_to_integer, hash_to_prime, GeneralHasher, INTEGER_BYTES};
use crate::proof::Pokcr;
use rug::{integer::Order, Integer};
use std::cmp::Ordering;
use std::marker::PhantomData;

use smtree::{error::DecodingError, traits::Serializable};

#[allow(non_snake_case)]
#[derive(Eq, Hash, Clone, Debug)]
/// Struct for NI-PoKE2.
pub struct Poke2<H: Default + GeneralHasher, G: UnknownOrderGroup> {
    phantom: PhantomData<H>,
    z: G::Elem,
    Q: G::Elem,
    r: Integer,
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup> PartialEq for Poke2<H, G> {
    fn eq(&self, other: &Self) -> bool {
        self.z == other.z && self.Q == other.Q && self.r == other.r
    }
}

#[allow(non_snake_case)]
impl<H: Default + GeneralHasher, G: UnknownOrderGroup> Serializable for Poke2<H, G>
where
    G::Elem: Serializable,
{
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();

        let mut z_bytes = self.z.serialize();
        vec.append(&mut z_bytes);

        let mut Q_bytes = self.Q.serialize();
        vec.append(&mut Q_bytes);

        let mut r_bytes = vec![0u8; INTEGER_BYTES];
        self.r.write_digits(&mut r_bytes, Order::Lsf);
        vec.append(&mut r_bytes);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let z = G::Elem::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = z {
            return Err(e);
        }
        let z = z.unwrap();

        let Q = G::Elem::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = Q {
            return Err(e);
        }
        let Q = Q.unwrap();

        if (bytes.len() - *begin) < INTEGER_BYTES {
            return Err(DecodingError::BytesNotEnough);
        }
        let r = Integer::from_digits(&bytes[*begin..*begin + INTEGER_BYTES], Order::Lsf);
        *begin += INTEGER_BYTES;

        Ok(Self {
            phantom: PhantomData,
            z,
            Q,
            r,
        })
    }
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup> Poke2<H, G> {
    /// Computes a proof that you know `exp` s.t. `base ^ exp = result`.
    pub fn prove(base: &G::Elem, exp: &Integer, result: &G::Elem) -> Self {
        let g = G::hash_to_high_order_elem::<H, (&G::Elem, &G::Elem)>(&(base, result));
        let z = G::exp(&g, exp);
        let l = hash_to_prime(&H::default, &(base, result, &z));
        let alpha = hash_to_integer(&H::default, &(base, result, &z, &l));
        let (q, r) = <(Integer, Integer)>::from(exp.div_rem_euc_ref(&l));
        #[allow(non_snake_case)]
        let Q = G::exp(&G::op(&base, &G::exp(&g, &alpha)), &q);
        Self {
            phantom: PhantomData,
            z,
            Q,
            r,
        }
    }

    /// Verifies that the prover knows `exp` s.t. `base ^ exp = result`.
    #[allow(non_snake_case)]
    pub fn verify(
        base: &G::Elem,
        result: &G::Elem,
        Self {
            phantom: _,
            z,
            Q,
            r,
        }: &Self,
    ) -> bool {
        let g = G::hash_to_high_order_elem::<H, (&G::Elem, &G::Elem)>(&(base, result));
        let l = hash_to_prime(&H::default, &(base, result, &z));
        let alpha = hash_to_integer(&H::default, &(base, result, &z, &l));
        let lhs = G::op(
            &G::exp(Q, &l),
            &G::exp(&G::op(&base, &G::exp(&g, &alpha)), &r),
        );
        let rhs = G::op(result, &G::exp(&z, &alpha));
        r.cmp0() != Ordering::Less && r.cmp(&l) == Ordering::Less && lhs == rhs
    }
}

#[allow(non_snake_case)]
#[derive(Eq, Hash, Clone, Debug)]
/// Struct for 2 NI-PoKE2 using PoKCR.
pub struct Poke2AggregateByPokcr<H: Default + GeneralHasher, G: UnknownOrderGroup> {
    phantom: PhantomData<H>,
    z1: G::Elem,
    r1: Integer,
    z2: G::Elem,
    r2: Integer,
    Q: G::Elem,
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup> PartialEq for Poke2AggregateByPokcr<H, G> {
    fn eq(&self, other: &Self) -> bool {
        self.z1 == other.z1
            && self.r1 == other.r1
            && self.z2 == other.z2
            && self.r2 == other.r2
            && self.Q == other.Q
    }
}

#[allow(non_snake_case)]
impl<H: Default + GeneralHasher, G: UnknownOrderGroup> Serializable for Poke2AggregateByPokcr<H, G>
where
    G::Elem: Serializable,
{
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();

        let mut z1_bytes = self.z1.serialize();
        vec.append(&mut z1_bytes);

        let mut r1_bytes = vec![0u8; INTEGER_BYTES];
        self.r1.write_digits(&mut r1_bytes, Order::Lsf);
        vec.append(&mut r1_bytes);

        let mut z2_bytes = self.z2.serialize();
        vec.append(&mut z2_bytes);

        let mut r2_bytes = vec![0u8; INTEGER_BYTES];
        self.r2.write_digits(&mut r2_bytes, Order::Lsf);
        vec.append(&mut r2_bytes);

        let mut Q_bytes = self.Q.serialize();
        vec.append(&mut Q_bytes);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let z1 = G::Elem::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = z1 {
            return Err(e);
        }
        let z1 = z1.unwrap();

        if (bytes.len() - *begin) < INTEGER_BYTES {
            return Err(DecodingError::BytesNotEnough);
        }
        let r1 = Integer::from_digits(&bytes[*begin..*begin + INTEGER_BYTES], Order::Lsf);
        *begin += INTEGER_BYTES;

        let z2 = G::Elem::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = z2 {
            return Err(e);
        }
        let z2 = z2.unwrap();

        if (bytes.len() - *begin) < INTEGER_BYTES {
            return Err(DecodingError::BytesNotEnough);
        }
        let r2 = Integer::from_digits(&bytes[*begin..*begin + INTEGER_BYTES], Order::Lsf);
        *begin += INTEGER_BYTES;

        let Q = G::Elem::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = Q {
            return Err(e);
        }
        let Q = Q.unwrap();

        Ok(Self {
            phantom: PhantomData,
            z1,
            r1,
            z2,
            r2,
            Q,
        })
    }
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup> Poke2AggregateByPokcr<H, G> {
    /// Computes a proof that you know `exp1, epx2` s.t. `base1 ^ exp1 = result1 and base2 ^ exp2 = result2`.
    #[allow(non_snake_case)]
    pub fn prove(
        base1: &G::Elem,
        exp1: &Integer,
        result1: &G::Elem,
        base2: &G::Elem,
        exp2: &Integer,
        result2: &G::Elem,
    ) -> Self {
        let g1 = G::hash_to_high_order_elem::<H, (&G::Elem, &G::Elem)>(&(base1, result1));
        let z1 = G::exp(&g1, exp1);
        let l1 = hash_to_prime(&H::default, &(base1, result1, &z1));
        let alpha1 = hash_to_integer(&H::default, &(base1, result1, &z1, &l1));
        let (q1, r1) = <(Integer, Integer)>::from(exp1.div_rem_euc_ref(&l1));

        let g2 = G::hash_to_high_order_elem::<H, (&G::Elem, &G::Elem)>(&(base2, result2));
        let z2 = G::exp(&g2, exp2);
        let l2 = hash_to_prime(&H::default, &(base2, result2, &z2));
        let alpha2 = hash_to_integer(&H::default, &(base2, result2, &z2, &l2));
        let (q2, r2) = <(Integer, Integer)>::from(exp2.div_rem_euc_ref(&l2));

        let Q1 = G::exp(&G::op(&base1, &G::exp(&g1, &alpha1)), &q1);
        let Q2 = G::exp(&G::op(&base2, &G::exp(&g2, &alpha2)), &q2);
        let Q = Pokcr::<G>::prove(&vec![Q1, Q2]).w;
        Self {
            phantom: PhantomData,
            z1,
            r1,
            z2,
            r2,
            Q,
        }
    }

    /// Verifies that the prover knows exp1, epx2` s.t. `base1 ^ exp1 = result1 and base2 ^ exp2 = result2`.
    #[allow(non_snake_case)]
    pub fn verify(
        base1: &G::Elem,
        result1: &G::Elem,
        base2: &G::Elem,
        result2: &G::Elem,
        Self {
            phantom: _,
            z1,
            r1,
            z2,
            r2,
            Q,
        }: &Self,
    ) -> bool {
        let g1 = G::hash_to_high_order_elem::<H, (&G::Elem, &G::Elem)>(&(base1, result1));
        let l1 = hash_to_prime(&H::default, &(base1, result1, &z1));
        let alpha1 = hash_to_integer(&H::default, &(base1, result1, &z1, &l1));
        let rhs1 = G::op(
            &G::op(result1, &G::exp(&z1, &alpha1)),
            &G::exp(&G::op(&base1, &G::exp(&g1, &alpha1)), &r1.as_neg()),
        );

        let g2 = G::hash_to_high_order_elem::<H, (&G::Elem, &G::Elem)>(&(base2, result2));
        let l2 = hash_to_prime(&H::default, &(base2, result2, &z2));
        let alpha2 = hash_to_integer(&H::default, &(base2, result2, &z2, &l2));
        let rhs2 = G::op(
            &G::op(result2, &G::exp(&z2, &alpha2)),
            &G::exp(&G::op(&base2, &G::exp(&g2, &alpha2)), &r2.as_neg()),
        );

        r1.cmp0() != Ordering::Less
            && r1.cmp(&l1) == Ordering::Less
            && r2.cmp0() != Ordering::Less
            && r2.cmp(&l2) == Ordering::Less
            && Pokcr::<G>::verify(&[rhs1, rhs2], &[l1, l2], &Pokcr { w: Q.clone() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::group::{ElemFrom, Group, Rsa2048};
    use crate::hash::blake3::Blake3;
    use crate::util::int;

    #[test]
    fn test_poke2() {
        // 2^20 = 1048576
        let base = Rsa2048::unknown_order_elem();
        let exp = int(20);
        let result = Rsa2048::elem(1_048_576);
        let proof = Poke2::<Blake3, Rsa2048>::prove(&base, &exp, &result);
        let serialized_proof = proof.serialize();
        let deserialized_proof = Poke2::<Blake3, Rsa2048>::deserialize(&serialized_proof);
        assert!(proof == deserialized_proof.unwrap());
        assert!(Poke2::<Blake3, Rsa2048>::verify(&base, &result, &proof));

        // 2^35 = 34359738368
        let exp_2 = int(35);
        let result_2 = Rsa2048::elem(34_359_738_368u64);
        let proof_2 = Poke2::<Blake3, Rsa2048>::prove(&base, &exp_2, &result_2);
        let serialized_proof = proof_2.serialize();
        let deserialized_proof = Poke2::<Blake3, Rsa2048>::deserialize(&serialized_proof);
        assert!(proof_2 == deserialized_proof.unwrap());
        assert!(Poke2::<Blake3, Rsa2048>::verify(&base, &result_2, &proof_2));
        // Cannot verify wrong base/exp/result triple with wrong pair.
        assert!(!Poke2::<Blake3, Rsa2048>::verify(&base, &result_2, &proof));
    }

    #[test]
    fn test_poke2_negative() {
        let base = Rsa2048::elem(2);
        let exp = int(-5);
        let result = Rsa2048::exp(&base, &exp);
        let proof = Poke2::<Blake3, Rsa2048>::prove(&base, &exp, &result);
        let serialized_proof = proof.serialize();
        let deserialized_proof = Poke2::<Blake3, Rsa2048>::deserialize(&serialized_proof);
        assert!(proof == deserialized_proof.unwrap());
        assert!(Poke2::<Blake3, Rsa2048>::verify(&base, &result, &proof));
    }

    #[test]
    fn test_poke2_aggregate_by_pokcr() {
        // 2^20 = 1048576
        let base1 = Rsa2048::unknown_order_elem();
        let exp1 = int(20u8);
        let result1 = Rsa2048::elem(1_048_576u64);

        // 2^35 = 34359738368
        let base2 = Rsa2048::unknown_order_elem();
        let exp2 = int(35u8);
        let result2 = Rsa2048::elem(34_359_738_368u64);

        let proof = Poke2AggregateByPokcr::<Blake3, Rsa2048>::prove(
            &base1, &exp1, &result1, &base2, &exp2, &result2,
        );
        let serialized_proof = proof.serialize();
        let deserialized_proof =
            Poke2AggregateByPokcr::<Blake3, Rsa2048>::deserialize(&serialized_proof);
        assert!(proof == deserialized_proof.unwrap());
        assert!(Poke2AggregateByPokcr::<Blake3, Rsa2048>::verify(
            &base1, &result1, &base2, &result2, &proof
        ));

        // 2^36 = 68719476736
        let base3 = Rsa2048::unknown_order_elem();
        let exp3 = int(36u8);
        let result3 = Rsa2048::elem(68_719_476_736u64);
        let proof2 = Poke2AggregateByPokcr::<Blake3, Rsa2048>::prove(
            &base1, &exp1, &result1, &base3, &exp3, &result3,
        );
        let serialized_proof = proof2.serialize();
        let deserialized_proof =
            Poke2AggregateByPokcr::<Blake3, Rsa2048>::deserialize(&serialized_proof);
        assert!(proof2 == deserialized_proof.unwrap());
        assert!(Poke2AggregateByPokcr::<Blake3, Rsa2048>::verify(
            &base1, &result1, &base3, &result3, &proof2
        ));

        // Cannot verify wrong base/exp/result triple with wrong pair.
        assert!(!Poke2AggregateByPokcr::<Blake3, Rsa2048>::verify(
            &base1, &result1, &base3, &result3, &proof
        ));
    }

    #[test]
    fn test_poke2_aggregate_by_pokcr_negative() {
        let base1 = Rsa2048::elem(2u8);
        let exp1 = int(-5i8);
        let result1 = Rsa2048::exp(&base1, &exp1);
        let base2 = Rsa2048::elem(2u8);
        let exp2 = int(-6i8);
        let result2 = Rsa2048::exp(&base2, &exp2);
        let proof = Poke2AggregateByPokcr::<Blake3, Rsa2048>::prove(
            &base1, &exp1, &result1, &base2, &exp2, &result2,
        );
        let serialized_proof = proof.serialize();
        let deserialized_proof =
            Poke2AggregateByPokcr::<Blake3, Rsa2048>::deserialize(&serialized_proof);
        assert!(proof == deserialized_proof.unwrap());
        assert!(Poke2AggregateByPokcr::<Blake3, Rsa2048>::verify(
            &base1, &result1, &base2, &result2, &proof
        ));
    }
}
