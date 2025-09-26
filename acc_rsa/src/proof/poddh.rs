//! Non-Interactive Proofs of Discrete Diffie–Hellman (NI-PoDDH). See BBF (pages 10 and 42) for
//! details.
use crate::group::UnknownOrderGroup;
use crate::hash::{hash_to_prime, GeneralHasher, INTEGER_BYTES};
use rug::{integer::Order, Integer};
use std::cmp::Ordering;
use std::marker::PhantomData;

use smtree::{error::DecodingError, traits::Serializable};

#[allow(non_snake_case)]
#[derive(Eq, Hash, Clone, Debug)]
/// Struct for NI-PoDDH.
pub struct Poddh<H: Default + GeneralHasher, G: UnknownOrderGroup> {
    phantom: PhantomData<H>,
    Q1: G::Elem,
    Q2: G::Elem,
    Q3: G::Elem,
    r1: Integer,
    r2: Integer,
}

impl<H: Default + GeneralHasher, G: UnknownOrderGroup> PartialEq for Poddh<H, G> {
    fn eq(&self, other: &Self) -> bool {
        self.Q1 == other.Q1
            && self.Q2 == other.Q2
            && self.Q3 == other.Q3
            && self.r1 == other.r1
            && self.r2 == other.r2
    }
}

#[allow(non_snake_case)]
impl<H: Default + GeneralHasher, G: UnknownOrderGroup> Serializable for Poddh<H, G>
where
    G::Elem: Serializable,
{
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();

        let mut Q1_bytes = self.Q1.serialize();
        vec.append(&mut Q1_bytes);

        let mut Q2_bytes = self.Q2.serialize();
        vec.append(&mut Q2_bytes);

        let mut Q3_bytes = self.Q3.serialize();
        vec.append(&mut Q3_bytes);

        let mut r1_bytes = vec![0u8; INTEGER_BYTES];
        self.r1.write_digits(&mut r1_bytes, Order::Lsf);
        vec.append(&mut r1_bytes);

        let mut r2_bytes = vec![0u8; INTEGER_BYTES];
        self.r2.write_digits(&mut r2_bytes, Order::Lsf);
        vec.append(&mut r2_bytes);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let Q1 = G::Elem::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = Q1 {
            return Err(e);
        }
        let Q1 = Q1.unwrap();

        let Q2 = G::Elem::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = Q2 {
            return Err(e);
        }
        let Q2 = Q2.unwrap();

        let Q3 = G::Elem::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = Q3 {
            return Err(e);
        }
        let Q3 = Q3.unwrap();

        if (bytes.len() - *begin) < INTEGER_BYTES {
            return Err(DecodingError::BytesNotEnough);
        }
        let r1 = Integer::from_digits(&bytes[*begin..*begin + INTEGER_BYTES], Order::Lsf);
        *begin += INTEGER_BYTES;

        if (bytes.len() - *begin) < INTEGER_BYTES {
            return Err(DecodingError::BytesNotEnough);
        }
        let r2 = Integer::from_digits(&bytes[*begin..*begin + INTEGER_BYTES], Order::Lsf);
        *begin += INTEGER_BYTES;

        Ok(Self {
            phantom: PhantomData,
            Q1,
            Q2,
            Q3,
            r1,
            r2,
        })
    }
}

#[allow(non_snake_case)]
impl<H: Default + GeneralHasher, G: UnknownOrderGroup> Poddh<H, G> {
    /// Computes a proof that you know `x1, x2` s.t. `g ^ x1 = y1, g ^ x2 = y2, y1 ^ x2 = y3`.
    pub fn prove(
        g: &G::Elem,
        x1: &Integer,
        x2: &Integer,
        y1: &G::Elem,
        y2: &G::Elem,
        y3: &G::Elem,
    ) -> Self {
        let l = hash_to_prime(&H::default, &(y1, y2, y3));
        let (q1, r1) = <(Integer, Integer)>::from(x1.div_rem_euc_ref(&l));
        let (q2, r2) = <(Integer, Integer)>::from(x2.div_rem_euc_ref(&l));
        let Q1 = G::exp(g, &q1);
        let Q2 = G::exp(g, &q2);
        let Q3 = G::exp(y1, &q2);
        Self {
            phantom: PhantomData,
            Q1,
            Q2,
            Q3,
            r1,
            r2,
        }
    }

    #[allow(non_snake_case)]
    /// Verifies that the prover knows `x1, x2` s.t. `g ^ x1 = y1, g ^ x2 = y2, y1 ^ x2 = y3`.
    pub fn verify(
        g: &G::Elem,
        y1: &G::Elem,
        y2: &G::Elem,
        y3: &G::Elem,
        Self {
            phantom: _,
            Q1,
            Q2,
            Q3,
            r1,
            r2,
        }: &Self,
    ) -> bool {
        let l = hash_to_prime(&H::default, &(y1, y2, y3));
        r1.cmp0() != Ordering::Less
            && r1.cmp(&l) == Ordering::Less
            && r2.cmp0() != Ordering::Less
            && r2.cmp(&l) == Ordering::Less
            && *y1 == G::op(&G::exp(Q1, &l), &G::exp(g, r1))
            && *y2 == G::op(&G::exp(Q2, &l), &G::exp(g, r2))
            && *y3 == G::op(&G::exp(Q3, &l), &G::exp(y1, r2))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::group::{Group, Rsa2048};
    use crate::hash::blake3::Blake3;
    use crate::util::int;

    #[test]
    fn test_poddh() {
        let g = Rsa2048::unknown_order_elem();
        let x1 = int(20);
        let x2 = int(10);
        let y1 = Rsa2048::exp(&g, &x1);
        let y2 = Rsa2048::exp(&g, &x2);
        let y3 = Rsa2048::exp(&y1, &x2);
        let proof = Poddh::<Blake3, Rsa2048>::prove(&g, &x1, &x2, &y1, &y2, &y3);
        let serialized_proof = proof.serialize();
        let deserialized_proof = Poddh::<Blake3, Rsa2048>::deserialize(&serialized_proof);
        assert!(proof == deserialized_proof.unwrap());
        assert!(Poddh::verify(&g, &y1, &y2, &y3, &proof));

        let x2_2 = int(35);
        let y2_2 = Rsa2048::exp(&g, &x2_2);
        let y3_2 = Rsa2048::exp(&y1, &x2_2);
        let proof_2 = Poddh::<Blake3, Rsa2048>::prove(&g, &x1, &x2_2, &y1, &y2_2, &y3_2);
        let serialized_proof = proof_2.serialize();
        let deserialized_proof = Poddh::<Blake3, Rsa2048>::deserialize(&serialized_proof);
        assert!(proof_2 == deserialized_proof.unwrap());
        assert!(Poddh::verify(&g, &y1, &y2_2, &y3_2, &proof_2));
        // Cannot verify wrong base/exp/result triple with wrong pair.
        assert!(!Poddh::verify(&g, &y1, &y2, &y3, &proof_2));
    }

    #[test]
    fn test_poddh_negative() {
        let g = Rsa2048::unknown_order_elem();
        let x1 = int(-20);
        let x2 = int(-10);
        let y1 = Rsa2048::exp(&g, &x1);
        let y2 = Rsa2048::exp(&g, &x2);
        let y3 = Rsa2048::exp(&y1, &x2);
        let proof = Poddh::<Blake3, Rsa2048>::prove(&g, &x1, &x2, &y1, &y2, &y3);
        let serialized_proof = proof.serialize();
        let deserialized_proof = Poddh::<Blake3, Rsa2048>::deserialize(&serialized_proof);
        assert!(proof == deserialized_proof.unwrap());
        assert!(Poddh::verify(&g, &y1, &y2, &y3, &proof));
    }
}
