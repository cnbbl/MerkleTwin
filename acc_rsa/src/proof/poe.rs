#![allow(dead_code)]

//! Non-Interactive Proofs of Exponentiation (NI-PoE). See BBF (pages 8 and 42) for details.
use crate::group::Group;
use crate::hash::{hash_to_prime, GeneralHasher};
use crate::util::int;
use rug::Integer;
use std::marker::PhantomData;

use smtree::{error::DecodingError, traits::Serializable};

#[allow(non_snake_case)]
#[derive(Debug, Eq, Hash, Clone)]
/// Struct for NI-PoE.
pub struct Poe<H: Default + GeneralHasher, G: Group> {
    phantom: PhantomData<H>,
    Q: G::Elem,
}

impl<H: Default + GeneralHasher, G: Group> PartialEq for Poe<H, G> {
    fn eq(&self, other: &Self) -> bool {
        self.Q == other.Q
    }
}

impl<H: Default + GeneralHasher, G: Group> Serializable for Poe<H, G>
where
    G::Elem: Serializable,
{
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();

        let mut value_bytes = self.Q.serialize();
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
            phantom: PhantomData,
            Q: value,
        })
    }
}

impl<H: Default + GeneralHasher, G: Group> Poe<H, G> {
    /// Computes a proof that `base ^ exp` was performed to derive `result`.
    pub fn prove(base: &G::Elem, exp: &Integer, result: &G::Elem) -> Self {
        let l = hash_to_prime(&H::default, &(base, exp, result));
        let q = exp / l;
        Self {
            phantom: PhantomData,
            Q: G::exp(&base, &q),
        }
    }

    /// Verifies that `base ^ exp = result` using the given proof to avoid computation.
    pub fn verify(base: &G::Elem, exp: &Integer, result: &G::Elem, proof: &Self) -> bool {
        let l = hash_to_prime(&H::default, &(base, exp, result));
        let r = int(exp % &l);
        // w = Q^l * u^r
        let w = G::op(&G::exp(&proof.Q, &l), &G::exp(&base, &r));
        w == *result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::group::{ElemFrom, Rsa2048, UnknownOrderGroup};
    use crate::hash::blake3::Blake3;
    use crate::util::int;

    #[test]
    fn test_poe_small_exp() {
        // 2^20 = 1048576
        let base = Rsa2048::unknown_order_elem();
        let exp = int(20);
        let result = Rsa2048::elem(1_048_576);
        let proof = Poe::<Blake3, Rsa2048>::prove(&base, &exp, &result);
        let serialized_proof = proof.serialize();
        let deserialized_proof = Poe::deserialize(&serialized_proof);
        assert!(proof == deserialized_proof.unwrap());

        assert!(Poe::verify(&base, &exp, &result, &proof));
        assert!(
            proof
                == Poe::<Blake3, Rsa2048> {
                    phantom: PhantomData,
                    Q: Rsa2048::elem(1)
                }
        );

        // 2^35 = 34359738368
        let exp_2 = int(35);
        let result_2 = Rsa2048::elem(34_359_738_368u64);
        let proof_2 = Poe::<Blake3, Rsa2048>::prove(&base, &exp_2, &result_2);
        let serialized_proof = proof_2.serialize();
        let deserialized_proof = Poe::deserialize(&serialized_proof);
        assert!(proof_2 == deserialized_proof.unwrap());

        assert!(Poe::verify(&base, &exp_2, &result_2, &proof_2));
        assert!(
            proof_2
                == Poe::<Blake3, Rsa2048> {
                    phantom: PhantomData,
                    Q: Rsa2048::elem(1)
                }
        );
    }
}
