#![allow(dead_code)]

use crate::traits::AccumulatorForVerilog;

use acc_rsa::{
    group::UnknownOrderGroup,
    hash::{hash_to_prime, GeneralHasher},
    proof::{Poddh, Poe, Poke2AggregateByPokcr},
    util::fast_product,
    Accumulator, DisjointnessProof, MembershipProof, UnionProof, Witness,
};

use rand::Rng;
use rug::Integer;
use smtree::{traits::Serializable, utils::usize_to_bytes};
use std::collections::HashSet;
use std::fmt::Debug;
use std::hash::Hash;
use std::marker::PhantomData;

use std::time::Instant;

#[derive(Clone, Debug, Hash)]
pub struct AccRsa<H: Default + GeneralHasher, G: UnknownOrderGroup> {
    accumulator: Accumulator<H, G, Vec<u8>>,
    product: Integer,
    generator: G::Elem,
}

impl<H: Default + Debug + Clone + GeneralHasher, G: UnknownOrderGroup> AccumulatorForVerilog
    for AccRsa<H, G>
where
    G::Elem: Serializable,
{
    type Element = Vec<u8>;
    type ProverKeys = G::Elem;
    type PublicParam = G::Elem;
    type Accumulator = Accumulator<H, G, Vec<u8>>;
    type Witness = Witness<H, G, Vec<u8>>;
    type MembershipProof = MembershipProof<H, G, Vec<u8>>;
    type UnionProof = UnionProof<H, G, Vec<u8>>;
    type DisjointnessProof = DisjointnessProof<H, G, Vec<u8>>;

    fn generate_random_elements(size: usize) -> Vec<Self::Element> {
        let mut elemset = HashSet::new();
        let mut list = vec![];
        for _ in 0..size {
            let mut elem = rand::thread_rng().gen::<[u8; 32]>();
            while elemset.contains(&elem) {
                elem = rand::thread_rng().gen::<[u8; 32]>();
            }
            list.push(elem.to_vec());
            elemset.insert(elem);
        }
        list
    }

    fn set_up(_: usize) -> (Self::ProverKeys, Self::PublicParam) {
        (G::unknown_order_elem(), G::unknown_order_elem())
    }

    fn element_from_uint(x: u32) -> Self::Element {
        usize_to_bytes(x as usize, 32)
    }

    fn element_from_vec(hash: &Vec<u8>) -> Self::Element {
        hash.clone()
    }

    fn new(pk: &Self::ProverKeys) -> Self {
        Self {
            accumulator: Accumulator::<H, G, Vec<u8>>::default(),
            product: Integer::from(1),
            generator: pk.clone(),
        }
    }

    fn get_digest(&self) -> Self::Accumulator {
        self.accumulator.clone()
    }

    fn commit(pk: &Self::ProverKeys, elems: &[Self::Element]) -> Self {
        let mut accumulator = Accumulator::<H, G, Vec<u8>> {
            phantom_h: PhantomData,
            phantom_t: PhantomData,
            value: pk.clone(),
        };
        let mut product = Integer::from(1);
        if elems.len() > 0 {
            let primes = elems
                .iter()
                .map(|elem| hash_to_prime(&H::default, elem))
                .collect::<Vec<_>>();
            product = fast_product(&primes);

            accumulator = Accumulator::<H, G, Vec<u8>> {
                phantom_h: PhantomData,
                phantom_t: PhantomData,
                value: G::exp(&pk, &product),
            };
        }
        AccRsa {
            accumulator,
            product,
            generator: pk.clone(),
        }
    }

    // fn commit(pk: &Self::ProverKeys, elems: &[Self::Element]) -> (Self, Vec<Self::Witness>) {
    //     let mut accumulator = Accumulator::<H, G, Vec<u8>> {
    //         phantom_h: PhantomData,
    //         phantom_t: PhantomData,
    //         value: pk.clone(),
    //     };
    //     let mut product = Integer::from(1);
    //     let mut witnesses = vec![];

    //     if elems.len() > 0 {
    //         let primes = elems
    //             .iter()
    //             .map(|elem| hash_to_prime(&H::default, elem))
    //             .collect::<Vec<_>>();
    //         let w = Witness::<H, G, Vec<u8>> {
    //             0: Accumulator::<H, G, Vec<u8>> {
    //                 phantom_h: PhantomData,
    //                 phantom_t: PhantomData,
    //                 value: pk.clone(),
    //             },
    //         };
    //         witnesses = w.root_factor(&primes);

    //         accumulator = Accumulator::<H, G, Vec<u8>> {
    //             phantom_h: PhantomData,
    //             phantom_t: PhantomData,
    //             value: G::exp(&witnesses[0].0.value, &primes[0]),
    //         };
    //         product = fast_product(&primes);
    //     }
    //     let acc = AccRsa {
    //         accumulator,
    //         product,
    //         generator: pk.clone(),
    //     };
    //     (acc, witnesses)
    // }

    fn commit_withwitnesses(
        pk: &Self::ProverKeys,
        elems: &[Self::Element],
    ) -> (Self, Vec<Self::Witness>) {
        let mut accumulator = Accumulator::<H, G, Vec<u8>> {
            phantom_h: PhantomData,
            phantom_t: PhantomData,
            value: pk.clone(),
        };
        let mut product = Integer::from(1);
        let mut witnesses = vec![];

        if elems.len() > 0 {
            let primes = elems
                .iter()
                .map(|elem| hash_to_prime(&H::default, elem))
                .collect::<Vec<_>>();
            let w = Witness::<H, G, Vec<u8>> {
                0: Accumulator::<H, G, Vec<u8>> {
                    phantom_h: PhantomData,
                    phantom_t: PhantomData,
                    value: pk.clone(),
                },
            };
            witnesses = w.root_factor(&primes);

            accumulator = Accumulator::<H, G, Vec<u8>> {
                phantom_h: PhantomData,
                phantom_t: PhantomData,
                value: G::exp(&witnesses[0].0.value, &primes[0]),
            };
            product = fast_product(&primes);
        }
        let acc = AccRsa {
            accumulator,
            product,
            generator: pk.clone(),
        };
        (acc, witnesses)
    }

    fn prove_membership(
        &self,
        _pk: &Self::ProverKeys,
        elem: &Self::Element,
        witness: &Self::Witness,
    ) -> Self::MembershipProof {
        let prime = hash_to_prime(&H::default, elem);
        let proof = Poe::<H, G>::prove(&witness.0.value, &prime, &self.accumulator.value);
        MembershipProof::<H, G, Vec<u8>> {
            witness: witness.clone(),
            proof,
        }
    }

    fn verify_membership(
        _: &Self::PublicParam,
        acc: &Self::Accumulator,
        elem: &Self::Element,
        proof: &Self::MembershipProof,
    ) -> bool {
        let prime = hash_to_prime(&H::default, elem);
        Poe::verify(&proof.witness.0.value, &prime, &acc.value, &proof.proof)
    }

    fn union(pk: &Self::ProverKeys, acc1: &Self, acc2: &Self) -> (Self, Self::UnionProof) {
        let acc = AccRsa {
            accumulator: Accumulator::<H, G, Vec<u8>> {
                phantom_h: PhantomData,
                phantom_t: PhantomData,
                value: G::exp(&acc1.accumulator.value, &acc2.product),
            },
            product: Integer::from(&acc1.product * &acc2.product),
            generator: pk.clone(),
        };
        let poddh_proof = Poddh::<H, G>::prove(
            pk,
            &acc1.product,
            &acc2.product,
            &acc1.accumulator.value,
            &acc2.accumulator.value,
            &acc.accumulator.value,
        );
        let proof = UnionProof::<H, G, Vec<u8>> {
            phantom: PhantomData,
            poddh_proof,
        };
        (acc, proof)
    }

    fn verify_union(
        pp: &Self::PublicParam,
        acc1: &Self::Accumulator,
        acc2: &Self::Accumulator,
        acc3: &Self::Accumulator,
        proof: &Self::UnionProof,
    ) -> bool {
        Poddh::verify(
            pp,
            &acc1.value,
            &acc2.value,
            &acc3.value,
            &proof.poddh_proof,
        )
    }

    fn prove_disjointness(
        _pk: &Self::ProverKeys,
        acc1: &Self,
        acc2: &Self,
    ) -> Self::DisjointnessProof {
        let (_, a, b) =
            <(Integer, Integer, Integer)>::from(acc1.product.extended_gcd_ref(&acc2.product));
        let w1 = G::exp(&acc1.accumulator.value, &a);
        let w2 = G::exp(&acc2.accumulator.value, &b);
        let proof = Poke2AggregateByPokcr::<H, G>::prove(
            &acc1.accumulator.value,
            &a,
            &w1,
            &acc2.accumulator.value,
            &b,
            &w2,
        );
        DisjointnessProof::<H, G, Vec<u8>> {
            phantom: PhantomData,
            w1,
            w2,
            poke2_aggregate_by_pokcr_proof: proof,
        }
    }

    fn verify_disjointness(
        pp: &Self::PublicParam,
        acc1: &Self::Accumulator,
        acc2: &Self::Accumulator,
        proof: &Self::DisjointnessProof,
    ) -> bool {
        Poke2AggregateByPokcr::<H, G>::verify(
            &acc1.value,
            &proof.w1,
            &acc2.value,
            &proof.w2,
            &proof.poke2_aggregate_by_pokcr_proof,
        ) && G::op(&proof.w1, &proof.w2) == *pp
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use acc_kzg::MembershipProof;
    use acc_rsa::{group::Rsa2048, hash::blake3::Blake3, proof, util::prime_hash_product};
    use smtree::traits::Serializable;
    fn test_accumulator_for_verilog<
        H: Default + Debug + GeneralHasher + Clone,
        G: UnknownOrderGroup,
    >()
    where
        G::Elem: Serializable,
    {
        // let pk = G::unknown_order_elem();
        // let pp = G::unknown_order_elem();
        // let elems1 = [vec![1], vec![2], vec![3], vec![1]];
        let mut v = 0; // 默认值
        let count = 255; // 要生成多少个 vec![v]  acc大概是2s
        let mut elems1: Vec<Vec<u8>> = Vec::with_capacity(count);

        for _ in 0..count {
            elems1.push(vec![v]);
            v += 1;
        }
        println!("elems1+{:?}", elems1);

        let pk = G::unknown_order_elem();
        let pp = G::unknown_order_elem();
        let start = Instant::now();
        let acc1 = AccRsa::<H, G>::commit(&pk, &elems1);
        // println!("acc1:{:?}", acc1);
        let nanos = start.elapsed().as_nanos();
        println!("执行耗时nanos：{} ns", nanos);
        let (_, witnesses) = AccRsa::<H, G>::commit_withwitnesses(&pk, &elems1);

        let product_expected = prime_hash_product::<H, Vec<u8>>(&elems1);
        let acc_expected = G::exp(&pk, &product_expected);
        assert!(acc1.accumulator.value == acc_expected);
        let serialized_acc = acc1.accumulator.serialize();
        let deserialized_acc =
            <AccRsa<H, G> as AccumulatorForVerilog>::Accumulator::deserialize(&serialized_acc);
        assert!(acc1.accumulator == deserialized_acc.unwrap());
        assert!(acc1.product == product_expected);

        for (i, elem) in elems1.iter().enumerate() {
            let proof = acc1.prove_membership(&pk, elem, &witnesses[i]);
            assert!(AccRsa::<H, G>::verify_membership(
                &pp,
                &acc1.accumulator,
                elem,
                &proof
            ));
            let serialized_proof = proof.serialize();
            let deserialized_proof =
                <AccRsa<H, G> as AccumulatorForVerilog>::MembershipProof::deserialize(
                    &serialized_proof,
                );
            assert!(proof == deserialized_proof.unwrap());
        }

        let mut v2 = 0; // 默认值
        let count2 = 128; // 要生成多少个 vec![v]  acc大概是2s
        let mut elems2: Vec<Vec<u8>> = Vec::with_capacity(count2);

        for _ in 0..count2 {
            elems2.push(vec![v2]);
            v2 += 1;
        }
        println!("elems2+{:?}", elems2);

        let mut v3 = 127; // 默认值
        let count3 = 128; // 要生成多少个 vec![v]  acc大概是2s
        let mut elems3: Vec<Vec<u8>> = Vec::with_capacity(count3);

        for _ in 0..count3 {
            elems3.push(vec![v3]);
            v3 += 1;
            // println!("v3+{:?}", v3);
        }
        println!("elems3+{:?}", elems3);

        // let elems2 = [vec![1], vec![2], vec![3], vec![4]];
        let (acc2, _) = AccRsa::<H, G>::commit_withwitnesses(&pk, &elems2);
        let (acc3, _) = AccRsa::<H, G>::commit_withwitnesses(&pk, &elems3);
        // println!("acc2:{:?}", acc2);
        let start = Instant::now();
        let (acc, proof) = AccRsa::<H, G>::union(&pk, &acc2, &acc3);
        let nanos = start.elapsed().as_nanos();
        println!("执行耗时nanos2：{} ns", nanos);
        assert!(AccRsa::<H, G>::verify_union(
            &pp,
            &acc2.accumulator,
            &acc3.accumulator,
            &acc.accumulator,
            &proof
        ));
        let serialized_proof = proof.serialize();
        let deserialized_proof =
            <AccRsa<H, G> as AccumulatorForVerilog>::UnionProof::deserialize(&serialized_proof);
        assert!(proof == deserialized_proof.unwrap());

        /*
        // 测试0的acc, product: 115310955324991813899942764433136681601322590530727631333687732757934345541071
        let elemszero = [vec![0]];
        let acczero = AccRsa::<H, G>::commit(&pk, &elemszero);
        let start = Instant::now();
        let (acczero, _) = AccRsa::<H, G>::commit_withwitnesses(&pk, &elemszero);
        let nanos = start.elapsed().as_nanos();
        println!("执行耗时：{} ns", nanos);
        // println!("acczero+{:?}", acczero);
        let product_expected_zero = prime_hash_product::<H, Vec<u8>>(&elemszero);
        let acc_expected_zero = G::exp(&pk, &product_expected_zero);
        assert!(acczero.accumulator.value == acc_expected_zero);
        let serialized_acc_zero = acczero.accumulator.serialize();
        let deserialized_acc_zero =
            <AccRsa<H, G> as AccumulatorForVerilog>::Accumulator::deserialize(&serialized_acc_zero);
        assert!(acczero.accumulator == deserialized_acc_zero.unwrap());
        assert!(acczero.product == product_expected_zero);
        */
    }

    #[test]
    fn test_acc_rsa() {
        test_accumulator_for_verilog::<Blake3, Rsa2048>();
    }
}
