#![allow(dead_code)]

use crate::traits::AccumulatorForVerilog;
use acc_kzg::{Accumulator, MonitorKey, ProverKey, UnionOrDisjointProof, Witness};
use ark_ec::pairing::Pairing;
use ark_ff::One;
use ark_poly::{univariate::DensePolynomial, DenseUVPolynomial};
use ark_r1cs_std::poly;
use ark_std::test_rng;
use hashbrown::HashSet;
use num_bigint::BigUint;
use rand::Rng;
use std::hash::Hash;

#[derive(Clone)]
pub struct AccKzg<G: Pairing> {
    poly: DensePolynomial<G::ScalarField>,
    cm: Accumulator<G>,
}

impl<G: Pairing + Hash> AccumulatorForVerilog for AccKzg<G> {
    type Element = G::ScalarField;
    type ProverKeys = ProverKey<G>;
    type PublicParam = MonitorKey<G>;
    type Accumulator = Accumulator<G>;
    type Witness = Witness<G>;

    type MembershipProof = Witness<G>;
    type UnionProof = UnionOrDisjointProof<G>;
    type DisjointnessProof = UnionOrDisjointProof<G>;

    fn generate_random_elements(size: usize) -> Vec<Self::Element> {
        let mut elemset = HashSet::new();
        let mut list = vec![];
        for _ in 0..size {
            let mut elem = rand::thread_rng().gen::<u32>();
            while elemset.contains(&elem) {
                elem = rand::thread_rng().gen::<u32>();
            }
            list.push(G::ScalarField::from(elem));
            elemset.insert(elem);
        }
        list
    }

    fn set_up(n: usize) -> (Self::ProverKeys, Self::PublicParam) {
        let rng = &mut test_rng();
        acc_kzg::setup(n, rng)
    }

    fn element_from_uint(x: u32) -> Self::Element {
        G::ScalarField::from(x)
    }

    fn element_from_vec(hash: &Vec<u8>) -> Self::Element {
        G::ScalarField::from(BigUint::from_bytes_le(&hash))
    }

    fn new(pk: &Self::ProverKeys) -> Self {
        Self {
            poly: DensePolynomial::from_coefficients_vec(vec![G::ScalarField::one()]),
            cm: acc_kzg::Accumulator {
                cm: pk.ck.commit(&DensePolynomial::from_coefficients_vec(vec![
                    G::ScalarField::one(),
                ])),
            },
        }
    }

    fn get_digest(&self) -> Self::Accumulator {
        self.cm.clone()
    }

    fn commit(pk: &Self::ProverKeys, elems: &[Self::Element]) -> Self {
        let (cm, poly) = acc_kzg::new(elems, pk);
        Self { poly, cm }
    }

    fn commit_withwitnesses(
        pk: &Self::ProverKeys,
        elems: &[Self::Element],
    ) -> (Self, Vec<Self::Witness>) {
        let (cm, poly, wit) = acc_kzg::new_bilinear_tree(elems, pk);
        let acc = Self { poly, cm };

        (acc, wit)
    }

    fn prove_membership(
        &self,
        _pk: &Self::ProverKeys,
        _elem: &Self::Element,
        wit: &Self::Witness,
    ) -> Self::MembershipProof {
        wit.clone()
    }

    fn verify_membership(
        pp: &Self::PublicParam,
        acc: &Self::Accumulator,
        elem: &Self::Element,
        proof: &Self::MembershipProof,
    ) -> bool {
        acc_kzg::verify_membership_bilinear_tree(acc, pp, proof, elem) //里面有配对的方法
    }

    fn union(pk: &Self::ProverKeys, acc1: &Self, acc2: &Self) -> (Self, Self::UnionProof) {
        let (a3, p3, union_proof) = acc_kzg::merge(&acc1.cm, &acc2.cm, &acc1.poly, &acc2.poly, pk);
        let acc3 = Self { poly: p3, cm: a3 };
        (acc3, union_proof)
    }

    fn verify_union(
        pp: &Self::PublicParam,
        acc1: &Self::Accumulator,
        acc2: &Self::Accumulator,
        acc3: &Self::Accumulator,
        proof: &Self::UnionProof,
    ) -> bool {
        acc_kzg::verify_union(&acc1, &acc2, &acc3, &pp, &proof)
    }

    fn prove_disjointness(
        pk: &Self::ProverKeys,
        acc1: &Self,
        acc2: &Self,
    ) -> Self::DisjointnessProof {
        acc_kzg::prove_disjointness(&acc1.cm, &acc2.cm, &acc1.poly, &acc2.poly, pk)
    }

    fn verify_disjointness(
        pp: &Self::PublicParam,
        acc1: &Self::Accumulator,
        acc2: &Self::Accumulator,
        proof: &Self::DisjointnessProof,
    ) -> bool {
        acc_kzg::verify_disjointness(&acc1, &acc2, &pp, &proof)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smtree::traits::Serializable;
    fn test_accumulator_for_verilog<G: Pairing + Hash>()
    where
        <AccKzg<G> as AccumulatorForVerilog>::Accumulator: Serializable + PartialEq,
        <AccKzg<G> as AccumulatorForVerilog>::MembershipProof: Serializable + PartialEq,
    {
        let (pk, pp) = AccKzg::<G>::set_up(1000);
        let size1 = 10;
        let size2 = 20;
        let points = (1..size1 + 1)
            .map(|x: i32| G::ScalarField::from(x as u32))
            .collect::<Vec<_>>();
        let points2 = (size1 + 1..size1 + size2 + 1)
            .map(|x| G::ScalarField::from(x as u32))
            .collect::<Vec<_>>();

        // [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]
        println!("{:?}", points2);

        let acc1 = AccKzg::<G>::commit(&pk, &points);
        // println!("accumulator + {:?},{:?}", acc1.poly, acc1.cm);
        let (_, witnesses) = AccKzg::<G>::commit_withwitnesses(&pk, &points);
        // println!("witnesses + {:?}", witnesses);
        let serialized_acc = acc1.get_digest().serialize();
        let deserialized_acc =
            <AccKzg<G> as AccumulatorForVerilog>::Accumulator::deserialize(&serialized_acc);
        assert!(acc1.get_digest() == deserialized_acc.unwrap());

        for (i, elem) in points.iter().enumerate() {
            let proof = acc1.prove_membership(&pk, elem, &witnesses[i]);
            println!("proof + {:?}", proof);
            assert!(AccKzg::<G>::verify_membership(
                &pp,
                &acc1.get_digest(),
                elem,
                &proof
            ));
            let serialized_proof = proof.serialize();
            let deserialized_proof =
                <AccKzg<G> as AccumulatorForVerilog>::MembershipProof::deserialize(
                    &serialized_proof,
                );
            assert!(proof == deserialized_proof.unwrap());
        }

        let (acc2, _) = AccKzg::<G>::commit_withwitnesses(&pk, &points2);
        let proof = AccKzg::<G>::prove_disjointness(&pk, &acc1, &acc2);
        assert!(AccKzg::<G>::verify_disjointness(
            &pp,
            &acc1.get_digest(),
            &acc2.get_digest(),
            &proof
        ));
        let serialized_proof = proof.serialize();
        let deserialized_proof =
            <AccKzg<G> as AccumulatorForVerilog>::DisjointnessProof::deserialize(&serialized_proof);
        assert!(proof == deserialized_proof.unwrap());

        let (acc, proof) = AccKzg::<G>::union(&pk, &acc1, &acc2);
        assert!(AccKzg::<G>::verify_union(
            &pp,
            &acc1.get_digest(),
            &acc2.get_digest(),
            &acc.get_digest(),
            &proof
        ));
        let serialized_proof = proof.serialize();
        let deserialized_proof =
            <AccKzg<G> as AccumulatorForVerilog>::UnionProof::deserialize(&serialized_proof);
        assert!(proof == deserialized_proof.unwrap());
    }
    #[test]
    fn test_acc_kzg() {
        test_accumulator_for_verilog::<ark_bls12_381::Bls12_381>();
    }
}
