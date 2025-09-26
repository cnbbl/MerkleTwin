#![allow(dead_code)]

use crate::traits::VectorCommitmentForVerilog;

use acc_kzg::kzg::{Commitment, CommitmentG2, EvaluationProof};
use acc_kzg::misc::{divide_poly, minus_poly};
use acc_kzg::ProverKey;
use acc_kzg::{
    self, add_vc, get_domain_size, init_vector, new, new_g2, new_vector, vc_set_up, VcPublicParam,
};
use ark_ec::{pairing::Pairing, AffineRepr, CurveGroup, VariableBaseMSM};
use ark_ff::{BigInteger, One, PrimeField, Zero};
use ark_poly::univariate::DensePolynomial;
use ark_poly::{DenseUVPolynomial, EvaluationDomain, GeneralEvaluationDomain};
use smtree::error::DecodingError;
use smtree::traits::Serializable;
use smtree::utils::{bytes_to_usize, usize_to_bytes};

use std::cmp::max;
use std::f32::consts::E;
use std::hash::Hash;

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct RangeProof<E: Pairing> {
    pub com_g: Vec<Commitment<E>>,
    pub u0_g: Vec<Commitment<E>>,
    pub q0_g2: Vec<CommitmentG2<E>>,
    pub u1_g2: Vec<CommitmentG2<E>>,
    pub q1_g: Vec<Commitment<E>>,
}

impl<E: Pairing> Serializable for RangeProof<E> {
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();

        let mut cnt_bytes = usize_to_bytes(self.com_g.len(), (usize::BITS / 8) as usize);
        vec.append(&mut cnt_bytes);

        for i in 0..self.com_g.len() {
            let mut com_g_bytes = self.com_g[i].serialize();
            vec.append(&mut com_g_bytes);
        }

        for i in 0..self.u0_g.len() {
            let mut u0_g_bytes = self.u0_g[i].serialize();
            vec.append(&mut u0_g_bytes);
        }

        for i in 0..self.q0_g2.len() {
            let mut q0_g2_bytes = self.q0_g2[i].serialize();
            vec.append(&mut q0_g2_bytes);
        }

        for i in 0..self.u1_g2.len() {
            let mut u1_g2_bytes = self.u1_g2[i].serialize();
            vec.append(&mut u1_g2_bytes);
        }

        for i in 0..self.q1_g.len() {
            let mut q1_g_bytes = self.q1_g[i].serialize();
            vec.append(&mut q1_g_bytes);
        }

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let cnt = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;

        let mut com_g = vec![];
        for _i in 0..cnt {
            com_g.push(Commitment::<E>::deserialize_as_a_unit(bytes, begin)?);
        }

        let mut u0_g = vec![];
        for _i in 0..cnt {
            u0_g.push(Commitment::<E>::deserialize_as_a_unit(bytes, begin)?);
        }

        let mut q0_g2 = vec![];
        for _i in 0..cnt {
            q0_g2.push(CommitmentG2::<E>::deserialize_as_a_unit(bytes, begin)?);
        }

        let mut u1_g2 = vec![];
        for _i in 0..cnt {
            u1_g2.push(CommitmentG2::<E>::deserialize_as_a_unit(bytes, begin)?);
        }

        let mut q1_g = vec![];
        for _i in 0..cnt {
            q1_g.push(Commitment::<E>::deserialize_as_a_unit(bytes, begin)?);
        }

        Ok(Self {
            com_g,
            u0_g,
            q0_g2,
            u1_g2,
            q1_g,
        })
    }
}

#[derive(Clone)]
pub struct VcKzg<G: Pairing> {
    poly: DensePolynomial<G::ScalarField>,
    com: Commitment<G>,
    evals: Vec<G::ScalarField>,
    eval_proofs: Vec<EvaluationProof<G>>,
}

// impl<G: Pairing> Clone for VcKzg<G>
// where
//     DensePolynomial<G::ScalarField>: Clone,
//     Accumulator<G>: Clone,
//     ProverKey<G>: Clone,
//     MonitorKey<G>: Clone,
// {
//     fn clone(&self) -> Self {
//         Self {
//             poly: self.poly.clone(),
//             com: self.com.clone(),
//             evals: self.evals.clone(),
//             eval_proofs: self.eval_proofs.clone(),
//         }
//     }
// }

pub fn remap_vector_index_to_root_of_unity_index(index: usize, log_size: usize) -> usize {
    if index == 0 {
        return 0;
    }
    let i = index.ilog2() as usize;
    let j = index - (1 << i);
    ((j + 1) << (log_size - i)) - (1 << (log_size - i - 1))
}

impl<G: Pairing + Hash> VectorCommitmentForVerilog for VcKzg<G> {
    type Element = G::ScalarField;
    type ProverKeys = ProverKey<G>;
    type PublicParam = VcPublicParam<G>;
    type Commitment = Commitment<G>;
    type EvaluationProof = EvaluationProof<G>;
    type RangeProof = RangeProof<G>;

    fn set_up(n: usize) -> (Self::ProverKeys, Self::PublicParam) {
        vc_set_up(n)
    }

    fn new(pp: &Self::ProverKeys) -> Self {
        let poly = init_vector::<G>();
        let com = pp.ck.commit(&poly);
        Self {
            poly,
            com,
            evals: vec![],
            eval_proofs: vec![],
        }
    }

    fn new_range_proof() -> Self::RangeProof {
        return RangeProof {
            com_g: vec![],
            u0_g: vec![],
            q0_g2: vec![],
            u1_g2: vec![],
            q1_g: vec![],
        };
    }

    fn element_from_bit_vec(hash: &Vec<bool>) -> Self::Element {
        let res = <<G as Pairing>::ScalarField as PrimeField>::BigInt::from_bits_be(hash);
        Self::Element::from(res)
    }

    fn element_to_bit_vec(elem: &Self::Element) -> Vec<bool> {
        let res = elem.into_bigint();
        res.to_bits_be()
    }

    fn commit_with_range_proof(
        pp: &Self::ProverKeys,
        evals: &[u32],   //1,...,10
        num_bits: usize, //20
    ) -> (Self, Self::RangeProof) {
        let log_domain_size = get_domain_size(evals.len()); //1
        let domain = GeneralEvaluationDomain::<G::ScalarField>::new(1 << log_domain_size).unwrap(); //2
        let mut remapped_evals = vec![G::ScalarField::zero(); 1 << log_domain_size]; //3 创建长度为2^{log_domain_size}的数组，并填充为0
        let mut bit_vectors = vec![vec![G::ScalarField::zero(); 1 << log_domain_size]; num_bits];
        for i in 0..evals.len() {
            let remapped_index = remap_vector_index_to_root_of_unity_index(i, log_domain_size); //转换为单元根
            remapped_evals[remapped_index] = G::ScalarField::from(evals[i]); //4
            let mut eval = evals[i];
            println!("point{:?}", evals[i]); //为什么会输出11 ... 20 ?
            for j in 0..num_bits {
                if eval & 1 == 1 {
                    bit_vectors[j][remapped_index] = G::ScalarField::one();
                }
                eval >>= 1;
            }
        }

        let polynomial_one = DensePolynomial::from_coefficients_slice(&vec![G::ScalarField::one()]);
        let mut com_g = vec![];
        let mut u0_g = vec![];
        let mut q0_g2 = vec![];
        let mut u1_g2 = vec![];
        let mut q1_g = vec![];
        for i in 0..num_bits {
            let poly = new_vector::<G>(&bit_vectors[i]);
            com_g.push(Commitment {
                0: pp.ck.commit(&poly).0,
            });

            let mut zero_set = vec![];
            let mut one_set = vec![];
            for j in 0..1 << log_domain_size {
                if bit_vectors[i][j] == G::ScalarField::zero() {
                    zero_set.push(domain.element(j));
                } else {
                    one_set.push(domain.element(j));
                }
            }
            let (acc, poly0) = new::<G>(&zero_set, &pp);
            u0_g.push(Commitment { 0: acc.cm.0 });
            let q0;
            if zero_set.len() == 0 || zero_set.len() == 1 << log_domain_size {
                q0 = DensePolynomial::from_coefficients_vec(vec![G::ScalarField::zero()]);
            } else {
                (q0, _) = divide_poly(&poly, &poly0);
            }
            q0_g2.push(CommitmentG2 {
                0: pp.ck.commit_g2(&q0).0,
            });
            let (acc, poly1) = new_g2(&one_set, &pp);
            u1_g2.push(CommitmentG2 { 0: acc.0 });
            let q1;
            if one_set.len() == 0 || one_set.len() == 1 << log_domain_size {
                q1 = DensePolynomial::from_coefficients_vec(vec![G::ScalarField::zero()]);
            } else {
                (q1, _) = divide_poly(&minus_poly(&poly, &polynomial_one), &poly1);
            }
            q1_g.push(Commitment {
                0: pp.ck.commit(&q1).0,
            });
        }
        let poly = new_vector::<G>(&remapped_evals); //5  使用ifft得到了系数， ifft就是最优的拉格朗日插值。
        let com = pp.ck.commit(&poly); //6
        let eval_proofs = pp.ck.open_multi_proofs(&poly, log_domain_size); //7
        let vc = Self {
            //8
            poly,
            com,
            evals: remapped_evals,
            eval_proofs,
        };
        let proof = RangeProof {
            com_g,
            u0_g,
            q0_g2,
            u1_g2,
            q1_g,
        };
        (vc, proof)
    }

    fn verify_range(
        pp: &Self::PublicParam,
        com: &Self::Commitment,
        num_bits: usize,
        proof: &Self::RangeProof,
        num_elems: usize,
    ) -> bool {
        let log_domain_size = get_domain_size(num_elems);
        for i in 0..num_bits {
            if proof.com_g[i].0 != G::G1Affine::zero()
                && proof.com_g[i].0 != pp.vk.powers_of_g[0]
                && (G::pairing(proof.com_g[i].0, pp.vk.powers_of_g2[0])
                    != G::pairing(proof.u0_g[i].0, proof.q0_g2[i].0)
                    || G::pairing(
                        proof.com_g[i].0 - pp.vk.powers_of_g[0],
                        pp.vk.powers_of_g2[0],
                    ) != G::pairing(proof.q1_g[i].0, proof.u1_g2[i].0)
                    || G::pairing(proof.u0_g[i].0, proof.u1_g2[i].0)
                        != G::pairing(pp.identity_g[log_domain_size], pp.vk.powers_of_g2[0]))
            {
                return false;
            }
        }
        let coeffs = (0..num_bits)
            .map(|x| G::ScalarField::from(1u32 << x))
            .collect::<Vec<_>>();
        let com_tot = G::G1::msm_bigint(
            proof
                .com_g
                .iter()
                .map(|x| x.0)
                .collect::<Vec<_>>()
                .as_slice(),
            coeffs
                .iter()
                .map(|x| x.into_bigint())
                .collect::<Vec<_>>()
                .as_slice(),
        );
        com_tot.into_affine() == com.0
    }

    fn merge(pp: &Self::ProverKeys, vc1: &Self, vc2: &Self) -> Self {
        let poly = vc1.poly.clone() + vc2.poly.clone();
        let com = add_vc(&vc1.com, &vc2.com);
        let log_domain_size = get_domain_size(max(vc1.evals.len(), vc2.evals.len()));
        let domain = GeneralEvaluationDomain::<G::ScalarField>::new(1 << log_domain_size).unwrap();
        let evals = domain.fft(&poly);
        let eval_proofs = pp.ck.open_multi_proofs(&poly, log_domain_size);
        Self {
            poly,
            com,
            evals,
            eval_proofs,
        }
    }

    fn verify_merge(
        com1: &Self::Commitment,
        com2: &Self::Commitment,
        com: &Self::Commitment,
    ) -> bool {
        *com == add_vc(com1, com2)
    }

    fn get_digest(&self) -> Self::Commitment {
        self.com.clone()
    }

    fn prove_index(
        &self,
        pk: &Self::ProverKeys,
        index: usize,
    ) -> (Self::Element, Self::EvaluationProof) {
        let eval;
        let eval_proof;
        if index >= self.eval_proofs.len() {
            let log_domain_size = get_domain_size(index + 1);
            let domain =
                GeneralEvaluationDomain::<G::ScalarField>::new(1 << log_domain_size).unwrap();
            let remapped_index = ((index + 1 - (1 << index.ilog2())) << 1) - 1;
            (eval, eval_proof) = pk.ck.open(&self.poly, &domain.element(remapped_index));
        } else {
            let log_domain_size = get_domain_size(self.eval_proofs.len());
            let remapped_index = remap_vector_index_to_root_of_unity_index(index, log_domain_size);
            eval = self.evals[remapped_index];
            eval_proof = self.eval_proofs[remapped_index].clone();
        }

        (eval, eval_proof)
    }

    fn verify_index(
        pp: &Self::PublicParam,
        com: &Self::Commitment,
        index: usize,
        eval: &Self::Element,
        proof: &Self::EvaluationProof,
    ) -> bool {
        if index == 0 {
            let domain = GeneralEvaluationDomain::<G::ScalarField>::new(1).unwrap();
            return pp.vk.verify(com, &domain.element(0), eval, proof).is_ok();
        }
        let log_domain_size = get_domain_size(index + 1);
        let domain = GeneralEvaluationDomain::<G::ScalarField>::new(1 << log_domain_size).unwrap();
        let remapped_index = ((index + 1 - (1 << index.ilog2())) << 1) - 1;
        pp.vk
            .verify(com, &domain.element(remapped_index), eval, proof)
            .is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigUint;
    use smtree::traits::Serializable;

    fn test_vector_commitment_for_verilog<G: Pairing + Hash>() {
        let num_bits = 20;
        let (pk, pp) = VcKzg::<G>::set_up(1026); //初始化commitment

        let size1 = 10;
        let points = (1..size1 + 1).map(|x| x as u32).collect::<Vec<_>>();

        let (vc, range_proof) = VcKzg::<G>::commit_with_range_proof(&pk, &points, num_bits);
        let com = vc.get_digest();

        let serialized_com = com.serialize();
        let deserialized_com =
            <VcKzg<G> as VectorCommitmentForVerilog>::Commitment::deserialize(&serialized_com);
        assert!(com == deserialized_com.unwrap());

        assert!(VcKzg::<G>::verify_range(
            &pp,
            &com,
            num_bits,
            &range_proof,
            size1
        ));
        let serialized_range_proof = range_proof.serialize();
        let deserialized_range_proof =
            <VcKzg<G> as VectorCommitmentForVerilog>::RangeProof::deserialize(
                &serialized_range_proof,
            );
        assert!(range_proof == deserialized_range_proof.unwrap());

        for i in 0..size1 {
            let (eval, proof) = vc.prove_index(&pk, i);
            let eval_big_int: BigUint = eval.into();
            assert!(
                VcKzg::<G>::verify_index(&pp, &com, i, &eval, &proof)
                    && BigUint::from(i + 1) == eval_big_int
                    && G::ScalarField::from(points[i]) == eval
            );
            let serialized_index_proof = proof.serialize();
            let deserialized_index_proof =
                <VcKzg<G> as VectorCommitmentForVerilog>::EvaluationProof::deserialize(
                    &serialized_index_proof,
                );
            assert!(proof == deserialized_index_proof.unwrap());
        }

        let size2 = 20;
        let points2 = (1..size2 + 1).map(|x| x as u32 + 1).collect::<Vec<_>>();
        let (vc2, range_proof) = VcKzg::<G>::commit_with_range_proof(&pk, &points2, num_bits);
        let com2 = vc2.get_digest();

        let serialized_com2 = com2.serialize();
        let deserialized_com2 =
            <VcKzg<G> as VectorCommitmentForVerilog>::Commitment::deserialize(&serialized_com2);
        assert!(com2 == deserialized_com2.unwrap());

        assert!(VcKzg::<G>::verify_range(
            &pp,
            &com2,
            num_bits,
            &range_proof,
            size2
        ));
        let serialized_range_proof = range_proof.serialize();
        let deserialized_range_proof =
            <VcKzg<G> as VectorCommitmentForVerilog>::RangeProof::deserialize(
                &serialized_range_proof,
            );
        assert!(range_proof == deserialized_range_proof.unwrap());

        for i in 0..size2 {
            let (eval, proof) = vc2.prove_index(&pk, i);
            assert!(
                VcKzg::<G>::verify_index(&pp, &com2, i, &eval, &proof)
                    && G::ScalarField::from(points2[i]) == eval
            );
            let serialized_index_proof = proof.serialize();
            let deserialized_index_proof =
                <VcKzg<G> as VectorCommitmentForVerilog>::EvaluationProof::deserialize(
                    &serialized_index_proof,
                );
            assert!(proof == deserialized_index_proof.unwrap());
        }

        let vc3 = VcKzg::<G>::merge(&pk, &vc, &vc2);
        let com3 = vc3.get_digest();
        let serialized_com3 = com3.serialize();
        let deserialized_com3 =
            <VcKzg<G> as VectorCommitmentForVerilog>::Commitment::deserialize(&serialized_com3);
        assert!(com3 == deserialized_com3.unwrap());

        for i in 0..max(size1, size2) {
            let (eval1, proof1) = vc.prove_index(&pk, i);
            let (eval2, proof2) = vc2.prove_index(&pk, i);
            let (eval3, proof3) = vc3.prove_index(&pk, i);
            assert!(VcKzg::<G>::verify_index(&pp, &com, i, &eval1, &proof1));
            assert!(VcKzg::<G>::verify_index(&pp, &com2, i, &eval2, &proof2));
            assert!(VcKzg::<G>::verify_index(&pp, &com3, i, &eval3, &proof3));
            assert!(eval1 + eval2 == eval3);
        }
        assert!(VcKzg::<G>::verify_merge(&com, &com2, &com3));
    }

    #[test]
    fn test_vc_kzg() {
        test_vector_commitment_for_verilog::<ark_bls12_381::Bls12_381>();
    }
}
