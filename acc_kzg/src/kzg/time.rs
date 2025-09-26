//! An impementation of a time-efficient version of Kate et al's polynomial commitment,
//! with optimization from [\[BDFG20\]](https://eprint.iacr.org/2020/081.pdf).
use std::ops::Mul;

use crate::misc::hadamard_g1;
use ark_ec::{pairing::Pairing, AffineRepr};
use ark_ec::{CurveGroup, VariableBaseMSM};
use ark_ff::{PrimeField, Zero};
use ark_poly::domain::DomainCoeff;
use ark_poly::univariate::DensePolynomial;
use ark_poly::GeneralEvaluationDomain;
use ark_poly::{DenseUVPolynomial, EvaluationDomain};
use ark_std::borrow::Borrow;
use ark_std::ops::Div;
use ark_std::rand::RngCore;
use ark_std::vec::Vec;
use ark_std::UniformRand;

use crate::kzg::{Commitment, CommitmentG2, EvaluationProof, VerifierKey};
use crate::misc::{linear_combination, powers};

use super::vanishing_polynomial;

/// The SRS for the polynomial commitment scheme for a max
///
/// The SRS consists of the `max_degree` powers of \\(\tau\\) in \\(\GG_1\\)
/// plus the `max_eval_degree` powers over \\(\GG_2\\),
/// where `max_degree` is the max polynomial degree to commit to,
/// and `max_eval_degree` is the max number of different points to open simultaneously.
#[derive(Clone, Debug)]
pub struct CommitterKey<E: Pairing> {
    pub powers_of_g: Vec<E::G1Affine>,
    pub powers_of_g2: Vec<E::G2Affine>,
    // pub tau: E::ScalarField,
}

impl<E: Pairing> From<&CommitterKey<E>> for VerifierKey<E>
where
    E::G1: DomainCoeff<E::ScalarField>,
{
    fn from(ck: &CommitterKey<E>) -> VerifierKey<E> {
        let max_eval_points = ck.max_eval_points();
        let powers_of_g2 = ck.powers_of_g2[..max_eval_points + 1].to_vec();
        let powers_of_g = ck.powers_of_g[..max_eval_points].to_vec();

        VerifierKey {
            powers_of_g,
            powers_of_g2,
        }
    }
}

impl<E: Pairing> CommitterKey<E> {
    /// The setup algorithm for the commitment scheme.
    ///
    /// Given a degree bound `max_degree`,
    /// an evaluation point bound `max_eval_points`,
    /// and a cryptographically-secure random number generator `rng`,
    /// construct the committer key.
    pub fn new(max_degree: usize, max_eval_points: usize, rng: &mut impl RngCore) -> Self {
        // Compute the consecutive powers of an element.
        let tau = E::ScalarField::rand(rng);
        let powers_of_tau = powers(tau, max_degree + 1);

        let g = E::G1::rand(rng).into_affine();
        let powers_of_g = powers_of_tau
            .iter()
            .take(max_degree + 1)
            .map(|t| g.mul(t).into_affine())
            .collect::<Vec<_>>();

        let g2 = E::G2::rand(rng).into_affine();
        let powers_of_g2 = powers_of_tau
            .iter()
            .take(max_eval_points + 1)
            .map(|t| g2.mul(t).into_affine())
            .collect::<Vec<_>>();

        CommitterKey {
            powers_of_g,
            powers_of_g2,
            // tau,
        }
    }

    /// Return the bound on evaluation points.
    #[inline]
    pub fn max_eval_points(&self) -> usize {
        self.powers_of_g2.len() - 1
    }

    /// Given a polynomial `polynomial` of degree less than `max_degree`, return a commitment to `polynomial`.
    pub fn commit(&self, polynomial: &[E::ScalarField]) -> Commitment<E> {
        Commitment(
            E::G1::msm_bigint(
                &self.powers_of_g,
                polynomial
                    .iter()
                    .map(|x| x.into_bigint())
                    .collect::<Vec<_>>()
                    .as_slice(),
            )
            .into_affine(),
        )
    }

    pub fn commit_g2(&self, polynomial: &[E::ScalarField]) -> CommitmentG2<E> {
        // let g = E::G1Projective::batch_normalization_into_affine(self.powers_of_g.as_slice());
        CommitmentG2(
            E::G2::msm_bigint(
                self.powers_of_g2.as_slice(),
                polynomial
                    .iter()
                    .map(|x| x.into_bigint())
                    .collect::<Vec<_>>()
                    .as_slice(),
            )
            .into_affine(),
        )
    }

    /// Obtain a new preprocessed committer key defined by the indices `indices`.
    pub fn index_by(&self, indices: &[usize]) -> Self {
        let mut indexed_powers_of_g = vec![E::G1Affine::zero(); self.powers_of_g.len()];
        indices
            .iter()
            .zip(&self.powers_of_g)
            .for_each(|(&i, &g)| indexed_powers_of_g[i] = (indexed_powers_of_g[i] + g).into());
        Self {
            powers_of_g2: self.powers_of_g2.clone(),
            powers_of_g: indexed_powers_of_g,
            // tau: self.tau.clone(),
        }
    }

    /// Given an iterator over `polynomials`, expressed as vectors of coefficients, return a vector of commitmetns to all of them.
    pub fn batch_commit<J>(&self, polynomials: J) -> Vec<Commitment<E>>
    where
        J: IntoIterator,
        J::Item: Borrow<Vec<E::ScalarField>>,
    {
        polynomials
            .into_iter()
            .map(|p| self.commit(p.borrow()))
            .collect::<Vec<_>>()
    }

    /// Given a polynomial `polynomial` and an evaluation point `evaluation_point`,
    /// return the evaluation of `polynomial in `evaluation_point`,
    /// together with an evaluation proof.
    pub fn open(
        &self,
        polynomial: &[E::ScalarField],
        evalualtion_point: &E::ScalarField,
    ) -> (E::ScalarField, EvaluationProof<E>) {
        let mut quotient = Vec::new();

        let mut previous = E::ScalarField::zero();
        for &c in polynomial.iter().rev() {
            let coefficient = c + previous * evalualtion_point;
            quotient.insert(0, coefficient);
            previous = coefficient;
        }

        let (&evaluation, quotient) = quotient
            .split_first()
            .unwrap_or((&E::ScalarField::zero(), &[]));
        let evaluation_proof = E::G1::msm_bigint(
            &self.powers_of_g,
            quotient
                .iter()
                .map(|x| x.into_bigint())
                .collect::<Vec<_>>()
                .as_slice(),
        )
        .into_affine();
        (evaluation, EvaluationProof(evaluation_proof))
    }

    /// Evaluate a single polynomial at a set of points `eval_points`, and provide a single evaluation proof.
    pub fn open_multi_points(
        &self,
        polynomial: &[E::ScalarField],
        eval_points: &[E::ScalarField],
    ) -> EvaluationProof<E> {
        // Computing the vanishing polynomial over eval_points
        let z_poly = vanishing_polynomial(eval_points);

        let f_poly = DensePolynomial::from_coefficients_slice(polynomial);
        let q_poly = f_poly.div(&z_poly);
        EvaluationProof(self.commit(&q_poly.coeffs).0)
    }

    /// Evaluate a single polynomial at a set of root-of-unities, and provide a set of evaluation proofs.
    pub fn open_multi_proofs(
        &self,
        polynomial: &[E::ScalarField],
        log_size: usize,
    ) -> Vec<EvaluationProof<E>> {
        // Computing the vanishing polynomial over eval_points
        if polynomial.len() == 1 {
            return vec![EvaluationProof(
                self.powers_of_g[0].mul(E::ScalarField::zero()).into(),
            )];
        }
        let n = 1 << log_size;
        let t = polynomial.len() - 1;
        // println!("t: {} n: {}", t, n);
        let polynomial = &polynomial[1..t + 1];
        // let mut powers_of_tau = powers(self.tau, t);
        let mut powers_of_tau_g1 = vec![];
        for i in 0..t {
            powers_of_tau_g1.push(self.powers_of_g[i].into());
        }
        // powers_of_tau.reverse();
        powers_of_tau_g1.reverse();

        let domain = GeneralEvaluationDomain::<E::ScalarField>::new(
            polynomial.len() + powers_of_tau_g1.len(),
        )
        .unwrap();

        // println!("size: {}", domain.size());

        // let fft_tau = domain.fft(&powers_of_tau);
        let fft_tau_g1 = domain.fft(&powers_of_tau_g1);

        let fft_coeff = domain.fft(&polynomial);
        // let h_eval = hadamard(&fft_tau, &fft_coeff);
        let h_eval_g1 = hadamard_g1(&fft_tau_g1, &fft_coeff);

        // let h_coeff = domain.ifft(&h_eval);
        let h_coeff_g1 = domain.ifft(&h_eval_g1);

        // let mut h_vec = Vec::new();
        // for k in 1..t + 1 {
        //     h_vec.push(h_coeff[k + t - 2]);
        // }
        let mut h_vec_g1 = Vec::new();
        for k in 1..t + 1 {
            h_vec_g1.push(h_coeff_g1[k + t - 2]);
        }

        let domain = GeneralEvaluationDomain::<E::ScalarField>::new(n).unwrap();
        // let h_w = domain.fft(&h_vec);
        let h_w_g1 = domain.fft(&h_vec_g1);

        // let window_size = FixedBaseMSM::get_mul_window_size(h_w.len());
        // let scalar_bits = E::ScalarField::size_in_bits();
        // let g_table = FixedBaseMSM::get_window_table(
        //     scalar_bits,
        //     window_size,
        //     self.powers_of_g[0].into_projective(),
        // );
        // let powers_of_g_proj =
        //     FixedBaseMSM::multi_scalar_mul(scalar_bits, window_size, &g_table, &h_w);
        // let powers_of_g = E::G1Projective::batch_normalization_into_affine(&powers_of_g_proj);
        let powers_of_g1 = E::G1::normalize_batch(&h_w_g1);

        // println!("eval proof: {:?}", powers_of_g[0]);
        let mut res = Vec::new();
        for i in 0..powers_of_g1.len() {
            res.push(EvaluationProof(powers_of_g1[i]))
        }
        res
    }

    /// Evaluate a set of polynomials at a set of points `eval_points`, and provide a single batched evaluation proof.
    /// `eval_chal` is the random challenge for batching evaluation proofs across different polynomials.
    pub fn batch_open_multi_points(
        &self,
        polynomials: &[&Vec<E::ScalarField>],
        eval_points: &[E::ScalarField],
        eval_chal: &E::ScalarField,
    ) -> EvaluationProof<E> {
        assert!(eval_points.len() < self.powers_of_g2.len());
        let etas = powers(*eval_chal, polynomials.len());
        let batched_polynomial =
            linear_combination(polynomials, &etas).unwrap_or_else(|| vec![E::ScalarField::zero()]);
        self.open_multi_points(&batched_polynomial, eval_points)
    }
}

#[test]
fn test_srs() {
    use ark_bls12_381::Bls12_381;

    let rng = &mut ark_std::test_rng();
    let ck = CommitterKey::<Bls12_381>::new(10, 3, rng);
    let vk = VerifierKey::from(&ck);
    // Make sure that there are enough elements for the entire array.
    assert_eq!(ck.powers_of_g.len(), 11);
    assert_eq!(ck.powers_of_g2, &vk.powers_of_g2[..]);
}

#[test]
fn test_trivial_commitment() {
    use ark_bls12_381::Bls12_381;
    use ark_bls12_381::Fr;
    use ark_poly::univariate::DensePolynomial;
    use ark_std::One;

    let rng = &mut ark_std::test_rng();
    let ck = CommitterKey::<Bls12_381>::new(10, 3, rng);
    let vk = VerifierKey::from(&ck);
    let polynomial = DensePolynomial::from_coefficients_slice(&[Fr::zero(), Fr::one(), Fr::one()]);
    let alpha = Fr::zero();

    let commitment = ck.commit(&polynomial);
    let (evaluation, proof) = ck.open(&polynomial, &alpha);
    assert_eq!(evaluation, Fr::zero());
    assert!(vk.verify(&commitment, &alpha, &evaluation, &proof).is_ok())
}

#[test]
fn test_commitment() {
    use ark_bls12_381::Bls12_381;
    use ark_bls12_381::Fr;
    use ark_poly::univariate::DensePolynomial;
    use ark_poly::Polynomial;

    let rng = &mut ark_std::test_rng();
    let ck = CommitterKey::<Bls12_381>::new(100, 3, rng);
    let vk = VerifierKey::from(&ck);
    let polynomial = DensePolynomial::rand(100, rng);
    let alpha = Fr::zero();

    let commitment = ck.commit(&polynomial);
    let (evaluation, proof) = ck.open(&polynomial, &alpha);
    let expected_evaluation = polynomial.evaluate(&alpha);
    assert_eq!(evaluation, expected_evaluation);
    assert!(vk.verify(&commitment, &alpha, &evaluation, &proof).is_ok())
}

#[test]
fn test_open_multi_proofs() {
    use ark_bls12_381::Bls12_381;
    use ark_bls12_381::Fr;
    use ark_poly::univariate::DensePolynomial;
    use ark_poly::Polynomial;
    use ark_std::One;
    use num_bigint::BigUint;

    let log_domain_size = 10;
    let deg = (1 << log_domain_size) - 1;

    let rng = &mut ark_std::test_rng();
    let ck = CommitterKey::<Bls12_381>::new(deg + 1, deg + 1, rng);
    let vk = VerifierKey::from(&ck);

    let mut values = vec![];
    for i in 0..1 << log_domain_size {
        values.push(Fr::from(i));
    }

    // let polynomial = DensePolynomial::rand(deg, rng);
    let domain = GeneralEvaluationDomain::<Fr>::new(1 << log_domain_size).unwrap();
    let coeffs = domain.ifft(&values);
    let polynomial = DensePolynomial::from_coefficients_slice(&coeffs);
    let alpha = Fr::one();

    let commitment = ck.commit(&polynomial);
    let (evaluation, proof) = ck.open(&polynomial, &alpha);
    // println!("eval proof: {:?}", proof.0);

    let expected_evaluation = polynomial.evaluate(&alpha);
    assert_eq!(evaluation, expected_evaluation);
    assert!(vk.verify(&commitment, &alpha, &evaluation, &proof).is_ok());

    let multi_proof = ck.open_multi_proofs(&polynomial, log_domain_size);

    for i in 0..domain.size() {
        let element = domain.element(i);
        let eval = polynomial.evaluate(&element);
        let val: BigUint = eval.into();
        assert!(BigUint::from(i) == val);
        // println!("{}", i);
        // println!("{:?}", element);
        // println!("{:?}", Fr::one());
        assert!(vk
            .verify(&commitment, &element, &eval, &multi_proof[i])
            .is_ok());
    }
}
