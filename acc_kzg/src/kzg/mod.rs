pub mod msm;
pub mod time;

use ark_bls12_381::Bls12_381;
use ark_ec::bls12::Bls12;
use ark_ec::{CurveGroup, VariableBaseMSM};
use ark_poly::DenseUVPolynomial;
use ark_r1cs_std::poly;
use rayon::prelude::*;
use rayon::vec;
pub use time::CommitterKey;

use ark_ff::{Field, One, PrimeField, Zero};
use ark_poly::{univariate::DenseOrSparsePolynomial, univariate::DensePolynomial, Polynomial};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::ops::{Add, Mul};

use ark_std::fmt;

use ark_ec::pairing::Pairing;

use smtree::{error::DecodingError, traits::Serializable};

use crate::misc::{linear_combination, powers};
use std::io::Cursor;
/// Struct of a Kate polynomial commitment over a bilinear group, represented as a single G1 element.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct Commitment<E: Pairing>(pub E::G1Affine);

impl<E: Pairing> Serializable for Commitment<E> {
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();
        let _ = self.0.serialize_compressed(&mut vec);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let res = E::G1Affine::deserialize_compressed(&bytes[*begin..]);
        if let Err(_) = res {
            return Err(DecodingError::BytesNotEnough);
        }
        let res = res.unwrap();

        let mut vec: Vec<u8> = Vec::new();
        let _ = res.serialize_compressed(&mut vec);

        *begin += vec.len();

        Ok(Commitment::<E>(res))
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct CommitmentG2<E: Pairing>(pub E::G2Affine);

impl<E: Pairing> Serializable for CommitmentG2<E> {
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();
        let _ = self.0.serialize_compressed(&mut vec);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let res = E::G2Affine::deserialize_compressed(&bytes[*begin..]);
        if let Err(_) = res {
            return Err(DecodingError::BytesNotEnough);
        }
        let res = res.unwrap();

        let mut vec: Vec<u8> = Vec::new();
        let _ = res.serialize_compressed(&mut vec);

        *begin += vec.len();

        Ok(CommitmentG2::<E>(res))
    }
}

/*
impl<E: Pairing> ark_ff::ToBytes for Commitment<E> {
    #[inline]
    fn write<W: Write>(&self, writer: W) -> ark_std::io::Result<()> {
        self.0.write(writer)
    }
}
*/

/// Proof of a correct polynomial evaluation, represented as a single G1 element.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvaluationProof<E: Pairing>(pub E::G1Affine);

impl<E: Pairing> Serializable for EvaluationProof<E> {
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();
        let _ = self.0.serialize_compressed(&mut vec).unwrap();

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let mut cur = Cursor::new(&bytes[*begin..]);
        let pt = E::G1Affine::deserialize_compressed(&mut cur)
            .map_err(|_| smtree::error::DecodingError::BytesNotEnough)?;
        *begin += cur.position() as usize;
        Ok(EvaluationProof::<E>(pt))
    }
}

impl<E: Pairing> Add for EvaluationProof<E> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        EvaluationProof((self.0 + rhs.0).into_affine())
    }
}

/// Error type denoting an incorrect evaluation proof.
#[derive(Debug, Clone)]
pub struct VerificationError;

impl fmt::Display for VerificationError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Error in stream.")
    }
}

pub(crate) type VerificationResult = Result<(), VerificationError>;

// XXX.  add const generic argument for the size.
/// The verification key for the polynomial commitment scheme.
/// It also implements verification functions for the evaluation proof.
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct VerifierKey<E: Pairing> {
    /// The generator of  \\(\GG_1\\)
    pub powers_of_g: Vec<E::G1Affine>,
    /// The generator og \\(\GG_2\\), together with its multiplication by the trapdoor.
    pub powers_of_g2: Vec<E::G2Affine>,
}

impl<E: Pairing> VerifierKey<E> {
    /// The verification procedure for the EvaluationProof with a single polynomial evaluated at a single evaluation point.
    /// The polynomial are evaluated at the point ``alpha`` and is committed as ``commitment``.
    /// The evaluation proof can be obtained either in a space-efficient or a time-efficient flavour.
    pub fn verify(
        &self,
        commitment: &Commitment<E>,
        &alpha: &E::ScalarField,
        evaluation: &E::ScalarField,
        proof: &EvaluationProof<E>,
    ) -> VerificationResult {
        let scalars = [(-alpha).into_bigint(), E::ScalarField::one().into_bigint()];
        let ep = E::G2::msm_bigint(&self.powers_of_g2, &scalars);
        let lhs = commitment.0 - self.powers_of_g[0].mul(evaluation);
        let g2 = self.powers_of_g2[0];

        if E::pairing(lhs, g2) == E::pairing(proof.0, ep) {
            Ok(())
        } else {
            Err(VerificationError)
        }
    }

    /// The verification procedure for the EvaluationProof with a set of polynomials evaluated at a set of evaluation points.
    /// All the polynomials are evaluated at the set of points ``eval_points`` and are committed as ``commitments``.
    /// ``evaluations`` contains evaluations of each polynomial at each point in ``eval_points``.
    /// ``evaluations`` follows the same polynomial order as ``commitments`` and the same evaluation point order as ``eval_points``.
    /// The evaluation proof can be obtained either in a space-efficient or a time-efficient flavour.
    /// ``open_chal`` is a random challenge for batching evaluation proofs across different polynomials.
    pub fn verify_multi_points(
        &self,
        commitments: &[Commitment<E>],
        eval_points: &[E::ScalarField],      // 索引 i
        evaluations: &[Vec<E::ScalarField>], //索引处的评估值也就是y_{i}
        proof: &EvaluationProof<E>,
        open_chal: &E::ScalarField, //挑战值，也就是索引
    ) -> VerificationResult {
        // Computing the vanishing polynomial over eval_points
        let zeros = vanishing_polynomial(eval_points);
        let zeros_repr = zeros.iter().map(|x| x.into_bigint()).collect::<Vec<_>>();
        let zeros = E::G2::msm_bigint(&self.powers_of_g2, &zeros_repr);

        // Computing the inverse for the interpolation
        let sca_inverse = compute_sca_inverse::<E>(eval_points);
        // Computing the lagrange polynomial for the interpolation
        let lang = compute_lagrange_basis::<E>(eval_points);

        // Computing the commitment for the interpolated polynomials
        let etas: Vec<<E as Pairing>::ScalarField> = powers(*open_chal, evaluations.len());
        let interpolated_polynomials = evaluations
            .iter()
            .map(|e| interpolate_poly::<E>(eval_points, e, &sca_inverse, &lang).coeffs)
            .collect::<Vec<_>>();
        let i_poly = linear_combination(&interpolated_polynomials[..], &etas).unwrap();

        let i_comm = E::G1::msm_bigint(
            &self.powers_of_g,
            &i_poly.iter().map(|x| x.into_bigint()).collect::<Vec<_>>(),
        );

        // Gathering commitments   commitments是传进来的参数。
        let comm_vec = commitments.iter().map(|x| x.0).collect::<Vec<_>>();
        let etas_repr = etas.iter().map(|e| e.into_bigint()).collect::<Vec<_>>();
        let f_comm = E::G1::msm_bigint(&comm_vec, &etas_repr);

        let g2 = self.powers_of_g2[0];

        if E::pairing(f_comm - i_comm, g2) == E::pairing(proof.0, zeros) {
            Ok(())
        } else {
            Err(VerificationError)
        }
    }
}

// Computing the lagrange polynomial for the interpolation
pub fn compute_sca_inverse<E: Pairing>(
    eval_points: &[E::ScalarField], // i
) -> Vec<E::ScalarField> {
    let mut sca_inverse = Vec::new();
    for (j, x_j) in eval_points.iter().enumerate() {
        let mut sca = E::ScalarField::one();
        for (k, x_k) in eval_points.iter().enumerate() {
            if j == k {
                continue;
            }
            sca *= *x_j - x_k;
        }
        sca = sca.inverse().unwrap();
        sca_inverse.push(sca); // sca_inverse = [ 1/((a-b)(a-c)), 1/((b-a)(b-c)), 1/((c-a)(c-b)) ]
    }
    sca_inverse
}

/// 形式导数：若 p(X)=Σ c_i X^i，则 p'(X)=Σ i*c_i X^{i-1}
fn formal_derivative<F: Field>(p: &DensePolynomial<F>) -> DensePolynomial<F> {
    let n = p.coeffs.len();
    if n <= 1 {
        return DensePolynomial::from_coefficients_vec(vec![F::zero()]);
    }
    let mut d = Vec::with_capacity(n - 1);
    for i in 1..n {
        d.push(p.coeffs[i] * F::from(i as u64));
    }
    DensePolynomial::from_coefficients_vec(d)
}

//更快的计算sca_inverse的方法
pub fn parallel_compute_sca_inverse<E: Pairing + Sync>(
    eval_points: &[E::ScalarField],
) -> Vec<E::ScalarField>
where
    E::ScalarField: Field + Send + Sync,
{
    if eval_points.is_empty() {
        return vec![];
    }

    // 构造 Z(X) = ∏ (X - x_i)
    // 1) Z(X) = ∏ (X - x_i)  —— 并行乘积（平衡 reduce）
    let z = eval_points
        .par_iter()
        .map(|&x| DensePolynomial::from_coefficients_vec(vec![-x, E::ScalarField::one()]))
        .reduce(
            || DensePolynomial::from_coefficients_vec(vec![E::ScalarField::one()]),
            |a, b| a.mul(&b),
        );
    // Z'(X)
    let z_der = formal_derivative(&z);

    // 3) 并行评估所有 Z'(x_j)
    let mut denoms: Vec<E::ScalarField> = eval_points
        .par_iter()
        .map(|&x| z_der.evaluate(&x))
        .collect();

    // 4) 处理重复点：若存在 Z'(x_j)=0，按你原先语义直接报错（也可改为 Result 返回）
    if denoms.iter().any(|d| d.is_zero()) {
        panic!("duplicate x_j makes denom=0");
    }

    // 5) 一次性批量求逆（O(n) 乘法 + 1 次 inverse）
    ark_ff::batch_inversion(&mut denoms);

    denoms
}

/// 计算未归一化的拉格朗日基多项式集合
///
/// 对于给定的插值点集合 `eval_points`，计算每个点对应的未归一化基多项式：
/// ```math
/// \tilde{\mathcal{L}}_j(X) = \prod_{\substack{k=0 \\ k \neq j}}^{n-1} (X - x_k)
/// ```
pub fn compute_lagrange_basis<E: Pairing>(
    eval_points: &[E::ScalarField],
) -> Vec<DensePolynomial<E::ScalarField>> {
    let mut lang = Vec::new();
    for (j, _x_j) in eval_points.iter().enumerate() {
        let mut l_poly = DensePolynomial::from_coefficients_vec(vec![E::ScalarField::one()]);
        for (k, x_k) in eval_points.iter().enumerate() {
            if j == k {
                continue;
            }
            let tmp_poly =
                DensePolynomial::from_coefficients_vec(vec![-(*x_k), E::ScalarField::one()]); //参考这个 （X-x_{k}）, 参考逆运算，搞成逆的形式
            l_poly = l_poly.mul(&tmp_poly);
        }
        lang.push(l_poly); // lang = [ (X-b)(X-c), (X-a)(X-c), (X-a)(X-b) ]
    }
    lang
}

// Z(X) / (X - a) 的综合除法（只要商，不要余数）
fn divide_by_linear<F: Field + Copy>(z: &DensePolynomial<F>, a: F) -> DensePolynomial<F> {
    let len = z.coeffs.len();
    if len <= 1 {
        return DensePolynomial::from_coefficients_vec(vec![F::zero()]);
    }
    let c = &z.coeffs; // c[0]..c[n], 升幂
    let mut q = vec![F::zero(); len - 1]; // 商度数 n-1
    q[len - 2] = c[len - 1]; // 最高次系数
    for i in (0..=len - 3).rev() {
        // q[i] = c[i+1] + a * q[i+1]
        q[i] = c[i + 1] + q[i + 1] * a;
    }
    DensePolynomial::from_coefficients_vec(q)
}

// 计算未归一化的拉格朗日基多项式集合
// 预分配+并行
pub fn parallel_compute_lagrange_basis<E: Pairing + Sync>(
    xs: &[E::ScalarField],
) -> Vec<DensePolynomial<E::ScalarField>>
where
    E::ScalarField: Field + Send + Sync + Copy,
{
    if xs.is_empty() {
        return vec![];
    }

    // 1) 并行构造 Z(X) = ∏ (X - x_i)
    let one = E::ScalarField::one();
    let z = xs
        .par_iter()
        .map(|&x| DensePolynomial::from_coefficients_vec(vec![-x, one]))
        .reduce(
            || DensePolynomial::from_coefficients_vec(vec![one]),
            |a, b| a.mul(&b),
        );

    // 2) 并行对每个 j 做一次线性除法：Z(X)/(X - x_j)
    xs.par_iter().map(|&xj| divide_by_linear(&z, xj)).collect()
}

// 计算未归一化的拉格朗日基多项式集合
// 预分配+并行 旧版本
pub fn parallel_compute_lagrange_basis_old<E: Pairing + Sync>(
    eval_points: &[E::ScalarField],
) -> Vec<DensePolynomial<E::ScalarField>>
where
    E::ScalarField: Send + Sync,
{
    eval_points
        .par_iter()
        .enumerate()
        .map(|(j, _)| {
            let mut poly = DensePolynomial::from_coefficients_vec(vec![E::ScalarField::one()]);
            for (k, x_k) in eval_points.iter().enumerate() {
                if j != k {
                    let factor = DensePolynomial::from_coefficients_vec(vec![
                        -(*x_k),
                        E::ScalarField::one(),
                    ]);
                    poly = poly.mul(&factor);
                }
            }
            poly
        })
        .collect()
}

//拉格朗日插值的计算方法
pub fn interpolate_poly<E: Pairing>(
    eval_points: &[E::ScalarField],           // i
    evals: &[E::ScalarField],                 // y_{i}, 这个需要计算，可以在计算中知道。
    sca_inverse: &[E::ScalarField], // sca_inverse = [ 1/((a-b)(a-c)), 1/((b-a)(b-c)), 1/((c-a)(c-b)) ]
    lang: &[DensePolynomial<E::ScalarField>], // lang = [ (X-b)(X-c), (X-a)(X-c), (X-a)(X-b) ]
) -> DensePolynomial<E::ScalarField> {
    let mut res = DensePolynomial::from_coefficients_vec(vec![E::ScalarField::zero()]);
    for (j, (_x_j, y_j)) in eval_points.iter().zip(evals.iter()).enumerate() {
        let l_poly = lang[j].clone().mul(sca_inverse[j] * y_j);
        res = (&res).add(&l_poly);
    }
    res
}

//并行拉格朗日插值的计算方法
pub fn parallel_interpolate_poly_old<E: Pairing + Sync>(
    eval_points: &[E::ScalarField],
    evals: &[E::ScalarField],                 // y_{i}
    sca_inverse: &[E::ScalarField], // sca_inverse = [ 1/((a-b)(a-c)), 1/((b-a)(b-c)), 1/((c-a)(c-b)) ]
    lang: &[DensePolynomial<E::ScalarField>], // lang = [ (X-b)(X-c), (X-a)(X-c), (X-a)(X-b) ]
) -> (
    DensePolynomial<E::ScalarField>,
    Vec<DensePolynomial<E::ScalarField>>,
)
where
    E: Pairing + Sync,
    E::ScalarField: Send + Sync + Field,
{
    //预检查输入长度一致性
    assert_eq!(eval_points.len(), evals.len());
    assert_eq!(eval_points.len(), sca_inverse.len());
    assert_eq!(eval_points.len(), lang.len());
    if eval_points.is_empty() {
        return (DensePolynomial::zero(), Vec::new());
    }
    // 并行计算各项多项式
    let terms: Vec<_> = (0..eval_points.len())
        .into_par_iter() // 转为并行迭代器
        .map(|j| {
            // 每个线程计算自己的项: L_j(X) * (y_j / denominator_j)
            lang[j].clone().mul(sca_inverse[j] * evals[j])
        })
        .collect();

    // 归约求和（并行版本）
    let term = terms
        .par_iter()
        .fold(
            || DensePolynomial::zero(),
            |mut acc, poly| {
                acc += poly;
                acc
            },
        )
        .reduce(
            || DensePolynomial::zero(),
            |mut a, b| {
                a += &b;
                a
            },
        );
    (term, terms)
}

// 标量缩放
#[inline]
fn scale_poly<F: Field + Copy>(p: &DensePolynomial<F>, s: F) -> DensePolynomial<F> {
    let mut coeffs = p.coeffs.clone();
    for c in &mut coeffs {
        *c *= s;
    }
    DensePolynomial::from_coefficients_vec(coeffs)
}

pub fn parallel_interpolate_poly<E: Pairing + Sync>(
    eval_points: &[E::ScalarField],           // 这里用于并行校验
    evals: &[E::ScalarField],                 // y_i
    sca_inverse: &[E::ScalarField],           // inv Z'(x_i)
    lang: &[DensePolynomial<E::ScalarField>], // Z(X)/(X - x_i)
) -> (
    DensePolynomial<E::ScalarField>,
    Vec<DensePolynomial<E::ScalarField>>,
)
where
    E::ScalarField: Field + Send + Sync + Copy + PartialEq,
{
    let n = evals.len();
    assert_eq!(n, sca_inverse.len());
    assert_eq!(n, lang.len());
    assert_eq!(n, eval_points.len());
    if n == 0 {
        return (DensePolynomial::zero(), Vec::new());
    }

    // 并行计算每一项：L_i(X)*y_i = [Z/(X-x_i)] * (inv Z'(x_i) * y_i)
    let terms: Vec<DensePolynomial<E::ScalarField>> = (0..n)
        .into_par_iter()
        .map(|i| scale_poly(&lang[i], sca_inverse[i] * evals[i]))
        .collect();

    // 并行求和得到最终插值多项式
    let poly = terms.par_iter().cloned().reduce(
        || DensePolynomial::zero(),
        |mut a, b| {
            a += &b;
            a
        },
    );

    // —— 用到了 eval_points：并行校验 P(x_i) == y_i
    #[cfg(debug_assertions)]
    {
        let ok = eval_points
            .par_iter()
            .zip(evals.par_iter())
            .all(|(x, y)| poly.evaluate(x) == *y);
        debug_assert!(ok, "interpolation check failed: P(x_i) != y_i for some i");
    }

    (poly, terms)
}

fn assert_polys_match_point_values<E: Pairing>(
    polys: &[DensePolynomial<E::ScalarField>],
    points: &[E::ScalarField],
    evals: &[E::ScalarField],
) {
    assert_eq!(polys.len(), points.len());
    assert_eq!(points.len(), evals.len());

    for j in 0..points.len() {
        // 自己的点：polys[j](x_j) = y_j
        let at_self = polys[j].evaluate(&points[j]);
        assert_eq!(at_self, evals[j], "polys[{}](x_j) should be y_j", j);

        // 其他点：polys[j](x_k) = 0
        for k in 0..points.len() {
            if k == j {
                continue;
            }
            let at_other = polys[j].evaluate(&points[k]);
            assert_eq!(
                at_other,
                E::ScalarField::zero(),
                "polys[{}](x_{}) should be 0",
                j,
                k
            );
        }
    }
}

//计算u_{i}，利用拉格朗日插值，通用版本
pub fn interpolate_u<E: Pairing>(
    eval_points: &[E::ScalarField],           // i
    sca_inverse: &[E::ScalarField], // sca_inverse = [ 1/((a-b)(a-c)), 1/((b-a)(b-c)), 1/((c-a)(c-b)) ]
    lang: &[DensePolynomial<E::ScalarField>], // lang = [ (X-b)(X-c), (X-a)(X-c), (X-a)(X-b) ]
) -> Vec<DensePolynomial<E::ScalarField>> {
    assert_eq!(eval_points.len(), sca_inverse.len());
    assert_eq!(eval_points.len(), lang.len());

    let n = eval_points.len();
    let mut result = Vec::with_capacity(n);

    for i in 0..n {
        let li_poly = lang[i].clone().mul(sca_inverse[i]);
        let mut li_coeffs = li_poly.coeffs.clone();
        if li_coeffs.is_empty() {
            li_coeffs.push(-E::ScalarField::one());
        } else {
            li_coeffs[0] -= E::ScalarField::one();
        }
        let li_minus1: DensePolynomial<_> = DensePolynomial::from_coefficients_vec(li_coeffs);
        let divisor = DensePolynomial::from_coefficients_vec(vec![
            -eval_points[i],       // -(x_i)
            E::ScalarField::one(), //  + X
        ]);
        // let (quotient, remainder) =
        //     DensePolynomial::divide_with_q_and_r(&li_minus1, &divisor).unwrap();
        let (quotient, remainder) = DenseOrSparsePolynomial::from(li_minus1.clone())
            .divide_with_q_and_r(&DenseOrSparsePolynomial::from(divisor))
            .expect("division should be exact");

        debug_assert!(remainder.is_zero(), "no remainder");

        result.push(quotient);
    }
    result
}

//并行版 interpolate_u
pub fn parallel_interpolate_u_old<E: Pairing + Sync>(
    eval_points: &[E::ScalarField],
    sca_inverse: &[E::ScalarField], // sca_inverse = [ 1/((a-b)(a-c)), 1/((b-a)(b-c)), 1/((c-a)(c-b)) ]
    lang: &[DensePolynomial<E::ScalarField>], // lang = [ (X-b)(X-c), (X-a)(X-c), (X-a)(X-b) ]
) -> Vec<DensePolynomial<E::ScalarField>>
where
    E: Pairing + Sync,
    E::ScalarField: Send + Sync,
{
    assert_eq!(eval_points.len(), sca_inverse.len());
    assert_eq!(eval_points.len(), lang.len());

    (0..eval_points.len())
        .into_par_iter()
        .map(|i| {
            let li_poly = lang[i].clone().mul(sca_inverse[i]);
            let mut li_coeffs = li_poly.coeffs.clone();
            if li_coeffs.is_empty() {
                li_coeffs.push(-E::ScalarField::one());
            } else {
                li_coeffs[0] -= E::ScalarField::one();
            }
            let li_minus1: DensePolynomial<_> = DensePolynomial::from_coefficients_vec(li_coeffs);
            let divisor = DensePolynomial::from_coefficients_vec(vec![
                -eval_points[i],       // -(x_i)
                E::ScalarField::one(), //  + X
            ]);
            let (quotient, remainder) = DenseOrSparsePolynomial::from(li_minus1.clone())
                .divide_with_q_and_r(&DenseOrSparsePolynomial::from(divisor))
                .expect("division should be exact");
            debug_assert!(remainder.is_zero(), "no remainder");
            quotient
        })
        .collect()
}

//并行版 interpolate_u
pub fn parallel_interpolate_u<E: Pairing + Sync>(
    eval_points: &[E::ScalarField],
    sca_inverse: &[E::ScalarField],           // inv Z'(x_i)
    lang: &[DensePolynomial<E::ScalarField>], // Z(X)/(X - x_i)
) -> Vec<DensePolynomial<E::ScalarField>>
where
    E::ScalarField: Field + Send + Sync + Copy,
{
    assert_eq!(eval_points.len(), sca_inverse.len());
    assert_eq!(eval_points.len(), lang.len());

    eval_points
        .par_iter()
        .zip(sca_inverse.par_iter())
        .zip(lang.par_iter())
        .map(|((&xi, &inv), numer)| {
            // 1) ℓ_i(X) = numer * inv   —— 按标量缩放
            let mut coeffs = numer.coeffs.clone();
            for c in &mut coeffs {
                *c *= inv;
            }
            // 2) ℓ_i(X) - 1
            if coeffs.is_empty() {
                coeffs.push(-E::ScalarField::one());
            } else {
                coeffs[0] -= E::ScalarField::one();
            }
            let li_minus1 = DensePolynomial::from_coefficients_vec(coeffs);

            // 3) u_i(X) = (ℓ_i(X) - 1) / (X - x_i) —— 线性综合除法
            divide_by_linear(&li_minus1, xi)
        })
        .collect()
}

//计算L_{i}，利用拉格朗日插值，通用版本
pub fn interpolate_L_old<E: Pairing>(
    sca_inverse: &[E::ScalarField], // sca_inverse = [ 1/((a-b)(a-c)), 1/((b-a)(b-c)), 1/((c-a)(c-b)) ]
    lang: &[DensePolynomial<E::ScalarField>], // lang = [ (X-b)(X-c), (X-a)(X-c), (X-a)(X-b) ]
) -> Vec<DensePolynomial<E::ScalarField>> {
    assert_eq!(sca_inverse.len(), lang.len());

    let mut out = Vec::with_capacity(lang.len());
    for i in 0..lang.len() {
        let inv = sca_inverse[i];
        let mut coeffs = lang[i].coeffs.clone();
        for c in &mut coeffs {
            *c *= inv;
        }
        out.push(DensePolynomial::from_coefficients_vec(coeffs));
    }
    out
}

//计算L_{i}，利用拉格朗日插值，并行版本
pub fn interpolate_L<E: Pairing + Sync>(
    sca_inverse: &[E::ScalarField],           // inv Z'(x_j)
    lang: &[DensePolynomial<E::ScalarField>], // Z(X)/(X - x_j)
) -> Vec<DensePolynomial<E::ScalarField>>
where
    E::ScalarField: Field + Send + Sync + Copy,
{
    assert_eq!(sca_inverse.len(), lang.len());

    sca_inverse
        .par_iter()
        .zip(lang.par_iter())
        .map(|(&inv, poly)| {
            // 对该 poly 的每个系数乘以 inv
            let coeffs: Vec<E::ScalarField> = poly.coeffs.par_iter().map(|c| *c * inv).collect();
            DensePolynomial::from_coefficients_vec(coeffs)
        })
        .collect()
}

/// The polynomial in \\(\FF\\) that vanishes in all the points `points`.
pub fn vanishing_polynomial<F: Field>(points: &[F]) -> DensePolynomial<F> {
    let one = DensePolynomial::from_coefficients_vec(vec![F::one()]);
    points
        .iter()
        .map(|&point| DensePolynomial::from_coefficients_vec(vec![-point, F::one()]))
        .fold(one, |x, y| x.naive_mul(&y))
}

#[test]
fn test_vanishing_polynomial() {
    use crate::misc::evaluate_le;
    use ark_bls12_381::Fr as F;
    use ark_ff::Zero;

    let points = [F::from(10), F::from(5), F::from(13)];
    let zeros = vanishing_polynomial(&points);
    assert_eq!(evaluate_le(&zeros, &points[0]), F::zero());
    assert_eq!(evaluate_le(&zeros, &points[1]), F::zero());
    assert_eq!(evaluate_le(&zeros, &points[2]), F::zero());
}

#[test]
fn test_interpolate_u() {
    use ark_bls12_381::{Bls12_381, Fr as F};
    use ark_ff::One;
    use ark_poly::{univariate::DenseOrSparsePolynomial, univariate::DensePolynomial, Polynomial};
    use ark_std::{test_rng, UniformRand};

    //1. 准备测试数据 (3个点)
    let eval_points = vec![F::from(1u64), F::from(2u64), F::from(3u64)];

    //2. 计算 sca_inverse (归一化系数) sca_inverse = [ 1/((a-b)(a-c)), 1/((b-a)(b-c)), 1/((c-a)(c-b)) ]
    let sca_inverse = compute_sca_inverse::<Bls12_381>(&eval_points);
    //3. 计算 lang (未归一化的基多项式) lang = [ (X-b)(X-c), (X-a)(X-c), (X-a)(X-b) ]
    let lang = compute_lagrange_basis::<Bls12_381>(&eval_points);

    // 4. 调用被测函数
    let u_polys = interpolate_u::<Bls12_381>(&eval_points, &sca_inverse, &lang);
    // 5. 验证结果
    assert_eq!(u_polys.len(), eval_points.len());
    for i in 0..eval_points.len() {
        //获取 L_i(X)
        let l_i = &lang[i] * sca_inverse[i];
        //构造 L_i{X}-1
        let mut l_i_minus_1 = l_i.clone();
        l_i_minus_1.coeffs[0] -= F::one(); // L_i(X) - 1

        //构造 （X-x_i）
        let x_minus_xi = DensePolynomial::from_coefficients_vec(vec![
            -eval_points[i], // -x_i
            F::one(),        // + X
        ]);
        // 计算 L_i(X) - 1 = u_i(X) * (X - x_i)
        let reconstructed = &u_polys[i] * &x_minus_xi;

        //验证 L_i(X) - 1 == u_i(X) * (X - x_i)
        assert_eq!(
            l_i_minus_1, reconstructed,
            "erification failed for u_{}(X)",
            i
        );

        //额外验证 u_i(x_i) 的值 (应为 L_i'(x_i))
        let xi: ark_ff::Fp<ark_ff::MontBackend<ark_bls12_381::FrConfig, 4>, 4> = eval_points[i];
        let mut derivative = F::zero();
        for (k, x_k) in eval_points.iter().enumerate() {
            if i == k {
                continue;
            }
            derivative += (xi - x_k).inverse().unwrap();
        }
        assert_eq!(
            u_polys[i].evaluate(&xi),
            derivative,
            "u_{}(x_{}) should equal L_i'(x_{})",
            i,
            i,
            i
        );
    }

    // 代入 X 进行测试
    let mut rng = test_rng();
    for _ in 0..10 {
        let x_rand = F::rand(&mut rng); // 随机生成测试点
        println!("Testing at random point: {:?}", x_rand);
        for i in 0..eval_points.len() {
            if x_rand != eval_points[i] {
                // 避免除以零
                let ui_val = u_polys[i].evaluate(&x_rand); //u_{i}{x_i}
                let li_val = (&lang[i] * sca_inverse[i]).evaluate(&x_rand);
                let expected = (li_val - F::one()) / (x_rand - eval_points[i]);

                assert!(
                    (ui_val - expected).is_zero(),
                    "Failed at X={:?} for u_{}",
                    x_rand,
                    i
                );
            }
        }
    }
}

#[test]
fn test_lagrange_basis() {
    use ark_bls12_381::{Bls12_381, Fr as F};
    use ark_ff::One;
    use ark_poly::{univariate::DenseOrSparsePolynomial, univariate::DensePolynomial, Polynomial};
    use ark_std::{test_rng, UniformRand};

    let eval_points = vec![F::from(1u64), F::from(2u64), F::from(3u64)];
    let lang = compute_lagrange_basis::<Bls12_381>(&eval_points);

    assert_eq!(lang.len(), eval_points.len());
    //验证基多项式性质
    for (j, poly) in lang.iter().enumerate() {
        for (k, x_k) in eval_points.iter().enumerate() {
            let val = poly.evaluate(x_k);
            if j == k {
                assert_ne!(val, F::zero());
            } else {
                assert!(val.is_zero(), "L_{}(x_{}) should be zero", j, k);
            }
        }
    }
    assert_eq!(lang[0].degree(), 2);
    assert_eq!(lang[1].degree(), 2);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bls12_381::{Bls12_381, Fr};
    use ark_ff::{Field, One, UniformRand};
    use ark_poly::{univariate::DensePolynomial, Polynomial};
    use ark_std::test_rng;

    #[test]
    fn tet_parallel_compute_lagrange_basis() {
        let eval_points = vec![Fr::from(1u64), Fr::from(2u64), Fr::from(3u64)];
        let lang = parallel_compute_lagrange_basis::<Bls12_381>(&eval_points);

        assert_eq!(lang.len(), eval_points.len());
        // 验证 L0(x) = (x-2)(x-3)
        let expected_l0 =
            DensePolynomial::from_coefficients_vec(vec![Fr::from(6), -Fr::from(5), Fr::one()]);
        assert_eq!(lang[0], expected_l0);

        // 2. 验证插值性质
        for (j, poly) in lang.iter().enumerate() {
            for (k, x_k) in eval_points.iter().enumerate() {
                let val = poly.evaluate(x_k);
                if j == k {
                    assert_ne!(val, Fr::zero(), "L_{}(x_{}) should not be zero", j, k);
                } else {
                    assert!(val.is_zero(), "L_{}(x_{}) should be zero", j, k);
                }
            }
        }

        // 3. 随机点测试
        let mut rng = test_rng();
        for _ in 0..10 {
            let x_rand = Fr::rand(&mut rng); // 随机生成测试点
            println!("Testing at random point: {:?}", x_rand);
            for (j, poly) in lang.iter().enumerate() {
                if x_rand != eval_points[j] {
                    let li = poly.evaluate(&x_rand);
                    let manual =
                        (x_rand - eval_points[(j + 1) % 3]) * (x_rand - eval_points[(j + 2) % 3]);
                    assert_eq!(li, manual);
                }
            }
        }
    }
    #[test]
    fn test_edge_cases() {
        // 1. 空输入测试
        let empty: Vec<Fr> = vec![];
        let lang_empty = parallel_compute_lagrange_basis::<Bls12_381>(&empty);
        assert!(lang_empty.is_empty());

        // 2. 单点测试
        let single_point = vec![Fr::one()];
        let lang_single = parallel_compute_lagrange_basis::<Bls12_381>(&single_point);
        assert_eq!(lang_single.len(), 1);
        assert_eq!(
            lang_single[0],
            DensePolynomial::from_coefficients_vec(vec![Fr::one()])
        );

        // 3. 重复点测试 (应panic)
        let dup_points = vec![Fr::one(), Fr::one()];
        let result =
            std::panic::catch_unwind(|| parallel_compute_lagrange_basis::<Bls12_381>(&dup_points));
        assert!(result.is_err());
    }

    #[test]
    fn test_against_sequential() {
        let mut rng = test_rng();

        // 生成随机测试点 (10个点)
        let points: Vec<Fr> = (0..10).map(|_| Fr::rand(&mut rng)).collect();

        // 并行计算结果
        let lang_par = parallel_compute_lagrange_basis::<Bls12_381>(&points);

        // 串行计算结果 (用原始compute_lagrange_basis)
        let lang_seq = compute_lagrange_basis::<Bls12_381>(&points);

        // 验证结果一致
        assert_eq!(lang_par.len(), lang_seq.len());
        for (p, s) in lang_par.iter().zip(lang_seq.iter()) {
            assert_eq!(p, s);
        }

        // 验证随机点求值
        for _ in 0..5 {
            let x = Fr::rand(&mut rng);
            for (p, s) in lang_par.iter().zip(lang_seq.iter()) {
                assert_eq!(p.evaluate(&x), s.evaluate(&x));
            }
        }
    }
}

#[test]
fn test_parallel_interpolate_poly() {
    use ark_bls12_381::{Bls12_381, Fr};
    use ark_ff::One;
    use ark_poly::{univariate::DenseOrSparsePolynomial, univariate::DensePolynomial, Polynomial};

    //构造3个点的测试数据
    let points = vec![Fr::from(1u64), Fr::from(2u64), Fr::from(3u64)];
    let evals = points.clone(); // 这里假设评估值就是点本身

    //预计算
    let sca_inverse = compute_sca_inverse::<Bls12_381>(&points);
    //计算未归一化的拉格朗日基多项式
    // let lang = compute_lagrange_basis::<Bls12_381>(&points);
    //计算并行未归一化的拉格朗日基多项式
    let lang = parallel_compute_lagrange_basis::<Bls12_381>(&points);
    //并行插值
    let (poly, polys) =
        parallel_interpolate_poly::<Bls12_381>(&points, &evals, &sca_inverse, &lang);
    // 4. 正确性验证（应满足 P(x_i) = y_i）
    for (x, y) in points.iter().zip(evals.iter()) {
        assert_eq!(
            poly.evaluate(x),
            *y,
            "Polynomial evaluation at {} should be {}, but got {}",
            x,
            y,
            poly.evaluate(x)
        );
    }

    assert_polys_match_point_values::<Bls12_381>(&polys, &points, &evals);
    // 5. 额外验证插值唯一性
    let line_poly = DensePolynomial::from_coefficients_vec(vec![Fr::zero(), Fr::one()]); // y = x
    let zero_poly = &poly - &line_poly;

    assert!(
        zero_poly.is_zero(),
        "Interpolation should produce exact polynomial y = x"
    );
}
