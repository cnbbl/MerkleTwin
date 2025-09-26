#![allow(dead_code)]

use ark_ff::{FftField, Field, PrimeField};
use ark_poly::domain::DomainCoeff;
use ark_poly::univariate::DensePolynomial;
use ark_poly::{DenseUVPolynomial, EvaluationDomain, GeneralEvaluationDomain, Polynomial};
use ark_std::borrow::Borrow;
use ark_std::ops::Neg;
use ark_std::vec::Vec;

pub(crate) const TENSOR_EXPANSION_LOG: usize = 16;
pub(crate) const TENSOR_EXPANSION: usize = (1 << TENSOR_EXPANSION_LOG) - 1;

pub struct Vector<F: PrimeField> {
    pub v1: DensePolynomial<F>,
    pub v2: DensePolynomial<F>,
}

pub struct Matrix<F: PrimeField> {
    pub m11: DensePolynomial<F>,
    pub m12: DensePolynomial<F>,
    pub m21: DensePolynomial<F>,
    pub m22: DensePolynomial<F>,
}

impl<F: PrimeField> Vector<F> {
    pub fn new(a: &DensePolynomial<F>, b: &DensePolynomial<F>) -> Self {
        return Vector {
            v1: a.clone(),
            v2: b.clone(),
        };
    }
}

impl<F: PrimeField> Matrix<F> {
    pub fn new(
        a: &DensePolynomial<F>,
        b: &DensePolynomial<F>,
        c: &DensePolynomial<F>,
        d: &DensePolynomial<F>,
    ) -> Self {
        return Matrix {
            m11: a.clone(),
            m12: b.clone(),
            m21: c.clone(),
            m22: d.clone(),
        };
    }

    pub fn time_matrix(&self, b: &Matrix<F>) -> Matrix<F> {
        return Matrix {
            m11: multiply_poly(&self.m11, &b.m11) + multiply_poly(&self.m12, &b.m21),
            m12: multiply_poly(&self.m11, &b.m12) + multiply_poly(&self.m12, &b.m22),
            m21: multiply_poly(&self.m21, &b.m11) + multiply_poly(&self.m22, &b.m21),
            m22: multiply_poly(&self.m21, &b.m12) + multiply_poly(&self.m22, &b.m22),
        };
    }

    pub fn time_vector(&self, v: &Vector<F>) -> Vector<F> {
        return Vector {
            v1: multiply_poly(&self.m11, &v.v1) + multiply_poly(&self.m12, &v.v2),
            v2: multiply_poly(&self.m21, &v.v1) + multiply_poly(&self.m22, &v.v2),
        };
    }
}

/// Return a string will all the feature tags enabled so far.
pub(crate) fn _features_enabled() -> ark_std::string::String {
    let parallel_enabled = if cfg!(feature = "parallel") {
        "parallel"
    } else {
        ""
    };
    let asm_enabled = if cfg!(feature = "asm") { "asm" } else { "" };
    [parallel_enabled, asm_enabled].join(", ")
}

/// Given the slice `v` as input,
/// return a slice of length `v.len()-1` with all elements of `v` but the last.
pub fn strip_last<T>(v: &[T]) -> &[T] {
    v.split_last().map(|(_, x)| x).unwrap_or(&[])
}

/// Return ceil(x / y).
#[inline]
pub fn ceil_div(x: usize, y: usize) -> usize {
    // XXX. warning: this expression can overflow.
    (x + y - 1) / y
}

/// Compute a linear combination of the polynomials `polynomials` with the given challenges.
pub fn linear_combination<F: Field, PP>(polynomials: &[PP], challenges: &[F]) -> Option<Vec<F>>
where
    PP: Borrow<Vec<F>>,
{
    polynomials
        .iter()
        .zip(challenges.iter())
        .map(|(p, &c)| &DensePolynomial::from_coefficients_vec(p.borrow().to_vec()) * c)
        .reduce(|x, y| x + y)?
        .coeffs
        .into()
}

/// Helper function for folding single polynomial.
#[inline]
pub(crate) fn fold_polynomial<F: Field>(f: &[F], r: F) -> Vec<F> {
    f.chunks(2)
        .map(|pair| pair[0] + r * pair.get(1).unwrap_or(&F::zero()))
        .collect()
}

/// Return a vector of length `len` containing the consecutive powers of element.
pub(crate) fn powers<F: Field>(element: F, len: usize) -> Vec<F> {
    let mut powers = vec![F::one(); len];
    for i in 1..len {
        powers[i] = element * powers[i - 1];
    }
    powers
}

/// Return a vector of length `len` containing the 2^j-th powers of element.
pub(crate) fn powers2<F: Field>(element: F, len: usize) -> Vec<F> {
    let mut powers = vec![F::one(); len];
    if len > 0 {
        powers[0] = element;
    }
    for i in 1..len {
        powers[i] = powers[i - 1].square();
    }
    powers
}

/// The elements of a matrix stream.
#[derive(Clone, Copy, Eq, PartialEq, Debug)]
pub enum MatrixElement<T> {
    /// A matrix element.
    Element((T, usize)),
    /// A new line in the matrix stream.
    EOL,
}

impl<T> MatrixElement<T> {
    /// Return `true` is the current element is indicating a new line,
    /// `false` otherwise.
    pub fn is_eol(&self) -> bool {
        match self {
            Self::EOL => true,
            Self::Element(_) => false,
        }
    }
}

/// Given a sparse matrix `matrix` and a vector `z`, compute `matrix * z`.
pub fn product_matrix_vector<F: Field>(matrix: &[Vec<(F, usize)>], z: &[F]) -> Vec<F> {
    let inner_prod_fn = |row: &[(F, usize)]| {
        let mut acc = F::zero();
        for &(ref coeff, i) in row {
            acc += if coeff.is_one() { z[i] } else { z[i] * coeff };
        }
        acc
    };

    matrix.iter().map(|row| inner_prod_fn(row)).collect()
}

/// Given a vector `z` and a sparse matrix `matrix`, compute `z * matrix`.
#[allow(unused)]
pub fn product_vector_matrix<F: Field>(z: &[F], matrix: &[Vec<(F, usize)>]) -> Vec<F> {
    let mut res = vec![F::zero(); z.len()];
    for (row_index, row) in matrix.iter().enumerate() {
        for &(ref coeff, i) in row {
            res[i] += if coeff.is_one() {
                z[row_index]
            } else {
                z[row_index] * coeff
            };
        }
    }

    res
}

/// Given as input `elements`, an array of field elements
/// \\(\rho_0, \dots, \rho_{n-1}\\)
/// compute the tensor product
/// \\( \otimes_j (1, \rho_j )\\)
pub fn tensor<F: Field>(elements: &[F]) -> Vec<F> {
    assert!(!elements.is_empty());
    let mut tensor = vec![F::one(); 1 << elements.len()];
    let mut elements_iterator = elements.iter().enumerate();

    tensor[1] = *elements_iterator
        .next()
        .expect("Expecting at lest one element in the tensor product.")
        .1;
    // guaranteed to have at least one element.

    for (i, element) in elements_iterator {
        for j in 0..1 << i {
            tensor[(1 << i) + j] = tensor[j] * element;
        }
    }
    tensor
}

pub(crate) type PartialTensor<F> = Vec<Vec<F>>;

/// Partially expand the tensor product
/// \\(\otimes (1, \rho_j)\\)
/// XXX TODO: This function is pub(crate) as in a previous version of this library,
/// Iterable: Copy and hence couldn't store vectors itself.
/// This is not anymore the case thus it can be moved inside init.
pub fn expand_tensor<F: Field>(elements: &[F]) -> PartialTensor<F> {
    // expected_len = ceil(tensor_len / N)
    let expected_len = ceil_div(elements.len(), TENSOR_EXPANSION_LOG);
    let mut expanded_tensor = Vec::with_capacity(expected_len);

    for i in 0..expected_len {
        let mut got = if (i + 1) * TENSOR_EXPANSION_LOG <= elements.len() {
            tensor(&elements[i * TENSOR_EXPANSION_LOG..(i + 1) * TENSOR_EXPANSION_LOG])
        } else {
            tensor(&elements[i * TENSOR_EXPANSION_LOG..])
        };
        // remove the first element (1) that is the tensor with no element.
        got.remove(0);
        expanded_tensor.push(got);
    }

    expanded_tensor
}

/// Polynomial evaluation, assuming that the
/// coeffients are in big-endian.
#[inline]
pub fn evaluate_be<I, F>(polynomial: I, x: &F) -> F
where
    F: Field,
    I: IntoIterator,
    I::Item: Borrow<F>,
{
    polynomial
        .into_iter()
        .fold(F::zero(), |previous, c| previous * x + c.borrow())
}

/// Polynomial evaluation, assuming that the
/// coefficients are in little-endian.
#[inline]
pub fn evaluate_le<F>(polynomial: &[F], x: &F) -> F
where
    F: Field,
{
    evaluate_be(polynomial.iter().rev(), x)
}

#[inline]
pub fn multiply_poly<F>(
    p: &DensePolynomial<F>,
    q: &DensePolynomial<F>,
    // domain: &GeneralEvaluationDomain<F>,
) -> DensePolynomial<F>
where
    F: PrimeField,
{
    if q.len() == 1 && q[0] == F::one() {
        return p.clone();
    }
    if p.len() == 1 && p[0] == F::one() {
        return q.clone();
    }
    if is_zeropoly(&p) || is_zeropoly(&q) {
        return DensePolynomial::from_coefficients_slice(&[F::zero()]);
    }
    let domain = GeneralEvaluationDomain::<F>::new(p.coeffs.len() + q.coeffs.len()).unwrap();
    let p_eval = domain.fft(&p);
    let q_eval = domain.fft(&q);
    let mut res_eval = Vec::new();
    for (pc, qc) in p_eval.iter().zip(q_eval.iter()) {
        res_eval.push(*pc * qc)
    }
    DensePolynomial::from_coefficients_vec(domain.ifft(&res_eval))
}

#[inline]
pub fn reverse_poly<F>(p: &DensePolynomial<F>) -> DensePolynomial<F>
where
    F: PrimeField,
{
    let mut tmp = p.coeffs.clone();
    tmp.reverse();
    DensePolynomial::from_coefficients_vec(tmp)
}

#[inline]
pub fn chunk_poly<F>(p: &DensePolynomial<F>, n: usize) -> DensePolynomial<F>
where
    F: PrimeField,
{
    if p.len() < n {
        return p.clone();
    }
    let tmp = p.coeffs.clone();
    DensePolynomial::from_coefficients_slice(&tmp[0..n])
}

#[inline]
pub fn reverse_chunk_poly<F>(p: &DensePolynomial<F>, n: usize) -> DensePolynomial<F>
where
    F: PrimeField,
{
    if p.len() <= n {
        return DensePolynomial::from_coefficients_vec(vec![F::zero()]);
    }
    let tmp = p.coeffs.clone();
    DensePolynomial::from_coefficients_slice(&tmp[n..p.len()])
}

#[inline]
pub fn inverse_poly<F>(p: &DensePolynomial<F>, n: usize) -> DensePolynomial<F>
where
    F: PrimeField,
{
    if n == 1 {
        return DensePolynomial::from_coefficients_vec(vec![p[0].inverse().unwrap()]);
    }
    let inv = inverse_poly(&p, (n + 1) / 2);
    let mut t1 = chunk_poly(&multiply_poly(&p, &inv), n);
    for i in 0..t1.len() {
        t1[i] = -t1[i];
    }
    t1[0] = t1[0] + F::one().double();
    let t2 = chunk_poly(&multiply_poly(&inv, &t1), n);

    t2
}

#[inline]
pub fn divide_poly<F>(
    p: &DensePolynomial<F>,
    q: &DensePolynomial<F>,
) -> (DensePolynomial<F>, DensePolynomial<F>)
where
    F: PrimeField,
{
    // if p.len() < q.len() {
    //     println!("{} {}", p.len(), q.len());
    // }
    assert!(p.len() >= q.len());
    assert!(q.len() != 0);
    if q.len() == 1 && q[0] == F::one() {
        return (
            p.clone(),
            DensePolynomial::from_coefficients_vec(vec![F::zero()]),
        );
    }
    // println!("{} {}", p.len(), q.len());
    let n = p.len() - 1;
    let m = q.len() - 1;
    let p_reverse = reverse_poly(&p);
    let q_reverse = reverse_poly(&q);
    let q_reverse_inv = inverse_poly(&q_reverse, n - m + 1);
    let d_reverse = chunk_poly(&multiply_poly(&p_reverse, &q_reverse_inv), n - m + 1);
    let d = reverse_poly(&d_reverse);

    let d_q = multiply_poly(&d, &q);
    let mut r = Vec::new();
    assert_eq!(n + 1, d_q.len());
    for i in 0..n + 1 {
        r.push(p[i] - d_q[i]);
    }
    (d, DensePolynomial::from_coefficients_vec(r))
}
#[inline]
pub fn minus_poly<F>(p: &DensePolynomial<F>, q: &DensePolynomial<F>) -> DensePolynomial<F>
where
    F: PrimeField,
{
    let mut res = Vec::new();
    if p.len() >= q.len() {
        for i in 0..q.len() {
            res.push(p[i] - q[i])
        }
        for i in q.len()..p.len() {
            res.push(p[i]);
        }
    } else {
        for i in 0..p.len() {
            res.push(p[i] - q[i])
        }
        for i in p.len()..q.len() {
            res.push(-q[i]);
        }
    }
    DensePolynomial::from_coefficients_vec(res)
}

#[inline]
pub fn naive_exgcd<F>(
    p: &DensePolynomial<F>,
    q: &DensePolynomial<F>,
) -> (DensePolynomial<F>, DensePolynomial<F>)
where
    F: PrimeField,
{
    if p.len() < q.len() {
        return naive_exgcd(&q, &p);
    }
    // println!("{} {}", p.len(), q.len());
    if q.len() == 1 {
        let mut tmp = p.coeffs.clone();
        let inv = q[0].inverse().unwrap();
        for i in 0..tmp.len() {
            tmp[i] = -tmp[i] * inv
        }
        tmp[0] += inv;
        // {
        //     let x = F::from(99 as u64);
        //     let r = DensePolynomial::from_coefficients_vec(tmp.clone());
        //     assert_eq!(
        //         evaluate_le(&p, &x) + evaluate_le(&q, &x) * evaluate_le(&r, &x),
        //         F::one()
        //     );
        // }
        return (
            DensePolynomial::from_coefficients_vec(vec![F::one()]),
            DensePolynomial::from_coefficients_vec(tmp),
        );
    }
    if is_zeropoly(&q) {
        return (
            DensePolynomial::from_coefficients_vec(vec![F::one()]),
            DensePolynomial::from_coefficients_vec(vec![F::zero()]),
        );
    }
    let (d, r) = divide_poly(&p, &q);
    let (x, y) = naive_exgcd(&q, &r);
    let d_y = multiply_poly(&d, &y);
    let t = minus_poly(&x, &d_y);
    (y, t)
}

#[inline]
pub fn naive_gcd<F>(p: &DensePolynomial<F>, q: &DensePolynomial<F>) -> DensePolynomial<F>
where
    F: PrimeField,
{
    let (s, t) = naive_exgcd(&p, &q);
    return multiply_poly(&s, &p) + multiply_poly(&t, &q);
}

#[inline]
pub fn is_zeropoly<F>(p: &DensePolynomial<F>) -> bool
where
    F: PrimeField,
{
    return p.len() == 0;
    // return p.len() == 1 && p[0] == F::zero();
}

#[inline]
pub fn high_find<F>(p: &DensePolynomial<F>, q: &DensePolynomial<F>) -> Matrix<F>
where
    F: PrimeField,
{
    // println!("{} {}", p.len(), q.len());
    let deg = p.degree();
    let mid = (deg + 1) / 2;
    if q.degree() < mid || is_zeropoly(&q) || p.len() == 1 {
        return Matrix::new(
            &DensePolynomial::from_coefficients_vec(vec![F::one()]),
            &DensePolynomial::from_coefficients_vec(vec![F::zero()]),
            &DensePolynomial::from_coefficients_vec(vec![F::zero()]),
            &DensePolynomial::from_coefficients_vec(vec![F::one()]),
        );
    }
    let p_high = reverse_chunk_poly(&p, mid);
    let q_high = reverse_chunk_poly(&q, mid);
    // println!("mid {}", mid);
    let m1 = high_find(&p_high, &q_high);
    // println!("finish");
    let res = m1.time_vector(&Vector::new(&p, &q));
    if is_zeropoly(&res.v2) {
        return m1;
    }
    let (quo, rem) = divide_poly(&res.v1, &res.v2);
    if is_zeropoly(&rem) {
        let m2 = Matrix::new(
            &DensePolynomial::from_coefficients_vec(vec![F::zero()]),
            &DensePolynomial::from_coefficients_vec(vec![F::one()]),
            &DensePolynomial::from_coefficients_vec(vec![F::one()]),
            &quo.neg(),
        );
        return m2.time_matrix(&m1);
    }
    let v = DensePolynomial::from_coefficients_vec(vec![rem
        .coeffs()
        .last()
        .unwrap()
        .inverse()
        .unwrap()]);
    let rem_bar = multiply_poly(&rem, &v);
    let m2 = Matrix::new(
        &DensePolynomial::from_coefficients_vec(vec![F::zero()]),
        &DensePolynomial::from_coefficients_vec(vec![F::one()]),
        &v,
        &multiply_poly(&v, &quo).neg(),
    );
    let ell = 2 * mid - res.v2.degree();
    let s_high = reverse_chunk_poly(&res.v2, ell);
    let r_high = reverse_chunk_poly(&rem_bar, ell);
    let m3 = high_find(&s_high, &r_high);
    return m3.time_matrix(&m2.time_matrix(&m1));
}

#[inline]
pub fn find<F>(p: &DensePolynomial<F>, q: &DensePolynomial<F>) -> Matrix<F>
where
    F: PrimeField,
{
    // println!("{} {}", p.len(), q.len());
    let m1 = high_find(&p, &q);
    let res = m1.time_vector(&Vector::new(&p, &q));
    if is_zeropoly(&res.v2) {
        return m1;
    }
    let (quo, rem) = divide_poly(&res.v1, &res.v2);
    if is_zeropoly(&rem) {
        let m2 = Matrix::new(
            &DensePolynomial::from_coefficients_vec(vec![F::zero()]),
            &DensePolynomial::from_coefficients_vec(vec![F::one()]),
            &DensePolynomial::from_coefficients_vec(vec![F::one()]),
            &quo.neg(),
        );
        return m2.time_matrix(&m1);
    }
    let v = DensePolynomial::from_coefficients_vec(vec![rem
        .coeffs()
        .last()
        .unwrap()
        .inverse()
        .unwrap()]);
    let m2 = Matrix::new(
        &DensePolynomial::from_coefficients_vec(vec![F::zero()]),
        &DensePolynomial::from_coefficients_vec(vec![F::one()]),
        &v,
        &multiply_poly(&v, &quo).neg(),
    );
    let rem_bar = multiply_poly(&rem, &v);
    let m3 = find(&res.v2, &rem_bar);
    return m3.time_matrix(&m2).time_matrix(&m1);
}

#[inline]
pub fn exgcd<F>(
    p: &DensePolynomial<F>,
    q: &DensePolynomial<F>,
) -> (DensePolynomial<F>, DensePolynomial<F>)
where
    F: PrimeField,
{
    if p.len() < q.len() {
        let (t, s) = exgcd(&q, &p);
        return (s, t);
    } else {
        let m = find(&p, &q);
        return (m.m11, m.m12);
    }
}

/// Return the hadamard product of `lhs` and `rhs`.
/// # Panics
// If the length of `lhs` is different from `rhs`.
#[inline]
pub fn hadamard_g1<T: DomainCoeff<F>, F: FftField>(lhs: &[T], rhs: &[F]) -> Vec<T> {
    assert_eq!(lhs.len(), rhs.len());
    // hadamard_unsafe(lhs, rhs)
    let mut z = lhs.to_vec();
    for i in 0..lhs.len() {
        z[i].mul_assign(rhs[i]);
    }
    z
}

/// Return the hadamard product of `lhs` and `rhs`.
/// # Panics
// If the length of `lhs` is different from `rhs`.
#[inline]
pub fn hadamard<F: Field>(lhs: &[F], rhs: &[F]) -> Vec<F> {
    assert_eq!(lhs.len(), rhs.len());
    hadamard_unsafe(lhs, rhs)
}

/// Return the inner product of `lhs` with `rhs`.
///
/// # Panics
/// If the length of `lhs` and `rhs` are different.
#[inline]
pub fn ip<F: Field>(lhs: &[F], rhs: &[F]) -> F {
    assert_eq!(lhs.len(), rhs.len());
    ip_unsafe(lhs.iter(), rhs.iter())
}

pub(crate) fn hadamard_unsafe<F: Field, I, J>(lhs: I, rhs: J) -> Vec<F>
where
    I: IntoIterator,
    J: IntoIterator,
    I::Item: Borrow<F>,
    J::Item: Borrow<F>,
{
    lhs.into_iter()
        .zip(rhs)
        .map(|(x, y)| *x.borrow() * y.borrow())
        .collect()
}

/// Return the inner product of two iterators `lhs` and `rhs`,
/// assuming that the elements have the same length.
pub(crate) fn ip_unsafe<F: Field, I, J>(lhs: I, rhs: J) -> F
where
    I: IntoIterator,
    J: IntoIterator,
    I::Item: Borrow<F>,
    J::Item: Borrow<F>,
{
    lhs.into_iter()
        .zip(rhs)
        .map(|(x, y)| *x.borrow() * y.borrow())
        .sum()
}

/// Efficient evluation for polynomials of the form:
/// \\[
/// f(x) = \sum_{i = (b_0, \dots, b_n)} x^i \prod_j \text{elements}_j^{b_j}
/// \\]
#[inline]
pub fn evaluate_tensor_poly<F: Field>(elements: &[F], x: F) -> F {
    let mut res = F::one();
    let mut s = x;
    for i in 0..elements.len() {
        let tmp = F::one() + elements[i] * s;
        res *= tmp;
        s = s.square();
    }
    res
}

/// Efficient evaluation for polynomials of the form:
/// 1 + rx x + rx^2 x^2 + rx^3 x^3 + rx^4 x^4 + ... + n rx^n.
#[inline]
pub fn evaluate_geometric_poly<F: Field>(rx: F, n: usize) -> F {
    (rx.pow(&[n as u64]) - F::one()) / (rx - F::one())
}

/// Efficient evaluation for polynomials of the form:
/// 0 + x + 2 x^2 + 3 x^3 + 4 x^4 + 5 x^5 + .. + n x^n.
#[inline]
pub fn evaluate_index_poly<F: Field>(x: F, n: usize) -> F {
    assert_ne!(F::one(), x);
    let x1 = F::one() - x;
    let x_n = x.pow(&[(n - 1) as u64]);
    x * (F::one() - x_n) / x1.square() - F::from((n - 1) as u64) * x_n * x / x1
}

#[test]
fn test_linear_combination() {
    use ark_bls12_381::Fr;

    let polynomials = [
        vec![Fr::from(100), Fr::from(101), Fr::from(102), Fr::from(103)],
        vec![Fr::from(100), Fr::from(100), Fr::from(100), Fr::from(100)],
    ];
    let challenges = [Fr::from(1), Fr::from(10)];
    let got = linear_combination(&polynomials, &challenges);
    let expected = vec![
        Fr::from(1100),
        Fr::from(1101),
        Fr::from(1102),
        Fr::from(1103),
    ];
    assert!(got.is_some());
    assert_eq!(got.unwrap(), expected);
}

#[test]
fn test_evaluate_index_poly() {
    use ark_bls12_381::Fr as F;
    use ark_ff::UniformRand;

    let rng = &mut ark_std::test_rng();
    let x = F::rand(rng);
    let n = 147;
    let index_polynomial = (0..n as u64).map(F::from).collect::<Vec<_>>();

    let got = evaluate_index_poly(x, n);
    let expected = evaluate_le(&index_polynomial, &x);
    assert_eq!(got, expected);
}

#[test]
fn test_inverse_poly() {
    use ark_bls12_381::Fr as F;
    use ark_std::One;

    let _rng = &mut ark_std::test_rng();
    let n = 10;
    let p = (5..n + 5 as u64).map(F::from).collect::<Vec<_>>();
    let p_poly = DensePolynomial::from_coefficients_vec(p);
    let q_poly = inverse_poly(&p_poly, n as usize);

    let res = chunk_poly(&multiply_poly(&p_poly, &q_poly), n as usize);
    assert!(res.len() == 1);
    assert_eq!(F::one(), res[0]);
}

#[test]
fn test_divide_poly() {
    use ark_bls12_381::Fr as F;
    use ark_ff::UniformRand;

    let rng = &mut ark_std::test_rng();
    let n = 10;
    let p = (5..n + 5 as u64).map(F::from).collect::<Vec<_>>();
    let m = 7;
    let q = (15..m + 15 as u64).map(F::from).collect::<Vec<_>>();
    let p_poly = DensePolynomial::from_coefficients_vec(p);
    let q_poly = DensePolynomial::from_coefficients_vec(q);

    let (d, r) = divide_poly(&p_poly, &q_poly);

    let x = F::rand(rng);
    assert_eq!(
        evaluate_le(&p_poly, &x),
        evaluate_le(&d, &x) * evaluate_le(&q_poly, &x) + evaluate_le(&r, &x)
    )
}

#[test]
fn test_exgcd() {
    use crate::kzg::vanishing_polynomial;
    use ark_bls12_381::Fr as F;
    use ark_ff::UniformRand;
    use ark_std::One;

    let rng = &mut ark_std::test_rng();
    let _p = vanishing_polynomial(&[
        F::from(1),
        F::from(88),
        F::from(3),
        F::from(73),
        F::from(7),
        F::from(24),
    ]);
    let _q = vanishing_polynomial(&[
        F::from(2),
        F::from(89),
        F::from(4),
        F::from(78),
        F::from(17),
        F::from(240),
    ]);

    let mut a = Vec::new();
    let mut b = Vec::new();
    for i in 0..1600 {
        a.push(F::from(i));
    }
    for i in 1600..3200 {
        b.push(F::from(i));
    }
    let p = vanishing_polynomial(&a);
    let q = vanishing_polynomial(&b);

    let (d, r) = exgcd(&p, &q);
    // println!("{:?}", p);
    // println!("{:?}", d);
    // println!("{:?}", q);
    // println!("{:?}", r);

    let x = F::rand(rng);
    assert_eq!(
        evaluate_le(&p, &x) * evaluate_le(&d, &x) + evaluate_le(&q, &x) * evaluate_le(&r, &x),
        F::one()
    )
}

#[test]
fn test_high_find() {
    use crate::kzg::vanishing_polynomial;
    use ark_bls12_381::Fr as F;
    use ark_ff::UniformRand;

    let rng = &mut ark_std::test_rng();
    let _p = vanishing_polynomial(&[
        F::from(1),
        F::from(88),
        F::from(3),
        F::from(73),
        F::from(7),
        F::from(24),
    ]);
    let _q = vanishing_polynomial(&[
        F::from(2),
        F::from(89),
        F::from(4),
        F::from(78),
        F::from(17),
        F::from(240),
    ]);

    let mut a = Vec::new();
    let mut b = Vec::new();
    for i in 0..100 {
        a.push(F::from(i));
    }
    for i in 100..200 {
        b.push(F::from(i));
    }
    let p = vanishing_polynomial(&a);
    let q = vanishing_polynomial(&b);

    let m = high_find(&p, &q);
    let v = Vector::new(&p, &q);
    let mv = m.time_vector(&v);

    let (c, d) = (mv.v1, mv.v2);
    assert!(c.degree() >= p.degree() / 2);
    assert!(p.degree() / 2 > d.degree());

    let e1 = naive_gcd(&p, &q);
    let e2 = naive_gcd(&c, &d);

    let x = F::rand(rng);
    assert_eq!(evaluate_le(&e1, &x), evaluate_le(&e2, &x))
}

#[test]
fn test_find() {
    use crate::kzg::vanishing_polynomial;
    use ark_bls12_381::Fr as F;
    use ark_ff::UniformRand;

    let rng = &mut ark_std::test_rng();
    let p = vanishing_polynomial(&[
        F::from(1),
        F::from(88),
        F::from(3),
        F::from(73),
        F::from(7),
        F::from(24),
    ]);
    let q = vanishing_polynomial(&[
        F::from(2),
        F::from(89),
        F::from(4),
        F::from(78),
        F::from(17),
        F::from(240),
    ]);

    // let mut a = Vec::new();
    // let mut b = Vec::new();
    // for i in 1..3000 {
    //     a.push(F::from(i));
    // }
    // for i in 3000..3100 {
    //     b.push(F::from(i));
    // }
    // let p = vanishing_polynomial(&a);
    // let q = vanishing_polynomial(&b);

    let m = find(&p, &q);
    let v = Vector::new(&p, &q);
    let mv = m.time_vector(&v);

    let (c, d) = (mv.v1, mv.v2);
    assert!(is_zeropoly(&d));

    let e = naive_gcd(&p, &q);

    let x = F::rand(rng);
    assert_eq!(evaluate_le(&e, &x), evaluate_le(&c, &x));

    let r = multiply_poly(&m.m11, &p) + multiply_poly(&m.m12, &q);
    // println!("{:?}", m.m11);
    // println!("{:?}", m.m12);
    assert_eq!(evaluate_le(&e, &x), evaluate_le(&r, &x));
}

#[test]
fn test_naive_exgcd() {
    use crate::kzg::vanishing_polynomial;
    use ark_bls12_381::Fr as F;
    use ark_ff::UniformRand;
    use ark_std::One;

    let rng = &mut ark_std::test_rng();
    let p = vanishing_polynomial(&[
        F::from(1),
        F::from(88),
        F::from(3),
        F::from(73),
        F::from(7),
        F::from(24),
    ]);
    let q = vanishing_polynomial(&[
        F::from(2),
        F::from(89),
        F::from(4),
        F::from(78),
        F::from(17),
        F::from(240),
    ]);

    let (d, r) = naive_exgcd(&p, &q);
    // println!("{:?}", p);
    // println!("{:?}", d);
    // println!("{:?}", q);
    // println!("{:?}", r);

    let x = F::rand(rng);
    assert_eq!(
        evaluate_le(&p, &x) * evaluate_le(&d, &x) + evaluate_le(&q, &x) * evaluate_le(&r, &x),
        F::one()
    )
}

#[test]
fn test_naive_gcd() {
    use crate::kzg::vanishing_polynomial;
    use ark_bls12_381::Fr as F;
    use ark_ff::UniformRand;
    use ark_std::One;

    let rng = &mut ark_std::test_rng();
    let p = vanishing_polynomial(&[
        F::from(1),
        F::from(88),
        F::from(3),
        F::from(73),
        F::from(7),
        F::from(24),
    ]);
    let q = vanishing_polynomial(&[
        F::from(2),
        F::from(89),
        F::from(4),
        F::from(78),
        F::from(17),
        F::from(240),
    ]);

    let res = naive_gcd(&p, &q);

    let x = F::rand(rng);
    assert_eq!(evaluate_le(&res, &x), F::one())
}

#[test]
fn test_matrix() {
    use ark_bls12_381::Fr as F;
    use ark_ff::UniformRand;

    let rng = &mut ark_std::test_rng();
    let (a11, a12, a21, a22): (
        DensePolynomial<F>,
        DensePolynomial<F>,
        DensePolynomial<F>,
        DensePolynomial<F>,
    ) = (
        DensePolynomial::rand(10, rng),
        DensePolynomial::rand(10, rng),
        DensePolynomial::rand(10, rng),
        DensePolynomial::rand(10, rng),
    );
    let (b11, b12, b21, b22): (
        DensePolynomial<F>,
        DensePolynomial<F>,
        DensePolynomial<F>,
        DensePolynomial<F>,
    ) = (
        DensePolynomial::rand(10, rng),
        DensePolynomial::rand(10, rng),
        DensePolynomial::rand(10, rng),
        DensePolynomial::rand(10, rng),
    );

    let c11 = multiply_poly(&a11, &b11) + multiply_poly(&a12, &b21);
    let c12 = multiply_poly(&a11, &b12) + multiply_poly(&a12, &b22);
    let c21 = multiply_poly(&a21, &b11) + multiply_poly(&a22, &b21);
    let c22 = multiply_poly(&a21, &b12) + multiply_poly(&a22, &b22);

    let m1 = Matrix::new(&a11, &a12, &a21, &a22);
    let m2 = Matrix::new(&b11, &b12, &b21, &b22);

    let mm = m1.time_matrix(&m2);

    let x = F::rand(rng);
    assert_eq!(evaluate_le(&mm.m11, &x), evaluate_le(&c11, &x));
    assert_eq!(evaluate_le(&mm.m12, &x), evaluate_le(&c12, &x));
    assert_eq!(evaluate_le(&mm.m21, &x), evaluate_le(&c21, &x));
    assert_eq!(evaluate_le(&mm.m22, &x), evaluate_le(&c22, &x));

    let (d1, d2): (DensePolynomial<F>, DensePolynomial<F>) = (
        DensePolynomial::rand(10, rng),
        DensePolynomial::rand(10, rng),
    );
    let e1 = multiply_poly(&a11, &d1) + multiply_poly(&a12, &d2);
    let e2 = multiply_poly(&a21, &d1) + multiply_poly(&a22, &d2);

    let v = Vector::new(&d1, &d2);
    let mv = m1.time_vector(&v);

    let x = F::rand(rng);
    assert_eq!(evaluate_le(&mv.v1, &x), evaluate_le(&e1, &x));
    assert_eq!(evaluate_le(&mv.v2, &x), evaluate_le(&e2, &x));
}
