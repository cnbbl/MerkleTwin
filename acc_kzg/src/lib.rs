use std::ops::Add;

use ark_ec::{pairing::Pairing, AffineRepr, CurveGroup};
use ark_ff::{Field, One, PrimeField, Zero};
use ark_poly::{
    univariate::DensePolynomial, DenseUVPolynomial, EvaluationDomain, GeneralEvaluationDomain,
};
use ark_std::{rand::RngCore, test_rng};

use smtree::{
    error::DecodingError,
    traits::Serializable,
    utils::{bytes_to_usize, usize_to_bytes},
};

pub mod kzg;

use kzg::msm::variable_base::VariableBaseMSM;
use kzg::{Commitment, CommitmentG2, CommitterKey, EvaluationProof, VerifierKey};

pub mod misc;

use misc::{exgcd, multiply_poly};

#[derive(Clone, Debug, Hash, Eq, PartialEq)]
pub struct Accumulator<E: Pairing> {
    pub cm: Commitment<E>,
}

impl<E: Pairing> Serializable for Accumulator<E> {
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();

        let mut cm_bytes = self.cm.serialize();
        vec.append(&mut cm_bytes);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let cm = Commitment::<E>::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = cm {
            return Err(e);
        }
        let cm = cm.unwrap();
        Ok(Self { cm })
    }
}

#[derive(Clone, Debug)]
pub struct Witness<E: Pairing> {
    pub accsg1: Vec<Commitment<E>>,
    pub accsg2: Vec<CommitmentG2<E>>,
}

impl<E: Pairing> PartialEq for Witness<E> {
    fn eq(&self, other: &Self) -> bool {
        if self.accsg1.len() != other.accsg1.len() || self.accsg2.len() != other.accsg2.len() {
            return false;
        }
        for i in 0..self.accsg1.len() {
            if self.accsg1[i] != other.accsg1[i] {
                return false;
            }
        }
        for i in 0..self.accsg2.len() {
            if self.accsg2[i] != other.accsg2[i] {
                return false;
            }
        }
        true
    }
}

impl<E: Pairing> Default for Witness<E> {
    fn default() -> Self {
        Self {
            accsg1: vec![],
            accsg2: vec![],
        }
    }
}

impl<E: Pairing> Serializable for Witness<E> {
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();

        let mut cnt_bytes = usize_to_bytes(self.accsg1.len(), (usize::BITS / 8) as usize);
        vec.append(&mut cnt_bytes);

        for i in 0..self.accsg1.len() {
            let mut acc1_bytes = self.accsg1[i].serialize();
            vec.append(&mut acc1_bytes);
        }

        for i in 0..self.accsg2.len() {
            let mut acc2_bytes = self.accsg2[i].serialize();
            vec.append(&mut acc2_bytes);
        }

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let cnt = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin);
        if let Err(e) = cnt {
            return Err(e);
        }
        let cnt = cnt.unwrap();

        let mut accsg1 = vec![];
        for _i in 0..cnt {
            let acc1 = Commitment::<E>::deserialize_as_a_unit(bytes, begin);
            if let Err(e) = acc1 {
                return Err(e);
            }
            let acc1 = acc1.unwrap();
            accsg1.push(acc1);
        }

        let mut accsg2 = vec![];
        for _i in 0..cnt + 1 {
            let acc2 = CommitmentG2::<E>::deserialize_as_a_unit(bytes, begin);
            if let Err(e) = acc2 {
                return Err(e);
            }
            let acc2 = acc2.unwrap();
            accsg2.push(acc2);
        }

        Ok(Self { accsg1, accsg2 })
    }
}

impl<E: Pairing> Witness<E> {
    fn add_accg1(&mut self, acc: &Commitment<E>) {
        self.accsg1.push(acc.clone());
    }

    fn add_accg2(&mut self, acc: &CommitmentG2<E>) {
        self.accsg2.push(acc.clone());
    }

    fn get_accsg1(&self) -> &Vec<Commitment<E>> {
        &self.accsg1
    }

    fn get_accsg2(&self) -> &Vec<CommitmentG2<E>> {
        &self.accsg2
    }
}

#[derive(Clone, Debug)]
pub struct ProverKey<E: Pairing> {
    pub ck: CommitterKey<E>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MembershipProof<E: Pairing> {
    pub proof: EvaluationProof<E>,
}

impl<E: Pairing> Serializable for MembershipProof<E> {
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();
        let mut bytes = self.proof.serialize();
        vec.append(&mut bytes);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let proof = EvaluationProof::<E>::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = proof {
            return Err(e);
        }
        let proof = proof.unwrap();

        Ok(Self { proof })
    }
}

#[derive(Clone, Debug)]
pub struct NonMembershipProof<E: Pairing> {
    pub proof: EvaluationProof<E>,
    pub eval: E::ScalarField,
}

#[derive(Clone, Debug, PartialEq)]
pub struct UnionOrDisjointProof<E: Pairing> {
    pub cm1: CommitmentG2<E>,
    pub cm2: CommitmentG2<E>,
}

impl<E: Pairing> Serializable for UnionOrDisjointProof<E> {
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();

        let mut acc1_bytes = self.cm1.serialize();
        vec.append(&mut acc1_bytes);

        let mut acc2_bytes = self.cm2.serialize();
        vec.append(&mut acc2_bytes);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let acc1 = CommitmentG2::<E>::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = acc1 {
            return Err(e);
        }
        let acc1 = acc1.unwrap();

        let acc2 = CommitmentG2::<E>::deserialize_as_a_unit(bytes, begin);
        if let Err(e) = acc2 {
            return Err(e);
        }
        let acc2 = acc2.unwrap();

        Ok(Self {
            cm1: acc1,
            cm2: acc2,
        })
    }
}

#[derive(Clone, Debug)]
pub struct MonitorKey<E: Pairing> {
    pub vk: VerifierKey<E>,
}

pub fn setup<E: Pairing>(
    max_set_size: usize,
    rng: &mut impl RngCore,
) -> (ProverKey<E>, MonitorKey<E>) {
    let ck = CommitterKey::<E>::new(max_set_size + 1, max_set_size + 1, rng);
    let vk = VerifierKey::from(&ck);
    (ProverKey { ck }, MonitorKey { vk })
}

pub fn new<E: Pairing>(
    point: &[E::ScalarField],
    pk: &ProverKey<E>,
) -> (Accumulator<E>, DensePolynomial<E::ScalarField>) {
    if point.len() == 0 {
        return (
            Accumulator {
                cm: Commitment {
                    0: pk.ck.powers_of_g[0],
                },
            },
            DensePolynomial::from_coefficients_vec(vec![E::ScalarField::one()]),
        );
    }
    let mut v = vec![Vec::new(); 2];
    for p in point {
        let poly = DensePolynomial::from_coefficients_vec(vec![
            E::ScalarField::zero() - p,
            E::ScalarField::one(),
        ]);
        v[0].push(poly);
    }
    let one = DensePolynomial::from_coefficients_vec(vec![E::ScalarField::one()]);

    let mut e = 0;
    while v[e].len() != 1 {
        // let domain_h = GeneralEvaluationDomain::new(t).unwrap();
        let o = e ^ 1;
        v[o] = v[e]
            .chunks(2)
            .map(|pair| multiply_poly(&pair[0], pair.get(1).unwrap_or(&one)))
            .collect();
        e = o;
    }

    let cm = pk.ck.commit(&v[e][0]);
    let poly = v[e][0].clone();

    (Accumulator { cm }, poly)
}

pub fn new_g2<E: Pairing>(
    point: &[E::ScalarField],
    pk: &ProverKey<E>,
) -> (CommitmentG2<E>, DensePolynomial<E::ScalarField>) {
    if point.len() == 0 {
        return (
            CommitmentG2 {
                0: pk.ck.powers_of_g2[0],
            },
            DensePolynomial::from_coefficients_vec(vec![E::ScalarField::one()]),
        );
    }

    let mut v = vec![Vec::new(); 2];
    for p in point {
        let poly = DensePolynomial::from_coefficients_vec(vec![
            E::ScalarField::zero() - p,
            E::ScalarField::one(),
        ]);
        v[0].push(poly);
    }
    let one = DensePolynomial::from_coefficients_vec(vec![E::ScalarField::one()]);

    let mut e = 0;
    while v[e].len() != 1 {
        // let domain_h = GeneralEvaluationDomain::new(t).unwrap();
        let o = e ^ 1;
        v[o] = v[e]
            .chunks(2)
            .map(|pair| multiply_poly(&pair[0], pair.get(1).unwrap_or(&one)))
            .collect();
        e = o;
    }

    let cm = pk.ck.commit_g2(&v[e][0]);
    let poly = v[e][0].clone();

    (cm, poly)
}

pub fn new_bilinear_tree<E: Pairing>(
    point: &[E::ScalarField],
    pk: &ProverKey<E>,
) -> (
    Accumulator<E>,
    DensePolynomial<E::ScalarField>,
    Vec<Witness<E>>,
) {
    let mut w = vec![Witness::<E>::default(); point.len()];
    let mut v = vec![Vec::new(); 2];
    for p in point {
        let poly = DensePolynomial::from_coefficients_vec(vec![
            E::ScalarField::zero() - p,
            E::ScalarField::one(),
        ]);
        v[0].push(poly);
    }
    // let one = DensePolynomial::from_coefficients_vec(vec![E::ScalarField::one()]);

    let mut e = 0;
    let mut t = 1usize;
    while v[e].len() != 1 {
        for i in 0..v[e].len() {
            if i < v[e].len() - 1 || i & 1 == 1 {
                let cm2 = pk.ck.commit_g2(&v[e][i]);
                let mut lend = (i + 1) * t;
                let mut rend = (i + 2) * t;
                if i & 1 == 1 {
                    lend = (i - 1) * t;
                    rend = i * t;
                }
                for j in lend..rend {
                    if j >= point.len() {
                        break;
                    }
                    w[j].add_accg2(&cm2);
                }
            }
        }

        // let domain_h = GeneralEvaluationDomain::new(t).unwrap();
        t = t << 1;
        let o = e ^ 1;
        let mut new = vec![];
        for i in 0..v[e].len() / 2 {
            new.push(multiply_poly(&v[e][i * 2], &v[e][i * 2 + 1]));
            if v[e].len() == 2 {
                break;
            }
            let cm1 = pk.ck.commit(&new[i]);
            let lend = i * t;
            let rend = (i + 1) * t;
            for j in lend..rend {
                if j >= point.len() {
                    break;
                }
                w[j].add_accg1(&cm1);
            }
        }
        if v[e].len() & 1 == 1 {
            new.push(v[e][v[e].len() - 1].clone());
        }
        v[o] = new;
        e = o;
    }

    let cm = pk.ck.commit(&v[e][0]);
    let poly = v[e][0].clone();

    (Accumulator { cm }, poly, w)
}

pub fn prove_membership<E: Pairing>(
    _a: &Accumulator<E>,
    pk: &ProverKey<E>,
    poly: &DensePolynomial<E::ScalarField>,
    x: &E::ScalarField,
) -> MembershipProof<E> {
    let (eval, proof) = pk.ck.open(&poly, &x);
    assert!(eval == E::ScalarField::zero());
    MembershipProof { proof }
}

pub fn verify_membership<E: Pairing>(
    a: &Accumulator<E>,
    mk: &MonitorKey<E>,
    proof: &MembershipProof<E>,
    x: &E::ScalarField,
) -> bool {
    mk.vk
        .verify(&a.cm, &x, &E::ScalarField::zero(), &proof.proof)
        .is_ok()
}

pub fn verify_membership_bilinear_tree<E: Pairing>(
    a: &Accumulator<E>,
    mk: &MonitorKey<E>,
    proof: &Witness<E>,
    x: &E::ScalarField,
) -> bool {
    let cm1 = proof.get_accsg1();
    let cm2 = proof.get_accsg2();
    if cm1.len() + 1 != cm2.len() {
        return false;
    }
    let scalars = [(-(*x)).into_bigint(), E::ScalarField::one().into_bigint()];
    let mut last_cm1 = VariableBaseMSM::multi_scalar_mul(&mk.vk.powers_of_g, &scalars);
    for i in 0..cm2.len() {
        let mut all_cm1 = &a.cm;
        if i < cm1.len() {
            all_cm1 = &cm1[i];
        }
        let lhs = all_cm1.0.into_group();
        let g2 = mk.vk.powers_of_g2[0];

        if E::pairing(lhs, g2) != E::pairing(last_cm1, cm2[i].0) {
            return false;
        }
        if i < cm1.len() {
            last_cm1 = cm1[i].0.into_group();
        }
    }
    return true;
}

pub fn prove_non_membership<E: Pairing>(
    _a: &Accumulator<E>,
    pk: &ProverKey<E>,
    poly: &DensePolynomial<E::ScalarField>,
    x: &E::ScalarField,
) -> NonMembershipProof<E> {
    let (eval, proof) = pk.ck.open(&poly, &x);
    assert!(eval != E::ScalarField::zero());
    NonMembershipProof { proof, eval }
}

pub fn verify_non_membership<E: Pairing>(
    a: &Accumulator<E>,
    mk: &MonitorKey<E>,
    proof: &NonMembershipProof<E>,
    x: &E::ScalarField,
) -> bool {
    mk.vk.verify(&a.cm, &x, &proof.eval, &proof.proof).is_ok()
}

pub fn merge<E: Pairing>(
    _a1: &Accumulator<E>,
    _a2: &Accumulator<E>,
    p1: &DensePolynomial<E::ScalarField>,
    p2: &DensePolynomial<E::ScalarField>,
    pk: &ProverKey<E>,
) -> (
    Accumulator<E>,
    DensePolynomial<E::ScalarField>,
    UnionOrDisjointProof<E>,
) {
    // let domain_h = GeneralEvaluationDomain::new(p1.len() + p2.len()).unwrap();
    let p3 = multiply_poly(&p1, &p2);
    (
        Accumulator {
            cm: pk.ck.commit(&p3),
        },
        p3,
        UnionOrDisjointProof {
            cm1: pk.ck.commit_g2(p1),
            cm2: pk.ck.commit_g2(p2),
        },
    )
}

pub fn verify_union<E: Pairing>(
    a1: &Accumulator<E>,
    a2: &Accumulator<E>,
    a3: &Accumulator<E>,
    mk: &MonitorKey<E>,
    proof: &UnionOrDisjointProof<E>,
) -> bool {
    let g2 = mk.vk.powers_of_g2[0];
    let pres = E::pairing(a3.cm.0, g2);
    E::pairing(a1.cm.0, proof.cm2.0) == pres && E::pairing(a2.cm.0, proof.cm1.0) == pres
}

pub fn prove_disjointness<E: Pairing>(
    _a1: &Accumulator<E>,
    _a2: &Accumulator<E>,
    p1: &DensePolynomial<E::ScalarField>,
    p2: &DensePolynomial<E::ScalarField>,
    pk: &ProverKey<E>,
) -> UnionOrDisjointProof<E> {
    let (x, y) = exgcd(&p1, &p2);
    let cm1 = pk.ck.commit_g2(&x);
    let cm2 = pk.ck.commit_g2(&y);
    UnionOrDisjointProof { cm1, cm2 }
}

pub fn verify_disjointness<E: Pairing>(
    a1: &Accumulator<E>,
    a2: &Accumulator<E>,
    mk: &MonitorKey<E>,
    proof: &UnionOrDisjointProof<E>,
) -> bool
where
    <E as Pairing>::G1Affine: PartialEq,
{
    if a1.cm.0 == mk.vk.powers_of_g[0] || a2.cm.0 == mk.vk.powers_of_g[0] {
        return true;
    }
    let g1 = mk.vk.powers_of_g[0];
    let g2 = mk.vk.powers_of_g2[0];
    E::pairing(a1.cm.0, proof.cm1.0) + E::pairing(a2.cm.0, proof.cm2.0) == E::pairing(g1, g2)
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct VcPublicParam<E: Pairing> {
    pub vk: VerifierKey<E>,
    pub identity_g: Vec<E::G1Affine>,
}

pub fn vc_set_up<E: Pairing>(n: usize) -> (ProverKey<E>, VcPublicParam<E>) {
    let rng = &mut test_rng();
    let (pk, vk) = setup(n, rng);
    let log_size = get_domain_size(n);
    let mut identity_g = vec![];
    let domain = GeneralEvaluationDomain::<E::ScalarField>::new(1 << log_size).unwrap();
    let mut poly =
        DensePolynomial::from_coefficients_vec(vec![-domain.element(0), E::ScalarField::one()]);
    identity_g.push(pk.ck.commit(&poly).0);
    for i in 0..log_size {
        let mut points = vec![];
        for j in 0..1 << i {
            points.push(domain.element(((j + 1) << (log_size - i)) - (1 << (log_size - i - 1))));
        }
        let (_, new_half) = new(&points, &pk);
        poly = multiply_poly(&poly, &new_half);
        identity_g.push(pk.ck.commit(&poly).0);
    }
    let pp = VcPublicParam {
        vk: vk.vk,
        identity_g,
    };
    (pk, pp)
}

pub fn get_domain_size(size: usize) -> usize {
    (size - 1).ilog2() as usize + 1
}

pub fn init_vector<E: Pairing>() -> DensePolynomial<E::ScalarField>
where
    <E as Pairing>::ScalarField: Field,
{
    let domain: GeneralEvaluationDomain<<E as Pairing>::ScalarField> =
        GeneralEvaluationDomain::<E::ScalarField>::new(1).unwrap();
    let coeffs = domain.ifft(&vec![E::ScalarField::zero()]);
    DensePolynomial::from_coefficients_slice(&coeffs)
}

pub fn new_vector<E: Pairing>(vector: &[E::ScalarField]) -> DensePolynomial<E::ScalarField> {
    let log_domain_size = get_domain_size(vector.len());
    let domain = GeneralEvaluationDomain::<E::ScalarField>::new(1 << log_domain_size).unwrap();
    let coeffs = domain.ifft(&vector);
    DensePolynomial::from_coefficients_slice(&coeffs)
}

pub fn add_vc<E: Pairing>(com1: &Commitment<E>, com2: &Commitment<E>) -> Commitment<E>
where
    <E as Pairing>::G1: Add,
{
    let res = com1.0.into_group() + com2.0.into();
    Commitment(res.into_affine())
}

#[test]
fn test_membership() {
    use ark_bls12_381::{Bls12_381, Fr};
    use ark_std::test_rng;

    let rng = &mut test_rng();
    let (pk, mk): (ProverKey<Bls12_381>, MonitorKey<Bls12_381>) = setup(10, rng);

    let (a, poly) = new(
        &[
            Fr::from(80),
            Fr::from(88),
            Fr::from(3),
            Fr::from(73),
            Fr::from(7),
            Fr::from(24),
        ],
        &pk,
    );
    let proof = prove_membership(&a, &pk, &poly, &Fr::from(73));
    assert!(verify_membership(&a, &mk, &proof, &Fr::from(73)));
}

#[test]
fn test_membership_bilinear_tree() {
    use ark_bls12_381::{Bls12_381, Fr};
    use ark_std::test_rng;

    let rng = &mut test_rng();
    let (pk, mk): (ProverKey<Bls12_381>, MonitorKey<Bls12_381>) = setup(10, rng);

    let (a, _poly, wits) = new_bilinear_tree(
        &[
            Fr::from(80),
            Fr::from(88),
            Fr::from(3),
            Fr::from(73),
            Fr::from(7),
            Fr::from(24),
        ],
        &pk,
    );
    assert!(verify_membership_bilinear_tree(
        &a,
        &mk,
        &wits[3],
        &Fr::from(73)
    ));
}

#[test]
fn test_non_membership() {
    use ark_bls12_381::{Bls12_381, Fr};
    use ark_std::test_rng;

    let rng = &mut test_rng();
    let (pk, mk): (ProverKey<Bls12_381>, MonitorKey<Bls12_381>) = setup(10, rng);

    let (a, poly) = new(
        &[
            Fr::from(80),
            Fr::from(88),
            Fr::from(3),
            Fr::from(73),
            Fr::from(7),
        ],
        &pk,
    );
    let proof = prove_non_membership(&a, &pk, &poly, &Fr::from(47));
    assert!(verify_non_membership(&a, &mk, &proof, &Fr::from(47)));
}

#[test]
fn test_merge() {
    use ark_bls12_381::{Bls12_381, Fr};
    use ark_std::test_rng;

    let rng = &mut test_rng();
    let (pk, mk): (ProverKey<Bls12_381>, MonitorKey<Bls12_381>) = setup(50, rng);

    let (a1, p1) = new(
        &[
            Fr::from(80),
            Fr::from(88),
            Fr::from(3),
            Fr::from(73),
            Fr::from(7),
            Fr::from(24),
        ],
        &pk,
    );

    let (a2, p2) = new(
        &[
            Fr::from(81),
            Fr::from(88),
            Fr::from(5),
            Fr::from(37),
            Fr::from(7),
            Fr::from(29),
        ],
        &pk,
    );

    let (a3, p3, union_proof) = merge(&a1, &a2, &p1, &p2, &pk);
    assert!(verify_union(&a1, &a2, &a3, &mk, &union_proof));

    let proof = prove_membership(&a3, &pk, &p3, &Fr::from(88));
    assert!(verify_membership(&a3, &mk, &proof, &Fr::from(88)));

    let proof = prove_non_membership(&a3, &pk, &p3, &Fr::from(47));
    assert!(verify_non_membership(&a3, &mk, &proof, &Fr::from(47)));
}

#[test]
fn test_disjointness() {
    use ark_bls12_381::{Bls12_381, Fr};
    use ark_std::test_rng;

    let rng = &mut test_rng();
    let (pk, mk): (ProverKey<Bls12_381>, MonitorKey<Bls12_381>) = setup(50, rng);

    let (a1, p1) = new(
        &[
            Fr::from(80),
            Fr::from(88),
            Fr::from(3),
            Fr::from(73),
            Fr::from(7),
            Fr::from(24),
        ],
        &pk,
    );

    let (a2, p2) = new(
        &[
            Fr::from(81),
            Fr::from(89),
            Fr::from(5),
            Fr::from(37),
            Fr::from(71),
            Fr::from(29),
        ],
        &pk,
    );

    let proof: UnionOrDisjointProof<ark_ec::bls12::Bls12<ark_bls12_381::Config>> =
        prove_disjointness(&a1, &a2, &p1, &p2, &pk);
    let serialized = proof.serialize();
    let deserialized =
        UnionOrDisjointProof::<ark_ec::bls12::Bls12<ark_bls12_381::Config>>::deserialize(
            &serialized,
        )
        .unwrap();
    assert!(verify_disjointness(&a1, &a2, &mk, &deserialized));
}
