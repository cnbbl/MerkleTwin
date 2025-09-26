use crate::traits::VectorCommitmentForVerilog;
use acc_kzg::kzg::Commitment;
use acc_kzg::{self, add_vc};
use acc_rsa::hash::{hash_to_vec, GeneralHasher};
use ark_ec::pairing::Pairing;
use ark_ec::AffineRepr;
use ark_ec::{CurveGroup, PrimeGroup};
use ark_std::{rand::Rng, UniformRand};
use smtree::pad_secret::Secret;
use smtree::{
    error::DecodingError,
    index::TreeIndex,
    traits::{
        Mergeable, Paddable, PaddingProvable, ProofExtractable, Rand, Serializable, TypeName,
    },
};
use std::fmt::Debug;
use std::marker::PhantomData;

pub const PADDING_STRING: &str = "padding_node";

/// A Hash SMT node for the top accumulator that carries just a hash value.
#[derive(Debug)]
pub struct HashVectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug,
{
    pub hash: Vec<u8>,
    pub vc: <V as VectorCommitmentForVerilog>::Commitment,
    pub phantom: PhantomData<D>,
}

impl<D, V> HashVectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    pub fn new(hash: Vec<u8>, vc: <V as VectorCommitmentForVerilog>::Commitment) -> Self {
        Self {
            hash,
            vc,
            phantom: PhantomData,
        }
    }

    pub fn get_hash(&self) -> &Vec<u8> {
        &self.hash
    }

    pub fn get_commitment(&self) -> &<V as VectorCommitmentForVerilog>::Commitment {
        &self.vc
    }

    pub fn hash(left: &Vec<u8>, right: &Vec<u8>) -> Vec<u8> {
        hash_to_vec(&D::default, &(left.clone(), right.clone()))
    }

    pub fn merge_vc(
        lch: &<V as VectorCommitmentForVerilog>::Commitment,
        rch: &<V as VectorCommitmentForVerilog>::Commitment,
    ) -> <V as VectorCommitmentForVerilog>::Commitment {
        V::merge_node(lch, rch)
    }

    pub fn merge(lch: &Self, rch: &Self) -> Self {
        let new_hash = hash_to_vec(&D::default, &(lch.hash.clone(), rch.hash.clone()));
        let new_vc = V::merge_node(&lch.vc, &rch.vc);
        Self::new(new_hash, new_vc)
    }
}

impl<D, V> Clone for HashVectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn clone(&self) -> Self {
        Self::new(self.hash.clone(), self.vc.clone())
    }
}

impl<D, V> Default for HashVectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn default() -> Self {
        Self {
            hash: vec![0u8; D::OUTPUT_SIZE as usize],
            vc: V::new_empty(),
            phantom: PhantomData,
        }
    }
}

impl<D, V> PartialEq for HashVectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.vc.serialize() == other.vc.serialize()
    }
}

impl<D, V> Eq for HashVectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
}

impl<D, V> Mergeable for HashVectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn merge(lch: &Self, rch: &Self) -> Self {
        Self::merge(lch, rch)
    }
    fn verify_merge(_lch: &Self, _rch: &Self) -> bool {
        true
    }
}

impl<D, V> Paddable for HashVectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn padding(_idx: &TreeIndex, _secret: &Secret) -> Self {
        Self::default()
    }
}

impl<D, V> ProofExtractable for HashVectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    type ProofNode = HashVectorTreeNode<D, V>;
    fn get_proof_node(&self) -> Self::ProofNode {
        self.clone()
    }
}

impl<D, V> Serializable for HashVectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Debug + Serializable,
{
    fn serialize(&self) -> Vec<u8> {
        let mut bytes = vec![];
        // 1. 序列化 hash（长度前缀 + 数据）
        bytes.extend(&self.hash);
        // 2. 序列化 vc（长度前缀 + 各 Commitment 数据）
        bytes.extend(&self.vc.serialize());

        bytes
    }
    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError> {
        // 1) hash
        if bytes.len() - *begin < D::OUTPUT_SIZE {
            return Err(DecodingError::BytesNotEnough);
        }
        let hash = bytes[*begin..*begin + D::OUTPUT_SIZE as usize].to_vec();
        *begin += D::OUTPUT_SIZE;
        // 3) 单个承诺
        let vc =
            <V as VectorCommitmentForVerilog>::Commitment::deserialize_as_a_unit(bytes, begin)?;

        let item = HashVectorTreeNode::<D, V> {
            hash,
            vc,
            phantom: PhantomData,
        };
        Ok(item)
    }
}

impl<D, V> Rand for HashVectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    V::Commitment: From<<<V as VectorCommitmentForVerilog>::Curve as Pairing>::G1Affine>,
{
    fn randomize(&mut self) {
        *self = HashVectorTreeNode::default();
        let mut rng = rand::thread_rng();
        for item in &mut self.hash {
            *item = rng.gen();
        }
        let scalar =
            <<V as VectorCommitmentForVerilog>::Curve as Pairing>::ScalarField::rand(&mut rng);
        let g1_gen =
            <<V as VectorCommitmentForVerilog>::Curve as Pairing>::G1::generator() * scalar;
        self.vc = <V as VectorCommitmentForVerilog>::Commitment::from(g1_gen.into_affine());
    }
}
