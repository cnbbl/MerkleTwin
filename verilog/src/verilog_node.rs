use crate::traits::VectorCommitmentForVerilog;
use acc_kzg::kzg::Commitment;
use acc_kzg::{self, add_vc};
use acc_rsa::hash::{hash_to_vec, GeneralHasher};
use ark_ec::pairing::Pairing;
use ark_ec::AffineRepr;
use ark_ec::{CurveGroup, PrimeGroup};
use ark_ff::PrimeField;
use ark_ff::Zero;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::{rand::Rng, UniformRand};
use smtree::pad_secret::Secret;
use smtree::tree::SparseMerkleTree;
use smtree::{
    error::DecodingError,
    index::TreeIndex,
    traits::{
        Mergeable, Paddable, PaddingProvable, ProofExtractable, Rand, Serializable, TypeName,
    },
};
use std::fmt::Debug;
use std::io::Cursor;
use std::marker::PhantomData;

pub const PADDING_STRING: &str = "padding_node";

pub type SMTLeaf<D, V, L> = SparseMerkleTree<NodePayload<D, V, L>>;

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

pub trait LeafAdapter<D, V>: Clone + Debug + Serializable
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    /// 返回“向上可见”的 (hash, vc)
    fn internode(&self) -> &HashVectorTreeNode<D, V>;
}

//使用统一的节点类型
#[derive(Debug)]
pub enum NodePayload<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    L: LeafAdapter<D, V>,
{
    Internal(HashVectorTreeNode<D, V>),
    Leaf(L),
}

impl<D, V, L> Default for NodePayload<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    HashVectorTreeNode<D, V>: Default,
    L: LeafAdapter<D, V>,
{
    fn default() -> Self {
        NodePayload::Internal(HashVectorTreeNode::<D, V>::default())
    }
}

impl<D, V, L> Clone for NodePayload<D, V, L>
where
    D: Default + core::fmt::Debug + GeneralHasher, // 不需要 D: Clone
    V: Clone + core::fmt::Debug + VectorCommitmentForVerilog,
    // 只要求内部两种节点可 Clone（通常即可）
    HashVectorTreeNode<D, V>: Clone,
    L: LeafAdapter<D, V> + Clone,
{
    fn clone(&self) -> Self {
        match self {
            NodePayload::Internal(internal) => NodePayload::Internal(internal.clone()),
            NodePayload::Leaf(leaf) => NodePayload::Leaf(leaf.clone()),
        }
    }
}

impl<D, V, L> NodePayload<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    L: LeafAdapter<D, V>,
{
    pub fn internal(internal: HashVectorTreeNode<D, V>) -> Self {
        Self::Internal(internal)
    }
    pub fn leaf(leaf: L) -> Self {
        Self::Leaf(leaf)
    }

    //统一获得“面向父节点合并的”internal node
    pub fn get_internal(&self) -> &HashVectorTreeNode<D, V> {
        match self {
            NodePayload::Internal(internal) => internal,
            NodePayload::Leaf(leaf) => leaf.internode(),
        }
    }
}

impl<D, V, L> PartialEq for NodePayload<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    L: LeafAdapter<D, V>,
{
    fn eq(&self, other: &Self) -> bool {
        // 只比较“可见视图” = internode
        self.get_internal() == other.get_internal()
    }
}

impl<D, V, L> Eq for NodePayload<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    L: LeafAdapter<D, V>,
{
}

//Traits 实现
impl<D, V, L> Mergeable for NodePayload<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Debug + Serializable,
    L: LeafAdapter<D, V>,
{
    fn merge(lch: &Self, rch: &Self) -> Self {
        let parent = HashVectorTreeNode::<D, V>::merge(lch.get_internal(), rch.get_internal());
        NodePayload::Internal(parent)
    }
    fn verify_merge(_lch: &Self, _rch: &Self) -> bool {
        true
    }
}

impl<D, V, L> Paddable for NodePayload<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    L: LeafAdapter<D, V>,
{
    fn padding(_idx: &TreeIndex, _secret: &Secret) -> Self {
        NodePayload::Internal(HashVectorTreeNode::<D, V>::default())
    }
}

impl<D, V, L> ProofExtractable for NodePayload<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    L: LeafAdapter<D, V>,
{
    type ProofNode = HashVectorTreeNode<D, V>;
    fn get_proof_node(&self) -> Self::ProofNode {
        match self {
            NodePayload::Internal(internal) => internal.clone(),
            NodePayload::Leaf(leaf) => leaf.internode().clone(),
        }
    }
}

impl<D, V, L> Serializable for NodePayload<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    L: LeafAdapter<D, V>,
{
    fn serialize(&self) -> Vec<u8> {
        match self {
            Self::Internal(hv) => {
                let mut out = Vec::with_capacity(1);
                out.push(0x00);
                out.extend(hv.serialize());
                out
            }
            Self::Leaf(lf) => {
                let mut out = Vec::with_capacity(1);
                out.push(0x01);
                out.extend(lf.serialize());
                out
            }
        }
    }
    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError> {
        if *begin >= bytes.len() {
            return Err(DecodingError::BytesNotEnough);
        }
        let tag = bytes[*begin];
        *begin += 1;
        match tag {
            0x00 => Ok(Self::Internal(
                HashVectorTreeNode::<D, V>::deserialize_as_a_unit(bytes, begin)?,
            )),
            0x01 => Ok(Self::Leaf(L::deserialize_as_a_unit(bytes, begin)?)),
            _ => Err(DecodingError::BytesNotEnough),
        }
    }
}

impl<D, V, L> Rand for NodePayload<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Serializable,
    <V as VectorCommitmentForVerilog>::Element: Serializable + Clone + Debug,
    HashVectorTreeNode<D, V>: Rand,
    L: LeafAdapter<D, V> + Rand,
{
    fn randomize(&mut self) {
        let mut internal = HashVectorTreeNode::<D, V>::default();
        internal.randomize();
        *self = NodePayload::Internal(internal);
    }
}

//新增：prefix叶子节点
#[derive(Debug)]
pub struct PrefixLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    pub key: usize,
    pub positions: Vec<usize>,
    pub values: Vec<<V as VectorCommitmentForVerilog>::Element>,
    pub delta: <V as VectorCommitmentForVerilog>::Element,
    pub delta_all: <V as VectorCommitmentForVerilog>::Element,
    pub proof: Option<<V as VectorCommitmentForVerilog>::EvaluationProof>,
    pub vc: <V as VectorCommitmentForVerilog>::Commitment,
    pub internode: HashVectorTreeNode<D, V>,
}

impl<D, V> LeafAdapter<D, V> for PrefixLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn internode(&self) -> &HashVectorTreeNode<D, V> {
        &self.internode
    }
}

impl<D, V> PrefixLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Element:
        CanonicalSerialize + CanonicalDeserialize + Clone + Debug,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug + Serializable,
    <V as VectorCommitmentForVerilog>::EvaluationProof: Clone + Serializable,
{
    fn compute_leaf_hash_all(
        key: usize,
        positions: &[usize],
        values: &[V::Element],
        delta: &V::Element,
        delta_all: &V::Element,
        vc: &V::Commitment,
        proof: Option<&V::EvaluationProof>,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(key as u64).to_le_bytes());

        let pos_bytes = encode_positions_as_le_bytes(positions);
        buf.extend_from_slice(&(pos_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&pos_bytes);

        let val_bytes = encode_values_canonical(values);
        buf.extend_from_slice(&(val_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&val_bytes);

        // delta
        put_elem::<V>(&mut buf, delta);
        //delta
        put_elem::<V>(&mut buf, delta_all);

        //vc
        let vc_bytes = vc.serialize();
        buf.extend_from_slice(&(vc_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&vc_bytes);

        match proof {
            Some(p) => {
                buf.push(1u8);
                let pb = p.serialize();
                buf.extend_from_slice(&(pb.len() as u32).to_le_bytes());
                buf.extend_from_slice(&pb);
            }
            None => buf.push(0u8),
        }

        hash_to_vec(&D::default, &buf)
    }

    pub fn new_leaf<P>(
        key: usize,
        positions: Vec<usize>,
        values: Vec<<V as VectorCommitmentForVerilog>::Element>,
        delta: <V as VectorCommitmentForVerilog>::Element,
        delta_all: <V as VectorCommitmentForVerilog>::Element,
        vc: <V as VectorCommitmentForVerilog>::Commitment,
        proof: P,
    ) -> Self
    where
        P: Into<Option<V::EvaluationProof>>,
    {
        let proof_opt = proof.into();

        let leaf_hash = Self::compute_leaf_hash_all(
            key,
            &positions,
            &values,
            &delta,
            &delta_all,
            &vc,
            proof_opt.as_ref(),
        );
        let internode = HashVectorTreeNode::<D, V> {
            hash: leaf_hash,
            vc: vc.clone(),
            phantom: PhantomData,
        };
        Self {
            key,
            positions,
            values,
            delta,
            delta_all,
            proof: proof_opt,
            vc,
            internode,
        }
    }
}

impl<D, V> Default for PrefixLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Element: Zero,
    HashVectorTreeNode<D, V>: Default,
{
    fn default() -> Self {
        Self {
            key: 0,
            positions: Vec::new(),
            values: Vec::new(),
            delta: <V as VectorCommitmentForVerilog>::Element::zero(),
            delta_all: <V as VectorCommitmentForVerilog>::Element::zero(),
            proof: None,
            vc: V::new_empty(),
            internode: HashVectorTreeNode::<D, V>::default(),
        }
    }
}

// PrefixLeafNode 的 Serializable
impl<D, V> Serializable for PrefixLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Element:
        CanonicalSerialize + CanonicalDeserialize + Clone + Debug,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug + Serializable,
    <V as VectorCommitmentForVerilog>::EvaluationProof: Clone,
{
    fn serialize(&self) -> Vec<u8>
    where
        Self: std::marker::Sized,
    {
        let mut out = Vec::new();
        // key (u64 LE)
        out.extend_from_slice(&(self.key as u64).to_le_bytes());

        //positions
        let pcount = u32::try_from(self.positions.len()).expect("positions.len() > u32::MAX");
        out.extend_from_slice(&pcount.to_le_bytes());
        for &p in &self.positions {
            let pu = u64::try_from(p).expect("usize->u64 overflow");
            out.extend_from_slice(&pu.to_le_bytes());
        }
        //values
        let vcount = u32::try_from(self.values.len()).expect("values.len() > u32::MAX");
        out.extend_from_slice(&vcount.to_le_bytes());
        for v in &self.values {
            put_elem::<V>(&mut out, v);
        }
        // delta
        put_elem::<V>(&mut out, &self.delta);
        //delta
        put_elem::<V>(&mut out, &self.delta_all);
        // vc: len + bytes
        let vc_bytes = self.vc.serialize();
        out.extend_from_slice(&(vc_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&vc_bytes);
        // proof: 1字节存在位 + [len + bytes]
        match &self.proof {
            Some(p) => {
                out.push(1u8);
                let pb = p.serialize();
                out.extend_from_slice(&(pb.len() as u32).to_le_bytes());
                out.extend_from_slice(&pb);
            }
            None => out.push(0u8),
        }
        out
    }
    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: std::marker::Sized,
    {
        // key (u64 LE)
        if bytes.len() < *begin + 8 {
            return Err(DecodingError::BytesNotEnough);
        }
        let key_u64 = u64::from_le_bytes(bytes[*begin..*begin + 8].try_into().unwrap());
        *begin += 8;
        let key = usize::try_from(key_u64).map_err(|_| DecodingError::BytesNotEnough)?;

        //positions
        if bytes.len() - *begin < 4 {
            return Err(DecodingError::BytesNotEnough);
        }
        let pos_len = u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
        *begin += 4;
        let mut positions: Vec<usize> = Vec::with_capacity(pos_len);
        for _ in 0..pos_len {
            if bytes.len().saturating_sub(*begin) < 8 {
                return Err(DecodingError::BytesNotEnough);
            }
            let pu64 = u64::from_le_bytes(bytes[*begin..*begin + 8].try_into().unwrap());
            *begin += 8;
            positions.push(usize::try_from(pu64).map_err(|_| DecodingError::BytesNotEnough)?);
        }

        //values
        if bytes.len() - *begin < 4 {
            return Err(DecodingError::BytesNotEnough);
        }
        let val_len = u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
        *begin += 4;
        let mut values = Vec::with_capacity(val_len);
        for _ in 0..val_len {
            if bytes.len() - *begin < 4 {
                return Err(DecodingError::BytesNotEnough);
            }
            let l = u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
            *begin += 4;
            if bytes.len() - *begin < l {
                return Err(DecodingError::BytesNotEnough);
            }
            let slice = &bytes[*begin..*begin + l];
            let mut cursor = Cursor::new(slice);
            let v = <V as VectorCommitmentForVerilog>::Element::deserialize_compressed(&mut cursor)
                .map_err(|_| DecodingError::BytesNotEnough)?;
            if cursor.position() as usize != l {
                return Err(DecodingError::BytesNotEnough);
            }
            *begin += l;
            values.push(v);
        }

        //delta
        if bytes.len() < *begin + 4 {
            return Err(DecodingError::BytesNotEnough);
        }
        let dlen = u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
        *begin += 4;
        if bytes.len() < *begin + dlen {
            return Err(DecodingError::BytesNotEnough);
        }
        let mut cur_d = Cursor::new(&bytes[*begin..*begin + dlen]);
        let delta = V::Element::deserialize_compressed(&mut cur_d)
            .map_err(|_| DecodingError::BytesNotEnough)?;
        if cur_d.position() as usize != dlen {
            return Err(DecodingError::BytesNotEnough);
        }
        *begin += dlen;

        //delta_all
        if bytes.len() < *begin + 4 {
            return Err(DecodingError::BytesNotEnough);
        }
        let dalen = u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
        *begin += 4;
        if bytes.len() < *begin + dlen {
            return Err(DecodingError::BytesNotEnough);
        }
        let mut cur_da = Cursor::new(&bytes[*begin..*begin + dalen]);
        let delta_all = V::Element::deserialize_compressed(&mut cur_da)
            .map_err(|_| DecodingError::BytesNotEnough)?;
        if cur_da.position() as usize != dalen {
            return Err(DecodingError::BytesNotEnough);
        }
        *begin += dalen;

        //vc
        if bytes.len() - *begin < 4 {
            return Err(DecodingError::BytesNotEnough);
        }
        let vclen = u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
        *begin += 4;
        if bytes.len() < *begin + vclen {
            return Err(DecodingError::BytesNotEnough);
        }
        let vc = V::Commitment::deserialize_as_a_unit(&bytes[*begin..*begin + vclen], &mut 0usize)?;
        *begin += vclen;

        // proof
        if bytes.len() < *begin + 1 {
            return Err(DecodingError::BytesNotEnough);
        }
        let flag = bytes[*begin];
        *begin += 1;
        let proof = match flag {
            0 => None,
            1 => {
                if bytes.len() < *begin + 4 {
                    return Err(DecodingError::BytesNotEnough);
                }
                let plen =
                    u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
                *begin += 4;
                if bytes.len() < *begin + plen {
                    return Err(DecodingError::BytesNotEnough);
                }
                let p = V::EvaluationProof::deserialize_as_a_unit(
                    &bytes[*begin..*begin + plen],
                    &mut 0usize,
                )?;
                *begin += plen;
                Some(p)
            }
            _ => return Err(DecodingError::BytesNotEnough),
        };

        let leaf_hash = Self::compute_leaf_hash_all(
            key,
            &positions,
            &values,
            &delta,
            &delta_all,
            &vc,
            proof.as_ref(),
        );
        let internode = HashVectorTreeNode::<D, V> {
            hash: leaf_hash,
            vc: vc.clone(),
            phantom: PhantomData,
        };

        Ok(Self {
            key,
            positions,
            values,
            delta,
            delta_all,
            proof,
            vc,
            internode,
        })
    }
}

impl<D, V> Clone for PrefixLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    HashVectorTreeNode<D, V>: Clone,
    <V as VectorCommitmentForVerilog>::Element: Clone,
{
    fn clone(&self) -> Self {
        Self {
            key: self.key,
            positions: self.positions.clone(),
            values: self.values.clone(),
            delta: self.delta.clone(),
            delta_all: self.delta_all.clone(),
            proof: self.proof.clone(),
            vc: self.vc.clone(),
            internode: self.internode.clone(),
        }
    }
}

// ================= Merkle tree leaf node =================
#[derive(Debug)]
pub struct MerkleLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    pub key: usize,
    pub position: usize,
    pub value: <V as VectorCommitmentForVerilog>::Element,
    pub delta: <V as VectorCommitmentForVerilog>::Element,
    pub delta_all: <V as VectorCommitmentForVerilog>::Element,
    pub vc: <V as VectorCommitmentForVerilog>::Commitment,
    pub proof: Option<<V as VectorCommitmentForVerilog>::EvaluationProof>,
    pub internode: HashVectorTreeNode<D, V>,
}

impl<D, V> MerkleLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    // 用 Ark 的序列化编码 value，绕开 orphan rule
    <V as VectorCommitmentForVerilog>::Element:
        CanonicalSerialize + CanonicalDeserialize + Clone + Debug,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug + Serializable,
    <V as VectorCommitmentForVerilog>::EvaluationProof: Clone + Debug + Serializable,
{
    fn compute_leaf_hash_all(
        key: usize,
        position: usize,
        value: &V::Element,
        delta: &V::Element,
        delta_all: &V::Element,
        vc: &V::Commitment,
        proof: Option<&V::EvaluationProof>,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(key as u64).to_le_bytes());

        // 1) position + u64 LE
        buf.extend_from_slice(&(position as u64).to_le_bytes());

        // 2) value + u32 len + bytes (Ark 压缩序列化)
        put_elem::<V>(&mut buf, value);

        // 3) delta / delta_all （固定宽度，建议跨平台用 u64）
        put_elem::<V>(&mut buf, delta);
        put_elem::<V>(&mut buf, delta_all);

        // 4) vc u32 len + bytes（你自定义 Serializable）
        let vc_bytes = vc.serialize();
        buf.extend_from_slice(&(vc_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&vc_bytes);

        // 5) proof Option 1字节存在标志 + [u32 len + bytes]
        match proof {
            Some(p) => {
                buf.push(1u8);
                let pb = p.serialize(); // 若无 Serializable，改成 Ark CanonicalSerialize
                buf.extend_from_slice(&(pb.len() as u32).to_le_bytes());
                buf.extend_from_slice(&pb);
            }
            None => buf.push(0u8),
        }

        hash_to_vec(&D::default, &buf)
    }

    /// 便捷构造：用 (position, value, delta, delta_all, vc, proof) 计算叶子 hash，并设置 internode
    pub fn new_leaf<P>(
        key: usize,
        position: usize,
        value: <V as VectorCommitmentForVerilog>::Element,
        delta: <V as VectorCommitmentForVerilog>::Element,
        delta_all: <V as VectorCommitmentForVerilog>::Element,
        vc: <V as VectorCommitmentForVerilog>::Commitment,
        proof: P,
    ) -> Self
    where
        P: Into<Option<V::EvaluationProof>>,
    {
        let proof_opt = proof.into();
        let leaf_hash = Self::compute_leaf_hash_all(
            key,
            position,
            &value,
            &delta,
            &delta_all,
            &vc,
            proof_opt.as_ref(),
        );

        // 2) internode: (hash, vc) —— 用于父/根合并与证明抽取
        let internode = HashVectorTreeNode::<D, V> {
            hash: leaf_hash,
            vc: vc.clone(),
            phantom: PhantomData,
        };

        Self {
            key,
            position,
            value,
            delta,
            delta_all,
            vc,
            proof: proof_opt,
            internode,
        }
    }
}

impl<D, V> LeafAdapter<D, V> for MerkleLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn internode(&self) -> &HashVectorTreeNode<D, V> {
        &self.internode
    }
}

impl<D, V> Serializable for MerkleLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Element:
        CanonicalSerialize + CanonicalDeserialize + Clone + Debug,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug + Serializable,
    <V as VectorCommitmentForVerilog>::EvaluationProof: Clone + Debug + Serializable,
{
    fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let key_u64 = self.key as u64;
        out.extend_from_slice(&key_u64.to_le_bytes());
        let pos_u64 = self.position as u64;
        out.extend_from_slice(&pos_u64.to_le_bytes());

        // value（Ark canonical + 长度前缀）
        put_elem::<V>(&mut out, &self.value);
        // delta / delta_all 固定宽度(按 u64 编码，跨平台稳定)
        put_elem::<V>(&mut out, &self.delta);
        put_elem::<V>(&mut out, &self.delta_all);

        // leaf.vc
        let vc_bytes = self.vc.serialize();
        out.extend_from_slice(&(vc_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&vc_bytes);

        // proof: 1字节存在位 + [len + bytes]
        match &self.proof {
            Some(p) => {
                out.push(1u8);
                let pb = p.serialize(); // 若无 Serializable，改为 ark CanonicalSerialize
                out.extend_from_slice(&(pb.len() as u32).to_le_bytes());
                out.extend_from_slice(&pb);
            }
            None => out.push(0u8),
        }

        out
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError> {
        // --- key ---
        if bytes.len() - *begin < 8 {
            return Err(DecodingError::BytesNotEnough);
        }
        let key_u64 = u64::from_le_bytes(bytes[*begin..*begin + 8].try_into().unwrap());
        *begin += 8;
        // position
        if bytes.len() - *begin < 8 {
            return Err(DecodingError::BytesNotEnough);
        }
        let pos_u64 = u64::from_le_bytes(bytes[*begin..*begin + 8].try_into().unwrap());
        *begin += 8;

        let key = usize::try_from(key_u64).map_err(|_| DecodingError::BytesNotEnough)?;
        let position = usize::try_from(pos_u64).map_err(|_| DecodingError::BytesNotEnough)?;

        // value
        if bytes.len() - *begin < 4 {
            return Err(DecodingError::BytesNotEnough);
        }
        let vlen = u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
        *begin += 4;
        if bytes.len() - *begin < vlen {
            return Err(DecodingError::BytesNotEnough);
        }
        let val_slice = &bytes[*begin..*begin + vlen];
        let mut cursor = Cursor::new(val_slice);
        let value = <V as VectorCommitmentForVerilog>::Element::deserialize_compressed(&mut cursor)
            .map_err(|_| DecodingError::BytesNotEnough)?;
        if cursor.position() as usize != vlen {
            return Err(DecodingError::BytesNotEnough);
        }
        *begin += vlen;

        //delta
        if bytes.len() - *begin < 4 {
            return Err(DecodingError::BytesNotEnough);
        }
        let dlen = u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
        *begin += 4;
        if bytes.len() < *begin + dlen {
            return Err(DecodingError::BytesNotEnough);
        }
        let mut cur_d = Cursor::new(&bytes[*begin..*begin + dlen]);
        let delta = V::Element::deserialize_compressed(&mut cur_d)
            .map_err(|_| DecodingError::BytesNotEnough)?;
        if cur_d.position() as usize != dlen {
            return Err(DecodingError::BytesNotEnough);
        }
        *begin += dlen;

        //delta_all
        if bytes.len() < *begin + 4 {
            return Err(DecodingError::BytesNotEnough);
        }
        let dalen = u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
        *begin += 4;
        if bytes.len() < *begin + dalen {
            return Err(DecodingError::BytesNotEnough);
        }
        let mut cur_da = Cursor::new(&bytes[*begin..*begin + dalen]);
        let delta_all = V::Element::deserialize_compressed(&mut cur_da)
            .map_err(|_| DecodingError::BytesNotEnough)?;
        if cur_da.position() as usize != dalen {
            return Err(DecodingError::BytesNotEnough);
        }
        *begin += dalen;

        // leaf.vc（如果上面的 serialize 去掉了这部分，这里也要相应删掉）
        if bytes.len() - *begin < 4 {
            return Err(DecodingError::BytesNotEnough);
        }
        let lvc_len = u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
        *begin += 4;
        if bytes.len() - *begin < lvc_len {
            return Err(DecodingError::BytesNotEnough);
        }
        let vc = <V as VectorCommitmentForVerilog>::Commitment::deserialize_as_a_unit(
            &bytes[*begin..*begin + lvc_len],
            &mut 0usize,
        )?;
        *begin += lvc_len;

        // --- proof ---
        if bytes.len() < *begin + 1 {
            return Err(DecodingError::BytesNotEnough);
        }
        let flag = bytes[*begin];
        *begin += 1;
        let proof = match flag {
            0 => None,
            1 => {
                if bytes.len() < *begin + 4 {
                    return Err(DecodingError::BytesNotEnough);
                }
                let plen =
                    u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
                *begin += 4;
                if bytes.len() < *begin + plen {
                    return Err(DecodingError::BytesNotEnough);
                }
                let p = V::EvaluationProof::deserialize_as_a_unit(
                    &bytes[*begin..*begin + plen],
                    &mut 0usize,
                )?;
                *begin += plen;
                Some(p)
            }
            _ => return Err(DecodingError::BytesNotEnough), // 非法标志
        };

        let leaf_hash = Self::compute_leaf_hash_all(
            key,
            position,
            &value,
            &delta,
            &delta_all,
            &vc,
            proof.as_ref(),
        );
        let internode = HashVectorTreeNode::<D, V> {
            hash: leaf_hash,
            vc: vc.clone(),
            phantom: PhantomData,
        };

        Ok(Self {
            key,
            position,
            value,
            delta,
            delta_all,
            vc,
            proof,
            internode,
        })
    }
}

impl<D, V> Clone for MerkleLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    HashVectorTreeNode<D, V>: Clone,
    <V as VectorCommitmentForVerilog>::Element: Clone,
    <V as VectorCommitmentForVerilog>::Commitment: Clone,
    <V as VectorCommitmentForVerilog>::EvaluationProof: Clone,
{
    fn clone(&self) -> Self {
        Self {
            key: self.key,
            position: self.position,
            value: self.value.clone(),
            delta: self.delta.clone(),
            delta_all: self.delta_all.clone(),
            vc: self.vc.clone(),
            proof: self.proof.clone(),
            internode: self.internode.clone(),
        }
    }
}

// ================= util =================
fn encode_positions_as_le_bytes(positions: &[usize]) -> Vec<u8> {
    let mut out = Vec::with_capacity(positions.len() * 8);
    out.extend_from_slice(&(positions.len() as u32).to_le_bytes());
    for &p in positions {
        let v = u64::try_from(p).expect("usize -> u64 overflow");
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_values_canonical<E: CanonicalSerialize>(values: &[E]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(values.len() as u32).to_le_bytes());
    for v in values {
        let mut vb = Vec::new();
        v.serialize_compressed(&mut vb)
            .expect("ark serialize failed");
        out.extend_from_slice(&(vb.len() as u32).to_le_bytes());
        out.extend_from_slice(&vb);
    }
    out
}

pub fn put_elem<V>(buf: &mut Vec<u8>, e: &V::Element)
where
    V: VectorCommitmentForVerilog,
    V::Element: CanonicalSerialize,
{
    let mut eb = Vec::new();
    e.serialize_compressed(&mut eb).expect("serialize element");
    buf.extend_from_slice(&(eb.len() as u32).to_le_bytes());
    buf.extend_from_slice(&eb);
}

// Hash(key||value)
pub fn hash_key_value<D, V>(key: u64, value: &V::Element) -> Vec<u8>
where
    D: Default + GeneralHasher,
    V: VectorCommitmentForVerilog,
    V::Element: Serializable,
{
    let mut preimage = Vec::with_capacity(1 + 8 + 128);
    preimage.extend_from_slice(&key.to_le_bytes()); // 固定用 little-endian
    preimage.extend_from_slice(&value.serialize()); // 你的 Serializable -> Vec<u8>

    // hash_to_vec 通常接受字节切片/Vec<u8> 的引用就行
    hash_to_vec(&D::default, &preimage)
}

pub fn delta_from_kv<D, V, T>(
    key: u64,
    value: &T,
) -> <<V as VectorCommitmentForVerilog>::Curve as Pairing>::ScalarField
where
    D: Default + GeneralHasher,
    V: VectorCommitmentForVerilog,
    T: CanonicalSerialize,
    <V::Curve as Pairing>::ScalarField: PrimeField,
{
    let mut preimage = Vec::with_capacity(1 + 8 + 128);
    preimage.extend_from_slice(&key.to_le_bytes());
    let mut vb = Vec::new();
    value
        .serialize_compressed(&mut vb)
        .expect("serialize value");
    preimage.extend_from_slice(&vb);

    let h = hash_to_vec(&D::default, &preimage);

    <<V as VectorCommitmentForVerilog>::Curve as Pairing>::ScalarField::from_le_bytes_mod_order(&h)
}
