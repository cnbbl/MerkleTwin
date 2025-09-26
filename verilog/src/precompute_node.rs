use crate::traits::VectorCommitmentForVerilog;
use crate::verilog_node::put_elem;
use acc_kzg::kzg::Commitment;
use acc_kzg::{self, add_vc};
use acc_rsa::hash::{hash_to_vec, GeneralHasher};
use ark_ec::pairing::Pairing;
use ark_ec::AffineRepr;
use ark_ec::{CurveGroup, PrimeGroup};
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

pub type VcSMT<D, V, L> = SparseMerkleTree<NodePayloadVc<D, V, L>>;

#[derive(Debug)]
pub struct VectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug,
{
    pub hash: Vec<u8>,
    pub vc: <V as VectorCommitmentForVerilog>::Commitment,
    pub phantom: PhantomData<D>,
}

impl<D, V> VectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug,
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

    pub fn hash(left: &Vec<u8>, right: &Vec<u8>) -> Vec<u8> {
        hash_to_vec(&D::default, &(left.clone(), right.clone()))
    }

    pub fn get_commitment(&self) -> &<V as VectorCommitmentForVerilog>::Commitment {
        &self.vc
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

impl<D, V> Default for VectorTreeNode<D, V>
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

impl<D, V> Clone for VectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug,
{
    fn clone(&self) -> Self {
        Self {
            hash: self.hash.clone(),
            vc: self.vc.clone(),
            phantom: PhantomData,
        }
    }
}

impl<D, V> PartialEq for VectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Serializable + Clone + Debug,
{
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.vc.serialize() == other.vc.serialize()
    }
}

impl<D, V> Eq for VectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Serializable + Clone + Debug,
{
}

impl<D, V> Serializable for VectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Serializable + Clone + Debug,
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

        let item = VectorTreeNode::<D, V> {
            hash,
            vc,
            phantom: PhantomData,
        };
        Ok(item)
    }
}

impl<D, V> Mergeable for VectorTreeNode<D, V>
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

impl<D, V> Paddable for VectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn padding(_idx: &TreeIndex, _secret: &Secret) -> Self {
        Self::default()
    }
}

impl<D, V> ProofExtractable for VectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    type ProofNode = VectorTreeNode<D, V>;
    fn get_proof_node(&self) -> Self::ProofNode {
        self.clone()
    }
}

impl<D, V> Rand for VectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    V::Commitment:
        From<<<V as VectorCommitmentForVerilog>::Curve as Pairing>::G1Affine> + Serializable,
{
    fn randomize(&mut self) {
        *self = VectorTreeNode::<D, V>::default();
        let mut rng = rand::thread_rng();
        for item in &mut self.hash {
            *item = rng.gen();
        }
        let s = <<V as VectorCommitmentForVerilog>::Curve as Pairing>::ScalarField::rand(&mut rng);
        let g1 = <<V as VectorCommitmentForVerilog>::Curve as Pairing>::G1::generator() * s;
        self.vc = <V as VectorCommitmentForVerilog>::Commitment::from(g1.into_affine());
    }
}

// ================= Vector tree leaf node =================
#[derive(Debug)]
pub struct VectorLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    //位置集，可按需改成TreeIndex
    pub positions: usize,
    pub value: <V as VectorCommitmentForVerilog>::Element,
    pub lang_vc: <V as VectorCommitmentForVerilog>::Commitment,
    pub u_vc: <V as VectorCommitmentForVerilog>::Commitment,
    pub vc: <V as VectorCommitmentForVerilog>::Commitment,
    pub proof: Option<<V as VectorCommitmentForVerilog>::EvaluationProof>,
    pub internode: VectorTreeNode<D, V>,
}

impl<D, V> VectorLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug,
    <V as VectorCommitmentForVerilog>::EvaluationProof: Clone + Debug,
{
    fn compute_leaf_hash_all(
        position: usize,
        value: &V::Element,
        lang_vc: &V::Commitment,
        u_vc: &V::Commitment,
        vc: &V::Commitment,
        proof: &V::EvaluationProof,
    ) -> Vec<u8> {
        let mut buf = Vec::new();

        // 1) position + u64 LE
        buf.extend_from_slice(&(position as u64).to_le_bytes());

        // 2) value + u32 len + bytes (Ark 压缩序列化)
        put_elem::<V>(&mut buf, value);

        // 3) lang_vc
        let lang_bytes = lang_vc.serialize();
        buf.extend_from_slice(&(lang_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&lang_bytes);

        // 4) u_vc
        let u_bytes = u_vc.serialize();
        buf.extend_from_slice(&(u_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&u_bytes);

        // 5) vc u32 len + bytes（你自定义 Serializable）
        let vc_bytes = vc.serialize();
        buf.extend_from_slice(&(vc_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&vc_bytes);

        // 5) proof Option 1字节存在标志 + [u32 len + bytes]
        let pb = proof.serialize();
        buf.extend_from_slice(&(pb.len() as u32).to_le_bytes());
        buf.extend_from_slice(&pb);

        hash_to_vec(&D::default, &buf)
    }

    pub fn new_leaf(
        position: usize,
        value: <V as VectorCommitmentForVerilog>::Element,
        lang_vc: <V as VectorCommitmentForVerilog>::Commitment,
        u_vc: <V as VectorCommitmentForVerilog>::Commitment,
        vc: <V as VectorCommitmentForVerilog>::Commitment,
        proof: <V as VectorCommitmentForVerilog>::EvaluationProof,
    ) -> Self {
        let leaf_hash = Self::compute_leaf_hash_all(position, &value, &lang_vc, &u_vc, &vc, &proof);
        let internode = VectorTreeNode::<D, V> {
            hash: leaf_hash,
            vc: vc.clone(),
            phantom: PhantomData,
        };
        Self {
            positions: position,
            value,
            lang_vc,
            u_vc,
            vc,
            proof: Some(proof),
            internode,
        }
    }
}

impl<D, V> Clone for VectorLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Element: Clone,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug,
{
    fn clone(&self) -> Self {
        Self {
            positions: self.positions,
            value: self.value.clone(),
            lang_vc: self.lang_vc.clone(),
            u_vc: self.u_vc.clone(),
            vc: self.vc.clone(),
            proof: self.proof.clone(),
            internode: self.internode.clone(),
        }
    }
}

impl<D, V> ProofExtractable for VectorLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    type ProofNode = VectorTreeNode<D, V>;
    fn get_proof_node(&self) -> Self::ProofNode {
        self.internode.clone()
    }
}

impl<D, V> Serializable for VectorLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Element:
        CanonicalSerialize + CanonicalDeserialize + Clone + Debug,
    <V as VectorCommitmentForVerilog>::Commitment: Serializable + Clone + Debug,
    <V as VectorCommitmentForVerilog>::EvaluationProof: Serializable + Clone + Debug,
    VectorTreeNode<D, V>: Serializable,
{
    fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::new();

        // internode（只含 vc）
        let node_bytes = self.internode.serialize();
        out.extend_from_slice(&node_bytes);

        // position (u64)
        let pos_u64 = u64::try_from(self.positions).expect("usize -> u64 overflow");
        out.extend_from_slice(&pos_u64.to_le_bytes());

        // value（Ark canonical + 长度前缀）
        let mut vb = Vec::new();
        self.value
            .serialize_compressed(&mut vb)
            .expect("ark serialize failed");
        out.extend((vb.len() as u32).to_le_bytes());
        out.extend(vb);

        // lang_vc: 自定义 Serializable + u32 长度
        let lang_vc_bytes = self.lang_vc.serialize();
        out.extend((lang_vc_bytes.len() as u32).to_le_bytes());
        out.extend(lang_vc_bytes);

        // u_vc: 自定义 Serializable + u32 长度
        let u_vc_bytes = self.u_vc.serialize();
        out.extend((u_vc_bytes.len() as u32).to_le_bytes());
        out.extend(u_vc_bytes);

        // 再存 leaf.vc（与 internode.vc 等价，保留可作一致性校验或调试）
        let vc_bytes = self.vc.serialize();
        out.extend((vc_bytes.len() as u32).to_le_bytes());
        out.extend(vc_bytes);

        // proof: Option<_> -> 1字节是否存在 + [u32 长度 + 内容]
        match &self.proof {
            Some(p) => {
                out.push(1u8);
                let pb = p.serialize();
                out.extend((pb.len() as u32).to_le_bytes());
                out.extend(pb);
            }
            None => out.push(0u8),
        }

        out
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError> {
        // internode
        let internode = VectorTreeNode::<D, V>::deserialize_as_a_unit(bytes, begin)?;

        // position
        if bytes.len() - *begin < 8 {
            return Err(DecodingError::BytesNotEnough);
        }
        let pos_u64 = u64::from_le_bytes(bytes[*begin..*begin + 8].try_into().unwrap());
        *begin += 8;
        let positions = usize::try_from(pos_u64).map_err(|_| DecodingError::BytesNotEnough)?;

        // value
        if bytes.len() - *begin < 4 {
            return Err(DecodingError::BytesNotEnough);
        }
        let vlen = u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
        *begin += 4;
        if bytes.len() - *begin < vlen {
            return Err(DecodingError::BytesNotEnough);
        }
        let mut cursor = Cursor::new(&bytes[*begin..*begin + vlen]);
        let value = <V as VectorCommitmentForVerilog>::Element::deserialize_compressed(&mut cursor)
            .map_err(|_| DecodingError::BytesNotEnough)?;
        if cursor.position() as usize != vlen {
            return Err(DecodingError::BytesNotEnough);
        }
        *begin += vlen;

        // lang_vc
        if bytes.len() < *begin + 4 {
            return Err(DecodingError::BytesNotEnough);
        }
        let lang_len = u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
        *begin += 4;
        if bytes.len() < *begin + lang_len {
            return Err(DecodingError::BytesNotEnough);
        }
        let lang_vc = <V as VectorCommitmentForVerilog>::Commitment::deserialize_as_a_unit(
            &bytes[*begin..*begin + lang_len],
            &mut 0usize,
        )?;
        *begin += lang_len;

        // u_vc
        if bytes.len() < *begin + 4 {
            return Err(DecodingError::BytesNotEnough);
        }
        let u_len = u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
        *begin += 4;
        if bytes.len() < *begin + u_len {
            return Err(DecodingError::BytesNotEnough);
        }
        let u_vc = <V as VectorCommitmentForVerilog>::Commitment::deserialize_as_a_unit(
            &bytes[*begin..*begin + u_len],
            &mut 0usize,
        )?;
        *begin += u_len;

        // leaf.vc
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

        // proof: Option<_>
        if bytes.len() < *begin + 1 {
            return Err(DecodingError::BytesNotEnough);
        }
        let has_proof = bytes[*begin];
        *begin += 1;

        let proof = if has_proof == 1 {
            if bytes.len() < *begin + 4 {
                return Err(DecodingError::BytesNotEnough);
            }
            let plen = u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
            *begin += 4;
            if bytes.len() < *begin + plen {
                return Err(DecodingError::BytesNotEnough);
            }
            let p = <V as VectorCommitmentForVerilog>::EvaluationProof::deserialize_as_a_unit(
                &bytes[*begin..*begin + plen],
                &mut 0usize,
            )?;
            *begin += plen;
            Some(p)
        } else {
            None
        };

        Ok(Self {
            positions,
            value,
            lang_vc,
            u_vc,
            vc,
            proof,
            internode,
        })
    }
}

// ================= NodePayloadVc（内部节点/叶子统一载体） =================
pub trait VcLeafAdapter<D, V>: Clone + Debug + Serializable
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn internode(&self) -> &VectorTreeNode<D, V>;
}

impl<D, V> VcLeafAdapter<D, V> for VectorLeafNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn internode(&self) -> &VectorTreeNode<D, V> {
        &self.internode
    }
}

#[derive(Debug)]
pub enum NodePayloadVc<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    L: VcLeafAdapter<D, V>,
{
    Internal(VectorTreeNode<D, V>),
    Leaf(L),
}

impl<D, V, L> Default for NodePayloadVc<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    L: VcLeafAdapter<D, V>,
{
    fn default() -> Self {
        NodePayloadVc::Internal(VectorTreeNode::<D, V>::default())
    }
}

impl<D, V, L> Clone for NodePayloadVc<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    L: VcLeafAdapter<D, V> + Clone,
{
    fn clone(&self) -> Self {
        match self {
            Self::Internal(internode) => Self::Internal(internode.clone()),
            Self::Leaf(leaf) => Self::Leaf(leaf.clone()),
        }
    }
}

impl<D, V, L> NodePayloadVc<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    L: VcLeafAdapter<D, V>,
{
    pub fn internal(internal: VectorTreeNode<D, V>) -> Self {
        Self::Internal(internal)
    }
    pub fn leaf(leaf: L) -> Self {
        Self::Leaf(leaf)
    }

    pub fn get_internal(&self) -> &VectorTreeNode<D, V> {
        match self {
            Self::Internal(internode) => internode,
            Self::Leaf(leaf) => leaf.internode(),
        }
    }
}

impl<D, V, L> PartialEq for NodePayloadVc<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Serializable + Clone + Debug,
    L: VcLeafAdapter<D, V>,
{
    fn eq(&self, other: &Self) -> bool {
        self.get_internal().vc.serialize() == other.get_internal().vc.serialize()
    }
}
impl<D, V, L> Eq for NodePayloadVc<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Serializable + Clone + Debug,
    L: VcLeafAdapter<D, V>,
{
}

impl<D, V, L> Serializable for NodePayloadVc<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Serializable + Clone + Debug,
    L: VcLeafAdapter<D, V>,
{
    fn serialize(&self) -> Vec<u8> {
        match self {
            Self::Internal(internal) => {
                let mut out = Vec::with_capacity(1);
                out.push(0x00);
                out.extend(internal.serialize());
                out
            }
            Self::Leaf(leaf) => {
                let mut out = Vec::with_capacity(1);
                out.push(0x01);
                out.extend(leaf.serialize());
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
                VectorTreeNode::<D, V>::deserialize_as_a_unit(bytes, begin)?,
            )),
            0x01 => Ok(Self::Leaf(L::deserialize_as_a_unit(bytes, begin)?)),
            _ => Err(DecodingError::BytesNotEnough),
        }
    }
}

impl<D, V, L> Mergeable for NodePayloadVc<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    L: VcLeafAdapter<D, V>,
{
    fn merge(lch: &Self, rch: &Self) -> Self {
        let parent = VectorTreeNode::<D, V>::merge(lch.get_internal(), rch.get_internal());
        Self::Internal(parent)
    }
    fn verify_merge(_lch: &Self, _rch: &Self) -> bool {
        true
    }
}

impl<D, V, L> Paddable for NodePayloadVc<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    L: VcLeafAdapter<D, V>,
{
    fn padding(_idx: &TreeIndex, _secret: &Secret) -> Self {
        Self::Internal(VectorTreeNode::<D, V>::default())
    }
}

impl<D, V, L> ProofExtractable for NodePayloadVc<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    L: VcLeafAdapter<D, V>,
{
    type ProofNode = VectorTreeNode<D, V>;
    fn get_proof_node(&self) -> Self::ProofNode {
        match self {
            Self::Internal(n) => n.clone(),
            Self::Leaf(lf) => lf.internode().clone(),
        }
    }
}

impl<D, V, L> Rand for NodePayloadVc<D, V, L>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    VectorTreeNode<D, V>: Rand,
    L: VcLeafAdapter<D, V> + Rand,
{
    fn randomize(&mut self) {
        let mut n = VectorTreeNode::<D, V>::default();
        n.randomize();
        *self = Self::Internal(n);
    }
}
