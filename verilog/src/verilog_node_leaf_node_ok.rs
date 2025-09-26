use crate::traits::VectorCommitmentForVerilog;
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
pub type SMTLeaf<D, V> = SparseMerkleTree<NodePayload<D, V>>;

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

//新增：叶子节点
#[derive(Debug)]
pub struct LeafVectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    //位置集，可按需改成TreeIndex
    pub positions: Vec<u64>,
    pub values: Vec<<V as VectorCommitmentForVerilog>::Element>,
    //值结合,暂时先把值设为commitment
    // pub leaf_vc: <V as VectorCommitmentForVerilog>::Commitment,
    //存储的vector和hash
    pub internode: HashVectorTreeNode<D, V>,
}

impl<D, V> LeafVectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Element:
        CanonicalSerialize + CanonicalDeserialize + Clone + Debug,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug + Serializable,
{
    pub fn new_leaf(
        positions: Vec<u64>,
        values: Vec<<V as VectorCommitmentForVerilog>::Element>,
        vc: <V as VectorCommitmentForVerilog>::Commitment,
    ) -> Self {
        let pos_bytes = encode_positions_as_le_bytes(&positions);
        let val_bytes = encode_values_canonical(&values);
        let vc_bytes = vc.serialize();
        let mut buf =
            Vec::with_capacity(4 + pos_bytes.len() + 4 + val_bytes.len() + 4 + vc_bytes.len());
        buf.extend((pos_bytes.len() as u32).to_le_bytes());
        buf.extend(&pos_bytes);
        buf.extend((val_bytes.len() as u32).to_le_bytes());
        buf.extend(&val_bytes);
        buf.extend((vc_bytes.len() as u32).to_le_bytes());
        buf.extend(&vc_bytes);
        let leaf_hash = hash_to_vec(&D::default, &buf);
        let internode = HashVectorTreeNode::<D, V> {
            hash: leaf_hash,
            vc,
            phantom: PhantomData,
        };
        Self {
            positions,
            values,
            internode,
        }
    }
}

impl<D, V> Clone for LeafVectorTreeNode<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    HashVectorTreeNode<D, V>: Clone,
    <V as VectorCommitmentForVerilog>::Element: Clone,
{
    fn clone(&self) -> Self {
        Self {
            internode: self.internode.clone(),
            positions: self.positions.clone(),
            values: self.values.clone(),
        }
    }
}

//使用统一的节点类型
#[derive(Debug)]
pub enum NodePayload<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    Internal(HashVectorTreeNode<D, V>),
    Leaf(LeafVectorTreeNode<D, V>),
}

impl<D, V> Default for NodePayload<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    HashVectorTreeNode<D, V>: Default,
{
    fn default() -> Self {
        NodePayload::Internal(HashVectorTreeNode::<D, V>::default())
    }
}

impl<D, V> Clone for NodePayload<D, V>
where
    D: Default + core::fmt::Debug + GeneralHasher, // 不需要 D: Clone
    V: Clone + core::fmt::Debug + VectorCommitmentForVerilog,
    // 只要求内部两种节点可 Clone（通常即可）
    HashVectorTreeNode<D, V>: Clone,
    LeafVectorTreeNode<D, V>: Clone,
{
    fn clone(&self) -> Self {
        match self {
            NodePayload::Internal(internal) => NodePayload::Internal(internal.clone()),
            NodePayload::Leaf(leaf) => NodePayload::Leaf(leaf.clone()),
        }
    }
}

impl<D, V> NodePayload<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    pub fn internal(internal: HashVectorTreeNode<D, V>) -> Self {
        Self::Internal(internal)
    }
    pub fn leaf(leaf: LeafVectorTreeNode<D, V>) -> Self {
        Self::Leaf(leaf)
    }

    //统一获得“面向父节点合并的”internal node
    pub fn get_internal(&self) -> &HashVectorTreeNode<D, V> {
        match self {
            NodePayload::Internal(internal) => internal,
            NodePayload::Leaf(leaf) => &leaf.internode,
        }
    }
}

impl<D, V> PartialEq for NodePayload<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn eq(&self, other: &Self) -> bool {
        // 只比较“可见视图” = internode
        self.get_internal() == other.get_internal()
    }
}

impl<D, V> Eq for NodePayload<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
}

//Traits 实现
impl<D, V> Mergeable for NodePayload<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Debug + Serializable,
{
    fn merge(lch: &Self, rch: &Self) -> Self {
        let parent = HashVectorTreeNode::<D, V>::merge(lch.get_internal(), rch.get_internal());
        NodePayload::Internal(parent)
    }
    fn verify_merge(_lch: &Self, _rch: &Self) -> bool {
        true
    }
}

impl<D, V> Paddable for NodePayload<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn padding(_idx: &TreeIndex, _secret: &Secret) -> Self {
        NodePayload::Internal(HashVectorTreeNode::<D, V>::default())
    }
}

impl<D, V> ProofExtractable for NodePayload<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    type ProofNode = HashVectorTreeNode<D, V>;
    fn get_proof_node(&self) -> Self::ProofNode {
        match self {
            NodePayload::Internal(internal) => internal.clone(),
            NodePayload::Leaf(leaf) => leaf.internode.clone(),
        }
    }
}

impl<D, V> Serializable for NodePayload<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Serializable,
    <V as VectorCommitmentForVerilog>::Element:
        CanonicalSerialize + CanonicalDeserialize + Clone + Debug,
{
    fn serialize(&self) -> Vec<u8> {
        match self {
            NodePayload::Internal(internal) => {
                let mut out = Vec::with_capacity(1 + D::OUTPUT_SIZE as usize + 128);
                out.push(0x00);
                out.extend(internal.serialize());
                out
            }
            NodePayload::Leaf(leaf) => {
                let mut out = Vec::new();
                out.push(0x01);
                //internode
                out.extend(leaf.internode.serialize());
                //positions
                let pos_len_u32 =
                    u32::try_from(leaf.positions.len()).expect("positions.len() exceeds u32");
                out.extend(pos_len_u32.to_le_bytes());
                for p in &leaf.positions {
                    out.extend(p.to_le_bytes()); // u64 LE
                }
                // values
                let val_len_u32 =
                    u32::try_from(leaf.values.len()).expect("values.len() exceeds u32");
                out.extend(val_len_u32.to_le_bytes());
                for v in &leaf.values {
                    let mut vb = Vec::new();
                    v.serialize_compressed(&mut vb)
                        .expect("ark serialize failed");
                    out.extend((vb.len() as u32).to_le_bytes());
                    out.extend(vb);
                }
                out
            }
        }
    }
    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: std::marker::Sized,
    {
        if *begin >= bytes.len() {
            return Err(DecodingError::BytesNotEnough);
        }
        let tag = bytes[*begin];
        *begin += 1;
        match tag {
            0x00 => {
                //internal
                let internal = HashVectorTreeNode::<D, V>::deserialize_as_a_unit(bytes, begin)?;
                Ok(NodePayload::Internal(internal))
            }
            0x01 => {
                //leaf
                let internalnode = HashVectorTreeNode::<D, V>::deserialize_as_a_unit(bytes, begin)?;
                //positions
                if bytes.len() - *begin < 4 {
                    return Err(DecodingError::BytesNotEnough);
                }
                let pos_len =
                    u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
                *begin += 4;

                let mut positions = Vec::with_capacity(pos_len);
                for _ in 0..pos_len {
                    if bytes.len() - *begin < 8 {
                        return Err(DecodingError::BytesNotEnough);
                    }
                    let p = u64::from_le_bytes(bytes[*begin..*begin + 8].try_into().unwrap());
                    *begin += 8;
                    positions.push(p);
                }
                // values
                if bytes.len() - *begin < 4 {
                    return Err(DecodingError::BytesNotEnough);
                }
                let val_len =
                    u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
                *begin += 4;

                let mut values = Vec::with_capacity(val_len);
                for _ in 0..val_len {
                    if bytes.len() - *begin < 4 {
                        return Err(DecodingError::BytesNotEnough);
                    }
                    let l =
                        u32::from_le_bytes(bytes[*begin..*begin + 4].try_into().unwrap()) as usize;
                    *begin += 4;

                    if bytes.len() - *begin < l {
                        return Err(DecodingError::BytesNotEnough);
                    }

                    // 严格在 [*begin .. *begin + l] 上解码 Element
                    let slice = &bytes[*begin..*begin + l];
                    let mut cursor = Cursor::new(slice);
                    let v = <V as VectorCommitmentForVerilog>::Element::deserialize_compressed(
                        &mut cursor,
                    )
                    .map_err(|_| DecodingError::BytesNotEnough)?;
                    if cursor.position() as usize != l {
                        return Err(DecodingError::BytesNotEnough);
                    }
                    *begin += l;
                    values.push(v);
                }
                Ok(NodePayload::Leaf(LeafVectorTreeNode {
                    internode: internalnode,
                    positions,
                    values,
                }))
            }
            _ => Err(DecodingError::BytesNotEnough),
        }
    }
}

impl<D, V> Rand for NodePayload<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Serializable,
    <V as VectorCommitmentForVerilog>::Element: Serializable + Clone + Debug,
    HashVectorTreeNode<D, V>: Rand,
{
    fn randomize(&mut self) {
        let mut internal = HashVectorTreeNode::<D, V>::default();
        internal.randomize();
        *self = NodePayload::Internal(internal);
    }
}

// impl<D, V> TypeName for NodePayload<D, V>
// where
//     D: Default + Debug + GeneralHasher, /* + Clone (仅需时添加) */
//     V: Clone + Debug + VectorCommitmentForVerilog,
// {
//     fn type_name() -> String {
//         "NodePayload<Internal|Leaf>".to_string()
//     }
// }

fn encode_positions_as_le_bytes(positions: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + positions.len() * 8);
    out.extend((positions.len() as u32).to_le_bytes());
    for p in positions {
        out.extend(p.to_le_bytes());
    }
    out
}

fn encode_values_canonical<E: CanonicalSerialize>(values: &[E]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend((values.len() as u32).to_le_bytes());
    for v in values {
        let mut vb = Vec::new();
        v.serialize_compressed(&mut vb)
            .expect("ark serialize failed");
        out.extend((vb.len() as u32).to_le_bytes());
        out.extend(vb);
    }
    out
}
