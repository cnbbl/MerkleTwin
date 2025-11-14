#![allow(dead_code)]
use crate::tree::TreeDigest;
use crate::vector::{
    add_proof, add_scaled_affine, adjust_proof_with_u, remap_vector_index_to_root_of_unity_index,
    VcKzg,
};
use crate::{forest, tree};
use crate::{
    forest::{ForestIndex, ForestIndexProof, MTForest},
    traits::Verilog,
    verilog_node::HashVectorTreeNode,
};
use acc_rsa::hash::blake3::Blake3;
use acc_rsa::hash::{hash_to_vec, GeneralHasher};
use ark_bls12_381::Bls12_381;
use ark_ec::pairing::Pairing;
use smtree::{
    error::DecodingError,
    index::TreeIndex,
    pad_secret::ALL_ZEROS_SECRET,
    proof::MerkleProof,
    traits::{InclusionProvable, Mergeable, Paddable, ProofExtractable, Rand, Serializable},
    tree::SparseMerkleTree,
    utils::{bytes_to_usize, print_output, usize_to_bytes},
};
use std::arch::x86_64::_SIDD_LEAST_SIGNIFICANT;
use std::collections::HashMap;
use std::default;
use std::fmt::Debug;
use std::hash::Hash;
use std::path::Prefix;
use std::sync::Arc;

use acc_kzg::{self, add_vc, get_domain_size, new_vector};
use ark_std::rand::Rng;
use std::mem;

use crate::precompute_node::{NodePayloadVc, VcSMT, VectorLeafNode};
use crate::store::create_db;
use crate::store::load_precompute_row;
use crate::traits::PrefixLeafAccess;
use crate::traits::VectorLeafAccess;
use crate::utils::try_from_field_to_usize;
use crate::verilog_node::{delta_from_kv, MerkleLeafNode, NodePayload, PrefixLeafNode, SMTLeaf};
use crate::{
    forest::{ForestAppendProof, ForestDigest},
    traits::VectorCommitmentForVerilog,
};
use acc_kzg::kzg::Commitment as KzgCommitment;
use acc_kzg::kzg::{
    compute_sca_inverse, interpolate_L, parallel_compute_lagrange_basis,
    parallel_compute_sca_inverse, parallel_interpolate_poly, parallel_interpolate_u,
    EvaluationProof,
};
use ark_ec::AffineRepr;
use ark_ec::CurveGroup;
use ark_ff::Field;
use ark_std::Zero;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BitVector(pub Vec<bool>);

impl Serializable for BitVector {
    fn serialize(&self) -> Vec<u8>
    where
        Self: Sized,
    {
        let mut vec: Vec<u8> = Vec::new();
        let mut bytes = usize_to_bytes(self.0.len(), (usize::BITS / 8) as usize);
        vec.append(&mut bytes);

        for i in 0..self.0.len() / 3 + 1 {
            let mut byte = 0u8;
            for j in 0..3 {
                byte <<= 1;
                if i * 3 + j < self.0.len() {
                    byte += self.0[i * 3 + j] as u8;
                }
            }
            vec.push(byte);
        }
        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let mut res = vec![];
        let vec_size = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;

        for i in 0..vec_size / 3 + 1 {
            for j in 0..3 {
                if i * 3 + j >= vec_size {
                    break;
                }
                if (bytes[*begin] >> (3 - j - 1)) & 1 == 1 {
                    res.push(true);
                } else {
                    res.push(false);
                }
            }
            *begin += 1;
        }
        Ok(BitVector(res))
    }
}

#[derive(Debug, Clone)]
pub struct VerilogProveKey<V: VectorCommitmentForVerilog> {
    // 后续需要accumulator，加 acc proverkeys
    pub vc: V::ProverKeys,
}

#[derive(Debug, Clone)]
pub struct VerilogPublicParam<V: VectorCommitmentForVerilog> {
    pub vc: V::PublicParam,
}

#[derive(Debug, Clone)]
pub struct VerilogDigest<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug,
    NodePayload<D, V, PrefixLeafNode<D, V>>:
        Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
    NodePayloadVc<D, V, VectorLeafNode<D, V>>:
        Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <NodePayloadVc<D, V, VectorLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
{
    pub epoch: usize,
    pub cnt: usize,
    pub com: <V as VectorCommitmentForVerilog>::Commitment, //prefix tree commitment
    pub forest: ForestDigest<D, V>,
    pub tree: <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode,
    pub vector_tree: <NodePayloadVc<D, V, VectorLeafNode<D, V>> as ProofExtractable>::ProofNode,
}

impl<D: Default + Debug + Clone + GeneralHasher, V: Clone + Debug + VectorCommitmentForVerilog>
    VerilogDigest<D, V>
where
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug,
    NodePayload<D, V, PrefixLeafNode<D, V>>:
        Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
    NodePayloadVc<D, V, VectorLeafNode<D, V>>:
        Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <NodePayloadVc<D, V, VectorLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
{
    pub fn new(
        epoch: usize,
        cnt: usize,
        com: <V as VectorCommitmentForVerilog>::Commitment,
        forest: ForestDigest<D, V>,
        tree: <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode,
        vector_tree: <NodePayloadVc<D, V, VectorLeafNode<D, V>> as ProofExtractable>::ProofNode,
    ) -> Self {
        Self {
            epoch,
            cnt,
            com,
            forest,
            tree,
            vector_tree,
        }
    }
}

impl<D: Default + Debug + GeneralHasher, V: Clone + Debug + VectorCommitmentForVerilog> Serializable
    for VerilogDigest<D, V>
where
    <V as VectorCommitmentForVerilog>::Commitment: Serializable,
    ForestDigest<D, V>: Serializable,
    ForestAppendProof<D, V>: Serializable,
    <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode: Serializable,
    <NodePayloadVc<D, V, VectorLeafNode<D, V>> as ProofExtractable>::ProofNode: Serializable,
{
    fn serialize(&self) -> Vec<u8> {
        let mut vec = Vec::new();

        // epoch: usize
        let mut bytes = usize_to_bytes(self.epoch, (usize::BITS / 8) as usize);
        vec.append(&mut bytes);

        // cnt: usize
        bytes = usize_to_bytes(self.cnt, (usize::BITS / 8) as usize);
        vec.append(&mut bytes);

        // com: com: <V as VectorCommitmentForVerilog>::Commitment,
        bytes = self.com.serialize();
        vec.append(&mut bytes);

        // forest: ForestDigest<H, V>,
        bytes = self.forest.serialize();
        vec.append(&mut bytes);

        // tree (= ProofNode of NodePayload<..., PrefixLeafNode<...>>)
        bytes = self.tree.serialize();
        vec.append(&mut bytes);

        // vector tree
        bytes = self.vector_tree.serialize();
        vec.append(&mut bytes);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let epoch = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;
        let cnt = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;
        let com =
            <V as VectorCommitmentForVerilog>::Commitment::deserialize_as_a_unit(bytes, begin)?;
        let forest = ForestDigest::<D, V>::deserialize_as_a_unit(bytes, begin)?;
        let tree =
            <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode::deserialize_as_a_unit(
                bytes, begin,
            )?;
        let vector_tree =
            <NodePayloadVc<D, V, VectorLeafNode<D, V>> as ProofExtractable>::ProofNode
                ::deserialize_as_a_unit(bytes, begin)?;
        Ok(Self {
            epoch,
            cnt,
            com,
            forest,
            tree,
            vector_tree,
        })
    }
}

#[derive(Debug, Clone)]
pub struct AppendProof<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug,
    NodePayload<D, V, MerkleLeafNode<D, V>>:
        Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <NodePayload<D, V, MerkleLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
    <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
    NodePayloadVc<D, V, VectorLeafNode<D, V>>:
        Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <NodePayloadVc<D, V, VectorLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
{
    pub cnt: usize,
    // pub elem: NodePayload<D, V, MerkleLeafNode<D, V>>,
    // pub elem_leaf: NodePayload<D, V, PrefixLeafNode<D, V>>,
    // pub vector_tree: <NodePayloadVc<V, VectorLeafNode<V>> as ProofExtractable>::ProofNode,
    // pub tree: <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode,
    // pub forest: ForestDigest<D, V>,
    pub insert_proof: ForestAppendProof<D, V>,
    // pub prefix_insert_proof: MerkleProof<NodePayload<D, V, PrefixLeafNode<D, V>>>, //这个要删掉
    // pub elem_vector: NodePayloadVc<D, V, VectorLeafNode<D, V>>,
    pub vector_index_proof: MerkleProof<NodePayloadVc<D, V, VectorLeafNode<D, V>>>,
}

impl<D: Default + Debug + GeneralHasher, V: Clone + Debug + VectorCommitmentForVerilog> Serializable
    for AppendProof<D, V>
where
    <V as VectorCommitmentForVerilog>::Commitment: Serializable,
    ForestDigest<D, V>: Serializable,
    ForestAppendProof<D, V>: Serializable,
    NodePayload<D, V, MerkleLeafNode<D, V>>: Serializable,
    <NodePayload<D, V, MerkleLeafNode<D, V>> as ProofExtractable>::ProofNode: Serializable,
    <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode: Serializable,
    MerkleProof<NodePayload<D, V, PrefixLeafNode<D, V>>>: Serializable,
    NodePayload<D, V, PrefixLeafNode<D, V>>: Serializable,
    NodePayloadVc<D, V, VectorLeafNode<D, V>>: Serializable,
    MerkleProof<NodePayloadVc<D, V, VectorLeafNode<D, V>>>: Serializable,
    <NodePayloadVc<D, V, VectorLeafNode<D, V>> as ProofExtractable>::ProofNode: Serializable,
{
    fn serialize(&self) -> Vec<u8> {
        let mut vec = Vec::new();

        // cnt: usize
        let mut bytes = usize_to_bytes(self.cnt, (usize::BITS / 8) as usize);
        vec.append(&mut bytes);

        //elem: <HashVectorTreeNode<D, V> as ProofExtractable>::ProofNode,
        // bytes = self.elem.serialize();
        // vec.append(&mut bytes);

        // bytes = self.elem_leaf.serialize();
        // vec.append(&mut bytes);

        // bytes = <NodePayloadVc<V, VectorLeafNode<V>> as ProofExtractable>::ProofNode::serialize(
        //     &self.vector_tree,
        // );
        // vec.append(&mut bytes);

        // bytes = <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode::serialize(
        //     &self.tree,
        // );
        // vec.append(&mut bytes);

        // // forest: ForestDigest<D, V>
        // bytes = self.forest.serialize();
        // vec.append(&mut bytes);

        // insert_proof: ForestAppendProof<D, V>
        bytes = self.insert_proof.serialize();
        vec.append(&mut bytes);

        // prefix_insert_proof: MerkleProof<HashVectorTreeNode<D, V>>
        // bytes = self.prefix_insert_proof.serialize();
        // vec.append(&mut bytes);

        // bytes = self.elem_vector.serialize();
        // vec.append(&mut bytes);

        bytes = self.vector_index_proof.serialize();
        vec.append(&mut bytes);

        vec
    }
    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let cnt = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;
        // let elem = NodePayload::<D, V, MerkleLeafNode<D, V>>::deserialize_as_a_unit(bytes, begin)?;
        // let elem_leaf =
        //     NodePayload::<D, V, PrefixLeafNode<D, V>>::deserialize_as_a_unit(bytes, begin)?;
        // let vector_tree = <NodePayloadVc<V, VectorLeafNode<V>> as ProofExtractable>
        //     ::ProofNode::deserialize_as_a_unit(bytes, begin)?;
        // let tree =
        //     <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode::deserialize_as_a_unit(bytes, begin)?;
        // let forest = ForestDigest::<D, V>::deserialize_as_a_unit(bytes, begin)?;
        let insert_proof = ForestAppendProof::<D, V>::deserialize_as_a_unit(bytes, begin)?;
        // let prefix_insert_proof =
        //     MerkleProof::<NodePayload<D, V, PrefixLeafNode<D, V>>>::deserialize_as_a_unit(
        //         bytes, begin,
        //     )?;
        // let elem_vector =
        //     NodePayloadVc::<D, V, VectorLeafNode<D, V>>::deserialize_as_a_unit(bytes, begin)?;
        let vector_index_proof =
            MerkleProof::<NodePayloadVc<D, V, VectorLeafNode<D, V>>>::deserialize_as_a_unit(
                bytes, begin,
            )?;
        Ok(Self {
            cnt,
            // elem,
            // elem_leaf,
            // vector_tree,
            // tree,
            // forest,
            insert_proof,
            // prefix_insert_proof,
            // elem_vector,
            vector_index_proof,
        })
    }
}

#[derive(Debug, Clone)]
pub struct LookupLeaves<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug,
    NodePayloadVc<D, V, VectorLeafNode<D, V>>:
        Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <NodePayloadVc<D, V, VectorLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
    NodePayload<D, V, PrefixLeafNode<D, V>>:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
{
    pub node: NodePayload<D, V, MerkleLeafNode<D, V>>, // Merkle 叶子节点
    pub prefix_node: NodePayload<D, V, PrefixLeafNode<D, V>>, // Prefix 叶子节点
    pub vector_node: NodePayloadVc<D, V, VectorLeafNode<D, V>>, // Vector 叶子节点
}

impl<D: Default + Debug + GeneralHasher, V: Clone + Debug + VectorCommitmentForVerilog> Serializable
    for LookupLeaves<D, V>
where
    <V as VectorCommitmentForVerilog>::Commitment: Serializable,
    ForestIndexProof<D, V>: Serializable,
    NodePayload<D, V, MerkleLeafNode<D, V>>: Serializable,
    MerkleProof<NodePayload<D, V, PrefixLeafNode<D, V>>>: Serializable,
    NodePayload<D, V, PrefixLeafNode<D, V>>: Serializable,
    NodePayloadVc<D, V, VectorLeafNode<D, V>>: Serializable,
    MerkleProof<NodePayloadVc<D, V, VectorLeafNode<D, V>>>: Serializable,
{
    fn serialize(&self) -> Vec<u8> {
        let mut vec = Vec::new();

        // leaf: HashVectorTreeNode<D, V>
        let mut bytes = self.node.serialize();
        vec.append(&mut bytes);

        let mut bytes = self.prefix_node.serialize();
        vec.append(&mut bytes);

        let mut bytes = self.vector_node.serialize();
        vec.append(&mut bytes);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let node = NodePayload::<D, V, MerkleLeafNode<D, V>>::deserialize_as_a_unit(bytes, begin)?;
        let prefix_node =
            NodePayload::<D, V, PrefixLeafNode<D, V>>::deserialize_as_a_unit(bytes, begin)?;
        let vector_node =
            NodePayloadVc::<D, V, VectorLeafNode<D, V>>::deserialize_as_a_unit(bytes, begin)?;

        Ok(Self {
            node,
            prefix_node,
            vector_node,
        })
    }
}

//lookup proof
#[derive(Debug, Clone)]
pub struct LookupProof<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug,
    NodePayloadVc<D, V, VectorLeafNode<D, V>>:
        Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <NodePayloadVc<D, V, VectorLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
    NodePayload<D, V, PrefixLeafNode<D, V>>:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
{
    pub key_index: usize,
    // pub epoch: usize,
    // pub com_delta: usize,
    pub forest_proof: ForestIndexProof<D, V>,
    pub prefix_lookup_proof: MerkleProof<NodePayload<D, V, PrefixLeafNode<D, V>>>,

    pub vector_lookup_proof: MerkleProof<NodePayloadVc<D, V, VectorLeafNode<D, V>>>,
}

impl<D: Default + Debug + GeneralHasher, V: Clone + Debug + VectorCommitmentForVerilog> Serializable
    for LookupProof<D, V>
where
    <V as VectorCommitmentForVerilog>::Commitment: Serializable,
    ForestIndexProof<D, V>: Serializable,
    NodePayload<D, V, MerkleLeafNode<D, V>>: Serializable,
    MerkleProof<NodePayload<D, V, PrefixLeafNode<D, V>>>: Serializable,
    NodePayload<D, V, PrefixLeafNode<D, V>>: Serializable,
    NodePayloadVc<D, V, VectorLeafNode<D, V>>: Serializable,
    MerkleProof<NodePayloadVc<D, V, VectorLeafNode<D, V>>>: Serializable,
{
    fn serialize(&self) -> Vec<u8> {
        let mut vec = Vec::new();

        // key_index: usize
        let mut bytes = usize_to_bytes(self.key_index, (usize::BITS / 8) as usize);
        vec.append(&mut bytes);

        // // epoch: usize
        // bytes = usize_to_bytes(self.epoch, (usize::BITS / 8) as usize);
        // vec.append(&mut bytes);

        // com_delta: usize
        // bytes = usize_to_bytes(self.com_delta, (usize::BITS / 8) as usize);
        // vec.append(&mut bytes);

        // forest_proof: ForestIndexProof<D, V>
        bytes = self.forest_proof.serialize();
        vec.append(&mut bytes);

        // prefix_lookup_proof: MerkleProof<HashVectorTreeNode<D, V>>
        // bytes = self.prefix_lookup_proof.serialize();
        // vec.append(&mut bytes);

        // leaf: HashVectorTreeNode<D, V>
        // bytes = self.node.serialize();
        // vec.append(&mut bytes);

        // bytes = self.prefix_node.serialize();
        // vec.append(&mut bytes);

        // bytes = self.vector_node.serialize();
        // vec.append(&mut bytes);

        bytes = self.vector_lookup_proof.serialize();
        vec.append(&mut bytes);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let key_index = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;
        // let epoch = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;
        // let com_delta = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;
        let forest_proof = ForestIndexProof::<D, V>::deserialize_as_a_unit(bytes, begin)?;
        let prefix_lookup_proof =
            MerkleProof::<NodePayload<D, V, PrefixLeafNode<D, V>>>::deserialize_as_a_unit(
                bytes, begin,
            )?;
        // let node = NodePayload::<D, V, MerkleLeafNode<D, V>>::deserialize_as_a_unit(bytes, begin)?;
        // let prefix_node =
        //     NodePayload::<D, V, PrefixLeafNode<D, V>>::deserialize_as_a_unit(bytes, begin)?;
        // let vector_node =
        //     NodePayloadVc::<D, V, VectorLeafNode<D, V>>::deserialize_as_a_unit(bytes, begin)?;
        let vector_lookup_proof =
            MerkleProof::<NodePayloadVc<D, V, VectorLeafNode<D, V>>>::deserialize_as_a_unit(
                bytes, begin,
            )?;

        Ok(Self {
            key_index,
            // epoch,
            // com_delta,
            forest_proof,
            prefix_lookup_proof,
            // node,
            // prefix_node,
            // vector_node,
            vector_lookup_proof,
        })
    }
}

pub struct VerilogPlain<
    D: Default + Debug + Clone + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
> where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug,
    NodePayload<D, V, MerkleLeafNode<D, V>>:
        Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <NodePayload<D, V, MerkleLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
    NodePayload<D, V, PrefixLeafNode<D, V>>:
        Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
{
    num_bits: usize,
    epoch: usize,
    com_delta: Vec<u8>,    //
    key_count: usize,      //key的数量
    repeat_per_key: usize, //一个key 对应的value数量
    prefix_com_delta: Vec<V>,
    keys: HashMap<<V as VectorCommitmentForVerilog>::Commitment, usize>, // key => key_index
    elem: NodePayload<D, V, MerkleLeafNode<D, V>>,
    elems: Vec<NodePayload<D, V, MerkleLeafNode<D, V>>>, // key_index => elements
    elem_leaf: NodePayload<D, V, PrefixLeafNode<D, V>>,
    elem_leafs: Vec<NodePayload<D, V, PrefixLeafNode<D, V>>>,
    tree: SparseMerkleTree<NodePayload<D, V, PrefixLeafNode<D, V>>>,
    vector_tree: SparseMerkleTree<NodePayloadVc<D, V, VectorLeafNode<D, V>>>,
    forest: MTForest<D, V>,
}

impl<D, V> Verilog for VerilogPlain<D, V>
where
    D: Default + Debug + Clone + GeneralHasher,
    V: Clone
        + Debug
        + VectorCommitmentForVerilog<
            Commitment = KzgCommitment<<V as VectorCommitmentForVerilog>::Curve>,
            EvaluationProof = acc_kzg::kzg::EvaluationProof<
                <V as VectorCommitmentForVerilog>::Curve,
            >,
            Element = <<V as VectorCommitmentForVerilog>::Curve as Pairing>::ScalarField,
        >,
    KzgCommitment<<V as VectorCommitmentForVerilog>::Curve>: Clone + Debug + Serializable,
    NodePayload<D, V, MerkleLeafNode<D, V>>:
        Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <NodePayload<D, V, MerkleLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
    <V as VectorCommitmentForVerilog>::Commitment: Serializable,
    <V as VectorCommitmentForVerilog>::Element: From<u32>,
    VcSMT<D, V, VectorLeafNode<D, V>>: Clone,
    acc_kzg::kzg::EvaluationProof<<V as VectorCommitmentForVerilog>::Curve>: Clone + Serializable,
    NodePayload<D, V, PrefixLeafNode<D, V>>:
        Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
{
    // type VcElement = V::Element;
    type VcElement = <<V as VectorCommitmentForVerilog>::Curve as Pairing>::ScalarField; //后面还需要改

    type PublicParam = VerilogPublicParam<V>;
    type ProverKeys = VerilogProveKey<V>;
    type Digest = VerilogDigest<D, V>;
    type AppendProof = AppendProof<D, V>;
    type LookupProof = LookupProof<D, V>;
    type LookupLeaves = LookupLeaves<D, V>;

    type G1Aff = <<V as VectorCommitmentForVerilog>::Curve as Pairing>::G1Affine;

    type Element = V::Element;
    type Hasher = D;

    type VC = V;

    fn set_up(n: usize) -> (Self::ProverKeys, Self::PublicParam) {
        let (vc_pk, vc_pp) = V::set_up(n);
        (
            VerilogProveKey { vc: vc_pk },
            VerilogPublicParam { vc: vc_pp },
        )
    }

    fn new(pp: &Self::ProverKeys, num_bits: usize) -> Self {
        let vc = V::new(&pp.vc);
        Self {
            num_bits,
            epoch: 0,
            // com_delta: vec![0u8; D::OUTPUT_SIZE],
            com_delta: vec![0u8; D::OUTPUT_SIZE as usize],
            key_count: 0,
            repeat_per_key: 0,
            prefix_com_delta: vec![vc],
            keys: HashMap::new(),
            elem: NodePayload::<D, V, MerkleLeafNode<D, V>>::default(),
            elems: vec![],
            elem_leaf: NodePayload::<D, V, PrefixLeafNode<D, V>>::default(),
            elem_leafs: vec![],
            tree: SparseMerkleTree::<NodePayload<D, V, PrefixLeafNode<D, V>>>::default(),
            vector_tree: SparseMerkleTree::<NodePayloadVc<D, V, VectorLeafNode<D, V>>>::default(),
            forest: MTForest::<D, V>::default(),
        }
    }

    fn append_process(
        &mut self,
        precompute_tree: &mut VcSMT<Self::Hasher, Self::VC, VectorLeafNode<Self::Hasher, Self::VC>>,
        pp: &Self::ProverKeys,
        height: usize, //prefix tree的height
        key_count: usize,
        repeat_per_key: usize,
    ) -> (TreeIndex, Self::AppendProof, Self::LookupLeaves) {
        let total_appends: usize = key_count * repeat_per_key;

        self.epoch += 1;
        self.key_count = key_count;
        self.repeat_per_key = repeat_per_key;
        self.vector_tree = mem::take(precompute_tree);
        let vector_height = self.vector_tree.get_height();
        let mut list: Vec<(TreeIndex, NodePayload<D, V, PrefixLeafNode<D, V>>)> = Vec::new();
        let mut seed_idx: TreeIndex = TreeIndex::zero(height);
        let mut seed_leaf = PrefixLeafNode::<D, V>::default();
        let mut seed_node = NodePayload::<D, V, PrefixLeafNode<D, V>>::leaf(seed_leaf);
        list.push((seed_idx.clone(), seed_node.clone()));

        self.forest = MTForest::<D, V>::default();
        let mut last_insert_proof = ForestAppendProof::<D, V>::new();
        self.tree = SparseMerkleTree::<NodePayload<D, V, PrefixLeafNode<D, V>>>::new(height);
        self.tree.build(&list, &ALL_ZEROS_SECRET);
        // let log_domain_size = get_domain_size(n);
        let positions = 1usize << height; //可容纳的叶子数量
        let vector_positions = 1usize << vector_height; //vector tree的叶子数量
        let mut remapped_evals: Vec<V::Element> =
            vec![<V as VectorCommitmentForVerilog>::Element::from(0u32); vector_positions];
        // 逐 pos 追加，总共 512 * 10 = 5120 次
        for pos in 0..total_appends {
            let key = pos / repeat_per_key; // key: 0..511
            let remapped_index =
                remap_vector_index_to_root_of_unity_index(key as usize, vector_height);
            remapped_evals[remapped_index] =
                <V as VectorCommitmentForVerilog>::Element::from(key as u32);
            let vector_idx = TreeIndex::from_u64(
                self.vector_tree.get_height(),
                (key % vector_positions) as u64,
            );
            let vector_leaf = self
                .vector_tree
                .get_vector_prefix_leaf(&vector_idx)
                .expect("index out of range");
            let (lang_aff, u_aff, pi_ref): (
                &Self::G1Aff,
                &<V as VectorCommitmentForVerilog>::Commitment,
                &<V as VectorCommitmentForVerilog>::EvaluationProof,
            ) = match &vector_leaf {
                NodePayloadVc::<D, V, VectorLeafNode<D, V>>::Leaf(leaf) => (
                    &leaf.lang_vc.0,
                    &leaf.u_vc,
                    leaf.proof.as_ref().expect("missing proof"),
                ),
                _ => panic!("expected a leaf at idx {:?}", vector_idx),
            };
            let root_vc = self.vector_tree.get_root_raw().get_internal().vc.clone();
            let base_vc: &Self::G1Aff = &root_vc.0;
            let value_i = <V as VectorCommitmentForVerilog>::Element::from(pos as u32);
            let delta = delta_from_kv::<D, V, _>(key as u64, &value_i);
            let commit: Self::G1Aff = add_scaled_affine(base_vc, lang_aff, 1, &delta);
            let vc_new: KzgCommitment<<V as VectorCommitmentForVerilog>::Curve> =
                KzgCommitment::<<V as VectorCommitmentForVerilog>::Curve>(commit);
            let proof_acc = adjust_proof_with_u::<<V as VectorCommitmentForVerilog>::Curve>(
                pi_ref, u_aff, 1, &delta,
            );
            // println!(
            //     "key: {}, value_i: {:?}, merkle tree vc_new: {:?}, proof_acc: {:?}",
            //     key, value_i, vc_new, proof_acc
            // );
            let idx = TreeIndex::from_u64(self.tree.get_height(), key as u64);
            let index_list = vec![idx];
            let pre_prefix_leaf = self
                .tree
                .get_prefix_leaf(&index_list[0])
                .unwrap_or_else(|| {
                    // eprintln!(
                    //     "prefix leaf not found at {:?}, using default leaf",
                    //     index_list[0]
                    // );
                    NodePayload::<D, V, PrefixLeafNode<D, V>>::leaf(
                        PrefixLeafNode::<D, V>::default(),
                    )
                });
            let mut pre_values_slice: &[<V as VectorCommitmentForVerilog>::Element] = &[];
            let mut pre_prefix_value_stash = <V as VectorCommitmentForVerilog>::Element::zero();
            let zero_aff: Self::G1Aff = Self::G1Aff::zero();
            let mut pre_prefix_com_stash: KzgCommitment<<V as VectorCommitmentForVerilog>::Curve> =
                KzgCommitment::<<V as VectorCommitmentForVerilog>::Curve>(zero_aff);
            let mut pre_prefix_proof_stash: EvaluationProof<
                <V as VectorCommitmentForVerilog>::Curve,
            > = EvaluationProof::<<V as VectorCommitmentForVerilog>::Curve>(Self::G1Aff::zero());

            let (pre_values, pre_prefix_value, pre_prefix_com, pre_prefix_proof): (
                &[<V as VectorCommitmentForVerilog>::Element],
                &<V as VectorCommitmentForVerilog>::Element,
                &<V as VectorCommitmentForVerilog>::Commitment,
                &<V as VectorCommitmentForVerilog>::EvaluationProof,
            ) = match &pre_prefix_leaf {
                NodePayload::Leaf(PrefixLeafNode {
                    values,
                    delta_all,
                    vc,
                    proof: Some(pi),
                    ..
                }) => (values.as_slice(), delta_all, vc, pi),
                NodePayload::Leaf(_) => {
                    // eprintln!("leaf found but proof is None");
                    pre_values_slice = &[];
                    pre_prefix_value_stash = <V as VectorCommitmentForVerilog>::Element::zero();
                    pre_prefix_com_stash =
                        KzgCommitment::<<V as VectorCommitmentForVerilog>::Curve>(zero_aff);
                    pre_prefix_proof_stash = EvaluationProof::<
                        <V as VectorCommitmentForVerilog>::Curve,
                    >(Self::G1Aff::zero());
                    (
                        pre_values_slice,
                        &pre_prefix_value_stash,
                        &pre_prefix_com_stash,
                        &pre_prefix_proof_stash,
                    )
                }
                _ => {
                    // eprintln!("expected vector leaf");
                    pre_values_slice = &[];
                    pre_prefix_value_stash = <V as VectorCommitmentForVerilog>::Element::zero();
                    pre_prefix_com_stash =
                        KzgCommitment::<<V as VectorCommitmentForVerilog>::Curve>(zero_aff);
                    pre_prefix_proof_stash = EvaluationProof::<
                        <V as VectorCommitmentForVerilog>::Curve,
                    >(Self::G1Aff::zero());
                    (
                        pre_values_slice,
                        &pre_prefix_value_stash,
                        &pre_prefix_com_stash,
                        &pre_prefix_proof_stash,
                    )
                }
            };
            let delta_all = pre_prefix_value.clone();

            let i_key = remapped_evals[remapped_index].clone();
            let merkle_eval = i_key.clone() + delta.clone();
            let merkle_leaf = MerkleLeafNode::<D, V>::new_leaf(
                key,
                pos,
                value_i,
                merkle_eval,
                delta_all,
                vc_new.clone(),
                Some(proof_acc.clone()),
            );
            let merkle_payload = NodePayload::<D, V, MerkleLeafNode<D, V>>::leaf(merkle_leaf);
            self.elem = merkle_payload.clone();

            self.elems.push(merkle_payload.clone());
            // prefix tree leaf node content
            let prefix_delta_all = pre_prefix_value.clone() + merkle_eval.clone();
            // 这里应该使用同态更新
            let prefix_vc_new = add_vc(&pre_prefix_com, &vc_new);
            let prefix_proof_acc = add_proof(pre_prefix_proof, &proof_acc);
            // println!(
            //     "key: {}, value_i: {:?}, prefix tree vc_new: {:?}, proof_acc: {:?}",
            //     key, value_i, prefix_vc_new, prefix_proof_acc
            // );
            let mut values_new: Vec<<V as VectorCommitmentForVerilog>::Element> =
                pre_values.to_vec();
            values_new.push(value_i.clone());
            let prefix_leaf = PrefixLeafNode::<D, V>::new_leaf(
                key,
                vec![pos],
                values_new,
                merkle_eval.clone(),
                prefix_delta_all,
                prefix_vc_new.clone(),
                Some(prefix_proof_acc.clone()),
            );
            let payload = NodePayload::<D, V, PrefixLeafNode<D, V>>::leaf(prefix_leaf);
            self.elem_leaf = payload.clone();
            self.elem_leafs.push(payload.clone());
            // println!("idx:{:?},", idx);
            last_insert_proof = self.forest.append(&merkle_payload);
            self.tree.update(&idx, payload, &ALL_ZEROS_SECRET);
        }
        // print_output(&self.tree);
        let forest_leaf = self.elems[total_appends - 1].clone();
        let forest_com = self.forest.get_digest().get_vc().clone();
        let prefix_com = self.tree.get_root_raw().get_internal().vc.clone();
        // println!("forest_com:{:?}, prefix_com:{:?}", forest_com, prefix_com);
        assert_eq!(forest_com, prefix_com);
        let last_key = key_count - 1;
        let index_list = vec![TreeIndex::from_u64(self.tree.get_height(), last_key as u64)];
        // let prefix_proof =
        //     MerkleProof::<NodePayload<D, V, PrefixLeafNode<D, V>>>::generate_inclusion_proof(
        //         &self.tree,
        //         &index_list,
        //     )
        //     .unwrap();
        let last_prefix_leaf = self
            .tree
            .get_prefix_leaf(&index_list[0])
            .expect("prefix leaf should exist")
            .clone();
        // let leaf_proof_node =
        //     <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::get_proof_node(
        //         &last_prefix_leaf,
        //     );
        // println!("leaf_proof_node: {:?}", leaf_proof_node);
        // assert_eq!(
        //     prefix_proof.verify(&leaf_proof_node, &self.tree.get_root()),
        //     true
        // );
        let vector_index_list = vec![TreeIndex::from_u64(
            self.vector_tree.get_height(),
            (last_key % vector_positions) as u64,
        )];
        let vector_lookup_proof =
            MerkleProof::<NodePayloadVc<D, V, VectorLeafNode<D, V>>>::generate_inclusion_proof(
                &self.vector_tree,
                &vector_index_list,
            )
            .unwrap();
        let vector_node = self
            .vector_tree
            .get_vector_prefix_leaf(&vector_index_list[0])
            .unwrap();
        self.num_bits = total_appends;

        // let forest_proof =
        //proof和digest
        // VerilogDigest::<D, V>::new(self.epoch, n, prefix_com, forest.get_digest());
        let append_proof = AppendProof::<D, V> {
            cnt: total_appends,
            insert_proof: last_insert_proof,
            // prefix_insert_proof: prefix_proof,
            vector_index_proof: vector_lookup_proof,
        };
        let leaves: LookupLeaves<D, V> = LookupLeaves::<D, V> {
            node: forest_leaf.clone(),
            prefix_node: last_prefix_leaf.clone(),
            vector_node: vector_node.clone(),
        };
        (index_list[0], append_proof, leaves)
    }

    fn append_store(
        &mut self,
        precompute_tree: &mut VcSMT<Self::Hasher, Self::VC, VectorLeafNode<Self::Hasher, Self::VC>>,
        pp: &Self::ProverKeys,
        height: usize, // prefix tree 的 height（期望与 self.tree.get_height() 一致）
        key_count: usize,
        repeat_per_key: usize,
    ) {
        assert!(
            key_count > 0 && repeat_per_key > 0,
            "key_count/repeat_per_key 必须 > 0"
        );

        let total_appends: usize = key_count * repeat_per_key;

        // 取走预计算向量树
        self.vector_tree = mem::take(precompute_tree);
        let vector_height = self.vector_tree.get_height();
        let vector_positions = 1usize << vector_height;

        assert!(
            key_count <= vector_positions,
            "vector_tree 容量不足: key_count={} > 2^vector_height={}",
            key_count,
            vector_positions
        );
        let mut last_insert_proof = ForestAppendProof::<D, V>::new();
        // 其余初始化
        self.epoch += 1;
        self.key_count = key_count;
        self.repeat_per_key = repeat_per_key;

        self.forest = MTForest::<D, V>::default();

        let mut remapped_evals: Vec<V::Element> =
            vec![<V as VectorCommitmentForVerilog>::Element::from(0u32); vector_positions];

        for pos in 0..total_appends {
            let key = pos / repeat_per_key; // 0..key_count-1
            debug_assert!(key < key_count);

            // —— root-of-unity 索引重映射，仍保持 < vector_positions ——
            let remapped_index =
                remap_vector_index_to_root_of_unity_index(key as usize, vector_height);
            debug_assert!(remapped_index < vector_positions, "remapped_index 越界");
            remapped_evals[remapped_index] =
                <V as VectorCommitmentForVerilog>::Element::from(key as u32);

            // —— 向量树索引：用 key，且高度传 vector_height；不再用取模 ——
            let vector_idx = TreeIndex::from_u64(vector_height, key as u64);
            let vector_leaf = self
                .vector_tree
                .get_vector_prefix_leaf(&vector_idx)
                .expect("vector_tree index out of range");

            // 解构出 lang_vc / u_vc / proof
            let (lang_aff, u_aff, pi_ref): (
                &Self::G1Aff,
                &<V as VectorCommitmentForVerilog>::Commitment,
                &<V as VectorCommitmentForVerilog>::EvaluationProof,
            ) = match &vector_leaf {
                NodePayloadVc::<D, V, VectorLeafNode<D, V>>::Leaf(leaf) => (
                    &leaf.lang_vc.0,
                    &leaf.u_vc,
                    leaf.proof.as_ref().expect("missing proof"),
                ),
                _ => panic!("expected a vector leaf at idx {:?}", vector_idx),
            };

            // 计算新的 VC 与 proof
            let root_vc = self.vector_tree.get_root_raw().get_internal().vc.clone();
            let base_vc: &Self::G1Aff = &root_vc.0;

            let value_i = <V as VectorCommitmentForVerilog>::Element::from(pos as u32);
            let delta = delta_from_kv::<D, V, _>(key as u64, &value_i);
            let commit: Self::G1Aff = add_scaled_affine(base_vc, lang_aff, 1, &delta);
            let vc_new: KzgCommitment<<V as VectorCommitmentForVerilog>::Curve> =
                KzgCommitment::<<V as VectorCommitmentForVerilog>::Curve>(commit);
            let proof_acc = adjust_proof_with_u::<<V as VectorCommitmentForVerilog>::Curve>(
                pi_ref, u_aff, 1, &delta,
            );
            let delta_all = <V as VectorCommitmentForVerilog>::Element::zero();

            // 构造 Merkle 叶
            let i_key = remapped_evals[remapped_index].clone();
            let merkle_eval = i_key.clone() + delta.clone();
            let merkle_leaf = MerkleLeafNode::<D, V>::new_leaf(
                key,
                pos,
                value_i,
                merkle_eval,
                delta_all,
                vc_new.clone(),
                Some(proof_acc.clone()),
            );
            let merkle_payload = NodePayload::<D, V, MerkleLeafNode<D, V>>::leaf(merkle_leaf);
            self.elem = merkle_payload.clone();
            last_insert_proof = self.forest.append(&merkle_payload);
        }

        self.num_bits = total_appends;
    }

    //改为返回appendproof 改为添加一次的，在基准测试里面测100个的。
    fn append(
        &mut self,
        pp: &Self::ProverKeys,
        height: usize,
    ) -> (TreeIndex, Self::AppendProof, Self::LookupLeaves) {
        self.epoch += 1;
        let capacity_prefix = 1usize << height; //prefix tree可容纳的叶子数量
        let capacity_vector = 1usize << self.vector_tree.get_height();
        if self.num_bits >= self.key_count * self.repeat_per_key {
            self.key_count += 1;

            // 容量保护：vector_tree & prefix_tree 必须能容纳新的 key
            assert!(
                self.key_count <= capacity_vector,
                "key_count({}) 超过 vector_tree 容量({})，请先重建/扩容预计算向量树（提高 height）",
                self.key_count,
                capacity_vector
            );
            assert!(
                self.key_count <= capacity_prefix,
                "key_count({}) 超过 prefix_tree 容量({})，请以更大的 height 调用 append()",
                self.key_count,
                capacity_prefix
            );
        }

        let pos: usize = self.num_bits;
        // println!("append pos: {:?}", pos);
        let key = (pos / self.repeat_per_key) % self.key_count;
        let vector_height = self.vector_tree.get_height();
        let vector_positions = 1usize << vector_height;

        let mut remapped_evals: Vec<V::Element> =
            vec![<V as VectorCommitmentForVerilog>::Element::from(0u32); vector_positions];
        let remapped_index = remap_vector_index_to_root_of_unity_index(key, vector_height);
        remapped_evals[remapped_index] =
            <V as VectorCommitmentForVerilog>::Element::from(key as u32);
        let idx = TreeIndex::from_u64(self.tree.get_height(), (key % capacity_prefix) as u64);
        let vector_idx = TreeIndex::from_u64(
            self.vector_tree.get_height(),
            (key % vector_positions) as u64,
        );
        let vector_index_list = vec![vector_idx];
        let index_list = vec![idx];
        let vector_leaf = self
            .vector_tree
            .get_vector_prefix_leaf(&vector_idx)
            .expect("index out of range");
        let (lang_aff, u_aff, pi_ref): (
            &Self::G1Aff,
            &<V as VectorCommitmentForVerilog>::Commitment,
            &<V as VectorCommitmentForVerilog>::EvaluationProof,
        ) = match &vector_leaf {
            NodePayloadVc::<D, V, VectorLeafNode<D, V>>::Leaf(leaf) => (
                &leaf.lang_vc.0,
                &leaf.u_vc,
                leaf.proof.as_ref().expect("missing proof"),
            ),
            _ => panic!("expected a leaf at idx {:?}", idx),
        };
        let root_vc = self.vector_tree.get_root_raw().get_internal().vc.clone();
        let base_vc: &Self::G1Aff = &root_vc.0;
        let value_pos = <V as VectorCommitmentForVerilog>::Element::from(pos as u32);
        let delta = delta_from_kv::<D, V, _>(key as u64, &value_pos);
        let commit: Self::G1Aff = add_scaled_affine(base_vc, lang_aff, 1, &delta);
        let vc_new: KzgCommitment<<V as VectorCommitmentForVerilog>::Curve> =
            KzgCommitment::<<V as VectorCommitmentForVerilog>::Curve>(commit);
        let proof_acc = adjust_proof_with_u::<<V as VectorCommitmentForVerilog>::Curve>(
            pi_ref, u_aff, 1, &delta,
        );

        //获取prefix tree 的leaf node content
        let pre_prefix_leaf = self
            .tree
            .get_prefix_leaf(&index_list[0])
            .unwrap_or_else(|| {
                // eprintln!(
                //     "prefix leaf not found at {:?}, using default leaf",
                //     index_list[0]
                // );
                NodePayload::<D, V, PrefixLeafNode<D, V>>::leaf(PrefixLeafNode::<D, V>::default())
            });

        let mut pre_values_slice: &[<V as VectorCommitmentForVerilog>::Element] = &[];
        let mut pre_prefix_value_stash = <V as VectorCommitmentForVerilog>::Element::zero();
        let zero_aff: Self::G1Aff = Self::G1Aff::zero();
        let mut pre_prefix_com_stash: KzgCommitment<<V as VectorCommitmentForVerilog>::Curve> =
            KzgCommitment::<<V as VectorCommitmentForVerilog>::Curve>(zero_aff);
        let mut pre_prefix_proof_stash: EvaluationProof<<V as VectorCommitmentForVerilog>::Curve> =
            EvaluationProof::<<V as VectorCommitmentForVerilog>::Curve>(Self::G1Aff::zero());
        let (pre_values, pre_prefix_eval, pre_prefix_com, pre_prefix_proof): (
            &[<V as VectorCommitmentForVerilog>::Element],
            &<V as VectorCommitmentForVerilog>::Element,
            &<V as VectorCommitmentForVerilog>::Commitment,
            &<V as VectorCommitmentForVerilog>::EvaluationProof,
        ) = match &pre_prefix_leaf {
            NodePayload::Leaf(PrefixLeafNode {
                values,
                delta_all,
                vc,
                proof: Some(pi),
                ..
            }) => (values.as_slice(), delta_all, vc, pi),

            NodePayload::Leaf(_) => {
                // eprintln!("leaf found but proof is None");
                pre_values_slice = &[];
                pre_prefix_value_stash = <V as VectorCommitmentForVerilog>::Element::zero();
                pre_prefix_com_stash =
                    KzgCommitment::<<V as VectorCommitmentForVerilog>::Curve>(zero_aff);
                pre_prefix_proof_stash = EvaluationProof::<<V as VectorCommitmentForVerilog>::Curve>(
                    Self::G1Aff::zero(),
                );
                (
                    pre_values_slice,
                    &pre_prefix_value_stash,
                    &pre_prefix_com_stash,
                    &pre_prefix_proof_stash,
                )
            }
            _ => {
                // eprintln!("expected vector leaf");
                pre_values_slice = &[];
                pre_prefix_value_stash = <V as VectorCommitmentForVerilog>::Element::zero();
                pre_prefix_com_stash =
                    KzgCommitment::<<V as VectorCommitmentForVerilog>::Curve>(zero_aff);
                pre_prefix_proof_stash = EvaluationProof::<<V as VectorCommitmentForVerilog>::Curve>(
                    Self::G1Aff::zero(),
                );
                (
                    pre_values_slice,
                    &pre_prefix_value_stash,
                    &pre_prefix_com_stash,
                    &pre_prefix_proof_stash,
                )
            }
        };

        let delta_all = pre_prefix_eval.clone();

        let j_key = remapped_evals[remapped_index].clone();
        let merkle_eval = j_key.clone() + delta.clone();

        let merkle_leaf = MerkleLeafNode::<D, V>::new_leaf(
            key,
            pos,
            value_pos,
            merkle_eval.clone(),
            delta_all,
            vc_new.clone(),
            Some(proof_acc.clone()),
        );
        let merkle_payload = NodePayload::<D, V, MerkleLeafNode<D, V>>::leaf(merkle_leaf);
        self.elem = merkle_payload.clone();
        self.elems.push(merkle_payload.clone());
        // prefix tree leaf node append
        let prefix_delta_all = pre_prefix_eval.clone() + merkle_eval.clone();

        let prefix_vc_new = add_vc(&pre_prefix_com, &vc_new);
        let prefix_proof_acc = add_proof(pre_prefix_proof, &proof_acc);
        let mut values_new: Vec<<V as VectorCommitmentForVerilog>::Element> = pre_values.to_vec();
        values_new.push(value_pos.clone());
        let prefix_leaf = PrefixLeafNode::<D, V>::new_leaf(
            key,
            vec![pos],
            values_new,
            merkle_eval.clone(),
            prefix_delta_all,
            prefix_vc_new.clone(),
            Some(prefix_proof_acc.clone()),
        );
        let prefix_payload = NodePayload::<D, V, PrefixLeafNode<D, V>>::leaf(prefix_leaf);

        self.elem_leaf = prefix_payload.clone();
        self.elem_leafs.push(prefix_payload.clone());
        // 2) 更新森林与前缀树
        let forest_proof = self.forest.append(&merkle_payload);
        let byte_len = forest_proof.serialize();
        // println!(
        //     "forest_proof len: {:?}, forest_proof:{:?}",
        //     byte_len.len(),
        //     forest_proof
        // );
        self.tree
            .update(&idx, prefix_payload.clone(), &ALL_ZEROS_SECRET);
        // print_output(&self.tree);

        // 3) 同步性校验
        let forest_com = self.forest.get_digest().get_vc().clone();
        let prefix_com = self.tree.get_root_raw().get_internal().vc.clone();
        assert_eq!(
            forest_com, prefix_com,
            "append_one 后 forest 与 prefix-tree 承诺不一致"
        );
        // let prefix_proof =
        //     MerkleProof::<NodePayload<D, V, PrefixLeafNode<D, V>>>::generate_inclusion_proof(
        //         &self.tree,
        //         &index_list,
        //     )
        //     .unwrap();
        let vector_lookup_proof =
            MerkleProof::<NodePayloadVc<D, V, VectorLeafNode<D, V>>>::generate_inclusion_proof(
                &self.vector_tree,
                &vector_index_list,
            )
            .unwrap();

        self.num_bits = pos + 1;
        //需要在AppendProof中添加vector prefix tree的证明
        let append_proof = AppendProof::<D, V> {
            cnt: pos + 1,
            insert_proof: forest_proof.clone(),
            // prefix_insert_proof: prefix_proof,
            vector_index_proof: vector_lookup_proof.clone(),
        };
        let leaves = LookupLeaves::<D, V> {
            node: merkle_payload.clone(),
            prefix_node: prefix_payload.clone(),
            vector_node: vector_leaf.clone(),
        };

        (index_list[0], append_proof, leaves)
    }

    fn get_digest(&self) -> Self::Digest {
        VerilogDigest::new(
            self.epoch,
            self.forest.get_n(),
            self.tree.get_root_raw().get_internal().vc.clone(),
            self.forest.get_digest(),
            self.tree.get_root().clone(),
            self.vector_tree.get_root().clone(),
        )
    }

    // 去掉prefix tree的proof
    // proof 的配对
    fn verify_append(
        pp: &Self::PublicParam, //先保留pp，因为在验证commitment的pair时会用到。
        pre_digest: &Self::Digest,
        digest: &Self::Digest,
        proof: &Self::AppendProof,
        node: &Self::LookupLeaves,
    ) -> bool {
        // forest verify_append
        if !MTForest::<D, V>::verify_append(
            &pre_digest.forest,
            &digest.forest,
            &node.node,
            &proof.insert_proof,
        ) {
            println!("MTForest verify_append failed");
            return false;
        }
        // Prefix tree verify_append
        // if !MerkleProof::<NodePayload<D, V, PrefixLeafNode<D, V>>>::verify(
        //     &proof.prefix_insert_proof,
        //     &<NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::get_proof_node(
        //         &node.prefix_node,
        //     ),
        //     &digest.tree,
        // ) {
        //     println!("MerkleProof verify failed");
        //     return false;
        // }

        // precompute leaf node pi, evaluation point, commitment verify
        let (vector_leaf_index, vector_leaf_value, vector_leaf_proof, lang_aff, u_aff): (
            usize,
            &<V as VectorCommitmentForVerilog>::Element,
            &<V as VectorCommitmentForVerilog>::EvaluationProof,
            &Self::G1Aff,
            &<V as VectorCommitmentForVerilog>::Commitment,
        ) = match &node.vector_node {
            NodePayloadVc::Leaf(vector_leaf) => (
                vector_leaf.positions,                              // usize 是 Copy
                &vector_leaf.value,                                 // 引用：不 move
                vector_leaf.proof.as_ref().expect("missing proof"), // &Proof
                &vector_leaf.lang_vc.0,
                &vector_leaf.u_vc,
            ),
            _ => {
                println!("expected vector leaf");
                return false;
            }
        };

        // precompute tree vc
        let vector_vc = &digest.vector_tree.get_proof_node().get_commitment().clone();

        // precompute tree pair verify
        if !V::verify_index(
            &pp.vc,
            &vector_vc,
            vector_leaf_index,
            &vector_leaf_value,
            &vector_leaf_proof,
        ) {
            println!("VectorTree verify_index failed");
            return false;
        }

        // precompute tree index proof verify
        if !MerkleProof::<NodePayloadVc<D, V, VectorLeafNode<D, V>>>::verify(
            &proof.vector_index_proof,
            &<NodePayloadVc<D, V, VectorLeafNode<D, V>> as ProofExtractable>::get_proof_node(
                &node.vector_node,
            ),
            &digest.vector_tree,
        ) {
            println!("MerkleProof verify failed");
            return false;
        }

        // prefix tree 配对验证
        if let NodePayload::Leaf(prefix_leaf) = &node.prefix_node {
            // let prefix_leaf_index = prefix_leaf.key;
            // let prefix_values = &prefix_leaf.values;
            // let prefix_leaf_delta = prefix_leaf.delta;
            let prefix_leaf_delta_all = prefix_leaf.delta_all;
            // let prefix_leaf_vc = prefix_leaf.vc;
            // let prefix_leaf_proof = prefix_leaf.proof.as_ref().expect("missing proof");

            // H(key||v_{1}) + H(key||v_{2}) + ...
            // let deltas = prefix_values
            //     .iter()
            //     .map(|v| delta_from_kv::<D, V, _>(prefix_leaf.key as u64, v))
            //     .fold(V::Element::zero(), |mut acc, d| {
            //         acc += &d;
            //         acc
            //     });

            // let len_f = V::Element::from(prefix_values.len() as u32);
            // let base_v = V::Element::from(prefix_leaf_index as u32);
            // let eval = len_f * base_v.clone() + deltas.clone();

            //验证Prefix tree node中的pi和vc
            // let commit: Self::G1Aff =
            //     add_scaled_affine(&vector_vc.0, lang_aff, prefix_values.len(), &deltas);
            // let vc_new: KzgCommitment<<V as VectorCommitmentForVerilog>::Curve> =
            //     KzgCommitment::<<V as VectorCommitmentForVerilog>::Curve>(commit);

            // let prefxi_proof_acc = adjust_proof_with_u::<<V as VectorCommitmentForVerilog>::Curve>(
            //     vector_leaf_proof,
            //     u_aff,
            //     prefix_values.len(),
            //     &deltas,
            // );
            // assert_eq!(prefix_leaf_vc, vc_new, "prefix_leaf_vc 应该等于 vc_new");
            // assert_eq!(
            //     prefxi_proof_acc,
            //     prefix_leaf_proof.clone(),
            //     "prefxi_proof_acc 应该等于 prefix_leaf_proof"
            // );
            // prefix leaf node content pair verify
            // if !V::verify_index(&pp.vc, &vc_new, prefix_leaf_index, &eval, &prefxi_proof_acc) {
            //     println!("PrefixTree leaf content verify_index failed");
            //     return false;
            // };

            // forest 验证
            if let NodePayload::Leaf(merkle_leaf) = &node.node {
                let merkle_leaf_index = merkle_leaf.key;
                let merkle_leaf_delta = merkle_leaf.delta;
                let merkle_leaf_delta_all = merkle_leaf.delta_all;
                let merkle_leaf_vc = merkle_leaf.vc;
                let merkle_leaf_proof = merkle_leaf.proof.as_ref().expect("missing proof");
                // pair 配对验证
                // if !V::verify_index(
                //     &pp.vc,
                //     &merkle_leaf_vc,
                //     merkle_leaf_index,
                //     &merkle_leaf_delta,
                //     &merkle_leaf_proof,
                // ) {
                //     println!("Forest verify_index failed");
                //     return false;
                // }
                //验证Merkle tree node中的 proof 和 vc
                let base_v = V::Element::from(merkle_leaf_index as u32);
                let merkle_delta = merkle_leaf_delta.clone() - base_v.clone();
                let commit: Self::G1Aff =
                    add_scaled_affine(&vector_vc.0, lang_aff, 1, &merkle_delta);
                let merkle_vc_new: KzgCommitment<<V as VectorCommitmentForVerilog>::Curve> =
                    KzgCommitment::<<V as VectorCommitmentForVerilog>::Curve>(commit);

                let merkle_proof_acc = adjust_proof_with_u::<
                    <V as VectorCommitmentForVerilog>::Curve,
                >(vector_leaf_proof, u_aff, 1, &merkle_delta);
                assert_eq!(
                    merkle_leaf_vc, merkle_vc_new,
                    "merkle_leaf_vc 应该等于 merkle_vc_new"
                );
                assert_eq!(
                    merkle_proof_acc,
                    merkle_leaf_proof.clone(),
                    "merkle_proof_acc 应该等于 merkle_leaf_proof"
                );

                if !V::verify_index(
                    &pp.vc,
                    &merkle_vc_new,
                    merkle_leaf_index,
                    &merkle_leaf_delta,
                    &merkle_proof_acc,
                ) {
                    println!("MerkleTree leaf content verify_index failed");
                    return false;
                };
                let delta_sub = prefix_leaf_delta_all.clone() - merkle_leaf_delta_all.clone();
                assert_eq!(
                    delta_sub, merkle_leaf_delta,
                    "delta_sub 应该等于 merkle_leaf_delta"
                );
            }
        }

        true
    }

    //先按照特定的index写，forest的index和tree的index
    fn prove_index(
        &self,
        pp: &Self::ProverKeys,
        index: usize,
    ) -> Option<(Self::LookupLeaves, Self::LookupProof)> {
        let h = self.tree.get_height();
        let vector_h = self.vector_tree.get_height();
        let vector_cap = 1usize << vector_h;
        let cap = 1usize << h;
        if index >= cap {
            return None;
        }
        //prefix index proof
        let index_list = vec![TreeIndex::from_u64(
            self.tree.get_height(),
            (index % cap) as u64,
        )];

        let vector_index_list = vec![TreeIndex::from_u64(
            self.vector_tree.get_height(),
            (index % vector_cap) as u64,
        )];

        // prefix tree proof
        let prefix_proof =
            MerkleProof::<NodePayload<D, V, PrefixLeafNode<D, V>>>::generate_inclusion_proof(
                &self.tree,
                &index_list,
            )
            .unwrap();
        //prefix tree的leaf
        let prefix_leaf = self
            .tree
            .get_prefix_leaf(&index_list[0])
            .expect("index out of range");

        // 取到leaf node的value的最后一个元素
        let pre_values: &[<V as VectorCommitmentForVerilog>::Element] = match &prefix_leaf {
            NodePayload::Leaf(PrefixLeafNode { values, .. }) => values.as_slice(),
            _ => &[],
        };
        if pre_values.is_empty() {
            return None;
        }
        let last_val = pre_values
            .last()
            .cloned()
            .unwrap_or_else(<V as VectorCommitmentForVerilog>::Element::zero);

        //Forest index proof
        let idx = match try_from_field_to_usize(last_val) {
            Some(i) => i,
            None => index * self.repeat_per_key + (pre_values.len() - 1),
        };
        // println!("last_val = {:?}, idx = {:?}", last_val, idx);
        let forest_proof = self.forest.prove_index(idx)?;

        // Forest leaf
        let forest_leaf = self
            .forest
            .get_node_by_index(idx)
            .expect("index out of range"); //forest的leaf

        //precompute vector tree leaf
        let vector_leaf = self
            .vector_tree
            .get_vector_prefix_leaf(&vector_index_list[0])
            .expect("index out of range");
        //precompute vector tree index proof
        let vector_proof =
            MerkleProof::<NodePayloadVc<D, V, VectorLeafNode<D, V>>>::generate_inclusion_proof(
                &self.vector_tree,
                &vector_index_list,
            )
            .unwrap();

        let leaves = LookupLeaves::<D, V> {
            node: forest_leaf.clone(),
            prefix_node: prefix_leaf.clone(),
            vector_node: vector_leaf.clone(),
        };

        let proof = LookupProof::<D, V> {
            key_index: index,
            // epoch: self.epoch,
            forest_proof,
            prefix_lookup_proof: prefix_proof,
            vector_lookup_proof: vector_proof,
        };

        Some((leaves, proof))
    }

    fn verify_index(
        pp: &Self::PublicParam,
        digest: &Self::Digest,
        index: usize,
        nodes: &Self::LookupLeaves,
        proof: &Self::LookupProof,
    ) -> bool {
        if proof.key_index != index {
            println!("key_index does not match");
            return false;
        }
        //Forest proof verify
        let forest_pos = match &nodes.node {
            NodePayload::Leaf(leaf) => leaf.position, // MerkleLeafNode 的 position 字段
            _ => {
                println!("expected merkle leaf");
                return false;
            }
        };
        if !MTForest::<D, V>::verify_index(
            &digest.forest,
            forest_pos,
            &nodes.node,
            &proof.forest_proof,
        ) {
            println!("MTForest verify_index failed");
            return false;
        }
        // prefix tree proof verify
        if !MerkleProof::<NodePayload<D, V, PrefixLeafNode<D, V>>>::verify(
            &proof.prefix_lookup_proof,
            &<NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::get_proof_node(
                &nodes.prefix_node,
            ),
            &digest.tree,
        ) {
            println!("Prefix MerkleProof verify failed");
            return false;
        }
        //precompute vector tree verify
        if !MerkleProof::<NodePayloadVc<D, V, VectorLeafNode<D, V>>>::verify(
            &proof.vector_lookup_proof,
            &<NodePayloadVc<D, V, VectorLeafNode<D, V>> as ProofExtractable>::get_proof_node(
                &nodes.vector_node,
            ),
            &digest.vector_tree,
        ) {
            println!("Vector tree proof verify failed");
            return false;
        }

        // precompute leaf node pi, evaluation point, commitment verify
        let (vector_leaf_index, vector_leaf_value, vector_leaf_proof, lang_aff, u_aff): (
            usize,
            &<V as VectorCommitmentForVerilog>::Element,
            &<V as VectorCommitmentForVerilog>::EvaluationProof,
            &Self::G1Aff,
            &<V as VectorCommitmentForVerilog>::Commitment,
        ) = match &nodes.vector_node {
            NodePayloadVc::Leaf(vector_leaf) => (
                vector_leaf.positions,                              // usize 是 Copy
                &vector_leaf.value,                                 // 引用：不 move
                vector_leaf.proof.as_ref().expect("missing proof"), // &Proof
                &vector_leaf.lang_vc.0,
                &vector_leaf.u_vc,
            ),
            _ => {
                println!("expected vector leaf");
                return false;
            }
        };

        // precompute tree vc
        let vector_vc = &digest.vector_tree.get_proof_node().get_commitment().clone();
        // precompute tree pair verify
        if !V::verify_index(
            &pp.vc,
            &vector_vc,
            vector_leaf_index,
            &vector_leaf_value,
            &vector_leaf_proof,
        ) {
            println!("VectorTree verify_index failed");
            return false;
        }

        // prefix leaf pair verify
        if let NodePayload::Leaf(prefix_leaf) = &nodes.prefix_node {
            let prefix_leaf_index = prefix_leaf.key;
            let prefix_leaf_values = &prefix_leaf.values;
            let prefix_leaf_delta_all = prefix_leaf.delta_all;
            let prefix_leaf_vc = prefix_leaf.vc;
            let prefix_leaf_proof = prefix_leaf.proof.as_ref().expect("missing proof");
            // if !V::verify_index(
            //     &pp.vc,
            //     &prefix_leaf_vc,
            //     prefix_leaf_index,
            //     &prefix_leaf_delta_all,
            //     &prefix_leaf_proof,
            // ) {
            //     println!("PrefixTree verify_index failed");
            //     return false;
            // }

            let deltas = prefix_leaf_values
                .iter()
                .map(|v| delta_from_kv::<D, V, _>(prefix_leaf.key as u64, v))
                .fold(V::Element::zero(), |mut acc, d| {
                    acc += &d;
                    acc
                });
            let len_f = V::Element::from(prefix_leaf_values.len() as u32);
            let base_v = V::Element::from(prefix_leaf_index as u32);
            let eval = len_f * base_v.clone() + deltas.clone();
            let commit: Self::G1Aff =
                add_scaled_affine(&vector_vc.0, lang_aff, prefix_leaf_values.len(), &deltas);
            let vc_new: KzgCommitment<<V as VectorCommitmentForVerilog>::Curve> =
                KzgCommitment::<<V as VectorCommitmentForVerilog>::Curve>(commit);

            let prefxi_proof_acc = adjust_proof_with_u::<<V as VectorCommitmentForVerilog>::Curve>(
                vector_leaf_proof,
                u_aff,
                prefix_leaf_values.len(),
                &deltas,
            );
            assert_eq!(prefix_leaf_vc, vc_new, "prefix_leaf_vc 应该等于 vc_new");
            assert_eq!(
                prefxi_proof_acc,
                prefix_leaf_proof.clone(),
                "prefxi_proof_acc 应该等于 prefix_leaf_proof"
            );
            // prefix leaf node content pair verify
            if !V::verify_index(&pp.vc, &vc_new, prefix_leaf_index, &eval, &prefxi_proof_acc) {
                println!("PrefixTree leaf content verify_index failed");
                return false;
            };

            // merkle leaf pair verify
            if let NodePayload::Leaf(merkle_leaf) = &nodes.node {
                let merkle_leaf_index = merkle_leaf.key;
                let merkle_leaf_delta = merkle_leaf.delta;
                let merkle_leaf_delta_all = merkle_leaf.delta_all;
                let merkle_leaf_vc = merkle_leaf.vc;
                let merkle_leaf_proof = merkle_leaf.proof.as_ref().expect("missing proof");
                // if !V::verify_index(
                //     &pp.vc,
                //     &merkle_leaf_vc,
                //     merkle_leaf_index,
                //     &merkle_leaf_delta,
                //     &merkle_leaf_proof,
                // ) {
                //     println!("merkle verify_index failed");
                //     return false;
                // }
                //验证Merkle tree node中的 proof 和 vc
                let base_v = V::Element::from(merkle_leaf_index as u32);
                let merkle_delta = merkle_leaf_delta.clone() - base_v.clone();
                let commit: Self::G1Aff =
                    add_scaled_affine(&vector_vc.0, lang_aff, 1, &merkle_delta);
                let merkle_vc_new: KzgCommitment<<V as VectorCommitmentForVerilog>::Curve> =
                    KzgCommitment::<<V as VectorCommitmentForVerilog>::Curve>(commit);

                let merkle_proof_acc = adjust_proof_with_u::<
                    <V as VectorCommitmentForVerilog>::Curve,
                >(vector_leaf_proof, u_aff, 1, &merkle_delta);
                assert_eq!(
                    merkle_leaf_vc, merkle_vc_new,
                    "merkle_leaf_vc 应该等于 merkle_vc_new"
                );
                assert_eq!(
                    merkle_proof_acc,
                    merkle_leaf_proof.clone(),
                    "merkle_proof_acc 应该等于 merkle_leaf_proof"
                );
                if !V::verify_index(
                    &pp.vc,
                    &merkle_vc_new,
                    merkle_leaf_index,
                    &merkle_leaf_delta,
                    &merkle_proof_acc,
                ) {
                    println!("PrefixTree leaf content verify_index failed");
                    return false;
                };
                let delta_sub = prefix_leaf_delta_all.clone() - merkle_leaf_delta_all.clone();
                assert_eq!(
                    delta_sub, merkle_leaf_delta,
                    "delta_sub 应该等于 merkle_leaf_delta"
                );
            }
        }

        true
    }
}

// 创建预计算的tree
pub fn build_vector_tree<D, G>(
    tree_height: usize,
) -> VcSMT<D, VcKzg<G>, VectorLeafNode<D, VcKzg<G>>>
where
    D: Default + core::fmt::Debug + GeneralHasher,
    G: Pairing + core::fmt::Debug + Hash,
{
    let conn = create_db("Verilog.db").expect("open/create Verilog.db failed");
    // 2) 域大小与映射
    let positions = 1usize << tree_height;
    let mut list: Vec<(
        TreeIndex,
        NodePayloadVc<D, VcKzg<G>, VectorLeafNode<D, VcKzg<G>>>,
    )> = Vec::new();

    for j in 0..positions {
        let k: usize = remap_vector_index_to_root_of_unity_index(j, tree_height);
        // 从 DB 取出第 k 行
        let row = load_precompute_row::<G>(&conn, k)
            .unwrap_or_else(|e| panic!("load_precompute_row(k={}) failed: {e}", k))
            .unwrap_or_else(|| panic!("missing precompute row at k={}", k));
        let val: <G as Pairing>::ScalarField = G::ScalarField::from(j as u32);
        let leaf = VectorLeafNode::<D, VcKzg<G>>::new_leaf(
            j as usize,
            val,
            row.lang.clone(),
            row.u.clone(),
            row.vc.clone(),
            row.pi
                .clone()
                .expect("missing evaluation proof for this row"),
        );
        let payload = NodePayloadVc::<D, VcKzg<G>, VectorLeafNode<D, VcKzg<G>>>::leaf(leaf);
        let idx = TreeIndex::from_u64(tree_height, (j % positions) as u64);
        list.push((idx, payload));
    }
    let mut vcsmt: VcSMT<D, VcKzg<G>, VectorLeafNode<D, VcKzg<G>>> =
        SparseMerkleTree::new(tree_height);
    vcsmt.build(&list, &ALL_ZEROS_SECRET);
    // print_output(&vcsmt);
    vcsmt
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::{remap_vector_index_to_root_of_unity_index, VcKzg};
    use crate::verilog;
    use crate::{
        forest::{ForestIndex, ForestIndexProof, MTForest},
        traits::Verilog,
        verilog_node::HashVectorTreeNode,
    };
    use acc_rsa::hash::blake3::Blake3;
    use acc_rsa::hash::{hash_to_vec, GeneralHasher};
    use ark_bls12_381::Bls12_381;
    use ark_ec::pairing::Pairing;
    use smtree::{
        error::DecodingError,
        index::TreeIndex,
        pad_secret::ALL_ZEROS_SECRET,
        proof::MerkleProof,
        traits::{InclusionProvable, Mergeable, Paddable, ProofExtractable, Rand, Serializable},
        tree::SparseMerkleTree,
        utils::{bytes_to_usize, print_output, usize_to_bytes},
    };
    use std::collections::HashMap;
    use std::fmt::Debug;
    use std::hash::Hash;

    use acc_kzg::{self, get_domain_size, new_vector};
    use ark_std::rand::Rng;

    use crate::precompute_node::{NodePayloadVc, VcSMT, VectorLeafNode};
    use crate::traits::PrefixLeafAccess;
    use crate::{
        forest::{ForestAppendProof, ForestDigest},
        traits::VectorCommitmentForVerilog,
    };
    use ark_ff::{BigInteger, One, PrimeField, Zero};
    use ark_poly::{EvaluationDomain, GeneralEvaluationDomain};

    #[test]
    fn test_verilog_append() {
        test_append::<Blake3, Bls12_381>();
    }
    fn test_append<D, G>()
    where
        D: Default + Clone + Debug + GeneralHasher,
        G: Pairing + Debug + Hash,
    {
        let (pk, pp) = VerilogPlain::<D, VcKzg<G>>::set_up(1026);
        let height = 9; //512个叶子
                        //1. 先生成一个有28个元素的verilog
        let mut verilog = VerilogPlain::<D, VcKzg<G>>::new(&pk, 512);
        let mut vcsmt = build_vector_tree::<D, G>(height);
        // let precomput_vc = vcsmt.get_root();
        verilog.append_process(&mut vcsmt, &pk, height, 511, 10);
        let pre_digest = verilog.get_digest();
        let tree_digest = verilog.tree.get_root();
        // println!(
        //     "digest: {:?}, tree_digest:{:?}",
        //     pre_digest.forest, tree_digest
        // );
        //2. 再append一个元素
        let (idx, append_proof, node) = verilog.append(&pk, height);
        let index = vec![TreeIndex::from_u64(
            verilog.tree.get_height(),
            idx.to_usize() as u64,
        )];
        // let forest_leaf = verilog
        //     .forest
        //     .get_node_by_index(idx.to_usize())
        //     .expect("index out of range"); //forest的leaf
        let prefix_leaf = verilog
            .tree
            .get_prefix_leaf(&index[0])
            .expect("index out of range"); //prefix tree的leaf
                                           // assert_eq!(forest_leaf, verilog.elem);
        assert_eq!(prefix_leaf, verilog.elem_leaf);
        let digest = verilog.get_digest();
        let append_digest = verilog.forest.get_digest();

        let tree_digest = verilog.tree.get_root();
        // println!(
        //     "digest: {:?}, append_digest:{:?}, tree_digest:{:?}",
        //     digest.forest, append_digest, tree_digest
        // );
        // VerifyAppend
        assert!(
            VerilogPlain::<D, VcKzg<G>>::verify_append(
                &pp,
                &pre_digest,
                &digest,
                &append_proof,
                &node,
            ),
            "验证失败"
        );

        //prove_index和verify_index
        let index = 42usize;
        let (leaves, lookup_proof) = verilog.prove_index(&pk, index).expect("prove_index failed");
        // let key_val = G::ScalarField::zero();
        assert!(
            VerilogPlain::<D, VcKzg<G>>::verify_index(&pp, &digest, index, &leaves, &lookup_proof),
            "prove_index failed"
        );
    }
}
