#![allow(dead_code)]
use crate::tree::TreeDigest;
use crate::vector::{
    add_scaled_affine, adjust_proof_with_u, remap_vector_index_to_root_of_unity_index, VcKzg,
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

use acc_kzg::{self, get_domain_size, new_vector};
use ark_std::rand::Rng;
use std::mem;

use crate::precompute_node::{NodePayloadVc, VcSMT, VectorLeafNode};
use crate::store::create_db;
use crate::store::load_precompute_row;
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
{
    pub epoch: usize,
    pub cnt: usize,
    pub com: <V as VectorCommitmentForVerilog>::Commitment, //prefix tree commitment
    pub forest: ForestDigest<D, V>,
    pub tree: <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode,
}

impl<D: Default + Debug + Clone + GeneralHasher, V: Clone + Debug + VectorCommitmentForVerilog>
    VerilogDigest<D, V>
where
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug,
    NodePayload<D, V, PrefixLeafNode<D, V>>:
        Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
{
    pub fn new(
        epoch: usize,
        cnt: usize,
        com: <V as VectorCommitmentForVerilog>::Commitment,
        forest: ForestDigest<D, V>,
        tree: <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode,
    ) -> Self {
        Self {
            epoch,
            cnt,
            com,
            forest,
            tree,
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
        Ok(Self {
            epoch,
            cnt,
            com,
            forest,
            tree,
        })
    }
}

#[derive(Debug, Clone)]
pub struct AppendProof<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
    <V as VectorCommitmentForVerilog>::Commitment: Clone + Debug,
    HashVectorTreeNode<D, V>: Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <HashVectorTreeNode<D, V> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
    <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
{
    pub cnt: usize,
    pub elem: HashVectorTreeNode<D, V>,
    pub elem_leaf: NodePayload<D, V, PrefixLeafNode<D, V>>,
    pub tree: <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode,
    pub forest: ForestDigest<D, V>,
    pub insert_proof: ForestAppendProof<D, V>,
    pub prefix_insert_proof: MerkleProof<NodePayload<D, V, PrefixLeafNode<D, V>>>,
}

impl<D: Default + Debug + GeneralHasher, V: Clone + Debug + VectorCommitmentForVerilog> Serializable
    for AppendProof<D, V>
where
    <V as VectorCommitmentForVerilog>::Commitment: Serializable,
    ForestDigest<D, V>: Serializable,
    ForestAppendProof<D, V>: Serializable,
    HashVectorTreeNode<D, V>: Serializable,
    <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode: Serializable,
    MerkleProof<NodePayload<D, V, PrefixLeafNode<D, V>>>: Serializable,
    NodePayload<D, V, PrefixLeafNode<D, V>>: Serializable,
{
    fn serialize(&self) -> Vec<u8> {
        let mut vec = Vec::new();

        // cnt: usize
        let mut bytes = usize_to_bytes(self.cnt, (usize::BITS / 8) as usize);
        vec.append(&mut bytes);

        //elem: <HashVectorTreeNode<D, V> as ProofExtractable>::ProofNode,
        bytes = self.elem.serialize();
        vec.append(&mut bytes);

        bytes = self.elem_leaf.serialize();
        vec.append(&mut bytes);

        bytes = <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode::serialize(
            &self.tree,
        );
        vec.append(&mut bytes);

        // forest: ForestDigest<D, V>
        bytes = self.forest.serialize();
        vec.append(&mut bytes);

        // insert_proof: ForestAppendProof<D, V>
        bytes = self.insert_proof.serialize();
        vec.append(&mut bytes);

        // prefix_insert_proof: MerkleProof<HashVectorTreeNode<D, V>>
        bytes = self.prefix_insert_proof.serialize();
        vec.append(&mut bytes);

        vec
    }
    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let cnt = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;
        let elem =
            <HashVectorTreeNode<D, V> as ProofExtractable>::ProofNode::deserialize_as_a_unit(
                bytes, begin,
            )?;
        let elem_leaf =
            NodePayload::<D, V, PrefixLeafNode<D, V>>::deserialize_as_a_unit(bytes, begin)?;
        let tree =
            <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode::deserialize_as_a_unit(bytes, begin)?;
        let forest = ForestDigest::<D, V>::deserialize_as_a_unit(bytes, begin)?;
        let insert_proof = ForestAppendProof::<D, V>::deserialize_as_a_unit(bytes, begin)?;
        let prefix_insert_proof =
            MerkleProof::<NodePayload<D, V, PrefixLeafNode<D, V>>>::deserialize_as_a_unit(
                bytes, begin,
            )?;
        Ok(Self {
            cnt,
            elem,
            elem_leaf,
            tree,
            forest,
            insert_proof,
            prefix_insert_proof,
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
    HashVectorTreeNode<D, V>: Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <HashVectorTreeNode<D, V> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
    NodePayload<D, V, PrefixLeafNode<D, V>>:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
{
    pub key_index: usize,
    pub epoch: usize,
    pub com_delta: usize,
    pub forest_proof: ForestIndexProof<D, V>,
    pub prefix_lookup_proof: MerkleProof<NodePayload<D, V, PrefixLeafNode<D, V>>>,
    pub node: HashVectorTreeNode<D, V>, // Merkle 叶子节点
    pub prefix_node: NodePayload<D, V, PrefixLeafNode<D, V>>, // Prefix 叶子节点
                                        // pub vc_open: <V as VectorCommitmentForVerilog>::OpenProof, // 多项式承诺的打开证明
                                        // pub remapped_index: usize, // remapped index
}

impl<D: Default + Debug + GeneralHasher, V: Clone + Debug + VectorCommitmentForVerilog> Serializable
    for LookupProof<D, V>
where
    <V as VectorCommitmentForVerilog>::Commitment: Serializable,
    ForestIndexProof<D, V>: Serializable,
    HashVectorTreeNode<D, V>: Serializable,
    MerkleProof<NodePayload<D, V, PrefixLeafNode<D, V>>>: Serializable,
    NodePayload<D, V, PrefixLeafNode<D, V>>: Serializable,
{
    fn serialize(&self) -> Vec<u8> {
        let mut vec = Vec::new();

        // key_index: usize
        let mut bytes = usize_to_bytes(self.key_index, (usize::BITS / 8) as usize);
        vec.append(&mut bytes);

        // epoch: usize
        bytes = usize_to_bytes(self.epoch, (usize::BITS / 8) as usize);
        vec.append(&mut bytes);

        // com_delta: usize
        bytes = usize_to_bytes(self.com_delta, (usize::BITS / 8) as usize);
        vec.append(&mut bytes);

        // forest_proof: ForestIndexProof<D, V>
        bytes = self.forest_proof.serialize();
        vec.append(&mut bytes);

        // prefix_lookup_proof: MerkleProof<HashVectorTreeNode<D, V>>
        bytes = self.prefix_lookup_proof.serialize();
        vec.append(&mut bytes);

        // leaf: HashVectorTreeNode<D, V>
        bytes = self.node.serialize();
        vec.append(&mut bytes);

        bytes = self.prefix_node.serialize();
        vec.append(&mut bytes);

        vec
    }

    fn deserialize_as_a_unit(bytes: &[u8], begin: &mut usize) -> Result<Self, DecodingError>
    where
        Self: Sized,
    {
        let key_index = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;
        let epoch = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;
        let com_delta = bytes_to_usize(bytes, (usize::BITS / 8) as usize, begin)?;
        let forest_proof = ForestIndexProof::<D, V>::deserialize_as_a_unit(bytes, begin)?;
        let prefix_lookup_proof =
            MerkleProof::<NodePayload<D, V, PrefixLeafNode<D, V>>>::deserialize_as_a_unit(
                bytes, begin,
            )?;
        let node = HashVectorTreeNode::<D, V>::deserialize_as_a_unit(bytes, begin)?;
        let prefix_node =
            NodePayload::<D, V, PrefixLeafNode<D, V>>::deserialize_as_a_unit(bytes, begin)?;

        Ok(Self {
            key_index,
            epoch,
            com_delta,
            forest_proof,
            prefix_lookup_proof,
            node,
            prefix_node,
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
    HashVectorTreeNode<D, V>: Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <HashVectorTreeNode<D, V> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
    NodePayload<D, V, PrefixLeafNode<D, V>>:
        Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
{
    num_bits: usize,
    epoch: usize,
    com_delta: Vec<u8>, //
    prefix_com_delta: Vec<V>,
    keys: HashMap<<V as VectorCommitmentForVerilog>::Commitment, usize>, // key => key_index
    elem: HashVectorTreeNode<D, V>,
    elems: Vec<HashVectorTreeNode<D, V>>, // key_index => elements
    elem_leaf: NodePayload<D, V, PrefixLeafNode<D, V>>,
    elem_leafs: Vec<NodePayload<D, V, PrefixLeafNode<D, V>>>,
    tree: SparseMerkleTree<NodePayload<D, V, PrefixLeafNode<D, V>>>,
    vector_tree: SparseMerkleTree<NodePayloadVc<V, VectorLeafNode<V>>>,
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
    HashVectorTreeNode<D, V>: Clone + Default + Mergeable + Paddable + ProofExtractable + Debug,
    <HashVectorTreeNode<D, V> as ProofExtractable>::ProofNode:
        Clone + Default + Eq + Mergeable + Serializable + Debug,
    <V as VectorCommitmentForVerilog>::Commitment: Serializable,
    <V as VectorCommitmentForVerilog>::Element: From<u32>,
    VcSMT<V, VectorLeafNode<V>>: Clone,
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
            prefix_com_delta: vec![vc],
            keys: HashMap::new(),
            elem: <HashVectorTreeNode<D, V>>::default(),
            elems: vec![],
            elem_leaf: NodePayload::<D, V, PrefixLeafNode<D, V>>::default(),
            elem_leafs: vec![],
            tree: SparseMerkleTree::<NodePayload<D, V, PrefixLeafNode<D, V>>>::default(),
            vector_tree: SparseMerkleTree::<NodePayloadVc<V, VectorLeafNode<V>>>::default(),
            forest: MTForest::<D, V>::default(),
        }
    }

    //先写一个能够运行的版本，然后再写返回pos的，最后再改为commitment预计算的版本
    fn append_process(
        &mut self,
        precompute_tree: &mut VcSMT<Self::VC, VectorLeafNode<Self::VC>>,
        pp: &Self::ProverKeys,
        height: usize,
        n: usize,
        log_domain_size: usize,
    ) {
        self.epoch += 1;
        let conn = create_db("Verilog.db").expect("open/create Verilog.db failed");
        self.vector_tree = mem::take(precompute_tree);
        let mut list: Vec<(TreeIndex, NodePayload<D, V, PrefixLeafNode<D, V>>)> = Vec::new();
        let mut seed_idx: TreeIndex = TreeIndex::zero(height);
        let mut seed_leaf = PrefixLeafNode::<D, V>::default();
        let mut seed_node = NodePayload::<D, V, PrefixLeafNode<D, V>>::leaf(seed_leaf);
        // let mut seed_node = PrefixLeafNode::<D, V>::default();
        list.push((seed_idx.clone(), seed_node.clone()));

        self.forest = MTForest::<D, V>::default();
        let mut last_insert_proof = ForestAppendProof::<D, V>::new();
        self.tree = SparseMerkleTree::<NodePayload<D, V, PrefixLeafNode<D, V>>>::new(height);
        self.tree.build(&list, &ALL_ZEROS_SECRET);
        // let log_domain_size = get_domain_size(n);
        let positions = 1usize << log_domain_size; //可容纳的叶子数量
        let mut remapped_evals: Vec<V::Element> =
            vec![<V as VectorCommitmentForVerilog>::Element::from(0u32); 1 << log_domain_size];
        let pos = vec![0usize; n as usize];
        let mut values: Vec<V::Element> =
            vec![<V as VectorCommitmentForVerilog>::Element::from(0u32); 1 << log_domain_size];
        for i in 0..(n as usize) {
            let remapped_index =
                remap_vector_index_to_root_of_unity_index(i as usize, log_domain_size);
            remapped_evals[remapped_index] =
                <V as VectorCommitmentForVerilog>::Element::from(i as u32);
            // 从数据库中加载预计算行
            let row = load_precompute_row::<<V as VectorCommitmentForVerilog>::Curve>(
                &conn,
                remapped_index,
            )
            .unwrap_or_else(|e| panic!("load_precompute_row(k={}) failed: {e}", remapped_index))
            .unwrap_or_else(|| panic!("missing precompute row at k={}", remapped_index));
            let root_vc = self.vector_tree.get_root_raw().get_internal().vc.clone();
            let base_vc: &Self::G1Aff = &root_vc.0;
            // let vectortree_vc = self.vector_tree.get_root_raw().get_internal().vc;
            let delta = delta_from_kv::<D, V, _>(i as u64, &remapped_evals[remapped_index]);
            let commit: Self::G1Aff = add_scaled_affine(base_vc, &row.lang.0, &delta);
            let vc_new: KzgCommitment<<V as VectorCommitmentForVerilog>::Curve> =
                KzgCommitment::<<V as VectorCommitmentForVerilog>::Curve>(commit);
            let delta_all = remapped_evals[remapped_index].clone() + delta.clone();
            // proof 应该先获取先前的，然后再更新新的。
            let pi_ref = row.pi.as_ref().expect("missing proof");
            let proof_acc = adjust_proof_with_u::<<V as VectorCommitmentForVerilog>::Curve>(
                pi_ref, &row.u, &delta,
            );
            let value_i = remapped_evals[remapped_index].clone();
            // let proof_v = proof_acc.into();

            let elem =
                HashVectorTreeNode::<D, V>::new(hash_to_vec(&D::default, &(i as u32)), vc_new);
            self.elem = elem.clone();

            self.elems.push(elem.clone());

            let prefix_leaf = PrefixLeafNode::<D, V>::new_leaf(
                i,
                vec![i],
                vec![value_i],
                delta.clone(),
                delta_all,
                vc_new.clone(),
                Some(proof_acc),
            );
            let payload = NodePayload::<D, V, PrefixLeafNode<D, V>>::leaf(prefix_leaf);
            self.elem_leaf = payload.clone();
            self.elem_leafs.push(payload.clone());
            let idx = TreeIndex::from_u64(self.tree.get_height(), (i % positions) as u64);
            // println!("idx:{:?},", idx);
            last_insert_proof = self.forest.append(&elem);
            self.tree.update(&idx, payload, &ALL_ZEROS_SECRET);
        }
        print_output(&self.tree);
        let forest_leaf = self.elems[n - 1].clone();
        let forest_com = self.forest.get_digest().get_vc().clone();
        let prefix_com = self.tree.get_root_raw().get_internal().vc.clone();
        // println!("forest_com:{:?}, prefix_com:{:?}", forest_com, prefix_com);
        assert_eq!(forest_com, prefix_com);
        let index_list = vec![TreeIndex::from_u64(self.tree.get_height(), (n - 1) as u64)];
        let prefix_proof =
            MerkleProof::<NodePayload<D, V, PrefixLeafNode<D, V>>>::generate_inclusion_proof(
                &self.tree,
                &index_list,
            )
            .unwrap();
        let leaf_proof_node =
            <NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::get_proof_node(
                &self.elem_leafs[n - 1],
            );
        println!("leaf_proof_node: {:?}", leaf_proof_node);
        assert_eq!(
            prefix_proof.verify(&leaf_proof_node, &self.tree.get_root()),
            true
        );
        self.num_bits = n;

        // let forest_proof =
        //proof和digest
        // VerilogDigest::<D, V>::new(self.epoch, n, prefix_com, forest.get_digest());
        AppendProof::<D, V> {
            cnt: n,
            elem: forest_leaf,
            elem_leaf: self.elem_leafs[n - 1].clone(),
            tree: self.tree.get_root().clone(),
            forest: self.forest.get_digest(),
            insert_proof: last_insert_proof,
            prefix_insert_proof: prefix_proof,
        };
    }

    //改为返回appendproof
    fn append(
        &mut self,
        pp: &Self::ProverKeys,
        height: usize,
        i: usize,
        log_domain_size: usize,
    ) -> (TreeIndex, Self::AppendProof) {
        let conn = create_db("Verilog.db").expect("open/create Verilog.db failed");
        self.epoch += 1;
        let j: usize = i;
        let positions = 1usize << log_domain_size; //可容纳的叶子数量
                                                   // 1) 生成多项式与承诺

        let mut remapped_evals: Vec<V::Element> =
            vec![<V as VectorCommitmentForVerilog>::Element::from(0u32); positions];
        let remapped_index = remap_vector_index_to_root_of_unity_index(j, log_domain_size);
        remapped_evals[remapped_index] = <V as VectorCommitmentForVerilog>::Element::from(j as u32);
        let row =
            load_precompute_row::<<V as VectorCommitmentForVerilog>::Curve>(&conn, remapped_index)
                .unwrap_or_else(|e| panic!("load_precompute_row(k={}) failed: {e}", remapped_index))
                .unwrap_or_else(|| panic!("missing precompute row at k={}", remapped_index));
        let root_vc = self.vector_tree.get_root_raw().get_internal().vc.clone();
        let base_vc: &Self::G1Aff = &root_vc.0;
        let delta = delta_from_kv::<D, V, _>(j as u64, &remapped_evals[remapped_index]);
        let commit: Self::G1Aff = add_scaled_affine(base_vc, &row.lang.0, &delta);
        let vc_new: KzgCommitment<<V as VectorCommitmentForVerilog>::Curve> =
            KzgCommitment::<<V as VectorCommitmentForVerilog>::Curve>(commit);

        let value_j = remapped_evals[remapped_index].clone();
        let delta_all = remapped_evals[remapped_index].clone() + delta.clone();
        let pi_ref = row.pi.as_ref().expect("missing proof");
        let proof_acc =
            adjust_proof_with_u::<<V as VectorCommitmentForVerilog>::Curve>(pi_ref, &row.u, &delta);

        let elem = HashVectorTreeNode::<D, V>::new(hash_to_vec(&D::default, &(j as u32)), vc_new);
        let prefix_leaf = PrefixLeafNode::<D, V>::new_leaf(
            j,
            vec![j],
            vec![value_j],
            delta.clone(),
            delta_all,
            vc_new.clone(),
            Some(proof_acc),
        );
        let payload = NodePayload::<D, V, PrefixLeafNode<D, V>>::leaf(prefix_leaf);
        let idx = TreeIndex::from_u64(self.tree.get_height(), (j % positions) as u64);
        self.elem = elem.clone();
        self.elems.push(elem.clone());
        self.elem_leaf = payload.clone();
        self.elem_leafs.push(payload.clone());
        // 2) 更新森林与前缀树
        let forest_proof = self.forest.append(&elem);
        let byte_len = forest_proof.serialize();
        println!(
            "forest_proof len: {:?}, forest_proof:{:?}",
            byte_len.len(),
            forest_proof
        );
        self.tree.update(&idx, payload.clone(), &ALL_ZEROS_SECRET);
        print_output(&self.tree);

        // 3) 同步性校验
        let forest_com = self.forest.get_digest().get_vc().clone();
        let prefix_com = self.tree.get_root_raw().get_internal().vc.clone();
        assert_eq!(
            forest_com, prefix_com,
            "append_one 后 forest 与 prefix-tree 承诺不一致"
        );
        let index_list = vec![TreeIndex::from_u64(
            self.tree.get_height(),
            (j % positions) as u64,
        )];
        let prefix_proof =
            MerkleProof::<NodePayload<D, V, PrefixLeafNode<D, V>>>::generate_inclusion_proof(
                &self.tree,
                &index_list,
            )
            .unwrap();

        self.num_bits = j + 1;

        (
            idx,
            AppendProof::<D, V> {
                cnt: j,
                elem: elem.clone(),
                elem_leaf: payload.clone(),
                tree: self.tree.get_root().clone(),
                forest: self.forest.get_digest(),
                insert_proof: forest_proof,
                prefix_insert_proof: prefix_proof,
            },
        )
    }

    fn get_digest(&self) -> Self::Digest {
        VerilogDigest::new(
            self.epoch,
            self.forest.get_n(),
            self.tree.get_root_raw().get_internal().vc.clone(),
            self.forest.get_digest(),
            self.tree.get_root().clone(),
        )
    }

    fn verify_append(
        pp: &Self::PublicParam, //先保留pp，因为在验证commitment的pair时会用到。
        pre_digest: &Self::Digest,
        digest: &Self::Digest,
        proof: &Self::AppendProof,
        num_bits: usize,
    ) -> bool {
        if !MTForest::<D, V>::verify_append(
            &pre_digest.forest,
            &digest.forest,
            &proof.elem,
            &proof.insert_proof,
        ) {
            println!("MTForest verify_append failed");
            return false;
        }
        if !MerkleProof::<NodePayload<D, V, PrefixLeafNode<D, V>>>::verify(
            &proof.prefix_insert_proof,
            &<NodePayload<D, V, PrefixLeafNode<D, V>> as ProofExtractable>::get_proof_node(
                &proof.elem_leaf,
            ),
            &proof.tree,
        ) {
            println!("MerkleProof verify failed");
            return false;
        }
        true
    }

    //先按照特定的index写，forest的index和tree的index
    fn prove_index(&self, pp: &Self::ProverKeys, index: usize) -> Option<(Self::LookupProof)> {
        let conn = create_db("Verilog.db").expect("open/create Verilog.db failed");
        let h = self.tree.get_height();
        let cap = 1usize << h;
        if index >= cap {
            return None;
        }
        //prefix index proof
        let index_list = vec![TreeIndex::from_u64(
            self.tree.get_height(),
            (index % cap) as u64,
        )];

        let prefix_proof =
            MerkleProof::<NodePayload<D, V, PrefixLeafNode<D, V>>>::generate_inclusion_proof(
                &self.tree,
                &index_list,
            )
            .unwrap();
        //Forest index proof
        let forest_proof = self.forest.prove_index(index)?;
        let log_domain_size = h;
        let mut remapped_evals = vec![
        <<<V as VectorCommitmentForVerilog>::Curve as Pairing>::ScalarField as ark_ff::Zero>::zero();
        cap
    ];
        // 如何通过index获取到leaf的内容
        let remapped_index = remap_vector_index_to_root_of_unity_index(index, log_domain_size);
        remapped_evals[remapped_index] =
            <<V as VectorCommitmentForVerilog>::Curve as Pairing>::ScalarField::from(index as u32);
        let row =
            load_precompute_row::<<V as VectorCommitmentForVerilog>::Curve>(&conn, remapped_index)
                .unwrap_or_else(|e| panic!("load_precompute_row(k={}) failed: {e}", remapped_index))
                .unwrap_or_else(|| panic!("missing precompute row at k={}", remapped_index));
        let root_vc = self.vector_tree.get_root_raw().get_internal().vc.clone();
        let base_vc: &Self::G1Aff = &root_vc.0;
        let delta = delta_from_kv::<D, V, _>(index as u64, &remapped_evals[remapped_index]);
        let commit: Self::G1Aff = add_scaled_affine(base_vc, &row.lang.0, &delta);
        let vc_new: KzgCommitment<<V as VectorCommitmentForVerilog>::Curve> =
            KzgCommitment::<<V as VectorCommitmentForVerilog>::Curve>(commit);

        let node = HashVectorTreeNode::<D, V>::new(
            hash_to_vec(&D::default, &(index as u32)),
            vc_new.clone(),
        );
        let prefix_node = NodePayload::<D, V, PrefixLeafNode<D, V>>::default();
        //还需要添加vc_open,打开多项式，进行验证。在LookupProof中添加vc_open
        let proof = LookupProof::<D, V> {
            key_index: index,
            epoch: self.epoch,
            com_delta: self.com_delta.len(),
            forest_proof,
            prefix_lookup_proof: prefix_proof,
            node: node.clone(),
            prefix_node: prefix_node.clone(),
        };
        // let y: Self::VcElement = remapped_evals[remapped_index];

        Some((proof))
    }

    fn verify_index(
        pp: &Self::PublicParam,
        digest: &Self::Digest,
        key: &Self::Element,
        index: usize,
        eval: &Self::VcElement,
        proof: &Self::LookupProof,
    ) -> bool {
        if proof.key_index != index {
            println!("key_index does not match");
            return false;
        }
        //这里的elem是hashvectorenode
        if !MTForest::<D, V>::verify_index(&digest.forest, index, &proof.node, &proof.forest_proof)
        {
            println!("MTForest verify_index failed");
            return false;
        }
        // if !MerkleProof::<HashVectorTreeNode<D, V>>::verify(
        //     &proof.prefix_lookup_proof,
        //     &<HashVectorTreeNode<D, V> as ProofExtractable>::get_proof_node(&proof.node),
        //     &digest.tree,
        // ) {
        //     println!("MerkleProof verify failed");
        //     return false;
        // }
        //添加commitment的验证
        true
    }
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
        let height = 7;
        let mut verilog = VerilogPlain::<D, VcKzg<G>>::new(&pk, 128);
        let mut vcsmt = build_vector_tree::<D, G>();
        // let precomput_vc = vcsmt.get_root();
        //1. 先创建一个100叶子的树
        verilog.append_process(&mut vcsmt, &pk, height, 127, 7);
        let pre_digest = verilog.get_digest();
        //2. 再append一个元素
        let (idx, append_proof) = verilog.append(
            &pk,
            height,
            verilog.num_bits, // i
            7,                // log_domain_size
        );
        let index = vec![TreeIndex::from_u64(
            verilog.tree.get_height(),
            idx.to_usize() as u64,
        )];
        let digest = verilog.get_digest();
        let append_digest = verilog.forest.get_digest();

        let tree_digest = verilog.tree.get_root();
        println!(
            "digest: {:?}, append_digest:{:?}, tree_digest:{:?}",
            digest.forest, append_digest, tree_digest
        );
        // 开始写AppendProof
        // let proof = MerkleProof::<NodePayload<D, VcKzg<G>, PrefixLeafNode<D, VcKzg<G>>>>::generate_inclusion_proof(
        //     &verilog.tree,
        //     &index,
        // )
        // .unwrap();
        // // 最后一个添加的叶子节点
        // let leaf_proof_node = <HashVectorTreeNode<D, VcKzg<G>> as ProofExtractable>::get_proof_node(
        //     &append_proof.elem,
        // );
        // assert!(
        //     proof.verify(&leaf_proof_node, &verilog.tree.get_root()),
        //     "证明验证失败"
        // );
        // // 开始写VerifyAppend
        // assert!(
        //     VerilogPlain::<D, VcKzg<G>>::verify_append(
        //         &pp,
        //         &pre_digest,
        //         &digest,
        //         &append_proof,
        //         128,
        //     ),
        //     "验证失败"
        // );

        // //prove_index和verify_index
        // let index = 42usize;
        // let lookup_proof = verilog.prove_index(&pk, index).expect("prove_index failed");
        // let key_val = G::ScalarField::zero();
        // assert!(
        //     VerilogPlain::<D, VcKzg<G>>::verify_index(
        //         &pp,
        //         &digest,
        //         &key_val,
        //         index,
        //         &key_val,
        //         &lookup_proof
        //     ),
        //     "prove_index failed"
        // );
    }

    // 创建预计算的tree
    pub fn build_vector_tree<D, G>() -> VcSMT<VcKzg<G>, VectorLeafNode<VcKzg<G>>>
    where
        D: Default + core::fmt::Debug + GeneralHasher,
        G: Pairing + core::fmt::Debug + Hash,
    {
        const LEAF_NUM: usize = 128;
        const TREE_HEIGHT: usize = 7;
        let conn = create_db("Verilog.db").expect("open/create Verilog.db failed");
        // 2) 域大小与映射
        let log_domain_size = get_domain_size(128);
        let mut list: Vec<(TreeIndex, NodePayloadVc<VcKzg<G>, VectorLeafNode<VcKzg<G>>>)> =
            Vec::new();
        let positions = 1usize << log_domain_size;
        for j in 0..LEAF_NUM {
            let k: usize = remap_vector_index_to_root_of_unity_index(j, log_domain_size);
            // 从 DB 取出第 k 行
            let row = load_precompute_row::<G>(&conn, k)
                .unwrap_or_else(|e| panic!("load_precompute_row(k={}) failed: {e}", k))
                .unwrap_or_else(|| panic!("missing precompute row at k={}", k));
            let val: <G as Pairing>::ScalarField = G::ScalarField::from(j as u32);
            let leaf = VectorLeafNode::<VcKzg<G>>::new_leaf(
                j as usize,
                val,
                row.lang.clone(),
                row.u.clone(),
                row.vc.clone(),
                row.pi
                    .clone()
                    .expect("missing evaluation proof for this row"),
            );
            let payload = NodePayloadVc::<VcKzg<G>, VectorLeafNode<VcKzg<G>>>::leaf(leaf);
            let idx = TreeIndex::from_u64(TREE_HEIGHT, (j % positions) as u64);
            list.push((idx, payload));
        }
        let mut vcsmt: VcSMT<VcKzg<G>, VectorLeafNode<VcKzg<G>>> =
            SparseMerkleTree::new(TREE_HEIGHT);
        vcsmt.build(&list, &ALL_ZEROS_SECRET);
        print_output(&vcsmt);
        vcsmt
    }
}
