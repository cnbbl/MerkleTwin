use std::fmt::Debug;
use std::hash::Hash;

use crate::forest::MTForest;
use crate::precompute_node::{NodePayloadVc, VcSMT, VectorLeafNode};
use crate::verilog::AppendProof;
use crate::verilog_node::HashVectorTreeNode;
use crate::verilog_node::{delta_from_kv, MerkleLeafNode, NodePayload, PrefixLeafNode, SMTLeaf};
use acc_rsa::hash::GeneralHasher;
use ark_ec::pairing::Pairing;
use ark_ec::AffineRepr;
use ark_ff::PrimeField;
use ark_poly::univariate::DensePolynomial;
use smtree::index::TreeIndex;
use smtree::traits::Serializable;
use smtree::tree::SparseMerkleTree;

pub type Poly<C> = DensePolynomial<<C as Pairing>::ScalarField>;

pub trait VectorCommitmentForVerilog {
    type Element: Debug + Clone + PrimeField;
    type Curve: Pairing;
    type PublicParam: Clone + Debug;
    type ProverKeys: Clone + Debug;
    type Commitment: Clone + Debug + Hash + Serializable + PartialEq + Eq;
    type EvaluationProof: Clone + Debug + Serializable;
    type RangeProof: Clone + Debug + Serializable;

    fn set_up(n: usize) -> (Self::ProverKeys, Self::PublicParam);

    fn new(pp: &Self::ProverKeys) -> Self;

    fn new_range_proof() -> Self::RangeProof;

    fn element_from_bit_vec(hash: &Vec<bool>) -> Self::Element;

    fn element_to_bit_vec(elem: &Self::Element) -> Vec<bool>;

    fn commit_with_pk(pk: &Self::ProverKeys, poly: &Poly<Self::Curve>) -> Self::Commitment;

    fn merge_node(com1: &Self::Commitment, com2: &Self::Commitment) -> Self::Commitment;

    fn new_empty() -> Self::Commitment;

    fn commit_with_range_proof(
        pp: &Self::ProverKeys,
        evals: &[u32],
        num_bits: usize,
    ) -> (Self, Self::RangeProof)
    where
        Self: Sized;

    fn commit_with_proof(
        pp: &Self::ProverKeys,
        evals: &[Self::Element],
    ) -> (Self, Vec<Self::EvaluationProof>)
    where
        Self: Sized;

    // fn commit_with_proof(pp: &Self::ProverKeys, evals: &[u32], num_bits: usize) -> (Self)
    // where
    //     Self: Sized;

    fn verify_range(
        pp: &Self::PublicParam,
        com: &Self::Commitment,
        num_bits: usize,
        proof: &Self::RangeProof,
        num_elems: usize,
    ) -> bool;

    fn merge(pp: &Self::ProverKeys, vc1: &Self, vc2: &Self) -> Self;

    fn verify_merge(
        com1: &Self::Commitment,
        com2: &Self::Commitment,
        com: &Self::Commitment,
    ) -> bool;

    fn get_digest(&self) -> Self::Commitment;

    fn prove_index(
        &self,
        pp: &Self::ProverKeys,
        index: usize,
    ) -> (Self::Element, Self::EvaluationProof);

    fn verify_index(
        pp: &Self::PublicParam,
        com: &Self::Commitment,
        index: usize,
        eval: &Self::Element,
        proof: &Self::EvaluationProof,
    ) -> bool;
}

pub trait AccumulatorForVerilog {
    type Element: Debug + Clone + Hash + PartialEq + Ord;
    type PublicParam: Clone + Debug;
    type ProverKeys: Clone + Debug;
    type Accumulator: Clone + Debug + Hash + Serializable;
    type Witness: Clone + Debug;
    type MembershipProof: Clone + Debug + Serializable;
    type UnionProof: Clone + Debug + Serializable;
    type DisjointnessProof: Clone + Debug + Serializable;

    fn generate_random_elements(len: usize) -> Vec<Self::Element>;

    fn set_up(n: usize) -> (Self::ProverKeys, Self::PublicParam);

    fn element_from_uint(x: u32) -> Self::Element;

    fn element_from_vec(hash: &Vec<u8>) -> Self::Element;

    fn new(pk: &Self::ProverKeys) -> Self;

    fn get_digest(&self) -> Self::Accumulator;

    fn commit(pp: &Self::ProverKeys, elems: &[Self::Element]) -> Self
    where
        Self: Sized;

    fn commit_withwitnesses(
        pp: &Self::ProverKeys,
        elems: &[Self::Element],
    ) -> (Self, Vec<Self::Witness>)
    where
        Self: Sized;

    fn prove_membership(
        &self,
        pp: &Self::ProverKeys,
        elem: &Self::Element,
        witness: &Self::Witness,
    ) -> Self::MembershipProof;

    fn verify_membership(
        pp: &Self::PublicParam,
        acc: &Self::Accumulator,
        elem: &Self::Element,
        proof: &Self::MembershipProof,
    ) -> bool;

    fn union(pp: &Self::ProverKeys, acc1: &Self, acc2: &Self) -> (Self, Self::UnionProof)
    where
        Self: Sized;

    fn verify_union(
        pp: &Self::PublicParam,
        acc1: &Self::Accumulator,
        acc2: &Self::Accumulator,
        acc3: &Self::Accumulator,
        proof: &Self::UnionProof,
    ) -> bool;

    fn prove_disjointness(
        pp: &Self::ProverKeys,
        acc1: &Self,
        acc2: &Self,
    ) -> Self::DisjointnessProof;

    fn verify_disjointness(
        pp: &Self::PublicParam,
        acc1: &Self::Accumulator,
        acc2: &Self::Accumulator,
        proof: &Self::DisjointnessProof,
    ) -> bool;
}

pub trait Verilog {
    type Element: Debug + Clone + Hash + PartialEq + Ord;
    type VcElement: Clone + Hash + PrimeField;
    type PublicParam: Clone + Debug;
    type ProverKeys: Clone + Debug;
    type Digest: Clone + Debug + Serializable;
    // type Witness: Clone + Debug;
    type AppendProof: Clone + Debug + Serializable;
    // type IndexProof: Clone + Debug + Serializable;
    type G1Aff: AffineRepr;
    type LookupProof: Clone + Debug + Serializable;
    type LookupLeaves: Clone + Debug + Serializable;

    type Hasher: Debug + Default + GeneralHasher;
    type VC: Clone + Debug + VectorCommitmentForVerilog;

    fn set_up(n: usize) -> (Self::ProverKeys, Self::PublicParam);

    fn new(pk: &Self::ProverKeys, num_bits: usize) -> Self;

    fn get_digest(&self) -> Self::Digest;

    fn append(
        &mut self,
        // forest: &mut MTForest<Self::Hasher, Self::VC>,
        // tree: &mut SparseMerkleTree<HashVectorTreeNode<Self::Hasher, Self::VC>>,
        pp: &Self::ProverKeys,
        height: usize,
    ) -> (TreeIndex, Self::AppendProof, Self::LookupLeaves);

    fn append_process(
        &mut self,
        precompute_tree: &mut VcSMT<Self::Hasher, Self::VC, VectorLeafNode<Self::Hasher, Self::VC>>,
        pp: &Self::ProverKeys,
        height: usize,
        key_count: usize,
        repeat_per_key: usize,
    ) -> (TreeIndex, Self::AppendProof, Self::LookupLeaves);

    fn append_store(
        &mut self,
        precompute_tree: &mut VcSMT<Self::Hasher, Self::VC, VectorLeafNode<Self::Hasher, Self::VC>>,
        pp: &Self::ProverKeys,
        height: usize,
        key_count: usize,
        repeat_per_key: usize,
    );

    fn verify_append(
        pp: &Self::PublicParam,
        pre_digest: &Self::Digest,
        digest: &Self::Digest,
        proof: &Self::AppendProof,
        node: &Self::LookupLeaves,
    ) -> bool;

    fn prove_index(
        &self,
        pp: &Self::ProverKeys,
        index: usize,
    ) -> Option<(Self::LookupLeaves, Self::LookupProof)>;

    fn verify_index(
        pp: &Self::PublicParam,
        digest: &Self::Digest,
        index: usize,
        nodes: &Self::LookupLeaves,
        proof: &Self::LookupProof,
    ) -> bool;

    // 加入lookup proof?
}

// Prefix tree obtains leaf node by index
pub trait PrefixLeafAccess<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn get_prefix_leaf(&self, idx: &TreeIndex) -> Option<NodePayload<D, V, PrefixLeafNode<D, V>>>;
}

impl<D, V> PrefixLeafAccess<D, V> for SparseMerkleTree<NodePayload<D, V, PrefixLeafNode<D, V>>>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn get_prefix_leaf(&self, idx: &TreeIndex) -> Option<NodePayload<D, V, PrefixLeafNode<D, V>>> {
        let refs = self.get_merkle_path_ref(idx)?;

        let payload = {
            let node_ref = refs[0].borrow();
            node_ref.get_value().clone()
        };

        match payload {
            NodePayload::Leaf(_) => Some(payload),
            _ => None,
        }
    }
}

pub trait VectorLeafAccess<D, V>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn get_vector_prefix_leaf(
        &self,
        idx: &TreeIndex,
    ) -> Option<NodePayloadVc<D, V, VectorLeafNode<D, V>>>;
}

impl<D, V> VectorLeafAccess<D, V> for SparseMerkleTree<NodePayloadVc<D, V, VectorLeafNode<D, V>>>
where
    D: Default + Debug + GeneralHasher,
    V: Clone + Debug + VectorCommitmentForVerilog,
{
    fn get_vector_prefix_leaf(
        &self,
        idx: &TreeIndex,
    ) -> Option<NodePayloadVc<D, V, VectorLeafNode<D, V>>> {
        let refs = self.get_merkle_path_ref(idx)?;

        let payload = {
            let node_ref = refs[0].borrow();
            node_ref.get_value().clone()
        };

        match payload {
            NodePayloadVc::Leaf(_) => Some(payload),
            _ => None,
        }
    }
}
