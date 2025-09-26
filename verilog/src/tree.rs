#![allow(dead_code)]

use std::hash::Hash;
use std::marker::PhantomData;

use acc_kzg::kzg::Commitment;
use acc_rsa::hash::GeneralHasher;
use acc_rsa::hash::{blake3::Blake3, hash_to_vec};
use ark_ec::pairing::Pairing;
// use ndmt::node::NdMTNode;
// use rayon::vec;
use smtree::pad_secret::ALL_ZEROS_SECRET;
use smtree::{
    index::{TreeIndex, MAX_HEIGHT},
    node_template,
    proof::{MerkleProof, RandomSamplingProof},
    traits::{
        InclusionProvable, Mergeable, Paddable, PaddingProvable, ProofExtractable, Rand,
        RandomSampleable, Serializable, TypeName,
    },
    tree::SparseMerkleTree,
    utils::print_output,
};

type SMT<P> = SparseMerkleTree<P>;

use crate::traits::VectorCommitmentForVerilog;
use crate::vector::VcKzg;

// 验证append-only proof时需要pre-digest, new-digest
#[derive(Debug, Clone)]
pub struct TreeDigest<H, V>
where
    H: Default + GeneralHasher,
    V: VectorCommitmentForVerilog,
{
    size: usize,
    hash: Vec<u8>,
    vc: <V as VectorCommitmentForVerilog>::Commitment,
    phantom: PhantomData<H>,
}

// struct Bloom_Entry {
//     pub element: usize,
// }

// impl Bloom_Entry {

// }

// 最简单的测试 Merkle tree 和 prefix tree
#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::fmt::Debug;

    use super::*;
    use crate::vector::{remap_vector_index_to_root_of_unity_index, VcKzg};
    use crate::verilog_node::{HashVectorTreeNode, NodePayload, PrefixLeafNode};
    use acc_kzg::{
        self, add_vc, get_domain_size, init_vector, new, new_g2, new_vector, vc_set_up,
        VcPublicParam,
    };
    use ark_bls12_381::{Bls12_381, Fr};
    use ark_ec::pairing::Pairing;
    use ark_ff::{Field, Zero};
    use ark_poly::{
        univariate::DensePolynomial, EvaluationDomain, GeneralEvaluationDomain, Polynomial,
    };
    use ark_r1cs_std::poly;

    #[test]
    fn test_merkle_tree() {
        test_commitment_merkle_tree::<Blake3, Bls12_381>();
    }

    fn test_commitment_merkle_tree<
        D: Default + Debug + GeneralHasher,
        G: Pairing + Debug + Hash,
    >() {
        let (pk, pp) = VcKzg::<G>::set_up(1026); //初始化commitment
                                                 // 使用hash创建Merkle tree
        let mut entries = vec![];
        let points: Vec<_> = (0..100).map(|j| G::ScalarField::from(j as u32)).collect();
        let log_domain_size = get_domain_size(100);

        for i in 0..100 {
            let mut remapped_evals = vec![G::ScalarField::zero(); 1 << log_domain_size]; //3 创建长度为2^{log_domain_size}的数组，并填充为0
            let remapped_index = remap_vector_index_to_root_of_unity_index(i, log_domain_size); //转换为单元根
            remapped_evals[remapped_index] = G::ScalarField::from(i as u32);
            // println!("i: {}, remapped_evals: {:?}", i, &remapped_evals);
            let poly = new_vector::<G>(&remapped_evals);
            let com = pk.ck.commit(&poly);
            entries.push(HashVectorTreeNode::<D, VcKzg<G>>::new(
                hash_to_vec(&D::default, &(i as u32)),
                com,
            ));
            // println!("i:{}, vc size: {:?}", i, com);
        }
        let pairs: Vec<HashVectorTreeNode<D, VcKzg<G>>> =
            entries.iter().map(|e| e.clone()).collect();
        println!("pairs{:?}", pairs);
        let tree = SparseMerkleTree::<HashVectorTreeNode<D, VcKzg<G>>>::new_merkle_tree(&pairs);
        let index_list = vec![TreeIndex::from_u64(tree.get_height(), 2)];

        let proof: MerkleProof<HashVectorTreeNode<D, VcKzg<G>>> = MerkleProof::<
            HashVectorTreeNode<D, VcKzg<G>>,
        >::generate_inclusion_proof(
            &tree, &index_list
        )
        .unwrap();
        // println!("proof: {:?}", proof);
        assert_eq!(proof.verify(&entries[2], &tree.get_root()), true);

        print_output(&tree);

        //然后测试commitmet
        let evals = points.clone();
        let (vc, eval_proofs) = VcKzg::<G>::commit_with_proof(&pk, &evals);
        let expect_com = vc.get_digest();
        let commitment = &tree.get_root_raw();
        println!(
            "理想中的commitment{:?},Tree 的 commitment: {:?}",
            expect_com, commitment.vc,
        );
    }

    #[test]
    fn test_smt() {
        test_build_prefix_tree::<Blake3, Bls12_381>();
    }
    //还是有问题，prefix tree的数据集合方法是不是跟merkle tree的不一样? 考虑一下deepseek的方案。
    fn test_build_prefix_tree<D: Default + Debug + GeneralHasher, G: Pairing + Debug + Hash>() {
        // prefix tree的建树方法
        const LEAF_NUM: usize = 3;
        const TREE_HEIGHT: usize = 3;
        // let list: Vec<(TreeIndex, HashVectorTreeNode<D, VcKzg<G>>)> =
        //     generate_index_value_pairs::<HashVectorTreeNode<D, VcKzg<G>>>(TREE_HEIGHT, LEAF_NUM);
        // println!("list: {:?}", list);
        let (pk, pp) = VcKzg::<G>::set_up(1026); //初始化commitment
                                                 // 使用hash创建Merkle tree
        let points: Vec<_> = (0..8).map(|j| G::ScalarField::from(j as u32)).collect();
        let log_domain_size = get_domain_size(8);
        let mut list: Vec<(TreeIndex, HashVectorTreeNode<D, VcKzg<G>>)> = Vec::new();
        let mut set: BTreeSet<TreeIndex> = BTreeSet::new();
        let mut full_vector = vec![G::ScalarField::zero(); 1 << log_domain_size];

        for _i in 2..7 {
            // let points: Vec<G::ScalarField> = vec![G::ScalarField::from(i as u32)];
            loop {
                let mut idx: TreeIndex = TreeIndex::zero(3);
                idx.randomize();
                if !set.contains(&idx) {
                    set.insert(idx);
                    break;
                }
            }
        }

        for idx in set {
            // println!("idx:{:?},", idx);
            let mut remapped_evals = vec![G::ScalarField::zero(); 1 << log_domain_size];
            let remapped_index = remap_vector_index_to_root_of_unity_index(
                idx.get_path()[0] as usize,
                log_domain_size,
            );
            // let remapped_index = idx.to_usize();
            remapped_evals[remapped_index] =
                G::ScalarField::from((idx.get_path()[0] as usize) as u32);
            // println!(
            //     "remapped_index: {}, points[idx]: {}, remapped_evals[remapped_index]: {}, idx.get_path()[0]:{}",
            //     remapped_index,
            //     points[idx.get_path()[0] as usize],
            //     remapped_evals[remapped_index],
            //     idx.get_path()[0]
            // );
            full_vector[remapped_index] = G::ScalarField::from((idx.get_path()[0] as usize) as u32);

            let poly = new_vector::<G>(&remapped_evals);
            println!("remapped_evals: {:?}", &remapped_evals);
            //poly应该是根据i确定的，而现在已经定好了所有的
            let com = pk.ck.commit(&poly);
            println!("com: {:?}", com);
            let entries = HashVectorTreeNode::<D, VcKzg<G>>::new(
                hash_to_vec(&D::default, &(idx.to_usize() as u32)),
                com,
            );
            list.push((idx, entries));
        }
        // println!("testpoint: {:?}, list: {:?}", testpoint, list);
        let mut smt = SparseMerkleTree::<HashVectorTreeNode<D, VcKzg<G>>>::new(TREE_HEIGHT);
        smt.build(&list, &ALL_ZEROS_SECRET);
        print_output(&smt);

        let poly_full = new_vector::<G>(&full_vector);
        let expect_com = pk.ck.commit(&poly_full);
        let commitment = &smt.get_root_raw();
        println!(
            "prefix tree中理想的commitment{:?},prefix Tree 的 commitment: {:?}",
            expect_com, commitment.vc,
        );
        // // 验证proof
        let idx = list[2].0.clone();
        // // let idx2: TreeIndex = list[1].0.clone();
        // // println!("idx2: {:?}", idx2);
        let index_list = vec![TreeIndex::from_u32(TREE_HEIGHT, idx.to_usize() as u32)];
        println!("index_list: {:?}", index_list);
        let proof: MerkleProof<HashVectorTreeNode<D, VcKzg<G>>> = MerkleProof::<
            HashVectorTreeNode<D, VcKzg<G>>,
        >::generate_inclusion_proof(
            &smt, &index_list
        )
        .unwrap();
        assert_eq!(proof.verify(&list[2].1, &smt.get_root()), true);
        println!("proof: {:?}", proof);

        let serialized_proof = proof.serialize();
        println!("serialized_proof: {:?}", serialized_proof);
        let deserialized_proof =
            MerkleProof::<HashVectorTreeNode<D, VcKzg<G>>>::deserialize(&serialized_proof[..])
                .unwrap();
        println!("deserialized_proof: {:?}", deserialized_proof);
        assert_eq!(serialized_proof, deserialized_proof.serialize());
        assert_eq!(deserialized_proof.verify(&list[2].1, &smt.get_root()), true);
    }
}
