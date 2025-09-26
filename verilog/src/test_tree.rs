#![allow(dead_code)]
use std::hash::Hash;
use std::marker::PhantomData;

use acc_kzg::kzg::Commitment;
use acc_rsa::hash::GeneralHasher;
use acc_rsa::hash::{blake3::Blake3, hash_to_vec};
use ark_ec::pairing::Pairing;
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

use crate::traits::VectorCommitmentForVerilog;
use crate::vector::VcKzg;

// 对于Merkle tree leaf node 和 prefix tree leaf node的测试
// 对于在sqlite中取出数据，并且创建tree的测试
#[cfg(test)]
mod tests {
    use super::*;
    use crate::precompute_node::{NodePayloadVc, VcSMT, VectorLeafNode};
    use crate::store::create_db;
    use crate::store::load_precompute_row;
    use crate::vector::{
        add_scaled_affine, adjust_proof_with_u, remap_vector_index_to_root_of_unity_index, VcKzg,
    };
    use crate::verilog_node::{
        delta_from_kv, MerkleLeafNode, NodePayload, PrefixLeafNode, SMTLeaf,
    };
    use acc_kzg::kzg::{
        compute_sca_inverse, interpolate_L, parallel_compute_lagrange_basis,
        parallel_compute_sca_inverse, parallel_interpolate_poly, parallel_interpolate_u,
        EvaluationProof,
    };
    use acc_kzg::{self, add_vc, get_domain_size, merge, new_vector};
    use ark_bls12_381::Bls12_381;
    use ark_ec::pairing::Pairing;
    use ark_ec::AffineRepr;
    use ark_ec::CurveGroup;
    use ark_ec::PrimeGroup;
    use ark_ff::PrimeField;
    use ark_ff::Zero;
    use ark_poly::{EvaluationDomain, GeneralEvaluationDomain};
    use std::fmt::Debug;

    #[test]
    fn test_smt_leaf() {
        // test_build_merkle_tree_leaf::<Blake3, Bls12_381>();
        // test_build_pre_compute_tree_leaf::<Blake3, Bls12_381>();
        // test_build_pre_compute_sqlite_tree::<Blake3, Bls12_381>();
        test_vector_commitment::<Blake3, Bls12_381>(); //测试vector commitment
    }

    // Merkle tree测试
    fn test_build_merkle_tree_leaf<
        D: Default + Debug + GeneralHasher,
        G: Pairing + Debug + Hash,
    >() {
        // let conn = create_db("Verilog.db").expect("open/create Verilog.db failed");
        let (pk, pp) = VcKzg::<G>::set_up(1026);
        let mut entries: Vec<NodePayload<D, VcKzg<G>, MerkleLeafNode<D, VcKzg<G>>>> = vec![];
        let log_domain_size = get_domain_size(128);
        let mut full: Vec<G::ScalarField> = vec![G::ScalarField::zero(); 1 << log_domain_size];
        let domain = GeneralEvaluationDomain::<G::ScalarField>::new(1 << log_domain_size).unwrap();
        let roots_of_unity: Vec<_> = domain.elements().collect();
        let mut remapped_evals = vec![G::ScalarField::zero(); 1 << log_domain_size];
        for i in 0..128 {
            let remapped_index = remap_vector_index_to_root_of_unity_index(i, log_domain_size); //转换为单元根
            remapped_evals[remapped_index] = G::ScalarField::from(i as u32);
        }
        let sca_inverse = compute_sca_inverse::<G>(&roots_of_unity); //这里应该传递域元素
        let lang = parallel_compute_lagrange_basis::<G>(&roots_of_unity);
        let ls = interpolate_L::<G>(&sca_inverse, &lang);
        let ls_commit_vc: Vec<_> = ls.iter().map(|poly| pk.ck.commit(poly)).collect();
        let u_polys = parallel_interpolate_u::<G>(&roots_of_unity, &sca_inverse, &lang);
        let u_commit_vc: Vec<_> = u_polys.iter().map(|poly| pk.ck.commit(poly)).collect();
        let (poly, polys) =
            parallel_interpolate_poly::<G>(&roots_of_unity, &remapped_evals, &sca_inverse, &lang);
        let polys_commit_vc: Vec<_> = polys.iter().map(|poly| pk.ck.commit(poly)).collect();
        let mut pi_proofs_by_k: Vec<Option<EvaluationProof<G>>> = vec![None; 1 << log_domain_size];
        for i in 0..128 {
            let k = remap_vector_index_to_root_of_unity_index(i, log_domain_size);
            let xk = roots_of_unity[k];
            let (eval, proof) = pk.ck.open(&poly, &xk);
            pi_proofs_by_k[k] = Some(proof);
        }
        let pi_proofs: Vec<EvaluationProof<G>> = pi_proofs_by_k
            .into_iter()
            .map(|o| o.expect("proof missing"))
            .collect();
        let vc: Commitment<G> = pk.ck.commit(&poly);
        for i in 0..128 {
            let remapped_index = remap_vector_index_to_root_of_unity_index(i, log_domain_size); //转换为单元根
            let delta = delta_from_kv::<D, VcKzg<G>, G::ScalarField>(
                i as u64,
                &remapped_evals[remapped_index],
            );
            let commit = add_scaled_affine(&vc.0, &ls_commit_vc[remapped_index].0, 1, &delta);
            let vc_new = Commitment::<G> { 0: commit };

            let proof = adjust_proof_with_u::<G>(
                &pi_proofs[remapped_index],
                &u_commit_vc[remapped_index],
                1,
                &delta,
            );
            let base = G::ScalarField::from(i as u32);
            let val = base + delta;
            assert_eq!(
                VcKzg::<G>::verify_index(&pp, &vc_new, i, &val, &proof),
                true,
                "verify_index failed at index {}",
                i
            );
            // let leaf_aff = (ls_commit_vc[remapped_index]
            //     .0
            //     .into_group()
            //     .mul_bigint(val.into_bigint()))
            // .into_affine();
            // let leaf_vc = Commitment::<G>(leaf_aff);  //测试vector commitment的更新
            let leaf = MerkleLeafNode::<D, VcKzg<G>>::new_leaf(
                i as usize,
                i as usize,
                remapped_evals[remapped_index],
                delta,
                <G::ScalarField as Zero>::zero(), //先设置为0
                vc_new,
                // leaf_vc,
                proof.clone(),
            );

            entries.push(NodePayload::<D, VcKzg<G>, MerkleLeafNode<D, VcKzg<G>>>::leaf(leaf));
            //value=H(i)+H(i||val)

            full[remapped_index] = val;
        }
        let pairs: Vec<NodePayload<D, VcKzg<G>, MerkleLeafNode<D, VcKzg<G>>>> =
            entries.iter().map(|e| e.clone()).collect();
        // println!("pairs{:?}", pairs);
        let tree = SparseMerkleTree::<NodePayload<D,VcKzg<G>,MerkleLeafNode<D,VcKzg<G>>>>::new_merkle_tree(&pairs);
        let index_list = vec![TreeIndex::from_u64(tree.get_height(), 2)];

        let proof = MerkleProof::<NodePayload<D,VcKzg<G>,MerkleLeafNode<D,VcKzg<G>>>>::generate_inclusion_proof(&tree, &index_list).unwrap();
        let sample_internal = match &entries[2] {
            NodePayload::Internal(internode) => internode.clone(),
            NodePayload::Leaf(leaf) => leaf.internode.clone(),
        };
        assert_eq!(proof.verify(&sample_internal, &tree.get_root()), true);
        print_output(&tree);
        let commitment = &tree.get_root_raw();
        let expect_poly = new_vector::<G>(&full);
        let expect_com = pk.ck.commit(&expect_poly);
        println!(
            "理想中的commitment{:?},Tree 的 commitment: {:?}",
            expect_com,
            commitment.get_internal().vc,
        ); //这里不相等是对的

        // 写一个Tree leaf 的 pair的验证，要有路径和配对 这个可能不对，要改
        if let NodePayload::Leaf(leaf) = &entries[2] {
            let leaf_index = leaf.key;
            let leaf_vc = &leaf.vc;
            let leaf_proof = &leaf.proof;
            let remapped_index =
                remap_vector_index_to_root_of_unity_index(leaf_index, log_domain_size); //转换为单元根
            let delta = delta_from_kv::<D, VcKzg<G>, G::ScalarField>(
                leaf_index as u64,
                &remapped_evals[remapped_index],
            );
            let leaf_value = &leaf.value;
            let leaf_delta = &leaf.delta;
            let leaf_val1 = G::ScalarField::from(leaf_index as u32) + delta;
            let leaf_val = leaf_value.clone() + leaf_delta.clone();
            println!(
                "leaf_index: {}, delta: {:?}, leaf_value:{:?}, leaf_delta:{:?}",
                leaf_index, delta, leaf_value, leaf_delta
            );
            println!("leaf_val1: {:?}, leaf_val: {:?}", leaf_val1, leaf_val);

            assert_eq!(
                VcKzg::<G>::verify_index(
                    &pp,
                    &leaf_vc,
                    leaf_index,
                    &leaf_val,
                    &leaf_proof.as_ref().unwrap()
                ),
                true,
                "verify_index failed at index {}",
                leaf_index
            );
        }
        //测试正确性
        let mut sum_leaves = <G as Pairing>::G1::zero();
        // let mut sum_leaves = <G::G1 as CurveGroup>::zero();
        for e in &entries {
            if let NodePayload::Leaf(leaf) = e {
                sum_leaves += leaf.vc.0.into_group(); // Affine -> Projective，加起来
            }
        }
        let sum_leaves_aff = sum_leaves.into_affine();
        assert_eq!(
            sum_leaves_aff,
            tree.get_root_raw().get_internal().vc.0,
            "root VC ≠ sum of leaf VCs; 内部合并或 padding 有问题"
        );
    }

    // 测试precompute tree, 并且在sqlite中取出元素
    fn test_build_pre_compute_tree_leaf<
        D: Default + Debug + GeneralHasher,
        G: Pairing + Debug + Hash,
    >() {
        // 先测试vector commitment 然后再测试 lang_basis
        const LEAF_NUM: usize = 100;
        const TREE_HEIGHT: usize = 7;
        // 1) KZG 公共参数
        let (pk, pp) = VcKzg::<G>::set_up(1026);
        let conn = create_db("Verilog.db").expect("open/create Verilog.db failed");
        // 2) 域大小与映射
        let log_domain_size = get_domain_size(128);
        let domain = GeneralEvaluationDomain::<G::ScalarField>::new(1 << log_domain_size).unwrap();
        let roots_of_unity: Vec<_> = domain.elements().collect();
        let mut list: Vec<(
            TreeIndex,
            NodePayloadVc<D, VcKzg<G>, VectorLeafNode<D, VcKzg<G>>>,
        )> = Vec::new();
        let positions = 1usize << log_domain_size;

        let mut full_vector = vec![G::ScalarField::zero(); 1 << log_domain_size]; //这是所有的y值
        let mut tree_full_vector = vec![G::ScalarField::zero(); 1 << log_domain_size]; //这是所需要的y值
        for i in 0..128 {
            let remapped_index =
                remap_vector_index_to_root_of_unity_index(i as usize, log_domain_size);
            full_vector[remapped_index] = G::ScalarField::from(i as u32);
        }
        let sca_inverse = compute_sca_inverse::<G>(&roots_of_unity); //这里应该传递域元素
                                                                     // println!("SCA inverse: {:?}", sca_inverse);
        let lang = parallel_compute_lagrange_basis::<G>(&roots_of_unity);
        let lang_commit_vc: Vec<_> = lang.iter().map(|poly| pk.ck.commit(poly)).collect();
        let u_polys = parallel_interpolate_u::<G>(&roots_of_unity, &sca_inverse, &lang);
        let u_commit_vc: Vec<_> = u_polys.iter().map(|poly| pk.ck.commit(poly)).collect();
        let (poly, polys) =
            parallel_interpolate_poly::<G>(&roots_of_unity, &full_vector, &sca_inverse, &lang);
        let polys_commit_vc: Vec<_> = polys.iter().map(|poly| pk.ck.commit(poly)).collect();
        println!("Polys_commit_vc:{:?}", polys_commit_vc);
        for j in 0..LEAF_NUM {
            let remapped_index =
                remap_vector_index_to_root_of_unity_index(j as usize, log_domain_size);
            tree_full_vector[remapped_index] = full_vector[remapped_index];
            let xk = roots_of_unity[remapped_index];
            let (eval, proof) = pk.ck.open(&poly, &xk);
            let leaf = VectorLeafNode::<D, VcKzg<G>>::new_leaf(
                j as usize,
                full_vector[remapped_index],
                lang_commit_vc[remapped_index].clone(),
                u_commit_vc[remapped_index].clone(),
                polys_commit_vc[remapped_index].clone(),
                proof.clone(),
            );
            let row = load_precompute_row::<G>(&conn, remapped_index)
                .unwrap_or_else(|e| panic!("load_precompute_row(k={}) failed: {e}", remapped_index))
                .unwrap_or_else(|| panic!("missing precompute row at k={}", remapped_index));
            println!(
                "tree_full_vector j:{:?}, eval:{:?}, proof:{:?}, expect_proof:{:?}",
                tree_full_vector[remapped_index],
                eval,
                proof.clone(),
                row.pi.expect("missing evaluation proof"),
            );
            let payload = NodePayloadVc::<D, VcKzg<G>, VectorLeafNode<D, VcKzg<G>>>::leaf(leaf);
            let idx = TreeIndex::from_u64(TREE_HEIGHT, (j % positions) as u64);
            list.push((idx, payload));
        }
        let mut vcsmt: VcSMT<D, VcKzg<G>, VectorLeafNode<D, VcKzg<G>>> =
            SparseMerkleTree::new(TREE_HEIGHT);
        vcsmt.build(&list, &ALL_ZEROS_SECRET);
        print_output(&vcsmt);

        // 6）期望的承诺：对full_vector 直接做一次 KZG 承诺
        let poly_full = new_vector::<G>(&tree_full_vector);
        let expect_com = pk.ck.commit(&poly_full);

        let interpolate_poly_vc = pk.ck.commit(&poly); //这是所有元素计算的vector commitment

        // 7）验证承诺
        let root_payload = vcsmt.get_root_raw();
        let root_internal = root_payload.get_internal();
        println!(
            "prefix tree中理想的commitment{:?},prefix Tree 的 commitment: {:?}, Poly的vector commitment:{:?}",
            expect_com, root_internal.vc, interpolate_poly_vc,
        );

        // 提供 index proof
        for i in 0..LEAF_NUM {
            let k = remap_vector_index_to_root_of_unity_index(i, log_domain_size);
            let xk = roots_of_unity[k];
            let (eval, proof) = pk.ck.open(&poly_full, &xk);
            // println!(
            //     "eval:{:?}, tree_full_vector:{:?},proof:{:?}",
            //     eval, tree_full_vector[k], proof
            // );
            assert_eq!(
                eval, tree_full_vector[k],
                "eval mismatch at i={}, k={}",
                i, k
            );
            assert!(
                VcKzg::<G>::verify_index(&pp, &expect_com, i, &eval, &proof),
                "verify_index failed at i={}",
                i
            );
            // 证明序列化/反序列化一致性
            let ser = proof.serialize();
            let de = <VcKzg<G> as VectorCommitmentForVerilog>::EvaluationProof::deserialize(&ser)
                .expect("deserialize proof");
            assert_eq!(proof, de, "proof (de)serialize mismatch at i={}", i);
        }
    }
    // Pre-compute Vector tree 在sqlite中取出数据创建Tree (使用Prefix tree)测试
    fn test_build_pre_compute_sqlite_tree<
        D: Default + Debug + GeneralHasher,
        G: Pairing + Debug + Hash,
    >() {
        // 先测试vector commitment 然后再测试 lang_basis
        const LEAF_NUM: usize = 128;
        const TREE_HEIGHT: usize = 7;
        let conn = create_db("Verilog.db").expect("open/create Verilog.db failed");
        // 1) KZG 公共参数
        let (pk, pp) = VcKzg::<G>::set_up(1026);
        // 2) 域大小与映射
        let log_domain_size = get_domain_size(128);
        let domain = GeneralEvaluationDomain::<G::ScalarField>::new(1 << log_domain_size).unwrap();
        let roots_of_unity: Vec<_> = domain.elements().collect();
        let mut list: Vec<(
            TreeIndex,
            NodePayloadVc<D, VcKzg<G>, VectorLeafNode<D, VcKzg<G>>>,
        )> = Vec::new();
        let positions = 1usize << log_domain_size;
        let mut selected_leaf_vc = vec![G::ScalarField::zero(); 1 << log_domain_size];
        for j in 0..LEAF_NUM {
            let k: usize = remap_vector_index_to_root_of_unity_index(j, log_domain_size);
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
            let idx = TreeIndex::from_u64(TREE_HEIGHT, (j % positions) as u64);
            list.push((idx, payload));

            // 收集期望的叶子 VC，后面做期望根 VC
            selected_leaf_vc[k] = val;
        }
        let mut vcsmt: VcSMT<D, VcKzg<G>, VectorLeafNode<D, VcKzg<G>>> =
            SparseMerkleTree::new(TREE_HEIGHT);
        vcsmt.build(&list, &ALL_ZEROS_SECRET);
        print_output(&vcsmt);
        // 期望根 VC
        let poly_full = new_vector::<G>(&selected_leaf_vc);
        let expect_root_vc = pk.ck.commit(&poly_full);
        // 校验
        let root_payload = vcsmt.get_root_raw();
        let root_internal = root_payload.get_internal();

        println!(
            "expect_root_vc: {:?}\nprefix_tree_root_vc: {:?}",
            expect_root_vc, root_internal.vc
        );

        assert_eq!(
            expect_root_vc.serialize(),
            root_internal.vc.serialize(),
            "root VC mismatch (sum(leaves) != tree root)"
        );

        let remapped_index = remap_vector_index_to_root_of_unity_index(2, log_domain_size); //转换为单元根
        let delta = delta_from_kv::<D, VcKzg<G>, G::ScalarField>(
            2 as u64,
            &selected_leaf_vc[remapped_index],
        );
        let row1 = load_precompute_row::<G>(&conn, remapped_index)
            .unwrap_or_else(|e| panic!("load_precompute_row(k={}) failed: {e}", remapped_index))
            .unwrap_or_else(|| panic!("missing precompute row at k={}", remapped_index));
        let commit = add_scaled_affine(&root_internal.vc.0, &row1.lang.0, 1, &delta);
        let vc_new = Commitment::<G> { 0: commit };

        let proof = adjust_proof_with_u::<G>(&row1.pi.clone().unwrap(), &row1.u, 1, &delta);
        let base = G::ScalarField::from(2 as u32);
        let val = base + delta;
        assert_eq!(
            VcKzg::<G>::verify_index(&pp, &vc_new, 2, &val, &proof),
            true,
            "verify_index failed at index {}",
            2
        );
    }

    fn test_vector_commitment<D: Default + Debug + GeneralHasher, G: Pairing + Debug + Hash>() {
        let conn = create_db("Verilog.db").expect("open/create Verilog.db failed");
        let (pk, pp) = VcKzg::<G>::set_up(1026);
        let log_domain_size = get_domain_size(128);
        let domain = GeneralEvaluationDomain::<G::ScalarField>::new(1 << log_domain_size).unwrap();
        let roots_of_unity: Vec<_> = domain.elements().collect();
        let mut remapped_evals = vec![G::ScalarField::zero(); 1 << log_domain_size];
        for i in 0..128 {
            let remapped_index = remap_vector_index_to_root_of_unity_index(i, log_domain_size); //转换为单元根
            remapped_evals[remapped_index] = G::ScalarField::from(i as u32);
        }
        // let sca_inverse = compute_sca_inverse::<G>(&roots_of_unity); //这里应该传递域元素
        let sca_inverse = parallel_compute_sca_inverse::<G>(&roots_of_unity);
        let lang = parallel_compute_lagrange_basis::<G>(&roots_of_unity);
        let lang_commit_vc: Vec<_> = lang.iter().map(|poly| pk.ck.commit(poly)).collect();
        let u_polys = parallel_interpolate_u::<G>(&roots_of_unity, &sca_inverse, &lang);
        let u_commit_vc: Vec<_> = u_polys.iter().map(|poly| pk.ck.commit(poly)).collect();
        let (poly, polys) =
            parallel_interpolate_poly::<G>(&roots_of_unity, &remapped_evals, &sca_inverse, &lang);
        let polys_commit_vc: Vec<_> = polys.iter().map(|poly| pk.ck.commit(poly)).collect();
        let poly_vc = pk.ck.commit(&poly);
        let Ls = interpolate_L::<G>(&sca_inverse, &lang);
        let Ls_commit_vc: Vec<_> = Ls.iter().map(|poly| pk.ck.commit(poly)).collect();

        for i in 0..128 {
            let remapped_index = remap_vector_index_to_root_of_unity_index(i, log_domain_size); //转换为单元根
            let row = load_precompute_row::<G>(&conn, remapped_index)
                .unwrap_or_else(|e| panic!("load_precompute_row(k={}) failed: {e}", remapped_index))
                .unwrap_or_else(|| panic!("missing precompute row at k={}", remapped_index));
            let base_vi = remapped_evals[remapped_index].clone();
            let delta = delta_from_kv::<D, VcKzg<G>, G::ScalarField>(i as u64, &base_vi);

            let test_commit =
                add_scaled_affine(&poly_vc.0, &Ls_commit_vc[remapped_index].0, 1, &delta);
            let test_vc_new = Commitment::<G> { 0: test_commit };

            let proof_acc1 = adjust_proof_with_u::<G>(
                &row.pi.clone().unwrap(),
                &u_commit_vc[remapped_index],
                1,
                &delta,
            );
            let verfy_value = base_vi.clone() + delta.clone();

            assert!(
                VcKzg::<G>::verify_index(&pp, &test_vc_new, i, &verfy_value, &proof_acc1),
                "verify_index failed at index {}",
                i
            );

            let delta2 = delta_from_kv::<D, VcKzg<G>, G::ScalarField>(i as u64, &base_vi);

            let test_commit1 =
                add_scaled_affine(&poly_vc.0, &Ls_commit_vc[remapped_index].0, 1, &delta2);
            let test_vc_new1 = Commitment::<G> { 0: test_commit1 };

            let deltas = delta + delta2;
            let vc_new = add_vc(&test_vc_new, &test_vc_new1);

            let proof_acc = adjust_proof_with_u::<G>(
                &row.pi.clone().unwrap(),
                &u_commit_vc[remapped_index],
                2,
                &deltas,
            );
            // let verfy_value2 = base_vi.clone() + base_vi.clone() + deltas.clone();
            let two = G::ScalarField::from(2 as u32);
            let verfy_value2 = two * base_vi.clone() + deltas.clone();
            assert!(
                VcKzg::<G>::verify_index(&pp, &vc_new, i, &verfy_value2, &proof_acc),
                "verify_index acc failed at index {}",
                i
            );

            let test_commit2 =
                add_scaled_affine(&poly_vc.0, &Ls_commit_vc[remapped_index].0, 2, &deltas);
            let test_vc_new2 = Commitment::<G> { 0: test_commit2 };
            assert_eq!(test_vc_new2, vc_new);
            let base = G::ScalarField::from(i as u32);
            let val = base + delta;
            let baseUi = Ls_commit_vc[remapped_index]
                .0
                .into_group()
                .mul_bigint(val.into_bigint())
                .into_affine();
            // assert_eq!(
            //     test_vc_new.0, baseUi,
            //     "test_vc_new 不是 base*U_i（检查你的预计算存了什么）"
            // ); // 成功
        }
    }
}
