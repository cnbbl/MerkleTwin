use acc_rsa::hash::blake3::Blake3;
use acc_rsa::hash::{hash_to_vec, GeneralHasher};
use ark_bls12_381::Bls12_381;
use ark_ec::pairing::Pairing;
use criterion::measurement::WallTime;
use criterion::{
    black_box, criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput,
};
use rayon::result;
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
use std::{fmt::Debug, hash::Hash};

use acc_kzg::{self, get_domain_size, new_vector};
use ark_std::rand::Rng;

use ark_ff::{BigInteger, One, PrimeField, Zero};
use ark_poly::{EvaluationDomain, GeneralEvaluationDomain};
use verilog::{
    forest::{ForestAppendProof, ForestDigest, ForestIndex, ForestIndexProof, MTForest},
    precompute_node::{NodePayloadVc, VcSMT, VectorLeafNode},
    traits::{PrefixLeafAccess, VectorCommitmentForVerilog, Verilog},
    vector::{remap_vector_index_to_root_of_unity_index, VcKzg},
    verilog::{build_vector_tree, VerilogPlain},
    verilog_node::HashVectorTreeNode,
};

fn ceil_log2(mut x: usize) -> usize {
    if x <= 1 {
        return 0;
    }
    x -= 1;
    let mut p = 0;
    while x > 0 {
        p += 1;
        x >>= 1;
    }
    p
}

fn params_from_total(total: usize) -> (usize, usize) {
    let key_count = if total < 100 { total } else { 100 };
    assert!(
        total % key_count == 0,
        "total({}) 不是 key_count({}) 的整数倍",
        total,
        key_count
    );
    let repeat_per_key = total / key_count;
    (key_count, repeat_per_key)
}

fn bench_verilog_consistency<D, G>(c: &mut Criterion)
where
    D: Default + Clone + Debug + GeneralHasher + 'static,
    G: Pairing + Debug + Hash + 'static,
{
    let totals = [
        100_usize,
        1_000usize,
        10_000usize,
        100_000usize,
        1000_000usize,
    ];

    const VEC_HEIGHT: usize = 7; // DB 预计算用的高度
    let srs_n = (1 << (VEC_HEIGHT + 1)) + 2; // 与 DB 匹配的 SRS 长度（例如 1026）

    // 生成与 DB 匹配的 KZG 公共参数
    let (pk, pp) = VerilogPlain::<D, VcKzg<G>>::set_up(srs_n);

    // 仅构建一次向量树，后续 clone 复用；高度必须与 DB 匹配
    let master_vcsmt = build_vector_tree::<D, G>(VEC_HEIGHT);
    let mut group = c.benchmark_group("Append_proof_Bytes_Size");
    for &total in &totals {
        let (key_count, repeat_per_key) = params_from_total(total);
        let prefix_height = ceil_log2(key_count).max(1);
        // 保护性断言：容量必须足够
        assert!(
            key_count <= (1usize << prefix_height),
            "key_count({}) 超过 prefix capacity(2^{})",
            key_count,
            prefix_height
        );

        // ========== append-only proof 生成时间 ==========
        group.throughput(Throughput::Elements(1));
        group.bench_function(
            BenchmarkId::new(
                "Append_Proof_Generation",
                format!(
                    "N={total},keys={key_count},repeat={repeat_per_key},prefix_h={prefix_height},vec_h={VEC_HEIGHT}"
                ),
            ),
            |b| {
                b.iter_batched(
                    || {
                        let mut verilog = VerilogPlain::<D, VcKzg<G>>::new(&pk, key_count);
                        let mut t = master_vcsmt.clone();
                        let (pre_idx, pre_append_proof, pre_node) = verilog.append_process(&mut t, &pk, prefix_height, key_count, repeat_per_key);
                        // println!(
                        //     "1  Pre_AppendProof: pre_Append_proof_size = {} bytes; pre_idx = {:?}, pre_node = {:?}",
                        //     pre_append_proof.serialize().len(),
                        //     pre_append_proof.cnt,
                        //     &pre_node.node,
                        // );
                        verilog
                    },
                    |mut verilog| {
                        let (_idx, append_proof, node) = verilog.append(&pk, prefix_height);
                        black_box((&append_proof, &node));
                        // println!(
                        //     "2  Pre_AppendProof: Append_proof_size = {} bytes; idx = {:?}, node = {:?}",
                        //     append_proof.serialize().len(),
                        //     append_proof.cnt,
                        //     &node.node
                        // );
                    },
                    BatchSize::LargeInput,
                );
            },
        );

        // ========== append-only proof 验证时间 ==========
        let mut verilog_rt = VerilogPlain::<D, VcKzg<G>>::new(&pk, key_count);
        let mut t = master_vcsmt.clone();
        let (pre_idx, pre_append_proof, pre_node) =
            verilog_rt.append_process(&mut t, &pk, prefix_height, key_count, repeat_per_key);

        let pre_digest = verilog_rt.get_digest();
        let (idx, append_proof, node) = verilog_rt.append(&pk, prefix_height);
        let post_digest = verilog_rt.get_digest();

        group.throughput(Throughput::Elements(1));
        group.bench_function(
            BenchmarkId::new("Append_Verification", format!("N={total},keys={key_count},repeat={repeat_per_key},prefix_h={prefix_height},vec_h={VEC_HEIGHT}")),
            |b| {
                b.iter(|| {
                    let ok = VerilogPlain::<D, VcKzg<G>>::verify_append(
                        &pp,
                        &pre_digest,
                        &post_digest,
                        &append_proof,
                        &node,
                    );
                    assert!(ok, "verify_append failed");
                    black_box(ok);
                })
            },
        );

        println!(
            "Now Append_proof: Pre_append_proof_size = {} bytes;Pre_Digest_size = {} bytes, ; Digest_size = {} bytes;",
            pre_append_proof.serialize().len(),
            pre_digest.serialize().len(),
            post_digest.serialize().len()
        );
    }
    group.finish();
}

fn bench_verilog_consistency_bls12_381(c: &mut Criterion) {
    bench_verilog_consistency::<Blake3, Bls12_381>(c);
}

criterion_group! {
    name = verilog_consistency_group;
    config = Criterion::default().sample_size(10);
    targets = bench_verilog_consistency_bls12_381
}
criterion_main!(verilog_consistency_group);
