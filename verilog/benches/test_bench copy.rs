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

fn bench_verilog_append<D, G>(c: &mut Criterion)
where
    D: Default + Clone + Debug + GeneralHasher + 'static,
    G: Pairing + Debug + Hash + 'static,
{
    const HEIGHTS: &[usize] = &[7, 8, 9]; // 2^7 = 128, 2^8 = 256, 2^9 = 512
    let max_height = HEIGHTS.iter().copied().fold(0usize, usize::max);
    let srs_n = (1 << (max_height + 1)) + 2;
    let mut group = c.benchmark_group("Verilog_Test");
    let (pk, pp) = VerilogPlain::<D, VcKzg<G>>::set_up(srs_n);
    for &HEIGHT in HEIGHTS {
        let pre_n = 100; //
        let pre_per_key = 10;
        // ---------- 1) append_process ----------
        group.throughput(Throughput::Elements(pre_n as u64));
        group.bench_function(
            BenchmarkId::new(
                "Append_Process",
                format!("height={HEIGHT},pre_n={pre_n},pre_per_key={pre_per_key},log={HEIGHT}"),
            ),
            |b| {
                b.iter_batched(
                    || {
                        let verilog = VerilogPlain::<D, VcKzg<G>>::new(&pk, pre_n);
                        let vcsmt = build_vector_tree::<D, G>(max_height);
                        (verilog, vcsmt)
                    },
                    |(mut verilog, mut vcsmt)| {
                        verilog.append_process(&mut vcsmt, &pk, HEIGHT, pre_n, pre_per_key);
                        black_box(verilog);
                    },
                    BatchSize::LargeInput,
                );
            },
        );

        // ---------- 2) append（生成 append_proof） ----------
        group.throughput(Throughput::Elements(1));
        group.bench_function(
            BenchmarkId::new(
                "Append_One",
                format!("height={HEIGHT},log={HEIGHT},pre_n={pre_n},pre_per_key={pre_per_key}"),
            ),
            |b| {
                b.iter_batched(
                    || {
                        // 先跑 append_process 得到 pre-state
                        let mut verilog = VerilogPlain::<D, VcKzg<G>>::new(&pk, pre_n);
                        let mut vcsmt = build_vector_tree::<D, G>(max_height);
                        verilog.append_process(&mut vcsmt, &pk, HEIGHT, pre_n, pre_per_key);
                        verilog
                    },
                    |mut verilog| {
                        let result = verilog.append(&pk, HEIGHT);
                        black_box(result);
                    },
                    BatchSize::LargeInput,
                );
            },
        );

        group.throughput(Throughput::Elements(100));
        group.bench_function(
            BenchmarkId::new(
                "Append_100",
                format!("height={HEIGHT},log={HEIGHT},pre_n={pre_n},pre_per_key={pre_per_key}"),
            ),
            |b| {
                b.iter_batched(
                    || {
                        // 先跑 append_process 得到 pre-state
                        let mut verilog = VerilogPlain::<D, VcKzg<G>>::new(&pk, pre_n);
                        let mut vcsmt = build_vector_tree::<D, G>(max_height);
                        verilog.append_process(&mut vcsmt, &pk, HEIGHT, pre_n, pre_per_key);
                        verilog
                    },
                    |mut verilog| {
                        // 这里可以循环100次，看看添加最后100个的结果。
                        for _ in 0..100 {
                            let result = verilog.append(&pk, HEIGHT);
                            black_box(result);
                        }
                    },
                    BatchSize::LargeInput,
                );
            },
        );

        let mut verilog_rt = VerilogPlain::<D, VcKzg<G>>::new(&pk, pre_n);
        let mut vcsmt_rt = build_vector_tree::<D, G>(max_height);
        verilog_rt.append_process(&mut vcsmt_rt, &pk, HEIGHT, pre_n, pre_per_key);
        let pre_digest = verilog_rt.get_digest();
        let (idx, append_proof, node) = verilog_rt.append(&pk, HEIGHT);
        let post_digest = verilog_rt.get_digest();

        group.throughput(Throughput::Elements(1));
        group.bench_function(
            BenchmarkId::new("Append_Verification", format!("height={HEIGHT}")),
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

        // ---------- 4) prove_index（index=42） ----------
        let index = 42usize;
        group.throughput(Throughput::Elements(1));
        group.bench_function(
            BenchmarkId::new(
                "Index_Generation",
                format!("height={HEIGHT},pre_n={pre_n},pre_per_key={pre_per_key},index={index}"),
            ),
            |b| {
                b.iter_batched(
                    || {
                        // 每次都给一个“已 append 完成”的 verilog 状态
                        let mut v = VerilogPlain::<D, VcKzg<G>>::new(&pk, pre_n);
                        let mut t = build_vector_tree::<D, G>(max_height);
                        v.append_process(&mut t, &pk, HEIGHT, pre_n, pre_per_key);
                        let _ = v.append(&pk, HEIGHT);
                        v
                    },
                    |verilog_done| {
                        let _proof = verilog_done
                            .prove_index(&pk, index)
                            .expect("prove_index failed");
                        black_box(());
                    },
                    BatchSize::LargeInput,
                );
            },
        );
        let (lookup_leaves, lookup_proof) = verilog_rt
            .prove_index(&pk, index)
            .expect("prove_index(real-run) failed");
        group.throughput(Throughput::Elements(1));
        group.bench_function(
            BenchmarkId::new(
                "Index_Verification",
                format!("height={HEIGHT},pre_n={pre_n},pre_per_key={pre_per_key},index={index}"),
            ),
            |b| {
                b.iter(|| {
                    let ok = VerilogPlain::<D, VcKzg<G>>::verify_index(
                        &pp,
                        &post_digest,
                        index,
                        &lookup_leaves,
                        &lookup_proof,
                    );
                    assert!(ok, "verify_index failed");
                    black_box(ok);
                })
            },
        );
        println!(
            "Append_proof_size = {} bytes; Digest_size = {} bytes; idx = {:?}",
            append_proof.serialize().len(),
            post_digest.serialize().len(),
            idx
        );
        println!(
            "Lookup_proof_size = {} bytes; Digest_size = {} bytes; idx = {:?}",
            lookup_proof.serialize().len(),
            post_digest.serialize().len(),
            idx
        );
    }
    group.finish();
}

fn bench_verilog_append_bls12_381(c: &mut Criterion) {
    bench_verilog_append::<Blake3, Bls12_381>(c);
}

criterion_group! {
    name = verilog_append_group;
    config = Criterion::default().sample_size(10);
    targets = bench_verilog_append_bls12_381
}
criterion_main!(verilog_append_group);
