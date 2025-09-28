use acc_rsa::hash::blake3::Blake3;
use acc_rsa::hash::GeneralHasher;
use ark_bls12_381::Bls12_381;
use ark_ec::pairing::Pairing;
use criterion::{
    black_box, criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput,
};
use smtree::{
    traits::{InclusionProvable, Mergeable, Paddable, ProofExtractable, Rand, Serializable},
    utils::{bytes_to_usize, print_output, usize_to_bytes},
};

use acc_kzg::{self, get_domain_size, new_vector};
use ark_std::rand::Rng;
use std::{fmt::Debug, hash::Hash};

use ark_ff::{PrimeField, Zero};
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
    // --- 仅构建一次预计算向量树，后续复用（按 max_height 构建，低高度也能用） ---
    group.bench_function(
        BenchmarkId::new("Build_Vector_Tree", format!("tree_height={max_height}")),
        |b| {
            b.iter(|| {
                // 这里单独测构建耗时（真正构建一次）
                let _once = build_vector_tree::<D, G>(max_height);
                black_box(());
            })
        },
    );
    // 实际复用的“主”树
    let master_vcsmt = build_vector_tree::<D, G>(max_height);
    for &HEIGHT in HEIGHTS {
        let full_key_count = 1usize << HEIGHT;
        let pre_n = 100; //
        let pre_per_key = 10;
        // ---------- 1) append_process ----------
        group.throughput(Throughput::Elements((pre_n * pre_per_key) as u64));
        group.bench_function(
            BenchmarkId::new(
                "Append_Process",
                format!("height={HEIGHT},pre_n={pre_n},pre_per_key={pre_per_key},log={HEIGHT}"),
            ),
            |b| {
                b.iter_batched(
                    || {
                        let verilog = VerilogPlain::<D, VcKzg<G>>::new(&pk, (pre_n * pre_per_key));
                        let vcsmt = master_vcsmt.clone();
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

        // ---------- 2) append_process (满树) ----------
        group.throughput(Throughput::Elements(full_key_count as u64));
        group.bench_function(
            BenchmarkId::new(
                "Append_Process_FullTree",
                format!("height={HEIGHT},key_count={full_key_count},repeat=1"),
            ),
            |b| {
                b.iter_batched(
                    || {
                        let verilog = VerilogPlain::<D, VcKzg<G>>::new(&pk, full_key_count);
                        let vcsmt = master_vcsmt.clone();
                        (verilog, vcsmt)
                    },
                    |(mut verilog, mut vcsmt)| {
                        verilog.append_process(&mut vcsmt, &pk, HEIGHT, full_key_count, 1);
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
                        let mut vcsmt = master_vcsmt.clone();
                        verilog.append_process(&mut vcsmt, &pk, HEIGHT, full_key_count - 1, 1);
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
                        let mut vcsmt = master_vcsmt.clone();
                        verilog.append_process(&mut vcsmt, &pk, HEIGHT, full_key_count - 100, 1);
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

        // ---------- append 验证 这里可能需要单独去测,按照AAD测试----------
        let mut verilog_rt = VerilogPlain::<D, VcKzg<G>>::new(&pk, pre_n);
        let mut vcsmt_rt = master_vcsmt.clone();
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

// lookup proof size benchmark
fn bench_lookup_totals<D, G>(c: &mut Criterion)
where
    D: Default + Clone + Debug + GeneralHasher + 'static,
    G: Pairing + Debug + Hash + 'static,
{
    let totals = [1_000usize, 10_000usize, 100_000usize, 1000_000usize];

    const VEC_HEIGHT: usize = 9; // DB 预计算用的高度
    let srs_n = (1 << (VEC_HEIGHT + 1)) + 2; // 与 DB 匹配的 SRS 长度（例如 1026）

    // 生成与 DB 匹配的 KZG 公共参数
    let (pk, pp) = VerilogPlain::<D, VcKzg<G>>::set_up(srs_n);

    // 仅构建一次向量树，后续 clone 复用；高度必须与 DB 匹配
    let master_vcsmt = build_vector_tree::<D, G>(VEC_HEIGHT);

    let mut group = c.benchmark_group("LookupProof_Size_By_Nodes");
    for &total in &totals {
        let (key_count, repeat_per_key) = params_from_total(total);
        assert_eq!(key_count * repeat_per_key, total);
        let prefix_height = ceil_log2(key_count).max(1);
        // 保护性断言：容量必须足够
        assert!(
            key_count <= (1usize << prefix_height),
            "key_count({}) 超过 prefix capacity(2^{})",
            key_count,
            prefix_height
        );
        group.throughput(Throughput::Elements(1));
        group.bench_function(
            BenchmarkId::new(
                "Lookup_Proof_Generation",
                format!(
                    "N={total},keys={key_count},repeat={repeat_per_key},prefix_h={prefix_height},vec_h={VEC_HEIGHT}"
                ),
            ),
            |b| {
                b.iter_batched(
                    || {
                        // 构建 verilog 状态
                        let mut v = VerilogPlain::<D, VcKzg<G>>::new(&pk, key_count);
                        let mut t = master_vcsmt.clone();
                        v.append_process(&mut t, &pk, prefix_height, key_count, repeat_per_key);
                        v
                    },
                    |v_done| {
                        // 选一个存在的 key（中位数）
                        let key = (key_count / 2).min(key_count - 1);
                        let (_leaves, proof) = v_done
                            .prove_index(&pk, key)
                            .expect("prove_index failed");

                        let bytes = proof.serialize().len();
                        println!(
                            "[Report] N={total}: LookupProof size = {} bytes  (key_count={}, repeat_per_key={}, prefix_h={}, vec_h={})",
                            bytes, key_count, repeat_per_key, prefix_height, VEC_HEIGHT
                        );
                        black_box(bytes);
                    },
                    BatchSize::LargeInput,
                );
            },
        );

        // —— Proof 验证：准备好固定对象，只循环验证
        let mut v_fixed = VerilogPlain::<D, VcKzg<G>>::new(&pk, key_count);
        let mut t_fixed = master_vcsmt.clone();
        v_fixed.append_process(&mut t_fixed, &pk, prefix_height, key_count, repeat_per_key);
        let digest_fixed = v_fixed.get_digest();
        let key = (key_count / 2).min(key_count - 1);
        let (leaves_fixed, proof_fixed) = v_fixed
            .prove_index(&pk, key)
            .expect("prove_index (for verify) failed");
        group.bench_function(
            BenchmarkId::new(
                "Lookup_Proof_Verification",
                format!(
                    "N={total},keys={key_count},repeat={repeat_per_key},prefix_h={prefix_height},vec_h={VEC_HEIGHT}"
                ),
            ),
            |b| {
                b.iter(|| {
                    let ok = VerilogPlain::<D, VcKzg<G>>::verify_index(
                        &pp,
                        &digest_fixed,
                        key,
                        &leaves_fixed,
                        &proof_fixed,
                    );
                    assert!(ok, "verify_index failed");
                    black_box(ok);
                })
            },
        );
    }
    group.finish();
}

fn bench_verilog_append_bls12_381(c: &mut Criterion) {
    bench_verilog_append::<Blake3, Bls12_381>(c);
    bench_lookup_totals::<Blake3, Bls12_381>(c);
}

criterion_group! {
    name = verilog_append_group;
    config = Criterion::default().sample_size(10);
    targets = bench_verilog_append_bls12_381
}
criterion_main!(verilog_append_group);
