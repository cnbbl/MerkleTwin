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
    const height: usize = 17; // 9,10,11,12,13   2^7 = 128, 2^8 = 256, 2^9 = 512

    let srs_n = (1 << (height + 1)) + 2;
    let mut group = c.benchmark_group(format!("Verilog_append_{height}"));
    let (pk, pp) = VerilogPlain::<D, VcKzg<G>>::set_up(srs_n);
    // --- 仅构建一次预计算向量树，后续复用（按 max_height 构建，低高度也能用） ---
    group.bench_function(
        BenchmarkId::new("Build_Vector_Tree", format!("tree_height={height}")),
        |b| {
            b.iter(|| {
                // 这里单独测构建耗时（真正构建一次）
                let _once = build_vector_tree::<D, G>(height);
                black_box(());
            })
        },
    );
    // 实际复用的“主”树
    let master_vcsmt = build_vector_tree::<D, G>(height);
    let pre_n = 1usize << height;
    // ---------- 1) append_process ----------
    group.throughput(Throughput::Elements(pre_n as u64));
    group.bench_function(
        BenchmarkId::new(
            "Append_Process",
            format!("height={height},pre_n={pre_n},log={height}"),
        ),
        |b| {
            b.iter_batched(
                || {
                    let verilog = VerilogPlain::<D, VcKzg<G>>::new(&pk, pre_n);
                    let vcsmt = master_vcsmt.clone();
                    (verilog, vcsmt)
                },
                |(mut verilog, mut vcsmt)| {
                    verilog.append_process(&mut vcsmt, &pk, height, pre_n, 1);
                    black_box(verilog);
                },
                BatchSize::LargeInput,
            );
        },
    );

    group.throughput(Throughput::Elements(1));
    group.bench_function(
        BenchmarkId::new(
            "Append_One",
            format!("height={height},log={height},pre_n={pre_n}"),
        ),
        |b| {
            b.iter_batched(
                || {
                    // 先跑 append_process 得到 pre-state
                    let mut verilog = VerilogPlain::<D, VcKzg<G>>::new(&pk, pre_n);
                    let mut vcsmt = master_vcsmt.clone();
                    verilog.append_process(&mut vcsmt, &pk, height, pre_n - 1, 1);
                    verilog
                },
                |mut verilog| {
                    let result = verilog.append(&pk, height);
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
            format!("height={height},log={height},pre_n={pre_n}"),
        ),
        |b| {
            b.iter_batched(
                || {
                    // 先跑 append_process 得到 pre-state
                    let mut verilog = VerilogPlain::<D, VcKzg<G>>::new(&pk, pre_n);
                    let mut vcsmt = master_vcsmt.clone();
                    verilog.append_process(&mut vcsmt, &pk, height, pre_n - 100, 1);
                    verilog
                },
                |mut verilog| {
                    // 这里可以循环100次，看看添加最后100个的结果。
                    for _ in 0..100 {
                        let result = verilog.append(&pk, height);
                        black_box(result);
                    }
                },
                BatchSize::LargeInput,
            );
        },
    );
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
