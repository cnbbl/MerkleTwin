use criterion::{
    black_box, criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, SamplingMode,
    Throughput,
};
use std::time::Duration;

use ark_bls12_381::Bls12_381;
use std::hash::Hash;

use acc_kzg::kzg::{
    compute_sca_inverse, interpolate_L, parallel_compute_lagrange_basis,
    parallel_compute_sca_inverse, parallel_interpolate_poly, parallel_interpolate_u,
};
use acc_kzg::{self, get_domain_size, new_vector};
use ark_ec::pairing::Pairing;
use ark_ff::Zero;
use ark_poly::{EvaluationDomain, GeneralEvaluationDomain};
use std::fmt::Debug;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use tempfile::TempDir;
use verilog::{
    forest::{ForestAppendProof, ForestDigest, ForestIndex, ForestIndexProof, MTForest},
    precompute_node::{NodePayloadVc, VcSMT, VectorLeafNode},
    store::{
        create_db, load_precompute_row, precompute_store_and_load_roundtrip, save_precompute_rows,
    },
    traits::{PrefixLeafAccess, VectorCommitmentForVerilog, Verilog},
    vector::{remap_vector_index_to_root_of_unity_index, VcKzg},
    verilog::{build_vector_tree, VerilogPlain},
    verilog_node::HashVectorTreeNode,
};
static SAVE_ONCE: AtomicBool = AtomicBool::new(true);

fn bench_precompute_store(c: &mut Criterion) {
    const HEIGHT: usize = 9; // 2^26
    const POSITIONS: u64 = 1u64 << HEIGHT; // 67,108,864

    let mut group = c.benchmark_group("Precompute_store");

    group.bench_function(
        BenchmarkId::new("StoreAndLoad", format!("2^{HEIGHT}")),
        |b| {
            b.iter_batched(
                || {
                    let dir = TempDir::new().expect("tempdir");
                    let db_path: PathBuf = dir.path().join("Verilog.db");
                    (dir, db_path)
                },
                |(_dir, db_path)| {
                    precompute_store_and_load_roundtrip::<Bls12_381, _>(&db_path, HEIGHT);
                    if SAVE_ONCE.swap(false, Ordering::SeqCst) {
                        let _ = std::fs::copy(&db_path, "Verilog.db");
                        eprintln!("Saved DB to Verilog.db");
                    }
                },
                BatchSize::LargeInput,
            );
        },
    );

    group.finish();
}

criterion_group! {
    name = precompute_store;
    config = Criterion::default()
        .sample_size(10)
        .warm_up_time(Duration::from_secs(10))
        .measurement_time(Duration::from_secs(300));
    targets = bench_precompute_store
}

criterion_main!(precompute_store);
