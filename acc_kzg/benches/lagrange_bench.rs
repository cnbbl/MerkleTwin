use criterion::{criterion_group, criterion_main, Criterion};

use acc_kzg::kzg::{compute_lagrange_basis, parallel_compute_lagrange_basis};
use ark_bls12_381::{Bls12_381, Fr};
use ark_std::convert::From; // 关键修改处

// Lagrange/parallel       time:   [4.3173 ms 4.4383 ms 4.6711 ms]
// Lagrange/sequential     time:   [85.198 ms 85.670 ms 86.100 ms]

fn lagrange_benchmarks(c: &mut Criterion) {
    // 使用From trait的into()方法
    let points: Vec<Fr> = (0..10).map(|i| (i as u64).into()).collect();

    let mut group = c.benchmark_group("Lagrange");
    group.sample_size(10);

    group.bench_function("parallel", |b: &mut criterion::Bencher<'_>| {
        b.iter(|| parallel_compute_lagrange_basis::<Bls12_381>(&points))
    });

    group.bench_function("sequential", |b| {
        b.iter(|| compute_lagrange_basis::<Bls12_381>(&points))
    });

    group.finish();
}

criterion_group!(benches, lagrange_benchmarks);
criterion_main!(benches);
