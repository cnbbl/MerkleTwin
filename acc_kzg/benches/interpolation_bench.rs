use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};

use acc_kzg::kzg::{
    compute_lagrange_basis, compute_sca_inverse, interpolate_poly, parallel_compute_lagrange_basis,
    parallel_interpolate_poly,
};
use ark_bls12_381::{Bls12_381, Fr};
use ark_std::convert::From; // 关键修改处
use ark_std::{test_rng, UniformRand};

//运行代码： cargo bench --bench interpolation_bench --features parallel
fn interpolation_benchmarks(c: &mut Criterion) {
    let mut rng = test_rng();
    // let sizes = [100, 1_000, 5_000];
    let sizes = [100];

    let mut group = c.benchmark_group("Interpolation With Parallel Basis");
    group.sample_size(10);

    for n in sizes.iter() {
        let points: Vec<_> = (0..*n).map(|_| Fr::rand(&mut rng)).collect();
        let evals: Vec<_> = (0..*n).map(|_| Fr::rand(&mut rng)).collect();

        // 原始版本（串行basis）
        group.bench_with_input(
            BenchmarkId::new("Original", n),
            &(&points, &evals),
            |b, (pts, evals)| {
                b.iter_batched(
                    || {
                        let sca = compute_sca_inverse::<Bls12_381>(pts);
                        let lang = compute_lagrange_basis::<Bls12_381>(pts);
                        (sca, lang)
                    },
                    |(sca, lang)| interpolate_poly::<Bls12_381>(pts, evals, &sca, &lang),
                    criterion::BatchSize::LargeInput,
                )
            },
        );

        // 新版本（并行basis）
        group.bench_with_input(
            BenchmarkId::new("Parallel Basis", n),
            &(&points, &evals),
            |b, (pts, evals)| {
                b.iter_batched(
                    || {
                        let sca = compute_sca_inverse::<Bls12_381>(pts);
                        let lang = parallel_compute_lagrange_basis::<Bls12_381>(pts);
                        (sca, lang)
                    },
                    |(sca, lang)| parallel_interpolate_poly::<Bls12_381>(pts, evals, &sca, &lang),
                    criterion::BatchSize::LargeInput,
                )
            },
        );
    }
    group.finish();
}
criterion_group!(benches, interpolation_benchmarks);
criterion_main!(benches);
