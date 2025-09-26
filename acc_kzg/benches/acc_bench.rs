#[macro_use]
extern crate criterion;

use criterion::{BenchmarkId, Criterion};

use acc_kzg::{
    merge, new, prove_disjointness, prove_membership, setup, verify_membership, MonitorKey,
    ProverKey,
};
use ark_std::test_rng;

use rand::{thread_rng, Rng};

fn bench_acc(c: &mut Criterion) {
    let rng = &mut test_rng();
    let mut rng_rand = thread_rng();

    let mut group = c.benchmark_group("acc");

    let (pk, mk): (
        ProverKey<ark_bls12_381::Bls12_381>,
        MonitorKey<ark_bls12_381::Bls12_381>,
    ) = setup(100, rng);

    for size in [10] {
        let size1 = size;
        let size2 = size * 31;
        let points = (1..size1 + 1)
            .map(|x| ark_bls12_381::Fr::from(x as u64))
            .collect::<Vec<_>>();
        let points_2 = (size1 + 1..size1 + size2 + 1)
            .map(|x| ark_bls12_381::Fr::from(x as u64))
            .collect::<Vec<_>>();

        group.sample_size(10).bench_with_input(
            BenchmarkId::new("build_tree", size1),
            &size1,
            |b, _| b.iter(|| new(&points, &pk)),
        );

        let (a1, p1) = new(&points, &pk);
        let (a2, p2) = new(&points_2, &pk);

        group.sample_size(10).bench_with_input(
            BenchmarkId::new("prove_membership", size2),
            &size2,
            |b, _| {
                b.iter(|| prove_membership(&a2, &pk, &p2, &points_2[rng_rand.gen_range(0..size2)]))
            },
        );
        let membership_proof =
            prove_membership(&a2, &pk, &p2, &points_2[rng_rand.gen_range(0..size2)]);

        group.sample_size(10).bench_with_input(
            BenchmarkId::new("verify_membership", size2),
            &size2,
            |b, _| {
                b.iter(|| {
                    verify_membership(
                        &a2,
                        &mk,
                        &membership_proof,
                        &points_2[rng_rand.gen_range(0..size2)],
                    )
                })
            },
        );

        group.sample_size(10).bench_with_input(
            BenchmarkId::new("merge_tree", size2),
            &size2,
            |b, _| b.iter(|| merge(&a1, &a2, &p1, &p2, &pk)),
        );

        group.sample_size(10).bench_with_input(
            BenchmarkId::new("disjointness", size2),
            &size2,
            |b, _| b.iter(|| prove_disjointness(&a1, &a2, &p1, &p2, &pk)),
        );
    }
}

criterion_group! {
    name=acc_benchmarks;
    config=Criterion::default();
    targets=bench_acc,
}

criterion_main! {acc_benchmarks}
