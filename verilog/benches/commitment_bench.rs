use acc_kzg::kzg::{
    compute_sca_inverse, parallel_compute_lagrange_basis, parallel_interpolate_poly,
    parallel_interpolate_u,
};
use acc_kzg::{
    self, add_vc, get_domain_size, init_vector, new, new_g2, new_vector, vc_set_up, VcPublicParam,
};
use acc_rsa::hash::blake3::Blake3;
use acc_rsa::hash::{hash_to_vec, GeneralHasher};
use ark_bls12_381::{Bls12_381, Fr};
use ark_ec::pairing::Pairing;
use ark_ff::{Field, One};
use ark_poly::{
    univariate::DensePolynomial, EvaluationDomain, GeneralEvaluationDomain, Polynomial,
};
use ark_std::UniformRand;
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use verilog::traits::VectorCommitmentForVerilog;
use verilog::vector::{remapped_evals_to_roots_of_unity, VcKzg};

fn bench_commitment_with_proof(c: &mut Criterion) {
    let mut rng = ark_std::test_rng();

    // 测试不同规模的向量
    let sizes = vec![4, 16, 64, 256];

    for size in sizes {
        // 将 set_up 移至测试循环外部，避免重复计算  这里的1026设置成2^{26}
        let (pk, _pp) = VcKzg::<ark_bls12_381::Bls12_381>::set_up(1026);

        // 生成随机测试数据
        let points: Vec<_> = (0..size).map(|_| Fr::rand(&mut rng)).collect();

        c.bench_function(&format!("commit_with_proof_{}_elements", size), |b| {
            b.iter(|| {
                let (_, _) = VcKzg::<ark_bls12_381::Bls12_381>::commit_with_proof(&pk, &points);
            });
        });
    }
}

fn bench_lagrange_interpolation(c: &mut Criterion) {
    let mut rng = ark_std::test_rng();

    // 测试不同规模的插值
    let sizes = vec![4, 16, 64, 256];

    for size in sizes {
        let points: Vec<_> = (0..size).map(|_| Fr::rand(&mut rng)).collect();
        let (log_domain_size, remapped_evals) =
            remapped_evals_to_roots_of_unity::<ark_bls12_381::Bls12_381>(points.len(), &points);
        let domain = GeneralEvaluationDomain::<Fr>::new(1 << log_domain_size).unwrap();
        let roots_of_unity: Vec<_> = domain.elements().collect();
        let sca_inverse = compute_sca_inverse::<ark_bls12_381::Bls12_381>(&roots_of_unity);
        let lang = parallel_compute_lagrange_basis::<ark_bls12_381::Bls12_381>(&roots_of_unity);

        c.bench_function(&format!("lagrange_interpolation_{}_points", size), |b| {
            b.iter(|| {
                let _poly = parallel_interpolate_poly::<ark_bls12_381::Bls12_381>(
                    &roots_of_unity,
                    &remapped_evals,
                    &sca_inverse,
                    &lang,
                );
            });
        });

        // interpolation_u的基准测试
        c.bench_function(&format!("interpolation_u_{}_points", size), |b| {
            b.iter(|| {
                let _u_polys = parallel_interpolate_u::<ark_bls12_381::Bls12_381>(
                    &roots_of_unity,
                    &sca_inverse,
                    &lang,
                );
            });
        });
    }
}

fn bench_prove_and_verify_index(c: &mut Criterion) {
    let mut rng = ark_std::test_rng();
    let (pk, pp) = VcKzg::<ark_bls12_381::Bls12_381>::set_up(1026);
    let points: Vec<_> = (0..16).map(|_| Fr::rand(&mut rng)).collect();
    let (vc, _) = VcKzg::<ark_bls12_381::Bls12_381>::commit_with_proof(&pk, &points);
    let com = vc.get_digest();
    let com2 = com.clone();

    let mut group = c.benchmark_group("vc_prove_verify");

    // group.bench_function("prove_index", |b| {
    //     b.iter(|| {
    //         for i in 0..points.len() {
    //             let _ = vc.prove_index(&pk, i); //prove_index time: [160.30 ns 160.44 ns 160.61 ns] 仅对一个点进行证明？
    //         }
    //     });
    // });

    // 测试配对的时间
    let (eval, proof) = vc.prove_index(&pk, 2);
    group.bench_function("verify_index", |b| {
        b.iter(|| {
            let ok = VcKzg::<ark_bls12_381::Bls12_381>::verify_index(
                &pp,
                &com,
                black_box(2),
                &eval,
                &proof,
            );
            black_box(ok);
        });
    });
    // 测试 add_vc的时间
    group.bench_function("add_vc Time: ", |b| {
        b.iter(|| {
            let r = add_vc::<ark_bls12_381::Bls12_381>(&com, &com2);
            black_box(r);
        });
    });
    // 测试 hash_to_vec的时间
    group.bench_function("hash_to_vec Time: ", |b| {
        b.iter(|| {
            let v = hash_to_vec::<Blake3, _>(&Blake3::default, &(com.clone(), com2.clone()));
            black_box(v);
        });
    });
    group.finish();
}

criterion_group!(
    name = vector_commitment_benches;
    config = Criterion::default().sample_size(100);
    targets =bench_prove_and_verify_index
);
criterion_main!(vector_commitment_benches);
