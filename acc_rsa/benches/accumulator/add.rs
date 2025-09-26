/// See https://bheisler.github.io/criterion.rs/book/getting_started.html to add more benchmarks.
#[macro_use]
extern crate criterion;

use acc_rsa::group::{ClassGroup, Rsa2048, UnknownOrderGroup};
use acc_rsa::hash::hash_to_prime;
use acc_rsa::hash::{blake3, GeneralHasher};
use acc_rsa::{Accumulator, MembershipProof};
use criterion::Criterion;
use rand::Rng;
use rug::Integer;

fn bench_add<H: Default + GeneralHasher, G: UnknownOrderGroup>(elems: &[Integer]) {
    let acc = Accumulator::<H, G, Integer>::empty();
    acc.add(elems);
}

fn bench_verify<H: Default + GeneralHasher, G: UnknownOrderGroup>(
    acc: &Accumulator<H, G, Integer>,
    elems: &[Integer],
    proof: &MembershipProof<H, G, Integer>,
) {
    assert!(acc.verify_membership_batch(elems, proof));
}

#[allow(dead_code)]
fn bench_iterative_add(elems: &[Integer]) {
    let mut acc = Accumulator::<blake3::Blake3, Rsa2048, Integer>::empty();
    for elem in elems.chunks(1) {
        acc = acc.add(elem);
    }
}

fn init_acc<H: Default + GeneralHasher, G: UnknownOrderGroup>() -> (
    Accumulator<H, G, Integer>,
    MembershipProof<H, G, Integer>,
    Vec<Integer>,
) {
    let mut elems = Vec::new();
    for _ in 0..100 {
        let random_bytes = rand::thread_rng().gen::<[u8; 32]>();
        let prime = hash_to_prime(&H::default, &random_bytes);
        elems.push(prime);
    }
    let acc = Accumulator::<H, G, Integer>::empty();
    let (mut acc, mut proof) = acc.clone().add_with_proof(&elems);
    for _ in 0..100 {
        elems = vec![];
        for _ in 0..100 {
            let random_bytes = rand::thread_rng().gen::<[u8; 32]>();
            let prime = hash_to_prime(&H::default, &random_bytes);
            elems.push(prime);
        }
        let (curr_acc, curr_proof) = acc.add_with_proof(&elems);
        acc = curr_acc;
        proof = curr_proof;
    }
    (acc, proof, elems)
}

macro_rules! benchmark_add {
    ($hash_type: ty, $group_type : ty, $criterion: ident) => {
        let group_type_str = String::from(stringify!($group_type)).to_lowercase();
        let (acc, proof, elems) = init_acc::<$hash_type, $group_type>();
        let elems_1 = elems.clone();
        let elems_2 = elems.clone();
        let elems_3 = elems.clone();

        $criterion.bench_function(format!("{}_add_1", group_type_str).as_str(), move |b| {
            b.iter(|| bench_add::<$hash_type, $group_type>(&elems_1[0..1]))
        });
        $criterion.bench_function(format!("{}_add_10", group_type_str).as_str(), move |b| {
            b.iter(|| bench_add::<$hash_type, $group_type>(&elems_2[0..10]))
        });
        $criterion.bench_function(format!("{}_add_100", group_type_str).as_str(), move |b| {
            b.iter(|| bench_add::<$hash_type, $group_type>(&elems_3))
        });
        $criterion.bench_function(format!("{}_verify", group_type_str).as_str(), move |b| {
            b.iter(|| bench_verify(&acc, &elems, &proof))
        });
    };
}

fn criterion_benchmark(c: &mut Criterion) {
    benchmark_add! {blake3::Blake3, Rsa2048, c};
    benchmark_add! {blake3::Blake3, ClassGroup, c};
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
