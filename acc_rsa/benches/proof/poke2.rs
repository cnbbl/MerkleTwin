/// See https://bheisler.github.io/criterion.rs/book/getting_started.html to add more benchmarks.
#[macro_use]
extern crate criterion;

use acc_rsa::group::Rsa2048;
use acc_rsa::group::{ElemFrom, UnknownOrderGroup};
use acc_rsa::hash::blake3;
use acc_rsa::proof::Poke2;
use acc_rsa::util::int;
use criterion::Criterion;

fn bench_poke2_rsa() {
    let base = Rsa2048::unknown_order_elem();
    let exp = int(20);
    let result = Rsa2048::elem(1_048_576);
    let proof = Poke2::<blake3::Blake3, Rsa2048>::prove(&base, &exp, &result);
    Poke2::verify(&base, &result, &proof);
}

fn criterion_benchmark(c: &mut Criterion) {
    c.bench_function("poke2_rsa", |b| b.iter(bench_poke2_rsa));
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
