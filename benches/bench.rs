#![feature(portable_simd)]

use std::hint::black_box;
use std::simd::prelude::*;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};

use jester::balatro::{hash_step, state_step};
use jester::luajit_rng::LuaJitRng;

fn bench_balatro(c: &mut Criterion) {
    let mut group = c.benchmark_group("balatro");
    group.throughput(Throughput::Elements(16));

    group.bench_function("state_step", |b| {
        b.iter(|| state_step::<16>(black_box(Simd::splat(1.0))))
    });

    group.bench_function("hash_step", |b| {
        b.iter(|| {
            hash_step::<16>(
                black_box(Simd::splat(1.0)),
                black_box(Simd::splat(1.0)),
                black_box(Simd::splat(1.0)),
            )
        })
    });

    group.finish();
}

fn bench_luajit_rng(c: &mut Criterion) {
    let mut group = c.benchmark_group("LuaJitRng");
    group.throughput(Throughput::Elements(16));

    group.bench_function("new", |b| {
        b.iter(|| LuaJitRng::<16>::new(black_box(Simd::splat(1.0))))
    });

    group.bench_function("random", |b| {
        let mut rng = LuaJitRng::<16>::new(Simd::splat(1.0));
        b.iter(|| rng.random())
    });

    group.finish()
}

criterion_group!(benches, bench_balatro, bench_luajit_rng);
criterion_main!(benches);
