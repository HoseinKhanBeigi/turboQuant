use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use turboquant::backend::{dot, ExecutionBackend};
use turboquant::batch::{batch_attention_scores_mse_with_backend, batch_quantize_mse_with_backend};
use turboquant::utils::normalize;
use turboquant::TurboQuantMSE;

fn dot_product(c: &mut Criterion) {
    let mut group = c.benchmark_group("dot_product");

    for len in [128usize, 512, 2048] {
        let lhs: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.03125).sin()).collect();
        let rhs: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.015625).cos()).collect();

        for backend in [ExecutionBackend::Scalar, ExecutionBackend::Simd] {
            group.bench_with_input(BenchmarkId::new(backend.name(), len), &len, |bencher, _| {
                bencher.iter(|| {
                    black_box(dot(backend, black_box(&lhs), black_box(&rhs)));
                });
            });
        }
    }

    group.finish();
}

fn quantize_batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantize_batch_mse");

    for (dim, count) in [(128usize, 128usize), (256usize, 64usize)] {
        let quantizer = TurboQuantMSE::new(dim, 4, 42).unwrap();
        let vectors: Vec<Vec<f64>> = (0..count)
            .map(|row| {
                let raw: Vec<f64> = (0..dim)
                    .map(|col| ((row * dim + col) as f64 * 0.03125).sin())
                    .collect();
                normalize(&raw).unwrap()
            })
            .collect();

        for backend in [ExecutionBackend::Scalar, ExecutionBackend::Simd] {
            group.bench_with_input(
                BenchmarkId::new(backend.name(), format!("{dim}x{count}")),
                &count,
                |bencher, _| {
                    bencher.iter(|| {
                        black_box(
                            batch_quantize_mse_with_backend(
                                backend,
                                black_box(&quantizer),
                                black_box(&vectors),
                            )
                            .unwrap(),
                        );
                    });
                },
            );
        }
    }

    group.finish();
}

fn attention_scores(c: &mut Criterion) {
    let mut group = c.benchmark_group("attention_scores_mse");

    for (dim, count) in [(128usize, 256usize), (256usize, 128usize)] {
        let quantizer = TurboQuantMSE::new(dim, 4, 7).unwrap();
        let vectors: Vec<Vec<f64>> = (0..count)
            .map(|row| {
                let raw: Vec<f64> = (0..dim)
                    .map(|col| ((row * dim + col) as f64 * 0.0175).cos())
                    .collect();
                normalize(&raw).unwrap()
            })
            .collect();
        let query = normalize(
            &(0..dim)
                .map(|index| ((index as f64) * 0.042).sin())
                .collect::<Vec<_>>(),
        )
        .unwrap();

        for backend in [ExecutionBackend::Scalar, ExecutionBackend::Simd] {
            let batch = batch_quantize_mse_with_backend(backend, &quantizer, &vectors).unwrap();
            group.bench_with_input(
                BenchmarkId::new(backend.name(), format!("{dim}x{count}")),
                &count,
                |bencher, _| {
                    bencher.iter(|| {
                        black_box(
                            batch_attention_scores_mse_with_backend(
                                backend,
                                black_box(&quantizer),
                                black_box(&batch),
                                black_box(&query),
                            )
                            .unwrap(),
                        );
                    });
                },
            );
        }
    }

    group.finish();
}

criterion_group!(benches, dot_product, quantize_batch, attention_scores);
criterion_main!(benches);
