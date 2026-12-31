use criterion::{criterion_group, criterion_main, Criterion};

use BnanR::foundation::math::{Mat3, Mat4, Vec3, Vec4};
use BnanR::foundation::rand::{render_random};

fn bench_dot(c: &mut Criterion) {
    let mut group = c.benchmark_group("Vector Dot");

    let vec3a = [render_random::<Vec3>(); 100];
    let vec3b = [render_random::<Vec3>(); 100];

    let vec4a = [render_random::<Vec4>(); 100];
    let vec4b = [render_random::<Vec4>(); 100];

    group.bench_function("Vec3 Dot", |b| {
        b.iter(|| {

            for (a, b) in vec3a.iter().zip(vec3b.iter()) {
                std::hint::black_box(std::hint::black_box(a).dot(std::hint::black_box(*b)));
            }
        });
    });

    group.bench_function("Vec4 Dot", |b| {
        b.iter(|| {

            for (a, b) in vec4a.iter().zip(vec4b.iter()) {
                std::hint::black_box(std::hint::black_box(a).dot(std::hint::black_box(*b)));
            }
        })
    });

    group.finish();
}

fn bench_normalize(c: &mut Criterion) {
    let mut group = c.benchmark_group("Vector Normalize");

    let vec3 = [render_random::<Vec3>(); 100];
    let vec4 = [render_random::<Vec4>(); 100];

    group.bench_function("Vec3 Normalize", |b| {
        b.iter(|| {

            for a in vec3 {
                std::hint::black_box(std::hint::black_box(a).normalize());
            }
        });
    });

    group.bench_function("Vec4 Normalize", |b| {
        b.iter(|| {

            for a in vec4 {
                std::hint::black_box(std::hint::black_box(a).normalize());
            }
        })
    });

    group.finish();
}

fn bench_cross(c: &mut Criterion) {
    let mut group = c.benchmark_group("Vector Cross");

    let vec3a = [render_random::<Vec3>(); 100];
    let vec3b = [render_random::<Vec3>(); 100];

    group.bench_function("Vec3 Cross", |b| {
        b.iter(|| {
            for (a, b) in vec3a.iter().zip(vec3b.iter()) {
                std::hint::black_box(std::hint::black_box(a).cross(std::hint::black_box(*b)));
            }
        })
    });

    group.finish();
}

fn bench_determinant(c: &mut Criterion) {
    let mut group = c.benchmark_group("Matrix Determinant");

    let mat3 = [render_random::<Mat3>(); 100];
    let mat4 = [render_random::<Mat4>(); 100];

    group.bench_function("Mat3 Determinant", |b| {
        b.iter(|| {
            for mat in &mat3 {
                std::hint::black_box(std::hint::black_box(mat).determinant());
            }
        });
    });

    group.bench_function("Mat4 Determinant", |b| {
        b.iter(|| {
            for mat in &mat4 {
                std::hint::black_box(std::hint::black_box(mat).determinant());
            }
        });
    });

    group.finish();
}

fn bench_transpose(c: &mut Criterion) {
    let mut group = c.benchmark_group("Matrix Transpose");

    let mat3 = [render_random::<Mat3>(); 100];
    let mat4 = [render_random::<Mat4>(); 100];

    group.bench_function("Mat3 Transpose", |b| {
        b.iter(|| {
            for mat in &mat3 {
                std::hint::black_box(std::hint::black_box(mat).transpose());
            }
        });
    });

    group.bench_function("Mat4 Transpose", |b| {
        b.iter(|| {
            for mat in &mat4 {
                std::hint::black_box(std::hint::black_box(mat).transpose());
            }
        })
    });

    group.finish();
}

fn bench_inverse(c: &mut Criterion) {
    let mut group = c.benchmark_group("Matrix Inverse");

    let mat3 = [render_random::<Mat3>(); 100];
    let mat4 = [render_random::<Mat4>(); 100];

    group.bench_function("Mat3 Inverse", |b| {
        b.iter(|| {
            for mat in &mat3 {
                std::hint::black_box(std::hint::black_box(mat).inverse());
            }
        });
    });

    group.bench_function("Mat4 Inverse", |b| {
        b.iter(|| {
            for mat in &mat4 {
                std::hint::black_box(std::hint::black_box(mat).inverse());
            }
        });
    });

    group.finish();
}

fn bench_matrix_matrix_mul(c: &mut Criterion) {
    let mut group = c.benchmark_group("Matrix Matrix Mul");

    let mat3a = [render_random::<Mat3>(); 100];
    let mat3b = [render_random::<Mat3>(); 100];
    let mat4a = [render_random::<Mat4>(); 100];
    let mat4b = [render_random::<Mat4>(); 100];

    group.bench_function("Mat3 Matrix Matrix Mul", |b| {
        b.iter(|| {
            for (a,b) in mat3a.iter().zip(mat3b.iter()) {
                std::hint::black_box(std::hint::black_box(*a) * std::hint::black_box(*b));
            }
        })
    });

    group.bench_function("Mat4 Matrix Matrix Mul", |b| {
        b.iter(|| {
            for (a,b) in mat4a.iter().zip(mat4b.iter()) {
                std::hint::black_box(std::hint::black_box(*a) * std::hint::black_box(*b));
            }
        })
    });

    group.finish();
}

fn bench_matrix_vector_mul(c: &mut Criterion) {
    let mut group = c.benchmark_group("Matrix Vector Mul");

    let mat3 = [render_random::<Mat3>(); 100];
    let mat4 = [render_random::<Mat4>(); 100];

    let vec3 = [render_random::<Vec3>(); 100];
    let vec4 = [render_random::<Vec4>(); 100];

    group.bench_function("Mat3 Matrix Vector Mul", |b| {
        b.iter(|| {
            for (a,b) in mat3.iter().zip(vec3.iter()) {
                std::hint::black_box(std::hint::black_box(*a) * std::hint::black_box(*b));
            }
        })
    });

    group.bench_function("Mat4 Matrix Vector Mul", |b| {
        b.iter(|| {
            for (a,b) in mat4.iter().zip(vec4.iter()) {
                std::hint::black_box(std::hint::black_box(*a) * std::hint::black_box(*b));
            }
        })
    });

    group.finish();
}

criterion_group!(benches, bench_dot, bench_normalize, bench_cross, bench_determinant, bench_transpose, bench_inverse, bench_matrix_matrix_mul, bench_matrix_vector_mul);
criterion_main!(benches);