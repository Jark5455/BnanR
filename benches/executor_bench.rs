use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::Arc;
use std::time::{Duration, Instant};

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};

use BnanR::foundation::executor::{default_threads, ChannelQueue, Executor, Priority, Queue, StealingQueue};

fn work(us: u64) {
    let end = Instant::now() + Duration::from_micros(us);
    let mut x = 0u64;
    while Instant::now() < end {
        for _ in 0..16 {
            x = black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
        }
    }
    black_box(x);
}

trait Pool: Sync {
    fn fan_out(&self, jobs: usize, us: u64);
    fn spawn_many(&self, tasks: usize);
    fn nested(&self, tasks: usize, jobs: usize, us: u64);
}

impl<Q: Queue> Pool for Arc<Executor<Q>> {
    fn fan_out(&self, jobs: usize, us: u64) {
        self.scope(Priority::Frame, |s| {
            for _ in 0..jobs {
                s.spawn(move || work(us));
            }
        });
    }

    fn spawn_many(&self, tasks: usize) {
        let handles: Vec<_> = (0..tasks).map(|i| self.spawn(Priority::Background, async move { black_box(i) })).collect();
        for task in handles {
            self.block_on(task);
        }
    }

    fn nested(&self, tasks: usize, jobs: usize, us: u64) {
        let handles: Vec<_> = (0..tasks)
            .map(|_| {
                let inner = self.clone();
                self.spawn(Priority::Background, async move {
                    inner.scope(Priority::Background, |s| {
                        for _ in 0..jobs {
                            s.spawn(move || work(us));
                        }
                    });
                })
            })
            .collect();
        for task in handles {
            self.block_on(task);
        }
    }
}

struct Rayon(rayon::ThreadPool);

impl Pool for Rayon {
    fn fan_out(&self, jobs: usize, us: u64) {
        self.0.scope(|s| {
            for _ in 0..jobs {
                s.spawn(move |_| work(us));
            }
        });
    }

    fn spawn_many(&self, tasks: usize) {
        self.0.scope(|s| {
            for i in 0..tasks {
                s.spawn(move |_| {
                    black_box(i);
                });
            }
        });
    }

    fn nested(&self, tasks: usize, jobs: usize, us: u64) {
        self.0.scope(|s| {
            for _ in 0..tasks {
                s.spawn(move |_| {
                    rayon::scope(|inner| {
                        for _ in 0..jobs {
                            inner.spawn(move |_| work(us));
                        }
                    });
                });
            }
        });
    }
}

fn pools() -> Vec<(&'static str, Box<dyn Pool>)> {
    let n = default_threads();
    vec![
        ("Channel", Box::new(Executor::<ChannelQueue>::with_threads(n))),
        ("Stealing", Box::new(Executor::<StealingQueue>::with_threads(n))),
        ("Rayon", Box::new(Rayon(rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap()))),
    ]
}

fn bench_throughput(c: &mut Criterion) {
    let pools = pools();
    let cases: [(&str, Box<dyn Fn(&dyn Pool)>); 5] = [
        ("spawn 1000 empty tasks", Box::new(|p| p.spawn_many(1000))),
        ("scope 4096 x 1us", Box::new(|p| p.fan_out(4096, 1))),
        ("scope 1024 x 10us", Box::new(|p| p.fan_out(1024, 10))),
        ("scope 256 x 100us", Box::new(|p| p.fan_out(256, 100))),
        ("64 tasks x scope 64 x 5us", Box::new(|p| p.nested(64, 64, 5))),
    ];
    for (name, case) in &cases {
        let mut group = c.benchmark_group(*name);
        for (pool_name, pool) in &pools {
            group.bench_function(BenchmarkId::from_parameter(pool_name), |b| b.iter(|| case(pool.as_ref())));
        }
        group.finish();
    }
}

fn frame_latency<Q: Queue>(executor: &Arc<Executor<Q>>, iters: u64) -> Duration {
    let stop = Arc::new(AtomicBool::new(false));
    let inflight = Arc::new(AtomicUsize::new(0));
    let feeder = {
        let (executor, stop, inflight) = (executor.clone(), stop.clone(), inflight.clone());
        std::thread::spawn(move || {
            let depth = executor.threads() * 4;
            while !stop.load(Relaxed) {
                if inflight.load(Relaxed) < depth {
                    inflight.fetch_add(1, Relaxed);
                    let inflight = inflight.clone();
                    executor.spawn(Priority::Background, async move {
                        work(100);
                        inflight.fetch_sub(1, Relaxed);
                    }).detach();
                } else {
                    std::thread::yield_now();
                }
            }
        })
    };
    std::thread::sleep(Duration::from_millis(20));
    let mut total = Duration::ZERO;
    for _ in 0..iters {
        let start = Instant::now();
        executor.scope(Priority::Frame, |s| {
            for _ in 0..32 {
                s.spawn(|| work(10));
            }
        });
        total += start.elapsed();
    }
    stop.store(true, Relaxed);
    feeder.join().unwrap();
    while inflight.load(Relaxed) != 0 {
        std::thread::yield_now();
    }
    total
}

fn rayon_frame_latency(pool: &rayon::ThreadPool, iters: u64) -> Duration {
    let stop = AtomicBool::new(false);
    let inflight = Arc::new(AtomicUsize::new(0));
    let depth = pool.current_num_threads() * 4;
    let mut total = Duration::ZERO;
    std::thread::scope(|t| {
        t.spawn(|| {
            while !stop.load(Relaxed) {
                if inflight.load(Relaxed) < depth {
                    inflight.fetch_add(1, Relaxed);
                    let inflight = inflight.clone();
                    pool.spawn(move || {
                        work(100);
                        inflight.fetch_sub(1, Relaxed);
                    });
                } else {
                    std::thread::yield_now();
                }
            }
        });
        std::thread::sleep(Duration::from_millis(20));
        for _ in 0..iters {
            let start = Instant::now();
            pool.scope(|s| {
                for _ in 0..32 {
                    s.spawn(|_| work(10));
                }
            });
            total += start.elapsed();
        }
        stop.store(true, Relaxed);
    });
    while inflight.load(Relaxed) != 0 {
        std::thread::yield_now();
    }
    total
}

fn bench_frame_latency(c: &mut Criterion) {
    let n = default_threads();
    let channel = Executor::<ChannelQueue>::with_threads(n);
    let stealing = Executor::<StealingQueue>::with_threads(n);
    let rayon = rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
    let mut group = c.benchmark_group("frame scope 32 x 10us under background load");
    group.bench_function("Channel", |b| b.iter_custom(|iters| frame_latency(&channel, iters)));
    group.bench_function("Stealing", |b| b.iter_custom(|iters| frame_latency(&stealing, iters)));
    group.bench_function("Rayon (no priority)", |b| b.iter_custom(|iters| rayon_frame_latency(&rayon, iters)));
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(30).warm_up_time(Duration::from_millis(500)).measurement_time(Duration::from_secs(3));
    targets = bench_throughput, bench_frame_latency
}
criterion_main!(benches);
