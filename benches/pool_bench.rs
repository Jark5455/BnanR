use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Barrier, RwLock};
use std::time::{Duration, Instant};

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

use BnanR::foundation::pool::{Handle, Pool};
use BnanR::foundation::slot_allocator::SlotAllocator;

const LIVE: usize = 4096;
const THREADS: [usize; 5] = [1, 2, 4, 8, 15];

enum Tag {}

#[derive(Clone, Copy)]
struct LockedHandle {
    index: u32,
    generation: u32,
}

struct LockedPool<T> {
    alloc: SlotAllocator,
    slots: Vec<(u32, Option<T>)>,
}

impl<T> LockedPool<T> {
    fn new() -> Self {
        LockedPool { alloc: SlotAllocator::new(u32::MAX), slots: Vec::new() }
    }

    fn insert(&mut self, value: T) -> LockedHandle {
        let index = self.alloc.alloc().expect("pool exhausted");
        if index as usize == self.slots.len() {
            self.slots.push((0, None));
        }
        let slot = &mut self.slots[index as usize];
        slot.1 = Some(value);
        LockedHandle { index, generation: slot.0 }
    }

    fn get(&self, handle: LockedHandle) -> Option<&T> {
        let slot = self.slots.get(handle.index as usize)?;
        if slot.0 != handle.generation {
            return None;
        }
        slot.1.as_ref()
    }

    fn remove(&mut self, handle: LockedHandle) -> Option<T> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.0 != handle.generation {
            return None;
        }
        let value = slot.1.take()?;
        slot.0 = slot.0.wrapping_add(1);
        self.alloc.release(handle.index);
        Some(value)
    }
}

trait Container: Sync {
    type H: Copy + Send + Sync;
    fn insert(&self, value: u64) -> Self::H;
    fn read(&self, handle: Self::H) -> u64;
    fn remove(&self, handle: Self::H);
}

impl Container for Pool<Tag, u64> {
    type H = Handle<Tag>;

    fn insert(&self, value: u64) -> Self::H {
        Pool::insert(self, value)
    }

    fn read(&self, handle: Self::H) -> u64 {
        *self.get(handle).unwrap()
    }

    fn remove(&self, handle: Self::H) {
        Pool::remove(self, handle, drop);
    }
}

impl Container for RwLock<LockedPool<u64>> {
    type H = LockedHandle;

    fn insert(&self, value: u64) -> Self::H {
        self.write().unwrap().insert(value)
    }

    fn read(&self, handle: Self::H) -> u64 {
        *self.read().unwrap().get(handle).unwrap()
    }

    fn remove(&self, handle: Self::H) {
        self.write().unwrap().remove(handle);
    }
}

impl Container for sharded_slab::Slab<u64> {
    type H = usize;

    fn insert(&self, value: u64) -> Self::H {
        sharded_slab::Slab::insert(self, value).expect("slab full")
    }

    fn read(&self, handle: Self::H) -> u64 {
        *self.get(handle).unwrap()
    }

    fn remove(&self, handle: Self::H) {
        sharded_slab::Slab::remove(self, handle);
    }
}

#[derive(Clone, Copy)]
enum Mode {
    Random,
    Hot,
    Churn,
}

fn filled<C: Container>(container: &C) -> Vec<C::H> {
    (0..LIVE as u64).map(|i| container.insert(i)).collect()
}

fn read_loop<C: Container>(container: &C, handles: &[C::H], seed: usize, iters: u64, hot: bool) -> u64 {
    let mut sum = 0u64;
    let mut at = if hot { 0 } else { seed.wrapping_mul(2654435761) };
    let step = if hot { 0 } else { 40503 };
    for _ in 0..iters {
        at = at.wrapping_add(step);
        sum = sum.wrapping_add(container.read(black_box(handles[at & (LIVE - 1)])));
    }
    sum
}

fn readers<C: Container>(container: &C, handles: &[C::H], threads: usize, iters: u64, mode: Mode) -> Duration {
    let churn = matches!(mode, Mode::Churn);
    let hot = matches!(mode, Mode::Hot);
    let barrier = Barrier::new(threads + churn as usize);
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        if churn {
            s.spawn(|| {
                barrier.wait();
                while !stop.load(Relaxed) {
                    let h = container.insert(0);
                    container.remove(h);
                }
            });
        }
        let workers: Vec<_> = (0..threads)
            .map(|t| {
                let barrier = &barrier;
                s.spawn(move || {
                    barrier.wait();
                    let start = Instant::now();
                    black_box(read_loop(container, handles, t, iters, hot));
                    start.elapsed()
                })
            })
            .collect();
        let elapsed = workers.into_iter().map(|w| w.join().unwrap()).max().unwrap();
        stop.store(true, Relaxed);
        elapsed
    })
}

fn writer_with_readers<C: Container>(container: &C, handles: &[C::H], threads: usize, iters: u64) -> Duration {
    let barrier = Barrier::new(threads + 1);
    let stop = AtomicBool::new(false);
    let reads = AtomicU64::new(0);
    std::thread::scope(|s| {
        for t in 0..threads {
            let (barrier, stop, reads) = (&barrier, &stop, &reads);
            s.spawn(move || {
                barrier.wait();
                let mut n = 0u64;
                while !stop.load(Relaxed) {
                    black_box(read_loop(container, handles, t + n as usize, 64, false));
                    n += 1;
                }
                reads.fetch_add(n, Relaxed);
            });
        }
        barrier.wait();
        let start = Instant::now();
        for _ in 0..iters {
            let h = container.insert(0);
            container.remove(h);
        }
        let elapsed = start.elapsed();
        stop.store(true, Relaxed);
        elapsed
    })
}

fn bench_get(c: &mut Criterion) {
    let pool: Pool<Tag, u64> = Pool::new();
    let pool_handles = filled(&pool);
    let locked = RwLock::new(LockedPool::new());
    let locked_handles = filled(&locked);
    let slab = sharded_slab::Slab::new();
    let slab_handles = filled(&slab);
    for (name, mode) in [("get", Mode::Random), ("get one hot handle", Mode::Hot), ("get under write churn", Mode::Churn)] {
        let mut group = c.benchmark_group(name);
        for threads in THREADS {
            group.throughput(Throughput::Elements(threads as u64));
            group.bench_with_input(BenchmarkId::new("Pool", threads), &threads, |b, &t| {
                b.iter_custom(|iters| readers(&pool, &pool_handles, t, iters, mode))
            });
            group.bench_with_input(BenchmarkId::new("ShardedSlab", threads), &threads, |b, &t| {
                b.iter_custom(|iters| readers(&slab, &slab_handles, t, iters, mode))
            });
            group.bench_with_input(BenchmarkId::new("RwLock", threads), &threads, |b, &t| {
                b.iter_custom(|iters| readers(&locked, &locked_handles, t, iters, mode))
            });
        }
        group.finish();
    }
    pool.synchronize();
}

fn bench_write(c: &mut Criterion) {
    let mut group = c.benchmark_group("insert+remove with N readers");
    let pool: Pool<Tag, u64> = Pool::new();
    let pool_handles = filled(&pool);
    let locked = RwLock::new(LockedPool::new());
    let locked_handles = filled(&locked);
    let slab = sharded_slab::Slab::new();
    let slab_handles = filled(&slab);
    for threads in [0, 1, 4, 15] {
        group.bench_with_input(BenchmarkId::new("Pool", threads), &threads, |b, &t| {
            b.iter_custom(|iters| writer_with_readers(&pool, &pool_handles, t, iters))
        });
        group.bench_with_input(BenchmarkId::new("ShardedSlab", threads), &threads, |b, &t| {
            b.iter_custom(|iters| writer_with_readers(&slab, &slab_handles, t, iters))
        });
        group.bench_with_input(BenchmarkId::new("RwLock", threads), &threads, |b, &t| {
            b.iter_custom(|iters| writer_with_readers(&locked, &locked_handles, t, iters))
        });
    }
    group.finish();
    pool.synchronize();
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(20).warm_up_time(Duration::from_millis(500)).measurement_time(Duration::from_secs(2));
    targets = bench_get, bench_write
}
criterion_main!(benches);
