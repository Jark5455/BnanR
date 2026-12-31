use std::collections::VecDeque;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::ops::Deref;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex};

use crossbeam_epoch::Guard;

/// Index of a slot plus the generation it had at insert.
/// Removing a value bumps the slot's generation, so old handles stop matching.
pub struct Handle<T> {
    index: u32,
    generation: u32,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Handle<T> {
    fn new(index: u32, generation: u32) -> Self {
        Handle { index, generation, _marker: PhantomData }
    }
}

impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self { *self }
}

impl<T> Copy for Handle<T> {}

impl<T> PartialEq for Handle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}

impl<T> Eq for Handle<T> {}

impl<T> Hash for Handle<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.generation.hash(state);
    }
}

impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Handle({}v{})", self.index, self.generation)
    }
}

// Slots live in chunks of 64, 128, 256, ... that never move once allocated.
// Readers can keep `&Slot` while the writer grows the pool. 26 chunks ≈ 4 billion slots.
const BASE_SHIFT: u32 = 6;
const CHUNKS: usize = 26;
const MAX_SLOTS: u64 = ((1u64 << CHUNKS) - 1) << BASE_SHIFT;
// Removed values are handed to crossbeam-epoch 64 at a time.
// One `defer` per value cost ~190 ns; per batch it is ~52 ns.
const RETIRE_BATCH: usize = 64;

// Callback that receives a removed value once no reader can see it anymore.
type Retire<T> = Box<dyn FnOnce(T) + Send>;
type Retired<T> = Vec<(Box<T>, Retire<T>)>;

// `value` is null when the slot is empty. Readers compare `generation`
// before and after loading `value` to catch a remove + reinsert racing them.
struct Slot<T> {
    generation: AtomicU32,
    value: AtomicPtr<T>,
}

// State only writers touch, behind one Mutex. Readers never lock it.
// `free` holds empty slot indices, `retired` holds removed values not yet given to epoch.
struct Writer<T> {
    free: VecDeque<u32>,
    len: u32,
    retired: Retired<T>,
}

/// Borrow of a value. Holds an epoch pin: while any pin taken before
/// a remove is alive, the removed value is not retired, so `value` stays valid.
pub struct Ref<'a, T> {
    _pin: Guard,
    value: &'a T,
}

impl<T> Deref for Ref<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.value
    }
}

/// Generational slot map with lock-free reads. Removed values are retired once no reader can still see them.
pub struct Pool<Tag, T> {
    chunks: [AtomicPtr<Slot<T>>; CHUNKS],
    writer: Mutex<Writer<T>>,
    // Removed values not yet retired. `synchronize` spins until this hits 0.
    pending: Arc<AtomicUsize>,
    _owns: PhantomData<*const T>,
    _tag: PhantomData<fn() -> Tag>,
}

// Raw pointers make the compiler give up on auto traits; the rules match `Mutex<Vec<T>>`.
unsafe impl<Tag, T: Send> Send for Pool<Tag, T> {}
unsafe impl<Tag, T: Send + Sync> Sync for Pool<Tag, T> {}

// Maps a slot index to (chunk, offset). Shifting the index by 64 makes chunk k
// cover [64·(2^k − 1), 64·(2^(k+1) − 1)), so the chunk is the top bit of the shifted index.
fn locate(index: u32) -> (usize, usize) {
    let n = index as u64 + (1 << BASE_SHIFT);
    let chunk = (63 - n.leading_zeros() - BASE_SHIFT) as usize;
    (chunk, (n - ((1u64 << BASE_SHIFT) << chunk)) as usize)
}

fn chunk_len(chunk: usize) -> usize {
    (1usize << BASE_SHIFT) << chunk
}

impl<Tag, T> Pool<Tag, T> {
    pub fn new() -> Self {
        Pool {
            chunks: std::array::from_fn(|_| AtomicPtr::new(null_mut())),
            writer: Mutex::new(Writer { free: VecDeque::new(), len: 0, retired: Vec::new() }),
            pending: Arc::new(AtomicUsize::new(0)),
            _owns: PhantomData,
            _tag: PhantomData,
        }
    }

    fn slot(&self, index: u32) -> Option<&Slot<T>> {
        let (chunk, offset) = locate(index);
        // Acquire pairs with the Release in `insert`, so a non-null chunk is fully initialised.
        let base = self.chunks.get(chunk)?.load(Acquire);
        if base.is_null() {
            return None;
        }
        Some(unsafe { &*base.add(offset) })
    }

    pub fn insert(&self, value: T) -> Handle<Tag> {
        // Allocate before locking so the allocator never runs under the writer lock.
        let ptr = Box::into_raw(Box::new(value));
        let mut writer = self.writer.lock().unwrap();
        let index = match writer.free.pop_front() {
            Some(index) => index,
            None => {
                assert!((writer.len as u64) < MAX_SLOTS, "pool exhausted");
                let index = writer.len;
                writer.len += 1;
                let (chunk, _) = locate(index);
                // First slot of a new chunk: allocate it and publish it for readers.
                if self.chunks[chunk].load(Relaxed).is_null() {
                    let slots: Box<[Slot<T>]> = (0..chunk_len(chunk))
                        .map(|_| Slot { generation: AtomicU32::new(0), value: AtomicPtr::new(null_mut()) })
                        .collect();
                    self.chunks[chunk].store(Box::into_raw(slots).cast::<Slot<T>>(), Release);
                }
                index
            }
        };
        let slot = self.slot(index).unwrap();
        // Release publishes the value; readers that see the pointer see the initialised T.
        slot.value.store(ptr, Release);
        Handle::new(index, slot.generation.load(Relaxed))
    }

    pub fn get(&self, handle: Handle<Tag>) -> Option<Ref<'_, T>> {
        // Pin first: anything removed after this point waits for us before it is retired.
        // Then check generation, load value, re-check generation: if a remove + reinsert
        // raced us, the second check fails and we report the handle as dead.
        let pin = crossbeam_epoch::pin();
        let slot = self.slot(handle.index)?;
        if slot.generation.load(Acquire) != handle.generation {
            return None;
        }
        let ptr = slot.value.load(Acquire);
        if ptr.is_null() || slot.generation.load(Acquire) != handle.generation {
            return None;
        }
        Some(Ref { _pin: pin, value: unsafe { &*ptr } })
    }

    /// The handle is dead on return; `retire` gets the value once no reader can still see it.
    pub fn remove(&self, handle: Handle<Tag>, retire: impl FnOnce(T) + Send + 'static) -> bool
    where
        T: Send + 'static,
    {
        let retire: Retire<T> = Box::new(retire);
        let batch = {
            let mut writer = self.writer.lock().unwrap();
            let Some(slot) = self.slot(handle.index) else { return false };
            if slot.generation.load(Relaxed) != handle.generation {
                return false;
            }
            // Unlink first, then bump generation. New readers see null or a new generation;
            // readers already pinned may still hold the old pointer, so we can't free it yet.
            let ptr = slot.value.swap(null_mut(), AcqRel);
            if ptr.is_null() {
                return false;
            }
            slot.generation.store(handle.generation.wrapping_add(1), Release);
            writer.free.push_back(handle.index);
            self.pending.fetch_add(1, AcqRel);
            writer.retired.push((unsafe { Box::from_raw(ptr) }, retire));
            // Batch not full: keep it. Full: take it and seal outside the lock.
            if writer.retired.len() < RETIRE_BATCH {
                return true;
            }
            std::mem::replace(&mut writer.retired, Vec::with_capacity(RETIRE_BATCH))
        };
        self.seal(batch);
        true
    }

    // Hands a batch to crossbeam-epoch. The closure runs once every thread pinned
    // before this point has unpinned. `flush` pushes our thread-local bag to the global queue
    // so other threads can collect it.
    fn seal(&self, batch: Retired<T>)
    where
        T: Send + 'static,
    {
        let guard = crossbeam_epoch::pin();
        if !batch.is_empty() {
            let pending = self.pending.clone();
            guard.defer(move || {
                let count = batch.len();
                for (value, retire) in batch {
                    retire(*value);
                }
                pending.fetch_sub(count, AcqRel);
            });
        }
        guard.flush();
    }

    /// Hands every value removed so far to the epoch collector, so it retires without waiting for a full batch.
    pub fn flush(&self)
    where
        T: Send + 'static,
    {
        let batch = std::mem::take(&mut self.writer.lock().unwrap().retired);
        self.seal(batch);
    }

    /// Removes and returns the value once no reader can still see it. The calling thread MUST NOT hold a `Ref`.
    pub fn remove_now(&self, handle: Handle<Tag>) -> Option<T>
    where
        T: Send + 'static,
    {
        let taken = Arc::new(Mutex::new(None));
        let sink = taken.clone();
        if !self.remove(handle, move |value| *sink.lock().unwrap() = Some(value)) {
            return None;
        }
        self.synchronize();
        let value = taken.lock().unwrap().take();
        value
    }

    /// Blocks until every removed value has been retired. The calling thread MUST NOT hold a `Ref`.
    pub fn synchronize(&self)
    where
        T: Send + 'static,
    {
        assert!(!crossbeam_epoch::is_pinned(), "Pool::synchronize called while holding a Ref");
        self.flush();
        // Each pin + flush lets epoch advance and run deferred batches whose readers have left.
        while self.pending.load(Acquire) != 0 {
            crossbeam_epoch::pin().flush();
            std::thread::yield_now();
        }
    }

    /// `&mut self` proves no `Ref` exists, so values come out at once without epoch.
    pub fn drain(&mut self) -> Vec<T> {
        let writer = self.writer.get_mut().unwrap();
        let mut values = Vec::new();
        for index in 0..writer.len {
            let (chunk, offset) = locate(index);
            let slot = unsafe { &*self.chunks[chunk].load(Relaxed).add(offset) };
            let ptr = slot.value.swap(null_mut(), Relaxed);
            if !ptr.is_null() {
                slot.generation.store(slot.generation.load(Relaxed).wrapping_add(1), Relaxed);
                writer.free.push_back(index);
                values.push(*unsafe { Box::from_raw(ptr) });
            }
        }
        values
    }
}

impl<Tag, T> Drop for Pool<Tag, T> {
    fn drop(&mut self) {
        let writer = self.writer.get_mut().unwrap();
        // `&mut self` means no readers: run unsealed retires now. Sealed batches already
        // own their values and run inside epoch. Then free live values and chunks.
        for (value, retire) in std::mem::take(&mut writer.retired) {
            retire(*value);
        }
        let len = writer.len;
        for index in 0..len {
            let (chunk, offset) = locate(index);
            let ptr = unsafe { &*self.chunks[chunk].load(Relaxed).add(offset) }.value.load(Relaxed);
            if !ptr.is_null() {
                drop(unsafe { Box::from_raw(ptr) });
            }
        }
        for (chunk, base) in self.chunks.iter().enumerate() {
            let base = base.load(Relaxed);
            if !base.is_null() {
                drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(base, chunk_len(chunk))) });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    enum Tag {}

    fn discard<T>(_: T) {}

    #[test]
    fn insert_get_remove() {
        let pool: Pool<Tag, &str> = Pool::new();
        let a = pool.insert("a");
        assert_eq!(*pool.get(a).unwrap(), "a");
        assert_eq!(pool.remove_now(a), Some("a"));
        assert!(pool.get(a).is_none());
        assert_eq!(pool.remove_now(a), None);
    }

    #[test]
    fn reused_slot_rejects_stale_handle() {
        let pool: Pool<Tag, u32> = Pool::new();
        let old = pool.insert(1);
        assert!(pool.remove(old, discard));
        let new = pool.insert(2);
        assert_eq!(new.index, old.index);
        assert!(pool.get(old).is_none());
        assert_eq!(*pool.get(new).unwrap(), 2);
        pool.synchronize();
    }

    #[test]
    fn indices_map_onto_growing_chunks() {
        assert_eq!(locate(0), (0, 0));
        assert_eq!(locate(63), (0, 63));
        assert_eq!(locate(64), (1, 0));
        assert_eq!(locate(191), (1, 127));
        assert_eq!(locate(192), (2, 0));
        assert_eq!(locate((MAX_SLOTS - 1) as u32).0, CHUNKS - 1);
        assert_eq!(locate(MAX_SLOTS as u32).0, CHUNKS);
        let pool: Pool<Tag, u32> = Pool::new();
        let handles: Vec<_> = (0..1000).map(|i| pool.insert(i)).collect();
        assert!(pool.get(Handle::new(u32::MAX, 0)).is_none());
        for (i, &h) in handles.iter().enumerate() {
            assert_eq!(*pool.get(h).unwrap(), i as u32);
        }
    }

    #[test]
    fn retire_waits_for_readers() {
        let pool: Pool<Tag, u32> = Pool::new();
        let h = pool.insert(7);
        let retired = Arc::new(AtomicBool::new(false));
        let flag = retired.clone();
        let reader = pool.get(h).unwrap();
        assert!(pool.remove(h, move |_| flag.store(true, SeqCst)));
        for _ in 0..64 {
            crossbeam_epoch::pin().flush();
        }
        assert!(!retired.load(SeqCst));
        assert_eq!(*reader, 7);
        drop(reader);
        pool.synchronize();
        assert!(retired.load(SeqCst));
    }

    #[test]
    fn synchronize_retires_values_removed_on_other_threads() {
        let pool: Pool<Tag, u32> = Pool::new();
        let retired = Arc::new(AtomicUsize::new(0));
        let handles: Vec<_> = (0..10).map(|i| pool.insert(i)).collect();
        let (removed_tx, removed_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let (pool, retired_ref) = (&pool, &retired);
        std::thread::scope(|s| {
            s.spawn(move || {
                for h in handles {
                    let retired = retired_ref.clone();
                    assert!(pool.remove(h, move |_| { retired.fetch_add(1, SeqCst); }));
                }
                removed_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            });
            removed_rx.recv().unwrap();
            pool.synchronize();
            assert_eq!(retired.load(SeqCst), 10);
            release_tx.send(()).unwrap();
        });
    }

    #[test]
    fn drop_runs_unsealed_retires() {
        let retired = Arc::new(AtomicUsize::new(0));
        let pool: Pool<Tag, u32> = Pool::new();
        let h = pool.insert(1);
        let flag = retired.clone();
        assert!(pool.remove(h, move |_| { flag.fetch_add(1, SeqCst); }));
        drop(pool);
        assert_eq!(retired.load(SeqCst), 1);
    }

    #[test]
    fn drop_and_drain_release_every_value() {
        let live = Arc::new(());
        let mut pool: Pool<Tag, Arc<()>> = Pool::new();
        let handles: Vec<_> = (0..10).map(|_| pool.insert(live.clone())).collect();
        pool.remove_now(handles[0]);
        assert_eq!(pool.drain().len(), 9);
        let _ = (0..5).map(|_| pool.insert(live.clone())).count();
        drop(pool);
        assert_eq!(Arc::strong_count(&live), 1);
    }

    #[test]
    fn concurrent_readers_never_see_a_stale_value() {
        const RING: usize = 16;
        let (writes, readers) = if cfg!(miri) { (300u32, 2) } else { (20_000u32, 4) };
        let pool: Arc<Pool<Tag, u32>> = Arc::new(Pool::new());
        let stop = Arc::new(AtomicBool::new(false));
        let ring: Arc<Vec<Mutex<Option<(Handle<Tag>, u32)>>>> = Arc::new((0..RING).map(|_| Mutex::new(None)).collect());
        let readers: Vec<_> = (0..readers).map(|_| {
            let (pool, stop, ring) = (pool.clone(), stop.clone(), ring.clone());
            std::thread::spawn(move || {
                let mut hits = 0u64;
                while !stop.load(Relaxed) {
                    for entry in ring.iter() {
                        let Some((h, serial)) = *entry.lock().unwrap() else { continue };
                        if let Some(v) = pool.get(h) {
                            assert_eq!(*v, serial);
                            hits += 1;
                        }
                    }
                    std::thread::yield_now();
                }
                hits
            })
        }).collect();
        let mut live = Vec::new();
        for serial in 0..writes {
            let h = pool.insert(serial);
            *ring[serial as usize % RING].lock().unwrap() = Some((h, serial));
            live.push(h);
            if live.len() > 8 {
                let victim = live.swap_remove((serial as usize * 7) % live.len());
                assert!(pool.remove(victim, discard));
            }
        }
        stop.store(true, Relaxed);
        let hits: u64 = readers.into_iter().map(|r| r.join().unwrap()).sum();
        assert!(hits > 0);
        pool.synchronize();
        assert!(live.iter().all(|&h| pool.get(h).is_some()));
    }
}
