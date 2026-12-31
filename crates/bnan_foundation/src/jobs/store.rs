// Long-lived shared state (systems, caches) for jobs and the main thread. Each entry has a
// state word: low bits count running jobs using it, the top bit marks a main-thread
// `get_mut` guard. Jobs and the guard exclude each other; jobs are ordered by the graph.
use std::any::Any;
use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU32, Ordering::*};
use std::sync::{Condvar, Mutex};

use crate::pool::{Handle, Pool};

/// Handle tag so store handles can't be mixed with other pools' handles.
pub enum EntryTag {}

const EXCLUSIVE: u32 = 1 << 31;

// `value` is UnsafeCell: access is guarded by `state`, not by the borrow checker.
pub(crate) struct Entry {
    state: AtomicU32,
    value: UnsafeCell<Box<dyn Any + Send + Sync>>,
}

unsafe impl Sync for Entry {}

/// Typed, copyable handle to a store entry. Declare it on a job, or use `Store::get_mut`.
pub struct Res<T> {
    pub(crate) handle: Handle<EntryTag>,
    _value: PhantomData<fn() -> T>,
}

impl<T> Clone for Res<T> {
    fn clone(&self) -> Self { *self }
}

impl<T> Copy for Res<T> {}

impl<T> std::fmt::Debug for Res<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Res<{}>({:?})", std::any::type_name::<T>(), self.handle)
    }
}

/// Entries live in a `Pool`, so lookups are lock-free. `lock` + `idle` exist only so
/// waiters can sleep instead of spinning.
pub struct Store {
    entries: Pool<EntryTag, Entry>,
    lock: Mutex<()>,
    idle: Condvar,
}

impl Default for Store {
    fn default() -> Self { Self::new() }
}

impl Store {
    pub fn new() -> Self {
        Store { entries: Pool::new(), lock: Mutex::new(()), idle: Condvar::new() }
    }

    pub fn insert<T: Send + Sync + 'static>(&self, value: T) -> Res<T> {
        let handle = self.entries.insert(Entry { state: AtomicU32::new(0), value: UnsafeCell::new(Box::new(value)) });
        Res { handle, _value: PhantomData }
    }

    // Waits for 0 running jobs, then sets EXCLUSIVE in one CAS.
    fn lock_exclusive(&self, entry: &Entry) {
        let mut guard = self.lock.lock().unwrap();
        while entry.state.compare_exchange(0, EXCLUSIVE, Acquire, Relaxed).is_err() {
            guard = self.idle.wait(guard).unwrap();
        }
    }

    /// Exclusive access from outside the graph. Waits for running jobs on this entry;
    /// jobs that start while the guard lives wait for it to drop. Hold one guard at a
    /// time: a job using two entries can deadlock with a thread holding two guards.
    pub fn get_mut<T: 'static>(&self, res: Res<T>) -> StoreMut<'_, T> {
        let entry = self.entry(res.handle);
        self.lock_exclusive(entry);
        let value = unsafe { (*entry.value.get()).downcast_mut::<T>() }.expect("store entry has a different type");
        StoreMut { store: self, entry, value }
    }

    /// Takes the value out. The caller MUST ensure no graph will use the handle again.
    pub fn remove<T: Send + Sync + 'static>(&self, res: Res<T>) -> T {
        self.lock_exclusive(self.entry(res.handle));
        let entry = self.entries.remove_now(res.handle).expect("stale store handle");
        *entry.value.into_inner().downcast::<T>().unwrap_or_else(|_| panic!("store entry has a different type"))
    }

    // The Pool `Ref` pins epoch; we drop it and keep a plain reference. Fine because entries
    // are only freed by `remove`, after waiting until no one uses them.
    fn entry(&self, handle: Handle<EntryTag>) -> &Entry {
        let entry = self.entries.get(handle).expect("stale store handle");
        let entry: *const Entry = &*entry;
        unsafe { &*entry }
    }

    // Called by the graph when a job starts: +1 user, after waiting out any guard.
    pub(crate) fn acquire_job(&self, handle: Handle<EntryTag>) {
        let entry = self.entry(handle);
        let mut state = entry.state.load(Relaxed);
        loop {
            if state & EXCLUSIVE != 0 {
                let mut guard = self.lock.lock().unwrap();
                while entry.state.load(Relaxed) & EXCLUSIVE != 0 {
                    guard = self.idle.wait(guard).unwrap();
                }
                state = entry.state.load(Relaxed);
                continue;
            }
            match entry.state.compare_exchange_weak(state, state + 1, Acquire, Relaxed) {
                Ok(_) => return,
                Err(current) => state = current,
            }
        }
    }

    // Last user gone: wake any `get_mut` waiting for 0.
    pub(crate) fn release_job(&self, handle: Handle<EntryTag>) {
        if self.entry(handle).state.fetch_sub(1, Release) == 1 {
            let _guard = self.lock.lock().unwrap();
            self.idle.notify_all();
        }
    }

    pub(crate) unsafe fn value_ptr(&self, handle: Handle<EntryTag>) -> *mut (dyn Any + Send + Sync) {
        unsafe { &mut **self.entry(handle).value.get() as *mut (dyn Any + Send + Sync) }
    }
}

/// Guard from `get_mut`. Dropping it clears EXCLUSIVE and wakes waiting jobs.
pub struct StoreMut<'a, T> {
    store: &'a Store,
    entry: &'a Entry,
    value: &'a mut T,
}

impl<T> Deref for StoreMut<'_, T> {
    type Target = T;
    fn deref(&self) -> &T { self.value }
}

impl<T> DerefMut for StoreMut<'_, T> {
    fn deref_mut(&mut self) -> &mut T { self.value }
}

impl<T> Drop for StoreMut<'_, T> {
    fn drop(&mut self) {
        self.entry.state.fetch_and(!EXCLUSIVE, Release);
        let _guard = self.store.lock.lock().unwrap();
        self.store.idle.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn insert_get_mut_remove() {
        let store = Store::new();
        let counter = store.insert(5u32);
        *store.get_mut(counter) += 1;
        assert_eq!(*store.get_mut(counter), 6);
        assert_eq!(store.remove(counter), 6);
    }

    #[test]
    fn get_mut_waits_for_running_jobs() {
        let store = Arc::new(Store::new());
        let value = store.insert(Vec::<u32>::new());
        store.acquire_job(value.handle);
        let waiter = {
            let store = store.clone();
            std::thread::spawn(move || store.get_mut(value).push(2))
        };
        std::thread::sleep(Duration::from_millis(20));
        unsafe { (*store.value_ptr(value.handle)).downcast_mut::<Vec<u32>>().unwrap().push(1) };
        store.release_job(value.handle);
        waiter.join().unwrap();
        assert_eq!(*store.get_mut(value), vec![1, 2]);
    }

    #[test]
    fn job_start_waits_for_guard() {
        let store = Arc::new(Store::new());
        let value = store.insert(Vec::<u32>::new());
        let guard = store.get_mut(value);
        let job = {
            let store = store.clone();
            std::thread::spawn(move || {
                store.acquire_job(value.handle);
                unsafe { (*store.value_ptr(value.handle)).downcast_mut::<Vec<u32>>().unwrap().push(2) };
                store.release_job(value.handle);
            })
        };
        std::thread::sleep(Duration::from_millis(20));
        let mut guard = guard;
        guard.push(1);
        drop(guard);
        job.join().unwrap();
        assert_eq!(*store.get_mut(value), vec![1, 2]);
    }
}
