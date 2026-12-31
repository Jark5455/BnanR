use std::cell::RefCell;
use std::iter;
use std::sync::atomic::{fence, AtomicBool, AtomicUsize, Ordering::*};
use std::sync::{Condvar, Mutex};

use crossbeam_deque::{Injector, Steal, Stealer, Worker};

use super::{Job, Priority, Queue};

// Pop attempts before a worker sleeps. Spinning hides the condvar wake-up latency.
const SPINS: usize = 64;

// A worker's own deques, one per priority, tagged with (queue id, worker index).
// Only the owning thread may push/pop a crossbeam `Worker`, so they live in TLS.
thread_local! {
    static LOCAL: RefCell<Option<(usize, usize, [Worker<Job>; 2])>> = const { RefCell::new(None) };
}

/// Work-stealing queue per priority. Jobs pushed from a worker go into its own deque;
/// jobs pushed from outside go into the shared `Injector`. Idle workers take from their
/// own deque, then the injector, then steal from other workers.
pub struct StealingQueue {
    injectors: [Injector<Job>; 2],
    stealers: [Vec<Stealer<Job>>; 2],
    // Deques waiting for their worker thread to claim them in `register_worker`.
    locals: Mutex<Vec<Option<[Worker<Job>; 2]>>>,
    // Workers parked on `wake`. `push` skips the lock + notify when this is 0.
    sleepers: AtomicUsize,
    idle: Mutex<()>,
    wake: Condvar,
    stopped: AtomicBool,
}

impl StealingQueue {
    fn id(&self) -> usize {
        self as *const Self as usize
    }

    fn with_local<R>(&self, f: impl FnOnce(Option<(usize, &[Worker<Job>; 2])>) -> R) -> R {
        LOCAL.with(|local| match &*local.borrow() {
            Some((id, index, workers)) if *id == self.id() => f(Some((*index, workers))),
            _ => f(None),
        })
    }

    fn pop_priority(&self, priority: usize, local: Option<(usize, &[Worker<Job>; 2])>) -> Option<Job> {
        let own = local.map(|(index, workers)| (index, &workers[priority]));
        if let Some((_, worker)) = own {
            if let Some(job) = worker.pop() {
                return Some(job);
            }
        }
        // Taking a batch from the injector refills our own deque, so later pops skip the
        // shared queue. `Retry` means we lost a race, not that the queue is empty: try again.
        let injected = iter::repeat_with(|| match own {
            Some((_, worker)) => self.injectors[priority].steal_batch_and_pop(worker),
            None => self.injectors[priority].steal(),
        })
        .find(|s| !s.is_retry());
        if let Some(Steal::Success(job)) = injected {
            return Some(job);
        }
        let skip = own.map(|(index, _)| index);
        let count = self.stealers[priority].len();
        // Start with our right-hand neighbour so workers don't all hit worker 0 first.
        let start = skip.map_or(0, |i| i + 1);
        (0..count)
            .map(|k| (start + k) % count)
            .filter(|&j| Some(j) != skip)
            .find_map(|j| iter::repeat_with(|| self.stealers[priority][j].steal()).find(|s| !s.is_retry()).and_then(Steal::success))
    }

    fn pop(&self, frame_only: bool) -> Option<Job> {
        self.with_local(|local| {
            self.pop_priority(0, local).or_else(|| if frame_only { None } else { self.pop_priority(1, local) })
        })
    }
}

impl Queue for StealingQueue {
    fn new(workers: usize) -> Self {
        let locals: Vec<[Worker<Job>; 2]> = (0..workers).map(|_| [Worker::new_fifo(), Worker::new_fifo()]).collect();
        let stealers = [locals.iter().map(|w| w[0].stealer()).collect(), locals.iter().map(|w| w[1].stealer()).collect()];
        StealingQueue {
            injectors: [Injector::new(), Injector::new()],
            stealers,
            locals: Mutex::new(locals.into_iter().map(Some).collect()),
            sleepers: AtomicUsize::new(0),
            idle: Mutex::new(()),
            wake: Condvar::new(),
            stopped: AtomicBool::new(false),
        }
    }

    fn register_worker(&self, index: usize) {
        let workers = self.locals.lock().unwrap()[index].take().expect("worker registered twice");
        LOCAL.with(|local| *local.borrow_mut() = Some((self.id(), index, workers)));
    }

    fn push(&self, priority: Priority, job: Job) {
        let p = priority as usize;
        let job = self.with_local(|local| match local {
            Some((_, workers)) => {
                workers[p].push(job);
                None
            }
            None => Some(job),
        });
        if let Some(job) = job {
            self.injectors[p].push(job);
        }
        // Lost-wakeup guard, paired with the fence in `wait_pop`: either the sleeper's
        // last pop sees this job, or we see `sleepers > 0` and notify it.
        fence(SeqCst);
        if self.sleepers.load(SeqCst) > 0 {
            let _guard = self.idle.lock().unwrap();
            self.wake.notify_one();
        }
    }

    fn try_pop(&self, frame_only: bool) -> Option<Job> {
        self.pop(frame_only)
    }

    fn wait_pop(&self) -> Option<Job> {
        loop {
            for _ in 0..SPINS {
                if let Some(job) = self.pop(false) {
                    return Some(job);
                }
                if self.stopped.load(Acquire) {
                    return None;
                }
                std::hint::spin_loop();
            }
            // Announce that we're going to sleep, then check once more before sleeping.
            // `push` notifies under the same lock, so it can't fire between check and wait.
            let guard = self.idle.lock().unwrap();
            self.sleepers.fetch_add(1, SeqCst);
            fence(SeqCst);
            if let Some(job) = self.pop(false) {
                self.sleepers.fetch_sub(1, SeqCst);
                return Some(job);
            }
            if self.stopped.load(SeqCst) {
                self.sleepers.fetch_sub(1, SeqCst);
                return None;
            }
            drop(self.wake.wait(guard).unwrap());
            self.sleepers.fetch_sub(1, SeqCst);
        }
    }

    fn shutdown(&self) {
        self.stopped.store(true, SeqCst);
        let _guard = self.idle.lock().unwrap();
        self.wake.notify_all();
    }
}
