// One thread pool for all CPU work. Jobs are closures or async tasks; a worker
// always takes Frame jobs before Background ones. Jobs are never preempted, so
// Background work SHOULD come in small (~0.1 ms) pieces to keep Frame latency low.
mod channel;
mod stealing;

pub use channel::ChannelQueue;
pub use stealing::StealingQueue;

use std::any::Any;
use std::cell::Cell;
use std::future::Future;
use std::marker::PhantomData;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Waker};
use std::thread::JoinHandle;
use std::time::Duration;

/// Value is the queue index: 0 is always checked first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Priority {
    Frame = 0,
    Background = 1,
}

/// What a queue stores. `Task` is one poll of an async task (it re-queues itself
/// on wake); `Scoped` is a closure that runs once.
pub enum Job {
    Task(async_task::Runnable),
    Scoped(Box<dyn FnOnce() + Send>),
}

impl Job {
    fn run(self) {
        match self {
            Job::Task(runnable) => {
                // async-task stores the panic in the task; the awaiting side re-raises it.
                let _ = catch_unwind(AssertUnwindSafe(|| runnable.run()));
            }
            Job::Scoped(job) => job(),
        }
    }
}

/// Pluggable scheduling policy, so channel and stealing queues can be benchmarked.
/// `try_pop(frame_only)` never blocks; `wait_pop` blocks a worker until a job arrives
/// or `shutdown` is called, then returns None.
pub trait Queue: Send + Sync + Sized + 'static {
    fn new(workers: usize) -> Self;
    fn register_worker(&self, index: usize);
    fn push(&self, priority: Priority, job: Job);
    fn try_pop(&self, frame_only: bool) -> Option<Job>;
    fn wait_pop(&self) -> Option<Job>;
    fn shutdown(&self);
}

// Address of the `Shared` this thread works for; 0 on non-worker threads.
thread_local! {
    static WORKER_OF: Cell<usize> = const { Cell::new(0) };
}

struct Shared<Q> {
    queue: Q,
}

impl<Q: Queue> Shared<Q> {
    // Address is unique while the Arc lives, so it identifies the executor.
    fn id(&self) -> usize {
        self as *const Self as usize
    }

    fn on_worker(&self) -> bool {
        WORKER_OF.with(|w| w.get() == self.id())
    }
}

pub struct Executor<Q: Queue = StealingQueue> {
    shared: Arc<Shared<Q>>,
    threads: Vec<JoinHandle<()>>,
}

/// Cores minus 2 leaves room for the main/render thread and the OS.
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(2).max(2)
}

impl<Q: Queue> Executor<Q> {
    pub fn new() -> Arc<Self> {
        Self::with_threads(default_threads())
    }

    pub fn with_threads(count: usize) -> Arc<Self> {
        let shared = Arc::new(Shared { queue: Q::new(count) });
        let threads = (0..count)
            .map(|index| {
                let shared = shared.clone();
                std::thread::Builder::new()
                    .name(format!("bnan-worker-{index}"))
                    .spawn(move || {
                        WORKER_OF.with(|w| w.set(shared.id()));
                        shared.queue.register_worker(index);
                        while let Some(job) = shared.queue.wait_pop() {
                            job.run();
                        }
                    })
                    .expect("failed to spawn executor worker")
            })
            .collect();
        Arc::new(Executor { shared, threads })
    }

    pub fn threads(&self) -> usize {
        self.threads.len()
    }

    /// Runs a future on the pool. `schedule` is what async-task calls each time the
    /// future is woken: it pushes the next poll back into the queue at the same priority.
    pub fn spawn<T, F>(&self, priority: Priority, future: F) -> Task<T>
    where
        T: Send + 'static,
        F: Future<Output = T> + Send + 'static,
    {
        let shared = self.shared.clone();
        let schedule = move |runnable| shared.queue.push(priority, Job::Task(runnable));
        let (runnable, task) = async_task::Builder::new().propagate_panic(true).spawn(|_| future, schedule);
        runnable.schedule();
        Task(Some(task))
    }

    /// Fire-and-forget closure. Panics are swallowed: the job graph catches its own
    /// panics and reports them as errors, so nothing is lost there.
    /// Runs `f` as a Background task and returns its result as an awaitable `Task`.
    /// Used for decode work that async code waits on, e.g. asset loading.
    pub fn cpu<T, F>(&self, f: F) -> Task<anyhow::Result<T>>
    where
        T: Send + 'static,
        F: FnOnce() -> anyhow::Result<T> + Send + 'static,
    {
        self.spawn(Priority::Background, async move { f() })
    }

    pub fn run(&self, priority: Priority, job: impl FnOnce() + Send + 'static) {
        self.shared.queue.push(priority, Job::Scoped(Box::new(move || {
            let _ = catch_unwind(AssertUnwindSafe(job));
        })));
    }

    /// Like `std::thread::scope`: jobs spawned in `f` MAY borrow locals, because this
    /// call does not return until every one of them has finished. The calling thread
    /// helps run jobs while it waits. The first job panic is re-raised here.
    pub fn scope<'s, R>(&self, priority: Priority, f: impl FnOnce(&Scope<'s, Q>) -> R) -> R {
        let state = Arc::new(ScopeState { pending: AtomicUsize::new(0), panic: Mutex::new(None), lock: Mutex::new(()), done: Condvar::new() });
        let scope = Scope { shared: self.shared.clone(), priority, state: state.clone(), _scope: PhantomData };
        let result = catch_unwind(AssertUnwindSafe(|| f(&scope)));
        self.help_until_done(&state);
        if let Some(panic) = state.panic.lock().unwrap().take() {
            resume_unwind(panic);
        }
        result.unwrap_or_else(|panic| resume_unwind(panic))
    }

    /// Waits for a task, running other jobs meanwhile so a worker calling this
    /// cannot deadlock the pool.
    pub fn block_on<T>(&self, mut task: Task<T>) -> T {
        // Non-worker threads (e.g. the render thread) only help with Frame jobs,
        // so they never get stuck inside a long Background job.
        let frame_only = !self.shared.on_worker();
        loop {
            if let Some(value) = task.try_take() {
                return value;
            }
            match self.shared.queue.try_pop(frame_only) {
                Some(job) => job.run(),
                None => std::thread::yield_now(),
            }
        }
    }

    fn help_until_done(&self, state: &ScopeState) {
        let frame_only = !self.shared.on_worker();
        loop {
            if state.pending.load(Acquire) == 0 {
                return;
            }
            if let Some(job) = self.shared.queue.try_pop(frame_only) {
                job.run();
                continue;
            }
            let guard = state.lock.lock().unwrap();
            if state.pending.load(Acquire) == 0 {
                return;
            }
            // Timed wait: a job pushed later by another thread doesn't notify us,
            // so wake up now and then to check the queue again.
            drop(state.done.wait_timeout(guard, Duration::from_micros(50)).unwrap());
        }
    }
}

impl<Q: Queue> Drop for Executor<Q> {
    fn drop(&mut self) {
        self.shared.queue.shutdown();
        // Last Arc dropped from inside a worker: that thread can't join itself.
        if self.shared.on_worker() {
            return;
        }
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

// Count of jobs still running in a scope, plus the first panic any of them hit.
struct ScopeState {
    pending: AtomicUsize,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    lock: Mutex<()>,
    done: Condvar,
}

pub struct Scope<'s, Q: Queue> {
    shared: Arc<Shared<Q>>,
    priority: Priority,
    state: Arc<ScopeState>,
    // Invariant in 's, same trick as std::thread::Scope, so 's can't be shortened.
    _scope: PhantomData<&'s mut &'s ()>,
}

impl<'s, Q: Queue> Scope<'s, Q> {
    pub fn spawn(&self, job: impl FnOnce() + Send + 's) {
        self.state.pending.fetch_add(1, AcqRel);
        let state = self.state.clone();
        let job: Box<dyn FnOnce() + Send + 's> = Box::new(move || {
            if let Err(panic) = catch_unwind(AssertUnwindSafe(job)) {
                state.panic.lock().unwrap().get_or_insert(panic);
            }
            if state.pending.fetch_sub(1, AcqRel) == 1 {
                let _guard = state.lock.lock().unwrap();
                state.done.notify_all();
            }
        });
        // Erase 's so the queue can store the job. Sound because `scope` blocks until
        // `pending` is 0, so the borrowed data outlives the job.
        let job: Box<dyn FnOnce() + Send + 'static> = unsafe { std::mem::transmute(job) };
        self.shared.queue.push(self.priority, Job::Scoped(job));
    }
}

/// Handle to a spawned future's result. Dropping it cancels the future; `detach`
/// lets it run to completion. Holds None once the value has been taken.
pub struct Task<T>(Option<async_task::Task<T>>);

impl<T> Task<T> {
    pub fn is_finished(&self) -> bool {
        self.0.as_ref().is_none_or(|task| task.is_finished())
    }

    pub fn try_take(&mut self) -> Option<T> {
        let task = self.0.as_mut()?;
        if !task.is_finished() {
            return None;
        }
        // Already finished, so a single poll with a dummy waker returns Ready.
        match Pin::new(task).poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(value) => {
                self.0 = None;
                Some(value)
            }
            Poll::Pending => None,
        }
    }

    pub fn detach(mut self) {
        if let Some(task) = self.0.take() {
            task.detach();
        }
    }
}

impl<T> Future for Task<T> {
    type Output = T;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<T> {
        let task = self.0.as_mut().expect("Task polled after it returned");
        let value = std::task::ready!(Pin::new(task).poll(cx));
        self.0 = None;
        Poll::Ready(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    fn wait<Q: Queue, T>(executor: &Executor<Q>, task: Task<T>) -> T {
        executor.block_on(task)
    }

    fn spawn_returns_value<Q: Queue>() {
        let executor = Executor::<Q>::with_threads(2);
        let task = executor.spawn(Priority::Background, async { 6 * 7 });
        assert_eq!(wait(&executor, task), 42);
    }

    fn tasks_await_tasks<Q: Queue>() {
        let executor = Executor::<Q>::with_threads(2);
        let inner = executor.spawn(Priority::Background, async { 20 });
        let outer = executor.spawn(Priority::Frame, async move { inner.await + 1 });
        assert_eq!(wait(&executor, outer), 21);
    }

    fn scope_borrows_mutably<Q: Queue>() {
        let executor = Executor::<Q>::with_threads(4);
        let mut data = vec![1u64; 4096];
        executor.scope(Priority::Frame, |s| {
            for chunk in data.chunks_mut(64) {
                s.spawn(move || chunk.iter_mut().for_each(|v| *v *= 3));
            }
        });
        assert_eq!(data.iter().sum::<u64>(), 3 * 4096);
    }

    fn scope_inside_task<Q: Queue>() {
        let executor = Executor::<Q>::with_threads(3);
        let inner = executor.clone();
        let task = executor.spawn(Priority::Background, async move {
            let mut parts = [0u64; 16];
            inner.scope(Priority::Background, |s| {
                for (i, part) in parts.iter_mut().enumerate() {
                    s.spawn(move || *part = i as u64);
                }
            });
            parts.iter().sum::<u64>()
        });
        assert_eq!(wait(&executor, task), (0..16).sum());
    }

    fn scope_propagates_panic_after_all_jobs<Q: Queue>() {
        let executor = Executor::<Q>::with_threads(2);
        let ran = AtomicUsize::new(0);
        let result = catch_unwind(AssertUnwindSafe(|| {
            executor.scope(Priority::Frame, |s| {
                for i in 0..32 {
                    let ran = &ran;
                    s.spawn(move || {
                        ran.fetch_add(1, SeqCst);
                        if i == 7 {
                            panic!("job 7");
                        }
                    });
                }
            })
        }));
        assert!(result.is_err());
        assert_eq!(ran.load(SeqCst), 32);
    }

    fn frame_runs_before_queued_background<Q: Queue>() {
        let executor = Executor::<Q>::with_threads(1);
        let gate = Arc::new(AtomicBool::new(false));
        let order = Arc::new(Mutex::new(Vec::new()));
        let g = gate.clone();
        let blocker = executor.spawn(Priority::Background, async move {
            while !g.load(SeqCst) {
                std::thread::yield_now();
            }
        });
        std::thread::sleep(Duration::from_millis(20));
        let mut tasks = Vec::new();
        for i in 0..4 {
            let order = order.clone();
            tasks.push(executor.spawn(Priority::Background, async move { order.lock().unwrap().push(("bg", i)) }));
        }
        let o = order.clone();
        tasks.push(executor.spawn(Priority::Frame, async move { o.lock().unwrap().push(("frame", 0)) }));
        gate.store(true, SeqCst);
        wait(&executor, blocker);
        for task in tasks {
            wait(&executor, task);
        }
        assert_eq!(order.lock().unwrap()[0], ("frame", 0));
    }

    fn dropped_task_is_cancelled<Q: Queue>() {
        let executor = Executor::<Q>::with_threads(1);
        let gate = Arc::new(AtomicBool::new(false));
        let ran = Arc::new(AtomicBool::new(false));
        let g = gate.clone();
        let blocker = executor.spawn(Priority::Background, async move {
            while !g.load(SeqCst) {
                std::thread::yield_now();
            }
        });
        std::thread::sleep(Duration::from_millis(20));
        let r = ran.clone();
        drop(executor.spawn(Priority::Background, async move { r.store(true, SeqCst) }));
        gate.store(true, SeqCst);
        wait(&executor, blocker);
        executor.scope(Priority::Background, |s| s.spawn(|| {}));
        assert!(!ran.load(SeqCst));
    }

    fn external_wake_reschedules<Q: Queue>() {
        struct Flag {
            set: AtomicBool,
            waker: Mutex<Option<Waker>>,
        }
        struct WaitFlag(Arc<Flag>);
        impl Future for WaitFlag {
            type Output = ();
            fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
                *self.0.waker.lock().unwrap() = Some(cx.waker().clone());
                if self.0.set.load(SeqCst) { Poll::Ready(()) } else { Poll::Pending }
            }
        }
        let executor = Executor::<Q>::with_threads(2);
        let flag = Arc::new(Flag { set: AtomicBool::new(false), waker: Mutex::new(None) });
        let task = executor.spawn(Priority::Frame, WaitFlag(flag.clone()));
        let f = flag.clone();
        let waker_thread = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            f.set.store(true, SeqCst);
            if let Some(w) = f.waker.lock().unwrap().take() {
                w.wake();
            }
        });
        wait(&executor, task);
        waker_thread.join().unwrap();
    }

    fn no_lost_wakeups<Q: Queue>() {
        let executor = Executor::<Q>::with_threads(4);
        let done = Arc::new(AtomicUsize::new(0));
        let rounds = if cfg!(miri) { 20 } else { 2000 };
        let producers: Vec<_> = (0..4)
            .map(|p| {
                let (executor, done) = (executor.clone(), done.clone());
                std::thread::spawn(move || {
                    for i in 0..rounds {
                        let done = done.clone();
                        let priority = if (i + p) % 3 == 0 { Priority::Frame } else { Priority::Background };
                        executor.spawn(priority, async move { done.fetch_add(1, SeqCst); }).detach();
                        if i % 64 == 0 {
                            std::thread::sleep(Duration::from_micros(50));
                        }
                    }
                })
            })
            .collect();
        producers.into_iter().for_each(|p| p.join().unwrap());
        let deadline = Instant::now() + Duration::from_secs(10);
        while done.load(SeqCst) != 4 * rounds {
            assert!(Instant::now() < deadline, "lost wakeup: {} of {}", done.load(SeqCst), 4 * rounds);
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn drop_joins_workers<Q: Queue>() {
        for _ in 0..8 {
            let executor = Executor::<Q>::with_threads(3);
            executor.scope(Priority::Background, |s| s.spawn(|| {}));
            drop(executor);
        }
    }

    macro_rules! both {
        ($($name:ident),* $(,)?) => {
            mod channel_queue {
                $(#[test] fn $name() { super::$name::<super::ChannelQueue>() })*
            }
            mod stealing_queue {
                $(#[test] fn $name() { super::$name::<super::StealingQueue>() })*
            }
        };
    }

    both!(
        spawn_returns_value,
        tasks_await_tasks,
        scope_borrows_mutably,
        scope_inside_task,
        scope_propagates_panic_after_all_jobs,
        frame_runs_before_queued_background,
        dropped_task_is_cancelled,
        external_wake_reschedules,
        no_lost_wakeups,
        drop_joins_workers,
    );
}
