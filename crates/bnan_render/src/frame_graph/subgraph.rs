use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};

use anyhow::{anyhow, Result};
use bnan_foundation::executor::{Executor, Priority};
use bnan_foundation::jobs::Store;
use bnan_platform::gpuapi::api::{Stages, TimelineHandle, TimelinePoint};
use bnan_platform::gpuapi::Device;

use crate::frame_graph::{lock, Core};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SubgraphId(pub(crate) usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PassId(pub(crate) usize);

#[derive(Clone)]
pub enum Trigger {
    After(PassId),
    Subgraph(SubgraphId),
    Host(HostTrigger),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cadence {
    Undecided,
    FrameLocked,
    FreeRunning,
}

#[derive(Default)]
struct KickState {
    queues: HashMap<usize, VecDeque<TimelinePoint>>,
    running: HashSet<usize>,
    started: bool,
    closed: bool,
}

pub(crate) struct Kicker {
    me: Weak<Kicker>,
    core: Weak<Mutex<Core>>,
    executor: Arc<Executor>,
    store: Arc<Store>,
    state: Mutex<KickState>,
    idle: Condvar,
}

impl Kicker {
    pub(crate) fn new(core: Weak<Mutex<Core>>, executor: Arc<Executor>, store: Arc<Store>) -> Arc<Kicker> {
        Arc::new_cyclic(|me| Kicker { me: me.clone(), core, executor, store, state: Mutex::new(KickState::default()), idle: Condvar::new() })
    }

    fn state(&self) -> std::sync::MutexGuard<'_, KickState> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(crate) fn kick(&self, sub: usize, point: TimelinePoint) {
        let mut state = self.state();
        if state.closed {
            return;
        }
        state.queues.entry(sub).or_default().push_back(point);
        if state.started && state.running.insert(sub) {
            self.spawn(sub);
        }
    }

    pub(crate) fn start(&self) {
        let mut state = self.state();
        if state.started || state.closed {
            return;
        }
        state.started = true;
        let queued: Vec<usize> = state.queues.iter().filter(|(_, q)| !q.is_empty()).map(|(&s, _)| s).collect();
        for sub in queued {
            if state.running.insert(sub) {
                self.spawn(sub);
            }
        }
    }

    pub(crate) fn close(&self) {
        let mut state = self.state();
        state.closed = true;
        state.queues.clear();
    }

    pub(crate) fn wait_idle(&self) {
        let mut state = self.state();
        while !state.running.is_empty() {
            state = self.idle.wait(state).unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    fn spawn(&self, sub: usize) {
        let Some(me) = self.me.upgrade() else { return };
        self.executor.run(Priority::Background, move || me.drain(sub));
    }

    fn next(&self, sub: usize) -> Option<TimelinePoint> {
        let mut state = self.state();
        let point = match state.closed {
            true => None,
            false => state.queues.get_mut(&sub).and_then(VecDeque::pop_front),
        };
        if point.is_none() {
            state.running.remove(&sub);
            self.idle.notify_all();
        }
        point
    }

    fn drain(&self, sub: usize) {
        while let Some(point) = self.next(sub) {
            let Some(core) = self.core.upgrade() else { continue };
            let error = match catch_unwind(AssertUnwindSafe(|| self.iterate(&core, sub, point))) {
                Ok(Ok(())) => continue,
                Ok(Err(error)) => error,
                Err(panic) => anyhow!("a subgraph iteration panicked: {}", panic_message(&panic)),
            };
            let mut core = lock(&core);
            core.fail(error);
            core.poison(self);
        }
    }

    fn iterate(&self, core: &Mutex<Core>, sub: usize, point: TimelinePoint) -> Result<()> {
        let (gpu, timeline, value) = {
            let core = lock(core);
            let (timeline, value) = core.iteration_wait(sub);
            (core.graph.gpu.clone(), timeline, value)
        };
        if value > 0 {
            gpu.wait_timeline(timeline, value, u64::MAX)?;
        }
        lock(core).run_iteration(&self.store, self, sub, point)
    }
}

pub(crate) fn panic_message(panic: &Box<dyn Any + Send>) -> String {
    match (panic.downcast_ref::<&str>(), panic.downcast_ref::<String>()) {
        (Some(message), _) => message.to_string(),
        (_, Some(message)) => message.clone(),
        _ => "unknown panic".to_string(),
    }
}

impl Kicker {
}

#[derive(Default)]
struct HostState {
    subscribers: Vec<(Weak<Kicker>, usize)>,
    kicked: u64,
}

struct HostInner {
    gpu: Arc<Device>,
    timeline: TimelineHandle,
    next: AtomicU64,
    state: Mutex<HostState>,
}

impl Drop for HostInner {
    fn drop(&mut self) {
        self.gpu.destroy_timeline(self.timeline);
    }
}

#[derive(Clone)]
pub struct HostTrigger {
    inner: Arc<HostInner>,
}

impl HostTrigger {
    pub(crate) fn new(gpu: Arc<Device>) -> Result<HostTrigger> {
        let timeline = gpu.create_timeline(0)?;
        Ok(HostTrigger { inner: Arc::new(HostInner { gpu, timeline, next: AtomicU64::new(0), state: Mutex::new(HostState::default()) }) })
    }

    pub(crate) fn subscribe(&self, kicker: &Arc<Kicker>, sub: usize) {
        self.inner.state.lock().unwrap().subscribers.push((Arc::downgrade(kicker), sub));
    }

    pub fn timeline(&self) -> TimelineHandle {
        self.inner.timeline
    }

    pub fn promise(&self) -> u64 {
        self.inner.next.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn signal(&self, value: u64) -> Result<()> {
        self.inner.gpu.signal_timeline(self.inner.timeline, value)?;
        let mut state = self.inner.state.lock().unwrap();
        for v in state.kicked + 1..=value {
            let point = TimelinePoint { timeline: self.inner.timeline, value: v, stages: Stages::empty() };
            for (kicker, sub) in &state.subscribers {
                if let Some(kicker) = kicker.upgrade() {
                    kicker.kick(*sub, point);
                }
            }
        }
        state.kicked = state.kicked.max(value);
        Ok(())
    }
}
