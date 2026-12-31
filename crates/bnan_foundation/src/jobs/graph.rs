// Frostbite-style job graph. Built once: jobs declare what they read and write, and
// `build` turns that into dependency edges. Each frame, `kick` runs a copy of the graph
// in one of N slots; a slot finishes on its own, independent of the other slots.
use std::any::Any;
use std::cell::{RefCell, UnsafeCell};
use std::collections::HashSet;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};

use anyhow::{anyhow, Result};

use super::store::{EntryTag, Res, Store};
use crate::executor::{Executor, Priority};
use crate::pool::Handle;

// Set in `Slot::pins` while `kick` resets a slot, so `latest` can't pin it meanwhile.
const RETIRING: u32 = 1 << 31;
// `Slot::frame` value for a slot that has never been kicked.
const NO_FRAME: u64 = u64::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
// What a job touches. `Frame` = a per-slot `FrameRes` (index into the resource list);
// `Store` = a long-lived entry shared by all slots.
enum Key {
    Frame(u32),
    Store(Handle<EntryTag>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AccessKey(Key);

/// Anything a job can declare with `reads`/`writes`: `FrameRes<T>` or a store `Res<T>`.
pub trait Access: Copy {
    type Value: 'static;
    fn key(&self) -> AccessKey;
}

/// Value owned by the graph, one copy per slot. A frame's jobs see their slot's copy;
/// code outside the graph reads the newest finished copy with `latest`.
pub struct FrameRes<T> {
    index: u32,
    _value: PhantomData<fn() -> T>,
}

impl<T> Clone for FrameRes<T> {
    fn clone(&self) -> Self { *self }
}

impl<T> Copy for FrameRes<T> {}

impl<T: 'static> Access for FrameRes<T> {
    type Value = T;
    fn key(&self) -> AccessKey { AccessKey(Key::Frame(self.index)) }
}

impl<T: 'static> Access for Res<T> {
    type Value = T;
    fn key(&self) -> AccessKey { AccessKey(Key::Store(self.handle)) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Node with no body that waits for `open_gate`. Used for external events, e.g. the GPU
/// finishing a frame. Jobs depend on it with `after_gate`.
pub struct Gate(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobId(u32);

/// A job's declaration. Edges come from declaration order: a reader runs after the
/// last earlier writer, and a writer after every earlier reader and writer of the same key.
#[derive(Clone)]
pub struct Job {
    name: String,
    reads: Vec<Key>,
    writes: Vec<Key>,
    // Explicit edges, as node indices (gates and jobs share one index space).
    after: Vec<u32>,
    priority: Priority,
}

impl Job {
    pub fn new(name: &str) -> Self {
        Job { name: name.to_string(), reads: Vec::new(), writes: Vec::new(), after: Vec::new(), priority: Priority::Frame }
    }

    pub fn reads(mut self, resource: impl Access) -> Self {
        self.reads.push(resource.key().0);
        self
    }

    pub fn writes(mut self, resource: impl Access) -> Self {
        self.writes.push(resource.key().0);
        self
    }

    pub fn access(mut self, key: AccessKey, write: bool) -> Self {
        if write { self.writes.push(key.0) } else { self.reads.push(key.0) }
        self
    }

    pub fn after_gate(mut self, gate: Gate) -> Self {
        self.after.push(gate.0);
        self
    }

    pub fn after(mut self, job: JobId) -> Self {
        self.after.push(job.0);
        self
    }

    pub fn priority(mut self, priority: Priority) -> Self {
        self.priority = priority;
        self
    }
}

type Body = Box<dyn Fn(&JobContext) -> Result<()> + Send + Sync>;
type Init = Box<dyn Fn() -> Box<dyn Any + Send + Sync> + Send + Sync>;

// `store_keys`: deduped store entries, taken when the job starts.
// `frame_writes`: frame resources this job writes, for `latest` bookkeeping.
enum Kind {
    Job { job: Job, body: Body, store_keys: Vec<Handle<EntryTag>>, frame_writes: Vec<u32> },
    Gate { name: String },
}

// Built shape, shared by all slots. `preds` = edges within a frame. `cross_in` = nodes of
// the PREVIOUS frame this node waits for; `cross_out` = (node, edge index) in the NEXT frame.
struct Node {
    kind: Kind,
    preds: u32,
    succs: Vec<u32>,
    cross_in: Vec<u32>,
    cross_out: Vec<(u32, u32)>,
}

impl Node {
    fn name(&self) -> &str {
        match &self.kind {
            Kind::Job { job, .. } => &job.name,
            Kind::Gate { name } => name,
        }
    }

    fn is_gate(&self) -> bool {
        matches!(self.kind, Kind::Gate { .. })
    }
}

#[derive(Default)]
/// Collects nodes and frame resources, in declaration order. Order matters for edges.
pub struct JobGraphBuilder {
    nodes: Vec<Kind>,
    resources: Vec<(String, Init)>,
}

impl JobGraphBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn frame_resource<T: Send + Sync + 'static>(&mut self, name: &str, init: impl Fn() -> T + Send + Sync + 'static) -> FrameRes<T> {
        self.resources.push((name.to_string(), Box::new(move || Box::new(init()))));
        FrameRes { index: self.resources.len() as u32 - 1, _value: PhantomData }
    }

    pub fn gate(&mut self, name: &str) -> Gate {
        self.nodes.push(Kind::Gate { name: name.to_string() });
        Gate(self.nodes.len() as u32 - 1)
    }

    pub fn add_job(&mut self, job: Job, body: impl Fn(&JobContext) -> Result<()> + Send + Sync + 'static) -> JobId {
        let mut store_keys: Vec<_> = job.reads.iter().chain(&job.writes).filter_map(|k| match k { Key::Store(h) => Some(*h), _ => None }).collect();
        let mut seen = HashSet::new();
        store_keys.retain(|h| seen.insert(*h));
        let frame_writes = job.writes.iter().filter_map(|k| match k { Key::Frame(i) => Some(*i), _ => None }).collect();
        self.nodes.push(Kind::Job { job, body: Box::new(body), store_keys, frame_writes });
        JobId(self.nodes.len() as u32 - 1)
    }

    /// Turns declarations into edges. Fewer than 2 slots would make frame N+1 wait for
    /// frame N to fully finish, which is just a serial loop.
    pub fn build(self, executor: Arc<Executor>, store: Option<Arc<Store>>, slots: usize) -> JobGraph {
        assert!(slots >= 2, "a job graph needs at least two frame slots");
        let count = self.nodes.len();
        let mut edges: HashSet<(u32, u32)> = HashSet::new();
        let mut cross: HashSet<(u32, u32)> = HashSet::new();
        let mut last_writer: std::collections::HashMap<Key, u32> = Default::default();
        let mut readers: std::collections::HashMap<Key, Vec<u32>> = Default::default();
        // `head` = first accesses of each key in a frame, up to and including the first write.
        // The previous frame's last accesses (`tail`) must finish before these may run.
        let mut head: std::collections::HashMap<Key, Vec<(u32, bool)>> = Default::default();
        let mut head_closed: HashSet<Key> = HashSet::new();
        for (index, kind) in self.nodes.iter().enumerate() {
            let index = index as u32;
            let Kind::Job { job, .. } = kind else { continue };
            for &pred in &job.after {
                assert!(pred < index, "job {} depends on a node declared after it", job.name);
                edges.insert((pred, index));
            }
            for &key in &job.reads {
                if let Some(&w) = last_writer.get(&key) {
                    edges.insert((w, index));
                }
                readers.entry(key).or_default().push(index);
                if !head_closed.contains(&key) {
                    head.entry(key).or_default().push((index, false));
                }
            }
            for &key in &job.writes {
                if let Some(&w) = last_writer.get(&key) {
                    edges.insert((w, index));
                }
                for &r in readers.get(&key).into_iter().flatten() {
                    if r != index {
                        edges.insert((r, index));
                    }
                }
                last_writer.insert(key, index);
                readers.insert(key, Vec::new());
                if head_closed.insert(key) {
                    head.entry(key).or_default().push((index, true));
                }
            }
        }
        // Cross-frame edges, only for store entries: frame resources are per slot, so two
        // frames never touch the same copy. Readers in both frames may overlap, so read-read
        // pairs get no edge.
        for (key, heads) in &head {
            let Key::Store(_) = key else { continue };
            let mut tail: Vec<(u32, bool)> = readers.get(key).into_iter().flatten().map(|&r| (r, false)).collect();
            if let Some(&w) = last_writer.get(key) {
                tail.push((w, true));
            }
            for &(a, a_writes) in &tail {
                for &(b, b_writes) in heads {
                    if a_writes || b_writes {
                        cross.insert((a, b));
                    }
                }
            }
        }
        let mut nodes: Vec<Node> = self.nodes.into_iter().map(|kind| Node { kind, preds: 0, succs: Vec::new(), cross_in: Vec::new(), cross_out: Vec::new() }).collect();
        let mut edges: Vec<_> = edges.into_iter().collect();
        edges.sort();
        for (a, b) in edges {
            nodes[a as usize].succs.push(b);
            nodes[b as usize].preds += 1;
        }
        let mut cross: Vec<_> = cross.into_iter().collect();
        cross.sort();
        for (a, b) in cross {
            // Each cross edge gets its own `delivered` flag in the target's SlotNode.
            let slot = nodes[b as usize].cross_in.len() as u32;
            nodes[b as usize].cross_in.push(a);
            nodes[a as usize].cross_out.push((b, slot));
        }
        let slots = (0..slots)
            .map(|_| Slot {
                frame: AtomicU64::new(NO_FRAME),
                nodes: nodes.iter().map(|n| SlotNode {
                    pending: AtomicU32::new(0),
                    done: AtomicBool::new(true),
                    opened: AtomicBool::new(true),
                    delivered: (0..n.cross_in.len()).map(|_| AtomicBool::new(false)).collect(),
                }).collect(),
                remaining: AtomicUsize::new(0),
                pins: AtomicU32::new(0),
                watchers: AtomicU32::new(0),
                written: (0..self.resources.len()).map(|_| AtomicU64::new(0)).collect(),
                values: self.resources.iter().map(|(_, init)| UnsafeCell::new(init())).collect(),
                lock: Mutex::new(()),
                idle: Condvar::new(),
            })
            .collect();
        let inner = Arc::new(Inner {
            nodes,
            slots,
            resource_names: self.resources.into_iter().map(|(name, _)| name).collect(),
            executor,
            store,
            errors: Mutex::new(Vec::new()),
            kicked: Mutex::new(None),
        });
        debug_assert_eq!(inner.nodes.len(), count);
        JobGraph { inner }
    }
}

// Per-slot run state of one node. `pending` = predecessors not yet done; the node is
// dispatched when it hits 0. `opened` / `delivered` make gate opens and cross-frame
// deliveries count only once.
struct SlotNode {
    pending: AtomicU32,
    done: AtomicBool,
    opened: AtomicBool,
    delivered: Box<[AtomicBool]>,
}

// One in-flight frame. `remaining` = nodes not yet complete (0 = slot finished).
// `pins` = live `Latest` borrows. `written[r]` = frame + 1 that wrote resource r, 0 = not
// yet written this kick. `values` = this slot's copy of every frame resource.
struct Slot {
    frame: AtomicU64,
    nodes: Box<[SlotNode]>,
    remaining: AtomicUsize,
    pins: AtomicU32,
    watchers: AtomicU32,
    written: Box<[AtomicU64]>,
    values: Box<[UnsafeCell<Box<dyn Any + Send + Sync>>]>,
    lock: Mutex<()>,
    idle: Condvar,
}

// `values` is UnsafeCell: graph edges guarantee no writer runs alongside another
// reader or writer of the same copy, and `latest` pins rule out a reset under a reader.
unsafe impl Sync for Slot {}

impl Slot {
    fn notify(&self) {
        let _guard = self.lock.lock().unwrap();
        self.idle.notify_all();
    }
}

// Everything jobs need, behind one Arc that each dispatched job clones.
struct Inner {
    nodes: Vec<Node>,
    slots: Box<[Slot]>,
    resource_names: Vec<String>,
    executor: Arc<Executor>,
    store: Option<Arc<Store>>,
    errors: Mutex<Vec<anyhow::Error>>,
    // (first, last) kicked frame. Checks that frames come in order; first frame has no cross edges.
    kicked: Mutex<Option<(u64, u64)>>,
}

impl Inner {
    fn slot_of(&self, frame: u64) -> usize {
        (frame % self.slots.len() as u64) as usize
    }

    fn store(&self) -> &Store {
        self.store.as_deref().expect("job graph uses store resources but was built without a store")
    }

    // Counts one finished dependency. Whoever brings `pending` to 0 dispatches the node.
    fn decrement(self: &Arc<Self>, slot: usize, node: u32) {
        if self.slots[slot].nodes[node as usize].pending.fetch_sub(1, AcqRel) == 1 {
            self.dispatch(slot, node);
        }
    }

    fn dispatch(self: &Arc<Self>, slot: usize, node: u32) {
        match &self.nodes[node as usize].kind {
            // A gate reaching 0 means it was opened and its predecessors are done: complete it.
            Kind::Gate { .. } => self.complete(slot, node),
            Kind::Job { job, .. } => {
                let inner = self.clone();
                self.executor.run(job.priority, move || inner.run_job(slot, node));
            }
        }
    }

    fn run_job(self: &Arc<Self>, slot: usize, node: u32) {
        let Kind::Job { job, body, store_keys, .. } = &self.nodes[node as usize].kind else { unreachable!() };
        // Mark store entries in use. Waits while the main thread holds a `get_mut` guard;
        // taking them at start instead of kick stops `get_mut` from waiting on closed gates.
        for &key in store_keys {
            self.store().acquire_job(key);
        }
        let frame = self.slots[slot].frame.load(Acquire);
        // Errors and panics are recorded, and the node still completes so the slot can finish.
        let cx = JobContext { inner: self, job, slot, frame, borrows: RefCell::new(Vec::new()) };
        let result = catch_unwind(AssertUnwindSafe(|| body(&cx)));
        drop(cx);
        let error = match result {
            Ok(Ok(())) => None,
            Ok(Err(e)) => Some(e.context(format!("job {} (frame {frame})", job.name))),
            Err(panic) => {
                let message = panic.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| panic.downcast_ref::<String>().cloned()).unwrap_or_default();
                Some(anyhow!("job {} (frame {frame}) panicked: {message}", job.name))
            }
        };
        if let Some(error) = error {
            self.errors.lock().unwrap().push(error);
        }
        self.complete(slot, node);
    }

    // Order matters: release store entries and publish `written`, unblock successors in this
    // frame, then mark done and deliver cross edges to the next frame if it was already kicked.
    fn complete(self: &Arc<Self>, slot: usize, node: u32) {
        let state = &self.slots[slot];
        let frame = state.frame.load(Acquire);
        let entry = &self.nodes[node as usize];
        if let Kind::Job { store_keys, frame_writes, .. } = &entry.kind {
            for &key in store_keys {
                self.store().release_job(key);
            }
            for &res in frame_writes {
                state.written[res as usize].store(frame + 1, SeqCst);
            }
        }
        for &succ in &entry.succs {
            self.decrement(slot, succ);
        }
        // Handshake with `kick`: we store done then load next.frame; kick stores frame then
        // loads done. SeqCst means at least one side sees the other, so the edge is delivered;
        // the `delivered` swap stops it being delivered twice.
        state.nodes[node as usize].done.store(true, SeqCst);
        if state.watchers.load(SeqCst) > 0 {
            state.notify();
        }
        let next = self.slot_of(frame + 1);
        for &(succ, edge) in &entry.cross_out {
            if self.slots[next].frame.load(SeqCst) == frame + 1 && !self.slots[next].nodes[succ as usize].delivered[edge as usize].swap(true, AcqRel) {
                self.decrement(next, succ);
            }
        }
        if state.remaining.fetch_sub(1, AcqRel) == 1 {
            state.notify();
        }
    }

    fn wait_finished(&self, slot: usize) {
        let state = &self.slots[slot];
        let mut guard = state.lock.lock().unwrap();
        while state.remaining.load(Acquire) != 0 {
            guard = state.idle.wait(guard).unwrap();
        }
    }

    // Picks the slot with the newest finished write, pins it, then re-checks `written`.
    // If kick reset the slot in between, the check fails and we retry. A pinned slot
    // can't be kicked, so the value stays valid while the `Latest` lives.
    fn latest<T: 'static>(&self, res: FrameRes<T>) -> Option<Latest<'_, T>> {
        let index = res.index as usize;
        loop {
            let (slot, written) = self.slots.iter().enumerate().map(|(i, s)| (i, s.written[index].load(SeqCst))).max_by_key(|&(_, w)| w)?;
            if written == 0 {
                return None;
            }
            let state = &self.slots[slot];
            let pins = state.pins.load(SeqCst);
            if pins & RETIRING != 0 || state.pins.compare_exchange(pins, pins + 1, SeqCst, SeqCst).is_err() {
                std::hint::spin_loop();
                continue;
            }
            if state.written[index].load(SeqCst) != written {
                if state.pins.fetch_sub(1, SeqCst) == 1 {
                    state.notify();
                }
                continue;
            }
            let value = unsafe { (*state.values[index].get()).downcast_ref::<T>() }.expect("frame resource has a different type");
            return Some(Latest { slot: state, value, frame: written - 1 });
        }
    }
}

/// Built graph. Main loop: `kick(frame)` each frame, `open_gate` when an external event
/// happens, `latest` to read results. Dropping it opens all gates and waits for every slot.
pub struct JobGraph {
    inner: Arc<Inner>,
}

impl JobGraph {
    pub fn slots(&self) -> usize {
        self.inner.slots.len()
    }

    /// Starts `frame` in slot `frame % slots`. Blocks until that slot's previous frame
    /// finished and no `Latest` pins it, then resets its counters and dispatches root jobs.
    pub fn kick(&self, frame: u64) {
        self.kick_with(frame, |_| {});
    }

    /// Like `kick`, but `inputs` first fills this slot's frame resources (e.g. per-frame
    /// parameters) while no job or `latest` can see the slot.
    pub fn kick_with(&self, frame: u64, inputs: impl FnOnce(&mut SlotInputs)) {
        let inner = &self.inner;
        let first = {
            let mut kicked = inner.kicked.lock().unwrap();
            let first = match *kicked {
                None => frame,
                Some((first, last)) => {
                    assert_eq!(frame, last + 1, "job graph frames must be kicked in order");
                    first
                }
            };
            *kicked = Some((first, frame));
            first
        };
        let slot = inner.slot_of(frame);
        let state = &inner.slots[slot];
        inner.wait_finished(slot);
        {
            let mut guard = state.lock.lock().unwrap();
            while state.pins.compare_exchange(0, RETIRING, SeqCst, SeqCst).is_err() {
                guard = state.idle.wait(guard).unwrap();
            }
        }
        // RETIRING blocks new pins while `written` is reset; then the slot is unlocked again.
        for written in state.written.iter() {
            written.store(0, SeqCst);
        }
        inputs(&mut SlotInputs { values: &state.values });
        state.pins.store(0, SeqCst);
        let has_prev = frame > first;
        for (node, slot_node) in inner.nodes.iter().zip(state.nodes.iter()) {
            let cross = if has_prev { node.cross_in.len() as u32 } else { 0 };
            // Gates add 1 to `pending` for their `open_gate` call.
            slot_node.pending.store(node.preds + cross + node.is_gate() as u32, Relaxed);
            slot_node.done.store(false, Relaxed);
            slot_node.opened.store(!node.is_gate(), Relaxed);
            slot_node.delivered.iter().for_each(|d| d.store(false, Relaxed));
        }
        state.remaining.store(inner.nodes.len(), SeqCst);
        // Publishing `frame` makes the previous frame's `complete` start delivering cross edges here.
        state.frame.store(frame, SeqCst);
        for (index, node) in inner.nodes.iter().enumerate() {
            // Roots: no edges in this frame, and no cross edges (or no previous frame).
            if node.preds == 0 && node.cross_in.is_empty() && !node.is_gate() {
                inner.dispatch(slot, index as u32);
            } else if node.preds == 0 && !has_prev && !node.is_gate() {
                inner.dispatch(slot, index as u32);
            }
        }
        if has_prev {
            // Other side of the handshake in `complete`: deliver edges whose source already finished.
            let prev = &inner.slots[inner.slot_of(frame - 1)];
            for (index, node) in inner.nodes.iter().enumerate() {
                for (edge, &pred) in node.cross_in.iter().enumerate() {
                    if prev.nodes[pred as usize].done.load(SeqCst) && !state.nodes[index].delivered[edge].swap(true, AcqRel) {
                        inner.decrement(slot, index as u32);
                    }
                }
            }
        }
    }

    /// Opens `gate` for `frame`. Idempotent. The frame MUST already be kicked.
    pub fn open_gate(&self, frame: u64, gate: Gate) {
        let slot = self.inner.slot_of(frame);
        let state = &self.inner.slots[slot];
        assert_eq!(state.frame.load(Acquire), frame, "gate {} opened for a frame that is not in flight", self.inner.nodes[gate.0 as usize].name());
        if !state.nodes[gate.0 as usize].opened.swap(true, AcqRel) {
            self.inner.decrement(slot, gate.0);
        }
    }

    /// Opens every gate in every in-flight frame. Used on shutdown or error so slots can finish.
    pub fn open_all_gates(&self) {
        for state in self.inner.slots.iter() {
            let frame = state.frame.load(Acquire);
            if frame == NO_FRAME {
                continue;
            }
            for (index, node) in self.inner.nodes.iter().enumerate() {
                if node.is_gate() && !state.nodes[index].opened.swap(true, AcqRel) {
                    self.inner.decrement(self.inner.slot_of(frame), index as u32);
                }
            }
        }
    }

    pub fn wait_frame(&self, frame: u64) {
        let slot = self.inner.slot_of(frame);
        if self.inner.slots[slot].frame.load(Acquire) == frame {
            self.inner.wait_finished(slot);
        }
    }

    /// Blocks until `job` has completed in `frame`. Returns at once if the slot has
    /// already moved past `frame`. The frame MUST have been kicked.
    pub fn wait_job(&self, frame: u64, job: JobId) {
        let state = &self.inner.slots[self.inner.slot_of(frame)];
        state.watchers.fetch_add(1, SeqCst);
        let mut guard = state.lock.lock().unwrap();
        loop {
            let current = state.frame.load(SeqCst);
            assert!(current != NO_FRAME && current >= frame, "wait_job on a frame that was never kicked");
            if current > frame || state.nodes[job.0 as usize].done.load(SeqCst) {
                break;
            }
            guard = state.idle.wait(guard).unwrap();
        }
        drop(guard);
        state.watchers.fetch_sub(1, SeqCst);
    }

    /// Every slot's copy of `res`, for teardown. Waits for finished jobs to drop their graph handle.
    pub fn values_mut<T: 'static>(&mut self, res: FrameRes<T>) -> Vec<&mut T> {
        self.wait_idle();
        while Arc::strong_count(&self.inner) > 1 {
            std::thread::yield_now();
        }
        let inner = Arc::get_mut(&mut self.inner).expect("job graph still shared");
        inner.slots.iter_mut()
            .map(|slot| slot.values[res.index as usize].get_mut().downcast_mut::<T>().expect("frame resource has a different type"))
            .collect()
    }

    pub fn wait_idle(&self) {
        (0..self.inner.slots.len()).for_each(|slot| self.inner.wait_finished(slot));
    }

    /// Newest finished copy of `res`, without blocking. None until a frame has written it.
    pub fn latest<T: 'static>(&self, res: FrameRes<T>) -> Option<Latest<'_, T>> {
        self.inner.latest(res)
    }

    /// Errors and panics from jobs since the last call.
    pub fn take_errors(&self) -> Vec<anyhow::Error> {
        std::mem::take(&mut *self.inner.errors.lock().unwrap())
    }

    pub fn resource_name<T>(&self, res: FrameRes<T>) -> &str {
        &self.inner.resource_names[res.index as usize]
    }
}

impl Drop for JobGraph {
    fn drop(&mut self) {
        self.open_all_gates();
        self.wait_idle();
    }
}

/// What a job body gets. `read`/`write` hand out typed references and panic on undeclared
/// access. `borrows` tracks live guards (count > 0 = readers, -1 = writer) to catch a job
/// aliasing its own `&mut`.
/// Write access to one slot's frame resources during `kick_with`.
pub struct SlotInputs<'a> {
    values: &'a [UnsafeCell<Box<dyn Any + Send + Sync>>],
}

impl SlotInputs<'_> {
    pub fn get_mut<T: 'static>(&mut self, res: FrameRes<T>) -> &mut T {
        unsafe { (*self.values[res.index as usize].get()).downcast_mut::<T>() }.expect("frame resource has a different type")
    }
}

pub struct JobContext<'a> {
    inner: &'a Arc<Inner>,
    job: &'a Job,
    slot: usize,
    frame: u64,
    borrows: RefCell<Vec<(Key, i32)>>,
}

impl<'a> JobContext<'a> {
    pub fn frame(&self) -> u64 {
        self.frame
    }

    pub fn slot(&self) -> usize {
        self.slot
    }

    fn borrow(&self, key: Key, write: bool) {
        let mut borrows = self.borrows.borrow_mut();
        match borrows.iter_mut().find(|(k, _)| *k == key) {
            Some((_, count)) => {
                assert!(!write && *count >= 0, "job {} borrows a resource mutably twice, or reads it while writing", self.job.name);
                *count += 1;
            }
            None => borrows.push((key, if write { -1 } else { 1 })),
        }
    }

    fn release(&self, key: Key) {
        let mut borrows = self.borrows.borrow_mut();
        let at = borrows.iter().position(|(k, _)| *k == key).unwrap();
        let count = &mut borrows[at].1;
        *count = if *count < 0 { 0 } else { *count - 1 };
        if *count == 0 {
            borrows.swap_remove(at);
        }
    }

    // Raw pointer to the value. Safe to deref because the graph's edges order every access.
    fn pointer(&self, key: Key) -> *mut (dyn Any + Send + Sync) {
        match key {
            Key::Frame(index) => unsafe { &mut **self.inner.slots[self.slot].values[index as usize].get() as *mut _ },
            Key::Store(handle) => unsafe { self.inner.store().value_ptr(handle) },
        }
    }

    pub fn read<R: Access>(&self, resource: R) -> Read<'_, 'a, R::Value> {
        let key = resource.key().0;
        assert!(self.job.reads.contains(&key) || self.job.writes.contains(&key), "job {} reads a resource it did not declare", self.job.name);
        self.borrow(key, false);
        let value = unsafe { (*self.pointer(key)).downcast_ref::<R::Value>() }.expect("resource has a different type");
        Read { cx: self, key, value }
    }

    pub fn write<R: Access>(&self, resource: R) -> Write<'_, 'a, R::Value> {
        let key = resource.key().0;
        assert!(self.job.writes.contains(&key), "job {} writes a resource it did not declare", self.job.name);
        self.borrow(key, true);
        let value = unsafe { (*self.pointer(key)).downcast_mut::<R::Value>() }.expect("resource has a different type");
        Write { cx: self, key, value }
    }

    /// Same as `JobGraph::latest`: lets a job read results of earlier frames.
    pub fn latest<T: 'static>(&self, res: FrameRes<T>) -> Option<Latest<'_, T>> {
        self.inner.latest(res)
    }
}

/// Shared borrow from `JobContext::read`. Dropping it releases the borrow count.
pub struct Read<'c, 'a, T> {
    cx: &'c JobContext<'a>,
    key: Key,
    value: &'c T,
}

impl<T> Deref for Read<'_, '_, T> {
    type Target = T;
    fn deref(&self) -> &T { self.value }
}

impl<T> Drop for Read<'_, '_, T> {
    fn drop(&mut self) { self.cx.release(self.key) }
}

/// Exclusive borrow from `JobContext::write`.
pub struct Write<'c, 'a, T> {
    cx: &'c JobContext<'a>,
    key: Key,
    value: &'c mut T,
}

impl<T> Deref for Write<'_, '_, T> {
    type Target = T;
    fn deref(&self) -> &T { self.value }
}

impl<T> DerefMut for Write<'_, '_, T> {
    fn deref_mut(&mut self) -> &mut T { self.value }
}

impl<T> Drop for Write<'_, '_, T> {
    fn drop(&mut self) { self.cx.release(self.key) }
}

/// Pinned view of a slot's resource. Holding it stops that slot from being kicked, so keep it short.
pub struct Latest<'a, T> {
    slot: &'a Slot,
    value: &'a T,
    frame: u64,
}

impl<T> Latest<'_, T> {
    pub fn frame(&self) -> u64 {
        self.frame
    }
}

impl<T> Deref for Latest<'_, T> {
    type Target = T;
    fn deref(&self) -> &T { self.value }
}

impl<T> Drop for Latest<'_, T> {
    fn drop(&mut self) {
        if self.slot.pins.fetch_sub(1, SeqCst) == 1 {
            self.slot.notify();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    fn executor() -> Arc<Executor> {
        Executor::with_threads(4)
    }

    #[test]
    fn writer_runs_before_reader_in_one_frame() {
        let mut b = JobGraphBuilder::new();
        let value = b.frame_resource("value", || 0u64);
        let seen = Arc::new(AtomicU64::new(0));
        b.add_job(Job::new("write").writes(value), move |cx| {
            std::thread::sleep(Duration::from_millis(5));
            *cx.write(value) = cx.frame() + 100;
            Ok(())
        });
        let s = seen.clone();
        b.add_job(Job::new("read").reads(value), move |cx| {
            s.store(*cx.read(value), SeqCst);
            Ok(())
        });
        let graph = b.build(executor(), None, 2);
        for frame in 0..20 {
            graph.kick(frame);
            graph.wait_frame(frame);
            assert_eq!(seen.load(SeqCst), frame + 100);
        }
        assert!(graph.take_errors().is_empty());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn independent_jobs_run_in_parallel() {
        let mut b = JobGraphBuilder::new();
        let running = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        for i in 0..4 {
            let (running, peak) = (running.clone(), peak.clone());
            b.add_job(Job::new(&format!("job{i}")), move |_| {
                let now = running.fetch_add(1, SeqCst) + 1;
                peak.fetch_max(now, SeqCst);
                std::thread::sleep(Duration::from_millis(20));
                running.fetch_sub(1, SeqCst);
                Ok(())
            });
        }
        let graph = b.build(executor(), None, 2);
        graph.kick(0);
        graph.wait_frame(0);
        assert!(peak.load(SeqCst) >= 2, "peak {}", peak.load(SeqCst));
    }

    #[test]
    fn gated_job_waits_for_gate_and_slots_finish_independently() {
        let mut b = JobGraphBuilder::new();
        let gate = b.gate("gpu");
        let out = b.frame_resource("out", || 0u64);
        let ran = Arc::new(AtomicUsize::new(0));
        let r = ran.clone();
        b.add_job(Job::new("drain").after_gate(gate).writes(out), move |cx| {
            *cx.write(out) = cx.frame();
            r.fetch_add(1, SeqCst);
            Ok(())
        });
        let plain = Arc::new(AtomicUsize::new(0));
        let p = plain.clone();
        b.add_job(Job::new("plain"), move |_| {
            p.fetch_add(1, SeqCst);
            Ok(())
        });
        let graph = b.build(executor(), None, 2);
        graph.kick(0);
        graph.kick(1);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(plain.load(SeqCst), 2);
        assert_eq!(ran.load(SeqCst), 0);
        assert!(graph.latest(out).is_none());
        graph.open_gate(1, gate);
        graph.wait_frame(1);
        assert_eq!(*graph.latest(out).unwrap(), 1);
        graph.open_gate(0, gate);
        graph.wait_frame(0);
        graph.kick(2);
        assert_eq!(graph.latest(out).unwrap().frame(), 1);
        graph.open_gate(2, gate);
        graph.wait_idle();
        assert_eq!(*graph.latest(out).unwrap(), 2);
    }

    #[test]
    fn store_writes_are_ordered_across_frames() {
        let store = Arc::new(Store::new());
        let log = store.insert(Vec::<u64>::new());
        let mut b = JobGraphBuilder::new();
        let gate = b.gate("gpu");
        b.add_job(Job::new("append").after_gate(gate).writes(log), move |cx| {
            std::thread::sleep(Duration::from_millis(2));
            cx.write(log).push(cx.frame());
            Ok(())
        });
        let graph = b.build(executor(), Some(store.clone()), 2);
        graph.kick(0);
        graph.kick(1);
        graph.open_gate(1, gate);
        std::thread::sleep(Duration::from_millis(20));
        graph.open_gate(0, gate);
        graph.wait_idle();
        assert_eq!(*store.get_mut(log), vec![0, 1]);
    }

    #[test]
    fn main_thread_get_mut_does_not_wait_for_a_closed_gate() {
        let store = Arc::new(Store::new());
        let counter = store.insert(0u64);
        let mut b = JobGraphBuilder::new();
        let gate = b.gate("gpu");
        b.add_job(Job::new("bump").after_gate(gate).writes(counter), move |cx| {
            *cx.write(counter) += 10;
            Ok(())
        });
        let graph = b.build(executor(), Some(store.clone()), 2);
        graph.kick(0);
        *store.get_mut(counter) += 1;
        graph.open_gate(0, gate);
        graph.wait_idle();
        assert_eq!(*store.get_mut(counter), 11);
    }

    #[test]
    fn kick_with_inputs_and_wait_job() {
        let mut b = JobGraphBuilder::new();
        let input = b.frame_resource("input", || 0u64);
        let output = b.frame_resource("output", || 0u64);
        let gate = b.gate("never");
        let double = b.add_job(Job::new("double").reads(input).writes(output), move |cx| {
            std::thread::sleep(Duration::from_millis(2));
            *cx.write(output) = *cx.read(input) * 2;
            Ok(())
        });
        b.add_job(Job::new("gated").after_gate(gate), |_| Ok(()));
        let mut graph = b.build(executor(), None, 2);
        for frame in 0..6 {
            if frame >= 2 {
                graph.open_gate(frame - 2, gate);
            }
            graph.kick_with(frame, |slot| *slot.get_mut(input) = frame + 1);
            graph.wait_job(frame, double);
            assert_eq!(*graph.latest(output).unwrap(), (frame + 1) * 2);
        }
        graph.open_all_gates();
        let mut values: Vec<u64> = graph.values_mut(output).into_iter().map(|v| *v).collect();
        values.sort();
        assert_eq!(values, vec![10, 12]);
    }

    #[test]
    fn job_errors_and_panics_are_reported() {
        let mut b = JobGraphBuilder::new();
        b.add_job(Job::new("fails"), |_| Err(anyhow!("boom")));
        b.add_job(Job::new("panics"), |_| panic!("kaboom"));
        let graph = b.build(executor(), None, 2);
        graph.kick(0);
        graph.wait_frame(0);
        let errors: Vec<String> = graph.take_errors().iter().map(|e| format!("{e:#}")).collect();
        assert_eq!(errors.len(), 2);
        assert!(errors.iter().any(|e| e.contains("boom")));
        assert!(errors.iter().any(|e| e.contains("kaboom")));
    }

    #[test]
    fn undeclared_access_is_reported() {
        let mut b = JobGraphBuilder::new();
        let value = b.frame_resource("value", || 0u32);
        b.add_job(Job::new("sneaky"), move |cx| {
            let _ = cx.read(value);
            Ok(())
        });
        let graph = b.build(executor(), None, 2);
        graph.kick(0);
        graph.wait_frame(0);
        let errors: Vec<String> = graph.take_errors().iter().map(|e| format!("{e:#}")).collect();
        assert_eq!(errors.len(), 1);
        assert!(errors[0].contains("did not declare"), "{}", errors[0]);
    }

    #[test]
    fn latest_never_sees_a_slot_being_rewritten() {
        let mut b = JobGraphBuilder::new();
        let gate = b.gate("gpu");
        let data = b.frame_resource("data", || vec![0u64; 256]);
        b.add_job(Job::new("fill").after_gate(gate).writes(data), move |cx| {
            let frame = cx.frame();
            cx.write(data).iter_mut().for_each(|v| *v = frame);
            Ok(())
        });
        let graph = Arc::new(b.build(executor(), None, 2));
        let stop = Arc::new(AtomicBool::new(false));
        let reader = {
            let (graph, stop) = (graph.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut reads = 0u64;
                while !stop.load(SeqCst) {
                    if let Some(view) = graph.latest(data) {
                        let first = view[0];
                        assert!(view.iter().all(|&v| v == first), "torn read");
                        assert_eq!(first, view.frame());
                        reads += 1;
                    }
                }
                reads
            })
        };
        for frame in 0..500 {
            graph.kick(frame);
            graph.open_gate(frame, gate);
        }
        graph.wait_idle();
        stop.store(true, SeqCst);
        assert!(reader.join().unwrap() > 0);
    }
}
