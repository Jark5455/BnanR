pub mod pass;
pub mod resource;
pub mod schedule;
mod screenshot;
pub mod state;
pub mod subgraph;
#[cfg(test)]
mod gpu_tests;

use std::collections::HashMap;
use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use anyhow::{anyhow, bail, Context as _, Result};
use bnan_foundation::executor::{Executor, Priority};
use bnan_foundation::jobs::{AccessKey, Store};

use bnan_platform::gpuapi::api::*;
use bnan_platform::gpuapi::{CommandAllocator, CommandList, Device, RecordedList, FRAMES_IN_FLIGHT};
use bnan_platform::window::BnanWindow;

pub use pass::{Attachment, HostRef, Pass, PassContext, Track};
pub use resource::{BufferDesc, BufferId, BufferSetId, GpuBuffer, ImageDesc, ImageId, ImageStreamId, SizePolicy, StreamImage, StreamProvider};
pub use subgraph::{HostTrigger, PassId, SubgraphId, Trigger};

use resource::{copies, copy_index, BufferBacking, ImageBacking, Physical};
use schedule::{CrossRelease, FrameSchedule, Lifetime, PassDecl, ResId, ResourceDecl, TaskDecl};
use state::{At, BarrierSpec, Lane, ResourceState};
use subgraph::{Cadence, Kicker};

pub const QUEUE_KINDS: [QueueKind; 3] = [QueueKind::Graphics, QueueKind::Compute, QueueKind::Transfer];

struct Resource {
    name: String,
    lifetime: Lifetime,
    physical: Physical,
}

pub struct GraphResources {
    gpu: Arc<Device>,
    queues: [Queue; 3],
    extent: Extent2D,
    resources: Vec<Resource>,
    images: Vec<ImageBacking>,
    buffers: Vec<BufferBacking>,
}

pub(crate) struct FrameInput {
    frame: u64,
    gpu_frame: u64,
    frame_time: f32,
    extent: Extent2D,
    backbuffer: Option<SwapchainImage>,
    screenshot: bool,
    slot: usize,
    iteration: u64,
    completed: Option<u64>,
}

struct Subgraph {
    name: String,
    lane: Lane,
    queue: Queue,
    timeline: TimelineHandle,
    next_value: u64,
    frame_allocators: Vec<CommandAllocator>,
    iter_allocators: Vec<CommandAllocator>,
    iter_values: [u64; FRAMES_IN_FLIGHT],
    trigger: Option<Trigger>,
    cadence: Cadence,
    iteration: u64,
}

pub(crate) struct Core {
    graph: GraphResources,
    passes: Vec<Pass>,
    pass_sub: Vec<usize>,
    subgraphs: Vec<Subgraph>,
    providers: Vec<StreamProvider>,
    owners: HashMap<AccessKey, Vec<ResId>>,
    states: Vec<ResourceState>,
    fresh: bool,
    poisoned: bool,
    screenshot: BufferId,
    capture_added: bool,
    frame_values: Vec<Vec<u64>>,
    last_frame: Option<u64>,
    last_gpu_frame: u64,
    completed: Option<u64>,
    extent: Extent2D,
    out_of_date: bool,
    error: Option<anyhow::Error>,
}

pub struct FrameGraph {
    gpu: Arc<Device>,
    executor: Arc<Executor>,
    store: Arc<Store>,
    core: Arc<Mutex<Core>>,
    kicker: Arc<Kicker>,
    window_extent: (u32, u32),
    swapchain: Option<SwapchainHandle>,
    swapchain_format: Format,
    extent: Extent2D,
    overlap: bool,
    pending: Option<Receiver<Result<()>>>,
    frame: u64,
    frame_time_reference: Instant,
    should_capture_screenshot: bool,
}

pub(crate) fn lock(core: &Mutex<Core>) -> MutexGuard<'_, Core> {
    core.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn screenshot_desc(extent: Extent2D) -> BufferDesc {
    BufferDesc::new(extent.width.max(1) as u64 * extent.height.max(1) as u64 * 4).readback()
}

fn create_subgraph(gpu: &Device, id: usize, name: &str, family: QueueKind) -> Result<Subgraph> {
    let queue = gpu.queue(family)?;
    let allocators = || (0..FRAMES_IN_FLIGHT).map(|_| gpu.create_command_allocator(queue)).collect::<Result<Vec<_>>>();
    Ok(Subgraph {
        name: name.to_string(),
        lane: Lane::new(id, family),
        queue,
        timeline: gpu.create_timeline(0)?,
        next_value: 0,
        frame_allocators: allocators()?,
        iter_allocators: allocators()?,
        iter_values: [0; FRAMES_IN_FLIGHT],
        trigger: None,
        cadence: if id == 0 { Cadence::FrameLocked } else { Cadence::Undecided },
        iteration: 0,
    })
}

impl FrameGraph {
    pub fn new(window: &BnanWindow, gpu: Arc<Device>, executor: Arc<Executor>, store: Arc<Store>) -> Result<Self> {
        let (width, height) = window.extent();
        let swapchain = gpu.create_swapchain(window, &SwapchainDesc {
            extent: Extent2D { width, height },
            present_mode: PresentMode::Mailbox,
            srgb: true,
        })?;
        let (format, extent) = gpu.swapchain_info(swapchain)?;
        Self::with_target(gpu, executor, store, Some(swapchain), format, extent)
    }

    pub fn headless(gpu: Arc<Device>, executor: Arc<Executor>, store: Arc<Store>, extent: Extent2D) -> Result<Self> {
        Self::with_target(gpu, executor, store, None, Format::R8G8B8A8Unorm, extent)
    }

    fn with_target(gpu: Arc<Device>, executor: Arc<Executor>, store: Arc<Store>, swapchain: Option<SwapchainHandle>, swapchain_format: Format, extent: Extent2D) -> Result<Self> {
        let queues = [gpu.queue(QUEUE_KINDS[0])?, gpu.queue(QUEUE_KINDS[1])?, gpu.queue(QUEUE_KINDS[2])?];
        let graph = GraphResources {
            gpu: gpu.clone(),
            queues,
            extent,
            resources: vec![Resource { name: "backbuffer".to_string(), lifetime: Lifetime::Swapchain, physical: Physical::Swapchain }],
            images: Vec::new(),
            buffers: Vec::new(),
        };
        let mut graph = graph;
        let backing = BufferBacking::new(&gpu, "screenshot", screenshot_desc(extent), copies(Lifetime::PerFrame))?;
        let screenshot = graph.add_buffer("screenshot", backing, Lifetime::PerFrame);
        let core = Core {
            graph,
            screenshot,
            capture_added: false,
            passes: Vec::new(),
            pass_sub: Vec::new(),
            subgraphs: vec![create_subgraph(&gpu, 0, "main", QueueKind::Graphics)?],
            providers: Vec::new(),
            owners: HashMap::new(),
            states: Vec::new(),
            fresh: true,
            poisoned: false,
            frame_values: vec![Vec::new(); FRAMES_IN_FLIGHT],
            last_frame: None,
            last_gpu_frame: 0,
            completed: None,
            extent,
            out_of_date: false,
            error: None,
        };
        let core = Arc::new(Mutex::new(core));
        let kicker = Kicker::new(Arc::downgrade(&core), executor.clone(), store.clone());
        Ok(Self {
            gpu,
            executor,
            store,
            core,
            kicker,
            window_extent: (extent.width, extent.height),
            swapchain,
            swapchain_format,
            extent,
            overlap: true,
            pending: None,
            frame: 0,
            frame_time_reference: Instant::now(),
            should_capture_screenshot: false,
        })
    }

    pub fn gpu(&self) -> &Arc<Device> { &self.gpu }

    pub fn store(&self) -> &Arc<Store> { &self.store }

    pub fn swapchain_format(&self) -> Format { self.swapchain_format }

    pub fn extent(&self) -> Extent2D { self.extent }

    pub fn frame(&self) -> u64 { self.frame }

    pub fn set_overlap(&mut self, overlap: bool) {
        self.overlap = overlap;
    }

    pub fn request_screenshot(&mut self) {
        self.should_capture_screenshot = true;
    }

    pub fn backbuffer(&self) -> ImageId {
        ImageId(ResId(0))
    }

    fn building(&self) -> MutexGuard<'_, Core> {
        assert!(self.frame == 0 && self.pending.is_none(), "resources, subgraphs and passes must be added before the first frame");
        lock(&self.core)
    }

    pub fn image(&mut self, name: &str, desc: ImageDesc) -> Result<ImageId> {
        self.building().graph.add_image(name, desc, Lifetime::Transient)
    }

    pub fn persistent_image(&mut self, name: &str, desc: ImageDesc) -> Result<ImageId> {
        self.building().graph.add_image(name, desc, Lifetime::Persistent)
    }

    pub fn history_image(&mut self, name: &str, desc: ImageDesc) -> Result<(ImageId, ImageId)> {
        let mut core = self.building();
        let graph = &mut core.graph;
        let (current, previous) = (ResId(graph.resources.len()), ResId(graph.resources.len() + 1));
        let mut backing = ImageBacking::new(&graph.gpu, name, desc, 2);
        backing.realize(&graph.gpu, graph.extent)?;
        graph.images.push(backing);
        let backing = graph.images.len() - 1;
        graph.add_resource(name, Lifetime::History { partner: previous }, Physical::Image { backing, offset: 0 });
        graph.add_resource(name, Lifetime::History { partner: current }, Physical::Image { backing, offset: 1 });
        Ok((ImageId(current), ImageId(previous)))
    }

    pub fn buffer(&mut self, name: &str, desc: BufferDesc) -> Result<BufferId> {
        let mut core = self.building();
        let backing = BufferBacking::new(&core.graph.gpu, name, desc, copies(Lifetime::Persistent))?;
        Ok(core.graph.add_buffer(name, backing, Lifetime::Persistent))
    }

    pub fn per_frame_buffer(&mut self, name: &str, desc: BufferDesc) -> Result<BufferId> {
        let mut core = self.building();
        let backing = BufferBacking::new(&core.graph.gpu, name, desc, copies(Lifetime::PerFrame))?;
        Ok(core.graph.add_buffer(name, backing, Lifetime::PerFrame))
    }

    pub fn import_buffer(&mut self, name: &str, buffer: BufferHandle, sharing: Sharing) -> Result<BufferId> {
        let mut core = self.building();
        let backing = BufferBacking::imported(&core.graph.gpu, name, &[buffer], sharing)?;
        Ok(core.graph.add_buffer(name, backing, Lifetime::Persistent))
    }

    pub fn import_per_frame_buffer(&mut self, name: &str, buffers: [BufferHandle; FRAMES_IN_FLIGHT], sharing: Sharing) -> Result<BufferId> {
        let mut core = self.building();
        let backing = BufferBacking::imported(&core.graph.gpu, name, &buffers, sharing)?;
        Ok(core.graph.add_buffer(name, backing, Lifetime::PerFrame))
    }

    pub fn buffer_set(&mut self, name: &str) -> BufferSetId {
        BufferSetId(self.building().graph.add_resource(name, Lifetime::Persistent, Physical::Virtual))
    }

    pub fn image_stream(&mut self, name: &str, provider: impl Fn(usize) -> Vec<StreamImage> + Send + Sync + 'static) -> ImageStreamId {
        let mut core = self.building();
        let stream = core.providers.len();
        core.providers.push(Box::new(provider));
        ImageStreamId(core.graph.add_resource(name, Lifetime::Stream, Physical::ImageStream { stream }))
    }

    pub fn main(&self) -> SubgraphId {
        SubgraphId(0)
    }

    pub fn add_subgraph(&mut self, name: &str, family: QueueKind) -> Result<SubgraphId> {
        let mut core = self.building();
        let id = core.subgraphs.len();
        let sub = create_subgraph(&self.gpu, id, name, family)?;
        core.subgraphs.push(sub);
        Ok(SubgraphId(id))
    }

    pub fn trigger(&mut self, sub: SubgraphId, trigger: Trigger) -> Result<()> {
        let mut core = self.building();
        if sub.0 == 0 {
            bail!("the main graph runs once per frame and cannot be triggered");
        }
        if core.subgraphs[sub.0].trigger.is_some() {
            bail!("{} already has a trigger", core.subgraphs[sub.0].name);
        }
        match &trigger {
            Trigger::After(pass) if pass.0 >= core.passes.len() => bail!("trigger pass {pass:?} does not exist"),
            Trigger::Subgraph(other) if other.0 >= core.subgraphs.len() => bail!("trigger subgraph {other:?} does not exist"),
            _ => {}
        }
        core.subgraphs[sub.0].trigger = Some(trigger.clone());
        let mut source = core.source(sub.0);
        for _ in 0..core.subgraphs.len() {
            match source {
                Some(s) if s == sub.0 => {
                    core.subgraphs[sub.0].trigger = None;
                    bail!("triggering {} this way forms a cycle", core.subgraphs[sub.0].name);
                }
                Some(s) => source = core.source(s),
                None => break,
            }
        }
        match &trigger {
            Trigger::After(_) => {}
            Trigger::Subgraph(_) | Trigger::Host(_) => core.subgraphs[sub.0].cadence = Cadence::FreeRunning,
        }
        if let Trigger::Host(host) = &trigger {
            host.subscribe(&self.kicker, sub.0);
        }
        Ok(())
    }

    pub fn host_trigger(&mut self) -> Result<HostTrigger> {
        HostTrigger::new(self.gpu.clone())
    }

    pub fn add_pass(&mut self, pass: Pass) -> PassId {
        self.add_pass_to(SubgraphId(0), pass)
    }

    pub fn add_pass_to(&mut self, sub: SubgraphId, pass: Pass) -> PassId {
        let mut core = self.building();
        assert!(sub.0 < core.subgraphs.len(), "unknown subgraph {sub:?}");
        core.passes.push(pass);
        core.pass_sub.push(sub.0);
        PassId(core.passes.len() - 1)
    }

    pub(crate) fn set_owner(&mut self, owner: AccessKey, buffers: Vec<BufferId>) {
        self.building().owners.entry(owner).or_default().extend(buffers.into_iter().map(|b| b.0));
    }

    pub fn wait(&mut self) -> Result<()> {
        let result = match self.pending.take() {
            Some(done) => done.recv().unwrap_or_else(|_| Err(anyhow!("a frame task panicked"))),
            None => Ok(()),
        };
        result?;
        match lock(&self.core).error.take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    pub fn wait_subgraphs(&mut self) -> Result<()> {
        self.wait()?;
        self.kicker.wait_idle();
        match lock(&self.core).error.take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    pub fn execute(&mut self) -> Result<()> {
        self.wait()?;
        let frame = self.frame;
        let slot = (frame % FRAMES_IN_FLIGHT as u64) as usize;
        {
            let mut core = lock(&self.core);
            if std::mem::take(&mut core.out_of_date) {
                drop(core);
                return self.recreate_swapchain();
            }
            let waits: Vec<(TimelineHandle, u64)> = core.frame_values[slot].iter().enumerate()
                .filter(|&(_, &value)| value > 0)
                .map(|(s, &value)| (core.subgraphs[s].timeline, value))
                .collect();
            drop(core);
            for (timeline, value) in waits {
                self.gpu.wait_timeline(timeline, value, u64::MAX)?;
            }
            let mut core = lock(&self.core);
            core.completed = frame.checked_sub(FRAMES_IN_FLIGHT as u64);
            for sub in &mut core.subgraphs {
                self.gpu.reset_command_allocator(&mut sub.frame_allocators[slot])?;
            }
        }

        let backbuffer = match self.swapchain {
            None => None,
            Some(swapchain) => match self.gpu.acquire(swapchain)? {
                AcquireResult::Acquired(image) => Some(image),
                AcquireResult::OutOfDate => return self.recreate_swapchain(),
            },
        };
        let gpu_frame = self.gpu.begin_frame();
        self.gpu.retire_frames(gpu_frame.saturating_sub(FRAMES_IN_FLIGHT as u64));

        if let Some(shot) = std::env::var_os("BNAN_AUTOSHOT") {
            if shot.to_string_lossy().parse::<u64>().ok() == Some(frame) {
                self.should_capture_screenshot = true;
            }
        }
        let frame_time = self.frame_time_reference.elapsed().as_nanos() as f32 / 1000.0;
        self.frame_time_reference = Instant::now();
        let screenshot = self.should_capture_screenshot && backbuffer.is_some();
        self.should_capture_screenshot &= !screenshot;

        let input = FrameInput { frame, gpu_frame, frame_time, extent: self.extent, backbuffer, screenshot, slot, iteration: frame, completed: None };
        let (core, store, kicker) = (self.core.clone(), self.store.clone(), self.kicker.clone());
        let (done, pending) = sync_channel(1);
        self.executor.run(Priority::Frame, move || {
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lock(&core).run_frame(&store, &kicker, input)));
            let result = run.unwrap_or_else(|panic| {
                lock(&core).poison(&kicker);
                Err(anyhow!("a frame task panicked: {}", subgraph::panic_message(&panic)))
            });
            done.send(result).ok();
        });
        self.pending = Some(pending);
        self.frame += 1;
        if !self.overlap {
            self.wait()?;
        }
        Ok(())
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        self.window_extent = (width, height);
        self.wait_subgraphs()?;
        self.gpu.wait_idle()?;
        match self.swapchain {
            Some(swapchain) => {
                self.gpu.resize_swapchain(swapchain, Extent2D { width, height })?;
                (self.swapchain_format, self.extent) = self.gpu.swapchain_info(swapchain)?;
            }
            None => self.extent = Extent2D { width, height },
        }
        let mut core = lock(&self.core);
        let core = &mut *core;
        core.graph.extent = self.extent;
        core.extent = self.extent;
        for backing in &mut core.graph.images {
            if !matches!(backing.desc.size, SizePolicy::Fixed(_)) {
                backing.realize(&self.gpu, self.extent)?;
            }
        }
        if let Physical::Buffer { backing } = core.graph.physical(core.screenshot.0) {
            core.graph.buffers[backing].destroy(&self.gpu);
            core.graph.buffers[backing] = BufferBacking::new(&self.gpu, "screenshot", screenshot_desc(self.extent), copies(Lifetime::PerFrame))?;
        }
        core.fresh = true;
        Ok(())
    }

    fn recreate_swapchain(&mut self) -> Result<()> {
        let (width, height) = self.window_extent;
        self.resize(width, height)
    }
}

impl Drop for FrameGraph {
    fn drop(&mut self) {
        self.wait().ok();
        self.kicker.close();
        self.kicker.wait_idle();
        self.gpu.wait_idle().ok();
        let mut core = lock(&self.core);
        core.passes.clear();
        for sub in core.subgraphs.drain(..) {
            for allocator in sub.frame_allocators.into_iter().chain(sub.iter_allocators) {
                self.gpu.destroy_command_allocator(allocator);
            }
            self.gpu.destroy_timeline(sub.timeline);
        }
        for backing in &mut core.graph.images {
            backing.destroy(&self.gpu);
        }
        for backing in &mut core.graph.buffers {
            backing.destroy(&self.gpu);
        }
        if let Some(swapchain) = self.swapchain {
            self.gpu.destroy_swapchain(swapchain);
        }
    }
}

#[derive(Clone, Copy)]
struct Pick {
    iteration: bool,
    slot: usize,
}

fn allocator(sub: &mut Subgraph, pick: Pick) -> &mut CommandAllocator {
    match pick.iteration {
        true => &mut sub.iter_allocators[pick.slot],
        false => &mut sub.frame_allocators[pick.slot],
    }
}

struct Recorded {
    kept: Vec<usize>,
    decls: Vec<PassDecl>,
    bodies: Vec<RecordedList>,
    streams: Vec<Vec<Option<Vec<StreamImage>>>>,
}

impl Core {
    fn included(&self, sub: usize) -> bool {
        self.subgraphs[sub].cadence != Cadence::FreeRunning
    }

    fn trigger_pass(&self, sub: usize) -> Option<usize> {
        match &self.subgraphs[sub].trigger {
            Some(Trigger::After(pass)) if self.included(self.pass_sub[pass.0]) => Some(pass.0),
            _ => None,
        }
    }

    fn frame_order(&self) -> Vec<(usize, Option<usize>)> {
        let mut order: Vec<(usize, Option<usize>)> = (0..self.passes.len())
            .filter(|&p| self.included(self.pass_sub[p]) && self.trigger_pass(self.pass_sub[p]).is_none())
            .map(|p| (p, None))
            .collect();
        let mut placed = vec![false; self.subgraphs.len()];
        loop {
            let mut progress = false;
            for sub in 0..self.subgraphs.len() {
                let Some(trigger) = self.trigger_pass(sub) else { continue };
                if placed[sub] || !self.included(sub) {
                    continue;
                }
                let Some(at) = order.iter().position(|&(p, _)| p == trigger) else { continue };
                let mut end = at + 1;
                while end < order.len() && order[end].1.is_some_and(|t| t == trigger) {
                    end += 1;
                }
                let passes: Vec<(usize, Option<usize>)> = (0..self.passes.len()).filter(|&p| self.pass_sub[p] == sub).map(|p| (p, Some(trigger))).collect();
                order.splice(end..end, passes);
                placed[sub] = true;
                progress = true;
            }
            if !progress {
                break;
            }
        }
        order
    }

    fn record(&mut self, store: &Store, order: &[usize], input: &FrameInput, pick: Pick) -> Result<Recorded> {
        let mut recorded = Recorded { kept: Vec::with_capacity(order.len()), decls: Vec::with_capacity(order.len()), bodies: Vec::with_capacity(order.len()), streams: Vec::with_capacity(order.len()) };
        for &p in order {
            let sub = self.pass_sub[p];
            let (lane, family) = (self.subgraphs[sub].lane, self.subgraphs[sub].lane.family);
            let cl = self.graph.gpu.begin_command_list_in(allocator(&mut self.subgraphs[sub], pick), input.gpu_frame)?;
            let mut streams: Vec<Option<Vec<StreamImage>>> = vec![None; self.providers.len()];
            let pass = &mut self.passes[p];
            let mut cx = PassContext::new(cl, &self.graph, store, &self.owners, input, &self.providers, &mut streams, family, &pass.name);
            let result = (pass.record)(&mut cx);
            let (cl, uses, stages) = cx.finish();
            result.with_context(|| format!("pass {}", pass.name))?;
            if stages.is_empty() && uses.is_empty() {
                continue;
            }
            recorded.kept.push(p);
            recorded.bodies.push(cl.finish());
            recorded.decls.push(PassDecl { lane, uses, stages, after: Vec::new() });
            recorded.streams.push(streams);
        }
        Ok(recorded)
    }

    fn check_free_running(&self, sub: usize, decls: &[PassDecl], order: &[usize]) -> Result<()> {
        for (decl, &p) in decls.iter().zip(order) {
            for (res, _) in &decl.uses {
                let resource = &self.graph.resources[res.0];
                if !matches!(resource.lifetime, Lifetime::Persistent | Lifetime::Stream) {
                    bail!("{} runs on its own cadence but pass {} uses {}, which lives for one frame", self.subgraphs[sub].name, self.passes[p].name, resource.name);
                }
            }
        }
        Ok(())
    }

    fn classify(&mut self, decls: &[PassDecl], order: &[usize]) {
        loop {
            let mut changed = false;
            for sub in 1..self.subgraphs.len() {
                if self.subgraphs[sub].cadence != Cadence::Undecided {
                    continue;
                }
                let Some(source) = self.source(sub) else {
                    self.subgraphs[sub].cadence = Cadence::FrameLocked;
                    changed = true;
                    continue;
                };
                if self.subgraphs[source].cadence != Cadence::FrameLocked {
                    continue;
                }
                let mut kept = order.iter().zip(decls).filter(|(p, _)| self.pass_sub[**p] == sub).peekable();
                if kept.peek().is_none() {
                    continue;
                }
                let free = kept.all(|(_, decl)| {
                    decl.uses.iter().all(|(res, _)| matches!(self.graph.resources[res.0].lifetime, Lifetime::Persistent | Lifetime::Stream))
                });
                self.subgraphs[sub].cadence = if free { Cadence::FreeRunning } else { Cadence::FrameLocked };
                changed = true;
            }
            if !changed {
                break;
            }
        }
    }

    fn emit_lists(&mut self, schedule: &FrameSchedule, recorded: Recorded, input: &FrameInput, pick: Pick) -> Result<Vec<Vec<RecordedList>>> {
        let mut lists: Vec<Vec<RecordedList>> = Vec::with_capacity(recorded.bodies.len());
        for ((scheduled, body), streams) in schedule.passes.iter().zip(recorded.bodies).zip(&recorded.streams) {
            let lane = scheduled.lane.id;
            let mut group = Vec::with_capacity(3);
            if !scheduled.acquires.is_empty() || !scheduled.barriers.is_empty() {
                let mut cl = self.graph.gpu.begin_command_list_in(allocator(&mut self.subgraphs[lane], pick), input.gpu_frame)?;
                self.graph.emit(&mut cl, &scheduled.acquires, input, streams);
                self.graph.emit(&mut cl, &scheduled.barriers, input, streams);
                group.push(cl.finish());
            }
            group.push(body);
            if !scheduled.post_barriers.is_empty() {
                let mut cl = self.graph.gpu.begin_command_list_in(allocator(&mut self.subgraphs[lane], pick), input.gpu_frame)?;
                self.graph.emit(&mut cl, &scheduled.post_barriers, input, streams);
                group.push(cl.finish());
            }
            lists.push(group);
        }
        Ok(lists)
    }

    fn submit_releases(&mut self, releases: Vec<CrossRelease>, input: &FrameInput) -> Result<HashMap<usize, u64>> {
        let mut bumps = HashMap::new();
        let slot = self.last_frame.map(|f| (f % FRAMES_IN_FLIGHT as u64) as usize).unwrap_or(input.slot);
        let mut lanes: Vec<usize> = releases.iter().map(|(by, _, _)| by.lane.id).collect();
        lanes.sort_unstable();
        lanes.dedup();
        for lane in lanes {
            let barriers: Vec<(ResId, BarrierSpec)> = releases.iter().filter(|(by, _, _)| by.lane.id == lane).map(|&(_, res, b)| (res, b)).collect();
            let stages = barriers.iter().fold(Stages::empty(), |s, (_, b)| s | b.src.stages);
            let sub = &mut self.subgraphs[lane];
            let mut cl = self.graph.gpu.begin_command_list_in(&mut sub.frame_allocators[slot], input.gpu_frame)?;
            self.graph.emit(&mut cl, &barriers, input, &[]);
            sub.next_value += 1;
            let value = sub.next_value;
            let signals = [TimelinePoint { timeline: sub.timeline, value, stages }];
            self.graph.gpu.submit_recorded(sub.queue, vec![cl.finish()], &SubmitDesc { waits: &[], signals: &signals, wait_acquire: None, signal_present: None })?;
            bumps.insert(lane, value);
            self.attribute(slot, lane, value);
        }
        Ok(bumps)
    }

    fn attribute(&mut self, slot: usize, lane: usize, value: u64) {
        let values = &mut self.frame_values[slot];
        if values.len() <= lane {
            values.resize(self.subgraphs.len(), 0);
        }
        values[lane] = values[lane].max(value);
    }

    fn submit(&mut self, schedule: &FrameSchedule, lists: Vec<Vec<RecordedList>>, backbuffer: Option<&SwapchainImage>, external: Option<TimelinePoint>, bumps: &HashMap<usize, u64>) -> Result<Vec<u64>> {
        let mut lists: Vec<Option<Vec<RecordedList>>> = lists.into_iter().map(Some).collect();
        let mut values = vec![0u64; lists.len()];
        for (n, submission) in schedule.submissions.iter().enumerate() {
            let mut waits: Vec<TimelinePoint> = Vec::new();
            let mut add = |timeline: TimelineHandle, value: u64, stages: Stages| {
                if value == 0 {
                    return;
                }
                match waits.iter_mut().find(|w| w.timeline == timeline) {
                    Some(w) => {
                        w.value = w.value.max(value);
                        w.stages |= stages;
                    }
                    None => waits.push(TimelinePoint { timeline, value, stages }),
                }
            };
            if n == 0 {
                if let Some(point) = external {
                    add(point.timeline, point.value, point.stages);
                }
            }
            for &p in &submission.passes {
                for &(on, stages) in &schedule.passes[p].waits {
                    let timeline = self.subgraphs[on.lane.id].timeline;
                    let value = match on.at {
                        At::Pass(index) => values[index],
                        At::Done(value) => value.max(bumps.get(&on.lane.id).copied().unwrap_or(0)),
                    };
                    add(timeline, value, stages);
                }
            }
            let sub = &mut self.subgraphs[submission.lane.id];
            sub.next_value += 1;
            for &p in &submission.passes {
                values[p] = sub.next_value;
            }
            let signals = [TimelinePoint { timeline: sub.timeline, value: sub.next_value, stages: submission.signal }];
            let acquire = submission.passes.iter().find_map(|&p| schedule.passes[p].acquire);
            let present = submission.passes.iter().find_map(|&p| schedule.passes[p].present);
            let batch = submission.passes.iter().flat_map(|&p| lists[p].take().unwrap()).collect();
            self.graph.gpu.submit_recorded(sub.queue, batch, &SubmitDesc {
                waits: &waits,
                signals: &signals,
                wait_acquire: acquire.map(|stages| (*backbuffer.unwrap(), stages)),
                signal_present: present.map(|stages| (*backbuffer.unwrap(), stages)),
            })?;
        }
        Ok(values)
    }

    fn seal(&mut self, schedule: &FrameSchedule, values: &[u64]) -> HashMap<usize, u64> {
        let mut last: HashMap<usize, u64> = HashMap::new();
        for (pass, &value) in schedule.passes.iter().zip(values) {
            let entry = last.entry(pass.lane.id).or_insert(0);
            *entry = (*entry).max(value);
        }
        schedule::seal(&mut self.states, |lane| last.get(&lane.id).copied().unwrap_or(0));
        last
    }

    pub(crate) fn poison(&mut self, kicker: &Kicker) {
        self.poisoned = true;
        kicker.close();
    }

    fn run_frame(&mut self, store: &Store, kicker: &Kicker, input: FrameInput) -> Result<()> {
        if self.poisoned {
            bail!("the frame graph stopped after an earlier error");
        }
        let result = self.frame_batch(store, kicker, input);
        if result.is_err() {
            self.poison(kicker);
        }
        result
    }

    fn frame_batch(&mut self, store: &Store, kicker: &Kicker, input: FrameInput) -> Result<()> {
        let slot = input.slot;
        if !self.capture_added {
            let target = self.screenshot;
            self.passes.push(Pass::new("screenshot", move |cx| match cx.screenshot() {
                true => cx.copy_image_to_buffer(cx.backbuffer(), target),
                false => Ok(()),
            }));
            self.pass_sub.push(0);
            self.capture_added = true;
        }
        self.follow_free_sources();
        let placed = self.frame_order();
        let order: Vec<usize> = placed.iter().map(|&(p, _)| p).collect();
        let pick = Pick { iteration: false, slot };
        let free_before: Vec<bool> = self.subgraphs.iter().map(|s| s.cadence == Cadence::FreeRunning).collect();
        let mut input = input;
        input.completed = self.completed;
        let mut recorded = self.record(store, &order, &input, pick)?;
        let placed: Vec<(usize, Option<usize>)> = placed.into_iter().filter(|(p, _)| recorded.kept.contains(p)).collect();
        let order = recorded.kept.clone();
        for (i, &(_, trigger)) in placed.iter().enumerate() {
            let Some(trigger) = trigger else { continue };
            let first_of_sub = i == 0 || placed[i - 1].1 != Some(trigger) || self.pass_sub[placed[i - 1].0] != self.pass_sub[placed[i].0];
            if let (true, Some(at)) = (first_of_sub, order.iter().position(|&p| p == trigger)) {
                recorded.decls[i].after.push(at);
            }
        }

        let resources = self.graph.decls();
        let begin = !self.states.is_empty();
        if self.fresh {
            let mut states = schedule::initial_states(&resources);
            for (i, state) in states.iter_mut().enumerate().take(self.states.len()) {
                if self.graph.survives_resize(ResId(i)) {
                    *state = self.states[i].clone();
                }
            }
            self.states = states;
        }
        let readbacks = TaskDecl { reads: self.graph.readbacks() };
        let (schedule, releases) = schedule::schedule_batch(&resources, &recorded.decls, &[readbacks], &mut self.states, begin);
        self.fresh = false;
        if input.backbuffer.is_some() && !schedule.passes.iter().any(|p| p.present.is_some()) {
            bail!("no pass wrote the backbuffer in frame {}", input.frame);
        }
        let decls = std::mem::take(&mut recorded.decls);
        let bumps = self.submit_releases(releases, &input)?;
        let lists = self.emit_lists(&schedule, recorded, &input, pick)?;
        let values = self.submit(&schedule, lists, input.backbuffer.as_ref(), None, &bumps)?;
        let last = self.seal(&schedule, &values);
        self.frame_values[slot] = vec![0; self.subgraphs.len()];
        for (&lane, &value) in &last {
            self.attribute(slot, lane, value);
        }
        for (&lane, &value) in &bumps {
            self.attribute(slot, lane, value);
        }
        for sub in 1..self.subgraphs.len() {
            if self.subgraphs[sub].cadence == Cadence::FrameLocked || self.subgraphs[sub].cadence == Cadence::Undecided {
                if order.iter().any(|&p| self.pass_sub[p] == sub) {
                    let s = &mut self.subgraphs[sub];
                    s.iter_values[slot] = s.next_value;
                    s.iteration += 1;
                }
            }
        }
        self.classify(&decls, &order);
        self.last_frame = Some(input.frame);
        self.last_gpu_frame = input.gpu_frame;

        if let Some(backbuffer) = input.backbuffer {
            let graphics = self.graph.queues[QueueKind::Graphics as usize];
            if input.screenshot {
                if let Err(e) = self.save_screenshot(&last, input.frame, &backbuffer) {
                    eprintln!("[screenshot] failed: {e:#}");
                }
            }
            if self.graph.gpu.present(graphics, backbuffer)? {
                self.out_of_date = true;
            }
        }

        for sub in 1..self.subgraphs.len() {
            if !free_before[sub] || self.subgraphs[sub].cadence != Cadence::FreeRunning {
                continue;
            }
            let Some(source) = self.source(sub) else { continue };
            if self.subgraphs[source].cadence == Cadence::FreeRunning {
                continue;
            }
            if let Some(point) = self.trigger_point(sub, source, &order, &values) {
                kicker.kick(sub, point);
            }
        }
        kicker.start();
        Ok(())
    }

    fn save_screenshot(&self, last: &HashMap<usize, u64>, frame: u64, backbuffer: &SwapchainImage) -> Result<()> {
        for (&lane, &value) in last {
            self.graph.gpu.wait_timeline(self.subgraphs[lane].timeline, value, u64::MAX)?;
        }
        let extent = backbuffer.extent;
        let mut data = vec![0u8; extent.width as usize * extent.height as usize * 4];
        self.graph.gpu.read_buffer(self.graph.gpu_buffer(self.screenshot, frame).buffer, 0, &mut data)?;
        screenshot::save(extent, backbuffer.format, data)
    }

    pub(crate) fn source(&self, sub: usize) -> Option<usize> {
        match &self.subgraphs[sub].trigger {
            Some(Trigger::After(pass)) => Some(self.pass_sub[pass.0]),
            Some(Trigger::Subgraph(other)) => Some(other.0),
            _ => None,
        }
    }

    fn trigger_point(&self, sub: usize, source: usize, order: &[usize], values: &[u64]) -> Option<TimelinePoint> {
        let lane = &self.subgraphs[source];
        let value = match &self.subgraphs[sub].trigger {
            Some(Trigger::After(pass)) => order.iter().position(|&p| p == pass.0).map_or(lane.next_value, |i| values[i]),
            Some(Trigger::Subgraph(_)) => order.iter().zip(values).filter(|(p, _)| self.pass_sub[**p] == source).map(|(_, &v)| v).max().unwrap_or(lane.next_value),
            _ => return None,
        };
        Some(TimelinePoint { timeline: lane.timeline, value, stages: Stages::empty() })
    }

    fn follow_free_sources(&mut self) {
        loop {
            let mut changed = false;
            for sub in 1..self.subgraphs.len() {
                if self.subgraphs[sub].cadence != Cadence::Undecided {
                    continue;
                }
                if self.source(sub).is_some_and(|s| self.subgraphs[s].cadence == Cadence::FreeRunning) {
                    self.subgraphs[sub].cadence = Cadence::FreeRunning;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    pub(crate) fn iteration_wait(&self, sub: usize) -> (TimelineHandle, u64) {
        let s = &self.subgraphs[sub];
        (s.timeline, s.iter_values[(s.iteration % FRAMES_IN_FLIGHT as u64) as usize])
    }

    pub(crate) fn run_iteration(&mut self, store: &Store, kicker: &Kicker, sub: usize, trigger: TimelinePoint) -> Result<()> {
        if self.poisoned {
            bail!("the frame graph stopped after an earlier error");
        }
        self.iteration_batch(store, kicker, sub, trigger)
    }

    fn iteration_batch(&mut self, store: &Store, kicker: &Kicker, sub: usize, trigger: TimelinePoint) -> Result<()> {
        let iteration = self.subgraphs[sub].iteration;
        let slot = (iteration % FRAMES_IN_FLIGHT as u64) as usize;
        self.graph.gpu.reset_command_allocator(&mut self.subgraphs[sub].iter_allocators[slot])?;
        let order: Vec<usize> = (0..self.passes.len()).filter(|&p| self.pass_sub[p] == sub).collect();
        let input = FrameInput {
            frame: self.last_frame.map_or(0, |f| f + 1),
            gpu_frame: self.last_gpu_frame,
            frame_time: 0.0,
            extent: self.extent,
            backbuffer: None,
            screenshot: false,
            slot,
            iteration,
            completed: self.completed,
        };
        let pick = Pick { iteration: true, slot };
        let recorded = self.record(store, &order, &input, pick)?;
        let order = recorded.kept.clone();
        self.check_free_running(sub, &recorded.decls, &order)?;
        if order.is_empty() {
            let s = &mut self.subgraphs[sub];
            s.iter_values[slot] = s.next_value;
            s.iteration += 1;
            self.kick_dependents(kicker, sub, &[], &[]);
            return Ok(());
        }
        let resources = self.graph.decls();
        let (schedule, releases) = schedule::schedule_batch(&resources, &recorded.decls, &[], &mut self.states, false);
        let bumps = self.submit_releases(releases, &input)?;
        let lists = self.emit_lists(&schedule, recorded, &input, pick)?;
        let stages = schedule.passes.iter().fold(Stages::empty(), |s, p| s | p.work);
        let external = TimelinePoint { stages: if stages.is_empty() { Stages::COPY } else { stages }, ..trigger };
        let values = self.submit(&schedule, lists, None, Some(external), &bumps)?;
        let last = self.seal(&schedule, &values);
        let frame_slot = self.last_frame.map_or(0, |f| (f % FRAMES_IN_FLIGHT as u64) as usize);
        for (&lane, &value) in last.iter().chain(&bumps) {
            self.attribute(frame_slot, lane, value);
        }
        let s = &mut self.subgraphs[sub];
        s.iter_values[slot] = s.next_value;
        s.iteration += 1;
        self.kick_dependents(kicker, sub, &order, &values);
        Ok(())
    }

    fn kick_dependents(&self, kicker: &Kicker, sub: usize, order: &[usize], values: &[u64]) {
        for other in 1..self.subgraphs.len() {
            if self.source(other) != Some(sub) {
                continue;
            }
            if let Some(point) = self.trigger_point(other, sub, order, values) {
                kicker.kick(other, point);
            }
        }
    }

    pub(crate) fn fail(&mut self, error: anyhow::Error) {
        if self.error.is_none() {
            self.error = Some(error);
        }
    }
}

impl GraphResources {
    fn add_resource(&mut self, name: &str, lifetime: Lifetime, physical: Physical) -> ResId {
        self.resources.push(Resource { name: name.to_string(), lifetime, physical });
        ResId(self.resources.len() - 1)
    }

    fn add_image(&mut self, name: &str, desc: ImageDesc, lifetime: Lifetime) -> Result<ImageId> {
        let mut backing = ImageBacking::new(&self.gpu, name, desc, copies(lifetime));
        backing.realize(&self.gpu, self.extent)?;
        self.images.push(backing);
        let backing = self.images.len() - 1;
        Ok(ImageId(self.add_resource(name, lifetime, Physical::Image { backing, offset: 0 })))
    }

    fn add_buffer(&mut self, name: &str, backing: BufferBacking, lifetime: Lifetime) -> BufferId {
        self.buffers.push(backing);
        let backing = self.buffers.len() - 1;
        BufferId(self.add_resource(name, lifetime, Physical::Buffer { backing }))
    }

    pub fn extent(&self) -> Extent2D {
        self.extent
    }

    fn survives_resize(&self, res: ResId) -> bool {
        match self.resources[res.0].physical {
            Physical::Buffer { .. } | Physical::Virtual | Physical::ImageStream { .. } => true,
            Physical::Image { backing, .. } => matches!(self.images[backing].desc.size, SizePolicy::Fixed(_)),
            Physical::Swapchain => false,
        }
    }

    pub(crate) fn physical(&self, res: ResId) -> Physical {
        self.resources[res.0].physical
    }

    pub(crate) fn resource_name(&self, res: ResId) -> &str {
        &self.resources[res.0].name
    }

    fn decls(&self) -> Vec<ResourceDecl> {
        self.resources.iter().map(|r| ResourceDecl {
            lifetime: r.lifetime,
            initial_layout: match r.physical {
                Physical::Buffer { .. } | Physical::Virtual => None,
                _ => Some(ImageLayout::Undefined),
            },
            sharing: match r.physical {
                Physical::Buffer { backing } => self.buffers[backing].sharing,
                Physical::Virtual | Physical::ImageStream { .. } => Sharing::Concurrent,
                _ => Sharing::Exclusive,
            },
        }).collect()
    }

    fn readbacks(&self) -> Vec<ResId> {
        self.resources.iter().enumerate().filter(|(_, r)| match r.physical {
            Physical::Buffer { backing } => r.lifetime == Lifetime::PerFrame && self.buffers[backing].memory == MemoryLocation::GpuToCpu,
            _ => false,
        }).map(|(i, _)| ResId(i)).collect()
    }

    fn copy(&self, res: ResId, frame: u64) -> (Physical, usize) {
        let resource = &self.resources[res.0];
        let offset = match resource.physical {
            Physical::Image { offset, .. } => offset,
            _ => 0,
        };
        (resource.physical, copy_index(resource.lifetime, offset, frame))
    }

    pub(crate) fn image_handle(&self, image: ImageId, frame: u64, backbuffer: Option<&SwapchainImage>) -> ImageHandle {
        match self.copy(image.0, frame) {
            (Physical::Image { backing, .. }, copy) => self.images[backing].images[copy],
            (Physical::Swapchain, _) => backbuffer.expect("this frame has no backbuffer").image,
            _ => panic!("{} is not an image", self.resources[image.0.0].name),
        }
    }

    pub(crate) fn image_extent(&self, image: ImageId, input: &FrameInput) -> Extent2D {
        match self.copy(image.0, input.frame) {
            (Physical::Image { backing, .. }, _) => self.images[backing].extent,
            _ => input.backbuffer.as_ref().expect("this frame has no backbuffer").extent,
        }
    }

    fn image_backing(&self, image: ImageId, frame: u64) -> (&ImageBacking, usize) {
        match self.copy(image.0, frame) {
            (Physical::Image { backing, .. }, copy) => (&self.images[backing], copy),
            _ => panic!("{} has no descriptors", self.resources[image.0.0].name),
        }
    }

    pub fn sampled_index(&self, image: ImageId, frame: u64) -> ResourceIndex {
        let (backing, copy) = self.image_backing(image, frame);
        backing.sampled[copy].unwrap_or_else(|| panic!("{}: its format cannot be sampled", backing.name))
    }

    pub fn storage_index(&self, image: ImageId, frame: u64) -> ResourceIndex {
        let (backing, copy) = self.image_backing(image, frame);
        backing.storage[copy].unwrap_or_else(|| panic!("{}: its format cannot be a storage image", backing.name))
    }

    pub fn gpu_buffer(&self, buffer: BufferId, frame: u64) -> GpuBuffer {
        match self.copy(buffer.0, frame) {
            (Physical::Buffer { backing }, copy) => self.buffers[backing].copies[copy],
            _ => panic!("{} is not a buffer", self.resources[buffer.0.0].name),
        }
    }

    pub(crate) fn emit(&self, cl: &mut CommandList, barriers: &[(ResId, BarrierSpec)], input: &FrameInput, streams: &[Option<Vec<StreamImage>>]) {
        let (frame, backbuffer) = (input.frame, input.backbuffer.as_ref());
        let mut memory: Option<MemoryBarrier> = None;
        let mut images = Vec::new();
        let mut buffers = Vec::new();
        let mut merge = |b: &BarrierSpec| {
            let m = memory.get_or_insert(MemoryBarrier { src: Access::NONE, dst: Access::NONE });
            m.src = Access::new(m.src.stages | b.src.stages, m.src.access | b.src.access);
            m.dst = Access::new(m.dst.stages | b.dst.stages, m.dst.access | b.dst.access);
        };
        for &(res, b) in barriers {
            let queue_transfer = b.transfer.map(|(src, dst)| QueueTransfer { src: self.queues[src as usize], dst: self.queues[dst as usize] });
            match self.resources[res.0].physical {
                Physical::Virtual => merge(&b),
                Physical::Buffer { .. } if queue_transfer.is_none() => merge(&b),
                Physical::Buffer { .. } => buffers.push(BufferBarrier {
                    buffer: self.gpu_buffer(BufferId(res), frame).buffer,
                    offset: 0,
                    size: None,
                    src: b.src,
                    dst: b.dst,
                    queue_transfer,
                }),
                Physical::ImageStream { stream } => images.extend(streams.get(stream).into_iter().flatten().flatten().map(|s| ImageBarrier {
                    image: s.image,
                    range: s.range,
                    src: b.src,
                    dst: b.dst,
                    old_layout: b.old_layout.unwrap_or(ImageLayout::Undefined),
                    new_layout: b.new_layout.unwrap_or(ImageLayout::Undefined),
                    queue_transfer,
                })),
                Physical::Image { .. } | Physical::Swapchain => images.push(ImageBarrier {
                    image: self.image_handle(ImageId(res), frame, backbuffer),
                    range: SubresourceRange::ALL,
                    src: b.src,
                    dst: b.dst,
                    old_layout: b.old_layout.unwrap_or(ImageLayout::Undefined),
                    new_layout: b.new_layout.unwrap_or(ImageLayout::Undefined),
                    queue_transfer,
                }),
            }
        }
        let memory: Vec<MemoryBarrier> = memory.into_iter().collect();
        if !memory.is_empty() || !buffers.is_empty() || !images.is_empty() {
            cl.barriers(&memory, &buffers, &images);
        }
    }

    pub(crate) fn view_of(&self, image: ImageId, frame: u64, backbuffer: Option<&SwapchainImage>) -> (AttachmentViewHandle, Extent2D) {
        match self.copy(image.0, frame) {
            (Physical::Image { backing, .. }, copy) => (self.images[backing].views[copy], self.images[backing].extent),
            _ => {
                let backbuffer = backbuffer.expect("this frame has no backbuffer");
                (backbuffer.view, backbuffer.extent)
            }
        }
    }
}
