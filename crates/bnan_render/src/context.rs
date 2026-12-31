use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use bnan_foundation::executor::{Executor, Priority};
use bnan_foundation::jobs::{Access as _, Res, Store, StoreMut};
use bnan_platform::gpuapi::api::{BufferHandle, Extent2D, Format, QueueKind, Sharing};
use bnan_platform::gpuapi::{Device, FRAMES_IN_FLIGHT};
use bnan_platform::input::Key;
use bnan_platform::window::{BnanWindow, WindowEvent};

use crate::frame_graph::{BufferDesc, BufferId, BufferSetId, FrameGraph, HostTrigger, ImageDesc, ImageId, ImageStreamId, Pass, PassId, StreamImage, SubgraphId, Trigger};

type EventCallback = Box<dyn FnMut(&mut Context, &WindowEvent) -> Result<()>>;
type FrameCallback = Box<dyn FnMut(&mut Context, f32) -> Result<()>>;

pub struct Context {
    graph: FrameGraph,
    store: Arc<Store>,
    executor: Arc<Executor>,
    gpu: Arc<Device>,
    window: BnanWindow,
    events: Vec<EventCallback>,
    frames: Vec<FrameCallback>,
    owned: Option<Vec<BufferId>>,
    quit: bool,
    last_frame: Instant,
    perf: (f32, u32),
}

impl Context {
    pub fn new(width: u32, height: u32) -> Result<Self> {
        let window = BnanWindow::new(width as i32, height as i32)?;
        let executor = Executor::new();
        let gpu = Arc::new(crate::create_device()?);
        let store = Arc::new(Store::new());
        let graph = FrameGraph::new(&window, gpu.clone(), executor.clone(), store.clone())?;
        Ok(Self {
            graph,
            store,
            executor,
            gpu,
            window,
            events: Vec::new(),
            frames: Vec::new(),
            owned: None,
            quit: false,
            last_frame: Instant::now(),
            perf: (0.0, 0),
        })
    }

    pub fn gpu(&self) -> &Arc<Device> { &self.gpu }

    pub fn executor(&self) -> &Arc<Executor> { &self.executor }

    pub fn window(&self) -> &BnanWindow { &self.window }

    pub fn extent(&self) -> Extent2D { self.graph.extent() }

    pub fn swapchain_format(&self) -> Format { self.graph.swapchain_format() }

    pub fn backbuffer(&self) -> ImageId { self.graph.backbuffer() }

    pub fn frame(&self) -> u64 { self.graph.frame() }

    pub fn graph(&mut self) -> &mut FrameGraph { &mut self.graph }

    pub fn image(&mut self, name: &str, desc: ImageDesc) -> Result<ImageId> {
        self.graph.image(name, desc)
    }

    pub fn persistent_image(&mut self, name: &str, desc: ImageDesc) -> Result<ImageId> {
        self.graph.persistent_image(name, desc)
    }

    pub fn buffer(&mut self, name: &str, desc: BufferDesc) -> Result<BufferId> {
        let buffer = self.graph.buffer(name, desc)?;
        Ok(self.own(buffer))
    }

    pub fn per_frame_buffer(&mut self, name: &str, desc: BufferDesc) -> Result<BufferId> {
        let buffer = self.graph.per_frame_buffer(name, desc)?;
        Ok(self.own(buffer))
    }

    pub fn import_buffer(&mut self, name: &str, buffer: BufferHandle) -> Result<BufferId> {
        let buffer = self.graph.import_buffer(name, buffer, Sharing::Concurrent)?;
        Ok(self.own(buffer))
    }

    pub fn import_per_frame_buffer(&mut self, name: &str, buffers: [BufferHandle; FRAMES_IN_FLIGHT]) -> Result<BufferId> {
        let buffer = self.graph.import_per_frame_buffer(name, buffers, Sharing::Concurrent)?;
        Ok(self.own(buffer))
    }

    pub fn buffer_set(&mut self, name: &str) -> BufferSetId {
        self.graph.buffer_set(name)
    }

    pub fn image_stream(&mut self, name: &str, provider: impl Fn(usize) -> Vec<StreamImage> + Send + Sync + 'static) -> ImageStreamId {
        self.graph.image_stream(name, provider)
    }

    fn own(&mut self, buffer: BufferId) -> BufferId {
        if let Some(owned) = &mut self.owned {
            owned.push(buffer);
        }
        buffer
    }

    pub fn system<T: Send + Sync + 'static>(&mut self, build: impl FnOnce(&mut Self) -> Result<T>) -> Result<Res<T>> {
        let outer = self.owned.replace(Vec::new());
        let built = build(self);
        let owned = std::mem::replace(&mut self.owned, outer).unwrap_or_default();
        let system = self.store.insert(built?);
        self.graph.set_owner(system.key(), owned);
        Ok(system)
    }

    pub fn get<T: 'static>(&self, system: Res<T>) -> StoreMut<'_, T> {
        self.store.get_mut(system)
    }

    pub fn add_pass(&mut self, pass: Pass) -> PassId {
        self.graph.add_pass(pass)
    }

    pub fn add_subgraph(&mut self, name: &str, family: QueueKind) -> Result<SubgraphId> {
        self.graph.add_subgraph(name, family)
    }

    pub fn subgraph(&mut self, sub: SubgraphId) -> Subgraph<'_> {
        Subgraph { graph: &mut self.graph, sub }
    }

    pub fn host_trigger(&mut self) -> Result<HostTrigger> {
        self.graph.host_trigger()
    }

    pub fn on_event(&mut self, callback: impl FnMut(&mut Context, &WindowEvent) -> Result<()> + 'static) {
        self.events.push(Box::new(callback));
    }

    pub fn on_key(&mut self, key: Key, mut callback: impl FnMut(&mut Context) -> Result<()> + 'static) {
        self.on_event(move |cx, event| match event {
            WindowEvent::KeyDown(k) if *k == key => callback(cx),
            _ => Ok(()),
        });
    }

    pub fn on_frame(&mut self, callback: impl FnMut(&mut Context, f32) -> Result<()> + 'static) {
        self.frames.push(Box::new(callback));
    }

    pub fn request_screenshot(&mut self) {
        self.graph.request_screenshot();
    }

    pub fn quit(&mut self) {
        self.quit = true;
    }

    pub fn load<T: Send + 'static>(&mut self, load: impl Future<Output = Result<T>> + Send + 'static) -> Result<T> {
        let mut task = self.executor.spawn(Priority::Background, load);
        loop {
            self.quit |= self.window.poll_events().contains(&WindowEvent::Quit);
            if let Some(result) = task.try_take() {
                return result;
            }
            std::thread::sleep(Duration::from_millis(16));
        }
    }

    pub fn pump(&mut self) -> Result<bool> {
        let events = self.window.poll_events();
        self.graph.wait()?;
        for event in &events {
            match *event {
                WindowEvent::Quit => self.quit = true,
                WindowEvent::Resized { width, height } => self.graph.resize(width, height)?,
                WindowEvent::KeyDown(Key::S) if self.window.is_key_down(Key::LCtrl) && self.window.is_key_down(Key::LShift) => self.graph.request_screenshot(),
                _ => {}
            }
            let mut callbacks = std::mem::take(&mut self.events);
            let result = callbacks.iter_mut().try_for_each(|callback| callback(self, event));
            callbacks.append(&mut self.events);
            self.events = callbacks;
            result?;
        }

        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32();
        self.last_frame = now;
        self.report(dt);
        let mut callbacks = std::mem::take(&mut self.frames);
        let result = callbacks.iter_mut().try_for_each(|callback| callback(self, dt));
        callbacks.append(&mut self.frames);
        self.frames = callbacks;
        result?;
        Ok(!self.quit)
    }

    pub fn execute(&mut self) -> Result<()> {
        self.graph.execute()
    }

    pub fn run(mut self) -> Result<()> {
        while self.pump()? {
            self.execute()?;
        }
        self.graph.wait()
    }

    fn report(&mut self, dt: f32) {
        self.perf = (self.perf.0 + dt, self.perf.1 + 1);
        if self.perf.0 >= 1.0 {
            let (total, frames) = self.perf;
            eprintln!("[perf] {:.2} ms  {:.0} fps", total / frames as f32 * 1000.0, frames as f32 / total);
            self.perf = (0.0, 0);
        }
    }
}

pub struct Subgraph<'a> {
    graph: &'a mut FrameGraph,
    sub: SubgraphId,
}

impl Subgraph<'_> {
    pub fn id(&self) -> SubgraphId {
        self.sub
    }

    pub fn add_pass(&mut self, pass: Pass) -> PassId {
        self.graph.add_pass_to(self.sub, pass)
    }

    pub fn trigger(&mut self, trigger: Trigger) -> Result<&mut Self> {
        self.graph.trigger(self.sub, trigger)?;
        Ok(self)
    }
}
