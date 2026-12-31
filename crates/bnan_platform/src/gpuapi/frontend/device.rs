use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, bail, Result};

use crate::gpuapi::api::*;
use crate::gpuapi::backend::{Backend, BackendResourceDescriptor, BackendSubmit, BackendSwapchainImages, HeapKind};
use crate::gpuapi::frontend::command_list::{CommandAllocator, CommandList, RecordedList};
use crate::gpuapi::frontend::heap::DescriptorHeaps;
use bnan_foundation::pool::Pool;
use crate::gpuapi::frontend::transient::{TransientHeap, TRANSIENT_CAPACITY, TRANSIENT_USAGE};
use crate::gpuapi::FRAMES_IN_FLIGHT;
use crate::window::BnanWindow;

const DEFAULT_RESOURCE_CAPACITY: u32 = 65_536;
const DEFAULT_SAMPLER_CAPACITY: u32 = 4_096;

pub(crate) struct BufferEntry<B: Backend> {
    pub raw: B::Buffer,
    pub size: u64,
    pub memory: MemoryLocation,
}

pub(crate) struct ImageEntry<B: Backend> {
    pub raw: B::Image,
    pub format: Format,
    pub extent: Extent3D,
}

pub(crate) struct ViewEntry<B: Backend> {
    pub raw: B::AttachmentView,
}

struct SwapchainEntry<B: Backend> {
    raw: B::Swapchain,
    images: Vec<ImageHandle>,
    views: Vec<AttachmentViewHandle>,
    format: Format,
    extent: Extent2D,
}

/// An object waiting in the `DestroyQueue`.
enum PendingDestroy<B: Backend> {
    Buffer(B::Buffer),
    Image(B::Image),
    AttachmentView(B::AttachmentView),
    Pipeline(B::Pipeline),
    Timeline(B::Timeline),
    CommandAllocator(B::CommandAllocator),
    MemoryPool(Arc<B::MemoryPool>),
    ResourceSlot(u32),
    SamplerSlot(u32),
}

impl<B: Backend> PendingDestroy<B> {
    /// Views before images, allocations before their pools.
    fn order(&self) -> u8 {
        match self {
            PendingDestroy::ResourceSlot(_) | PendingDestroy::SamplerSlot(_) => 0,
            PendingDestroy::AttachmentView(_) | PendingDestroy::Pipeline(_) | PendingDestroy::Timeline(_) | PendingDestroy::CommandAllocator(_) => 1,
            PendingDestroy::Buffer(_) | PendingDestroy::Image(_) => 2,
            PendingDestroy::MemoryPool(_) => 3,
        }
    }
}

/// Destroyed objects wait here until the frame they were destroyed in has retired on the GPU.
struct DestroyQueue<B: Backend> {
    entries: Mutex<Vec<(u64, PendingDestroy<B>)>>,
}

impl<B: Backend> DestroyQueue<B> {
    fn new() -> Self {
        DestroyQueue { entries: Mutex::new(Vec::new()) }
    }

    fn push(&self, frame: u64, object: PendingDestroy<B>) {
        self.entries.lock().unwrap().push((frame, object));
    }

    /// Removes everything queued in frames `<= completed`, in destroy order.
    fn take_completed(&self, completed: u64) -> Vec<PendingDestroy<B>> {
        let mut entries = self.entries.lock().unwrap();
        let (done, pending): (Vec<_>, Vec<_>) = entries.drain(..).partition(|(frame, _)| *frame <= completed);
        *entries = pending;
        let mut done: Vec<_> = done.into_iter().map(|(_, object)| object).collect();
        done.sort_by_key(PendingDestroy::order);
        done
    }
}

pub struct Device<B: Backend> {
    raw: B::Device,
    info: DeviceInfo,
    queues: Vec<Queue>,
    buffers: Pool<BufferTag, BufferEntry<B>>,
    images: Pool<ImageTag, ImageEntry<B>>,
    attachment_views: Pool<AttachmentViewTag, ViewEntry<B>>,
    pipelines: Pool<PipelineTag, (B::Pipeline, Stages)>,
    timelines: Pool<TimelineTag, B::Timeline>,
    memory_pools: Pool<MemoryPoolTag, Arc<B::MemoryPool>>,
    swapchains: Pool<SwapchainTag, Mutex<SwapchainEntry<B>>>,
    timestamp_pools: Pool<TimestampPoolTag, B::TimestampPool>,
    transient: TransientHeap,
    heaps: Mutex<DescriptorHeaps<B>>,
    destroy_queue: Arc<DestroyQueue<B>>,
    frame: AtomicU64,
}

impl<B: Backend> Device<B> {
    pub fn from_raw(raw: B::Device) -> Result<Self> {
        let info = B::device_info(&raw);
        let queues = B::queue_kinds(&raw).into_iter().enumerate().map(|(index, kind)| Queue { index: index as u32, kind }).collect();
        let resource_capacity = DEFAULT_RESOURCE_CAPACITY.min(info.limits.resource_heap_capacity);
        let sampler_capacity = DEFAULT_SAMPLER_CAPACITY.min(info.limits.sampler_heap_capacity);
        let heaps = DescriptorHeaps::new(&raw, resource_capacity, sampler_capacity)?;
        let buffers = Pool::new();
        let transient = TransientHeap::new(|| {
            let desc = BufferDesc { size: TRANSIENT_CAPACITY, usage: TRANSIENT_USAGE, memory: MemoryLocation::CpuToGpu, sharing: Sharing::Exclusive, pool: None, name: "transient-heap" };
            let buffer = B::create_buffer(&raw, &desc, None)?;
            let address = B::buffer_device_address(&raw, &buffer);
            Ok((buffers.insert(BufferEntry { raw: buffer, size: desc.size, memory: desc.memory }), address))
        })?;
        Ok(Device {
            raw,
            info,
            queues,
            buffers,
            images: Pool::new(),
            attachment_views: Pool::new(),
            pipelines: Pool::new(),
            timelines: Pool::new(),
            memory_pools: Pool::new(),
            swapchains: Pool::new(),
            timestamp_pools: Pool::new(),
            transient,
            heaps: Mutex::new(heaps),
            destroy_queue: Arc::new(DestroyQueue::new()),
            frame: AtomicU64::new(0),
        })
    }

    pub(crate) fn raw(&self) -> &B::Device {
        &self.raw
    }

    pub(crate) fn buffers(&self) -> &Pool<BufferTag, BufferEntry<B>> {
        &self.buffers
    }

    pub(crate) fn images(&self) -> &Pool<ImageTag, ImageEntry<B>> {
        &self.images
    }

    pub(crate) fn attachment_views(&self) -> &Pool<AttachmentViewTag, ViewEntry<B>> {
        &self.attachment_views
    }

    pub(crate) fn pipelines(&self) -> &Pool<PipelineTag, (B::Pipeline, Stages)> {
        &self.pipelines
    }

    pub(crate) fn timestamp_pools(&self) -> &Pool<TimestampPoolTag, B::TimestampPool> {
        &self.timestamp_pools
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub fn queues(&self) -> &[Queue] {
        &self.queues
    }

    pub fn queue(&self, kind: QueueKind) -> Result<Queue> {
        self.queues.iter().copied().find(|queue| queue.kind == kind).ok_or_else(|| anyhow!("device was created without a {kind:?} queue"))
    }

    /// Slots in the resource heap: the length to declare for an unbounded `textures[]` array.
    pub fn resource_heap_capacity(&self) -> u32 {
        DEFAULT_RESOURCE_CAPACITY.min(self.info.limits.resource_heap_capacity)
    }

    pub fn supported_image_usage(&self, format: Format) -> ImageUsage {
        B::supported_image_usage(&self.raw, format)
    }

    pub fn memory_budget(&self) -> Result<MemoryBudget> {
        B::memory_budget(&self.raw)
    }

    pub fn wait_idle(&self) -> Result<()> {
        B::wait_idle(&self.raw)
    }

    // ---- frames -------------------------------------------------------------------------------

    pub fn current_frame(&self) -> u64 {
        self.frame.load(Ordering::Acquire)
    }

    /// Starts the next frame. The caller MUST have waited for frame `n - FRAMES_IN_FLIGHT` to finish
    /// on the GPU first: its command pools and descriptor heap copy are reused by frame `n`.
    pub fn begin_frame(&self) -> u64 {
        let frame = self.frame.fetch_add(1, Ordering::AcqRel) + 1;
        self.transient.reset((frame % FRAMES_IN_FLIGHT as u64) as usize);
        frame
    }

    /// Frees everything destroyed in frames `<= completed`. Call after waiting on that frame.
    pub fn retire_frames(&self, completed: u64) {
        self.buffers.flush();
        self.images.flush();
        self.attachment_views.flush();
        self.pipelines.flush();
        self.timelines.flush();
        self.memory_pools.flush();
        for object in self.destroy_queue.take_completed(completed) {
            self.destroy_now(object);
        }
    }

    fn defer(&self, object: PendingDestroy<B>) {
        self.destroy_queue.push(self.current_frame(), object);
    }

    fn retire<Tag, T: Send + 'static>(&self, pool: &Pool<Tag, T>, handle: Handle<Tag>, wrap: fn(T) -> PendingDestroy<B>) {
        let queue = self.destroy_queue.clone();
        let frame = self.current_frame();
        pool.remove(handle, move |value| queue.push(frame, wrap(value)));
    }

    fn destroy_now(&self, object: PendingDestroy<B>) {
        match object {
            PendingDestroy::Buffer(b) => B::destroy_buffer(&self.raw, b),
            PendingDestroy::Image(i) => B::destroy_image(&self.raw, i),
            PendingDestroy::AttachmentView(v) => B::destroy_attachment_view(&self.raw, v),
            PendingDestroy::Pipeline(p) => B::destroy_pipeline(&self.raw, p),
            PendingDestroy::Timeline(t) => B::destroy_timeline(&self.raw, t),
            PendingDestroy::CommandAllocator(a) => B::destroy_command_allocator(&self.raw, a),
            PendingDestroy::MemoryPool(p) => {
                if let Ok(p) = Arc::try_unwrap(p) { B::destroy_memory_pool(&self.raw, p); }
            }
            PendingDestroy::ResourceSlot(s) => self.heaps.lock().unwrap().release_resource(s),
            PendingDestroy::SamplerSlot(s) => self.heaps.lock().unwrap().release_sampler(s),
        }
    }

    // ---- memory -------------------------------------------------------------------------------

    pub fn create_memory_pool(&self, desc: &MemoryPoolDesc) -> Result<MemoryPoolHandle> {
        let raw = B::create_memory_pool(&self.raw, desc)?;
        Ok(self.memory_pools.insert(Arc::new(raw)))
    }

    /// Every buffer and image allocated from the pool MUST be destroyed first.
    pub fn destroy_memory_pool(&self, pool: MemoryPoolHandle) {
        self.retire(&self.memory_pools, pool, PendingDestroy::MemoryPool);
    }

    pub fn create_buffer(&self, desc: &BufferDesc) -> Result<BufferHandle> {
        let raw = {
            let pool = desc.pool.map(|p| self.memory_pool(p)).transpose()?;
            B::create_buffer(&self.raw, desc, pool.as_deref())?
        };
        Ok(self.buffers.insert(BufferEntry { raw, size: desc.size, memory: desc.memory }))
    }

    /// The handle is dead immediately; the buffer is freed once frames in flight retire.
    pub fn destroy_buffer(&self, buffer: BufferHandle) {
        self.retire(&self.buffers, buffer, |entry| PendingDestroy::Buffer(entry.raw));
    }

    pub fn buffer_size(&self, buffer: BufferHandle) -> Result<u64> {
        self.with_buffer(buffer, |entry| Ok(entry.size))
    }

    pub fn buffer_device_address(&self, buffer: BufferHandle) -> Result<u64> {
        self.with_buffer(buffer, |entry| Ok(B::buffer_device_address(&self.raw, &entry.raw)))
    }

    pub fn write_buffer(&self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        self.with_buffer(buffer, |entry| {
            let ptr = self.mapped(entry, offset, data.len() as u64)?;
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len()) };
            B::flush_buffer(&self.raw, &entry.raw, offset, data.len() as u64)
        })
    }

    /// Mapped pointer to `offset..offset + len`, for writing in place (e.g. decompressing on a worker
    /// thread). The caller MUST keep the buffer alive while using it and `flush_buffer` afterwards.
    pub fn mapped_ptr(&self, buffer: BufferHandle, offset: u64, len: u64) -> Result<*mut u8> {
        self.with_buffer(buffer, |entry| self.mapped(entry, offset, len))
    }

    /// Makes host writes through `mapped_ptr` visible to the device.
    pub fn flush_buffer(&self, buffer: BufferHandle, offset: u64, len: u64) -> Result<()> {
        self.with_buffer(buffer, |entry| B::flush_buffer(&self.raw, &entry.raw, offset, len))
    }

    pub fn read_buffer(&self, buffer: BufferHandle, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.with_buffer(buffer, |entry| {
            let ptr = self.mapped(entry, offset, dst.len() as u64)?;
            unsafe { std::ptr::copy_nonoverlapping(ptr, dst.as_mut_ptr(), dst.len()) };
            Ok(())
        })
    }

    pub fn alloc_transient(&self, size: u64, align: u64) -> Result<TransientSlice> {
        self.alloc_transient_in(self.current_frame(), size, align)
    }

    pub fn alloc_transient_in(&self, frame: u64, size: u64, align: u64) -> Result<TransientSlice> {
        self.transient.alloc((frame % FRAMES_IN_FLIGHT as u64) as usize, size, align)
    }

    pub fn write_transient(&self, data: &[u8], align: u64) -> Result<TransientSlice> {
        self.write_transient_in(self.current_frame(), data, align)
    }

    pub fn write_transient_in(&self, frame: u64, data: &[u8], align: u64) -> Result<TransientSlice> {
        let slice = self.alloc_transient_in(frame, data.len() as u64, align)?;
        self.write_buffer(slice.buffer, slice.offset, data)?;
        Ok(slice)
    }

    pub fn create_image(&self, desc: &ImageDesc) -> Result<ImageHandle> {
        let raw = {
            let pool = desc.pool.map(|p| self.memory_pool(p)).transpose()?;
            B::create_image(&self.raw, desc, pool.as_deref())?
        };
        Ok(self.images.insert(ImageEntry { raw, format: desc.format, extent: desc.extent }))
    }

    /// Views of the image MUST be destroyed first.
    pub fn destroy_image(&self, image: ImageHandle) {
        self.retire(&self.images, image, |entry| PendingDestroy::Image(entry.raw));
    }

    pub fn image_format(&self, image: ImageHandle) -> Result<Format> {
        self.images.get(image).map(|e| e.format).ok_or_else(|| anyhow!("stale image {image:?}"))
    }

    pub fn image_extent(&self, image: ImageHandle) -> Result<Extent3D> {
        self.images.get(image).map(|e| e.extent).ok_or_else(|| anyhow!("stale image {image:?}"))
    }

    /// For render attachments only; descriptors take an `ImageViewDesc` directly.
    pub fn create_attachment_view(&self, desc: &ImageViewDesc) -> Result<AttachmentViewHandle> {
        let raw = {
            let image = self.images.get(desc.image).ok_or_else(|| anyhow!("stale image {:?}", desc.image))?;
            B::create_attachment_view(&self.raw, &image.raw, desc)?
        };
        Ok(self.attachment_views.insert(ViewEntry { raw }))
    }

    pub fn destroy_attachment_view(&self, view: AttachmentViewHandle) {
        self.retire(&self.attachment_views, view, |entry| PendingDestroy::AttachmentView(entry.raw));
    }

    // ---- descriptor heaps ---------------------------------------------------------------------

    pub fn create_descriptor(&self, descriptor: &ResourceDescriptor) -> Result<ResourceIndex> {
        let mut heaps = self.heaps.lock().unwrap();
        let heaps = &mut *heaps;
        let slot = heaps.alloc_resource()?;
        if let Err(e) = self.write_descriptor(heaps, slot, descriptor, true) {
            heaps.release_resource(slot);
            return Err(e);
        }
        Ok(ResourceIndex(slot))
    }

    /// Takes effect for frames that start recording after this call; in-flight frames keep the old one.
    pub fn update_descriptor(&self, index: ResourceIndex, descriptor: &ResourceDescriptor) -> Result<()> {
        let mut heaps = self.heaps.lock().unwrap();
        self.write_descriptor(&mut heaps, index.0, descriptor, false)
    }

    /// The slot is reused only after frames in flight retire.
    pub fn destroy_descriptor(&self, index: ResourceIndex) {
        self.defer(PendingDestroy::ResourceSlot(index.0));
    }

    pub fn create_sampler(&self, desc: &SamplerDesc) -> Result<SamplerIndex> {
        let mut heaps = self.heaps.lock().unwrap();
        let heaps = &mut *heaps;
        let slot = heaps.alloc_sampler()?;
        if let Err(e) = heaps.write(&self.raw, HeapKind::Sampler, slot, true, |dst| B::write_sampler_descriptor(&self.raw, dst, desc)) {
            heaps.release_sampler(slot);
            return Err(e);
        }
        Ok(SamplerIndex(slot))
    }

    pub fn destroy_sampler(&self, index: SamplerIndex) {
        self.defer(PendingDestroy::SamplerSlot(index.0));
    }

    fn write_descriptor(&self, heaps: &mut DescriptorHeaps<B>, slot: u32, descriptor: &ResourceDescriptor, immediate: bool) -> Result<()> {
        let image = match descriptor {
            ResourceDescriptor::SampledImage { view, .. } | ResourceDescriptor::StorageImage { view } => {
                Some(self.images.get(view.image).ok_or_else(|| anyhow!("stale image {:?}", view.image))?)
            }
            _ => None,
        };
        let buffer = match *descriptor {
            ResourceDescriptor::UniformBuffer { buffer, offset, size } | ResourceDescriptor::StorageBuffer { buffer, offset, size } => {
                let b = self.buffers.get(buffer).ok_or_else(|| anyhow!("stale buffer {buffer:?}"))?;
                let size = size.unwrap_or(b.size.saturating_sub(offset));
                if offset + size > b.size { bail!("descriptor range {offset}..{} out of buffer ({} bytes)", offset + size, b.size); }
                Some((b, size))
            }
            _ => None,
        };
        let image_raw = || &image.as_ref().unwrap().raw;
        let buffer_raw = || { let (b, size) = buffer.as_ref().unwrap(); (&b.raw, *size) };
        let backend = match *descriptor {
            ResourceDescriptor::SampledImage { ref view, layout } => BackendResourceDescriptor::SampledImage { image: image_raw(), view, layout },
            ResourceDescriptor::StorageImage { ref view } => BackendResourceDescriptor::StorageImage { image: image_raw(), view },
            ResourceDescriptor::UniformBuffer { offset, .. } => {
                let (buffer, size) = buffer_raw();
                BackendResourceDescriptor::UniformBuffer { buffer, offset, size }
            }
            ResourceDescriptor::StorageBuffer { offset, .. } => {
                let (buffer, size) = buffer_raw();
                BackendResourceDescriptor::StorageBuffer { buffer, offset, size }
            }
        };
        heaps.write(&self.raw, HeapKind::Resource, slot, immediate, |dst| B::write_resource_descriptor(&self.raw, dst, &backend))
    }

    // ---- pipelines ----------------------------------------------------------------------------

    pub fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> Result<PipelineHandle> {
        let raw = B::create_compute_pipeline(&self.raw, desc)?;
        Ok(self.pipelines.insert((raw, Stages::COMPUTE_SHADER)))
    }

    pub fn create_graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> Result<PipelineHandle> {
        let raw = B::create_graphics_pipeline(&self.raw, desc)?;
        let stages = match desc.shaders {
            GraphicsShaders::Mesh { task: Some(_), .. } => Stages::TASK_SHADER | Stages::MESH_SHADER | Stages::FRAGMENT_SHADER,
            GraphicsShaders::Mesh { task: None, .. } => Stages::MESH_SHADER | Stages::FRAGMENT_SHADER,
            GraphicsShaders::Vertex { .. } => Stages::VERTEX_SHADER | Stages::FRAGMENT_SHADER,
        };
        Ok(self.pipelines.insert((raw, stages)))
    }

    pub fn pipeline_stages(&self, pipeline: PipelineHandle) -> Stages {
        self.pipelines.get(pipeline).map(|entry| entry.1).unwrap_or_else(|| panic!("stale handle {pipeline:?}"))
    }

    pub fn destroy_pipeline(&self, pipeline: PipelineHandle) {
        self.retire(&self.pipelines, pipeline, |(raw, _)| PendingDestroy::Pipeline(raw));
    }

    // ---- timelines ----------------------------------------------------------------------------

    pub fn create_timeline(&self, initial: u64) -> Result<TimelineHandle> {
        let raw = B::create_timeline(&self.raw, initial)?;
        Ok(self.timelines.insert(raw))
    }

    pub fn destroy_timeline(&self, timeline: TimelineHandle) {
        self.retire(&self.timelines, timeline, PendingDestroy::Timeline);
    }

    pub fn timeline_value(&self, timeline: TimelineHandle) -> Result<u64> {
        self.with_timeline(timeline, |t| B::timeline_value(&self.raw, t))
    }

    /// `Ok(false)` on timeout.
    pub fn wait_timeline(&self, timeline: TimelineHandle, value: u64, timeout_ns: u64) -> Result<bool> {
        self.with_timeline(timeline, |t| B::wait_timeline(&self.raw, t, value, timeout_ns))
    }

    pub fn wait_timelines_any(&self, waits: &[(TimelineHandle, u64)], timeout_ns: u64) -> Result<bool> {
        let raw = waits.iter()
            .map(|&(timeline, value)| self.timelines.get(timeline).map(|t| (*t, value)).ok_or_else(|| anyhow!("stale timeline {timeline:?}")))
            .collect::<Result<Vec<_>>>()?;
        B::wait_timelines_any(&self.raw, &raw, timeout_ns)
    }

    pub fn signal_timeline(&self, timeline: TimelineHandle, value: u64) -> Result<()> {
        self.with_timeline(timeline, |t| B::signal_timeline(&self.raw, t, value))
    }

    // ---- timestamps ---------------------------------------------------------------------------

    pub fn create_timestamp_pool(&self, count: u32) -> Result<TimestampPoolHandle> {
        let raw = B::create_timestamp_pool(&self.raw, count)?;
        Ok(self.timestamp_pools.insert(raw))
    }

    /// The pool MUST no longer be in use by the GPU.
    pub fn destroy_timestamp_pool(&self, pool: TimestampPoolHandle) {
        if let Some(raw) = self.timestamp_pools.remove_now(pool) {
            B::destroy_timestamp_pool(&self.raw, raw);
        }
    }

    /// GPU times in nanoseconds; `Ok(None)` until the GPU has written all of them.
    pub fn read_timestamps(&self, pool: TimestampPoolHandle, first: u32, count: u32) -> Result<Option<Vec<u64>>> {
        let raw = self.timestamp_pools.get(pool).ok_or_else(|| anyhow!("stale timestamp pool {pool:?}"))?;
        B::read_timestamps(&self.raw, &raw, first, count)
    }

    // ---- submission ---------------------------------------------------------------------------

    /// Records for the current frame. Both descriptor heaps are already bound (not on transfer queues).
    pub fn begin_command_list<'a>(&'a self, allocator: &'a mut CommandAllocator<B>) -> Result<CommandList<'a, B>> {
        self.begin_command_list_in(allocator, self.current_frame())
    }

    pub fn begin_command_list_in<'a>(&'a self, allocator: &'a mut CommandAllocator<B>, frame: u64) -> Result<CommandList<'a, B>> {
        let queue = allocator.queue();
        let mut raw = B::begin_command_list(&self.raw, &mut allocator.raw)?;
        if queue.kind != QueueKind::Transfer {
            let mut heaps = self.heaps.lock().unwrap();
            let (resource, sampler) = heaps.bind_for_frame(&self.raw, frame);
            B::cmd_bind_heaps(&self.raw, &mut raw, &resource, &sampler);
        }
        Ok(CommandList::new(self, raw, queue, frame))
    }

    pub fn create_command_allocator(&self, queue: Queue) -> Result<CommandAllocator<B>> {
        Ok(CommandAllocator { raw: B::create_command_allocator(&self.raw, queue)?, queue })
    }

    pub fn reset_command_allocator(&self, allocator: &mut CommandAllocator<B>) -> Result<()> {
        B::reset_command_allocator(&self.raw, &mut allocator.raw)
    }

    pub fn destroy_command_allocator(&self, allocator: CommandAllocator<B>) {
        self.defer(PendingDestroy::CommandAllocator(allocator.raw));
    }

    pub fn run_once(&self, queue: Queue, stages: Stages, record: impl FnOnce(&mut CommandList<'_, B>) -> Result<()>) -> Result<()> {
        let mut allocator = self.create_command_allocator(queue)?;
        let result = self.begin_command_list(&mut allocator).and_then(|mut cl| {
            record(&mut cl)?;
            self.submit_and_wait(queue, vec![cl], stages)
        });
        self.destroy_command_allocator(allocator);
        result
    }

    /// Submits and blocks until `stages` of the work have finished. For startup uploads.
    pub fn submit_and_wait(&self, queue: Queue, lists: Vec<CommandList<'_, B>>, stages: Stages) -> Result<()> {
        let timeline = self.create_timeline(0)?;
        let signal = [TimelinePoint { timeline, value: 1, stages }];
        let result = self.submit(queue, lists, &SubmitDesc { signals: &signal, ..SubmitDesc::default() })
            .and_then(|_| self.wait_timeline(timeline, 1, u64::MAX).map(|_| ()));
        self.destroy_timeline(timeline);
        result
    }

    pub fn submit(&self, queue: Queue, lists: Vec<CommandList<'_, B>>, desc: &SubmitDesc) -> Result<()> {
        self.submit_recorded(queue, lists.into_iter().map(CommandList::finish).collect(), desc)
    }

    pub fn submit_recorded(&self, queue: Queue, lists: Vec<RecordedList<B>>, desc: &SubmitDesc) -> Result<()> {
        if let Some(list) = lists.iter().find(|l| l.queue() != queue) {
            bail!("command list recorded for {:?} submitted to {queue:?}", list.queue());
        }
        let raw_lists = lists.into_iter().map(|l| l.raw).collect();
        let resolve = |points: &[TimelinePoint]| -> Result<Vec<(B::Timeline, u64, Stages)>> {
            points.iter().map(|p| {
                let t = *self.timelines.get(p.timeline).ok_or_else(|| anyhow!("stale timeline {:?}", p.timeline))?;
                Ok((t, p.value, p.stages))
            }).collect()
        };
        let waits = resolve(desc.waits)?;
        let signals = resolve(desc.signals)?;
        let waits: Vec<_> = waits.iter().map(|(t, v, s)| (t, *v, *s)).collect();
        let signals: Vec<_> = signals.iter().map(|(t, v, s)| (t, *v, *s)).collect();
        let swapchain = |handle: SwapchainHandle| self.swapchains.get(handle).ok_or_else(|| anyhow!("stale swapchain {handle:?}"));
        let acquire_entry = desc.wait_acquire.as_ref().map(|(image, _)| swapchain(image.swapchain)).transpose()?;
        let acquire_swapchain = desc.wait_acquire.as_ref().map(|(image, _)| image.swapchain);
        let present_entry = desc.signal_present.as_ref()
            .filter(|(image, _)| Some(image.swapchain) != acquire_swapchain)
            .map(|(image, _)| swapchain(image.swapchain)).transpose()?;
        let acquire_lock = acquire_entry.as_ref().map(|e| e.lock().unwrap());
        let present_lock = present_entry.as_ref().map(|e| e.lock().unwrap());
        let wait_acquire = desc.wait_acquire.as_ref().map(|(image, stages)| (&acquire_lock.as_ref().unwrap().raw, image.index, *stages));
        let signal_present = desc.signal_present.as_ref().map(|(image, stages)| (&present_lock.as_ref().or(acquire_lock.as_ref()).unwrap().raw, image.index, *stages));
        B::submit(&self.raw, queue, raw_lists, &BackendSubmit { waits: &waits, signals: &signals, wait_acquire, signal_present })
    }

    // ---- swapchain ----------------------------------------------------------------------------

    pub fn create_swapchain(&self, window: &BnanWindow, desc: &SwapchainDesc) -> Result<SwapchainHandle> {
        let (raw, images) = B::create_swapchain(&self.raw, window, desc)?;
        let (images, views, format, extent) = self.register_swapchain_images(images)?;
        Ok(self.swapchains.insert(Mutex::new(SwapchainEntry { raw, images, views, format, extent })))
    }

    /// Waits for the GPU to idle; previously acquired images are invalid afterwards.
    pub fn resize_swapchain(&self, swapchain: SwapchainHandle, extent: Extent2D) -> Result<()> {
        let entry = |handle: SwapchainHandle| self.swapchains.get(handle).ok_or_else(|| anyhow!("stale swapchain {handle:?}"));
        let (images, views) = {
            let entry = entry(swapchain)?;
            let mut entry = entry.lock().unwrap();
            (std::mem::take(&mut entry.images), std::mem::take(&mut entry.views))
        };
        self.unregister_swapchain_images(&images, &views);
        let images = B::resize_swapchain(&self.raw, &mut entry(swapchain)?.lock().unwrap().raw, extent)?;
        let registered = self.register_swapchain_images(images)?;
        let entry = entry(swapchain)?;
        let mut entry = entry.lock().unwrap();
        (entry.images, entry.views, entry.format, entry.extent) = registered;
        Ok(())
    }

    /// Current backbuffer format and extent.
    pub fn swapchain_info(&self, swapchain: SwapchainHandle) -> Result<(Format, Extent2D)> {
        let entry = self.swapchains.get(swapchain).ok_or_else(|| anyhow!("stale swapchain {swapchain:?}"))?;
        let entry = entry.lock().unwrap();
        Ok((entry.format, entry.extent))
    }

    pub fn destroy_swapchain(&self, swapchain: SwapchainHandle) {
        if let Some(entry) = self.swapchains.remove_now(swapchain) {
            let entry = entry.into_inner().unwrap();
            self.unregister_swapchain_images(&entry.images, &entry.views);
            B::destroy_swapchain(&self.raw, entry.raw);
        }
    }

    pub fn acquire(&self, swapchain: SwapchainHandle) -> Result<AcquireResult> {
        let entry = self.swapchains.get(swapchain).ok_or_else(|| anyhow!("stale swapchain {swapchain:?}"))?;
        let mut entry = entry.lock().unwrap();
        Ok(match B::acquire(&self.raw, &mut entry.raw)? {
            None => AcquireResult::OutOfDate,
            Some(index) => AcquireResult::Acquired(SwapchainImage {
                swapchain,
                index,
                image: entry.images[index as usize],
                view: entry.views[index as usize],
                format: entry.format,
                extent: entry.extent,
            }),
        })
    }

    /// `Ok(true)` = out of date or suboptimal; resize before the next acquire.
    pub fn present(&self, queue: Queue, image: SwapchainImage) -> Result<bool> {
        let entry = self.swapchains.get(image.swapchain).ok_or_else(|| anyhow!("stale swapchain {:?}", image.swapchain))?;
        let entry = entry.lock().unwrap();
        B::present(&self.raw, queue, &entry.raw, image.index)
    }

    fn register_swapchain_images(&self, images: BackendSwapchainImages<B>) -> Result<(Vec<ImageHandle>, Vec<AttachmentViewHandle>, Format, Extent2D)> {
        let extent = Extent3D::new_2d(images.extent.width, images.extent.height);
        let handles: Vec<ImageHandle> = images.images.into_iter()
            .map(|raw| self.images.insert(ImageEntry { raw, format: images.format, extent }))
            .collect();
        let views = handles.iter().map(|&image| self.create_attachment_view(&ImageViewDesc::whole(image))).collect::<Result<Vec<_>>>()?;
        Ok((handles, views, images.format, images.extent))
    }

    /// Swapchain recreation idles the GPU first, so these are destroyed immediately.
    fn unregister_swapchain_images(&self, images: &[ImageHandle], views: &[AttachmentViewHandle]) {
        for &view in views {
            if let Some(v) = self.attachment_views.remove_now(view) { B::destroy_attachment_view(&self.raw, v.raw); }
        }
        for &image in images {
            if let Some(i) = self.images.remove_now(image) { B::destroy_image(&self.raw, i.raw); }
        }
    }

    // ---- helpers ------------------------------------------------------------------------------

    fn with_buffer<R>(&self, buffer: BufferHandle, f: impl FnOnce(&BufferEntry<B>) -> Result<R>) -> Result<R> {
        let entry = self.buffers.get(buffer).ok_or_else(|| anyhow!("stale buffer handle {buffer:?}"))?;
        f(&entry)
    }

    fn with_timeline<R>(&self, timeline: TimelineHandle, f: impl FnOnce(&B::Timeline) -> Result<R>) -> Result<R> {
        let t = *self.timelines.get(timeline).ok_or_else(|| anyhow!("stale timeline {timeline:?}"))?;
        f(&t)
    }

    /// Cloned out so the lock is not held while the backend allocates.
    fn memory_pool(&self, pool: MemoryPoolHandle) -> Result<Arc<B::MemoryPool>> {
        self.memory_pools.get(pool).map(|p| Arc::clone(&p)).ok_or_else(|| anyhow!("stale memory pool {pool:?}"))
    }

    fn mapped(&self, entry: &BufferEntry<B>, offset: u64, len: u64) -> Result<*mut u8> {
        if offset + len > entry.size {
            bail!("range {offset}..{} out of buffer ({} bytes)", offset + len, entry.size);
        }
        let ptr = B::buffer_mapped_ptr(&self.raw, &entry.raw)
            .ok_or_else(|| anyhow!("buffer in {:?} memory is not mapped", entry.memory))?;
        Ok(unsafe { ptr.add(offset as usize) })
    }
}

impl<B: Backend> Drop for Device<B> {
    fn drop(&mut self) {
        B::wait_idle(&self.raw).ok();
        for entry in self.swapchains.drain() {
            let entry = entry.into_inner().unwrap();
            self.unregister_swapchain_images(&entry.images, &entry.views);
            B::destroy_swapchain(&self.raw, entry.raw);
        }
        self.buffers.synchronize();
        self.images.synchronize();
        self.attachment_views.synchronize();
        self.pipelines.synchronize();
        self.timelines.synchronize();
        self.memory_pools.synchronize();
        self.timestamp_pools.synchronize();
        self.retire_frames(u64::MAX);
        for v in self.attachment_views.drain() { B::destroy_attachment_view(&self.raw, v.raw); }
        for (p, _) in self.pipelines.drain() { B::destroy_pipeline(&self.raw, p); }
        for t in self.timelines.drain() { B::destroy_timeline(&self.raw, t); }
        for b in self.buffers.drain() { B::destroy_buffer(&self.raw, b.raw); }
        for i in self.images.drain() { B::destroy_image(&self.raw, i.raw); }
        self.heaps.get_mut().unwrap().destroy(&self.raw);
        let pools = self.memory_pools.drain();
        for p in pools { self.destroy_now(PendingDestroy::MemoryPool(p)); }
        for p in self.timestamp_pools.drain() { B::destroy_timestamp_pool(&self.raw, p); }
    }
}
