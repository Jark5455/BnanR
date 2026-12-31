use anyhow::Result;

use crate::gpuapi::api::*;
use crate::window::BnanWindow;

#[cfg(feature = "vulkan")]
pub mod vulkan;

/// Descriptor sizes a backend reports; the frontend lays out both heaps with them.
#[derive(Clone, Copy, Debug)]
pub struct HeapInfo {
    pub resource_stride: u64,
    pub sampler_stride: u64,
    /// Bytes the driver reserves inside each heap. The frontend places them at the end.
    pub resource_reserved: u64,
    pub sampler_reserved: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeapKind {
    Resource,
    Sampler,
}

/// A heap buffer plus where its driver-reserved range starts.
pub struct BackendHeapBinding<'a, B: Backend> {
    pub buffer: &'a B::Buffer,
    pub size: u64,
    pub reserved_offset: u64,
    pub reserved_size: u64,
}

pub struct BackendBufferBarrier<'a, B: Backend> {
    pub buffer: &'a B::Buffer,
    pub offset: u64,
    pub size: Option<u64>,
    pub src: Access,
    pub dst: Access,
    pub queue_transfer: Option<QueueTransfer>,
}

pub struct BackendImageBarrier<'a, B: Backend> {
    pub image: &'a B::Image,
    pub range: SubresourceRange,
    pub src: Access,
    pub dst: Access,
    pub old_layout: ImageLayout,
    pub new_layout: ImageLayout,
    pub queue_transfer: Option<QueueTransfer>,
}

pub enum BackendResourceDescriptor<'a, B: Backend> {
    SampledImage { image: &'a B::Image, view: &'a ImageViewDesc, layout: ImageLayout },
    StorageImage { image: &'a B::Image, view: &'a ImageViewDesc },
    UniformBuffer { buffer: &'a B::Buffer, offset: u64, size: u64 },
    StorageBuffer { buffer: &'a B::Buffer, offset: u64, size: u64 },
}

pub struct BackendColorAttachment<'a, B: Backend> {
    pub view: &'a B::AttachmentView,
    pub load: LoadOp,
    pub store: StoreOp,
    pub clear: ClearColor,
    pub resolve: Option<(&'a B::AttachmentView, ResolveMode)>,
}

pub struct BackendDepthAttachment<'a, B: Backend> {
    pub view: &'a B::AttachmentView,
    pub load: LoadOp,
    pub store: StoreOp,
    pub clear_depth: f32,
    pub clear_stencil: u32,
    pub resolve: Option<(&'a B::AttachmentView, ResolveMode)>,
}

pub struct BackendRendering<'a, B: Backend> {
    pub area: Rect2D,
    pub color: &'a [BackendColorAttachment<'a, B>],
    pub depth: Option<BackendDepthAttachment<'a, B>>,
    pub view_mask: u32,
}

pub struct BackendSubmit<'a, B: Backend> {
    pub waits: &'a [(&'a B::Timeline, u64, Stages)],
    pub signals: &'a [(&'a B::Timeline, u64, Stages)],
    pub wait_acquire: Option<(&'a B::Swapchain, u32, Stages)>,
    pub signal_present: Option<(&'a B::Swapchain, u32, Stages)>,
}

pub struct BackendSwapchainImages<B: Backend> {
    pub images: Vec<B::Image>,
    pub format: Format,
    pub extent: Extent2D,
}

/// One graphics API. The frontend owns handles, lifetimes and descriptor slots; a backend only
/// creates, destroys and records with the native objects it is handed.
pub trait Backend: Sized + 'static {
    type Device: Send + Sync;
    type Buffer: Send + Sync;
    type Image: Send + Sync;
    type AttachmentView: Send + Sync;
    type Pipeline: Send + Sync;
    type Timeline: Copy + Send + Sync;
    type MemoryPool: Send + Sync;
    type Swapchain: Send + Sync;
    type TimestampPool: Send + Sync;
    type CommandAllocator: Send;
    type CommandList: Send;

    fn device_info(device: &Self::Device) -> DeviceInfo;
    fn queue_kinds(device: &Self::Device) -> Vec<QueueKind>;
    fn memory_budget(device: &Self::Device) -> Result<MemoryBudget>;
    fn supported_image_usage(device: &Self::Device, format: Format) -> ImageUsage;
    fn wait_idle(device: &Self::Device) -> Result<()>;

    fn create_memory_pool(device: &Self::Device, desc: &MemoryPoolDesc) -> Result<Self::MemoryPool>;
    fn destroy_memory_pool(device: &Self::Device, pool: Self::MemoryPool);

    fn create_buffer(device: &Self::Device, desc: &BufferDesc, pool: Option<&Self::MemoryPool>) -> Result<Self::Buffer>;
    fn destroy_buffer(device: &Self::Device, buffer: Self::Buffer);
    fn buffer_device_address(device: &Self::Device, buffer: &Self::Buffer) -> u64;
    /// Persistently mapped pointer, `None` for `MemoryLocation::GpuOnly`.
    fn buffer_mapped_ptr(device: &Self::Device, buffer: &Self::Buffer) -> Option<*mut u8>;
    /// Makes host writes visible to the device. No-op on coherent memory.
    fn flush_buffer(device: &Self::Device, buffer: &Self::Buffer, offset: u64, size: u64) -> Result<()>;

    fn create_image(device: &Self::Device, desc: &ImageDesc, pool: Option<&Self::MemoryPool>) -> Result<Self::Image>;
    fn destroy_image(device: &Self::Device, image: Self::Image);
    fn create_attachment_view(device: &Self::Device, image: &Self::Image, desc: &ImageViewDesc) -> Result<Self::AttachmentView>;
    fn destroy_attachment_view(device: &Self::Device, view: Self::AttachmentView);

    fn heap_info(device: &Self::Device) -> HeapInfo;
    fn create_heap_buffer(device: &Self::Device, kind: HeapKind, size: u64) -> Result<Self::Buffer>;
    fn write_resource_descriptor(device: &Self::Device, dst: &mut [u8], descriptor: &BackendResourceDescriptor<Self>) -> Result<()>;
    fn write_sampler_descriptor(device: &Self::Device, dst: &mut [u8], desc: &SamplerDesc) -> Result<()>;

    fn create_compute_pipeline(device: &Self::Device, desc: &ComputePipelineDesc) -> Result<Self::Pipeline>;
    fn create_graphics_pipeline(device: &Self::Device, desc: &GraphicsPipelineDesc) -> Result<Self::Pipeline>;
    fn destroy_pipeline(device: &Self::Device, pipeline: Self::Pipeline);

    fn create_timeline(device: &Self::Device, initial: u64) -> Result<Self::Timeline>;
    fn destroy_timeline(device: &Self::Device, timeline: Self::Timeline);
    fn timeline_value(device: &Self::Device, timeline: &Self::Timeline) -> Result<u64>;
    /// `Ok(false)` on timeout.
    fn wait_timeline(device: &Self::Device, timeline: &Self::Timeline, value: u64, timeout_ns: u64) -> Result<bool>;
    fn signal_timeline(device: &Self::Device, timeline: &Self::Timeline, value: u64) -> Result<()>;
    fn wait_timelines_any(device: &Self::Device, waits: &[(Self::Timeline, u64)], timeout_ns: u64) -> Result<bool>;

    fn create_timestamp_pool(device: &Self::Device, count: u32) -> Result<Self::TimestampPool>;
    fn destroy_timestamp_pool(device: &Self::Device, pool: Self::TimestampPool);
    /// Nanoseconds per query, `Ok(None)` while any of them is not yet written by the GPU.
    fn read_timestamps(device: &Self::Device, pool: &Self::TimestampPool, first: u32, count: u32) -> Result<Option<Vec<u64>>>;

    fn create_swapchain(device: &Self::Device, window: &BnanWindow, desc: &SwapchainDesc) -> Result<(Self::Swapchain, BackendSwapchainImages<Self>)>;
    /// Recreates in place. The old images are invalid afterwards.
    fn resize_swapchain(device: &Self::Device, swapchain: &mut Self::Swapchain, extent: Extent2D) -> Result<BackendSwapchainImages<Self>>;
    fn destroy_swapchain(device: &Self::Device, swapchain: Self::Swapchain);
    /// `Ok(None)` = out of date.
    fn acquire(device: &Self::Device, swapchain: &mut Self::Swapchain) -> Result<Option<u32>>;
    /// `Ok(true)` = out of date or suboptimal; recreate before the next acquire.
    fn present(device: &Self::Device, queue: Queue, swapchain: &Self::Swapchain, index: u32) -> Result<bool>;

    fn create_command_allocator(device: &Self::Device, queue: Queue) -> Result<Self::CommandAllocator>;
    fn destroy_command_allocator(device: &Self::Device, allocator: Self::CommandAllocator);
    fn reset_command_allocator(device: &Self::Device, allocator: &mut Self::CommandAllocator) -> Result<()>;
    fn begin_command_list(device: &Self::Device, allocator: &mut Self::CommandAllocator) -> Result<Self::CommandList>;
    fn submit(device: &Self::Device, queue: Queue, lists: Vec<Self::CommandList>, submit: &BackendSubmit<Self>) -> Result<()>;

    fn cmd_bind_heaps(device: &Self::Device, cl: &mut Self::CommandList, resource: &BackendHeapBinding<Self>, sampler: &BackendHeapBinding<Self>);
    fn cmd_barriers(device: &Self::Device, cl: &mut Self::CommandList, memory: &[MemoryBarrier], buffers: &[BackendBufferBarrier<Self>], images: &[BackendImageBarrier<Self>]);
    fn cmd_bind_pipeline(device: &Self::Device, cl: &mut Self::CommandList, pipeline: &Self::Pipeline);
    fn cmd_push_data(device: &Self::Device, cl: &mut Self::CommandList, offset: u32, data: &[u8]);
    fn cmd_dispatch(device: &Self::Device, cl: &mut Self::CommandList, x: u32, y: u32, z: u32);
    fn cmd_dispatch_indirect(device: &Self::Device, cl: &mut Self::CommandList, buffer: &Self::Buffer, offset: u64);
    fn cmd_begin_rendering(device: &Self::Device, cl: &mut Self::CommandList, rendering: &BackendRendering<Self>);
    fn cmd_end_rendering(device: &Self::Device, cl: &mut Self::CommandList);
    fn cmd_set_viewports(device: &Self::Device, cl: &mut Self::CommandList, first: u32, viewports: &[Viewport]);
    fn cmd_set_scissors(device: &Self::Device, cl: &mut Self::CommandList, first: u32, scissors: &[Rect2D]);
    fn cmd_set_dynamic(device: &Self::Device, cl: &mut Self::CommandList, state: DynamicState);
    fn cmd_bind_vertex_buffers(device: &Self::Device, cl: &mut Self::CommandList, first_binding: u32, buffers: &[(&Self::Buffer, u64)]);
    fn cmd_bind_index_buffer(device: &Self::Device, cl: &mut Self::CommandList, buffer: &Self::Buffer, offset: u64, index_type: IndexType);
    fn cmd_draw(device: &Self::Device, cl: &mut Self::CommandList, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32);
    fn cmd_draw_indexed(device: &Self::Device, cl: &mut Self::CommandList, indices: u32, instances: u32, first_index: u32, vertex_offset: i32, first_instance: u32);
    fn cmd_draw_mesh_tasks(device: &Self::Device, cl: &mut Self::CommandList, x: u32, y: u32, z: u32);
    fn cmd_draw_mesh_tasks_indirect(device: &Self::Device, cl: &mut Self::CommandList, buffer: &Self::Buffer, offset: u64, draw_count: u32, stride: u32);
    fn cmd_fill_buffer(device: &Self::Device, cl: &mut Self::CommandList, buffer: &Self::Buffer, offset: u64, size: Option<u64>, value: u32);
    fn cmd_update_buffer(device: &Self::Device, cl: &mut Self::CommandList, buffer: &Self::Buffer, offset: u64, data: &[u8]);
    fn cmd_copy_buffer(device: &Self::Device, cl: &mut Self::CommandList, src: &Self::Buffer, dst: &Self::Buffer, regions: &[BufferCopy]);
    fn cmd_copy_buffer_to_image(device: &Self::Device, cl: &mut Self::CommandList, src: &Self::Buffer, dst: &Self::Image, dst_layout: ImageLayout, regions: &[BufferImageCopy]);
    fn cmd_copy_image_to_buffer(device: &Self::Device, cl: &mut Self::CommandList, src: &Self::Image, src_layout: ImageLayout, dst: &Self::Buffer, regions: &[BufferImageCopy]);
    fn cmd_blit_image(device: &Self::Device, cl: &mut Self::CommandList, src: &Self::Image, src_layout: ImageLayout, dst: &Self::Image, dst_layout: ImageLayout, regions: &[ImageBlit], filter: Filter);
    fn cmd_clear_color_image(device: &Self::Device, cl: &mut Self::CommandList, image: &Self::Image, layout: ImageLayout, color: ClearColor, range: SubresourceRange);
    fn cmd_reset_timestamps(device: &Self::Device, cl: &mut Self::CommandList, pool: &Self::TimestampPool, first: u32, count: u32);
    fn cmd_write_timestamp(device: &Self::Device, cl: &mut Self::CommandList, pool: &Self::TimestampPool, index: u32, stages: Stages);
    fn cmd_begin_label(device: &Self::Device, cl: &mut Self::CommandList, name: &str);
    fn cmd_end_label(device: &Self::Device, cl: &mut Self::CommandList);
}
