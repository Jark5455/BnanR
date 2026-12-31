use std::marker::PhantomData;

use crate::gpuapi::api::*;
use crate::gpuapi::backend::*;
use crate::gpuapi::frontend::device::Device;

pub struct CommandAllocator<B: Backend> {
    pub(crate) raw: B::CommandAllocator,
    pub(crate) queue: Queue,
}

impl<B: Backend> CommandAllocator<B> {
    pub fn queue(&self) -> Queue {
        self.queue
    }
}

pub struct RecordedList<B: Backend> {
    pub(crate) raw: B::CommandList,
    pub(crate) queue: Queue,
}

impl<B: Backend> RecordedList<B> {
    pub fn queue(&self) -> Queue {
        self.queue
    }
}

/// Records into a native command buffer. A stale handle is a programming error and panics.
pub struct CommandList<'a, B: Backend> {
    device: &'a Device<B>,
    raw: B::CommandList,
    queue: Queue,
    frame: u64,
    _allocator: PhantomData<&'a mut CommandAllocator<B>>,
}

macro_rules! get {
    ($pool:expr, $handle:expr) => {
        $pool.get($handle).unwrap_or_else(|| panic!("stale handle {:?}", $handle))
    };
}

impl<'a, B: Backend> CommandList<'a, B> {
    pub(crate) fn new(device: &'a Device<B>, raw: B::CommandList, queue: Queue, frame: u64) -> Self {
        CommandList { device, raw, queue, frame, _allocator: PhantomData }
    }

    pub fn frame(&self) -> u64 {
        self.frame
    }

    pub fn write_transient(&self, data: &[u8], align: u64) -> anyhow::Result<TransientSlice> {
        self.device.write_transient_in(self.frame, data, align)
    }

    pub fn queue(&self) -> Queue {
        self.queue
    }

    pub(crate) fn into_raw(self) -> B::CommandList {
        self.raw
    }

    pub fn finish(self) -> RecordedList<B> {
        RecordedList { raw: self.raw, queue: self.queue }
    }

    pub fn barriers(&mut self, memory: &[MemoryBarrier], buffers: &[BufferBarrier], images: &[ImageBarrier]) {
        let buffer_refs: Vec<_> = buffers.iter().map(|b| get!(self.device.buffers(), b.buffer)).collect();
        let image_refs: Vec<_> = images.iter().map(|b| get!(self.device.images(), b.image)).collect();
        let buffers: Vec<BackendBufferBarrier<B>> = buffers.iter().zip(&buffer_refs).map(|(b, entry)| BackendBufferBarrier {
            buffer: &entry.raw,
            offset: b.offset,
            size: b.size,
            src: b.src,
            dst: b.dst,
            queue_transfer: b.queue_transfer,
        }).collect();
        let images: Vec<BackendImageBarrier<B>> = images.iter().zip(&image_refs).map(|(b, entry)| BackendImageBarrier {
            image: &entry.raw,
            range: b.range,
            src: b.src,
            dst: b.dst,
            old_layout: b.old_layout,
            new_layout: b.new_layout,
            queue_transfer: b.queue_transfer,
        }).collect();
        B::cmd_barriers(self.device.raw(), &mut self.raw, memory, &buffers, &images);
    }

    pub fn bind_pipeline(&mut self, pipeline: PipelineHandle) {
        let pipelines = self.device.pipelines();
        B::cmd_bind_pipeline(self.device.raw(), &mut self.raw, &get!(pipelines, pipeline).0);
    }

    pub fn push_data(&mut self, offset: u32, data: &[u8]) {
        B::cmd_push_data(self.device.raw(), &mut self.raw, offset, data);
    }

    /// data must be `#[repr(C)]`
    pub fn push<T: Copy>(&mut self, value: &T) {
        let bytes = unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) };
        self.push_data(0, bytes);
    }

    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        B::cmd_dispatch(self.device.raw(), &mut self.raw, x, y, z);
    }

    pub fn dispatch_indirect(&mut self, buffer: BufferHandle, offset: u64) {
        let buffers = self.device.buffers();
        B::cmd_dispatch_indirect(self.device.raw(), &mut self.raw, &get!(buffers, buffer).raw, offset);
    }

    pub fn begin_rendering(&mut self, desc: &RenderingDesc) {
        let views = self.device.attachment_views();
        let color_refs: Vec<_> = desc.color.iter().map(|a| (get!(views, a.view), a.resolve.map(|r| get!(views, r.view)))).collect();
        let depth_refs = desc.depth.map(|a| (get!(views, a.view), a.resolve.map(|r| get!(views, r.view))));
        let color: Vec<BackendColorAttachment<B>> = desc.color.iter().zip(&color_refs).map(|(a, (view, resolve))| BackendColorAttachment {
            view: &view.raw,
            load: a.load,
            store: a.store,
            clear: a.clear,
            resolve: a.resolve.zip(resolve.as_ref()).map(|(r, view)| (&view.raw, r.mode)),
        }).collect();
        let depth = desc.depth.zip(depth_refs.as_ref()).map(|(a, (view, resolve))| BackendDepthAttachment {
            view: &view.raw,
            load: a.load,
            store: a.store,
            clear_depth: a.clear_depth,
            clear_stencil: a.clear_stencil,
            resolve: a.resolve.zip(resolve.as_ref()).map(|(r, view)| (&view.raw, r.mode)),
        });
        B::cmd_begin_rendering(self.device.raw(), &mut self.raw, &BackendRendering { area: desc.area, color: &color, depth, view_mask: desc.view_mask });
    }

    pub fn end_rendering(&mut self) {
        B::cmd_end_rendering(self.device.raw(), &mut self.raw);
    }

    pub fn set_viewport(&mut self, viewport: &Viewport) {
        self.set_viewports(0, std::slice::from_ref(viewport));
    }

    pub fn set_viewports(&mut self, first: u32, viewports: &[Viewport]) {
        B::cmd_set_viewports(self.device.raw(), &mut self.raw, first, viewports);
    }

    pub fn set_scissor(&mut self, scissor: &Rect2D) {
        self.set_scissors(0, std::slice::from_ref(scissor));
    }

    pub fn set_scissors(&mut self, first: u32, scissors: &[Rect2D]) {
        B::cmd_set_scissors(self.device.raw(), &mut self.raw, first, scissors);
    }

    pub fn set_dynamic(&mut self, state: DynamicState) {
        B::cmd_set_dynamic(self.device.raw(), &mut self.raw, state);
    }

    pub fn bind_vertex_buffers(&mut self, first_binding: u32, buffers: &[(BufferHandle, u64)]) {
        let refs: Vec<_> = buffers.iter().map(|(b, _)| get!(self.device.buffers(), *b)).collect();
        let resolved: Vec<(&B::Buffer, u64)> = refs.iter().zip(buffers).map(|(entry, (_, offset))| (&entry.raw, *offset)).collect();
        B::cmd_bind_vertex_buffers(self.device.raw(), &mut self.raw, first_binding, &resolved);
    }

    pub fn bind_index_buffer(&mut self, buffer: BufferHandle, offset: u64, index_type: IndexType) {
        let buffers = self.device.buffers();
        B::cmd_bind_index_buffer(self.device.raw(), &mut self.raw, &get!(buffers, buffer).raw, offset, index_type);
    }

    pub fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        B::cmd_draw(self.device.raw(), &mut self.raw, vertices, instances, first_vertex, first_instance);
    }

    pub fn draw_indexed(&mut self, indices: u32, instances: u32, first_index: u32, vertex_offset: i32, first_instance: u32) {
        B::cmd_draw_indexed(self.device.raw(), &mut self.raw, indices, instances, first_index, vertex_offset, first_instance);
    }

    pub fn draw_mesh_tasks(&mut self, x: u32, y: u32, z: u32) {
        B::cmd_draw_mesh_tasks(self.device.raw(), &mut self.raw, x, y, z);
    }

    /// Reads `draw_count` `DrawMeshTasksIndirectArgs` from `buffer`, `stride` bytes apart.
    pub fn draw_mesh_tasks_indirect(&mut self, buffer: BufferHandle, offset: u64, draw_count: u32, stride: u32) {
        let buffers = self.device.buffers();
        B::cmd_draw_mesh_tasks_indirect(self.device.raw(), &mut self.raw, &get!(buffers, buffer).raw, offset, draw_count, stride);
    }

    pub fn fill_buffer(&mut self, buffer: BufferHandle, offset: u64, size: Option<u64>, value: u32) {
        let buffers = self.device.buffers();
        B::cmd_fill_buffer(self.device.raw(), &mut self.raw, &get!(buffers, buffer).raw, offset, size, value);
    }

    /// Inline update, at most 65536 bytes.
    pub fn update_buffer(&mut self, buffer: BufferHandle, offset: u64, data: &[u8]) {
        let buffers = self.device.buffers();
        B::cmd_update_buffer(self.device.raw(), &mut self.raw, &get!(buffers, buffer).raw, offset, data);
    }

    pub fn copy_buffer(&mut self, src: BufferHandle, dst: BufferHandle, regions: &[BufferCopy]) {
        let buffers = self.device.buffers();
        B::cmd_copy_buffer(self.device.raw(), &mut self.raw, &get!(buffers, src).raw, &get!(buffers, dst).raw, regions);
    }

    pub fn copy_buffer_to_image(&mut self, src: BufferHandle, dst: ImageHandle, dst_layout: ImageLayout, regions: &[BufferImageCopy]) {
        let buffers = self.device.buffers();
        let images = self.device.images();
        B::cmd_copy_buffer_to_image(self.device.raw(), &mut self.raw, &get!(buffers, src).raw, &get!(images, dst).raw, dst_layout, regions);
    }

    pub fn copy_image_to_buffer(&mut self, src: ImageHandle, src_layout: ImageLayout, dst: BufferHandle, regions: &[BufferImageCopy]) {
        let buffers = self.device.buffers();
        let images = self.device.images();
        B::cmd_copy_image_to_buffer(self.device.raw(), &mut self.raw, &get!(images, src).raw, src_layout, &get!(buffers, dst).raw, regions);
    }

    pub fn blit_image(&mut self, src: ImageHandle, src_layout: ImageLayout, dst: ImageHandle, dst_layout: ImageLayout, regions: &[ImageBlit], filter: Filter) {
        let images = self.device.images();
        B::cmd_blit_image(self.device.raw(), &mut self.raw, &get!(images, src).raw, src_layout, &get!(images, dst).raw, dst_layout, regions, filter);
    }

    pub fn clear_color_image(&mut self, image: ImageHandle, layout: ImageLayout, color: ClearColor, range: SubresourceRange) {
        let images = self.device.images();
        B::cmd_clear_color_image(self.device.raw(), &mut self.raw, &get!(images, image).raw, layout, color, range);
    }

    /// Queries MUST be reset before they are written again.
    pub fn reset_timestamps(&mut self, pool: TimestampPoolHandle, first: u32, count: u32) {
        let pools = self.device.timestamp_pools();
        B::cmd_reset_timestamps(self.device.raw(), &mut self.raw, &get!(pools, pool), first, count);
    }

    /// Writes the GPU time once all earlier work has passed `stages`.
    pub fn write_timestamp(&mut self, pool: TimestampPoolHandle, index: u32, stages: Stages) {
        let pools = self.device.timestamp_pools();
        B::cmd_write_timestamp(self.device.raw(), &mut self.raw, &get!(pools, pool), index, stages);
    }

    pub fn begin_label(&mut self, name: &str) {
        B::cmd_begin_label(self.device.raw(), &mut self.raw, name);
    }

    pub fn end_label(&mut self) {
        B::cmd_end_label(self.device.raw(), &mut self.raw);
    }
}
