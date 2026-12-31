use std::collections::HashMap;
use std::ops::Deref;

use anyhow::{bail, Result};
use bnan_foundation::jobs::{Access as StoreAccess, AccessKey, Res, Store, StoreMut};
use bnan_platform::gpuapi::api::*;
use bnan_platform::gpuapi::{CommandList, Device};

use crate::frame_graph::resource::{BufferId, BufferSetId, GpuBuffer, ImageId, ImageStreamId, Physical, StreamImage, StreamProvider};
use crate::frame_graph::schedule::ResId;
use crate::frame_graph::state::{BarrierSpec, Use};
use crate::frame_graph::{FrameInput, GraphResources};

pub type RecordFn = Box<dyn FnMut(&mut PassContext<'_>) -> Result<()> + Send>;

pub struct Pass {
    pub(crate) name: String,
    pub(crate) record: RecordFn,
}

impl Pass {
    pub fn new(name: &str, record: impl FnMut(&mut PassContext<'_>) -> Result<()> + Send + 'static) -> Self {
        Self { name: name.to_string(), record: Box::new(record) }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Attachment {
    pub(crate) image: ImageId,
    pub(crate) load: LoadOp,
    pub(crate) clear: ClearColor,
    pub(crate) resolve: Option<ImageId>,
}

impl Attachment {
    pub fn clear(image: ImageId) -> Self {
        Self { image, load: LoadOp::Clear, clear: ClearColor::Float([0.0, 0.0, 0.0, 1.0]), resolve: None }
    }

    pub fn load(image: ImageId) -> Self {
        Self { image, load: LoadOp::Load, clear: ClearColor::Float([0.0; 4]), resolve: None }
    }

    pub fn resolve(mut self, target: ImageId) -> Self {
        self.resolve = Some(target);
        self
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Want {
    Read,
    Write,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Image,
    Buffer,
    Set,
}

const TRANSFER_STAGES: Stages = Stages::COPY.union(Stages::BLIT).union(Stages::CLEAR);
const SHADER_READ: AccessFlags = AccessFlags::SHADER_STORAGE_READ.union(AccessFlags::UNIFORM_READ);
const SHADER_WRITE: AccessFlags = AccessFlags::SHADER_STORAGE_READ.union(AccessFlags::SHADER_STORAGE_WRITE);

fn shader_use(kind: Kind, want: Want, stages: Stages) -> Use {
    match (kind, want) {
        (Kind::Image, Want::Read) => Use::image(stages, AccessFlags::SHADER_SAMPLED_READ, ImageLayout::ShaderReadOnly),
        (Kind::Image, Want::Write) => Use::image(stages, SHADER_WRITE, ImageLayout::General),
        (Kind::Buffer, Want::Read) | (Kind::Set, Want::Read) => Use::buffer(stages, SHADER_READ),
        (Kind::Buffer, Want::Write) => Use::buffer(stages, SHADER_WRITE),
        (Kind::Set, Want::Write) => Use::buffer(stages, SHADER_WRITE).disjoint(),
    }
}

fn transfer_use(kind: Kind, want: Want) -> Use {
    match (kind, want) {
        (Kind::Image, Want::Read) => Use::image(TRANSFER_STAGES, AccessFlags::TRANSFER_READ, ImageLayout::TransferSrc),
        (Kind::Image, Want::Write) => Use::image(TRANSFER_STAGES, AccessFlags::TRANSFER_WRITE, ImageLayout::TransferDst),
        (_, Want::Read) => Use::buffer(TRANSFER_STAGES, AccessFlags::TRANSFER_READ),
        (Kind::Buffer, Want::Write) => Use::buffer(TRANSFER_STAGES, AccessFlags::TRANSFER_WRITE),
        (Kind::Set, Want::Write) => Use::buffer(TRANSFER_STAGES, AccessFlags::TRANSFER_WRITE).disjoint(),
    }
}

fn union(a: Access, b: Access) -> Access {
    Access::new(a.stages | b.stages, a.access | b.access)
}

fn merge(mut live: Vec<(ResId, Use)>, live_at: &[u32], explicit: &[(ResId, Use)]) -> Vec<(ResId, Use)> {
    for &(res, e) in explicit {
        let at = live_at[res.0] as usize;
        match (at < live.len()).then_some(at) {
            Some(i) if e.layout.is_none() || e.layout == live[i].1.layout => {
                let u = live[i].1;
                live[i].1 = Use { access: union(e.access, u.access), layout: e.layout, disjoint: e.disjoint && u.disjoint };
            }
            Some(i) => live[i].1 = e,
            None => live.push((res, e)),
        }
    }
    live
}

struct Tracked {
    res: ResId,
    decl: Use,
    layout: Option<ImageLayout>,
    since: Access,
}

pub struct PassContext<'a> {
    cl: CommandList<'a>,
    graph: &'a GraphResources,
    store: &'a Store,
    owners: &'a HashMap<AccessKey, Vec<ResId>>,
    input: &'a FrameInput,
    providers: &'a [StreamProvider],
    streams: &'a mut Vec<Option<Vec<StreamImage>>>,
    queue: QueueKind,
    name: &'a str,
    live: Vec<(ResId, Want)>,
    live_at: Vec<u32>,
    tracked: Vec<Tracked>,
    tracked_at: Vec<u32>,
    barrier_stamp: Vec<u32>,
    stamp: u32,
    pipeline_stages: Stages,
    rendering: bool,
    stages: Stages,
}

pub trait Track<'a> {
    type Read;
    type Write;
    fn read(self, cx: &mut PassContext<'a>) -> Self::Read;
    fn write(self, cx: &mut PassContext<'a>) -> Self::Write;
}

pub struct HostRef<'a, T>(StoreMut<'a, T>);

impl<T> Deref for HostRef<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<'a> Track<'a> for ImageId {
    type Read = ResourceIndex;
    type Write = ResourceIndex;

    fn read(self, cx: &mut PassContext<'a>) -> ResourceIndex {
        cx.want(self.0, Want::Read);
        cx.graph.sampled_index(self, cx.input.frame)
    }

    fn write(self, cx: &mut PassContext<'a>) -> ResourceIndex {
        cx.want(self.0, Want::Write);
        cx.graph.storage_index(self, cx.input.frame)
    }
}

impl<'a> Track<'a> for ImageStreamId {
    type Read = ();
    type Write = ();

    fn read(self, cx: &mut PassContext<'a>) {
        cx.want(self.0, Want::Read);
    }

    fn write(self, cx: &mut PassContext<'a>) {
        cx.want(self.0, Want::Write);
    }
}

impl<'a> Track<'a> for BufferId {
    type Read = GpuBuffer;
    type Write = GpuBuffer;

    fn read(self, cx: &mut PassContext<'a>) -> GpuBuffer {
        cx.want(self.0, Want::Read);
        cx.graph.gpu_buffer(self, cx.input.frame)
    }

    fn write(self, cx: &mut PassContext<'a>) -> GpuBuffer {
        cx.want(self.0, Want::Write);
        cx.graph.gpu_buffer(self, cx.input.frame)
    }
}

impl<'a> Track<'a> for BufferSetId {
    type Read = ();
    type Write = ();

    fn read(self, cx: &mut PassContext<'a>) {
        cx.want(self.0, Want::Read);
    }

    fn write(self, cx: &mut PassContext<'a>) {
        cx.want(self.0, Want::Write);
    }
}

impl<'a, T: 'static> Track<'a> for Res<T> {
    type Read = HostRef<'a, T>;
    type Write = StoreMut<'a, T>;

    fn read(self, cx: &mut PassContext<'a>) -> HostRef<'a, T> {
        cx.want_owned(self.key(), Want::Read);
        HostRef(cx.store.get_mut(self))
    }

    fn write(self, cx: &mut PassContext<'a>) -> StoreMut<'a, T> {
        cx.want_owned(self.key(), Want::Write);
        cx.store.get_mut(self)
    }
}

impl<'a> PassContext<'a> {
    pub(crate) fn new(
        cl: CommandList<'a>,
        graph: &'a GraphResources,
        store: &'a Store,
        owners: &'a HashMap<AccessKey, Vec<ResId>>,
        input: &'a FrameInput,
        providers: &'a [StreamProvider],
        streams: &'a mut Vec<Option<Vec<StreamImage>>>,
        queue: QueueKind,
        name: &'a str,
    ) -> Self {
        let resources = graph.resources.len();
        Self {
            cl, graph, store, owners, input, providers, streams, queue, name,
            live: Vec::new(), live_at: vec![u32::MAX; resources],
            tracked: Vec::new(), tracked_at: vec![u32::MAX; resources],
            barrier_stamp: vec![0; resources], stamp: 0,
            pipeline_stages: Stages::empty(), rendering: false, stages: Stages::empty(),
        }
    }

    pub fn read<T: Track<'a>>(&mut self, resource: T) -> T::Read {
        resource.read(self)
    }

    pub fn write<T: Track<'a>>(&mut self, resource: T) -> T::Write {
        resource.write(self)
    }

    pub fn get<T: 'static>(&self, resource: Res<T>) -> StoreMut<'a, T> {
        self.store.get_mut(resource)
    }

    pub fn gpu(&self) -> &'a Device {
        &self.graph.gpu
    }

    pub fn extent(&self) -> Extent2D {
        self.input.extent
    }

    pub fn frame(&self) -> u64 {
        self.input.frame
    }

    pub fn slot(&self) -> usize {
        self.input.slot
    }

    pub fn iteration(&self) -> u64 {
        self.input.iteration
    }

    pub fn completed_frame(&self) -> Option<u64> {
        self.input.completed
    }

    pub fn frame_time(&self) -> f32 {
        self.input.frame_time
    }

    pub fn backbuffer(&self) -> ImageId {
        ImageId(ResId(0))
    }

    pub fn buffer(&self, buffer: BufferId) -> GpuBuffer {
        self.graph.gpu_buffer(buffer, self.input.frame)
    }

    pub fn image(&self, image: ImageId) -> ImageHandle {
        self.graph.image_handle(image, self.input.frame, self.input.backbuffer.as_ref())
    }

    pub fn bind_pipeline(&mut self, pipeline: PipelineHandle) {
        self.pipeline_stages = self.graph.gpu.pipeline_stages(pipeline);
        self.cl.bind_pipeline(pipeline);
    }

    pub fn push<T: Copy>(&mut self, value: &T) {
        self.cl.push(value);
    }

    pub fn write_transient(&self, data: &[u8], align: u64) -> Result<TransientSlice> {
        self.cl.write_transient(data, align)
    }

    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) -> Result<()> {
        self.shader_action(Stages::COMPUTE_SHADER, &[])?;
        self.cl.dispatch(x, y, z);
        Ok(())
    }

    pub fn dispatch_indirect(&mut self, args: BufferId, offset: u64) -> Result<()> {
        let indirect = self.indirect(args);
        self.shader_action(Stages::COMPUTE_SHADER, &[indirect])?;
        self.cl.dispatch_indirect(self.buffer(args).buffer, offset);
        Ok(())
    }

    pub fn draw(&mut self, vertices: u32, instances: u32) -> Result<()> {
        self.shader_action(self.pipeline_stages, &[])?;
        self.cl.draw(vertices, instances, 0, 0);
        Ok(())
    }

    pub fn draw_mesh_tasks(&mut self, x: u32, y: u32, z: u32) -> Result<()> {
        self.shader_action(self.pipeline_stages, &[])?;
        self.cl.draw_mesh_tasks(x, y, z);
        Ok(())
    }

    pub fn draw_mesh_tasks_indirect(&mut self, args: BufferId, offset: u64, draw_count: u32, stride: u32) -> Result<()> {
        let indirect = self.indirect(args);
        self.shader_action(self.pipeline_stages, &[indirect])?;
        self.cl.draw_mesh_tasks_indirect(self.buffer(args).buffer, offset, draw_count, stride);
        Ok(())
    }

    pub fn fill(&mut self, buffer: BufferId, value: u32) -> Result<()> {
        self.transfer_action(&[(buffer.0, transfer_use(Kind::Buffer, Want::Write))])?;
        self.cl.fill_buffer(self.buffer(buffer).buffer, 0, None, value);
        Ok(())
    }

    pub fn fill_range(&mut self, buffer: BufferId, offset: u64, size: u64, value: u32) -> Result<()> {
        self.transfer_action(&[(buffer.0, transfer_use(Kind::Buffer, Want::Write))])?;
        self.cl.fill_buffer(self.buffer(buffer).buffer, offset, Some(size), value);
        Ok(())
    }

    pub fn update(&mut self, buffer: BufferId, offset: u64, data: &[u8]) -> Result<()> {
        self.transfer_action(&[(buffer.0, transfer_use(Kind::Buffer, Want::Write))])?;
        self.cl.update_buffer(self.buffer(buffer).buffer, offset, data);
        Ok(())
    }

    pub fn copy_buffer(&mut self, src: BufferId, dst: BufferId, regions: &[BufferCopy]) -> Result<()> {
        self.transfer_action(&[(src.0, transfer_use(Kind::Buffer, Want::Read)), (dst.0, transfer_use(Kind::Buffer, Want::Write))])?;
        self.cl.copy_buffer(self.buffer(src).buffer, self.buffer(dst).buffer, regions);
        Ok(())
    }

    pub fn blit(&mut self, src: ImageId, dst: ImageId, filter: Filter) -> Result<()> {
        self.transfer_action(&[(src.0, transfer_use(Kind::Image, Want::Read)), (dst.0, transfer_use(Kind::Image, Want::Write))])?;
        let (from, to) = (self.graph.image_extent(src, self.input), self.graph.image_extent(dst, self.input));
        let corner = |e: Extent2D| [Offset3D { x: 0, y: 0, z: 0 }, Offset3D { x: e.width as i32, y: e.height as i32, z: 1 }];
        let (src, dst) = (self.image(src), self.image(dst));
        self.cl.blit_image(src, ImageLayout::TransferSrc, dst, ImageLayout::TransferDst, &[ImageBlit { src_mip: 0, src_bounds: corner(from), dst_mip: 0, dst_bounds: corner(to) }], filter);
        Ok(())
    }

    pub fn render<R>(&mut self, color: &[Attachment], depth: Option<Attachment>, record: impl FnOnce(&mut Self) -> Result<R>) -> Result<R> {
        let color_use = Use::image(Stages::COLOR_ATTACHMENT_OUTPUT, AccessFlags::COLOR_ATTACHMENT_READ | AccessFlags::COLOR_ATTACHMENT_WRITE, ImageLayout::ColorAttachment);
        let depth_use = Use::image(Stages::EARLY_FRAGMENT_TESTS | Stages::LATE_FRAGMENT_TESTS, AccessFlags::DEPTH_STENCIL_READ | AccessFlags::DEPTH_STENCIL_WRITE, ImageLayout::DepthStencilAttachment);
        let mut uses: Vec<(ResId, Use)> = Vec::new();
        for a in color {
            uses.push((a.image.0, color_use));
            uses.extend(a.resolve.map(|r| (r.0, color_use)));
        }
        uses.extend(depth.map(|a| (a.image.0, depth_use)));
        self.stages |= uses.iter().fold(Stages::empty(), |s, (_, u)| s | u.access.stages);
        self.barrier_for(&uses)?;

        let (frame, backbuffer) = (self.input.frame, self.input.backbuffer.as_ref());
        let mut area = None;
        let colors: Vec<ColorAttachment> = color.iter().map(|a| {
            let (view, extent) = self.graph.view_of(a.image, frame, backbuffer);
            area.get_or_insert(extent);
            ColorAttachment {
                view,
                load: a.load,
                store: StoreOp::Store,
                clear: a.clear,
                resolve: a.resolve.map(|r| Resolve { view: self.graph.view_of(r, frame, backbuffer).0, mode: ResolveMode::Average }),
            }
        }).collect();
        let depth = depth.map(|a| {
            let (view, extent) = self.graph.view_of(a.image, frame, backbuffer);
            area.get_or_insert(extent);
            DepthAttachment { view, load: a.load, store: StoreOp::Store, clear_depth: 0.0, clear_stencil: 0, resolve: None }
        });
        let Some(extent) = area else { bail!("{}: render needs at least one attachment", self.name) };
        self.cl.begin_rendering(&RenderingDesc { area: Rect2D { offset: Offset2D { x: 0, y: 0 }, extent }, color: &colors, depth, view_mask: 0 });
        self.cl.set_viewport(&Viewport { x: 0.0, y: 0.0, width: extent.width as f32, height: extent.height as f32, min_depth: 0.0, max_depth: 1.0 });
        self.cl.set_scissor(&Rect2D { offset: Offset2D { x: 0, y: 0 }, extent });
        self.rendering = true;
        let result = record(self);
        self.rendering = false;
        self.cl.end_rendering();
        result
    }

    pub fn copy_buffer_to_image(&mut self, stream: ImageStreamId, staging: BufferHandle, image: ImageHandle, regions: &[BufferImageCopy]) -> Result<()> {
        let Physical::ImageStream { stream: index } = self.graph.physical(stream.0) else { unreachable!() };
        self.load_stream(index);
        if !self.streams[index].iter().flatten().any(|s| s.image == image) {
            bail!("{}: {:?} is not in {} for this slot", self.name, image, self.graph.resource_name(stream.0));
        }
        self.transfer_action(&[(stream.0, transfer_use(Kind::Image, Want::Write))])?;
        self.cl.copy_buffer_to_image(staging, image, ImageLayout::TransferDst, regions);
        Ok(())
    }

    pub fn copy_image_to_buffer(&mut self, src: ImageId, dst: BufferId) -> Result<()> {
        self.transfer_action(&[(src.0, transfer_use(Kind::Image, Want::Read)), (dst.0, transfer_use(Kind::Buffer, Want::Write))])?;
        let extent = self.graph.image_extent(src, self.input);
        let (image, buffer) = (self.image(src), self.buffer(dst).buffer);
        self.cl.copy_image_to_buffer(image, ImageLayout::TransferSrc, buffer, &[BufferImageCopy {
            buffer_offset: 0, row_length: 0, image_height: 0, mip: 0, base_layer: 0, layer_count: 1,
            image_offset: Offset3D { x: 0, y: 0, z: 0 }, image_extent: Extent3D::new_2d(extent.width, extent.height),
        }]);
        Ok(())
    }

    pub(crate) fn screenshot(&self) -> bool {
        self.input.screenshot
    }

    pub fn copy_into(&mut self, set: BufferSetId, staging: BufferHandle, dst: BufferHandle, regions: &[BufferCopy]) -> Result<()> {
        self.transfer_action(&[(set.0, transfer_use(Kind::Set, Want::Write))])?;
        self.cl.copy_buffer(staging, dst, regions);
        Ok(())
    }

    pub fn reset_timestamps(&mut self, pool: TimestampPoolHandle, first: u32, count: u32) {
        self.cl.reset_timestamps(pool, first, count);
    }

    pub fn write_timestamp(&mut self, pool: TimestampPoolHandle, index: u32, stages: Stages) {
        self.cl.write_timestamp(pool, index, stages);
    }

    fn kind(&self, res: ResId) -> Kind {
        match self.graph.physical(res) {
            Physical::Image { .. } | Physical::Swapchain | Physical::ImageStream { .. } => Kind::Image,
            Physical::Buffer { .. } => Kind::Buffer,
            Physical::Virtual => Kind::Set,
        }
    }

    fn load_stream(&mut self, stream: usize) {
        if self.streams[stream].is_none() {
            self.streams[stream] = Some((self.providers[stream])(self.input.slot));
        }
    }

    fn want(&mut self, res: ResId, want: Want) {
        if let Physical::ImageStream { stream } = self.graph.physical(res) {
            self.load_stream(stream);
        }
        match self.live_at[res.0] {
            u32::MAX => {
                self.live_at[res.0] = self.live.len() as u32;
                self.live.push((res, want));
            }
            at if want == Want::Write => self.live[at as usize].1 = Want::Write,
            _ => {}
        }
    }

    fn want_owned(&mut self, key: AccessKey, want: Want) {
        let Some(owned) = self.owners.get(&key) else { return };
        for &res in owned {
            let want = if self.kind(res) == Kind::Set { Want::Read } else { want };
            self.want(res, want);
        }
    }

    fn indirect(&self, args: BufferId) -> (ResId, Use) {
        (args.0, Use::buffer(Stages::DRAW_INDIRECT, AccessFlags::INDIRECT_COMMAND_READ))
    }

    fn shader_action(&mut self, stages: Stages, explicit: &[(ResId, Use)]) -> Result<()> {
        self.stages |= stages;
        let live: Vec<(ResId, Use)> = self.live.iter().map(|&(res, want)| (res, shader_use(self.kind(res), want, stages))).collect();
        let uses = merge(live, &self.live_at, explicit);
        self.barrier_for(&uses)
    }

    fn transfer_action(&mut self, explicit: &[(ResId, Use)]) -> Result<()> {
        self.stages |= TRANSFER_STAGES;
        if self.rendering {
            bail!("{}: transfer commands cannot run inside render()", self.name);
        }
        let live: Vec<(ResId, Use)> = match self.queue {
            QueueKind::Transfer => self.live.iter().map(|&(res, want)| (res, transfer_use(self.kind(res), want))).collect(),
            _ => Vec::new(),
        };
        let uses = merge(live, &self.live_at, explicit);
        self.barrier_for(&uses)
    }

    fn barrier_for(&mut self, uses: &[(ResId, Use)]) -> Result<()> {
        let mut barriers: Vec<(ResId, BarrierSpec)> = Vec::new();
        self.stamp += 1;
        for &(res, u) in uses {
            if self.tracked_at[res.0] == u32::MAX {
                self.tracked_at[res.0] = self.tracked.len() as u32;
                self.tracked.push(Tracked { res, decl: u, layout: u.layout, since: u.access });
                continue;
            }
            let t = &mut self.tracked[self.tracked_at[res.0] as usize];
            t.decl = Use { access: union(t.decl.access, u.access), layout: t.decl.layout, disjoint: t.decl.disjoint && u.disjoint };
            let layout_change = matches!((t.layout, u.layout), (Some(old), Some(new)) if old != new);
            let hazard = layout_change || (!(t.decl.disjoint && u.disjoint) && (t.since.access.is_write() || u.writes()));
            if !hazard {
                t.since = union(t.since, u.access);
                continue;
            }
            if self.barrier_stamp[res.0] == self.stamp {
                bail!("{}: {} is used twice in one command", self.name, self.graph.resource_name(res));
            }
            self.barrier_stamp[res.0] = self.stamp;
            barriers.push((res, BarrierSpec {
                src: Access::new(t.since.stages, t.since.access.writes_only()),
                dst: u.access,
                old_layout: t.layout,
                new_layout: u.layout.or(t.layout),
                transfer: None,
            }));
            t.since = u.access;
            t.layout = u.layout.or(t.layout);
        }
        if barriers.is_empty() {
            return Ok(());
        }
        if self.rendering {
            bail!("{}: {} needs a barrier inside render(); touch it before render() or split the pass", self.name, self.graph.resource_name(barriers[0].0));
        }
        self.graph.emit(&mut self.cl, &barriers, self.input, self.streams);
        Ok(())
    }

    pub(crate) fn finish(mut self) -> (CommandList<'a>, Vec<(ResId, Use)>, Stages) {
        let mut restore = Vec::new();
        for t in &mut self.tracked {
            if t.layout != t.decl.layout {
                restore.push((t.res, BarrierSpec {
                    src: Access::new(t.since.stages, t.since.access.writes_only()),
                    dst: Access::new(t.decl.access.stages, t.decl.access.access),
                    old_layout: t.layout,
                    new_layout: t.decl.layout,
                    transfer: None,
                }));
            }
        }
        if !restore.is_empty() {
            self.graph.emit(&mut self.cl, &restore, self.input, self.streams);
        }
        let uses = self.tracked.iter().map(|t| (t.res, t.decl)).collect();
        (self.cl, uses, self.stages)
    }
}
