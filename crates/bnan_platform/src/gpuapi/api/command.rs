use crate::gpuapi::api::handle::AttachmentViewHandle;
use crate::gpuapi::api::image::{Extent2D, Extent3D, Offset2D, Offset3D};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoadOp {
    Load,
    Clear,
    DontCare,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StoreOp {
    Store,
    DontCare,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClearColor {
    Float([f32; 4]),
    Uint([u32; 4]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResolveMode {
    SampleZero,
    Average,
    Min,
    Max,
}

#[derive(Clone, Copy, Debug)]
pub struct Resolve {
    pub view: AttachmentViewHandle,
    pub mode: ResolveMode,
}

#[derive(Clone, Copy, Debug)]
pub struct ColorAttachment {
    pub view: AttachmentViewHandle,
    pub load: LoadOp,
    pub store: StoreOp,
    pub clear: ClearColor,
    pub resolve: Option<Resolve>,
}

#[derive(Clone, Copy, Debug)]
pub struct DepthAttachment {
    pub view: AttachmentViewHandle,
    pub load: LoadOp,
    pub store: StoreOp,
    pub clear_depth: f32,
    pub clear_stencil: u32,
    pub resolve: Option<Resolve>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Rect2D {
    pub offset: Offset2D,
    pub extent: Extent2D,
}

#[derive(Clone, Copy, Debug)]
pub struct RenderingDesc<'a> {
    pub area: Rect2D,
    pub color: &'a [ColorAttachment],
    pub depth: Option<DepthAttachment>,
    /// Multiview: bit `i` renders view `i`. 0 = off.
    pub view_mask: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

impl Viewport {
    pub fn from_extent(extent: Extent2D) -> Viewport {
        Viewport { x: 0.0, y: 0.0, width: extent.width as f32, height: extent.height as f32, min_depth: 0.0, max_depth: 1.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferImageCopy {
    pub buffer_offset: u64,

    /// related to packing of the buffer, most of the time this is 0.
    pub row_length: u32,
    /// related to packing of the buffer, most of the time this is 0.
    pub image_height: u32,

    pub mip: u32,
    pub base_layer: u32,
    pub layer_count: u32,
    pub image_offset: Offset3D,
    pub image_extent: Extent3D,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageBlit {
    pub src_mip: u32,
    pub src_bounds: [Offset3D; 2],
    pub dst_mip: u32,
    pub dst_bounds: [Offset3D; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawMeshTasksIndirectArgs {
    pub group_count_x: u32,
    pub group_count_y: u32,
    pub group_count_z: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DispatchIndirectArgs {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexType {
    U16,
    U32,
}
