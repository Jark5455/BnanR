use bitflags::bitflags;

use crate::gpuapi::api::buffer::Sharing;
use crate::gpuapi::api::format::Format;
use crate::gpuapi::api::handle::{ImageHandle, MemoryPoolHandle};

bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct ImageUsage: u32 {
        const TRANSFER_SRC             = 1 << 0;
        const TRANSFER_DST             = 1 << 1;
        const SAMPLED                  = 1 << 2;
        const STORAGE                  = 1 << 3;
        const COLOR_ATTACHMENT         = 1 << 4;
        const DEPTH_STENCIL_ATTACHMENT = 1 << 5;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Extent2D {
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Extent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

impl Extent3D {
    pub const fn new_2d(width: u32, height: u32) -> Extent3D {
        Extent3D { width, height, depth: 1 }
    }

    pub fn mip(self, level: u32) -> Extent3D {
        Extent3D {
            width: (self.width >> level).max(1),
            height: (self.height >> level).max(1),
            depth: (self.depth >> level).max(1),
        }
    }

    /// Full mip chain length down to 1x1x1.
    pub fn mip_count(self) -> u32 {
        32 - self.width.max(self.height).max(self.depth).max(1).leading_zeros()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Offset2D {
    pub x: i32,
    pub y: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Offset3D {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageDimension {
    D2,
    D3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SampleCount {
    X1 = 1,
    X2 = 2,
    X4 = 4,
    X8 = 8,
    X16 = 16,
    X32 = 32,
    X64 = 64,
}

#[derive(Clone, Copy, Debug)]
pub struct ImageDesc<'a> {
    pub dimension: ImageDimension,
    pub extent: Extent3D,
    pub format: Format,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: SampleCount,
    pub usage: ImageUsage,
    pub sharing: Sharing,
    pub pool: Option<MemoryPoolHandle>,
    pub name: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageLayout {
    Undefined,
    General,
    ColorAttachment,
    DepthStencilAttachment,
    DepthStencilReadOnly,
    ShaderReadOnly,
    TransferSrc,
    TransferDst,
    Present,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SubresourceRange {
    pub base_mip: u32,
    pub mip_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
}

impl SubresourceRange {
    pub const REMAINING: u32 = u32::MAX;
    pub const ALL: SubresourceRange = SubresourceRange { base_mip: 0, mip_count: Self::REMAINING, base_layer: 0, layer_count: Self::REMAINING };

    pub const fn mip(level: u32) -> SubresourceRange {
        SubresourceRange { base_mip: level, mip_count: 1, base_layer: 0, layer_count: Self::REMAINING }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ImageViewDesc {
    pub image: ImageHandle,
    pub range: SubresourceRange,
}

impl ImageViewDesc {
    pub fn whole(image: ImageHandle) -> ImageViewDesc {
        ImageViewDesc { image, range: SubresourceRange::ALL }
    }
}
