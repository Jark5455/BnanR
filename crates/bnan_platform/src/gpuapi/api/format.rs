#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    Undefined,

    R8Unorm,
    R8G8B8A8Unorm,
    R8G8B8A8Srgb,
    B8G8R8A8Unorm,
    B8G8R8A8Srgb,

    R16Sfloat,
    R16G16Sfloat,
    R16G16B16A16Sfloat,

    R32Uint,
    R32Sfloat,
    R32G32Uint,
    R32G32Sfloat,
    R32G32B32Uint,
    R32G32B32Sfloat,
    R32G32B32A32Uint,
    R32G32B32A32Sfloat,

    Bc5Unorm,
    Bc7Unorm,
    Bc7Srgb,

    D16Unorm,
    D32Sfloat,
    D24UnormS8Uint,
    D32SfloatS8Uint,
}

impl Format {
    pub fn is_depth(self) -> bool {
        matches!(self, Format::D16Unorm | Format::D32Sfloat | Format::D24UnormS8Uint | Format::D32SfloatS8Uint)
    }

    pub fn has_stencil(self) -> bool {
        matches!(self, Format::D24UnormS8Uint | Format::D32SfloatS8Uint)
    }

    pub fn is_block_compressed(self) -> bool {
        matches!(self, Format::Bc5Unorm | Format::Bc7Unorm | Format::Bc7Srgb)
    }

    pub fn texel_size(self) -> Option<u32> {
        Some(match self {
            Format::Undefined | Format::Bc5Unorm | Format::Bc7Unorm | Format::Bc7Srgb => return None,
            Format::R8Unorm => 1,
            Format::R16Sfloat | Format::D16Unorm => 2,
            Format::R8G8B8A8Unorm | Format::R8G8B8A8Srgb | Format::B8G8R8A8Unorm | Format::B8G8R8A8Srgb
            | Format::R16G16Sfloat | Format::R32Uint | Format::R32Sfloat
            | Format::D32Sfloat | Format::D24UnormS8Uint => 4,
            Format::D32SfloatS8Uint => 8,
            Format::R16G16B16A16Sfloat | Format::R32G32Uint | Format::R32G32Sfloat => 8,
            Format::R32G32B32Uint | Format::R32G32B32Sfloat => 12,
            Format::R32G32B32A32Uint | Format::R32G32B32A32Sfloat => 16,
        })
    }
}
