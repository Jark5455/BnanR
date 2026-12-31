use crate::gpuapi::api::handle::BufferHandle;
use crate::gpuapi::api::image::{ImageLayout, ImageViewDesc};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResourceIndex(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerIndex(pub u32);

#[derive(Clone, Copy, Debug)]
pub enum ResourceDescriptor {
    SampledImage { view: ImageViewDesc, layout: ImageLayout },
    StorageImage { view: ImageViewDesc },
    UniformBuffer { buffer: BufferHandle, offset: u64, size: Option<u64> },
    StorageBuffer { buffer: BufferHandle, offset: u64, size: Option<u64> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BindingKind {
    SampledImage,
    StorageImage,
    CombinedImageSampler,
    Sampler,
    UniformBuffer,
    StorageBuffer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BindingSource {
    Heap { resource: u32, sampler: Option<SamplerIndex> },
    PushIndex { push_offset: u32, sampler_push_offset: Option<u32> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShaderBinding {
    pub set: u32,
    pub binding: u32,
    pub count: u32,
    pub kind: BindingKind,
    pub source: BindingSource,
}

impl ShaderBinding {
    /// An unbounded `textures[]`-style array covering the whole resource heap.
    pub fn whole_heap(set: u32, binding: u32, kind: BindingKind, heap_size: u32) -> ShaderBinding {
        ShaderBinding { set, binding, count: heap_size, kind, source: BindingSource::Heap { resource: 0, sampler: None } }
    }
}
