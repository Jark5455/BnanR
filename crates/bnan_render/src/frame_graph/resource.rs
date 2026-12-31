use anyhow::Result;

use bnan_platform::gpuapi::api::{self as gapi, *};
use bnan_platform::gpuapi::{Device, FRAMES_IN_FLIGHT};

use crate::frame_graph::schedule::{Lifetime, ResId};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageId(pub(crate) ResId);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferId(pub(crate) ResId);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageStreamId(pub(crate) ResId);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferSetId(pub(crate) ResId);

#[derive(Clone, Copy, Debug)]
pub enum SizePolicy {
    Swapchain,
    Scaled(u32, u32),
    Fixed(Extent2D),
}

#[derive(Clone, Copy, Debug)]
pub struct ImageDesc {
    pub format: Format,
    pub size: SizePolicy,
    pub samples: SampleCount,
    pub depth: u32,
}

impl ImageDesc {
    pub fn new(format: Format) -> Self {
        Self { format, size: SizePolicy::Swapchain, samples: SampleCount::X1, depth: 1 }
    }

    pub fn volume(mut self, extent: Extent3D) -> Self {
        self.size = SizePolicy::Fixed(Extent2D { width: extent.width, height: extent.height });
        self.depth = extent.depth;
        self
    }

    pub fn msaa(mut self, samples: SampleCount) -> Self { self.samples = samples; self }
    pub fn scaled(mut self, num: u32, den: u32) -> Self { self.size = SizePolicy::Scaled(num, den); self }
    pub fn fixed(mut self, extent: Extent2D) -> Self { self.size = SizePolicy::Fixed(extent); self }

    pub fn resolve_extent(&self, swapchain: Extent2D) -> Extent2D {
        match self.size {
            SizePolicy::Swapchain => Extent2D { width: swapchain.width.max(1), height: swapchain.height.max(1) },
            SizePolicy::Scaled(n, d) => Extent2D {
                width: (swapchain.width * n / d.max(1)).max(1),
                height: (swapchain.height * n / d.max(1)).max(1),
            },
            SizePolicy::Fixed(e) => e,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BufferDesc {
    pub size: u64,
    pub memory: MemoryLocation,
    pub uniform: bool,
}

impl BufferDesc {
    pub fn new(size: u64) -> Self {
        Self { size, memory: MemoryLocation::GpuOnly, uniform: false }
    }

    pub fn upload(mut self) -> Self { self.memory = MemoryLocation::CpuToGpu; self }
    pub fn readback(mut self) -> Self { self.memory = MemoryLocation::GpuToCpu; self }
    pub fn uniform(mut self) -> Self { self.uniform = true; self }

    fn usage(&self) -> BufferUsage {
        let shader = if self.uniform { BufferUsage::UNIFORM } else { BufferUsage::STORAGE };
        shader | BufferUsage::DEVICE_ADDRESS | BufferUsage::INDIRECT | BufferUsage::TRANSFER_SRC | BufferUsage::TRANSFER_DST
    }
}

pub(crate) fn copies(lifetime: Lifetime) -> usize {
    match lifetime {
        Lifetime::PerFrame => FRAMES_IN_FLIGHT,
        Lifetime::History { .. } => 2,
        _ => 1,
    }
}

pub(crate) fn copy_index(lifetime: Lifetime, offset: usize, frame: u64) -> usize {
    match lifetime {
        Lifetime::PerFrame => (frame % FRAMES_IN_FLIGHT as u64) as usize,
        Lifetime::History { .. } => ((frame + offset as u64) % 2) as usize,
        _ => 0,
    }
}

pub(crate) struct ImageBacking {
    pub name: String,
    pub desc: ImageDesc,
    pub copies: usize,
    pub usage: ImageUsage,
    pub images: Vec<ImageHandle>,
    pub views: Vec<AttachmentViewHandle>,
    pub sampled: Vec<Option<ResourceIndex>>,
    pub storage: Vec<Option<ResourceIndex>>,
    pub extent: Extent2D,
}

impl ImageBacking {
    pub fn new(gpu: &Device, name: &str, desc: ImageDesc, copies: usize) -> Self {
        let mut usage = gpu.supported_image_usage(desc.format);
        if desc.samples != SampleCount::X1 {
            usage.remove(ImageUsage::STORAGE);
        }
        if desc.depth > 1 {
            usage.remove(ImageUsage::COLOR_ATTACHMENT | ImageUsage::DEPTH_STENCIL_ATTACHMENT);
        }
        Self {
            name: name.to_string(),
            desc,
            copies,
            usage,
            images: Vec::new(),
            views: Vec::new(),
            sampled: vec![None; copies],
            storage: vec![None; copies],
            extent: Extent2D::default(),
        }
    }

    pub fn realize(&mut self, gpu: &Device, swapchain: Extent2D) -> Result<()> {
        self.release(gpu);
        self.extent = self.desc.resolve_extent(swapchain);
        let desc = gapi::ImageDesc {
            dimension: if self.desc.depth > 1 { ImageDimension::D3 } else { ImageDimension::D2 },
            extent: Extent3D { width: self.extent.width, height: self.extent.height, depth: self.desc.depth },
            format: self.desc.format,
            mip_levels: 1,
            array_layers: 1,
            samples: self.desc.samples,
            usage: self.usage,
            sharing: Sharing::Exclusive,
            pool: None,
            name: &self.name,
        };
        let attachment = self.usage.intersects(ImageUsage::COLOR_ATTACHMENT | ImageUsage::DEPTH_STENCIL_ATTACHMENT);
        for copy in 0..self.copies {
            let image = gpu.create_image(&desc)?;
            self.images.push(image);
            if attachment {
                self.views.push(gpu.create_attachment_view(&ImageViewDesc::whole(image))?);
            }
            let view = ImageViewDesc::whole(image);
            if self.usage.contains(ImageUsage::SAMPLED) {
                put_descriptor(gpu, &mut self.sampled[copy], ResourceDescriptor::SampledImage { view, layout: ImageLayout::ShaderReadOnly })?;
            }
            if self.usage.contains(ImageUsage::STORAGE) {
                put_descriptor(gpu, &mut self.storage[copy], ResourceDescriptor::StorageImage { view })?;
            }
        }
        Ok(())
    }

    pub fn release(&mut self, gpu: &Device) {
        for view in self.views.drain(..) {
            gpu.destroy_attachment_view(view);
        }
        for image in self.images.drain(..) {
            gpu.destroy_image(image);
        }
    }

    pub fn destroy(&mut self, gpu: &Device) {
        self.release(gpu);
        for index in self.sampled.drain(..).chain(self.storage.drain(..)).flatten() {
            gpu.destroy_descriptor(index);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuBuffer {
    pub buffer: BufferHandle,
    pub address: u64,
    pub index: Option<ResourceIndex>,
}

impl GpuBuffer {
    pub fn index(&self) -> ResourceIndex {
        self.index.expect("this buffer has no descriptor")
    }
}

pub(crate) struct BufferBacking {
    pub name: String,
    pub memory: MemoryLocation,
    pub sharing: Sharing,
    pub imported: bool,
    pub copies: Vec<GpuBuffer>,
}

impl BufferBacking {
    pub fn new(gpu: &Device, name: &str, desc: BufferDesc, copies: usize) -> Result<Self> {
        let raw = gapi::BufferDesc {
            size: desc.size,
            usage: desc.usage(),
            memory: desc.memory,
            sharing: Sharing::Concurrent,
            pool: None,
            name,
        };
        let copies = (0..copies).map(|_| {
            let buffer = gpu.create_buffer(&raw)?;
            let descriptor = match desc.uniform {
                true => ResourceDescriptor::UniformBuffer { buffer, offset: 0, size: None },
                false => ResourceDescriptor::StorageBuffer { buffer, offset: 0, size: None },
            };
            Ok(GpuBuffer { buffer, address: gpu.buffer_device_address(buffer)?, index: Some(gpu.create_descriptor(&descriptor)?) })
        }).collect::<Result<Vec<_>>>()?;
        Ok(Self { name: name.to_string(), memory: desc.memory, sharing: Sharing::Concurrent, imported: false, copies })
    }

    pub fn imported(gpu: &Device, name: &str, buffers: &[BufferHandle], sharing: Sharing) -> Result<Self> {
        let copies = buffers.iter().map(|&buffer| Ok(GpuBuffer { buffer, address: gpu.buffer_device_address(buffer)?, index: None })).collect::<Result<Vec<_>>>()?;
        Ok(Self { name: name.to_string(), memory: MemoryLocation::GpuOnly, sharing, imported: true, copies })
    }

    pub fn destroy(&mut self, gpu: &Device) {
        for copy in self.copies.drain(..) {
            if let Some(index) = copy.index {
                gpu.destroy_descriptor(index);
            }
            if !self.imported {
                gpu.destroy_buffer(copy.buffer);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamImage {
    pub image: ImageHandle,
    pub range: SubresourceRange,
}

pub type StreamProvider = Box<dyn Fn(usize) -> Vec<StreamImage> + Send + Sync>;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Physical {
    Image { backing: usize, offset: usize },
    Buffer { backing: usize },
    Swapchain,
    Virtual,
    ImageStream { stream: usize },
}

fn put_descriptor(gpu: &Device, slot: &mut Option<ResourceIndex>, descriptor: ResourceDescriptor) -> Result<()> {
    match slot {
        Some(index) => gpu.update_descriptor(*index, &descriptor),
        None => {
            *slot = Some(gpu.create_descriptor(&descriptor)?);
            Ok(())
        }
    }
}
