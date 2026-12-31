use std::sync::Arc;
use anyhow::*;
use ash::*;
use vk_mem::*;

use crate::gpuapi::api::{BufferImageCopy, Extent2D, ImageDesc, ImageDimension, ImageViewDesc, MemoryLocation, Sharing, SubresourceRange};
use crate::gpuapi::backend::vulkan::convert;
use crate::gpuapi::backend::vulkan::device::BnanDevice;
use crate::gpuapi::backend::vulkan::memory_pool::{allocation_info, BnanMemoryPool};

pub struct BnanImage {
    pub device: Arc<BnanDevice>,
    pub image: vk::Image,
    pub image_allocation: Option<Allocation>,
    pub image_type: vk::ImageType,
    pub image_extent: vk::Extent3D,
    pub format: vk::Format,
    pub mip_levels: u32,
    pub owned: bool,
}

unsafe impl Send for BnanImage {}
unsafe impl Sync for BnanImage {}

impl Drop for BnanImage {
    fn drop(&mut self) {
        if self.owned {
            unsafe {
                if let Some(mut alloc) = self.image_allocation.take() {
                    self.device.allocator.destroy_image(self.image, &mut alloc);
                }
            }
        }
    }
}

impl BnanImage {
    pub fn new(device: Arc<BnanDevice>, desc: &ImageDesc, pool: Option<&BnanMemoryPool>) -> Result<BnanImage> {
        let (image, image_allocation) = Self::create_image(device.clone(), desc, pool)?;

        Ok (BnanImage {
            device,
            image,
            image_allocation: Some(image_allocation),
            image_type: Self::image_type(desc.dimension),
            image_extent: convert::extent3d(desc.extent),
            format: convert::format(desc.format),
            mip_levels: desc.mip_levels,
            owned: true,
        })
    }

    pub fn from_image(device: Arc<BnanDevice>, image: vk::Image, format: vk::Format, image_extent: Extent2D) -> BnanImage {
        BnanImage {
            device,
            image,
            image_allocation: None,
            image_type: vk::ImageType::TYPE_2D,
            image_extent: vk::Extent3D { width: image_extent.width, height: image_extent.height, depth: 1 },
            format,
            mip_levels: 1,
            owned: false
        }
    }

    pub fn calculate_mip_levels(extent: vk::Extent3D) -> u32 {
        let max_dim = extent.width.max(extent.height).max(extent.depth) as f32;
        (max_dim.log2().floor() as u32) + 1
    }

    pub fn mip_extent(&self, mip_level: u32) -> vk::Extent3D {
        vk::Extent3D {
            width: (self.image_extent.width >> mip_level).max(1),
            height: (self.image_extent.height >> mip_level).max(1),
            depth: (self.image_extent.depth >> mip_level).max(1),
        }
    }

    pub fn subresource_range(&self, range: SubresourceRange) -> vk::ImageSubresourceRange {
        let remaining = |count: u32, all: u32| if count == SubresourceRange::REMAINING { all } else { count };
        vk::ImageSubresourceRange::default()
            .aspect_mask(Self::get_aspect(self.format))
            .base_array_layer(range.base_layer)
            .layer_count(remaining(range.layer_count, vk::REMAINING_ARRAY_LAYERS))
            .base_mip_level(range.base_mip)
            .level_count(remaining(range.mip_count, vk::REMAINING_MIP_LEVELS))
    }

    pub fn subresource_layers(&self, mip: u32, base_layer: u32, layer_count: u32) -> vk::ImageSubresourceLayers {
        vk::ImageSubresourceLayers { aspect_mask: Self::get_aspect(self.format), mip_level: mip, base_array_layer: base_layer, layer_count }
    }

    pub fn buffer_copies(&self, regions: &[BufferImageCopy]) -> Vec<vk::BufferImageCopy> {
        regions.iter().map(|r| vk::BufferImageCopy {
            buffer_offset: r.buffer_offset,
            buffer_row_length: r.row_length,
            buffer_image_height: r.image_height,
            image_subresource: self.subresource_layers(r.mip, r.base_layer, r.layer_count),
            image_offset: convert::offset3d(r.image_offset),
            image_extent: convert::extent3d(r.image_extent),
        }).collect()
    }

    pub(crate) fn create_info(desc: &ImageDesc) -> vk::ImageCreateInfo<'static> {
        vk::ImageCreateInfo::default()
            .image_type(Self::image_type(desc.dimension))
            .format(convert::format(desc.format))
            .extent(convert::extent3d(desc.extent))
            .mip_levels(desc.mip_levels)
            .array_layers(desc.array_layers)
            .samples(convert::samples(desc.samples))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(convert::image_usage(desc.usage))
            .initial_layout(vk::ImageLayout::UNDEFINED)
    }

    fn create_image(device: Arc<BnanDevice>, desc: &ImageDesc, pool: Option<&BnanMemoryPool>) -> Result<(vk::Image, Allocation)> {
        let families = device.queue_families();
        let info = match (desc.sharing, families.len()) {
            (Sharing::Concurrent, 2..) => Self::create_info(desc).sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&families),
            _ => Self::create_info(desc),
        };
        let allocation_info = allocation_info(MemoryLocation::GpuOnly);

        unsafe {
            Ok(match pool {
                Some(pool) => pool.0.create_image(&info, &allocation_info)?,
                None => device.allocator.create_image(&info, &allocation_info)?,
            })
        }
    }

    fn image_type(dimension: ImageDimension) -> vk::ImageType {
        match dimension {
            ImageDimension::D2 => vk::ImageType::TYPE_2D,
            ImageDimension::D3 => vk::ImageType::TYPE_3D,
        }
    }

    fn get_aspect(format: vk::Format) -> vk::ImageAspectFlags {
        match format {
            vk::Format::D16_UNORM | vk::Format::D32_SFLOAT => vk::ImageAspectFlags::DEPTH,
            vk::Format::D32_SFLOAT_S8_UINT => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            vk::Format::D24_UNORM_S8_UINT => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,

            _ => vk::ImageAspectFlags::COLOR,
        }
    }
}

pub struct DescriptorImageInfo(pub vk::ImageViewCreateInfo<'static>);

impl DescriptorImageInfo {
    pub fn new(image: &BnanImage, desc: &ImageViewDesc) -> DescriptorImageInfo {
        let format = image.format;
        let view_type = match image.image_type {
            vk::ImageType::TYPE_3D => vk::ImageViewType::TYPE_3D,
            _ if desc.range.layer_count == 1 => vk::ImageViewType::TYPE_2D,
            _ => vk::ImageViewType::TYPE_2D_ARRAY,
        };
        let mut subresource_range = image.subresource_range(desc.range);
        subresource_range.aspect_mask = BnanImage::get_aspect(format);

        DescriptorImageInfo(vk::ImageViewCreateInfo::default()
            .image(image.image)
            .format(format)
            .subresource_range(subresource_range)
            .view_type(view_type))
    }
}

pub struct AttachmentView {
    pub device: Arc<BnanDevice>,
    pub view: vk::ImageView,
}

unsafe impl Send for AttachmentView {}
unsafe impl Sync for AttachmentView {}

impl Drop for AttachmentView {
    fn drop(&mut self) {
        unsafe { self.device.device.destroy_image_view(self.view, None) };
    }
}

impl AttachmentView {
    pub fn new(device: Arc<BnanDevice>, image: &BnanImage, desc: &ImageViewDesc) -> Result<AttachmentView> {
        let info = DescriptorImageInfo::new(image, desc);
        let view = unsafe { device.device.create_image_view(&info.0, None)? };
        Ok(AttachmentView { device, view })
    }
}
