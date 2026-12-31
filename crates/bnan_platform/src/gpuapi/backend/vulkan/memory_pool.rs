use anyhow::Result;
use ash::vk;
use vk_mem::{Alloc, AllocationCreateFlags, AllocationCreateInfo, AllocatorPool, AllocatorPoolCreateFlags, MemoryUsage, PoolCreateInfo};

use crate::gpuapi::api::{Extent3D, ImageDesc, ImageDimension, MemoryLocation, MemoryPoolDesc, MemoryPoolKind, SampleCount, Sharing};
use crate::gpuapi::backend::vulkan::buffer::buffer_usage;
use crate::gpuapi::backend::vulkan::gpu_device::VulkanDevice;
use crate::gpuapi::backend::vulkan::image::BnanImage;

pub struct BnanMemoryPool(pub(crate) AllocatorPool);

unsafe impl Send for BnanMemoryPool {}
unsafe impl Sync for BnanMemoryPool {}

impl BnanMemoryPool {
    pub(crate) fn new(device: &VulkanDevice, desc: &MemoryPoolDesc) -> Result<BnanMemoryPool> {
        let allocator = &device.inner.allocator;
        let memory_type_index = unsafe {
            match desc.kind {
                MemoryPoolKind::Buffers { usage, memory } => {
                    let info = vk::BufferCreateInfo::default().size(1024).usage(buffer_usage(usage));
                    allocator.find_memory_type_index_for_buffer_info(&info, &allocation_info(memory))?
                }
                MemoryPoolKind::Images { format, usage } => {
                    let info = BnanImage::create_info(&ImageDesc {
                        dimension: ImageDimension::D2, extent: Extent3D::new_2d(16, 16), format, mip_levels: 1, array_layers: 1,
                        samples: SampleCount::X1, usage, sharing: Sharing::Exclusive, pool: None, name: desc.name,
                    });
                    allocator.find_memory_type_index_for_image_info(info, &allocation_info(MemoryLocation::GpuOnly))?
                }
            }
        };
        let info = match desc.ring_capacity {
            Some(capacity) => PoolCreateInfo {
                memory_type_index,
                flags: AllocatorPoolCreateFlags::LINEAR_ALGORITHM,
                block_size: capacity,
                min_block_count: 1,
                max_block_count: 1,
                ..Default::default()
            },
            None => PoolCreateInfo { memory_type_index, ..Default::default() },
        };
        Ok(BnanMemoryPool(allocator.create_pool(&info)?))
    }
}

pub(crate) fn allocation_info(memory: MemoryLocation) -> AllocationCreateInfo {
    let (required_flags, flags) = match memory {
        MemoryLocation::GpuOnly => (vk::MemoryPropertyFlags::DEVICE_LOCAL, AllocationCreateFlags::empty()),
        MemoryLocation::CpuToGpu => (vk::MemoryPropertyFlags::HOST_VISIBLE, AllocationCreateFlags::HOST_ACCESS_SEQUENTIAL_WRITE | AllocationCreateFlags::MAPPED),
        MemoryLocation::GpuToCpu => (vk::MemoryPropertyFlags::HOST_VISIBLE, AllocationCreateFlags::HOST_ACCESS_RANDOM | AllocationCreateFlags::MAPPED),
    };
    AllocationCreateInfo { usage: MemoryUsage::Auto, required_flags, flags, ..Default::default() }
}
