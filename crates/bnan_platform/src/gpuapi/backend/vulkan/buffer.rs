use std::sync::Arc;

use anyhow::*;
use ash::*;
use vk_mem::*;

use crate::gpuapi::api::{BufferDesc, BufferUsage, MemoryLocation, Sharing};
use crate::gpuapi::backend::vulkan::convert;
use crate::gpuapi::backend::vulkan::descriptor_heap_ext as dh;
use crate::gpuapi::backend::vulkan::device::BnanDevice;
use crate::gpuapi::backend::vulkan::gpu_device::VulkanDevice;
use crate::gpuapi::backend::vulkan::memory_pool::{allocation_info, BnanMemoryPool};

/// Heap descriptors are written from buffer device addresses, so every buffer a descriptor can
/// point at needs one.
pub(crate) fn buffer_usage(usage: BufferUsage) -> vk::BufferUsageFlags {
    let mut flags = convert::buffer_usage(usage);
    if usage.intersects(BufferUsage::UNIFORM | BufferUsage::STORAGE) {
        flags |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    }
    flags
}

pub struct BnanBuffer {
    pub device: Arc<BnanDevice>,
    pub buffer: vk::Buffer,
    pub allocation: Allocation,
    pub buffer_size: vk::DeviceSize,
    pub instance_count: u32,
    pub instance_size: vk::DeviceSize,
    pub alignment_size: vk::DeviceSize,
}

impl Drop for BnanBuffer {
    fn drop(&mut self) {
        unsafe { self.device.allocator.destroy_buffer(self.buffer, &mut self.allocation) };
    }
}

impl BnanBuffer {
    pub(crate) fn from_desc(device: &VulkanDevice, desc: &BufferDesc, pool: Option<&BnanMemoryPool>) -> Result<BnanBuffer> {
        let families = device.inner.queue_families();
        let info = vk::BufferCreateInfo::default()
            .size(desc.size)
            .usage(buffer_usage(desc.usage));
        let info = match (desc.sharing, families.len()) {
            (Sharing::Concurrent, 2..) => info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&families),
            _ => info.sharing_mode(vk::SharingMode::EXCLUSIVE),
        };
        let alloc = allocation_info(desc.memory);
        let (buffer, allocation) = unsafe {
            match pool {
                Some(p) => p.0.create_buffer(&info, &alloc)?,
                None => device.inner.allocator.create_buffer(&info, &alloc)?,
            }
        };
        Ok(Self::wrap(device, buffer, allocation, desc.size))
    }

    /// Backing store of a descriptor heap, aligned as the driver requires.
    pub(crate) fn new_descriptor_heap(device: &VulkanDevice, size: u64, alignment: u64) -> Result<BnanBuffer> {
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(dh::BUFFER_USAGE_DESCRIPTOR_HEAP | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let (buffer, allocation) = unsafe {
            device.inner.allocator.create_buffer_with_alignment(&info, &allocation_info(MemoryLocation::CpuToGpu), alignment)?
        };
        Ok(Self::wrap(device, buffer, allocation, size))
    }

    fn wrap(device: &VulkanDevice, buffer: vk::Buffer, allocation: Allocation, size: u64) -> BnanBuffer {
        BnanBuffer { device: device.inner.clone(), buffer, allocation, buffer_size: size, instance_count: 1, instance_size: size, alignment_size: size }
    }


    pub fn new(device: Arc<BnanDevice>, instance_size: vk::DeviceSize, instance_count: u32, usage: vk::BufferUsageFlags, properties: vk::MemoryPropertyFlags, pool: Option<&AllocatorPool>) -> Result<BnanBuffer> {

        let alignment_size = instance_size;
        let buffer_size = instance_size * instance_count as u64;

        let allocation_flags = match properties.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            true => AllocationCreateFlags::HOST_ACCESS_SEQUENTIAL_WRITE | AllocationCreateFlags::MAPPED,
            false => AllocationCreateFlags::empty()
        };

        let (buffer, allocation) = Self::create_buffer(device.clone(), buffer_size, usage, properties, allocation_flags, pool)?;

        Ok(
            BnanBuffer {
                device,
                buffer,
                allocation,
                buffer_size,
                instance_count,
                instance_size,
                alignment_size,
            }
        )
    }

    /// Allocates from `pool` with explicit VMA flags (e.g. a staging ring).
    pub fn new_in_pool(device: Arc<BnanDevice>, size: vk::DeviceSize, usage: vk::BufferUsageFlags, properties: vk::MemoryPropertyFlags, allocation_flags: AllocationCreateFlags, pool: &AllocatorPool) -> Result<BnanBuffer> {
        let (buffer, allocation) = Self::create_buffer(device.clone(), size, usage, properties, allocation_flags, Some(pool))?;
        Ok(BnanBuffer { device, buffer, allocation, buffer_size: size, instance_count: 1, instance_size: size, alignment_size: size })
    }

    pub fn new_uniform_buffer(device: Arc<BnanDevice>, instance_size: vk::DeviceSize, instance_count: u32) -> Result<BnanBuffer> {

        let min_offset_alignment = device.get_physical_device_properties().properties.limits.min_uniform_buffer_offset_alignment;
        let alignment_size = Self::get_alignment_size(instance_size, min_offset_alignment);

        let buffer_size = alignment_size * instance_count as u64;
        let (buffer, allocation) = Self::create_buffer(device.clone(), buffer_size, vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::HOST_VISIBLE, AllocationCreateFlags::HOST_ACCESS_SEQUENTIAL_WRITE | AllocationCreateFlags::HOST_ACCESS_ALLOW_TRANSFER_INSTEAD | AllocationCreateFlags::MAPPED, None)?;

        Ok(
            BnanBuffer {
                device,
                buffer,
                allocation,
                buffer_size,
                instance_count,
                instance_size,
                alignment_size: instance_size,
            }
        )
    }

    pub fn new_storage_buffer(device: Arc<BnanDevice>, instance_size: vk::DeviceSize, instance_count: u32) -> Result<BnanBuffer> {

        let min_offset_alignment = device.get_physical_device_properties().properties.limits.min_storage_buffer_offset_alignment;
        let alignment_size = Self::get_alignment_size(instance_size, min_offset_alignment);

        let buffer_size = alignment_size * instance_count as u64;
        let (buffer, allocation) = Self::create_buffer(device.clone(), buffer_size, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE, AllocationCreateFlags::HOST_ACCESS_SEQUENTIAL_WRITE | AllocationCreateFlags::HOST_ACCESS_ALLOW_TRANSFER_INSTEAD | AllocationCreateFlags::MAPPED, None)?;

        Ok(
            BnanBuffer {
                device,
                buffer,
                allocation,
                buffer_size,
                instance_count,
                instance_size,
                alignment_size: instance_size,
            }
        )
    }

    pub fn new_staging_buffer(device: Arc<BnanDevice>, instance_size: vk::DeviceSize, instance_count: u32) -> Result<BnanBuffer> {

        let buffer_size = instance_size * instance_count as u64;
        let (buffer, allocation) = Self::create_buffer(device.clone(), buffer_size, vk::BufferUsageFlags::TRANSFER_SRC, vk::MemoryPropertyFlags::HOST_VISIBLE, AllocationCreateFlags::HOST_ACCESS_SEQUENTIAL_WRITE | AllocationCreateFlags::MAPPED, None)?;

        Ok(
            BnanBuffer {
                device,
                buffer,
                allocation,
                buffer_size,
                instance_count,
                instance_size,
                alignment_size: instance_size,
            }
        )
    }

    pub fn new_decompress_staging_buffer(device: Arc<BnanDevice>, instance_size: vk::DeviceSize, instance_count: u32) -> Result<BnanBuffer> {

        let buffer_size = instance_size * instance_count as u64;
        let (buffer, allocation) = Self::create_buffer(device.clone(), buffer_size, vk::BufferUsageFlags::TRANSFER_SRC, vk::MemoryPropertyFlags::HOST_VISIBLE, AllocationCreateFlags::HOST_ACCESS_RANDOM | AllocationCreateFlags::MAPPED, None)?;

        Ok(
            BnanBuffer {
                device,
                buffer,
                allocation,
                buffer_size,
                instance_count,
                instance_size,
                alignment_size: instance_size,
            }
        )
    }

    pub fn new_feedback_buffer(device: Arc<BnanDevice>, instance_size: vk::DeviceSize, instance_count: u32) -> Result<BnanBuffer> {

        let buffer_size = instance_size * instance_count as u64;
        let (buffer, allocation) = Self::create_buffer(device.clone(), buffer_size, vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::HOST_VISIBLE, AllocationCreateFlags::HOST_ACCESS_RANDOM | AllocationCreateFlags::MAPPED, None)?;

        Ok(
            BnanBuffer {
                device,
                buffer,
                allocation,
                buffer_size,
                instance_count,
                instance_size,
                alignment_size: instance_size,
            }
        )
    }

    pub fn write_to_buffer(&mut self, data: &[u8], offset: vk::DeviceSize) -> Result<()> {
        if self.device.allocator.get_allocation_info(&self.allocation).mapped_data == std::ptr::null_mut() {
            bail!("memory is not mapped, staging buffer is required")
        }

        unsafe { self.device.allocator.copy_memory_to_allocation(&self.allocation, data, offset)?; }
        Ok(())
    }

    pub fn read_from_buffer(&self, dst: &mut [u8], offset: vk::DeviceSize) -> Result<()> {
        if dst.len() > self.buffer_size as usize {
            bail!("slice is larger than buffer")
        }

        unsafe { self.device.allocator.copy_allocation_to_memory(&self.allocation, offset, dst)? };
        Ok(())
    }

    /// Host-visible mapped bytes `[offset .. offset+len]` as a writable slice.
    /// Lets a producer write straight into the mapped memory (e.g. zstd
    /// decompress-into) with no intermediate owned buffer. Mapped buffers only;
    /// bounds-checked against `buffer_size`. On a `new_decompress_staging_buffer`
    /// the caller must `flush` after writing (cached memory may be non-coherent).
    pub fn mapped_slice_mut(&mut self, offset: vk::DeviceSize, len: usize) -> Result<&mut [u8]> {
        let end = offset as usize + len;
        if end > self.buffer_size as usize {
            bail!("slice [{}..{}] out of staging buffer ({} bytes)", offset, end, self.buffer_size);
        }
        let ptr = self.get_mapped_memory_ptr()?;
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr.add(offset as usize), len) })
    }

    /// Flush host writes in `[offset .. offset+len]` to the GPU. No-op for
    /// HOST_COHERENT memory (VMA handles it). Required after writing a cached
    /// (`HOST_ACCESS_RANDOM`) staging buffer via `mapped_slice_mut`, before the
    /// GPU reads it — `write_to_buffer` flushes internally, raw slice writes do not.
    pub fn flush(&self, offset: vk::DeviceSize, len: vk::DeviceSize) -> Result<()> {
        self.device.allocator.flush_allocation(&self.allocation, offset, len)?;
        Ok(())
    }

    pub fn get_mapped_memory_ptr(&self) -> Result<*mut u8> {
        let mapped_mem_ptr = self.device.allocator.get_allocation_info(&self.allocation).mapped_data as *mut u8;

        if mapped_mem_ptr != std::ptr::null_mut() {
            Ok(mapped_mem_ptr)
        } else {
            bail!("memory is unmapped")
        }
    }

    pub fn unmap(&mut self) {
        unsafe { self.device.allocator.unmap_memory(&mut self.allocation) }
    }

    pub fn device_address(&self) -> vk::DeviceAddress {
        let info = vk::BufferDeviceAddressInfo::default().buffer(self.buffer);
        unsafe { self.device.device.get_buffer_device_address(&info) }
    }
    
    fn create_buffer(device: Arc<BnanDevice>, buffer_size: vk::DeviceSize, usage: vk::BufferUsageFlags, props: vk::MemoryPropertyFlags, allocation_flags: AllocationCreateFlags, pool: Option<&AllocatorPool>) -> Result<(vk::Buffer, Allocation)> {

        let info = vk::BufferCreateInfo::default()
            .size(buffer_size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let allocation_info = AllocationCreateInfo {
            usage: MemoryUsage::Auto,
            required_flags: props,
            flags: allocation_flags,
            ..Default::default()
        };

        unsafe {
            let buffer = match pool {
                None => device.allocator.create_buffer(&info, &allocation_info),
                Some(p) => p.create_buffer(&info, &allocation_info),
            };

            Ok(buffer?)
        }
    }

    fn get_alignment_size(instance_size: vk::DeviceSize, min_offset_alignment: vk::DeviceSize) -> vk::DeviceSize {
        if min_offset_alignment > 0 {
            return (instance_size + min_offset_alignment - 1) & !(min_offset_alignment - 1);
        }
        
        instance_size
    }
}
