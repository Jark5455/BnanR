use std::sync::{Arc, Mutex, MutexGuard};

use anyhow::Result;
use ash::{ext, khr, vk};

use crate::gpuapi::api::Queue;
use crate::gpuapi::backend::vulkan::descriptor_heap_ext::{DescriptorHeapFns, PhysicalDeviceDescriptorHeapProperties};
use crate::gpuapi::backend::vulkan::device::{BnanDevice, ENTRY};

/// The Vulkan backend's device: the legacy `BnanDevice` plus what the gpuapi frontend needs.
pub struct VulkanDevice {
    pub inner: Arc<BnanDevice>,
    pub(crate) heap: DescriptorHeapFns,
    pub(crate) heap_props: PhysicalDeviceDescriptorHeapProperties,
    pub(crate) swapchain_fns: khr::swapchain::Device,
    pub(crate) surface_fns: khr::surface::Instance,
    pub(crate) mesh_fns: ext::mesh_shader::Device,
    pub(crate) debug_utils: Option<ext::debug_utils::Device>,
    pub(crate) device_local_heap: usize,
    queue_locks: Vec<Mutex<()>>,
}

impl VulkanDevice {
    pub fn new(inner: Arc<BnanDevice>) -> Result<VulkanDevice> {
        let heap = DescriptorHeapFns::load(&ENTRY, &inner.instance, inner.physical_device, &inner.device)?;
        let mut heap_props = PhysicalDeviceDescriptorHeapProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut heap_props);
        unsafe { inner.instance.get_physical_device_properties2(inner.physical_device, &mut props2) };

        let swapchain_fns = khr::swapchain::Device::new(&inner.instance, &inner.device);
        let surface_fns = khr::surface::Instance::new(&ENTRY, &inner.instance);
        let mesh_fns = ext::mesh_shader::Device::new(&inner.instance, &inner.device);
        let debug_utils = (inner.debug_messenger != vk::DebugUtilsMessengerEXT::null())
            .then(|| ext::debug_utils::Device::new(&inner.instance, &inner.device));

        let memory = unsafe { inner.instance.get_physical_device_memory_properties(inner.physical_device) };
        let device_local_heap = memory.memory_heaps[..memory.memory_heap_count as usize].iter().enumerate()
            .filter(|(_, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|(_, heap)| heap.size)
            .map(|(index, _)| index)
            .ok_or_else(|| anyhow::anyhow!("no device-local memory heap"))?;

        let queue_locks = inner.queues.iter().map(|_| Mutex::new(())).collect();

        Ok(VulkanDevice {
            inner,
            heap,
            heap_props,
            swapchain_fns,
            surface_fns,
            mesh_fns,
            debug_utils,
            queue_locks,
            device_local_heap,
        })
    }

    pub(crate) fn device(&self) -> &ash::Device {
        &self.inner.device
    }

    pub(crate) fn queue(&self, queue: Queue) -> vk::Queue {
        self.inner.queues[queue.index as usize].queue
    }

    pub(crate) fn queue_lock(&self, queue: Queue) -> MutexGuard<'_, ()> {
        let native = self.queue(queue);
        let index = self.inner.queues.iter().position(|slot| slot.queue == native).unwrap();
        self.queue_locks[index].lock().unwrap()
    }

    pub(crate) fn lock_all_queues(&self) -> Vec<MutexGuard<'_, ()>> {
        self.queue_locks.iter().map(|lock| lock.lock().unwrap()).collect()
    }

    pub(crate) fn queue_family(&self, queue: Queue) -> u32 {
        self.inner.queues[queue.index as usize].family
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        unsafe { self.inner.device.device_wait_idle().ok() };
    }
}
