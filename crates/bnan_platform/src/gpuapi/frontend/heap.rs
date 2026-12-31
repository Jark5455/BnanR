use anyhow::{anyhow, Result};

use crate::gpuapi::backend::{Backend, BackendHeapBinding, HeapInfo, HeapKind};
use crate::gpuapi::FRAMES_IN_FLIGHT;
use bnan_foundation::slot_allocator::SlotAllocator;

struct HeapCopy<B: Backend> {
    resource: B::Buffer,
    sampler: B::Buffer,
    dirty_resources: Vec<u32>,
    dirty_samplers: Vec<u32>,
    flushed_frame: Option<u64>,
}

pub(crate) struct DescriptorHeaps<B: Backend> {
    info: HeapInfo,
    resource_bytes: u64,
    sampler_bytes: u64,
    resource_cpu: Vec<u8>,
    sampler_cpu: Vec<u8>,
    copies: Vec<HeapCopy<B>>,
    resources: SlotAllocator,
    samplers: SlotAllocator,
}

impl<B: Backend> DescriptorHeaps<B> {
    pub(crate) fn new(device: &B::Device, resource_capacity: u32, sampler_capacity: u32) -> Result<Self> {
        let info = B::heap_info(device);
        let resource_bytes = resource_capacity as u64 * info.resource_stride;
        let sampler_bytes = sampler_capacity as u64 * info.sampler_stride;
        let copies = (0..FRAMES_IN_FLIGHT)
            .map(|_| Ok(HeapCopy {
                resource: B::create_heap_buffer(device, HeapKind::Resource, resource_bytes + info.resource_reserved)?,
                sampler: B::create_heap_buffer(device, HeapKind::Sampler, sampler_bytes + info.sampler_reserved)?,
                dirty_resources: Vec::new(),
                dirty_samplers: Vec::new(),
                flushed_frame: None,
            }))
            .collect::<Result<Vec<_>>>()?;
        Ok(DescriptorHeaps {
            info,
            resource_bytes,
            sampler_bytes,
            resource_cpu: vec![0; resource_bytes as usize],
            sampler_cpu: vec![0; sampler_bytes as usize],
            copies,
            resources: SlotAllocator::new(resource_capacity),
            samplers: SlotAllocator::new(sampler_capacity),
        })
    }

    pub(crate) fn alloc_resource(&mut self) -> Result<u32> {
        self.resources.alloc().ok_or_else(|| anyhow!("resource heap full ({} slots)", self.resources.capacity()))
    }

    pub(crate) fn alloc_sampler(&mut self) -> Result<u32> {
        self.samplers.alloc().ok_or_else(|| anyhow!("sampler heap full ({} slots)", self.samplers.capacity()))
    }

    pub(crate) fn release_resource(&mut self, slot: u32) {
        self.resources.release(slot);
    }

    pub(crate) fn release_sampler(&mut self, slot: u32) {
        self.samplers.release(slot);
    }
    
    pub(crate) fn write(&mut self, device: &B::Device, kind: HeapKind, slot: u32, immediate: bool, write: impl FnOnce(&mut [u8]) -> Result<()>) -> Result<()> {
        let stride = self.stride(kind) as usize;
        let range = slot as usize * stride..(slot as usize + 1) * stride;
        let cpu = match kind {
            HeapKind::Resource => &mut self.resource_cpu,
            HeapKind::Sampler => &mut self.sampler_cpu,
        };
        write(&mut cpu[range.clone()])?;

        for copy in &mut self.copies {
            let buffer = match kind {
                HeapKind::Resource => &copy.resource,
                HeapKind::Sampler => &copy.sampler,
            };
            if immediate {
                Self::upload(device, buffer, &cpu[range.clone()], range.start);
            } else {
                match kind {
                    HeapKind::Resource => copy.dirty_resources.push(slot),
                    HeapKind::Sampler => copy.dirty_samplers.push(slot),
                }
            }
        }
        Ok(())
    }
    
    pub(crate) fn bind_for_frame(&mut self, device: &B::Device, frame: u64) -> (BackendHeapBinding<'_, B>, BackendHeapBinding<'_, B>) {
        let index = (frame % FRAMES_IN_FLIGHT as u64) as usize;
        let (rs, ss) = (self.info.resource_stride as usize, self.info.sampler_stride as usize);
        let copy = &mut self.copies[index];
        if copy.flushed_frame != Some(frame) {
            for slot in copy.dirty_resources.drain(..) {
                let start = slot as usize * rs;
                Self::upload(device, &copy.resource, &self.resource_cpu[start..start + rs], start);
            }
            for slot in copy.dirty_samplers.drain(..) {
                let start = slot as usize * ss;
                Self::upload(device, &copy.sampler, &self.sampler_cpu[start..start + ss], start);
            }
            copy.flushed_frame = Some(frame);
        }
        let copy = &self.copies[index];
        (
            BackendHeapBinding { buffer: &copy.resource, size: self.resource_bytes + self.info.resource_reserved, reserved_offset: self.resource_bytes, reserved_size: self.info.resource_reserved },
            BackendHeapBinding { buffer: &copy.sampler, size: self.sampler_bytes + self.info.sampler_reserved, reserved_offset: self.sampler_bytes, reserved_size: self.info.sampler_reserved },
        )
    }

    pub(crate) fn destroy(&mut self, device: &B::Device) {
        for copy in self.copies.drain(..) {
            B::destroy_buffer(device, copy.resource);
            B::destroy_buffer(device, copy.sampler);
        }
    }

    fn stride(&self, kind: HeapKind) -> u64 {
        match kind {
            HeapKind::Resource => self.info.resource_stride,
            HeapKind::Sampler => self.info.sampler_stride,
        }
    }

    fn upload(device: &B::Device, buffer: &B::Buffer, bytes: &[u8], offset: usize) {
        let ptr = B::buffer_mapped_ptr(device, buffer).expect("descriptor heaps are host-mapped");
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(offset), bytes.len()) };
    }
}
