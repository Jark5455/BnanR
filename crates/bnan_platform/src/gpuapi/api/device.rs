use crate::gpuapi::api::buffer::{BufferUsage, MemoryLocation};
use crate::gpuapi::api::format::Format;
use crate::gpuapi::api::image::{ImageUsage, SampleCount};

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub limits: DeviceLimits,
}

#[derive(Clone, Copy, Debug)]
pub struct DeviceLimits {
    /// max push constant data size in bytes
    pub max_push_data_size: u32,
    /// alignment requirements
    pub min_uniform_buffer_offset_alignment: u64,
    /// alignment requirements
    pub min_storage_buffer_offset_alignment: u64,
    /// max sample count for attachments
    pub max_samples: SampleCount,
    /// descriptor heap capacity
    pub resource_heap_capacity: u32,
    /// descriptor heap capacity
    pub sampler_heap_capacity: u32,
    /// smallest timestamp resolution in nanoseconds
    pub timestamp_period: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MemoryBudget {
    pub device_local_budget: u64,
    pub device_local_usage: u64,
}

impl MemoryBudget {
    pub fn device_local_free(self) -> u64 {
        self.device_local_budget.saturating_sub(self.device_local_usage)
    }
}

#[derive(Clone, Copy, Debug)]
pub enum MemoryPoolKind {
    Buffers { usage: BufferUsage, memory: MemoryLocation },
    Images { format: Format, usage: ImageUsage },
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryPoolDesc<'a> {
    pub kind: MemoryPoolKind,
    /// for ring buffers
    pub ring_capacity: Option<u64>,
    pub name: &'a str,
}
