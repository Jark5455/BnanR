use bitflags::bitflags;

use crate::gpuapi::api::handle::{BufferHandle, MemoryPoolHandle};

bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct BufferUsage: u32 {
        const TRANSFER_SRC   = 1 << 0;
        const TRANSFER_DST   = 1 << 1;
        const UNIFORM        = 1 << 2;
        const STORAGE        = 1 << 3;
        const INDEX          = 1 << 4;
        const VERTEX         = 1 << 5;
        const INDIRECT       = 1 << 6;
        const DEVICE_ADDRESS = 1 << 7;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryLocation {
    GpuOnly,
    CpuToGpu,
    GpuToCpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sharing {
    Exclusive,
    Concurrent,
}

#[derive(Clone, Copy, Debug)]
pub struct BufferDesc<'a> {
    pub size: u64,
    pub usage: BufferUsage,
    pub memory: MemoryLocation,
    pub sharing: Sharing,
    pub pool: Option<MemoryPoolHandle>,
    pub name: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransientSlice {
    pub buffer: BufferHandle,
    pub offset: u64,
    pub size: u64,
    pub address: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferCopy {
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}
