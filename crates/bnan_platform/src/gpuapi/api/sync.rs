use bitflags::bitflags;

use crate::gpuapi::api::handle::{BufferHandle, ImageHandle, TimelineHandle};
use crate::gpuapi::api::image::{ImageLayout, SubresourceRange};
use crate::gpuapi::api::queue::Queue;

bitflags! {
    /// Pipeline stages. There is deliberately no "all commands" stage: name the real producer/consumer.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Stages: u32 {
        const DRAW_INDIRECT           = 1 << 0;
        const INDEX_INPUT             = 1 << 1;
        const VERTEX_SHADER           = 1 << 2;
        const TASK_SHADER             = 1 << 3;
        const MESH_SHADER             = 1 << 4;
        const FRAGMENT_SHADER         = 1 << 5;
        const EARLY_FRAGMENT_TESTS    = 1 << 6;
        const LATE_FRAGMENT_TESTS     = 1 << 7;
        const COLOR_ATTACHMENT_OUTPUT = 1 << 8;
        const COMPUTE_SHADER          = 1 << 9;
        const COPY                    = 1 << 10;
        const CLEAR                   = 1 << 11;
        const BLIT                    = 1 << 12;
        const RESOLVE                 = 1 << 13;
        const HOST                    = 1 << 14;
        const VERTEX_INPUT            = 1 << 15;
    }
}

bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct AccessFlags: u32 {
        const INDIRECT_COMMAND_READ     = 1 << 0;
        const INDEX_READ                = 1 << 1;
        const UNIFORM_READ              = 1 << 2;
        const SHADER_SAMPLED_READ       = 1 << 3;
        const SHADER_STORAGE_READ       = 1 << 4;
        const SHADER_STORAGE_WRITE      = 1 << 5;
        const COLOR_ATTACHMENT_READ     = 1 << 6;
        const COLOR_ATTACHMENT_WRITE    = 1 << 7;
        const DEPTH_STENCIL_READ        = 1 << 8;
        const DEPTH_STENCIL_WRITE       = 1 << 9;
        const TRANSFER_READ             = 1 << 10;
        const TRANSFER_WRITE            = 1 << 11;
        const HOST_READ                 = 1 << 12;
        const HOST_WRITE                = 1 << 13;
        const VERTEX_ATTRIBUTE_READ     = 1 << 14;
    }
}

impl AccessFlags {
    pub const WRITES: AccessFlags = AccessFlags::SHADER_STORAGE_WRITE
        .union(AccessFlags::COLOR_ATTACHMENT_WRITE)
        .union(AccessFlags::DEPTH_STENCIL_WRITE)
        .union(AccessFlags::TRANSFER_WRITE)
        .union(AccessFlags::HOST_WRITE);

    pub const fn is_write(self) -> bool {
        self.intersects(AccessFlags::WRITES)
    }

    pub const fn writes_only(self) -> AccessFlags {
        self.intersection(AccessFlags::WRITES)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Access {
    pub stages: Stages,
    pub access: AccessFlags,
}

impl Access {
    pub const NONE: Access = Access { stages: Stages::empty(), access: AccessFlags::empty() };

    pub const fn new(stages: Stages, access: AccessFlags) -> Access {
        Access { stages, access }
    }
}

/// Queue family ownership transfer. Record the same barrier on the `src` queue (release) and
/// on the `dst` queue (acquire). For images keep `old_layout == new_layout` and transition
/// layout with a separate barrier on the consumer queue. Backends without ownership ignore it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QueueTransfer {
    pub src: Queue,
    pub dst: Queue,
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryBarrier {
    pub src: Access,
    pub dst: Access,
}

#[derive(Clone, Copy, Debug)]
pub struct BufferBarrier {
    pub buffer: BufferHandle,
    pub offset: u64,
    /// `None` = to the end of the buffer.
    pub size: Option<u64>,
    pub src: Access,
    pub dst: Access,
    pub queue_transfer: Option<QueueTransfer>,
}

impl BufferBarrier {
    pub fn whole(buffer: BufferHandle, src: Access, dst: Access) -> BufferBarrier {
        BufferBarrier { buffer, offset: 0, size: None, src, dst, queue_transfer: None }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ImageBarrier {
    pub image: ImageHandle,
    pub range: SubresourceRange,
    pub src: Access,
    pub dst: Access,
    pub old_layout: ImageLayout,
    pub new_layout: ImageLayout,
    pub queue_transfer: Option<QueueTransfer>,
}

impl ImageBarrier {
    pub fn transition(image: ImageHandle, src: Access, dst: Access, old_layout: ImageLayout, new_layout: ImageLayout) -> ImageBarrier {
        ImageBarrier { image, range: SubresourceRange::ALL, src, dst, old_layout, new_layout, queue_transfer: None }
    }
}

/// A point on a timeline: GPU waits until it reaches `value` / signals `value` when done.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TimelinePoint {
    pub timeline: TimelineHandle,
    pub value: u64,
    /// For waits: stages that wait. For signals: stages that must finish first.
    pub stages: Stages,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_write_flag_is_classified_as_a_write() {
        for (name, flag) in AccessFlags::all().iter_names() {
            assert_eq!(flag.is_write(), name.ends_with("_WRITE"), "{name}");
        }
    }
}
