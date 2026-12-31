use crate::gpuapi::api::handle::{ImageHandle, AttachmentViewHandle, SwapchainHandle};
use crate::gpuapi::api::image::Extent2D;
use crate::gpuapi::api::format::Format;
use crate::gpuapi::api::sync::{Stages, TimelinePoint};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueueKind {
    Graphics,
    Compute,
    Transfer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Queue {
    pub(crate) index: u32,
    pub(crate) kind: QueueKind,
}

impl Queue {
    pub fn kind(self) -> QueueKind {
        self.kind
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DeviceDesc<'a> {
    pub queues: &'a [QueueKind],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PresentMode {
    /// Vsync, never tears.
    Fifo,
    /// Vsync, newest frame replaces the queued one.
    Mailbox,
    /// No vsync, may tear.
    Immediate,
}

#[derive(Clone, Copy, Debug)]
pub struct SwapchainDesc {
    pub extent: Extent2D,
    pub present_mode: PresentMode,
    /// Prefer an sRGB format (hardware linear→sRGB on write).
    pub srgb: bool,
}

/// One acquired backbuffer. Valid until presented.
#[derive(Clone, Copy, Debug)]
pub struct SwapchainImage {
    pub swapchain: SwapchainHandle,
    pub index: u32,
    pub image: ImageHandle,
    pub view: AttachmentViewHandle,
    pub format: Format,
    pub extent: Extent2D,
}

#[derive(Clone, Copy, Debug)]
pub enum AcquireResult {
    Acquired(SwapchainImage),
    /// Window resized or surface lost: recreate the swapchain and try again.
    OutOfDate,
}

/// Command lists are passed separately; this is what a submission waits on and signals.
#[derive(Clone, Copy, Debug, Default)]
pub struct SubmitDesc<'a> {
    pub waits: &'a [TimelinePoint],
    pub signals: &'a [TimelinePoint],
    /// Wait for this backbuffer's acquire before `Stages` run.
    pub wait_acquire: Option<(SwapchainImage, Stages)>,
    /// This submission is the last to write the backbuffer; allow `present` to wait on it.
    pub signal_present: Option<(SwapchainImage, Stages)>,
}
