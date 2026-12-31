pub use bnan_foundation::pool::Handle;

pub enum BufferTag {}
pub enum ImageTag {}
pub enum AttachmentViewTag {}
pub enum PipelineTag {}
pub enum TimelineTag {}
pub enum MemoryPoolTag {}
pub enum SwapchainTag {}
pub enum TimestampPoolTag {}

pub type BufferHandle = Handle<BufferTag>;
pub type ImageHandle = Handle<ImageTag>;
pub type AttachmentViewHandle = Handle<AttachmentViewTag>;
pub type PipelineHandle = Handle<PipelineTag>;
pub type TimelineHandle = Handle<TimelineTag>;
pub type MemoryPoolHandle = Handle<MemoryPoolTag>;
pub type SwapchainHandle = Handle<SwapchainTag>;
pub type TimestampPoolHandle = Handle<TimestampPoolTag>;
