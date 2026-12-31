#![allow(dead_code)]
#![allow(unused_variables)]

pub mod api;
pub(crate) mod backend;
pub mod frontend;

#[cfg(feature = "vulkan")]
pub type ActiveBackend = backend::vulkan::Vulkan;

pub type Device = frontend::Device<ActiveBackend>;
pub type CommandList<'a> = frontend::CommandList<'a, ActiveBackend>;
pub type CommandAllocator = frontend::CommandAllocator<ActiveBackend>;
pub type RecordedList = frontend::RecordedList<ActiveBackend>;

pub const FRAMES_IN_FLIGHT: usize = 2;

/// Creates a device on the active backend.
#[cfg(feature = "vulkan")]
pub fn create_device(desc: &api::DeviceDesc) -> anyhow::Result<Device> {
    let inner = std::sync::Arc::new(backend::vulkan::device::BnanDevice::new(desc.queues)?);
    Device::from_raw(backend::vulkan::VulkanDevice::new(inner)?)
}

/// Device creation initialises SDL + the Vulkan loader, which race if run concurrently.
#[cfg(test)]
pub(crate) static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(all(test, feature = "vulkan"))]
mod tests;
