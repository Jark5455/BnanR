use anyhow::Result;
use ash::vk;

pub struct VulkanCommandAllocator {
    pool: vk::CommandPool,
    buffers: Vec<vk::CommandBuffer>,
    used: usize,
}

impl VulkanCommandAllocator {
    pub fn new(device: &ash::Device, queue_family: u32) -> Result<Self> {
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family);
        let pool = unsafe { device.create_command_pool(&info, None)? };
        Ok(Self { pool, buffers: Vec::new(), used: 0 })
    }

    pub fn next(&mut self, device: &ash::Device) -> Result<vk::CommandBuffer> {
        if self.used == self.buffers.len() {
            let info = vk::CommandBufferAllocateInfo::default()
                .command_buffer_count(1)
                .command_pool(self.pool)
                .level(vk::CommandBufferLevel::PRIMARY);
            self.buffers.push(unsafe { device.allocate_command_buffers(&info)?[0] });
        }
        self.used += 1;
        Ok(self.buffers[self.used - 1])
    }

    pub fn reset(&mut self, device: &ash::Device) -> Result<()> {
        unsafe { device.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())? };
        self.used = 0;
        Ok(())
    }

    pub fn destroy(self, device: &ash::Device) {
        unsafe { device.destroy_command_pool(self.pool, None) };
    }
}
