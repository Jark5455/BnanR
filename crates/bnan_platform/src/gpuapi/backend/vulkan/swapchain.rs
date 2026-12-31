use anyhow::{bail, Result};
use ash::vk;

use crate::gpuapi::api::{Extent2D, PresentMode, QueueKind, SwapchainDesc};
use crate::gpuapi::backend::vulkan::convert;
use crate::gpuapi::backend::vulkan::gpu_device::VulkanDevice;
use crate::gpuapi::backend::vulkan::image::BnanImage;
use crate::gpuapi::backend::BackendSwapchainImages;
use crate::gpuapi::backend::vulkan::Vulkan;
use crate::window::BnanWindow;

pub struct BnanSwapchain {
    surface: vk::SurfaceKHR,
    pub(crate) swapchain: vk::SwapchainKHR,
    desc: SwapchainDesc,
    format: vk::SurfaceFormatKHR,
    acquire_semaphores: Vec<vk::Semaphore>,
    next_acquire: usize,
    pub(crate) image_acquire: Vec<vk::Semaphore>,
    pub(crate) present_semaphores: Vec<vk::Semaphore>,
}

impl BnanSwapchain {
    pub fn new(device: &VulkanDevice, window: &BnanWindow, desc: &SwapchainDesc) -> Result<(BnanSwapchain, BackendSwapchainImages<Vulkan>)> {
        let surface = device.inner.create_window_surface(window)?;
        let Some(family) = device.inner.queues.iter().find(|slot| slot.kind == QueueKind::Graphics).map(|slot| slot.family) else {
            bail!("device has no graphics queue to present with");
        };
        if !unsafe { device.surface_fns.get_physical_device_surface_support(device.inner.physical_device, family, surface)? } {
            unsafe { device.surface_fns.destroy_surface(surface, None) };
            bail!("graphics queue cannot present to this window");
        }

        let mut swapchain = BnanSwapchain {
            surface,
            swapchain: vk::SwapchainKHR::null(),
            desc: *desc,
            format: vk::SurfaceFormatKHR::default(),
            acquire_semaphores: Vec::new(),
            next_acquire: 0,
            image_acquire: Vec::new(),
            present_semaphores: Vec::new(),
        };
        let images = swapchain.recreate(device, desc.extent)?;
        Ok((swapchain, images))
    }

    pub fn recreate(&mut self, device: &VulkanDevice, extent: Extent2D) -> Result<BackendSwapchainImages<Vulkan>> {
        {
            let _queues = device.lock_all_queues();
            unsafe { device.device().device_wait_idle()? };
        }
        let caps = unsafe { device.surface_fns.get_physical_device_surface_capabilities(device.inner.physical_device, self.surface)? };
        let formats = unsafe { device.surface_fns.get_physical_device_surface_formats(device.inner.physical_device, self.surface)? };
        let modes = unsafe { device.surface_fns.get_physical_device_surface_present_modes(device.inner.physical_device, self.surface)? };

        let wanted = if self.desc.srgb { vk::Format::B8G8R8A8_SRGB } else { vk::Format::B8G8R8A8_UNORM };
        self.format = formats.iter().copied()
            .find(|f| f.format == wanted && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
            .unwrap_or(formats[0]);
        let Some(format) = convert::format_from_vk(self.format.format) else {
            bail!("surface format {:?} has no api equivalent", self.format.format);
        };

        let preferred = match self.desc.present_mode {
            PresentMode::Fifo => vk::PresentModeKHR::FIFO,
            PresentMode::Mailbox => vk::PresentModeKHR::MAILBOX,
            PresentMode::Immediate => vk::PresentModeKHR::IMMEDIATE,
        };
        let present_mode = if modes.contains(&preferred) { preferred } else { vk::PresentModeKHR::FIFO };

        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: extent.width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: extent.height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };
        let mut image_count = caps.min_image_count + 1;
        if caps.max_image_count > 0 {
            image_count = image_count.min(caps.max_image_count);
        }

        let old = self.swapchain;
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(image_count)
            .image_format(self.format.format)
            .image_color_space(self.format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old);
        self.swapchain = unsafe { device.swapchain_fns.create_swapchain(&info, None)? };
        if old != vk::SwapchainKHR::null() {
            unsafe { device.swapchain_fns.destroy_swapchain(old, None) };
        }

        let raw_images = unsafe { device.swapchain_fns.get_swapchain_images(self.swapchain)? };
        self.destroy_semaphores(device);
        let semaphore = || unsafe { device.device().create_semaphore(&vk::SemaphoreCreateInfo::default(), None) };
        self.acquire_semaphores = (0..=raw_images.len()).map(|_| semaphore()).collect::<Result<_, _>>()?;
        self.present_semaphores = (0..raw_images.len()).map(|_| semaphore()).collect::<Result<_, _>>()?;
        self.image_acquire = vec![vk::Semaphore::null(); raw_images.len()];
        self.next_acquire = 0;

        let extent = Extent2D { width: extent.width, height: extent.height };
        let images = raw_images.into_iter()
            .map(|image| BnanImage::from_image(device.inner.clone(), image, self.format.format, extent))
            .collect();
        Ok(BackendSwapchainImages { images, format, extent })
    }

    pub fn acquire(&mut self, device: &VulkanDevice) -> Result<Option<u32>> {
        let semaphore = self.acquire_semaphores[self.next_acquire];
        let result = unsafe { device.swapchain_fns.acquire_next_image(self.swapchain, u64::MAX, semaphore, vk::Fence::null()) };
        match result {
            Ok((index, _suboptimal)) => {
                self.next_acquire = (self.next_acquire + 1) % self.acquire_semaphores.len();
                self.image_acquire[index as usize] = semaphore;
                Ok(Some(index))
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    fn destroy_semaphores(&mut self, device: &VulkanDevice) {
        for s in self.acquire_semaphores.drain(..).chain(self.present_semaphores.drain(..)) {
            unsafe { device.device().destroy_semaphore(s, None) };
        }
    }

    pub fn destroy(mut self, device: &VulkanDevice) {
        unsafe { device.device().device_wait_idle().ok() };
        self.destroy_semaphores(device);
        unsafe {
            device.swapchain_fns.destroy_swapchain(self.swapchain, None);
            device.surface_fns.destroy_surface(self.surface, None);
        }
    }
}
