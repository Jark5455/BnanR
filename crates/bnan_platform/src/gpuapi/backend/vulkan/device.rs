use std::collections::HashSet;
use std::ffi::{c_char, c_void, CStr};
use std::sync::Arc;
use std::sync::LazyLock;

use anyhow::*;
use ash::*;
use vk_mem::*;

use crate::gpuapi::api::QueueKind;
use crate::window::BnanWindow;

pub(crate) static ENTRY: LazyLock<Entry> = LazyLock::new(|| unsafe { Entry::load().unwrap() });

macro_rules! c {
    ($s:ident) => { unsafe { CStr::from_bytes_with_nul_unchecked(concat!(stringify!($s), "\0").as_bytes()).as_ptr() }};
}

const DEVICE_EXTENSIONS: &'static[*const c_char] = &[
    c!(VK_KHR_swapchain),
    c!(VK_KHR_dynamic_rendering),
    c!(VK_KHR_push_descriptor),
    c!(VK_KHR_buffer_device_address),
    c!(VK_EXT_descriptor_indexing),
    c!(VK_EXT_mesh_shader),
    c!(VK_EXT_memory_budget),
    c!(VK_EXT_descriptor_heap),
    c!(VK_KHR_maintenance5),
];

const VALIDATION_LAYERS: &'static[*const c_char] = &[
    c!(VK_LAYER_KHRONOS_validation),
];

const THREAD_COUNT: usize = 8;

pub struct BnanDevice {
    pub instance: Instance,
    pub debug_messenger: vk::DebugUtilsMessengerEXT,
    pub physical_device: vk::PhysicalDevice,
    pub msaa_samples: vk::SampleCountFlags,
    pub queues: Vec<QueueSlot>,
    pub device: Arc<Device>,
    pub allocator: Arc<Allocator>,
}

#[derive(Clone, Copy)]
pub struct QueueSlot {
    pub kind: QueueKind,
    pub family: u32,
    pub index: u32,
    pub queue: vk::Queue,
}

fn queue_family(kind: QueueKind, families: &[vk::QueueFamilyProperties]) -> Option<u32> {
    let find = |accept: &dyn Fn(u32, vk::QueueFlags) -> bool| {
        families.iter().enumerate().find(|(i, props)| accept(*i as u32, props.queue_flags)).map(|(i, _)| i as u32)
    };
    let graphics = find(&|_, flags| flags.contains(vk::QueueFlags::GRAPHICS))?;
    match kind {
        QueueKind::Graphics => Some(graphics),
        QueueKind::Compute => find(&|i, flags| flags.contains(vk::QueueFlags::COMPUTE) && i != graphics)
            .or_else(|| families[graphics as usize].queue_flags.contains(vk::QueueFlags::COMPUTE).then_some(graphics)),
        QueueKind::Transfer => {
            let compute = queue_family(QueueKind::Compute, families);
            find(&|i, flags| flags.contains(vk::QueueFlags::TRANSFER) && !flags.contains(vk::QueueFlags::GRAPHICS) && Some(i) != compute)
                .or(Some(graphics))
        }
    }
}

fn assign_queues(kinds: &[QueueKind], families: &[vk::QueueFamilyProperties]) -> Option<Vec<(u32, u32)>> {
    let mut used = vec![0u32; families.len()];
    kinds.iter().map(|&kind| {
        let family = queue_family(kind, families)?;
        let taken = &mut used[family as usize];
        let index = *taken % families[family as usize].queue_count.max(1);
        *taken += 1;
        Some((family, index))
    }).collect()
}

#[derive(Clone)]
pub struct SwapChainSupportDetails {
    pub capabilities: vk::SurfaceCapabilitiesKHR,
    pub formats: Vec<vk::SurfaceFormatKHR>,
    pub present_modes: Vec<vk::PresentModeKHR>,
}

impl SwapChainSupportDetails {
    fn is_adequate(&self) -> bool {
        !self.formats.is_empty() && !self.present_modes.is_empty()
    }
}

#[unsafe(no_mangle)]

extern "system" fn debug_callback(debug_utils_message_severity_flags_ext: vk::DebugUtilsMessageSeverityFlagsEXT, message_type: vk::DebugUtilsMessageTypeFlagsEXT, callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT, user_data: *mut c_void) -> vk::Bool32 {
    let message = unsafe { CStr::from_ptr((*callback_data).p_message) };

    let stype = match message_type {
        vk::DebugUtilsMessageTypeFlagsEXT::GENERAL => "GENERAL: ",
        vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION => "VALIDATION: ",
        vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE => "PERFORMANCE: ",
        _ => "OTHER",
    };

    let (color_begin, color_end) = match debug_utils_message_severity_flags_ext {
        vk::DebugUtilsMessageSeverityFlagsEXT::WARNING => { ("\x1b[33mWARNING ", "\x1b[0m") },
        vk::DebugUtilsMessageSeverityFlagsEXT::ERROR => { ("\x1b[31mERROR ", "\x1b[0m") },
        _ => { ("", "") }
    };

    let msg = message.to_str().unwrap();
    // INFO/VERBOSE severity is enabled only to surface GL_EXT_debug_printf output. The validation
    // layer is otherwise extremely chatty at INFO, so drop everything except our tagged prints.
    let is_warn_or_err = debug_utils_message_severity_flags_ext.intersects(
        vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR);
    if !is_warn_or_err && !msg.contains("SDFDBG") {
        return vk::FALSE;
    }

    println!("{}{}{}{}", color_begin, stype, msg, color_end);

    vk::FALSE
}

impl Drop for BnanDevice {
    fn drop(&mut self) {

        #[cfg(debug_assertions)]
        {
            let debug_utils_instance = ext::debug_utils::Instance::new(&*ENTRY, &self.instance);
            unsafe { debug_utils_instance.destroy_debug_utils_messenger(self.debug_messenger, None); }
        }
    }
}

impl BnanDevice {
    pub fn queue_families(&self) -> Vec<u32> {
        let mut families: Vec<u32> = self.queues.iter().map(|q| q.family).collect();
        families.sort_unstable();
        families.dedup();
        families
    }

    pub fn new(kinds: &[QueueKind]) -> Result<BnanDevice> {
        let instance = Self::create_instance()?;
        let debug_messenger = Self::make_debug_messenger(&instance)?;

        let physical_device = Self::pick_physical_device(&instance, kinds)?;

        let families = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let assigned = assign_queues(kinds, &families).ok_or_else(|| anyhow!("device lost its queue families"))?;
        let msaa_samples = Self::get_msaa_sample_count(&instance, physical_device)?;

        let device = Self::create_logical_device(&instance, &assigned, physical_device)?;
        let allocator = Arc::new(Self::create_allocator(&instance, device.clone(), physical_device)?);

        let queues = kinds.iter().zip(&assigned)
            .map(|(&kind, &(family, index))| QueueSlot { kind, family, index, queue: unsafe { device.get_device_queue(family, index) } })
            .collect();

        Ok(BnanDevice { instance, debug_messenger, physical_device, msaa_samples, queues, device, allocator })
    }

    pub fn create_window_surface(&self, window: &BnanWindow) -> Result<vk::SurfaceKHR> {
        Ok(unsafe { window.sdl_window().vulkan_create_surface(self.instance.handle())? })
    }

    fn make_debug_messenger(instance: &Instance) -> Result<vk::DebugUtilsMessengerEXT> {
        #[cfg(debug_assertions)]
        { Self::setup_debug_messenger(instance) }
        #[cfg(not(debug_assertions))]
        { let _ = instance; Ok(vk::DebugUtilsMessengerEXT::null()) }
    }

    pub fn get_physical_device_properties(&self) -> vk::PhysicalDeviceProperties2<'_> {
        let mut properties = vk::PhysicalDeviceProperties2::default();
        unsafe { self.instance.get_physical_device_properties2(self.physical_device, &mut properties) };
        properties
    }
    
    pub fn destroy_surface(&self, surface: vk::SurfaceKHR) {
        let surface_instance = khr::surface::Instance::new(&*ENTRY, &self.instance);
        unsafe { surface_instance.destroy_surface(surface, None) };
    }

    fn create_instance() -> Result<Instance> {

        unsafe {

            let appinfo = vk::ApplicationInfo::default()
                .application_name(c"BnanR Engine App")
                .application_version(vk::make_api_version(0, 1, 0, 0))
                .engine_name(c"BnanR Engine")
                .engine_version(vk::make_api_version(0, 1, 0, 0))
                .api_version(vk::API_VERSION_1_3);

            let extensions = Self::get_required_instance_extensions()?;

            let mut instance_info = vk::InstanceCreateInfo::default()
                .application_info(&appinfo)
                .enabled_extension_names(extensions.as_slice());

            #[cfg(debug_assertions)]
            let validation_enables = [
                vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION,
                vk::ValidationFeatureEnableEXT::DEBUG_PRINTF,
            ];
            #[cfg(debug_assertions)]
            let mut validation_features = vk::ValidationFeaturesEXT::default()
                .enabled_validation_features(&validation_enables);

            #[cfg(debug_assertions)]
            {
                instance_info = instance_info
                    .enabled_layer_names(&VALIDATION_LAYERS)
                    .push_next(&mut validation_features);
            }

            let instance = ENTRY.create_instance(&instance_info, None)?;
            Ok(instance)
        }
    }

    fn get_required_instance_extensions() -> Result<Vec<*const c_char>> {
        const SURFACE_EXTENSIONS: [&CStr; 5] = [
            c"VK_KHR_surface", c"VK_KHR_wayland_surface", c"VK_KHR_xcb_surface", c"VK_KHR_xlib_surface", c"VK_KHR_win32_surface",
        ];
        let available = unsafe { ENTRY.enumerate_instance_extension_properties(None)? };
        let mut extensions: Vec<*const c_char> = SURFACE_EXTENSIONS.iter()
            .filter(|wanted| available.iter().any(|ext| ext.extension_name_as_c_str().is_ok_and(|name| name == **wanted)))
            .map(|name| name.as_ptr())
            .collect();

        #[cfg(debug_assertions)]
        {
            extensions.push(c"VK_EXT_debug_utils".as_ptr());
            extensions.push(c"VK_EXT_validation_features".as_ptr());
        }

        Ok(extensions)
    }

    fn setup_debug_messenger(instance: &Instance) -> Result<vk::DebugUtilsMessengerEXT> {

        unsafe {
            let debug_utils_instance = ext::debug_utils::Instance::new(&*ENTRY, &instance);

            let debug_messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::INFO)
                .message_type(vk::DebugUtilsMessageTypeFlagsEXT::GENERAL | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE)
                .pfn_user_callback(Some(debug_callback));

            Ok(debug_utils_instance.create_debug_utils_messenger(&debug_messenger_info, None)?)
        }
    }

    fn check_device_extension_support(instance: &Instance, device: vk::PhysicalDevice) -> Result<bool> {

        let available_extensions: Vec<vk::ExtensionProperties>;

        unsafe {
            available_extensions = instance.enumerate_device_extension_properties(device)?;
        }

        let mut required_extensions_set: HashSet<&CStr> = HashSet::from_iter(DEVICE_EXTENSIONS.iter().map(|s| unsafe { CStr::from_ptr(*s) }));

        for extension in available_extensions.iter() {
            let extension_name = extension.extension_name_as_c_str()?;
            required_extensions_set.remove(&extension_name);
        }

        Ok(required_extensions_set.is_empty())
    }

    fn query_swapchain_support(instance: &Instance, device: vk::PhysicalDevice, surface: vk::SurfaceKHR) -> Result<SwapChainSupportDetails> {

        let surface_instance = khr::surface::Instance::new(&*ENTRY, instance);

        unsafe {
            let details = SwapChainSupportDetails {
                capabilities: surface_instance.get_physical_device_surface_capabilities(device, surface)?,
                formats: surface_instance.get_physical_device_surface_formats(device, surface)?,
                present_modes: surface_instance.get_physical_device_surface_present_modes(device, surface)?,
            };

            Ok(details)
        }
    }

    fn find_supported_format(instance: &Instance, device: vk::PhysicalDevice, candidates: Vec<vk::Format>, tiling: vk::ImageTiling, features: vk::FormatFeatureFlags) -> Result<vk::Format> {
        for format in candidates.iter() {
            unsafe {
                let props = instance.get_physical_device_format_properties(device, *format);

                match tiling {
                    vk::ImageTiling::LINEAR => {
                        if props.linear_tiling_features & features == features {
                            return Ok(*format)
                        }
                    },

                    vk::ImageTiling::OPTIMAL => {
                        if props.optimal_tiling_features & features == features {
                            return Ok(*format)
                        }
                    }

                    _ => {}
                }
            }
        }

        bail!("failed to find suitable format")
    }

    fn is_device_suitable(instance: &Instance, device: vk::PhysicalDevice, kinds: &[QueueKind]) -> Result<bool> {

        let families = unsafe { instance.get_physical_device_queue_family_properties(device) };

        if assign_queues(kinds, &families).is_none() {
            return Ok(false);
        }

        if !Self::check_device_extension_support(instance, device)? {
            return Ok(false);
        }

        // Swapchain support is validated per-surface when a window is attached, not here.

        let mut descriptor_indexing_features = vk::PhysicalDeviceDescriptorIndexingFeatures::default();
        let mut synchronization2_features = vk::PhysicalDeviceSynchronization2Features::default();
        let mut dynamic_rendering_features = vk::PhysicalDeviceDynamicRenderingFeatures::default();
        let mut mesh_shader_features = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut storage_8bit_features = vk::PhysicalDevice8BitStorageFeaturesKHR::default();
        let mut scalar_block_layout_features = vk::PhysicalDeviceScalarBlockLayoutFeaturesEXT::default();
        let mut timeline_semaphore_features = vk::PhysicalDeviceTimelineSemaphoreFeaturesKHR::default();
        let mut maintenance4 = vk::PhysicalDeviceMaintenance4FeaturesKHR::default();
        let mut buffer_device_address_features = vk::PhysicalDeviceBufferDeviceAddressFeaturesKHR::default();
        let mut maintenance5_features = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
        let mut descriptor_heap_features = crate::gpuapi::backend::vulkan::descriptor_heap_ext::PhysicalDeviceDescriptorHeapFeatures::default();

        let mut features2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut descriptor_indexing_features)
            .push_next(&mut synchronization2_features)
            .push_next(&mut dynamic_rendering_features)
            .push_next(&mut mesh_shader_features)
            .push_next(&mut storage_8bit_features)
            .push_next(&mut scalar_block_layout_features)
            .push_next(&mut timeline_semaphore_features)
            .push_next(&mut maintenance4)
            .push_next(&mut buffer_device_address_features)
            .push_next(&mut maintenance5_features)
            .push_next(&mut descriptor_heap_features);

        unsafe {
            instance.get_physical_device_features2(device, &mut features2);
        }

        let mut subgroup_properties = vk::PhysicalDeviceSubgroupProperties::default();

        let mut properties2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup_properties);

        unsafe { instance.get_physical_device_properties2(device, &mut properties2) };

        Ok(features2.features.sampler_anisotropy == vk::TRUE &&
            features2.features.texture_compression_bc == vk::TRUE &&
            features2.features.shader_int64 == vk::TRUE &&
            descriptor_indexing_features.descriptor_binding_partially_bound == vk::TRUE &&
            descriptor_indexing_features.runtime_descriptor_array == vk::TRUE &&
            descriptor_indexing_features.descriptor_binding_variable_descriptor_count == vk::TRUE &&
            synchronization2_features.synchronization2 == vk::TRUE &&
            dynamic_rendering_features.dynamic_rendering == vk::TRUE &&
            mesh_shader_features.mesh_shader == vk::TRUE &&
            mesh_shader_features.task_shader == vk::TRUE &&
            storage_8bit_features.storage_buffer8_bit_access == vk::TRUE &&
            scalar_block_layout_features.scalar_block_layout == vk::TRUE &&
            timeline_semaphore_features.timeline_semaphore == vk::TRUE &&
            maintenance4.maintenance4 == vk::TRUE &&
            buffer_device_address_features.buffer_device_address == vk::TRUE &&
            maintenance5_features.maintenance5 == vk::TRUE &&
            descriptor_heap_features.descriptor_heap == vk::TRUE &&

            subgroup_properties.supported_operations.contains(vk::SubgroupFeatureFlags::BALLOT)
        )
    }

    fn pick_physical_device(instance: &Instance, kinds: &[QueueKind]) -> Result<vk::PhysicalDevice> {
        let mut physical_device = vk::PhysicalDevice::null();

        unsafe {
            for device in instance.enumerate_physical_devices()? {
                if Self::is_device_suitable(instance, device, kinds)? {
                    physical_device = device;
                    break;
                }
            }
        }

        if physical_device == vk::PhysicalDevice::null() {
           bail!("failed to find suitable GPU!");
        }

        unsafe {
            let props = instance.get_physical_device_properties(physical_device);
            println!("Physical device: {}", CStr::from_ptr(props.device_name.as_ptr()).to_str()?);
        }

        Ok(physical_device)
    }

    fn get_msaa_sample_count(instance: &Instance, device: vk::PhysicalDevice) -> Result<vk::SampleCountFlags> {

        let props: vk::PhysicalDeviceProperties;

        unsafe {
            props = instance.get_physical_device_properties(device);
        }

        let counts = props.limits.framebuffer_color_sample_counts & props.limits.framebuffer_depth_sample_counts;
        if counts & vk::SampleCountFlags::TYPE_64 == vk::SampleCountFlags::TYPE_64 { return Ok(vk::SampleCountFlags::TYPE_64); }
        if counts & vk::SampleCountFlags::TYPE_32 == vk::SampleCountFlags::TYPE_32 { return Ok(vk::SampleCountFlags::TYPE_32); }
        if counts & vk::SampleCountFlags::TYPE_16 == vk::SampleCountFlags::TYPE_16 { return Ok(vk::SampleCountFlags::TYPE_16); }
        if counts & vk::SampleCountFlags::TYPE_8 == vk::SampleCountFlags::TYPE_8 { return Ok(vk::SampleCountFlags::TYPE_8); }
        if counts & vk::SampleCountFlags::TYPE_4 == vk::SampleCountFlags::TYPE_4 { return Ok(vk::SampleCountFlags::TYPE_4); }
        if counts & vk::SampleCountFlags::TYPE_2 == vk::SampleCountFlags::TYPE_2 { return Ok(vk::SampleCountFlags::TYPE_2); }

        Ok(vk::SampleCountFlags::TYPE_1)
    }

    fn create_logical_device(instance: &Instance, assigned: &[(u32, u32)], device: vk::PhysicalDevice) -> Result<Arc<Device>> {

        let mut family_queue_counts = std::collections::HashMap::<u32, u32>::new();
        for &(family, index) in assigned {
            let count = family_queue_counts.entry(family).or_insert(0);
            *count = (*count).max(index + 1);
        }

        let priorities_storage: Vec<Vec<f32>> = family_queue_counts.values().map(|&count| vec![1.0; count as usize]).collect();
        let queue_create_infos: Vec<vk::DeviceQueueCreateInfo> = family_queue_counts.keys().zip(priorities_storage.iter()).map(|(&family, priorities)| {
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(priorities)
        }).collect();

        let mut device_features = vk::PhysicalDeviceFeatures2::default();
        device_features.features.sampler_anisotropy = vk::TRUE;
        device_features.features.texture_compression_bc = vk::TRUE;
        device_features.features.shader_int64 = vk::TRUE;
        device_features.features.shader_int16 = vk::TRUE;
        device_features.features.fragment_stores_and_atomics = vk::TRUE;

        // Optional pipeline state: enabled when present so pipelines that need it work.
        let supported = unsafe { instance.get_physical_device_features(device) };
        let f = &mut device_features.features;
        f.fill_mode_non_solid = supported.fill_mode_non_solid;
        f.wide_lines = supported.wide_lines;
        f.depth_clamp = supported.depth_clamp;
        f.depth_bias_clamp = supported.depth_bias_clamp;
        f.depth_bounds = supported.depth_bounds;
        f.sample_rate_shading = supported.sample_rate_shading;
        f.alpha_to_one = supported.alpha_to_one;
        f.logic_op = supported.logic_op;
        f.independent_blend = supported.independent_blend;
        f.dual_src_blend = supported.dual_src_blend;
        f.multi_viewport = supported.multi_viewport;

        let mut multiview_supported = vk::PhysicalDeviceMultiviewFeatures::default();
        unsafe { instance.get_physical_device_features2(device, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut multiview_supported)) };
        let mut multiview_features = vk::PhysicalDeviceMultiviewFeatures::default().multiview(multiview_supported.multiview == vk::TRUE);

        let mut storage_16bit_features = vk::PhysicalDevice16BitStorageFeatures::default()
            .storage_buffer16_bit_access(true)
            .uniform_and_storage_buffer16_bit_access(true);

        let mut descriptor_indexing_features = vk::PhysicalDeviceDescriptorIndexingFeatures::default()
            .descriptor_binding_partially_bound(true)
            .descriptor_binding_variable_descriptor_count(true)
            .runtime_descriptor_array(true)
            .shader_sampled_image_array_non_uniform_indexing(true)
            .descriptor_binding_sampled_image_update_after_bind(true);

        let mut mesh_shading_features = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
            .mesh_shader(true)
            .task_shader(true);

        let mut storage_buffer_8bit = vk::PhysicalDevice8BitStorageFeaturesKHR::default()
            .storage_buffer8_bit_access(true)
            .uniform_and_storage_buffer8_bit_access(true);

        let mut shader_int8_features = vk::PhysicalDeviceShaderFloat16Int8Features::default()
            .shader_int8(true);

        let mut scalar_block_layout_features = vk::PhysicalDeviceScalarBlockLayoutFeaturesEXT::default()
            .scalar_block_layout(true);

        let mut timeline_semaphore_features = vk::PhysicalDeviceTimelineSemaphoreFeaturesKHR::default()
            .timeline_semaphore(true);

        let mut buffer_device_address_features = vk::PhysicalDeviceBufferDeviceAddressFeaturesKHR::default()
            .buffer_device_address(true);
        
        let mut atomic_int64_features = vk::PhysicalDeviceShaderAtomicInt64Features::default()
            .shader_buffer_int64_atomics(true);

        let mut memory_model_features = vk::PhysicalDeviceVulkanMemoryModelFeatures::default()
            .vulkan_memory_model(true)
            .vulkan_memory_model_device_scope(true);

        let mut vulkan_13_features = vk::PhysicalDeviceVulkan13Features::default()
            .shader_demote_to_helper_invocation(true)
            .synchronization2(true)
            .dynamic_rendering(true)
            .maintenance4(true);

        let mut maintenance5_features = vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);
        let mut descriptor_heap_features = crate::gpuapi::backend::vulkan::descriptor_heap_ext::PhysicalDeviceDescriptorHeapFeatures::default();
        descriptor_heap_features.descriptor_heap = vk::TRUE;

        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_infos)
            .push_next(&mut device_features)
            .push_next(&mut vulkan_13_features)
            .push_next(&mut descriptor_indexing_features)
            .push_next(&mut mesh_shading_features)
            .push_next(&mut storage_buffer_8bit)
            .push_next(&mut storage_16bit_features)
            .push_next(&mut shader_int8_features)
            .push_next(&mut scalar_block_layout_features)
            .push_next(&mut timeline_semaphore_features)
            .push_next(&mut buffer_device_address_features)
            .push_next(&mut atomic_int64_features)
            .push_next(&mut memory_model_features)
            .push_next(&mut multiview_features)
            .push_next(&mut maintenance5_features)
            .push_next(&mut descriptor_heap_features)
            .enabled_extension_names(DEVICE_EXTENSIONS);

        unsafe {
            Ok(Arc::new(instance.create_device(device, &info, None)?))
        }
    }

    fn create_allocator(instance: &Instance, device: Arc<Device>, physical_device: vk::PhysicalDevice) -> Result<Allocator> {
        let mut info = AllocatorCreateInfo::new(instance, &device, physical_device);
        info.vulkan_api_version = vk::API_VERSION_1_3;
        info.flags = AllocatorCreateFlags::BUFFER_DEVICE_ADDRESS | AllocatorCreateFlags::EXT_MEMORY_BUDGET;

        unsafe { Ok(Allocator::new(info)?) }
    }

}
#[cfg(test)]
mod windowless_smoke {
    use ash::vk;

    use super::{assign_queues, BnanDevice};
    use crate::gpuapi::api::QueueKind::{Compute, Graphics, Transfer};

    #[test]
    #[ignore = "requires a Vulkan GPU at test time; run with --ignored"]
    fn creates_device_without_window() {
        let _gpu = crate::gpuapi::GPU_TEST_LOCK.lock().unwrap();
        let dev = BnanDevice::new(&[Graphics, Compute]).expect("device creation failed");
        assert_eq!(dev.queues.len(), 2);
    }

    fn family(flags: vk::QueueFlags, queue_count: u32) -> vk::QueueFamilyProperties {
        vk::QueueFamilyProperties { queue_flags: flags, queue_count, ..Default::default() }
    }

    #[test]
    fn queues_spread_over_dedicated_families_then_alias() {
        let all = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
        let families = [family(all, 16), family(vk::QueueFlags::TRANSFER, 2), family(vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER, 8)];
        let assigned = assign_queues(&[Graphics, Compute, Transfer, Transfer, Transfer, Graphics], &families).unwrap();
        assert_eq!(assigned, vec![(0, 0), (2, 0), (1, 0), (1, 1), (1, 0), (0, 1)]);
    }

    #[test]
    fn one_family_with_one_queue_serves_every_request() {
        let all = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
        assert_eq!(assign_queues(&[Graphics, Compute, Transfer], &[family(all, 1)]).unwrap(), vec![(0, 0); 3]);
        assert!(assign_queues(&[Graphics], &[family(vk::QueueFlags::COMPUTE, 1)]).is_none());
    }
}
