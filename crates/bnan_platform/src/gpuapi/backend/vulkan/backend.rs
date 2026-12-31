use std::ffi::CString;

use anyhow::{anyhow, Result};
use ash::vk;

use crate::gpuapi::backend::*;
use crate::gpuapi::backend::vulkan::buffer::BnanBuffer;
use crate::gpuapi::backend::vulkan::command_pool::VulkanCommandAllocator;
use crate::gpuapi::backend::vulkan::convert;
use crate::gpuapi::backend::vulkan::descriptor_heap_ext as dh;
use crate::gpuapi::backend::vulkan::gpu_device::VulkanDevice;
use crate::gpuapi::backend::vulkan::image::{AttachmentView, BnanImage, DescriptorImageInfo};
use crate::gpuapi::backend::vulkan::memory_pool::BnanMemoryPool;
use crate::gpuapi::backend::vulkan::pipeline::BnanPipeline;
use crate::gpuapi::backend::vulkan::swapchain::BnanSwapchain;
use crate::window::BnanWindow;

pub struct Vulkan;

fn align_up(value: u64, alignment: u64) -> u64 {
    if alignment <= 1 { value } else { value.div_ceil(alignment) * alignment }
}

impl Backend for Vulkan {
    type Device = VulkanDevice;
    type Buffer = BnanBuffer;
    type Image = BnanImage;
    type AttachmentView = AttachmentView;
    type Pipeline = BnanPipeline;
    type Timeline = vk::Semaphore;
    type MemoryPool = BnanMemoryPool;
    type Swapchain = BnanSwapchain;
    type TimestampPool = vk::QueryPool;
    type CommandAllocator = VulkanCommandAllocator;
    type CommandList = vk::CommandBuffer;

    fn queue_kinds(device: &VulkanDevice) -> Vec<QueueKind> {
        device.inner.queues.iter().map(|slot| slot.kind).collect()
    }

    fn device_info(device: &VulkanDevice) -> DeviceInfo {
        let props = device.inner.get_physical_device_properties().properties;
        let heap = Self::heap_info(device);
        let resource_capacity = (device.heap_props.max_resource_heap_size.saturating_sub(heap.resource_reserved) / heap.resource_stride).min(u32::MAX as u64) as u32;
        let sampler_capacity = (device.heap_props.max_sampler_heap_size.saturating_sub(heap.sampler_reserved) / heap.sampler_stride).min(u32::MAX as u64) as u32;
        DeviceInfo {
            name: props.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            limits: DeviceLimits {
                max_push_data_size: device.heap_props.max_push_data_size as u32,
                min_uniform_buffer_offset_alignment: props.limits.min_uniform_buffer_offset_alignment,
                min_storage_buffer_offset_alignment: props.limits.min_storage_buffer_offset_alignment,
                max_samples: convert::max_samples(device.inner.msaa_samples),
                resource_heap_capacity: resource_capacity,
                sampler_heap_capacity: sampler_capacity,
                timestamp_period: props.limits.timestamp_period,
            },
        }
    }

    fn supported_image_usage(device: &VulkanDevice, format: Format) -> ImageUsage {
        let props = unsafe { device.inner.instance.get_physical_device_format_properties(device.inner.physical_device, convert::format(format)) };
        let features = props.optimal_tiling_features;
        let mut usage = ImageUsage::empty();
        for (feature, flag) in [
            (vk::FormatFeatureFlags::TRANSFER_SRC, ImageUsage::TRANSFER_SRC),
            (vk::FormatFeatureFlags::TRANSFER_DST, ImageUsage::TRANSFER_DST),
            (vk::FormatFeatureFlags::SAMPLED_IMAGE, ImageUsage::SAMPLED),
            (vk::FormatFeatureFlags::STORAGE_IMAGE, ImageUsage::STORAGE),
            (vk::FormatFeatureFlags::COLOR_ATTACHMENT, ImageUsage::COLOR_ATTACHMENT),
            (vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT, ImageUsage::DEPTH_STENCIL_ATTACHMENT),
        ] {
            if features.contains(feature) {
                usage |= flag;
            }
        }
        usage
    }

    fn memory_budget(device: &VulkanDevice) -> Result<MemoryBudget> {
        let budgets = device.inner.allocator.get_heap_budgets()?;
        let heap = budgets.get(device.device_local_heap).ok_or_else(|| anyhow!("no device-local heap"))?;
        Ok(MemoryBudget { device_local_budget: heap.budget, device_local_usage: heap.usage })
    }

    fn wait_idle(device: &VulkanDevice) -> Result<()> {
        let _queues = device.lock_all_queues();
        unsafe { device.device().device_wait_idle()? };
        Ok(())
    }

    fn create_memory_pool(device: &VulkanDevice, desc: &MemoryPoolDesc) -> Result<BnanMemoryPool> {
        BnanMemoryPool::new(device, desc)
    }

    fn destroy_memory_pool(_device: &VulkanDevice, pool: BnanMemoryPool) {
        drop(pool);
    }

    fn create_buffer(device: &VulkanDevice, desc: &BufferDesc, pool: Option<&BnanMemoryPool>) -> Result<BnanBuffer> {
        BnanBuffer::from_desc(device, desc, pool)
    }

    fn destroy_buffer(_device: &VulkanDevice, buffer: BnanBuffer) {
        drop(buffer);
    }

    fn buffer_device_address(_device: &VulkanDevice, buffer: &BnanBuffer) -> u64 {
        buffer.device_address()
    }

    fn buffer_mapped_ptr(_device: &VulkanDevice, buffer: &BnanBuffer) -> Option<*mut u8> {
        buffer.get_mapped_memory_ptr().ok()
    }

    fn flush_buffer(_device: &VulkanDevice, buffer: &BnanBuffer, offset: u64, size: u64) -> Result<()> {
        buffer.flush(offset, size)
    }

    fn create_image(device: &VulkanDevice, desc: &ImageDesc, pool: Option<&BnanMemoryPool>) -> Result<BnanImage> {
        BnanImage::new(device.inner.clone(), desc, pool)
    }

    fn destroy_image(device: &VulkanDevice, image: BnanImage) {
        drop(image);
    }

    fn create_attachment_view(device: &VulkanDevice, image: &BnanImage, desc: &ImageViewDesc) -> Result<AttachmentView> {
        AttachmentView::new(device.inner.clone(), image, desc)
    }

    fn destroy_attachment_view(device: &VulkanDevice, view: AttachmentView) {
        drop(view);
    }

    fn heap_info(device: &VulkanDevice) -> HeapInfo {
        let p = &device.heap_props;
        let resource_alignment = p.image_descriptor_alignment.max(p.buffer_descriptor_alignment);
        HeapInfo {
            resource_stride: align_up(p.image_descriptor_size.max(p.buffer_descriptor_size), resource_alignment),
            sampler_stride: align_up(p.sampler_descriptor_size, p.sampler_descriptor_alignment),
            resource_reserved: align_up(p.min_resource_heap_reserved_range, resource_alignment),
            sampler_reserved: align_up(p.min_sampler_heap_reserved_range, p.sampler_descriptor_alignment),
        }
    }

    fn create_heap_buffer(device: &VulkanDevice, kind: HeapKind, size: u64) -> Result<BnanBuffer> {
        let alignment = match kind {
            HeapKind::Resource => device.heap_props.resource_heap_alignment,
            HeapKind::Sampler => device.heap_props.sampler_heap_alignment,
        };
        BnanBuffer::new_descriptor_heap(device, size, alignment)
    }

    fn write_resource_descriptor(device: &VulkanDevice, dst: &mut [u8], descriptor: &BackendResourceDescriptor<Self>) -> Result<()> {
        let image_info;
        let view_info;
        let range;
        let info = match descriptor {
            BackendResourceDescriptor::SampledImage { image, view, layout } => {
                view_info = DescriptorImageInfo::new(image, view).0;
                image_info = dh::ImageDescriptorInfo { s_type: dh::structure_type::IMAGE_DESCRIPTOR_INFO, p_next: std::ptr::null(), p_view: &view_info, layout: convert::layout(*layout) };
                dh::ResourceDescriptorInfo { s_type: dh::structure_type::RESOURCE_DESCRIPTOR_INFO, p_next: std::ptr::null(), ty: vk::DescriptorType::SAMPLED_IMAGE, data: dh::ResourceDescriptorData { p_image: &image_info } }
            }
            BackendResourceDescriptor::StorageImage { image, view } => {
                view_info = DescriptorImageInfo::new(image, view).0;
                image_info = dh::ImageDescriptorInfo { s_type: dh::structure_type::IMAGE_DESCRIPTOR_INFO, p_next: std::ptr::null(), p_view: &view_info, layout: vk::ImageLayout::GENERAL };
                dh::ResourceDescriptorInfo { s_type: dh::structure_type::RESOURCE_DESCRIPTOR_INFO, p_next: std::ptr::null(), ty: vk::DescriptorType::STORAGE_IMAGE, data: dh::ResourceDescriptorData { p_image: &image_info } }
            }
            BackendResourceDescriptor::UniformBuffer { buffer, offset, size } | BackendResourceDescriptor::StorageBuffer { buffer, offset, size } => {
                let ty = if matches!(descriptor, BackendResourceDescriptor::UniformBuffer { .. }) { vk::DescriptorType::UNIFORM_BUFFER } else { vk::DescriptorType::STORAGE_BUFFER };
                range = dh::DeviceAddressRange { address: buffer.device_address() + offset, size: *size };
                dh::ResourceDescriptorInfo { s_type: dh::structure_type::RESOURCE_DESCRIPTOR_INFO, p_next: std::ptr::null(), ty, data: dh::ResourceDescriptorData { p_address_range: &range } }
            }
        };
        unsafe { device.heap.write_resource_descriptors(&[info], &[dh::HostAddressRange { address: dst.as_mut_ptr().cast(), size: dst.len() }]) }
    }

    fn write_sampler_descriptor(device: &VulkanDevice, dst: &mut [u8], desc: &SamplerDesc) -> Result<()> {
        let info = convert::sampler_info(desc);
        unsafe { device.heap.write_sampler_descriptors(&[info], &[dh::HostAddressRange { address: dst.as_mut_ptr().cast(), size: dst.len() }]) }
    }

    fn create_compute_pipeline(device: &VulkanDevice, desc: &ComputePipelineDesc) -> Result<BnanPipeline> {
        BnanPipeline::new_compute_pipeline(device, desc)
    }

    fn create_graphics_pipeline(device: &VulkanDevice, desc: &GraphicsPipelineDesc) -> Result<BnanPipeline> {
        match desc.shaders {
            GraphicsShaders::Mesh { task, mesh, fragment } => BnanPipeline::new_graphics_pipeline(device, task.as_ref(), &mesh, &fragment, desc),
            GraphicsShaders::Vertex { vertex, fragment, .. } => BnanPipeline::new_traditional_graphics_pipeline(device, &vertex, &fragment, desc),
        }
    }

    fn destroy_pipeline(device: &VulkanDevice, pipeline: BnanPipeline) {
        drop(pipeline);
    }

    fn create_timeline(device: &VulkanDevice, initial: u64) -> Result<vk::Semaphore> {
        let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(initial);
        Ok(unsafe { device.device().create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None)? })
    }

    fn destroy_timeline(device: &VulkanDevice, timeline: vk::Semaphore) {
        unsafe { device.device().destroy_semaphore(timeline, None) };
    }

    fn timeline_value(device: &VulkanDevice, timeline: &vk::Semaphore) -> Result<u64> {
        Ok(unsafe { device.device().get_semaphore_counter_value(*timeline)? })
    }

    fn wait_timeline(device: &VulkanDevice, timeline: &vk::Semaphore, value: u64, timeout_ns: u64) -> Result<bool> {
        let semaphores = [*timeline];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
        match unsafe { device.device().wait_semaphores(&info, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    fn wait_timelines_any(device: &VulkanDevice, waits: &[(vk::Semaphore, u64)], timeout_ns: u64) -> Result<bool> {
        let semaphores: Vec<_> = waits.iter().map(|w| w.0).collect();
        let values: Vec<_> = waits.iter().map(|w| w.1).collect();
        let info = vk::SemaphoreWaitInfo::default().flags(vk::SemaphoreWaitFlags::ANY).semaphores(&semaphores).values(&values);
        match unsafe { device.device().wait_semaphores(&info, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    fn signal_timeline(device: &VulkanDevice, timeline: &vk::Semaphore, value: u64) -> Result<()> {
        unsafe { device.device().signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(*timeline).value(value))? };
        Ok(())
    }

    fn create_timestamp_pool(device: &VulkanDevice, count: u32) -> Result<vk::QueryPool> {
        let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(count);
        Ok(unsafe { device.device().create_query_pool(&info, None)? })
    }

    fn destroy_timestamp_pool(device: &VulkanDevice, pool: vk::QueryPool) {
        unsafe { device.device().destroy_query_pool(pool, None) };
    }

    fn read_timestamps(device: &VulkanDevice, pool: &vk::QueryPool, first: u32, count: u32) -> Result<Option<Vec<u64>>> {
        let mut ticks = vec![0u64; count as usize];
        match unsafe { device.device().get_query_pool_results(*pool, first, &mut ticks, vk::QueryResultFlags::TYPE_64) } {
            Ok(()) => {
                let period = device.inner.get_physical_device_properties().properties.limits.timestamp_period as f64;
                Ok(Some(ticks.into_iter().map(|t| (t as f64 * period) as u64).collect()))
            }
            Err(vk::Result::NOT_READY) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    fn create_swapchain(device: &VulkanDevice, window: &BnanWindow, desc: &SwapchainDesc) -> Result<(BnanSwapchain, BackendSwapchainImages<Self>)> {
        BnanSwapchain::new(device, window, desc)
    }

    fn resize_swapchain(device: &VulkanDevice, swapchain: &mut BnanSwapchain, extent: Extent2D) -> Result<BackendSwapchainImages<Self>> {
        swapchain.recreate(device, extent)
    }

    fn destroy_swapchain(device: &VulkanDevice, swapchain: BnanSwapchain) {
        swapchain.destroy(device);
    }

    fn acquire(device: &VulkanDevice, swapchain: &mut BnanSwapchain) -> Result<Option<u32>> {
        swapchain.acquire(device)
    }

    fn present(device: &VulkanDevice, queue: Queue, swapchain: &BnanSwapchain, index: u32) -> Result<bool> {
        let waits = [swapchain.present_semaphores[index as usize]];
        let swapchains = [swapchain.swapchain];
        let indices = [index];
        let info = vk::PresentInfoKHR::default().wait_semaphores(&waits).swapchains(&swapchains).image_indices(&indices);
        let _lock = device.queue_lock(queue);
        match unsafe { device.swapchain_fns.queue_present(device.queue(queue), &info) } {
            Ok(suboptimal) => Ok(suboptimal),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(true),
            Err(e) => Err(e.into()),
        }
    }

    fn create_command_allocator(device: &VulkanDevice, queue: Queue) -> Result<VulkanCommandAllocator> {
        VulkanCommandAllocator::new(device.device(), device.queue_family(queue))
    }

    fn destroy_command_allocator(device: &VulkanDevice, allocator: VulkanCommandAllocator) {
        allocator.destroy(device.device());
    }

    fn reset_command_allocator(device: &VulkanDevice, allocator: &mut VulkanCommandAllocator) -> Result<()> {
        allocator.reset(device.device())
    }

    fn begin_command_list(device: &VulkanDevice, allocator: &mut VulkanCommandAllocator) -> Result<vk::CommandBuffer> {
        let cb = allocator.next(device.device())?;
        let info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { device.device().begin_command_buffer(cb, &info)? };
        Ok(cb)
    }

    fn submit(device: &VulkanDevice, queue: Queue, lists: Vec<vk::CommandBuffer>, submit: &BackendSubmit<Self>) -> Result<()> {
        for cb in &lists {
            unsafe { device.device().end_command_buffer(*cb)? };
        }
        let cb_infos: Vec<_> = lists.iter().map(|cb| vk::CommandBufferSubmitInfo::default().command_buffer(*cb)).collect();

        let mut waits: Vec<_> = submit.waits.iter()
            .map(|(t, value, stages)| vk::SemaphoreSubmitInfo::default().semaphore(**t).value(*value).stage_mask(convert::stages(*stages)))
            .collect();
        if let Some((swapchain, index, stages)) = submit.wait_acquire {
            let semaphore = swapchain.image_acquire[index as usize];
            waits.push(vk::SemaphoreSubmitInfo::default().semaphore(semaphore).stage_mask(convert::stages(stages)));
        }
        let mut signals: Vec<_> = submit.signals.iter()
            .map(|(t, value, stages)| vk::SemaphoreSubmitInfo::default().semaphore(**t).value(*value).stage_mask(convert::stages(*stages)))
            .collect();
        if let Some((swapchain, index, stages)) = submit.signal_present {
            signals.push(vk::SemaphoreSubmitInfo::default()
                .semaphore(swapchain.present_semaphores[index as usize])
                .stage_mask(convert::stages(stages)));
        }

        let info = vk::SubmitInfo2::default().command_buffer_infos(&cb_infos).wait_semaphore_infos(&waits).signal_semaphore_infos(&signals);
        let _lock = device.queue_lock(queue);
        unsafe { device.device().queue_submit2(device.queue(queue), &[info], vk::Fence::null())? };
        Ok(())
    }

    fn cmd_bind_heaps(device: &VulkanDevice, cl: &mut vk::CommandBuffer, resource: &BackendHeapBinding<Self>, sampler: &BackendHeapBinding<Self>) {
        let bind = |h: &BackendHeapBinding<Self>| dh::BindHeapInfo {
            s_type: dh::structure_type::BIND_HEAP_INFO,
            p_next: std::ptr::null(),
            heap_range: dh::DeviceAddressRange { address: h.buffer.device_address(), size: h.size },
            reserved_range_offset: h.reserved_offset,
            reserved_range_size: h.reserved_size,
        };
        unsafe {
            device.heap.cmd_bind_resource_heap(*cl, &bind(resource));
            device.heap.cmd_bind_sampler_heap(*cl, &bind(sampler));
        }
    }

    fn cmd_barriers(device: &VulkanDevice, cl: &mut vk::CommandBuffer, memory: &[MemoryBarrier], buffers: &[BackendBufferBarrier<Self>], images: &[BackendImageBarrier<Self>]) {
        let families = |t: Option<QueueTransfer>| match t {
            Some(t) => (device.queue_family(t.src), device.queue_family(t.dst)),
            None => (vk::QUEUE_FAMILY_IGNORED, vk::QUEUE_FAMILY_IGNORED),
        };
        let memory: Vec<_> = memory.iter().map(|b| vk::MemoryBarrier2::default()
            .src_stage_mask(convert::stages(b.src.stages)).src_access_mask(convert::access(b.src.access))
            .dst_stage_mask(convert::stages(b.dst.stages)).dst_access_mask(convert::access(b.dst.access))).collect();
        let buffers: Vec<_> = buffers.iter().map(|b| {
            let (src_family, dst_family) = families(b.queue_transfer);
            vk::BufferMemoryBarrier2::default()
                .buffer(b.buffer.buffer).offset(b.offset).size(b.size.unwrap_or(vk::WHOLE_SIZE))
                .src_queue_family_index(src_family).dst_queue_family_index(dst_family)
                .src_stage_mask(convert::stages(b.src.stages)).src_access_mask(convert::access(b.src.access))
                .dst_stage_mask(convert::stages(b.dst.stages)).dst_access_mask(convert::access(b.dst.access))
        }).collect();
        let images: Vec<_> = images.iter().map(|b| {
            let (src_family, dst_family) = families(b.queue_transfer);
            vk::ImageMemoryBarrier2::default()
                .image(b.image.image).subresource_range(b.image.subresource_range(b.range))
                .old_layout(convert::layout(b.old_layout)).new_layout(convert::layout(b.new_layout))
                .src_queue_family_index(src_family).dst_queue_family_index(dst_family)
                .src_stage_mask(convert::stages(b.src.stages)).src_access_mask(convert::access(b.src.access))
                .dst_stage_mask(convert::stages(b.dst.stages)).dst_access_mask(convert::access(b.dst.access))
        }).collect();
        let dependency = vk::DependencyInfo::default().memory_barriers(&memory).buffer_memory_barriers(&buffers).image_memory_barriers(&images);
        unsafe { device.device().cmd_pipeline_barrier2(*cl, &dependency) };
    }

    fn cmd_bind_pipeline(device: &VulkanDevice, cl: &mut vk::CommandBuffer, pipeline: &BnanPipeline) {
        unsafe { device.device().cmd_bind_pipeline(*cl, pipeline.bind_point, pipeline.pipeline) };
    }

    fn cmd_push_data(device: &VulkanDevice, cl: &mut vk::CommandBuffer, offset: u32, data: &[u8]) {
        unsafe { device.heap.cmd_push_data(*cl, offset, data) };
    }

    fn cmd_dispatch(device: &VulkanDevice, cl: &mut vk::CommandBuffer, x: u32, y: u32, z: u32) {
        unsafe { device.device().cmd_dispatch(*cl, x, y, z) };
    }

    fn cmd_dispatch_indirect(device: &VulkanDevice, cl: &mut vk::CommandBuffer, buffer: &BnanBuffer, offset: u64) {
        unsafe { device.device().cmd_dispatch_indirect(*cl, buffer.buffer, offset) };
    }

    fn cmd_begin_rendering(device: &VulkanDevice, cl: &mut vk::CommandBuffer, rendering: &BackendRendering<Self>) {
        let color: Vec<_> = rendering.color.iter().map(|a| {
            let mut info = vk::RenderingAttachmentInfo::default()
                .image_view(a.view.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(convert::load_op(a.load))
                .store_op(convert::store_op(a.store))
                .clear_value(vk::ClearValue { color: convert::clear_color(a.clear) });
            if let Some((view, mode)) = a.resolve {
                info = info.resolve_mode(convert::resolve_mode(mode)).resolve_image_view(view.view).resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
            }
            info
        }).collect();
        let depth = rendering.depth.as_ref().map(|a| {
            let mut info = vk::RenderingAttachmentInfo::default()
                .image_view(a.view.view)
                .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .load_op(convert::load_op(a.load))
                .store_op(convert::store_op(a.store))
                .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: a.clear_depth, stencil: a.clear_stencil } });
            if let Some((view, mode)) = a.resolve {
                info = info.resolve_mode(convert::resolve_mode(mode)).resolve_image_view(view.view).resolve_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
            }
            info
        });
        let mut info = vk::RenderingInfo::default()
            .render_area(convert::rect2d(rendering.area))
            .layer_count(1)
            .view_mask(rendering.view_mask)
            .color_attachments(&color);
        if let Some(depth) = depth.as_ref() {
            info = info.depth_attachment(depth);
        }
        unsafe { device.device().cmd_begin_rendering(*cl, &info) };
    }

    fn cmd_end_rendering(device: &VulkanDevice, cl: &mut vk::CommandBuffer) {
        unsafe { device.device().cmd_end_rendering(*cl) };
    }

    fn cmd_set_viewports(device: &VulkanDevice, cl: &mut vk::CommandBuffer, first: u32, viewports: &[Viewport]) {
        let viewports: Vec<_> = viewports.iter()
            .map(|v| vk::Viewport { x: v.x, y: v.y, width: v.width, height: v.height, min_depth: v.min_depth, max_depth: v.max_depth })
            .collect();
        unsafe { device.device().cmd_set_viewport(*cl, first, &viewports) };
    }

    fn cmd_set_scissors(device: &VulkanDevice, cl: &mut vk::CommandBuffer, first: u32, scissors: &[Rect2D]) {
        let scissors: Vec<_> = scissors.iter().map(|s| convert::rect2d(*s)).collect();
        unsafe { device.device().cmd_set_scissor(*cl, first, &scissors) };
    }

    fn cmd_set_dynamic(device: &VulkanDevice, cl: &mut vk::CommandBuffer, state: DynamicState) {
        let d = device.device();
        let cl = *cl;
        unsafe {
            match state {
                DynamicState::LineWidth(w) => d.cmd_set_line_width(cl, w),
                DynamicState::DepthBias(b) => d.cmd_set_depth_bias(cl, b.constant, b.clamp, b.slope),
                DynamicState::BlendConstants(c) => d.cmd_set_blend_constants(cl, &c),
                DynamicState::DepthBounds([min, max]) => d.cmd_set_depth_bounds(cl, min, max),
                DynamicState::StencilCompareMask(f, m) => d.cmd_set_stencil_compare_mask(cl, convert::stencil_faces(f), m),
                DynamicState::StencilWriteMask(f, m) => d.cmd_set_stencil_write_mask(cl, convert::stencil_faces(f), m),
                DynamicState::StencilReference(f, r) => d.cmd_set_stencil_reference(cl, convert::stencil_faces(f), r),
                DynamicState::CullMode(m) => d.cmd_set_cull_mode(cl, convert::cull_mode(m)),
                DynamicState::FrontFace(f) => d.cmd_set_front_face(cl, convert::front_face(f)),
                DynamicState::DepthTest(on) => d.cmd_set_depth_test_enable(cl, on),
                DynamicState::DepthWrite(on) => d.cmd_set_depth_write_enable(cl, on),
                DynamicState::DepthCompare(op) => d.cmd_set_depth_compare_op(cl, convert::compare_op(op)),
                DynamicState::StencilTest(on) => d.cmd_set_stencil_test_enable(cl, on),
                DynamicState::StencilOp { faces, fail, pass, depth_fail, compare } => d.cmd_set_stencil_op(
                    cl, convert::stencil_faces(faces), convert::stencil_op(fail), convert::stencil_op(pass), convert::stencil_op(depth_fail), convert::compare_op(compare),
                ),
            }
        }
    }

    fn cmd_bind_vertex_buffers(device: &VulkanDevice, cl: &mut vk::CommandBuffer, first_binding: u32, buffers: &[(&BnanBuffer, u64)]) {
        let handles: Vec<_> = buffers.iter().map(|(b, _)| b.buffer).collect();
        let offsets: Vec<_> = buffers.iter().map(|(_, o)| *o).collect();
        unsafe { device.device().cmd_bind_vertex_buffers(*cl, first_binding, &handles, &offsets) };
    }

    fn cmd_bind_index_buffer(device: &VulkanDevice, cl: &mut vk::CommandBuffer, buffer: &BnanBuffer, offset: u64, index_type: IndexType) {
        unsafe { device.device().cmd_bind_index_buffer(*cl, buffer.buffer, offset, convert::index_type(index_type)) };
    }

    fn cmd_draw(device: &VulkanDevice, cl: &mut vk::CommandBuffer, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        unsafe { device.device().cmd_draw(*cl, vertices, instances, first_vertex, first_instance) };
    }

    fn cmd_draw_indexed(device: &VulkanDevice, cl: &mut vk::CommandBuffer, indices: u32, instances: u32, first_index: u32, vertex_offset: i32, first_instance: u32) {
        unsafe { device.device().cmd_draw_indexed(*cl, indices, instances, first_index, vertex_offset, first_instance) };
    }

    fn cmd_draw_mesh_tasks(device: &VulkanDevice, cl: &mut vk::CommandBuffer, x: u32, y: u32, z: u32) {
        unsafe { device.mesh_fns.cmd_draw_mesh_tasks(*cl, x, y, z) };
    }

    fn cmd_draw_mesh_tasks_indirect(device: &VulkanDevice, cl: &mut vk::CommandBuffer, buffer: &BnanBuffer, offset: u64, draw_count: u32, stride: u32) {
        unsafe { device.mesh_fns.cmd_draw_mesh_tasks_indirect(*cl, buffer.buffer, offset, draw_count, stride) };
    }

    fn cmd_fill_buffer(device: &VulkanDevice, cl: &mut vk::CommandBuffer, buffer: &BnanBuffer, offset: u64, size: Option<u64>, value: u32) {
        unsafe { device.device().cmd_fill_buffer(*cl, buffer.buffer, offset, size.unwrap_or(vk::WHOLE_SIZE), value) };
    }

    fn cmd_update_buffer(device: &VulkanDevice, cl: &mut vk::CommandBuffer, buffer: &BnanBuffer, offset: u64, data: &[u8]) {
        unsafe { device.device().cmd_update_buffer(*cl, buffer.buffer, offset, data) };
    }

    fn cmd_copy_buffer(device: &VulkanDevice, cl: &mut vk::CommandBuffer, src: &BnanBuffer, dst: &BnanBuffer, regions: &[BufferCopy]) {
        let regions: Vec<_> = regions.iter().map(|r| vk::BufferCopy { src_offset: r.src_offset, dst_offset: r.dst_offset, size: r.size }).collect();
        unsafe { device.device().cmd_copy_buffer(*cl, src.buffer, dst.buffer, &regions) };
    }

    fn cmd_copy_buffer_to_image(device: &VulkanDevice, cl: &mut vk::CommandBuffer, src: &BnanBuffer, dst: &BnanImage, dst_layout: ImageLayout, regions: &[BufferImageCopy]) {
        let regions = dst.buffer_copies(regions);
        unsafe { device.device().cmd_copy_buffer_to_image(*cl, src.buffer, dst.image, convert::layout(dst_layout), &regions) };
    }

    fn cmd_copy_image_to_buffer(device: &VulkanDevice, cl: &mut vk::CommandBuffer, src: &BnanImage, src_layout: ImageLayout, dst: &BnanBuffer, regions: &[BufferImageCopy]) {
        let regions = src.buffer_copies(regions);
        unsafe { device.device().cmd_copy_image_to_buffer(*cl, src.image, convert::layout(src_layout), dst.buffer, &regions) };
    }

    fn cmd_blit_image(device: &VulkanDevice, cl: &mut vk::CommandBuffer, src: &BnanImage, src_layout: ImageLayout, dst: &BnanImage, dst_layout: ImageLayout, regions: &[ImageBlit], filter: Filter) {
        let regions: Vec<_> = regions.iter().map(|r| vk::ImageBlit2::default()
            .src_subresource(src.subresource_layers(r.src_mip, 0, 1))
            .src_offsets([convert::offset3d(r.src_bounds[0]), convert::offset3d(r.src_bounds[1])])
            .dst_subresource(dst.subresource_layers(r.dst_mip, 0, 1))
            .dst_offsets([convert::offset3d(r.dst_bounds[0]), convert::offset3d(r.dst_bounds[1])])).collect();
        let info = vk::BlitImageInfo2::default()
            .src_image(src.image).src_image_layout(convert::layout(src_layout))
            .dst_image(dst.image).dst_image_layout(convert::layout(dst_layout))
            .regions(&regions).filter(convert::filter(filter));
        unsafe { device.device().cmd_blit_image2(*cl, &info) };
    }

    fn cmd_clear_color_image(device: &VulkanDevice, cl: &mut vk::CommandBuffer, image: &BnanImage, layout: ImageLayout, color: ClearColor, range: SubresourceRange) {
        let range = image.subresource_range(range);
        unsafe { device.device().cmd_clear_color_image(*cl, image.image, convert::layout(layout), &convert::clear_color(color), &[range]) };
    }

    fn cmd_reset_timestamps(device: &VulkanDevice, cl: &mut vk::CommandBuffer, pool: &vk::QueryPool, first: u32, count: u32) {
        unsafe { device.device().cmd_reset_query_pool(*cl, *pool, first, count) };
    }

    fn cmd_write_timestamp(device: &VulkanDevice, cl: &mut vk::CommandBuffer, pool: &vk::QueryPool, index: u32, stages: Stages) {
        unsafe { device.device().cmd_write_timestamp2(*cl, convert::stages(stages), *pool, index) };
    }

    fn cmd_begin_label(device: &VulkanDevice, cl: &mut vk::CommandBuffer, name: &str) {
        if let Some(debug) = &device.debug_utils {
            let name = CString::new(name).unwrap_or_default();
            unsafe { debug.cmd_begin_debug_utils_label(*cl, &vk::DebugUtilsLabelEXT::default().label_name(&name)) };
        }
    }

    fn cmd_end_label(device: &VulkanDevice, cl: &mut vk::CommandBuffer) {
        if let Some(debug) = &device.debug_utils {
            unsafe { debug.cmd_end_debug_utils_label(*cl) };
        }
    }
}
