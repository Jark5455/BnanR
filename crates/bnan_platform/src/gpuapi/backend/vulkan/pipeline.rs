use std::ffi::CString;
use std::sync::Arc;
use anyhow::*;
use ash::*;

use crate::gpuapi::api::{BindingKind, BindingSource, ColorTargetBlend, CompareOp, ComputePipelineDesc, DepthState, DynamicStates, GraphicsPipelineDesc, GraphicsShaders, Shader, ShaderBinding, ShaderFormat};
use crate::gpuapi::backend::Backend;
use crate::gpuapi::backend::vulkan::convert;
use crate::gpuapi::backend::vulkan::descriptor_heap_ext as dh;
use crate::gpuapi::backend::vulkan::device::BnanDevice;
use crate::gpuapi::backend::vulkan::gpu_device::VulkanDevice;
use crate::gpuapi::backend::vulkan::Vulkan;

const DEFAULT_COLOR_BLEND_ATTACHMENT_STATE: vk::PipelineColorBlendAttachmentState = vk::PipelineColorBlendAttachmentState {
    color_write_mask: vk::ColorComponentFlags::RGBA,
    blend_enable: vk::FALSE,
    src_color_blend_factor: vk::BlendFactor::ONE,
    dst_color_blend_factor: vk::BlendFactor::ZERO,
    color_blend_op: vk::BlendOp::ADD,
    src_alpha_blend_factor: vk::BlendFactor::ONE,
    dst_alpha_blend_factor: vk::BlendFactor::ZERO,
    alpha_blend_op: vk::BlendOp::ADD,
};

const DEFAULT_DYNAMIC_STATES: &'static [vk::DynamicState] = &[
    vk::DynamicState::VIEWPORT,
    vk::DynamicState::SCISSOR
];

pub struct BnanPipeline {
    pub device: Arc<BnanDevice>,
    pub shader_modules: Vec<vk::ShaderModule>,
    pub pipeline: vk::Pipeline,
    pub bind_point: vk::PipelineBindPoint,
}

pub struct GraphicsPipelineConfigInfo<'a> {
    pub binding_descriptions: Vec<vk::VertexInputBindingDescription>,
    pub attribute_descriptions: Vec<vk::VertexInputAttributeDescription>,
    pub color_blend_attachments: Vec<vk::PipelineColorBlendAttachmentState>,
    pub dynamic_states: Vec<vk::DynamicState>,
    pub color_attachment_formats: Vec<vk::Format>,
    pub sample_mask: [vk::SampleMask; 2],
    pub viewport_info: vk::PipelineViewportStateCreateInfo<'a>,
    pub input_assembly_info: vk::PipelineInputAssemblyStateCreateInfo<'a>,
    pub rasterization_info: vk::PipelineRasterizationStateCreateInfo<'a>,
    pub multisample_info: vk::PipelineMultisampleStateCreateInfo<'a>,
    pub color_blend_info: vk::PipelineColorBlendStateCreateInfo<'a>,
    pub depth_stencil_info: vk::PipelineDepthStencilStateCreateInfo<'a>,
    pub dynamic_state_info: vk::PipelineDynamicStateCreateInfo<'a>,
    pub pipeline_rendering_info: vk::PipelineRenderingCreateInfo<'a>,
}

impl<'a> Default for GraphicsPipelineConfigInfo<'a> {
    fn default() -> GraphicsPipelineConfigInfo<'a> {
        let mut info = GraphicsPipelineConfigInfo {
            binding_descriptions: Vec::new(),
            attribute_descriptions: Vec::new(),
            color_blend_attachments: vec![DEFAULT_COLOR_BLEND_ATTACHMENT_STATE],
            dynamic_states: DEFAULT_DYNAMIC_STATES.to_vec(),
            color_attachment_formats: Vec::new(),
            sample_mask: [!0; 2],
            viewport_info: Default::default(),
            input_assembly_info: Default::default(),
            rasterization_info: Default::default(),
            multisample_info: Default::default(),
            color_blend_info: Default::default(),
            depth_stencil_info: Default::default(),
            dynamic_state_info: Default::default(),
            pipeline_rendering_info: Default::default(),
        };

        info.viewport_info = info.viewport_info
            .viewport_count(1)
            .scissor_count(1);

        info.input_assembly_info = info.input_assembly_info
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
            .primitive_restart_enable(false);

        info.rasterization_info = info.rasterization_info
            .depth_clamp_enable(false)
            .rasterizer_discard_enable(false)
            .polygon_mode(vk::PolygonMode::FILL)
            .line_width(1.0)
            .cull_mode(vk::CullModeFlags::BACK)
            .front_face(vk::FrontFace::CLOCKWISE)
            .depth_bias_enable(false)
            .depth_bias_constant_factor(0.0)
            .depth_bias_clamp(0.0)
            .depth_bias_slope_factor(0.0);

        info.multisample_info = info.multisample_info
            .sample_shading_enable(false)
            .rasterization_samples(vk::SampleCountFlags::TYPE_1)
            .min_sample_shading(1.0)
            .alpha_to_coverage_enable(false)
            .alpha_to_one_enable(false);

        info.color_blend_info = info.color_blend_info
            .logic_op_enable(false)
            .logic_op(vk::LogicOp::COPY)
            .blend_constants([0.0, 0.0, 0.0, 0.0]);

        info.depth_stencil_info = info.depth_stencil_info
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL)
            .depth_bounds_test_enable(false)
            .min_depth_bounds(0.0)
            .max_depth_bounds(1.0)
            .stencil_test_enable(false);

        info
    }
}

impl<'a> GraphicsPipelineConfigInfo<'a> {
    pub fn from_desc(desc: &GraphicsPipelineDesc) -> Result<GraphicsPipelineConfigInfo<'a>> {
        let mut info = Self::default();

        if let GraphicsShaders::Vertex { vertex_buffers, .. } = desc.shaders {
            for (binding, layout) in vertex_buffers.iter().enumerate() {
                info.binding_descriptions.push(vk::VertexInputBindingDescription { binding: binding as u32, stride: layout.stride, input_rate: convert::input_rate(layout.input_rate) });
                info.attribute_descriptions.extend(layout.attributes.iter().map(|a| vk::VertexInputAttributeDescription {
                    location: a.location, binding: binding as u32, format: convert::format(a.format), offset: a.offset,
                }));
            }
        }

        info.viewport_info = info.viewport_info
            .viewport_count(desc.viewport_count)
            .scissor_count(desc.viewport_count);

        info.input_assembly_info = info.input_assembly_info
            .topology(convert::topology(desc.raster.topology))
            .primitive_restart_enable(desc.raster.primitive_restart);

        let bias = desc.raster.depth_bias.unwrap_or_default();
        info.rasterization_info = info.rasterization_info
            .depth_clamp_enable(desc.raster.depth_clamp)
            .rasterizer_discard_enable(desc.raster.rasterizer_discard)
            .polygon_mode(convert::polygon_mode(desc.raster.polygon))
            .line_width(desc.raster.line_width)
            .cull_mode(convert::cull_mode(desc.raster.cull))
            .front_face(convert::front_face(desc.raster.front_face))
            .depth_bias_enable(desc.raster.depth_bias.is_some() || desc.dynamic.contains(DynamicStates::DEPTH_BIAS))
            .depth_bias_constant_factor(bias.constant)
            .depth_bias_clamp(bias.clamp)
            .depth_bias_slope_factor(bias.slope);

        let ms = desc.multisample;
        info.sample_mask = [ms.sample_mask as u32, (ms.sample_mask >> 32) as u32];
        info.multisample_info = info.multisample_info
            .sample_shading_enable(ms.sample_shading.is_some())
            .rasterization_samples(convert::samples(ms.samples))
            .min_sample_shading(ms.sample_shading.unwrap_or(1.0))
            .alpha_to_coverage_enable(ms.alpha_to_coverage)
            .alpha_to_one_enable(ms.alpha_to_one);

        if !desc.blend.targets.is_empty() && desc.blend.targets.len() != desc.color_formats.len() {
            bail!("pipeline '{}': {} blend targets for {} color attachments", desc.name, desc.blend.targets.len(), desc.color_formats.len());
        }
        info.color_blend_attachments = (0..desc.color_formats.len())
            .map(|i| convert::color_target_blend(desc.blend.targets.get(i).copied().unwrap_or(ColorTargetBlend::OPAQUE)))
            .collect();
        info.color_blend_info = info.color_blend_info
            .logic_op_enable(desc.blend.logic_op.is_some())
            .logic_op(desc.blend.logic_op.map_or(vk::LogicOp::COPY, convert::logic_op))
            .blend_constants(desc.blend.constants);

        let depth = desc.depth.unwrap_or(DepthState::new(false, false, CompareOp::Always));
        let [min_bounds, max_bounds] = depth.bounds.unwrap_or([0.0, 1.0]);
        let stencil = desc.stencil.unwrap_or_default();
        info.depth_stencil_info = info.depth_stencil_info
            .depth_test_enable(depth.test)
            .depth_write_enable(depth.write)
            .depth_compare_op(convert::compare_op(depth.compare))
            .depth_bounds_test_enable(depth.bounds.is_some() || desc.dynamic.contains(DynamicStates::DEPTH_BOUNDS))
            .min_depth_bounds(min_bounds)
            .max_depth_bounds(max_bounds)
            .stencil_test_enable(desc.stencil.is_some())
            .front(convert::stencil_face(stencil.front))
            .back(convert::stencil_face(stencil.back));

        info.dynamic_states = convert::dynamic_states(desc.dynamic);

        info.color_attachment_formats = desc.color_formats.iter().map(|f| convert::format(*f)).collect();
        let depth_format = desc.depth_format.map(convert::format).unwrap_or(vk::Format::UNDEFINED);
        let stencil_format = desc.depth_format.filter(|f| f.has_stencil()).map(convert::format).unwrap_or(vk::Format::UNDEFINED);
        info.pipeline_rendering_info = info.pipeline_rendering_info
            .depth_attachment_format(depth_format)
            .stencil_attachment_format(stencil_format)
            .view_mask(desc.view_mask);

        Ok(info)
    }
}

impl Drop for BnanPipeline {
    fn drop(&mut self) {
        for shader_module in &self.shader_modules {
            unsafe {
                self.device.device.destroy_shader_module(*shader_module, None);
            }
        }

        unsafe {
            self.device.device.destroy_pipeline(self.pipeline, None);
        }
    }
}

impl BnanPipeline {

    pub fn new_compute_pipeline(device: &VulkanDevice, desc: &ComputePipelineDesc) -> Result<BnanPipeline> {
        let shader_module = Self::load_shader_module(device.inner.clone(), &desc.shader)?;
        let mappings = Self::create_binding_mappings(device, desc.bindings);
        let pipeline = Self::create_compute_pipeline(device.inner.clone(), shader_module, &desc.shader, &mappings);

        Self::finish(device.inner.clone(), vec![shader_module], pipeline, vk::PipelineBindPoint::COMPUTE)
    }

    pub fn new_graphics_pipeline(device: &VulkanDevice, task_shader: Option<&Shader>, mesh_shader: &Shader, fragment_shader: &Shader, desc: &GraphicsPipelineDesc) -> Result<BnanPipeline> {
        let mut pipeline_config_info = GraphicsPipelineConfigInfo::from_desc(desc)?;
        let mappings = Self::create_binding_mappings(device, desc.bindings);
        let mesh_shader_module = Self::load_shader_module(device.inner.clone(), mesh_shader)?;
        let fragment_shader_module = Self::load_shader_module(device.inner.clone(), fragment_shader)?;
        let mut shader_modules = vec![mesh_shader_module, fragment_shader_module];
        let mut stages = vec![(vk::ShaderStageFlags::MESH_EXT, mesh_shader_module, mesh_shader), (vk::ShaderStageFlags::FRAGMENT, fragment_shader_module, fragment_shader)];

        if let Some(task_shader) = task_shader {
            let task_shader_module = Self::load_shader_module(device.inner.clone(), task_shader)?;
            shader_modules.push(task_shader_module);
            stages.push((vk::ShaderStageFlags::TASK_EXT, task_shader_module, task_shader));
        }

        let pipeline = Self::create_graphics_pipeline(device.inner.clone(), &stages, &mappings, &mut pipeline_config_info);
        Self::finish(device.inner.clone(), shader_modules, pipeline, vk::PipelineBindPoint::GRAPHICS)
    }

    pub fn new_traditional_graphics_pipeline(device: &VulkanDevice, vertex_shader: &Shader, fragment_shader: &Shader, desc: &GraphicsPipelineDesc) -> Result<BnanPipeline> {
        let mut pipeline_config_info = GraphicsPipelineConfigInfo::from_desc(desc)?;
        let mappings = Self::create_binding_mappings(device, desc.bindings);
        let vertex_shader_module = Self::load_shader_module(device.inner.clone(), vertex_shader)?;
        let fragment_shader_module = Self::load_shader_module(device.inner.clone(), fragment_shader)?;
        let stages = [(vk::ShaderStageFlags::VERTEX, vertex_shader_module, vertex_shader), (vk::ShaderStageFlags::FRAGMENT, fragment_shader_module, fragment_shader)];
        let pipeline = Self::create_traditional_graphics_pipeline(device.inner.clone(), &stages, &mappings, &mut pipeline_config_info);

        Self::finish(device.inner.clone(), vec![vertex_shader_module, fragment_shader_module], pipeline, vk::PipelineBindPoint::GRAPHICS)
    }

    fn finish(device: Arc<BnanDevice>, shader_modules: Vec<vk::ShaderModule>, pipeline: Result<vk::Pipeline>, bind_point: vk::PipelineBindPoint) -> Result<BnanPipeline> {
        let mut out = BnanPipeline { device, shader_modules, pipeline: vk::Pipeline::null(), bind_point };
        out.pipeline = pipeline?;
        Ok(out)
    }

    fn load_shader_module(device: Arc<BnanDevice>, shader: &Shader) -> Result<vk::ShaderModule> {
        let ShaderFormat::SpirV = shader.format;
        let mut cursor = std::io::Cursor::new(shader.code);
        let shadercode = util::read_spv(&mut cursor)?;
        let info = vk::ShaderModuleCreateInfo::default().code(shadercode.as_slice());
        unsafe { Ok(device.device.create_shader_module(&info, None)?) }
    }

    fn create_binding_mappings(device: &VulkanDevice, bindings: &[ShaderBinding]) -> Vec<dh::DescriptorSetAndBindingMapping> {
        let heap = <Vulkan as Backend>::heap_info(device);
        let (rs, ss) = (heap.resource_stride as u32, heap.sampler_stride as u32);
        bindings.iter().map(|b| {
            let stride = if b.kind == BindingKind::Sampler { ss } else { rs };
            let (source, source_data) = match b.source {
                BindingSource::Heap { resource, sampler } => (
                    dh::DescriptorMappingSource::HEAP_WITH_CONSTANT_OFFSET,
                    dh::DescriptorMappingSourceData { constant_offset: dh::DescriptorMappingSourceConstantOffset {
                        heap_offset: resource * stride,
                        heap_array_stride: stride,
                        p_embedded_sampler: std::ptr::null(),
                        sampler_heap_offset: sampler.map_or(0, |s| s.0 * ss),
                        sampler_heap_array_stride: ss,
                    } },
                ),
                BindingSource::PushIndex { push_offset, sampler_push_offset } => (
                    dh::DescriptorMappingSource::HEAP_WITH_PUSH_INDEX,
                    dh::DescriptorMappingSourceData { push_index: dh::DescriptorMappingSourcePushIndex {
                        heap_offset: 0,
                        push_offset,
                        heap_index_stride: stride,
                        heap_array_stride: stride,
                        p_embedded_sampler: std::ptr::null(),
                        use_combined_image_sampler_index: vk::FALSE,
                        sampler_heap_offset: 0,
                        sampler_push_offset: sampler_push_offset.unwrap_or(0),
                        sampler_heap_index_stride: ss,
                        sampler_heap_array_stride: ss,
                    } },
                ),
            };
            dh::DescriptorSetAndBindingMapping {
                s_type: dh::structure_type::DESCRIPTOR_SET_AND_BINDING_MAPPING,
                p_next: std::ptr::null(),
                descriptor_set: b.set,
                first_binding: b.binding,
                binding_count: 1,
                resource_mask: Self::resource_mask(b.kind),
                source,
                source_data,
            }
        }).collect()
    }

    fn resource_mask(kind: BindingKind) -> dh::SpirvResourceTypeFlags {
        use dh::SpirvResourceTypeFlags as F;
        F(match kind {
            BindingKind::SampledImage => F::SAMPLED_IMAGE.0,
            BindingKind::StorageImage => F::READ_ONLY_IMAGE.0 | F::READ_WRITE_IMAGE.0,
            BindingKind::CombinedImageSampler => F::COMBINED_SAMPLED_IMAGE.0,
            BindingKind::Sampler => F::SAMPLER.0,
            BindingKind::UniformBuffer => F::UNIFORM_BUFFER.0,
            BindingKind::StorageBuffer => F::READ_ONLY_STORAGE_BUFFER.0 | F::READ_WRITE_STORAGE_BUFFER.0,
        })
    }

    fn create_stages<'s>(stages: &[(vk::ShaderStageFlags, vk::ShaderModule, &Shader)], mapping_info: &'s dh::ShaderDescriptorSetAndBindingMappingInfo, entries: &'s mut Vec<CString>) -> Result<Vec<vk::PipelineShaderStageCreateInfo<'s>>> {
        *entries = stages.iter().map(|(_, _, shader)| CString::new(shader.entry)).collect::<std::result::Result<_, _>>()?;
        Ok(stages.iter().zip(entries.iter()).map(|((stage, module, _), entry)| {
            let mut info = vk::PipelineShaderStageCreateInfo::default()
                .name(entry.as_c_str())
                .stage(*stage)
                .module(*module);
            info.p_next = (mapping_info as *const dh::ShaderDescriptorSetAndBindingMappingInfo).cast();
            info
        }).collect())
    }

    fn mapping_info(mappings: &[dh::DescriptorSetAndBindingMapping]) -> dh::ShaderDescriptorSetAndBindingMappingInfo {
        dh::ShaderDescriptorSetAndBindingMappingInfo {
            s_type: dh::structure_type::SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO,
            p_next: std::ptr::null(),
            mapping_count: mappings.len() as u32,
            p_mappings: mappings.as_ptr(),
        }
    }

    fn create_compute_pipeline(device: Arc<BnanDevice>, shader_module: vk::ShaderModule, shader: &Shader, mappings: &[dh::DescriptorSetAndBindingMapping]) -> Result<vk::Pipeline> {
        let mapping_info = Self::mapping_info(mappings);
        let mut entries = Vec::new();
        let shader_stage = Self::create_stages(&[(vk::ShaderStageFlags::COMPUTE, shader_module, shader)], &mapping_info, &mut entries)?[0];
        let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(dh::PIPELINE_CREATE_2_DESCRIPTOR_HEAP);

        let pipeline = vk::ComputePipelineCreateInfo::default()
            .stage(shader_stage)
            .push_next(&mut flags2);

        unsafe { Ok(device.device.create_compute_pipelines(vk::PipelineCache::null(), &[pipeline], None).map_err(|(_, e)| e)?[0]) }
    }

    fn create_graphics_pipeline(device: Arc<BnanDevice>, stages: &[(vk::ShaderStageFlags, vk::ShaderModule, &Shader)], mappings: &[dh::DescriptorSetAndBindingMapping], info: &mut GraphicsPipelineConfigInfo) -> Result<vk::Pipeline> {
        let mapping_info = Self::mapping_info(mappings);
        let mut entries = Vec::new();
        let stages = Self::create_stages(stages, &mapping_info, &mut entries)?;

        // Mesh pipelines take no vertex input or input assembly state.
        let multisample_info = info.multisample_info.sample_mask(&info.sample_mask);
        let color_blend_info = info.color_blend_info.attachments(&info.color_blend_attachments);
        let dynamic_state_info = info.dynamic_state_info.dynamic_states(&info.dynamic_states);
        let mut pipeline_rendering_info = info.pipeline_rendering_info.color_attachment_formats(&info.color_attachment_formats);
        let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(dh::PIPELINE_CREATE_2_DESCRIPTOR_HEAP);

        let pipeline = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .viewport_state(&info.viewport_info)
            .rasterization_state(&info.rasterization_info)
            .multisample_state(&multisample_info)
            .color_blend_state(&color_blend_info)
            .depth_stencil_state(&info.depth_stencil_info)
            .dynamic_state(&dynamic_state_info)

            .base_pipeline_index(-1)
            .base_pipeline_handle(vk::Pipeline::null())
            .push_next(&mut pipeline_rendering_info)
            .push_next(&mut flags2);

        unsafe {
            Ok(device.device.create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline], None).map_err(|(_, e)| e)?[0])
        }
    }

    fn create_traditional_graphics_pipeline(device: Arc<BnanDevice>, stages: &[(vk::ShaderStageFlags, vk::ShaderModule, &Shader)], mappings: &[dh::DescriptorSetAndBindingMapping], info: &mut GraphicsPipelineConfigInfo) -> Result<vk::Pipeline> {
        let mapping_info = Self::mapping_info(mappings);
        let mut entries = Vec::new();
        let stages = Self::create_stages(stages, &mapping_info, &mut entries)?;

        let vertex_info = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_attribute_descriptions(&info.attribute_descriptions)
            .vertex_binding_descriptions(&info.binding_descriptions);

        let multisample_info = info.multisample_info.sample_mask(&info.sample_mask);
        let color_blend_info = info.color_blend_info.attachments(&info.color_blend_attachments);
        let dynamic_state_info = info.dynamic_state_info.dynamic_states(&info.dynamic_states);
        let mut pipeline_rendering_info = info.pipeline_rendering_info.color_attachment_formats(&info.color_attachment_formats);
        let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(dh::PIPELINE_CREATE_2_DESCRIPTOR_HEAP);

        let pipeline = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_info)
            .viewport_state(&info.viewport_info)
            .input_assembly_state(&info.input_assembly_info)
            .rasterization_state(&info.rasterization_info)
            .multisample_state(&multisample_info)
            .color_blend_state(&color_blend_info)
            .depth_stencil_state(&info.depth_stencil_info)
            .dynamic_state(&dynamic_state_info)

            .base_pipeline_index(-1)
            .base_pipeline_handle(vk::Pipeline::null())
            .push_next(&mut pipeline_rendering_info)
            .push_next(&mut flags2);

        unsafe {
            Ok(device.device.create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline], None).map_err(|(_, e)| e)?[0])
        }
    }
}
