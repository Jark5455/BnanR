//! api ↔ Vulkan enum and flag translation.

use ash::vk;

use crate::gpuapi::api::*;

macro_rules! flag_table {
    ($name:ident, $from:ty, $to:ty, $empty:expr, [$(($a:expr, $b:expr)),* $(,)?]) => {
        pub(crate) fn $name(flags: $from) -> $to {
            let mut out = $empty;
            $(if flags.contains($a) { out |= $b; })*
            out
        }
    };
}

flag_table!(buffer_usage, BufferUsage, vk::BufferUsageFlags, vk::BufferUsageFlags::empty(), [
    (BufferUsage::TRANSFER_SRC, vk::BufferUsageFlags::TRANSFER_SRC),
    (BufferUsage::TRANSFER_DST, vk::BufferUsageFlags::TRANSFER_DST),
    (BufferUsage::UNIFORM, vk::BufferUsageFlags::UNIFORM_BUFFER),
    (BufferUsage::STORAGE, vk::BufferUsageFlags::STORAGE_BUFFER),
    (BufferUsage::INDEX, vk::BufferUsageFlags::INDEX_BUFFER),
    (BufferUsage::VERTEX, vk::BufferUsageFlags::VERTEX_BUFFER),
    (BufferUsage::INDIRECT, vk::BufferUsageFlags::INDIRECT_BUFFER),
    (BufferUsage::DEVICE_ADDRESS, vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS),
]);

flag_table!(image_usage, ImageUsage, vk::ImageUsageFlags, vk::ImageUsageFlags::empty(), [
    (ImageUsage::TRANSFER_SRC, vk::ImageUsageFlags::TRANSFER_SRC),
    (ImageUsage::TRANSFER_DST, vk::ImageUsageFlags::TRANSFER_DST),
    (ImageUsage::SAMPLED, vk::ImageUsageFlags::SAMPLED),
    (ImageUsage::STORAGE, vk::ImageUsageFlags::STORAGE),
    (ImageUsage::COLOR_ATTACHMENT, vk::ImageUsageFlags::COLOR_ATTACHMENT),
    (ImageUsage::DEPTH_STENCIL_ATTACHMENT, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT),
]);

flag_table!(stages, Stages, vk::PipelineStageFlags2, vk::PipelineStageFlags2::NONE, [
    (Stages::DRAW_INDIRECT, vk::PipelineStageFlags2::DRAW_INDIRECT),
    (Stages::INDEX_INPUT, vk::PipelineStageFlags2::INDEX_INPUT),
    (Stages::VERTEX_INPUT, vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT),
    (Stages::VERTEX_SHADER, vk::PipelineStageFlags2::VERTEX_SHADER),
    (Stages::TASK_SHADER, vk::PipelineStageFlags2::TASK_SHADER_EXT),
    (Stages::MESH_SHADER, vk::PipelineStageFlags2::MESH_SHADER_EXT),
    (Stages::FRAGMENT_SHADER, vk::PipelineStageFlags2::FRAGMENT_SHADER),
    (Stages::EARLY_FRAGMENT_TESTS, vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS),
    (Stages::LATE_FRAGMENT_TESTS, vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS),
    (Stages::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT),
    (Stages::COMPUTE_SHADER, vk::PipelineStageFlags2::COMPUTE_SHADER),
    (Stages::COPY, vk::PipelineStageFlags2::COPY),
    (Stages::CLEAR, vk::PipelineStageFlags2::CLEAR),
    (Stages::BLIT, vk::PipelineStageFlags2::BLIT),
    (Stages::RESOLVE, vk::PipelineStageFlags2::RESOLVE),
    (Stages::HOST, vk::PipelineStageFlags2::HOST),
]);

flag_table!(access, AccessFlags, vk::AccessFlags2, vk::AccessFlags2::NONE, [
    (AccessFlags::INDIRECT_COMMAND_READ, vk::AccessFlags2::INDIRECT_COMMAND_READ),
    (AccessFlags::INDEX_READ, vk::AccessFlags2::INDEX_READ),
    (AccessFlags::VERTEX_ATTRIBUTE_READ, vk::AccessFlags2::VERTEX_ATTRIBUTE_READ),
    (AccessFlags::UNIFORM_READ, vk::AccessFlags2::UNIFORM_READ),
    (AccessFlags::SHADER_SAMPLED_READ, vk::AccessFlags2::SHADER_SAMPLED_READ),
    (AccessFlags::SHADER_STORAGE_READ, vk::AccessFlags2::SHADER_STORAGE_READ),
    (AccessFlags::SHADER_STORAGE_WRITE, vk::AccessFlags2::SHADER_STORAGE_WRITE),
    (AccessFlags::COLOR_ATTACHMENT_READ, vk::AccessFlags2::COLOR_ATTACHMENT_READ),
    (AccessFlags::COLOR_ATTACHMENT_WRITE, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
    (AccessFlags::DEPTH_STENCIL_READ, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ),
    (AccessFlags::DEPTH_STENCIL_WRITE, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE),
    (AccessFlags::TRANSFER_READ, vk::AccessFlags2::TRANSFER_READ),
    (AccessFlags::TRANSFER_WRITE, vk::AccessFlags2::TRANSFER_WRITE),
    (AccessFlags::HOST_READ, vk::AccessFlags2::HOST_READ),
    (AccessFlags::HOST_WRITE, vk::AccessFlags2::HOST_WRITE),
]);

pub(crate) fn format(format: Format) -> vk::Format {
    match format {
        Format::Undefined => vk::Format::UNDEFINED,
        Format::R8Unorm => vk::Format::R8_UNORM,
        Format::R8G8B8A8Unorm => vk::Format::R8G8B8A8_UNORM,
        Format::R8G8B8A8Srgb => vk::Format::R8G8B8A8_SRGB,
        Format::B8G8R8A8Unorm => vk::Format::B8G8R8A8_UNORM,
        Format::B8G8R8A8Srgb => vk::Format::B8G8R8A8_SRGB,
        Format::R16Sfloat => vk::Format::R16_SFLOAT,
        Format::R16G16Sfloat => vk::Format::R16G16_SFLOAT,
        Format::R16G16B16A16Sfloat => vk::Format::R16G16B16A16_SFLOAT,
        Format::R32Uint => vk::Format::R32_UINT,
        Format::R32Sfloat => vk::Format::R32_SFLOAT,
        Format::R32G32Uint => vk::Format::R32G32_UINT,
        Format::R32G32Sfloat => vk::Format::R32G32_SFLOAT,
        Format::R32G32B32Uint => vk::Format::R32G32B32_UINT,
        Format::R32G32B32Sfloat => vk::Format::R32G32B32_SFLOAT,
        Format::R32G32B32A32Uint => vk::Format::R32G32B32A32_UINT,
        Format::R32G32B32A32Sfloat => vk::Format::R32G32B32A32_SFLOAT,
        Format::Bc5Unorm => vk::Format::BC5_UNORM_BLOCK,
        Format::Bc7Unorm => vk::Format::BC7_UNORM_BLOCK,
        Format::Bc7Srgb => vk::Format::BC7_SRGB_BLOCK,
        Format::D16Unorm => vk::Format::D16_UNORM,
        Format::D32Sfloat => vk::Format::D32_SFLOAT,
        Format::D24UnormS8Uint => vk::Format::D24_UNORM_S8_UINT,
        Format::D32SfloatS8Uint => vk::Format::D32_SFLOAT_S8_UINT,
    }
}

/// `None` for Vulkan formats the api does not expose.
pub fn format_from_vk(format: vk::Format) -> Option<Format> {
    Some(match format {
        vk::Format::UNDEFINED => Format::Undefined,
        vk::Format::R8_UNORM => Format::R8Unorm,
        vk::Format::R8G8B8A8_UNORM => Format::R8G8B8A8Unorm,
        vk::Format::R8G8B8A8_SRGB => Format::R8G8B8A8Srgb,
        vk::Format::B8G8R8A8_UNORM => Format::B8G8R8A8Unorm,
        vk::Format::B8G8R8A8_SRGB => Format::B8G8R8A8Srgb,
        vk::Format::R16_SFLOAT => Format::R16Sfloat,
        vk::Format::R16G16_SFLOAT => Format::R16G16Sfloat,
        vk::Format::R16G16B16A16_SFLOAT => Format::R16G16B16A16Sfloat,
        vk::Format::R32_UINT => Format::R32Uint,
        vk::Format::R32_SFLOAT => Format::R32Sfloat,
        vk::Format::R32G32_UINT => Format::R32G32Uint,
        vk::Format::R32G32_SFLOAT => Format::R32G32Sfloat,
        vk::Format::R32G32B32_UINT => Format::R32G32B32Uint,
        vk::Format::R32G32B32_SFLOAT => Format::R32G32B32Sfloat,
        vk::Format::R32G32B32A32_UINT => Format::R32G32B32A32Uint,
        vk::Format::R32G32B32A32_SFLOAT => Format::R32G32B32A32Sfloat,
        vk::Format::BC5_UNORM_BLOCK => Format::Bc5Unorm,
        vk::Format::BC7_UNORM_BLOCK => Format::Bc7Unorm,
        vk::Format::BC7_SRGB_BLOCK => Format::Bc7Srgb,
        vk::Format::D16_UNORM => Format::D16Unorm,
        vk::Format::D32_SFLOAT => Format::D32Sfloat,
        vk::Format::D24_UNORM_S8_UINT => Format::D24UnormS8Uint,
        vk::Format::D32_SFLOAT_S8_UINT => Format::D32SfloatS8Uint,
        _ => return None,
    })
}

/// vk → api translations for code still built on Vulkan types. Unknown bits are an error.
macro_rules! reverse_flag_table {
    ($name:ident, $from:ty, $to:ty, [$(($a:expr, $b:expr)),* $(,)?]) => {
        pub fn $name(flags: $from) -> anyhow::Result<$to> {
            let mut out = <$to>::empty();
            let mut known = <$from>::empty();
            $(if flags.contains($a) { out |= $b; } known |= $a;)*
            if !(flags & !known).is_empty() {
                anyhow::bail!("{:?} has no api equivalent", flags & !known);
            }
            Ok(out)
        }
    };
}

reverse_flag_table!(image_usage_from_vk, vk::ImageUsageFlags, ImageUsage, [
    (vk::ImageUsageFlags::TRANSFER_SRC, ImageUsage::TRANSFER_SRC),
    (vk::ImageUsageFlags::TRANSFER_DST, ImageUsage::TRANSFER_DST),
    (vk::ImageUsageFlags::SAMPLED, ImageUsage::SAMPLED),
    (vk::ImageUsageFlags::STORAGE, ImageUsage::STORAGE),
    (vk::ImageUsageFlags::COLOR_ATTACHMENT, ImageUsage::COLOR_ATTACHMENT),
    (vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, ImageUsage::DEPTH_STENCIL_ATTACHMENT),
]);

reverse_flag_table!(buffer_usage_from_vk, vk::BufferUsageFlags, BufferUsage, [
    (vk::BufferUsageFlags::TRANSFER_SRC, BufferUsage::TRANSFER_SRC),
    (vk::BufferUsageFlags::TRANSFER_DST, BufferUsage::TRANSFER_DST),
    (vk::BufferUsageFlags::UNIFORM_BUFFER, BufferUsage::UNIFORM),
    (vk::BufferUsageFlags::STORAGE_BUFFER, BufferUsage::STORAGE),
    (vk::BufferUsageFlags::INDEX_BUFFER, BufferUsage::INDEX),
    (vk::BufferUsageFlags::VERTEX_BUFFER, BufferUsage::VERTEX),
    (vk::BufferUsageFlags::INDIRECT_BUFFER, BufferUsage::INDIRECT),
    (vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS, BufferUsage::DEVICE_ADDRESS),
]);

pub fn samples_from_vk(flags: vk::SampleCountFlags) -> anyhow::Result<SampleCount> {
    [SampleCount::X1, SampleCount::X2, SampleCount::X4, SampleCount::X8, SampleCount::X16, SampleCount::X32, SampleCount::X64]
        .into_iter()
        .find(|s| samples(*s) == flags)
        .ok_or_else(|| anyhow::anyhow!("{flags:?} is not a single sample count"))
}

pub(crate) fn aspect(format: Format) -> vk::ImageAspectFlags {
    match (format.is_depth(), format.has_stencil()) {
        (true, true) => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        (true, false) => vk::ImageAspectFlags::DEPTH,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

pub(crate) fn layout(layout: ImageLayout) -> vk::ImageLayout {
    match layout {
        ImageLayout::Undefined => vk::ImageLayout::UNDEFINED,
        ImageLayout::General => vk::ImageLayout::GENERAL,
        ImageLayout::ColorAttachment => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        ImageLayout::DepthStencilAttachment => vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        ImageLayout::DepthStencilReadOnly => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        ImageLayout::ShaderReadOnly => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        ImageLayout::TransferSrc => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        ImageLayout::TransferDst => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        ImageLayout::Present => vk::ImageLayout::PRESENT_SRC_KHR,
    }
}

pub(crate) fn samples(samples: SampleCount) -> vk::SampleCountFlags {
    vk::SampleCountFlags::from_raw(samples as u32)
}

pub(crate) fn max_samples(flags: vk::SampleCountFlags) -> SampleCount {
    [SampleCount::X64, SampleCount::X32, SampleCount::X16, SampleCount::X8, SampleCount::X4, SampleCount::X2]
        .into_iter()
        .find(|s| flags.contains(samples(*s)))
        .unwrap_or(SampleCount::X1)
}

pub(crate) fn subresource_range(format: Format, range: SubresourceRange) -> vk::ImageSubresourceRange {
    let remaining = |count: u32, all: u32| if count == SubresourceRange::REMAINING { all } else { count };
    vk::ImageSubresourceRange {
        aspect_mask: aspect(format),
        base_mip_level: range.base_mip,
        level_count: remaining(range.mip_count, vk::REMAINING_MIP_LEVELS),
        base_array_layer: range.base_layer,
        layer_count: remaining(range.layer_count, vk::REMAINING_ARRAY_LAYERS),
    }
}

pub(crate) fn filter(filter: Filter) -> vk::Filter {
    match filter {
        Filter::Nearest => vk::Filter::NEAREST,
        Filter::Linear => vk::Filter::LINEAR,
    }
}

pub(crate) fn mipmap_mode(mode: MipmapMode) -> vk::SamplerMipmapMode {
    match mode {
        MipmapMode::Nearest => vk::SamplerMipmapMode::NEAREST,
        MipmapMode::Linear => vk::SamplerMipmapMode::LINEAR,
    }
}

pub(crate) fn address_mode(mode: AddressMode) -> vk::SamplerAddressMode {
    match mode {
        AddressMode::Repeat => vk::SamplerAddressMode::REPEAT,
        AddressMode::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
        AddressMode::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    }
}

pub(crate) fn compare_op(op: CompareOp) -> vk::CompareOp {
    match op {
        CompareOp::Never => vk::CompareOp::NEVER,
        CompareOp::Less => vk::CompareOp::LESS,
        CompareOp::Equal => vk::CompareOp::EQUAL,
        CompareOp::LessOrEqual => vk::CompareOp::LESS_OR_EQUAL,
        CompareOp::Greater => vk::CompareOp::GREATER,
        CompareOp::NotEqual => vk::CompareOp::NOT_EQUAL,
        CompareOp::GreaterOrEqual => vk::CompareOp::GREATER_OR_EQUAL,
        CompareOp::Always => vk::CompareOp::ALWAYS,
    }
}

pub(crate) fn sampler_info(desc: &SamplerDesc) -> vk::SamplerCreateInfo<'static> {
    vk::SamplerCreateInfo::default()
        .mag_filter(filter(desc.mag_filter))
        .min_filter(filter(desc.min_filter))
        .mipmap_mode(mipmap_mode(desc.mipmap_mode))
        .address_mode_u(address_mode(desc.address_mode[0]))
        .address_mode_v(address_mode(desc.address_mode[1]))
        .address_mode_w(address_mode(desc.address_mode[2]))
        .min_lod(desc.min_lod)
        .max_lod(desc.max_lod)
        .anisotropy_enable(desc.max_anisotropy.is_some())
        .max_anisotropy(desc.max_anisotropy.unwrap_or(1.0))
        .compare_enable(desc.compare.is_some())
        .compare_op(desc.compare.map(compare_op).unwrap_or(vk::CompareOp::ALWAYS))
}

pub(crate) fn load_op(op: LoadOp) -> vk::AttachmentLoadOp {
    match op {
        LoadOp::Load => vk::AttachmentLoadOp::LOAD,
        LoadOp::Clear => vk::AttachmentLoadOp::CLEAR,
        LoadOp::DontCare => vk::AttachmentLoadOp::DONT_CARE,
    }
}

pub(crate) fn store_op(op: StoreOp) -> vk::AttachmentStoreOp {
    match op {
        StoreOp::Store => vk::AttachmentStoreOp::STORE,
        StoreOp::DontCare => vk::AttachmentStoreOp::DONT_CARE,
    }
}

pub(crate) fn resolve_mode(mode: ResolveMode) -> vk::ResolveModeFlags {
    match mode {
        ResolveMode::SampleZero => vk::ResolveModeFlags::SAMPLE_ZERO,
        ResolveMode::Average => vk::ResolveModeFlags::AVERAGE,
        ResolveMode::Min => vk::ResolveModeFlags::MIN,
        ResolveMode::Max => vk::ResolveModeFlags::MAX,
    }
}

pub(crate) fn clear_color(color: ClearColor) -> vk::ClearColorValue {
    match color {
        ClearColor::Float(float32) => vk::ClearColorValue { float32 },
        ClearColor::Uint(uint32) => vk::ClearColorValue { uint32 },
    }
}

pub(crate) fn cull_mode(mode: CullMode) -> vk::CullModeFlags {
    match mode {
        CullMode::None => vk::CullModeFlags::NONE,
        CullMode::Front => vk::CullModeFlags::FRONT,
        CullMode::Back => vk::CullModeFlags::BACK,
    }
}

pub(crate) fn front_face(face: FrontFace) -> vk::FrontFace {
    match face {
        FrontFace::Clockwise => vk::FrontFace::CLOCKWISE,
        FrontFace::CounterClockwise => vk::FrontFace::COUNTER_CLOCKWISE,
    }
}

pub(crate) fn topology(topology: Topology) -> vk::PrimitiveTopology {
    match topology {
        Topology::TriangleList => vk::PrimitiveTopology::TRIANGLE_LIST,
        Topology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
        Topology::LineList => vk::PrimitiveTopology::LINE_LIST,
        Topology::PointList => vk::PrimitiveTopology::POINT_LIST,
    }
}

pub(crate) fn polygon_mode(mode: PolygonMode) -> vk::PolygonMode {
    match mode {
        PolygonMode::Fill => vk::PolygonMode::FILL,
        PolygonMode::Line => vk::PolygonMode::LINE,
        PolygonMode::Point => vk::PolygonMode::POINT,
    }
}

pub(crate) fn input_rate(rate: VertexInputRate) -> vk::VertexInputRate {
    match rate {
        VertexInputRate::Vertex => vk::VertexInputRate::VERTEX,
        VertexInputRate::Instance => vk::VertexInputRate::INSTANCE,
    }
}

pub(crate) fn stencil_op(op: StencilOp) -> vk::StencilOp {
    match op {
        StencilOp::Keep => vk::StencilOp::KEEP,
        StencilOp::Zero => vk::StencilOp::ZERO,
        StencilOp::Replace => vk::StencilOp::REPLACE,
        StencilOp::IncrementClamp => vk::StencilOp::INCREMENT_AND_CLAMP,
        StencilOp::DecrementClamp => vk::StencilOp::DECREMENT_AND_CLAMP,
        StencilOp::Invert => vk::StencilOp::INVERT,
        StencilOp::IncrementWrap => vk::StencilOp::INCREMENT_AND_WRAP,
        StencilOp::DecrementWrap => vk::StencilOp::DECREMENT_AND_WRAP,
    }
}

pub(crate) fn stencil_face(face: StencilFace) -> vk::StencilOpState {
    vk::StencilOpState {
        fail_op: stencil_op(face.fail),
        pass_op: stencil_op(face.pass),
        depth_fail_op: stencil_op(face.depth_fail),
        compare_op: compare_op(face.compare),
        compare_mask: face.compare_mask,
        write_mask: face.write_mask,
        reference: face.reference,
    }
}

pub(crate) fn stencil_faces(faces: StencilFaces) -> vk::StencilFaceFlags {
    match faces {
        StencilFaces::Front => vk::StencilFaceFlags::FRONT,
        StencilFaces::Back => vk::StencilFaceFlags::BACK,
        StencilFaces::Both => vk::StencilFaceFlags::FRONT_AND_BACK,
    }
}

pub(crate) fn blend_factor(factor: BlendFactor) -> vk::BlendFactor {
    match factor {
        BlendFactor::Zero => vk::BlendFactor::ZERO,
        BlendFactor::One => vk::BlendFactor::ONE,
        BlendFactor::SrcColor => vk::BlendFactor::SRC_COLOR,
        BlendFactor::OneMinusSrcColor => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        BlendFactor::DstColor => vk::BlendFactor::DST_COLOR,
        BlendFactor::OneMinusDstColor => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        BlendFactor::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        BlendFactor::DstAlpha => vk::BlendFactor::DST_ALPHA,
        BlendFactor::OneMinusDstAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        BlendFactor::ConstantColor => vk::BlendFactor::CONSTANT_COLOR,
        BlendFactor::OneMinusConstantColor => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        BlendFactor::ConstantAlpha => vk::BlendFactor::CONSTANT_ALPHA,
        BlendFactor::OneMinusConstantAlpha => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        BlendFactor::SrcAlphaSaturate => vk::BlendFactor::SRC_ALPHA_SATURATE,
        BlendFactor::Src1Color => vk::BlendFactor::SRC1_COLOR,
        BlendFactor::OneMinusSrc1Color => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        BlendFactor::Src1Alpha => vk::BlendFactor::SRC1_ALPHA,
        BlendFactor::OneMinusSrc1Alpha => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
    }
}

pub(crate) fn blend_op(op: BlendOp) -> vk::BlendOp {
    match op {
        BlendOp::Add => vk::BlendOp::ADD,
        BlendOp::Subtract => vk::BlendOp::SUBTRACT,
        BlendOp::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOp::Min => vk::BlendOp::MIN,
        BlendOp::Max => vk::BlendOp::MAX,
    }
}

pub(crate) fn color_target_blend(target: ColorTargetBlend) -> vk::PipelineColorBlendAttachmentState {
    let mut mask = vk::ColorComponentFlags::empty();
    for (ours, theirs) in [(ColorWriteMask::R, vk::ColorComponentFlags::R), (ColorWriteMask::G, vk::ColorComponentFlags::G), (ColorWriteMask::B, vk::ColorComponentFlags::B), (ColorWriteMask::A, vk::ColorComponentFlags::A)] {
        if target.write_mask.contains(ours) {
            mask |= theirs;
        }
    }
    let state = vk::PipelineColorBlendAttachmentState::default().color_write_mask(mask);
    match target.blend {
        None => state,
        Some(b) => state
            .blend_enable(true)
            .src_color_blend_factor(blend_factor(b.color.src))
            .dst_color_blend_factor(blend_factor(b.color.dst))
            .color_blend_op(blend_op(b.color.op))
            .src_alpha_blend_factor(blend_factor(b.alpha.src))
            .dst_alpha_blend_factor(blend_factor(b.alpha.dst))
            .alpha_blend_op(blend_op(b.alpha.op)),
    }
}

pub(crate) fn logic_op(op: LogicOp) -> vk::LogicOp {
    match op {
        LogicOp::Clear => vk::LogicOp::CLEAR,
        LogicOp::And => vk::LogicOp::AND,
        LogicOp::AndReverse => vk::LogicOp::AND_REVERSE,
        LogicOp::Copy => vk::LogicOp::COPY,
        LogicOp::AndInverted => vk::LogicOp::AND_INVERTED,
        LogicOp::NoOp => vk::LogicOp::NO_OP,
        LogicOp::Xor => vk::LogicOp::XOR,
        LogicOp::Or => vk::LogicOp::OR,
        LogicOp::Nor => vk::LogicOp::NOR,
        LogicOp::Equivalent => vk::LogicOp::EQUIVALENT,
        LogicOp::Invert => vk::LogicOp::INVERT,
        LogicOp::OrReverse => vk::LogicOp::OR_REVERSE,
        LogicOp::CopyInverted => vk::LogicOp::COPY_INVERTED,
        LogicOp::OrInverted => vk::LogicOp::OR_INVERTED,
        LogicOp::Nand => vk::LogicOp::NAND,
        LogicOp::Set => vk::LogicOp::SET,
    }
}

pub(crate) fn dynamic_states(states: DynamicStates) -> Vec<vk::DynamicState> {
    let table = [
        (DynamicStates::LINE_WIDTH, vk::DynamicState::LINE_WIDTH),
        (DynamicStates::DEPTH_BIAS, vk::DynamicState::DEPTH_BIAS),
        (DynamicStates::BLEND_CONSTANTS, vk::DynamicState::BLEND_CONSTANTS),
        (DynamicStates::DEPTH_BOUNDS, vk::DynamicState::DEPTH_BOUNDS),
        (DynamicStates::STENCIL_COMPARE_MASK, vk::DynamicState::STENCIL_COMPARE_MASK),
        (DynamicStates::STENCIL_WRITE_MASK, vk::DynamicState::STENCIL_WRITE_MASK),
        (DynamicStates::STENCIL_REFERENCE, vk::DynamicState::STENCIL_REFERENCE),
        (DynamicStates::CULL_MODE, vk::DynamicState::CULL_MODE),
        (DynamicStates::FRONT_FACE, vk::DynamicState::FRONT_FACE),
        (DynamicStates::DEPTH_TEST, vk::DynamicState::DEPTH_TEST_ENABLE),
        (DynamicStates::DEPTH_WRITE, vk::DynamicState::DEPTH_WRITE_ENABLE),
        (DynamicStates::DEPTH_COMPARE, vk::DynamicState::DEPTH_COMPARE_OP),
        (DynamicStates::STENCIL_TEST, vk::DynamicState::STENCIL_TEST_ENABLE),
        (DynamicStates::STENCIL_OP, vk::DynamicState::STENCIL_OP),
    ];
    let mut out = vec![vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    out.extend(table.iter().filter(|(ours, _)| states.contains(*ours)).map(|(_, theirs)| *theirs));
    out
}

pub(crate) fn index_type(ty: IndexType) -> vk::IndexType {
    match ty {
        IndexType::U16 => vk::IndexType::UINT16,
        IndexType::U32 => vk::IndexType::UINT32,
    }
}

pub(crate) fn offset3d(o: Offset3D) -> vk::Offset3D {
    vk::Offset3D { x: o.x, y: o.y, z: o.z }
}

pub(crate) fn extent3d(e: Extent3D) -> vk::Extent3D {
    vk::Extent3D { width: e.width, height: e.height, depth: e.depth }
}

pub(crate) fn rect2d(r: Rect2D) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D { x: r.offset.x, y: r.offset.y },
        extent: vk::Extent2D { width: r.extent.width, height: r.extent.height },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_flag_bit_maps() {
        for bit in Stages::all().iter() { assert_ne!(stages(bit), vk::PipelineStageFlags2::NONE, "{bit:?}"); }
        for bit in AccessFlags::all().iter() { assert_ne!(access(bit), vk::AccessFlags2::NONE, "{bit:?}"); }
        for bit in BufferUsage::all().iter() { assert!(!buffer_usage(bit).is_empty(), "{bit:?}"); }
        for bit in ImageUsage::all().iter() { assert!(!image_usage(bit).is_empty(), "{bit:?}"); }
        for bit in DynamicStates::all().iter() { assert_eq!(dynamic_states(bit).len(), 3, "{bit:?}"); }
    }

    #[test]
    fn formats_round_trip() {
        let all = [
            Format::Undefined, Format::R8Unorm, Format::R8G8B8A8Unorm, Format::R8G8B8A8Srgb, Format::B8G8R8A8Unorm,
            Format::B8G8R8A8Srgb, Format::R16Sfloat, Format::R16G16Sfloat, Format::R16G16B16A16Sfloat, Format::R32Uint,
            Format::R32Sfloat, Format::R32G32Uint, Format::R32G32Sfloat, Format::R32G32B32Uint, Format::R32G32B32Sfloat,
            Format::R32G32B32A32Uint, Format::R32G32B32A32Sfloat, Format::D16Unorm, Format::D32Sfloat,
            Format::D24UnormS8Uint, Format::D32SfloatS8Uint,
        ];
        for f in all {
            assert_eq!(format_from_vk(format(f)), Some(f));
        }
    }
}
