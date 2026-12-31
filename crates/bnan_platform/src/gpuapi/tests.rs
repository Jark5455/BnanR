//! End-to-end checks of the api against a real GPU. Run with `cargo test -p bnan_platform -- --ignored`.

use std::sync::Arc;

use crate::gpuapi::api::*;
use crate::gpuapi::backend::vulkan::device::BnanDevice;
use crate::gpuapi::backend::vulkan::VulkanDevice;
use crate::gpuapi::{Device, GPU_TEST_LOCK};

const TIMEOUT_NS: u64 = 5_000_000_000;

fn device() -> Device {
    let kinds = [QueueKind::Graphics, QueueKind::Compute, QueueKind::Transfer, QueueKind::Transfer];
    Device::from_raw(VulkanDevice::new(Arc::new(BnanDevice::new(&kinds).unwrap())).unwrap()).unwrap()
}

fn compile(source: &str, kind: shaderc::ShaderKind) -> Vec<u8> {
    let compiler = shaderc::Compiler::new().unwrap();
    let mut options = shaderc::CompileOptions::new().unwrap();
    options.set_target_env(shaderc::TargetEnv::Vulkan, shaderc::EnvVersion::Vulkan1_3 as u32);
    let artifact = compiler.compile_into_spirv(source, kind, "test", "main", Some(&options)).unwrap();
    artifact.as_binary_u8().to_vec()
}

fn readback(device: &Device, size: u64) -> BufferHandle {
    device.create_buffer(&BufferDesc {
        size,
        usage: BufferUsage::STORAGE | BufferUsage::TRANSFER_DST,
        memory: MemoryLocation::GpuToCpu,
        sharing: Sharing::Exclusive, pool: None,
        name: "readback",
    }).unwrap()
}

/// Submits one list on `queue` and blocks until it finishes.
fn run(device: &Device, queue: Queue, record: impl FnOnce(&mut crate::gpuapi::CommandList)) {
    let timeline = device.create_timeline(0).unwrap();
    let mut allocator = device.create_command_allocator(queue).unwrap();
    let mut cl = device.begin_command_list(&mut allocator).unwrap();
    record(&mut cl);
    let signal = [TimelinePoint { timeline, value: 1, stages: Stages::COMPUTE_SHADER | Stages::COPY | Stages::COLOR_ATTACHMENT_OUTPUT }];
    device.submit(queue, vec![cl], &SubmitDesc { signals: &signal, ..Default::default() }).unwrap();
    assert!(device.wait_timeline(timeline, 1, TIMEOUT_NS).unwrap(), "GPU timed out");
    device.destroy_timeline(timeline);
    device.destroy_command_allocator(allocator);
}

fn read_u32s(device: &Device, buffer: BufferHandle, count: usize) -> Vec<u32> {
    let mut bytes = vec![0u8; count * 4];
    device.read_buffer(buffer, 0, &mut bytes).unwrap();
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

const HOST_READ: Access = Access::new(Stages::HOST, AccessFlags::HOST_READ);

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn compute_reads_and_writes_buffers_through_push_indices() {
    let _gpu = GPU_TEST_LOCK.lock().unwrap();
    let device = device();
    let shader = compile(r#"
        #version 460
        layout(local_size_x = 64) in;
        layout(set = 0, binding = 0) readonly buffer Src { uint src[]; };
        layout(set = 0, binding = 1) writeonly buffer Dst { uint dst[]; };
        layout(push_constant) uniform Push { uint src_slot; uint dst_slot; uint multiplier; } pc;
        void main() { uint i = gl_GlobalInvocationID.x; dst[i] = src[i] * pc.multiplier; }
    "#, shaderc::ShaderKind::Compute);

    let pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
        shader: Shader::spirv(&shader),
        bindings: &[
            ShaderBinding { set: 0, binding: 0, count: 1, kind: BindingKind::StorageBuffer, source: BindingSource::PushIndex { push_offset: 0, sampler_push_offset: None } },
            ShaderBinding { set: 0, binding: 1, count: 1, kind: BindingKind::StorageBuffer, source: BindingSource::PushIndex { push_offset: 4, sampler_push_offset: None } },
        ],
        name: "multiply",
    }).unwrap();

    let src = device.create_buffer(&BufferDesc { size: 256, usage: BufferUsage::STORAGE, memory: MemoryLocation::CpuToGpu, sharing: Sharing::Exclusive, pool: None, name: "src" }).unwrap();
    let input: Vec<u8> = (0..64u32).flat_map(|i| i.to_le_bytes()).collect();
    device.write_buffer(src, 0, &input).unwrap();
    let dst = readback(&device, 256);
    let src_slot = device.create_descriptor(&ResourceDescriptor::StorageBuffer { buffer: src, offset: 0, size: None }).unwrap();
    let dst_slot = device.create_descriptor(&ResourceDescriptor::StorageBuffer { buffer: dst, offset: 0, size: None }).unwrap();

    run(&device, device.queue(QueueKind::Compute).unwrap(), |cl| {
        cl.bind_pipeline(pipeline);
        cl.push(&[src_slot.0, dst_slot.0, 3u32]);
        cl.dispatch(1, 1, 1);
        cl.barriers(&[MemoryBarrier { src: Access::new(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_WRITE), dst: HOST_READ }], &[], &[]);
    });

    assert_eq!(read_u32s(&device, dst, 64), (0..64).map(|i| i * 3).collect::<Vec<_>>());
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn compute_samples_texture_through_combined_sampler() {
    let _gpu = GPU_TEST_LOCK.lock().unwrap();
    let device = device();
    let shader = compile(r#"
        #version 460
        layout(local_size_x = 4, local_size_y = 4) in;
        layout(set = 0, binding = 0) uniform sampler2D tex;
        layout(set = 0, binding = 1) writeonly buffer Out { uint texels[]; };
        void main() {
            uvec2 p = gl_GlobalInvocationID.xy;
            vec4 c = textureLod(tex, (vec2(p) + 0.5) / 4.0, 0.0);
            texels[p.y * 4 + p.x] = packUnorm4x8(c);
        }
    "#, shaderc::ShaderKind::Compute);

    let pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
        shader: Shader::spirv(&shader),
        bindings: &[
            ShaderBinding { set: 0, binding: 0, count: 1, kind: BindingKind::CombinedImageSampler, source: BindingSource::PushIndex { push_offset: 0, sampler_push_offset: Some(4) } },
            ShaderBinding { set: 0, binding: 1, count: 1, kind: BindingKind::StorageBuffer, source: BindingSource::PushIndex { push_offset: 8, sampler_push_offset: None } },
        ],
        name: "sample",
    }).unwrap();

    let image = device.create_image(&ImageDesc {
        dimension: ImageDimension::D2, extent: Extent3D::new_2d(4, 4), format: Format::R8G8B8A8Unorm, mip_levels: 1, array_layers: 1,
        samples: SampleCount::X1, usage: ImageUsage::SAMPLED | ImageUsage::TRANSFER_DST, sharing: Sharing::Exclusive, pool: None, name: "texture",
    }).unwrap();
    let texels: Vec<u32> = (0..16u32).map(|i| 0xff00_0000 | (i * 16) | ((255 - i * 16) << 8)).collect();
    let staging = device.create_buffer(&BufferDesc { size: 64, usage: BufferUsage::TRANSFER_SRC, memory: MemoryLocation::CpuToGpu, sharing: Sharing::Exclusive, pool: None, name: "staging" }).unwrap();
    device.write_buffer(staging, 0, &texels.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    let out = readback(&device, 64);

    let tex_slot = device.create_descriptor(&ResourceDescriptor::SampledImage { view: ImageViewDesc::whole(image), layout: ImageLayout::ShaderReadOnly }).unwrap();
    let out_slot = device.create_descriptor(&ResourceDescriptor::StorageBuffer { buffer: out, offset: 0, size: None }).unwrap();
    let sampler = device.create_sampler(&SamplerDesc::NEAREST_CLAMP).unwrap();

    run(&device, device.queue(QueueKind::Graphics).unwrap(), |cl| {
        cl.barriers(&[], &[], &[ImageBarrier::transition(image, Access::NONE, Access::new(Stages::COPY, AccessFlags::TRANSFER_WRITE), ImageLayout::Undefined, ImageLayout::TransferDst)]);
        cl.copy_buffer_to_image(staging, image, ImageLayout::TransferDst, &[BufferImageCopy {
            buffer_offset: 0, row_length: 0, image_height: 0, mip: 0, base_layer: 0, layer_count: 1,
            image_offset: Offset3D::default(), image_extent: Extent3D::new_2d(4, 4),
        }]);
        cl.barriers(&[], &[], &[ImageBarrier::transition(image,
            Access::new(Stages::COPY, AccessFlags::TRANSFER_WRITE), Access::new(Stages::COMPUTE_SHADER, AccessFlags::SHADER_SAMPLED_READ),
            ImageLayout::TransferDst, ImageLayout::ShaderReadOnly)]);
        cl.bind_pipeline(pipeline);
        cl.push(&[tex_slot.0, sampler.0, out_slot.0]);
        cl.dispatch(1, 1, 1);
        cl.barriers(&[MemoryBarrier { src: Access::new(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_WRITE), dst: HOST_READ }], &[], &[]);
    });

    assert_eq!(read_u32s(&device, out, 16), texels);
}

/// Clears an 8x8 RGBA8 target to 0, draws `draws` fullscreen triangles of `color`, reads it back.
fn draw_fullscreen(blend: BlendState, color: [f32; 4], draws: u32) -> Vec<u32> {
    let _gpu = GPU_TEST_LOCK.lock().unwrap();
    let device = device();
    let vertex = compile(r#"
        #version 460
        void main() {
            vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
            gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
        }
    "#, shaderc::ShaderKind::Vertex);
    let fragment = compile(r#"
        #version 460
        layout(push_constant) uniform Push { vec4 color; } pc;
        layout(location = 0) out vec4 out_color;
        void main() { out_color = pc.color; }
    "#, shaderc::ShaderKind::Fragment);

    let pipeline = device.create_graphics_pipeline(&GraphicsPipelineDesc {
        shaders: GraphicsShaders::Vertex { vertex: Shader::spirv(&vertex), fragment: Shader::spirv(&fragment), vertex_buffers: &[] },
        bindings: &[],
        color_formats: &[Format::R8G8B8A8Unorm],
        depth_format: None,
        raster: RasterState::default(),
        depth: None,
        stencil: None,
        blend,
        multisample: MultisampleState::default(),
        dynamic: DynamicStates::empty(),
        viewport_count: 1,
        view_mask: 0,
        name: "fullscreen",
    }).unwrap();

    let extent = Extent2D { width: 8, height: 8 };
    let target = device.create_image(&ImageDesc {
        dimension: ImageDimension::D2, extent: Extent3D::new_2d(8, 8), format: Format::R8G8B8A8Unorm, mip_levels: 1, array_layers: 1,
        samples: SampleCount::X1, usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::TRANSFER_SRC, sharing: Sharing::Exclusive, pool: None, name: "target",
    }).unwrap();
    let view = device.create_attachment_view(&ImageViewDesc::whole(target)).unwrap();
    let out = readback(&device, 8 * 8 * 4);
    let color_write = Access::new(Stages::COLOR_ATTACHMENT_OUTPUT, AccessFlags::COLOR_ATTACHMENT_WRITE);

    run(&device, device.queue(QueueKind::Graphics).unwrap(), |cl| {
        cl.barriers(&[], &[], &[ImageBarrier::transition(target, Access::NONE, color_write, ImageLayout::Undefined, ImageLayout::ColorAttachment)]);
        cl.begin_rendering(&RenderingDesc {
            area: Rect2D { offset: Offset2D::default(), extent },
            color: &[ColorAttachment { view, load: LoadOp::Clear, store: StoreOp::Store, clear: ClearColor::Float([0.0; 4]), resolve: None }],
            depth: None,
            view_mask: 0,
        });
        cl.set_viewport(&Viewport::from_extent(extent));
        cl.set_scissor(&Rect2D { offset: Offset2D::default(), extent });
        cl.bind_pipeline(pipeline);
        cl.push(&color);
        for _ in 0..draws {
            cl.draw(3, 1, 0, 0);
        }
        cl.end_rendering();
        cl.barriers(&[], &[], &[ImageBarrier::transition(target, color_write, Access::new(Stages::COPY, AccessFlags::TRANSFER_READ), ImageLayout::ColorAttachment, ImageLayout::TransferSrc)]);
        cl.copy_image_to_buffer(target, ImageLayout::TransferSrc, out, &[BufferImageCopy {
            buffer_offset: 0, row_length: 0, image_height: 0, mip: 0, base_layer: 0, layer_count: 1,
            image_offset: Offset3D::default(), image_extent: Extent3D::new_2d(8, 8),
        }]);
        cl.barriers(&[MemoryBarrier { src: Access::new(Stages::COPY, AccessFlags::TRANSFER_WRITE), dst: HOST_READ }], &[], &[]);
    });

    read_u32s(&device, out, 64)
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn graphics_pipeline_draws_into_color_attachment() {
    let pixels = draw_fullscreen(BlendState::default(), [1.0, 0.0, 1.0, 1.0], 1);
    assert!(pixels.iter().all(|&p| p == 0xffff_00ff), "every pixel should be magenta");
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn additive_blend_accumulates_draws() {
    let targets = [ColorTargetBlend { blend: Some(Blend::ADDITIVE), write_mask: ColorWriteMask::R | ColorWriteMask::G | ColorWriteMask::A }];
    let pixels = draw_fullscreen(BlendState { targets: &targets, ..Default::default() }, [0.2, 0.6, 1.0, 1.0], 2);
    // R 0.4; G and A saturate; B masked off.
    assert!(pixels.iter().all(|&p| p == 0xff00_ff66), "got {:#010x}", pixels[0]);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn updated_descriptor_applies_from_next_frame() {
    let _gpu = GPU_TEST_LOCK.lock().unwrap();
    let device = device();
    let shader = compile(r#"
        #version 460
        layout(local_size_x = 1) in;
        layout(set = 0, binding = 0) writeonly buffer Dst { uint value; };
        layout(push_constant) uniform Push { uint slot; uint value_to_write; } pc;
        void main() { value = pc.value_to_write; }
    "#, shaderc::ShaderKind::Compute);
    let pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
        shader: Shader::spirv(&shader),
        bindings: &[ShaderBinding { set: 0, binding: 0, count: 1, kind: BindingKind::StorageBuffer, source: BindingSource::PushIndex { push_offset: 0, sampler_push_offset: None } }],
        name: "write",
    }).unwrap();
    let a = readback(&device, 4);
    let b = readback(&device, 4);
    let slot = device.create_descriptor(&ResourceDescriptor::StorageBuffer { buffer: a, offset: 0, size: None }).unwrap();
    let write = |value: u32| run(&device, device.queue(QueueKind::Compute).unwrap(), |cl| {
        cl.bind_pipeline(pipeline);
        cl.push(&[slot.0, value]);
        cl.dispatch(1, 1, 1);
        cl.barriers(&[MemoryBarrier { src: Access::new(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_WRITE), dst: HOST_READ }], &[], &[]);
    });

    write(1);
    device.update_descriptor(slot, &ResourceDescriptor::StorageBuffer { buffer: b, offset: 0, size: None }).unwrap();
    write(2); // same frame: copy already bound for this frame, still points at `a`
    device.begin_frame();
    write(3); // new frame: different heap copy, gets the update
    device.begin_frame();
    write(4); // back on the first copy, which now catches up too

    assert_eq!(read_u32s(&device, a, 1), [2]);
    assert_eq!(read_u32s(&device, b, 1), [4]);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn timeline_signals_from_host_and_gpu() {
    let _gpu = GPU_TEST_LOCK.lock().unwrap();
    let device = device();
    let timeline = device.create_timeline(5).unwrap();
    assert_eq!(device.timeline_value(timeline).unwrap(), 5);
    device.signal_timeline(timeline, 7).unwrap();
    assert!(device.wait_timeline(timeline, 7, TIMEOUT_NS).unwrap());
    assert!(!device.wait_timeline(timeline, 8, 1_000_000).unwrap(), "value 8 was never signalled");

    let mut allocator = device.create_command_allocator(device.queue(QueueKind::Transfer).unwrap()).unwrap();
    let cl = device.begin_command_list(&mut allocator).unwrap();
    let signal = [TimelinePoint { timeline, value: 9, stages: Stages::COPY }];
    device.submit(device.queue(QueueKind::Transfer).unwrap(), vec![cl], &SubmitDesc { signals: &signal, ..Default::default() }).unwrap();
    assert!(device.wait_timeline(timeline, 9, TIMEOUT_NS).unwrap());
    device.destroy_command_allocator(allocator);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn destroyed_resources_wait_for_retire() {
    let _gpu = GPU_TEST_LOCK.lock().unwrap();
    let device = device();
    let buffer = readback(&device, 16);
    let slot = device.create_descriptor(&ResourceDescriptor::StorageBuffer { buffer, offset: 0, size: None }).unwrap();
    let frame = device.begin_frame();
    device.destroy_descriptor(slot);
    device.destroy_buffer(buffer);
    assert!(device.buffer_size(buffer).is_err());

    let reused = device.create_descriptor(&ResourceDescriptor::StorageBuffer { buffer: readback(&device, 16), offset: 0, size: None }).unwrap();
    assert_ne!(reused, slot, "slot must not be reused before its frame retires");
    device.retire_frames(frame);
    let after = device.create_descriptor(&ResourceDescriptor::StorageBuffer { buffer: readback(&device, 16), offset: 0, size: None }).unwrap();
    assert_eq!(after, slot);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn timestamps_measure_gpu_work() {
    let _gpu = GPU_TEST_LOCK.lock().unwrap();
    let device = device();
    let pool = device.create_timestamp_pool(2).unwrap();
    let buffer = readback(&device, 64 << 20);
    run(&device, device.queue(QueueKind::Compute).unwrap(), |cl| {
        cl.reset_timestamps(pool, 0, 2);
        cl.write_timestamp(pool, 0, Stages::COPY);
        cl.fill_buffer(buffer, 0, None, 7);
        cl.write_timestamp(pool, 1, Stages::COPY);
    });
    let t = device.read_timestamps(pool, 0, 2).unwrap().expect("timestamps written after the wait");
    assert!(t[1] > t[0], "fill of 64 MiB should take measurable time: {t:?}");
    device.destroy_timestamp_pool(pool);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn ring_pool_stages_through_mapped_pointer_and_fills_up() {
    let _gpu = GPU_TEST_LOCK.lock().unwrap();
    let device = device();
    let pool = device.create_memory_pool(&MemoryPoolDesc {
        kind: MemoryPoolKind::Buffers { usage: BufferUsage::TRANSFER_SRC, memory: MemoryLocation::GpuToCpu },
        ring_capacity: Some(1 << 20),
        name: "ring",
    }).unwrap();
    let staging = |size| device.create_buffer(&BufferDesc {
        size, usage: BufferUsage::TRANSFER_SRC, memory: MemoryLocation::GpuToCpu, sharing: Sharing::Exclusive, pool: Some(pool), name: "staging",
    });
    let src = staging(256).unwrap();
    let ptr = device.mapped_ptr(src, 0, 256).unwrap();
    unsafe { std::slice::from_raw_parts_mut(ptr, 256) }.iter_mut().enumerate().for_each(|(i, b)| *b = i as u8);
    device.flush_buffer(src, 0, 256).unwrap();

    let dst = readback(&device, 256);
    device.run_once(device.queue(QueueKind::Transfer).unwrap(), Stages::COPY, |cl| {
        cl.copy_buffer(src, dst, &[BufferCopy { src_offset: 0, dst_offset: 0, size: 256 }]);
        Ok(())
    }).unwrap();
    let mut bytes = vec![0u8; 256];
    device.read_buffer(dst, 0, &mut bytes).unwrap();
    assert!(bytes.iter().enumerate().all(|(i, b)| *b == i as u8));

    assert!(staging(2 << 20).is_err(), "a request larger than the ring must fail, not grow the pool");
    device.destroy_buffer(src);
    device.destroy_buffer(dst);
    device.retire_frames(device.current_frame());
    device.destroy_memory_pool(pool);
    device.retire_frames(device.current_frame());
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn command_allocator_records_again_after_reset() {
    let _gpu = GPU_TEST_LOCK.lock().unwrap();
    let device = device();
    let buffer = readback(&device, 16);
    let mut allocator = device.create_command_allocator(device.queue(QueueKind::Transfer).unwrap()).unwrap();
    for value in [3u32, 9] {
        let mut cl = device.begin_command_list(&mut allocator).unwrap();
        cl.fill_buffer(buffer, 0, None, value);
        device.submit_and_wait(device.queue(QueueKind::Transfer).unwrap(), vec![cl], Stages::COPY | Stages::CLEAR).unwrap();
        assert_eq!(read_u32s(&device, buffer, 4), vec![value; 4]);
        device.reset_command_allocator(&mut allocator).unwrap();
    }
    device.destroy_command_allocator(allocator);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn transient_slices_rewind_when_their_frame_slot_returns() {
    let _gpu = GPU_TEST_LOCK.lock().unwrap();
    let device = device();
    let first = device.write_transient(&[1u8; 24], 16).unwrap();
    let second = device.write_transient(&[2u8; 24], 16).unwrap();
    assert_eq!(first.buffer, second.buffer);
    assert_eq!((first.offset % 16, second.offset % 16), (0, 0));
    assert!(second.offset >= first.offset + first.size);
    assert!(device.alloc_transient(8, 128).is_err(), "alignment above the slot size");
    assert_eq!(second.address - first.address, second.offset - first.offset);
    assert_eq!(first.address, device.buffer_device_address(first.buffer).unwrap() + first.offset);

    let dst = readback(&device, 24);
    device.run_once(device.queue(QueueKind::Transfer).unwrap(), Stages::COPY, |cl| {
        cl.copy_buffer(second.buffer, dst, &[BufferCopy { src_offset: second.offset, dst_offset: 0, size: 24 }]);
        Ok(())
    }).unwrap();
    let mut bytes = [0u8; 24];
    device.read_buffer(dst, 0, &mut bytes).unwrap();
    assert_eq!(bytes, [2u8; 24]);

    for _ in 0..crate::gpuapi::FRAMES_IN_FLIGHT {
        device.begin_frame();
    }
    assert_eq!(device.alloc_transient(24, 16).unwrap(), first);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn every_requested_queue_executes_work() {
    let _gpu = GPU_TEST_LOCK.lock().unwrap();
    let device = device();
    assert_eq!(device.queues().len(), 4);
    assert_eq!(device.queues()[3].kind(), QueueKind::Transfer);
    assert_ne!(device.queues()[2], device.queues()[3]);
    let buffer = readback(&device, 16);
    for (i, &queue) in device.queues().iter().enumerate() {
        let value = i as u32 + 1;
        device.run_once(queue, Stages::COPY | Stages::CLEAR, |cl| {
            cl.fill_buffer(buffer, 0, None, value);
            Ok(())
        }).unwrap();
        assert_eq!(read_u32s(&device, buffer, 4), vec![value; 4]);
    }
}
