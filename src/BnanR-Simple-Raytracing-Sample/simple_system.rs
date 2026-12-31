use std::mem::offset_of;
use std::sync::Arc;

use anyhow::*;
use cgmath::*;

use BnanR::foundation::jobs::Res;
use BnanR::platform::gpuapi::api::*;
use BnanR::platform::gpuapi;
use BnanR::render::context::Context;
use BnanR::render::frame_graph::{self, BufferId, ImageDesc, ImageId, Pass};

const SHADER: &str = "build/BnanR-Sample-Shaders/simple-raytrace.comp.spv";

#[repr(C, align(16))]
pub struct Vec4(Vector4<f32>);

#[repr(C)]
pub struct SimpleUBO {
    num_spheres: i32,
    delta_time: f32,
    aspect_ratio: f32,
    focal_length: f32,
    viewport_width: f32,
    viewport_height: f32,
    vfov: f32,
    camera_center: Vec4,
    viewport_u: Vec4,
    viewport_v: Vec4,
    pixel_delta_u: Vec4,
    pixel_delta_v: Vec4,
    viewport_upper_left: Vec4,
    pixel00_loc: Vec4,
    look_from: Vec4,
    look_at: Vec4,
    vup: Vec4,
}

#[repr(C)]
pub struct Sphere {
    material: i32,
    radius: f32,
    fuzz: f32,
    ri: f32,
    center: Vec4,
    albedo: Vec4,
}

impl SimpleUBO {
    pub fn new(image_extent: Extent2D, num_spheres: i32, delta_time: f32) -> SimpleUBO {
        let look_from = Vec4(Vector4::new(0.0, 0.0, 0.0, 0.0));
        let look_at = Vec4(Vector4::new(0.0, 0.0, -1.0, 0.0));
        let vup = Vec4(Vector4::new(0.0, 1.0, 0.0, 0.0));

        let aspect_ratio = image_extent.width as f32 / image_extent.height as f32;
        let focal_length = (look_from.0 - look_at.0).magnitude();

        let vfov = 90.0_f32.to_radians();
        let h = (vfov / 2.0).tan();

        let viewport_height = 2.0 * h * focal_length;
        let viewport_width = viewport_height * aspect_ratio;
        let camera_center = Vec4(Vector4::new(0.0, 0.0, 0.0, 0.0));

        let w = (look_from.0 - look_at.0).truncate().normalize();
        let u = vup.0.truncate().cross(w).normalize();
        let v = w.cross(u);

        let viewport_u = Vec4(viewport_width * u.extend(0.0));
        let viewport_v = Vec4(viewport_height * -v.extend(0.0));

        let pixel_delta_u = Vec4(viewport_u.0 / image_extent.width as f32);
        let pixel_delta_v = Vec4(viewport_v.0 / image_extent.height as f32);

        let viewport_upper_left = Vec4(camera_center.0 - (focal_length * w.extend(0.0)) - viewport_u.0/2.0 - viewport_v.0/2.0);
        let pixel00_loc = Vec4(viewport_upper_left.0 + 0.5 * (pixel_delta_u.0 + pixel_delta_v.0));

        SimpleUBO {
            aspect_ratio,
            focal_length,
            viewport_width,
            viewport_height,
            camera_center,
            viewport_u,
            viewport_v,
            vfov,
            pixel_delta_u,
            pixel_delta_v,
            viewport_upper_left,
            pixel00_loc,
            num_spheres,
            delta_time,
            look_from,
            look_at,
            vup,
        }
    }
}

/// Heap slots the raytrace shader reads its set-0 bindings from.
#[repr(C)]
#[derive(Clone, Copy)]
struct RaytracePush {
    image: u32,
    ubo: u32,
    spheres: u32,
}

pub struct SimpleSystem {
    gpu: Arc<gpuapi::Device>,
    ubo: BufferId,
    target: ImageId,
    spheres_buffer: BufferHandle,
    spheres_slot: ResourceIndex,
    sphere_count: i32,
    pipeline: PipelineHandle,
}

impl SimpleSystem {
    pub fn new(ctx: &mut Context) -> Result<Res<SimpleSystem>> {
        ctx.system(|ctx| {
            let gpu = ctx.gpu().clone();
            let spheres = [
                Sphere { material: 0, center: Vec4(Vector4::new(0.0, -100.5, -1.0, 0.0)), radius: 100.0, fuzz: 0.0, ri: 0.0, albedo: Vec4(Vector4::new(34.0 / 255.0, 34.0 / 255.0, 34.0 / 255.0, 0.0)) },
                Sphere { material: 0, center: Vec4(Vector4::new(0.0, 0.0, -1.2, 0.0)), radius: 0.5, fuzz: 0.0, ri: 0.0, albedo: Vec4(Vector4::new(0.1, 0.2, 0.5, 0.0)) },
                Sphere { material: 2, center: Vec4(Vector4::new(-1.0, 0.0, -1.0, 0.0)), radius: 0.5, fuzz: 0.0, ri: 1.5, albedo: Vec4(Vector4::new(0.8, 0.8, 0.8, 0.0)) },
                Sphere { material: 1, center: Vec4(Vector4::new(1.0, 0.0, -1.0, 0.0)), radius: 0.5, fuzz: 0.25, ri: 0.0, albedo: Vec4(Vector4::new(0.8, 0.6, 0.2, 0.0)) },
            ];
            let sphere_bytes = unsafe { std::slice::from_raw_parts(spheres.as_ptr() as *const u8, size_of_val(&spheres)) };
            let spheres_buffer = gpu.create_buffer(&BufferDesc {
                size: sphere_bytes.len() as u64, usage: BufferUsage::STORAGE, memory: MemoryLocation::CpuToGpu, sharing: Sharing::Exclusive, pool: None, name: "raytrace-spheres",
            })?;
            gpu.write_buffer(spheres_buffer, 0, sphere_bytes)?;
            let spheres_slot = gpu.create_descriptor(&ResourceDescriptor::StorageBuffer { buffer: spheres_buffer, offset: 0, size: None })?;

            let ubo = ctx.per_frame_buffer("raytrace-ubo", frame_graph::BufferDesc::new(size_of::<SimpleUBO>() as u64).upload().uniform())?;
            let target = ctx.image("raytrace-target", ImageDesc::new(Format::R16G16B16A16Sfloat))?;

            let push = |binding, kind, offset: usize| ShaderBinding {
                set: 0, binding, count: 1, kind,
                source: BindingSource::PushIndex { push_offset: offset as u32, sampler_push_offset: None },
            };
            let exe_dir = std::env::current_exe()?.parent().unwrap().to_path_buf();
            let code = std::fs::read(exe_dir.join(SHADER))?;
            let pipeline = gpu.create_compute_pipeline(&ComputePipelineDesc {
                shader: Shader::spirv(&code),
                bindings: &[
                    push(0, BindingKind::StorageImage, offset_of!(RaytracePush, image)),
                    push(1, BindingKind::UniformBuffer, offset_of!(RaytracePush, ubo)),
                    push(2, BindingKind::StorageBuffer, offset_of!(RaytracePush, spheres)),
                ],
                name: "simple-raytrace",
            })?;
            Ok(SimpleSystem { gpu, ubo, target, spheres_buffer, spheres_slot, sphere_count: spheres.len() as i32, pipeline })
        })
    }

    pub fn trace_pass(system: Res<SimpleSystem>) -> Pass {
        Pass::new("Raytrace", move |cx| {
            let s = cx.write(system);
            let extent = cx.extent();
            let ubo = SimpleUBO::new(extent, s.sphere_count, cx.frame_time());
            let bytes = unsafe { std::slice::from_raw_parts(&ubo as *const SimpleUBO as *const u8, size_of::<SimpleUBO>()) };
            s.gpu.write_buffer(cx.buffer(s.ubo).buffer, 0, bytes)?;
            let push = RaytracePush { image: cx.write(s.target).0, ubo: cx.read(s.ubo).index().0, spheres: s.spheres_slot.0 };
            cx.bind_pipeline(s.pipeline);
            cx.push(&push);
            cx.dispatch(extent.width.div_ceil(32), extent.height.div_ceil(32), 1)
        })
    }

    pub fn present_pass(system: Res<SimpleSystem>) -> Pass {
        Pass::new("Blit To Backbuffer", move |cx| {
            let target = cx.get(system).target;
            let backbuffer = cx.backbuffer();
            cx.blit(target, backbuffer, Filter::Linear)
        })
    }
}

impl Drop for SimpleSystem {
    fn drop(&mut self) {
        self.gpu.destroy_pipeline(self.pipeline);
        self.gpu.destroy_descriptor(self.spheres_slot);
        self.gpu.destroy_buffer(self.spheres_buffer);
    }
}
