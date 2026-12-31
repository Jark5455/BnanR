// HBAO+ cross-bilateral blur of the SDF AO output (AO, viewZ), two full-res compute passes:
//   BlurX: aoz -> aoz_blur, BlurY: aoz_blur -> ao (lighting reads .r).
// The shader's set/binding declarations are mapped onto heap slots pushed after `HbaoParams`.

use std::sync::Arc;

use anyhow::*;

use BnanR::foundation::jobs::Res;
use BnanR::platform::gpuapi;
use BnanR::platform::gpuapi::api::*;
use BnanR::render::context::Context;
use BnanR::render::frame_graph::{ImageDesc, ImageId, Pass};
use BnanR::scene::camera::{BnanCamera, Projection};

use crate::camera_controller::FlyCamera;

// AO tuning (NVIDIA HBAO+ defaults, world units).
const AO_RADIUS: f32 = 1.5;
const AO_NDOTV_BIAS: f32 = 0.1;
const AO_MULTIPLIER: f32 = 1.0;
const AO_POW_EXPONENT: f32 = 2.0;
const AO_BLUR_SHARPNESS: f32 = 16.0;

const WG: u32 = 8;

const OP_BLUR_X: i32 = 0;
const OP_BLUR_Y: i32 = 1;

// Heap indices follow the 60-byte HbaoParams block, which the shader never reads past.
const INPUT_PUSH_OFFSET: u32 = 64;
const SAMPLER_PUSH_OFFSET: u32 = 68;
const OUTPUT_PUSH_OFFSET: u32 = 72;

// Mirrors the `HbaoPush` scalar push block in hbao_common.glsl. repr(C) with all
// 4-byte members matches GLSL scalar layout exactly (60 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HbaoParams {
    inv_full_res: [f32; 2],
    uv_to_view_a: [f32; 2],
    uv_to_view_b: [f32; 2],
    near_plane: f32,
    radius_to_screen: f32,
    r2: f32,
    neg_inv_r2: f32,
    ndotv_bias: f32,
    ao_multiplier: f32,
    pow_exponent: f32,
    blur_sharpness: f32,
    op: i32,
}

impl HbaoParams {
    // Derive the projection-dependent constants from the active camera.
    pub fn from_camera(camera: &BnanCamera, extent: Extent2D) -> HbaoParams {
        let (fovy, near) = match camera.projection {
            Projection::Perspective { fovy, near, .. } => (fovy, near),
            _ => (std::f32::consts::FRAC_PI_2, 0.1),
        };
        let w = extent.width.max(1) as f32;
        let h = extent.height.max(1) as f32;

        // cgmath Matrix4 indexes [col][row]; reverse-Z proj sets m00, m11 (=-1/tan).
        let m00 = camera.projection_matrix[0][0];
        let m11 = camera.projection_matrix[1][1];

        let tan_half = (fovy * 0.5).tan();
        // World AO radius -> pixels = radius_to_screen / view_z. focal_px = 0.5*h/tan.
        let radius_to_screen = AO_RADIUS * 0.5 * h / tan_half;

        HbaoParams {
            inv_full_res: [1.0 / w, 1.0 / h],
            uv_to_view_a: [2.0 / m00, 2.0 / m11],
            uv_to_view_b: [-1.0 / m00, -1.0 / m11],
            near_plane: near,
            radius_to_screen,
            r2: AO_RADIUS * AO_RADIUS,
            neg_inv_r2: -1.0 / (AO_RADIUS * AO_RADIUS),
            ndotv_bias: AO_NDOTV_BIAS,
            ao_multiplier: AO_MULTIPLIER,
            pow_exponent: AO_POW_EXPONENT,
            blur_sharpness: AO_BLUR_SHARPNESS,
            op: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BlurPush {
    params: HbaoParams,
    _pad: u32,
    input: u32,
    sampler: u32,
    output: u32,
}

pub struct HbaoSystem {
    gpu: Arc<gpuapi::Device>,
    sampler: SamplerIndex,
    aoz: ImageId,
    aoz_blur: ImageId,
    pub ao: ImageId,
    blur_pipeline: PipelineHandle,
}

impl Drop for HbaoSystem {
    fn drop(&mut self) {
        self.gpu.destroy_pipeline(self.blur_pipeline);
        self.gpu.destroy_sampler(self.sampler);
    }
}

impl HbaoSystem {
    pub fn new(ctx: &mut Context, aoz: ImageId) -> Result<Res<HbaoSystem>> {
        let gpu = ctx.gpu().clone();
        ensure!(size_of::<BlurPush>() as u32 <= gpu.info().limits.max_push_data_size, "push data too large for this device");
        let sampler = gpu.create_sampler(&SamplerDesc { max_lod: 0.0, ..SamplerDesc::NEAREST_CLAMP })?;
        let code = std::fs::read(Self::shader_path("hbao-blur.comp.spv"))?;
        let blur_pipeline = gpu.create_compute_pipeline(&ComputePipelineDesc {
            shader: Shader::spirv(&code),
            bindings: &[
                ShaderBinding { set: 0, binding: 0, count: 1, kind: BindingKind::CombinedImageSampler,
                    source: BindingSource::PushIndex { push_offset: INPUT_PUSH_OFFSET, sampler_push_offset: Some(SAMPLER_PUSH_OFFSET) } },
                ShaderBinding { set: 0, binding: 1, count: 1, kind: BindingKind::StorageImage,
                    source: BindingSource::PushIndex { push_offset: OUTPUT_PUSH_OFFSET, sampler_push_offset: None } },
            ],
            name: "hbao-blur",
        })?;
        let aoz_blur = ctx.image("hbao-aoz-blur", ImageDesc::new(Format::R16G16Sfloat))?;
        let ao = ctx.image("hbao-ao", ImageDesc::new(Format::R16G16Sfloat))?;
        ctx.system(|_| Ok(HbaoSystem { gpu, sampler, aoz, aoz_blur, ao, blur_pipeline }))
    }

    pub fn blur_pass(hbao: Res<HbaoSystem>, camera: Res<FlyCamera>, horizontal: bool) -> Pass {
        Pass::new(if horizontal { "HBAO Blur X" } else { "HBAO Blur Y" }, move |cx| {
            let h = cx.get(hbao);
            let extent = cx.extent();
            let params = HbaoParams::from_camera(&cx.get(camera).camera, extent);
            let (input, output) = if horizontal { (h.aoz, h.aoz_blur) } else { (h.aoz_blur, h.ao) };
            let push = BlurPush {
                params: HbaoParams { op: if horizontal { OP_BLUR_X } else { OP_BLUR_Y }, ..params },
                _pad: 0,
                input: cx.read(input).0,
                sampler: h.sampler.0,
                output: cx.write(output).0,
            };
            cx.bind_pipeline(h.blur_pipeline);
            cx.push(&push);
            cx.dispatch(extent.width.div_ceil(WG), extent.height.div_ceil(WG), 1)
        })
    }

    fn shader_path(name: &str) -> String {
        let exe = std::env::current_exe().expect("current_exe");
        let dir = exe.parent().expect("exe parent");
        dir.join("build").join("BnanR-Sample-Shaders").join(name).to_string_lossy().into_owned()
    }
}
