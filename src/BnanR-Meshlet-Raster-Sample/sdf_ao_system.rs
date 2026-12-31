// Screen-space ambient occlusion from the global distance field.
//
// The field itself lives in `gdf_system::GdfSystem` (camera-centred clipmaps). This system only
// TRACES it: per frame it marches the finest level holding each pixel from opaque depth and writes
// (AO, viewZ) into the HBAO RG16F image so the HBAO cross-bilateral blur denoises it unchanged.

use std::sync::Arc;

use anyhow::*;

use BnanR::foundation::jobs::Res;
use BnanR::platform::gpuapi;
use BnanR::platform::gpuapi::api::*;
use BnanR::render::context::Context;
use BnanR::render::frame_graph::{ImageDesc, ImageId, Pass};
use BnanR::scene::camera::Projection;

use crate::camera_controller::FlyCamera;
use crate::clod_system::ClodSystem;
use crate::gdf_system::{GdfClip, GdfSystem, CLIPMAPS};

const DEPTH_PUSH_OFFSET: u32 = 160;
const DEPTH_SAMPLER_PUSH_OFFSET: u32 = 164;
const AO_OUT_PUSH_OFFSET: u32 = 168;
const GDF_SAMPLER_PUSH_OFFSET: u32 = 172;
const CLIP_PUSH_OFFSET: u32 = 176;

// Mirrors the `Push` block in sdf-ao-trace.comp (scalar layout), then the heap slots.
#[repr(C)]
#[derive(Clone, Copy)]
struct TracePush {
    inv_view: [[f32; 4]; 4],
    inv_full_res: [f32; 2],
    uv_to_view_a: [f32; 2],
    uv_to_view_b: [f32; 2],
    near_plane: f32,
    clip_dim: u32,
    clips: [[f32; 4]; CLIPMAPS],
    depth: u32,
    depth_sampler: u32,
    ao_out: u32,
    gdf_sampler: u32,
    clip_textures: [u32; CLIPMAPS],
}

pub struct SdfAoSystem {
    gpu: Arc<gpuapi::Device>,
    pub aoz: ImageId,
    sampler: SamplerIndex,
    trace_pipeline: PipelineHandle,
}

impl Drop for SdfAoSystem {
    fn drop(&mut self) {
        self.gpu.destroy_pipeline(self.trace_pipeline);
        self.gpu.destroy_sampler(self.sampler);
    }
}

impl SdfAoSystem {
    pub fn new(ctx: &mut Context) -> Result<Res<SdfAoSystem>> {
        let gpu = ctx.gpu().clone();
        ensure!(size_of::<TracePush>() as u32 <= gpu.info().limits.max_push_data_size, "push data too large for this device");
        let sampler = gpu.create_sampler(&SamplerDesc { max_lod: 0.0, ..SamplerDesc::NEAREST_CLAMP })?;
        let push_index = |push_offset, sampler_push_offset| BindingSource::PushIndex { push_offset, sampler_push_offset };
        let code = std::fs::read(Self::shader_path("sdf-ao-trace.comp.spv"))?;
        let mut bindings = vec![
            ShaderBinding { set: 0, binding: 0, count: 1, kind: BindingKind::CombinedImageSampler, source: push_index(DEPTH_PUSH_OFFSET, Some(DEPTH_SAMPLER_PUSH_OFFSET)) },
            ShaderBinding { set: 0, binding: 1, count: 1, kind: BindingKind::StorageImage, source: push_index(AO_OUT_PUSH_OFFSET, None) },
        ];
        bindings.extend((0..CLIPMAPS as u32).map(|l| ShaderBinding {
            set: 1, binding: l, count: 1, kind: BindingKind::CombinedImageSampler,
            source: push_index(CLIP_PUSH_OFFSET + 4 * l, Some(GDF_SAMPLER_PUSH_OFFSET)),
        }));
        let trace_pipeline = gpu.create_compute_pipeline(&ComputePipelineDesc {
            shader: Shader::spirv(&code),
            bindings: &bindings,
            name: "sdf-ao-trace",
        })?;
        let aoz = ctx.image("hbao-aoz", ImageDesc::new(Format::R16G16Sfloat))?;
        ctx.system(|_| Ok(SdfAoSystem { gpu, aoz, sampler, trace_pipeline }))
    }

    pub fn pass(ao: Res<SdfAoSystem>, gdf: Res<GdfSystem>, clod: Res<ClodSystem>, camera: Res<FlyCamera>) -> Pass {
        Pass::new("Clod SDF AO", move |cx| {
            let mut s = cx.write(ao);
            let s = &mut *s;
            let fly = cx.get(camera);
            let camera = &fly.camera;
            let c = cx.get(clod);
            let depth = cx.read(c.vis_depth).0;
            let ao_out = cx.write(s.aoz).0;
            let g = cx.get(gdf);
            let clips = g.clips();
            let clip_textures = g.level_images().map(|image| cx.read(image).0);

            let extent = cx.extent();
            let near = match camera.projection {
                Projection::Perspective { near, .. } => near,
                _ => 0.1,
            };
            let w = extent.width.max(1) as f32;
            let h = extent.height.max(1) as f32;
            let m00 = camera.projection_matrix[0][0];
            let m11 = camera.projection_matrix[1][1];
            cx.bind_pipeline(s.trace_pipeline);
            cx.push(&TracePush {
                inv_view: camera.inverse_view_matrix.into(),
                inv_full_res: [1.0 / w, 1.0 / h],
                uv_to_view_a: [2.0 / m00, 2.0 / m11],
                uv_to_view_b: [-1.0 / m00, -1.0 / m11],
                near_plane: near,
                clip_dim: GdfClip::DIM,
                clips: clips.map(|c| [c.origin[0], c.origin[1], c.origin[2], c.voxel]),
                depth,
                depth_sampler: s.sampler.0,
                ao_out,
                gdf_sampler: g.sampler_index().0,
                clip_textures,
            });
            cx.dispatch(extent.width.div_ceil(8), extent.height.div_ceil(8), 1)
        })
    }

    fn shader_path(name: &str) -> String {
        let exe = std::env::current_exe().expect("current_exe");
        let dir = exe.parent().expect("exe parent");
        dir.join("build").join("BnanR-Sample-Shaders").join(name).to_string_lossy().into_owned()
    }
}
