// Material compute dispatch (DOOM: The Dark Ages terminology). Reads the
// visibility buffer and resolves which candidate clusters are actually on screen,
// compacting them into the per-FIF visible list + indirect draw args consumed by
// the lighting pass. The vis buffer is a heap slot pushed after `CullPush`; the
// SceneBuilding SSBO + per-cluster mask + visible list are reached via BDA.
//
// One pass records: clear mask -> MARK (per vis-buffer texel, flag cluster) ->
// COMPACT (per candidate cluster, scatter visible) -> FINALIZE (indirect args).
// All hazards are intra-pass.

use std::sync::Arc;

use anyhow::*;

use BnanR::foundation::jobs::Res;
use BnanR::platform::gpuapi;
use BnanR::platform::gpuapi::api::*;
use BnanR::render::context::Context;
use BnanR::render::frame_graph::Pass;

use crate::clod_system::{ClodSystem, MAX_RENDER_CLUSTERS};

const OP_MARK: u32 = 0;
const OP_COMPACT: u32 = 1;
const OP_FINALIZE: u32 = 2;

const WG: u32 = 64;

const VIS_PUSH_OFFSET: u32 = 16;
const SAMPLER_PUSH_OFFSET: u32 = 20;

#[repr(C)]
#[derive(Clone, Copy)]
struct CullPush {
    build_addr: u64,
    op: u32,
    _pad: u32,
    vis_buffer: u32,
    sampler: u32,
}

pub struct MaterialSystem {
    gpu: Arc<gpuapi::Device>,
    clod: Res<ClodSystem>,
    sampler: SamplerIndex,
    pipeline: PipelineHandle,
}

impl Drop for MaterialSystem {
    fn drop(&mut self) {
        self.gpu.destroy_pipeline(self.pipeline);
        self.gpu.destroy_sampler(self.sampler);
    }
}

impl MaterialSystem {
    pub fn new(ctx: &mut Context, clod: Res<ClodSystem>) -> Result<Res<MaterialSystem>> {
        let gpu = ctx.gpu().clone();
        let sampler = gpu.create_sampler(&SamplerDesc { max_lod: 0.0, ..SamplerDesc::NEAREST_CLAMP })?;
        let code = std::fs::read(Self::shader_path("clod-material.comp.spv"))?;
        let pipeline = gpu.create_compute_pipeline(&ComputePipelineDesc {
            shader: Shader::spirv(&code),
            bindings: &[ShaderBinding {
                set: 0, binding: 0, count: 1, kind: BindingKind::CombinedImageSampler,
                source: BindingSource::PushIndex { push_offset: VIS_PUSH_OFFSET, sampler_push_offset: Some(SAMPLER_PUSH_OFFSET) },
            }],
            name: "clod-material",
        })?;
        ctx.system(|_| Ok(MaterialSystem { gpu, clod, sampler, pipeline }))
    }

    pub fn pass(material: Res<MaterialSystem>) -> Pass {
        Pass::new("Clod Material", move |cx| {
            let m = cx.get(material);
            let clod = cx.write(m.clod);
            let vis_buffer = cx.read(clod.vis_buffer).0;
            let build_addr = cx.buffer(clod.build_ssbo()).address;
            let extent = cx.extent();
            cx.fill(clod.visible_mask, 0)?;
            cx.bind_pipeline(m.pipeline);
            for (op, groups) in [(OP_MARK, (extent.width * extent.height).div_ceil(WG)), (OP_COMPACT, MAX_RENDER_CLUSTERS.div_ceil(WG)), (OP_FINALIZE, 1)] {
                cx.push(&CullPush { build_addr, op, _pad: 0, vis_buffer, sampler: m.sampler.0 });
                cx.dispatch(groups, 1, 1)?;
            }
            Ok(())
        })
    }

    fn shader_path(name: &str) -> String {
        let exe = std::env::current_exe().expect("current_exe");
        let dir = exe.parent().expect("exe parent");
        dir.join("build").join("BnanR-Sample-Shaders").join(name).to_string_lossy().into_owned()
    }
}
