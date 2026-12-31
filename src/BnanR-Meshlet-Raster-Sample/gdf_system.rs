// Global signed distance field (GDF), as camera-centred clipmaps.
//
// CLIPMAPS levels of CLIP_DIM^3 voxels each; level l has voxel `clip0_voxel() * 2^l`, so with the
// 0.1 m bake pitch the levels cover 12.8 / 25.6 / 51.2 / 102.4 m. Each level is an R16F 3D
// texture (hardware trilinear) the AO trace samples through heap slots.
//
// Levels are addressed TOROIDALLY (texel = absolute cell mod CLIP_DIM, sampled with REPEAT), so
// when the camera crosses a level's snap step only the slabs that came into view are computed:
// splat -> jump-flood -> resolve over the slab plus an AO_REACH margin (on one shared scratch
// field), then the slab's cells are uploaded. Distances up to the margin are exact; beyond it they
// may read high, which the AO trace (reach < AO_REACH) never sees. Every level that moved is
// updated in the frame it moved, so a level never lags the camera; each box splats only the jobs
// whose bounds touch it, which keeps a slab update cheap.

use std::sync::Arc;

use anyhow::*;
use cgmath::Vector3;

use BnanR::foundation::jobs::Res;
use BnanR::platform::gpuapi::{self, FRAMES_IN_FLIGHT};
use BnanR::platform::gpuapi::api::*;
use BnanR::render::context::Context;
use BnanR::render::frame_graph::{self as fg, BufferId, ImageId, Pass, PassContext};

use crate::camera_controller::FlyCamera;
use crate::clod_system::ClodSystem;

pub const CLIPMAPS: usize = 4;
const CLIP_DIM: u32 = 128;
// Levels re-centre in steps of this many of their voxels.
const SNAP_CELLS: i32 = 16;
// World distance the AO trace reads beyond a sample point (1.6 m taps + bias + slack); slab
// updates compute this far around the slab so its distances are exact out to here.
const AO_REACH: f32 = 2.0;
// Splat-claim bitset cleared alongside the field (see sdf-gdf-clear.comp).
const CLAIM_SIZE: u32 = 1 << 16;
const WG: u32 = 64;
// Splat workgroups per job: Y slices a desc's cells, Z strides the job's descs.
const SPLAT_CELL_SLICES: u32 = 4;
const SPLAT_DESC_SLICES: u32 = 16;
// BNAN_GDF_PROFILE=1: GPU time of each frame's GDF work, printed when the timestamps land.
const PROFILE_SLOTS: u32 = 16;

/// Finest voxel in world units. Matches the 0.1 m cluster-SDF bake pitch; `BNAN_GDF_VOXEL` overrides.
fn clip0_voxel() -> f32 {
    std::env::var("BNAN_GDF_VOXEL").ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| *v > 0.0)
        .unwrap_or(0.1)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ClearPush {
    gdf_addr: u64,
    claim_addr: u64,
    total_cells: u32,
    claim_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SplatPush {
    gdf_addr: u64,
    jobs_addr: u64,
    instances_addr: u64,
    sdf_tables_addr: u64,
    seed_addr: u64,
    gdf_origin: [f32; 3],
    gdf_voxel: f32,
    dims: [u32; 3],
    job_count: u32,
    job_base: u32,
    block: u32,
}

// Jump-flood init/resolve share a layout: (gdf, seed, dims, total_cells, gdf_voxel).
#[repr(C)]
#[derive(Clone, Copy)]
struct JfaEndsPush {
    gdf_addr: u64,
    seed_addr: u64,
    dims: [u32; 3],
    total_cells: u32,
    gdf_voxel: f32,
}

// Scratch region -> level texture upload of the write box. `gdf_out` (heap slot) follows the
// shader's 68-byte block.
#[repr(C)]
#[derive(Clone, Copy)]
struct ToTexPush {
    gdf_addr: u64,
    dims: [u32; 3],
    total: u32,
    region_min: [i32; 3],
    tex_dim: u32,
    write_min: [i32; 3],
    _pad0: u32,
    write_max: [i32; 3],
    gdf_out: u32,
}
const TO_TEX_OUT_PUSH_OFFSET: u32 = 68;

// Jump-flood step: ping-pong seed buffers + the current jump distance.
#[repr(C)]
#[derive(Clone, Copy)]
struct JfaStepPush {
    src_addr: u64,
    dst_addr: u64,
    dims: [u32; 3],
    total_cells: u32,
    step: i32,
}

/// One level's placement for the shader: world-space min corner and voxel size. Every level is CLIP_DIM^3.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GdfClip {
    pub origin: [f32; 3],
    pub voxel: f32,
}

impl GdfClip {
    pub const DIM: u32 = CLIP_DIM;
}

/// A level's window in absolute cells (cell `c` sits at world `c * voxel`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Window {
    min: [i32; 3],
    voxel: f32,
}

impl Window {
    /// Window centred on `camera`, snapped to SNAP_CELLS steps.
    fn around(camera: Vector3<f32>, voxel: f32) -> Window {
        let snap = |c: f32| ((c / voxel) / SNAP_CELLS as f32).round() as i32 * SNAP_CELLS - CLIP_DIM as i32 / 2;
        Window { min: [snap(camera.x), snap(camera.y), snap(camera.z)], voxel }
    }

    fn whole(&self) -> CellBox {
        CellBox { min: self.min, max: self.min.map(|m| m + CLIP_DIM as i32) }
    }

    fn clip(&self) -> GdfClip {
        GdfClip { origin: self.min.map(|m| m as f32 * self.voxel), voxel: self.voxel }
    }
}

/// Half-open box of absolute cells.
#[derive(Clone, Copy, Debug, PartialEq)]
struct CellBox {
    min: [i32; 3],
    max: [i32; 3],
}

impl CellBox {
    fn grow(&self, by: i32) -> CellBox {
        CellBox { min: self.min.map(|m| m - by), max: self.max.map(|m| m + by) }
    }

    fn dims(&self) -> [u32; 3] {
        [0, 1, 2].map(|a| (self.max[a] - self.min[a]) as u32)
    }
}

/// Cells to (re)compute moving a level from `old` to `new`: the whole window the first time or on a
/// jump of a window or more, else one slab per moved axis (overlapping corners are computed twice).
fn update_boxes(old: Option<Window>, new: Window) -> Vec<CellBox> {
    let Some(old) = old else { return vec![new.whole()] };
    if old == new {
        return Vec::new();
    }
    let dim = CLIP_DIM as i32;
    if old.voxel != new.voxel || (0..3).any(|a| (new.min[a] - old.min[a]).abs() >= dim) {
        return vec![new.whole()];
    }
    (0..3).filter(|&a| new.min[a] != old.min[a]).map(|a| {
        let mut slab = new.whole();
        if new.min[a] > old.min[a] { slab.min[a] = old.min[a] + dim } else { slab.max[a] = old.min[a] }
        slab
    }).collect()
}

/// Splat pruning block (cells per axis): ~0.4 m blocks. Coarser levels gain nothing from blocks
/// (their jobs span few cells), and serializing a block per lane starves the GPU.
fn splat_block(voxel: f32) -> u32 {
    ((0.4 / voxel).round() as u32).clamp(1, 4)
}

/// One splat job: instance `instance_id`'s finest-LOD SDF group `group_index`, with the world
/// bounds of its baked volumes.
#[derive(Clone, Copy, Debug)]
pub struct SplatJob {
    pub instance_id: u32,
    pub group_index: u32,
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl SplatJob {
    fn touches(&self, region: CellBox, voxel: f32) -> bool {
        (0..3).all(|a| self.max[a] >= (region.min[a] - 1) as f32 * voxel && self.min[a] <= region.max[a] as f32 * voxel)
    }
}

/// Where the splat finds one box's jobs and the cluster SDFs.
struct SplatJobs {
    jobs_addr: u64,
    job_count: u32,
    instances_addr: u64,
    sdf_tables_addr: u64,
}

/// Margin in cells that keeps distances exact out to AO_REACH, plus filtering slack.
fn margin_cells(voxel: f32) -> i32 {
    (AO_REACH / voxel).ceil() as i32 + 2
}

struct Profiler {
    pool: TimestampPoolHandle,
    next_slot: u32,
    /// (slot, frame, description) of frames whose timestamps have not been read yet.
    pending: std::collections::VecDeque<(u32, u64, String)>,
}

impl Profiler {
    fn report(&mut self, gpu: &gpuapi::Device) {
        // A reused slot holds the previous values until the GPU runs its reset, so only read slots
        // whose frame has retired.
        while let Some((slot, frame, desc)) = self.pending.front() {
            if frame + FRAMES_IN_FLIGHT as u64 > gpu.current_frame() { break; }
            let Some(t) = gpu.read_timestamps(self.pool, slot * 2, 2).ok().flatten() else { break };
            eprintln!("[gdfprof] frame {desc}: {:.2} ms", (t[1] - t[0]) as f64 / 1e6);
            self.pending.pop_front();
        }
    }

    /// Reserves a slot and stamps the start of this frame's GDF work; `None` if all slots are in flight.
    fn begin(&mut self, cx: &mut PassContext) -> Option<u32> {
        if self.pending.len() as u32 >= PROFILE_SLOTS { return None; }
        let slot = self.next_slot;
        self.next_slot = (self.next_slot + 1) % PROFILE_SLOTS;
        cx.reset_timestamps(self.pool, slot * 2, 2);
        cx.write_timestamp(self.pool, slot * 2, Stages::COMPUTE_SHADER);
        Some(slot)
    }

    fn end(&mut self, cx: &mut PassContext, slot: u32, desc: String) {
        cx.write_timestamp(self.pool, slot * 2 + 1, Stages::COMPUTE_SHADER);
        self.pending.push_back((slot, cx.gpu().current_frame(), desc));
    }
}

struct ClipLevel {
    image: ImageId,
    /// Window of the current contents; `None` until first built.
    window: Option<Window>,
}

struct Scratch {
    field: u64,
    claim: u64,
    seed: [u64; 2],
}

pub struct GdfSystem {
    gpu: Arc<gpuapi::Device>,
    // Shared build scratch, reused by every level rebuild.
    field: BufferId,
    claim: BufferId,
    seed: [BufferId; 2],
    clear_pipeline: PipelineHandle,
    splat_pipeline: PipelineHandle,
    jfa_step_pipeline: PipelineHandle,
    jfa_resolve_pipeline: PipelineHandle,
    convert_pipeline: PipelineHandle,

    levels: Vec<ClipLevel>,
    sampler: SamplerIndex,
    profiler: Option<Profiler>,
    clips: [GdfClip; CLIPMAPS],
    /// Number of level rebuilds recorded this frame (frame-time spike attribution).
    pub last_rebuild: u32,
}

impl Drop for GdfSystem {
    fn drop(&mut self) {
        for p in [self.clear_pipeline, self.splat_pipeline, self.jfa_step_pipeline, self.jfa_resolve_pipeline, self.convert_pipeline] {
            self.gpu.destroy_pipeline(p);
        }
        self.gpu.destroy_sampler(self.sampler);
        if let Some(p) = &self.profiler {
            self.gpu.wait_idle().ok();
            self.gpu.destroy_timestamp_pool(p.pool);
        }
    }
}

impl GdfSystem {
    pub fn new(ctx: &mut Context) -> Result<Res<GdfSystem>> {
        ctx.system(|ctx| {
            let gpu = ctx.gpu().clone();
            let voxel = clip0_voxel();
            // Largest region: a whole finest-level window plus its margin.
            let scratch_cells = Window { min: [0; 3], voxel }.whole().grow(margin_cells(voxel)).dims().iter().map(|&d| d as u64).product::<u64>();
            eprintln!(
                "[gdf] {CLIPMAPS} clipmaps of {CLIP_DIM}^3, voxel {voxel} m doubling per level (finest covers {} m, coarsest {} m)",
                CLIP_DIM as f32 * voxel, CLIP_DIM as f32 * voxel * (1 << (CLIPMAPS - 1)) as f32,
            );

            let field = ctx.buffer("gdf-field", fg::BufferDesc::new(scratch_cells * 4))?;
            let claim = ctx.buffer("gdf-claim", fg::BufferDesc::new(CLAIM_SIZE as u64 * 4))?;
            // Vector-JFA seeds: u64/cell (packed sub-voxel surface position + distance key), ping-pong.
            // seed[0] is fill-cleared to all-1s (= no seed) before the splat writes surface points into it.
            let seed = [
                ctx.buffer("gdf-seed-a", fg::BufferDesc::new(scratch_cells * 8))?,
                ctx.buffer("gdf-seed-b", fg::BufferDesc::new(scratch_cells * 8))?,
            ];

            let clear_pipeline = Self::compute(&gpu, "sdf-gdf-clear.comp.spv", &[])?;
            let splat_pipeline = Self::compute(&gpu, "sdf-gdf-splat.comp.spv", &[])?;
            let jfa_step_pipeline = Self::compute(&gpu, "sdf-gdf-jfa-step.comp.spv", &[])?;
            let jfa_resolve_pipeline = Self::compute(&gpu, "sdf-gdf-jfa-resolve.comp.spv", &[])?;
            let convert_pipeline = Self::compute(&gpu, "sdf-gdf-to-tex.comp.spv", &[ShaderBinding {
                set: 0, binding: 0, count: 1, kind: BindingKind::StorageImage,
                source: BindingSource::PushIndex { push_offset: TO_TEX_OUT_PUSH_OFFSET, sampler_push_offset: None },
            }])?;

            let extent = Extent3D { width: CLIP_DIM, height: CLIP_DIM, depth: CLIP_DIM };
            let levels = (0..CLIPMAPS).map(|l| {
                let image = ctx.persistent_image(&format!("gdf-clip{l}"), fg::ImageDesc::new(Format::R16Sfloat).volume(extent))?;
                Ok(ClipLevel { image, window: None })
            }).collect::<Result<Vec<_>>>()?;
            // REPEAT: levels are toroidal, so the wrap seam filters between world neighbours.
            let sampler = gpu.create_sampler(&SamplerDesc { mipmap_mode: MipmapMode::Nearest, max_lod: 0.0, ..SamplerDesc::LINEAR_REPEAT })?;

            let profiler = match std::env::var_os("BNAN_GDF_PROFILE") {
                Some(_) => Some(Profiler { pool: gpu.create_timestamp_pool(PROFILE_SLOTS * 2)?, next_slot: 0, pending: Default::default() }),
                None => None,
            };

            Ok(GdfSystem {
                gpu, field, claim, seed,
                clear_pipeline, splat_pipeline, jfa_step_pipeline, jfa_resolve_pipeline, convert_pipeline,
                levels, sampler, profiler,
                clips: [GdfClip { origin: [0.0; 3], voxel: 0.0 }; CLIPMAPS],
                last_rebuild: 0,
            })
        })
    }

    pub fn pass(gdf: Res<GdfSystem>, clod: Res<ClodSystem>, camera: Res<FlyCamera>) -> Pass {
        Pass::new("GDF Update", move |cx| {
            let position = cx.get(camera).camera.position;
            let c = cx.get(clod);
            let mut s = cx.get(gdf);
            s.tick(cx, position, c.splat_jobs(), c.instances_address(), c.sdf_geometry_tables_address())
        })
    }

    pub fn level_images(&self) -> [ImageId; CLIPMAPS] {
        std::array::from_fn(|l| self.levels[l].image)
    }

    pub fn clips(&self) -> [GdfClip; CLIPMAPS] {
        self.clips
    }

    pub fn sampler_index(&self) -> SamplerIndex { self.sampler }

    /// Builds every level whole on the first call (and every call under BNAN_SDF_REBUILD=1); after
    /// that updates the slabs of every level the camera moved.
    fn tick(
        &mut self,
        cx: &mut PassContext,
        camera: Vector3<f32>,
        jobs: &[SplatJob],
        instances_addr: u64,
        sdf_tables_addr: u64,
    ) -> Result<()> {
        if let Some(p) = &mut self.profiler {
            p.report(&self.gpu);
        }
        let force = std::env::var_os("BNAN_SDF_REBUILD").is_some();
        let wanted: [Window; CLIPMAPS] = std::array::from_fn(|l| Window::around(camera, clip0_voxel() * (1 << l) as f32));
        self.last_rebuild = 0;

        // (level, write box, region, first culled job, culled job count)
        let mut updates = Vec::new();
        let mut culled: Vec<[u32; 2]> = Vec::new();
        for l in 0..CLIPMAPS {
            let boxes = if force { vec![wanted[l].whole()] } else { update_boxes(self.levels[l].window, wanted[l]) };
            for b in boxes {
                let region = b.grow(margin_cells(wanted[l].voxel));
                let first = culled.len();
                culled.extend(jobs.iter().filter(|j| j.touches(region, wanted[l].voxel)).map(|j| [j.instance_id, j.group_index]));
                updates.push((l, b, region, first, culled.len() - first));
            }
        }
        if updates.is_empty() {
            return Ok(());
        }

        let bytes = match culled.is_empty() {
            true => vec![0u8; 8],
            false => culled.iter().flat_map(|j| j.iter().flat_map(|v| v.to_le_bytes())).collect(),
        };
        let jobs_addr = cx.write_transient(&bytes, 8)?.address;
        let scratch = Scratch {
            field: cx.write(self.field).address,
            claim: cx.write(self.claim).address,
            seed: [cx.write(self.seed[0]).address, cx.write(self.seed[1]).address],
        };
        let slot = self.profiler.as_mut().and_then(|p| p.begin(cx));
        let mut desc = String::new();
        for &(l, b, region, first, count) in &updates {
            let voxel = wanted[l].voxel;
            let box_jobs = SplatJobs { jobs_addr: jobs_addr + first as u64 * 8, job_count: count as u32, instances_addr, sdf_tables_addr };
            self.record_begin(cx, &scratch, region)?;
            self.record_splat(cx, &scratch, region, voxel, &box_jobs)?;
            self.record_finish(cx, &scratch, l, region, b, voxel)?;
            desc += &format!("level {l} {:?} jobs {count}; ", b.dims());
        }
        for l in 0..CLIPMAPS {
            if self.levels[l].window != Some(wanted[l]) {
                self.levels[l].window = Some(wanted[l]);
                self.last_rebuild += 1;
            }
        }
        if let (Some(p), Some(slot)) = (&mut self.profiler, slot) {
            p.end(cx, slot, desc);
        }
        self.clips = std::array::from_fn(|l| self.levels[l].window.unwrap().clip());
        Ok(())
    }

    // A box update over `region` (the write box grown by the AO margin): begin (clear + seed fill)
    // -> splat -> finish (jump-flood, resolve, upload of the write box).

    fn record_begin(&self, cx: &mut PassContext, scratch: &Scratch, region: CellBox) -> Result<()> {
        let cells = region.dims().iter().product::<u32>();
        cx.bind_pipeline(self.clear_pipeline);
        cx.push(&ClearPush { gdf_addr: scratch.field, claim_addr: scratch.claim, total_cells: cells, claim_size: CLAIM_SIZE });
        cx.dispatch(cells.max(CLAIM_SIZE).div_ceil(WG), 1, 1)?;
        // 0xFFFFFFFF fill -> every u64 seed = SDF_SEED_NONE. (seed[1] needs no clear: each jfa-step
        // writes every dst cell.)
        cx.fill_range(self.seed[0], 0, cells as u64 * 8, 0xFFFF_FFFF)
    }

    // SPLAT_CELL_SLICES x SPLAT_DESC_SLICES workgroups per job; descs outside the region exit early.
    fn record_splat(&self, cx: &mut PassContext, scratch: &Scratch, region: CellBox, voxel: f32, jobs: &SplatJobs) -> Result<()> {
        if jobs.job_count == 0 {
            return Ok(());
        }
        cx.bind_pipeline(self.splat_pipeline);
        cx.push(&SplatPush {
            gdf_addr: scratch.field,
            jobs_addr: jobs.jobs_addr,
            instances_addr: jobs.instances_addr,
            sdf_tables_addr: jobs.sdf_tables_addr,
            seed_addr: scratch.seed[0],
            gdf_origin: region.min.map(|m| m as f32 * voxel),
            gdf_voxel: voxel,
            dims: region.dims(),
            job_count: jobs.job_count,
            job_base: 0,
            block: splat_block(voxel),
        });
        cx.dispatch(jobs.job_count, SPLAT_CELL_SLICES, SPLAT_DESC_SLICES)
    }

    fn record_finish(&self, cx: &mut PassContext, scratch: &Scratch, level: usize, region: CellBox, write: CellBox, voxel: f32) -> Result<()> {
        let dims = region.dims();
        let cells = dims.iter().product::<u32>();
        let cell_groups = cells.div_ceil(WG);

        // Jump-flood: jumps from next_pow2(max_dim)/2 down to 1, ping-ponging A<->B.
        let [seed_a, seed_b] = scratch.seed;
        let max_dim = *dims.iter().max().unwrap();
        let n_steps = 32 - (max_dim - 1).leading_zeros() as usize; // ceil(log2(max_dim))
        cx.bind_pipeline(self.jfa_step_pipeline);
        for i in 0..n_steps {
            let jump = 1i32 << (n_steps - 1 - i);
            let (src, dst) = if i % 2 == 0 { (seed_a, seed_b) } else { (seed_b, seed_a) };
            cx.push(&JfaStepPush { src_addr: src, dst_addr: dst, dims, total_cells: cells, step: jump });
            cx.dispatch(cell_groups, 1, 1)?;
        }

        let final_seed = if n_steps % 2 == 1 { seed_b } else { seed_a };
        cx.bind_pipeline(self.jfa_resolve_pipeline);
        cx.push(&JfaEndsPush { gdf_addr: scratch.field, seed_addr: final_seed, dims, total_cells: cells, gdf_voxel: voxel });
        cx.dispatch(cell_groups, 1, 1)?;

        let out = cx.write(self.levels[level].image);
        cx.bind_pipeline(self.convert_pipeline);
        cx.push(&ToTexPush {
            gdf_addr: scratch.field,
            dims,
            total: cells,
            region_min: region.min,
            tex_dim: CLIP_DIM,
            write_min: write.min,
            _pad0: 0,
            write_max: write.max,
            gdf_out: out.0,
        });
        cx.dispatch(cell_groups, 1, 1)
    }

    fn shader_path(name: &str) -> String {
        let exe = std::env::current_exe().expect("current_exe");
        let dir = exe.parent().expect("exe parent");
        dir.join("build").join("BnanR-Sample-Shaders").join(name).to_string_lossy().into_owned()
    }

    fn compute(gpu: &gpuapi::Device, shader: &str, bindings: &[ShaderBinding]) -> Result<PipelineHandle> {
        let code = std::fs::read(Self::shader_path(shader))?;
        gpu.create_compute_pipeline(&ComputePipelineDesc { shader: Shader::spirv(&code), bindings, name: shader })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const V: f32 = 0.1;

    #[test]
    fn first_build_and_big_jumps_are_whole() {
        let w = Window { min: [0; 3], voxel: V };
        assert_eq!(update_boxes(None, w), vec![w.whole()]);
        let far = Window { min: [CLIP_DIM as i32, 0, 0], voxel: V };
        assert_eq!(update_boxes(Some(w), far), vec![far.whole()]);
        assert!(update_boxes(Some(w), w).is_empty());
    }

    #[test]
    fn moving_exposes_one_slab_per_axis() {
        let old = Window { min: [0, 0, 0], voxel: V };
        let new = Window { min: [16, 0, -32], voxel: V };
        let boxes = update_boxes(Some(old), new);
        assert_eq!(boxes, vec![
            CellBox { min: [128, 0, -32], max: [144, 128, 96] },
            CellBox { min: [16, 0, -32], max: [144, 128, 0] },
        ]);
    }

    #[test]
    fn window_snaps_to_steps_around_camera() {
        let w = Window::around(Vector3::new(0.79, 0.0, -0.81), V);
        assert_eq!(w.min, [-64, -64, -80]);
        assert_eq!(w.min.map(|m| m.rem_euclid(SNAP_CELLS)), [0; 3]);
    }
}
