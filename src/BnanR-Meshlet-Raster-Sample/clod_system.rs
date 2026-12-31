// Cluster-LOD rasterizer. Algorithm adapted from NVIDIA vk_lod_clusters (Apache 2.0).

use std::collections::{HashMap, HashSet};
use std::mem::{align_of, offset_of, size_of};
use std::sync::Arc;

use anyhow::*;
use cgmath::{InnerSpace, Matrix4, SquareMatrix, Vector3, Vector4};
use futures_util::future::{join, join_all};

use BnanR::foundation::ecs::registry::register_component;
use BnanR::foundation::ecs::world::World;
use BnanR::foundation::sync::{ArcMut, make_arcmut};
use BnanR::foundation::executor::Executor;
use BnanR::foundation::jobs::Res;
use BnanR::platform::gpuapi::api::*;
use BnanR::platform::gpuapi;
use BnanR::platform::gpuapi::FRAMES_IN_FLIGHT;
use BnanR::render::context::Context;
use BnanR::render::frame_graph::{self, Attachment, BufferId, BufferSetId, ImageDesc, ImageId, ImageStreamId, Pass, PassContext};
use BnanR::render::streaming::image_stream_provider;
use BnanR::render::mesh_streaming::{BnanMeshGroupKey, BnanMeshGroupResidency, BnanMeshGroupStream, GroupLoader};
use BnanR::render::streaming::{BnanStagingRing, BnanStreamGroupPatch, BnanStreamingArena, BnanStreamingPool};
use BnanR::render::texture::{bpk_image_format, BnanTextureKey, BnanTextureMip, BnanTextureSeed, BnanTextureSource, BnanTextureStream};
use BnanR::resource::bpk::{group_mesh_files, group_sdf_files, BnanClusterMeshGeometryHeader, BpkSceneHeader};
use BnanR::resource::io::BpkReader;
use BnanR::resource::sdf::ClusterSdfDesc;
use BnanR::resource::clod_shaderio::{
    AABBox, Cluster, Geometry, Group, GroupStorageObject, Node, TraversalMetric,
};
use BnanR::scene::camera::BnanCamera;

use crate::camera_controller::FlyCamera;

use crate::gdf_system::SplatJob;
use crate::game_object::{
    AlbedoComponent, DiffuseComponent, EmissiveComponent, LightComponent, MeshComponent,
    NormalComponent, RoughMetalComponent, TransformComponent,
};

// Device-independent free-VRAM headroom each streaming pool keeps on the device-local heap.
// Pools defer/evict rather than dip below their line. Driven by real free VRAM (no residency cap,
// no per-scene tuning) — but SPLIT BY PRIORITY so geometry beats AO when VRAM is tight:
//
//   geometry (mesh) + textures keep a SMALL line  → they get first claim on free VRAM.
//   SDF (AO-only)   keeps a LARGE line            → it stops/evicts its (huge, ~50× bigger) blobs
//                                                    first, leaving a cushion mesh can grow into.
//
// Without the split both pools target the same line; SDF accumulates, pins free VRAM at that line,
// and mesh — preparing first but only able to evict its own tiny groups — can never get headroom
// to stream finer geometry LODs. The relative ordering is the fix; it's a fixed policy
// (geometry > AO), identical on every device/scene, not a tuned cap.
const MESH_FREE_HEADROOM: u64 = 768 * 1024 * 1024;            // 768 MiB — geometry priority
const TEX_FREE_HEADROOM:  u64 = 768 * 1024 * 1024;            // 768 MiB — textures priority
// SDF storage is fully STATIC: the splat is driven by the instance×finest-group job list and
// reads per-group device buffers uploaded once at startup (decoupled from cluster-LOD
// traversal — see project_sdf_ao_decouple). There is no SDF streaming machinery at all.

const DEPTH_FORMAT: Format = Format::D32Sfloat;
const MAX_TRAVERSAL_INFOS: u32 = 1u32 << 20;
pub const MAX_RENDER_CLUSTERS: u32 = 1u32 << 18;
const MAX_STREAMING_LOAD_REQUESTS: u32 = 1u32 << 16;
// Preallocated host staging for all streaming uploads; holds several of the largest texture tiers
// (~85 MiB for a 4K full mip chain).
const STAGING_RING_BYTES: u64 = 256 << 20;
const TRAVERSAL_RUN_WGS:   u32 = 1;
const WG_TRAVERSAL_INIT:   u32 = 64;
const LOD_PIXEL_ERROR:     f32 = 1.0;
const DEFAULT_VIEWPORT_H:  f32 = 720.0;
const SENTINEL_ORIGINAL_GROUP: u32 = 0xFFFF_FFFF;

const GROUP_HEADER_SIZE:   u32 = 32;
const CLUSTER_HEADER_SIZE: u32 = 12;
const MAX_VERTS_PER_SUB:   usize = 64;
const MAX_TRIS_PER_SUB:    usize = 124;

pub fn init_component_registry() {
    register_component::<TransformComponent>("TransformComponent");
    register_component::<MeshComponent>("MeshComponent");
    register_component::<DiffuseComponent>("DiffuseComponent");
    register_component::<EmissiveComponent>("EmissiveComponent");
    register_component::<AlbedoComponent>("AlbedoComponent");
    register_component::<NormalComponent>("NormalComponent");
    register_component::<RoughMetalComponent>("RoughMetalComponent");
    register_component::<LightComponent>("LightComponent");
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FrameUbo {
    projection:     [[f32; 4]; 4],
    view:           [[f32; 4]; 4],
    view_proj:      [[f32; 4]; 4],
    inv_view:       [[f32; 4]; 4],
    frustum_planes: [[f32; 4]; 6],
    view_pos:       [f32; 4],
    viewport:       [f32; 2],
    _pad_view:      [f32; 2],
    light_dir:      [f32; 4],
    light_color:    [f32; 4],
    frame_index:    u32,
    light_count:    u32,
    lights_addr:    [u32; 2],   // GpuLight buffer BDA (lo, hi)
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SceneBuildingGpu {
    traversal_view_matrix:        [[f32; 4]; 4],
    traversal_view_proj:          [[f32; 4]; 4],
    num_geometries:               u32,
    num_render_instances:         u32,
    max_render_clusters:          u32,
    max_traversal_infos:          u32,
    error_over_distance_threshold: f32,
    _pad_thresh0:                 f32,
    _pad_thresh1:                 f32,
    _pad_thresh2:                 f32,
    render_cluster_counter:       u32,
    traversal_task_counter:       i32,
    traversal_info_read_counter:  u32,
    traversal_info_write_counter: u32,
    traversal_node_infos:         u64,
    render_cluster_infos:         u64,
    indirect_x: u32,
    indirect_y: u32,
    indirect_z: u32,
    num_rendered_clusters: u32,
    _pad_indirect: u32,

    streaming_load_request_counter: u32,
    max_streaming_load_requests:    u32,
    _pad_streaming0:                u32,
    streaming_load_requests_ref:    u64,

    // ---- visibility-buffer cull (mirror GLSL SceneBuilding tail) ----
    cluster_visible_mask:    u64,
    visible_cluster_infos:   u64,
    visible_cluster_counter: u32,
    _pad_vis0:               u32,
    visible_x:               u32,
    visible_y:               u32,
    visible_z:               u32,
    _pad_vis1:               u32,
}
const INDIRECT_DRAW_VISIBLE_OFFSET: u64 = std::mem::offset_of!(SceneBuildingGpu, visible_x) as u64;
const INDIRECT_DRAW_OFFSET: u64 = 192;
const _: () = assert!(std::mem::offset_of!(SceneBuildingGpu, indirect_x) as u64 == INDIRECT_DRAW_OFFSET);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ReadbackGpu {
    num_render_clusters:         u32,
    num_traversal_tasks:         u32,
    num_rendered_clusters:       u32,
    num_streaming_load_requests: u32,
    num_rendered_triangles:      u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct StreamingLoadRequestGpu {
    pub geometry_id: u32,
    pub group_id:    u32,
}
const _: () = assert!(std::mem::size_of::<StreamingLoadRequestGpu>() == 8);

// One GPU address-table patch (mirror of `Patch` in clod-stream-patch.comp): write `table_addr[slot] =
// value`. 24 B; the patch compute pass applies a host-filled array of these.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct StreamPatchGpu {
    table_addr: u64,
    value:      u64,
    slot:       u32,
    _pad:       u32,
}
const _: () = assert!(std::mem::size_of::<StreamPatchGpu>() == 24);

// Push constants for clod-stream-patch.comp.
#[repr(C)]
#[derive(Clone, Copy)]
struct StreamPatchPush {
    patches_addr: u64,
    count:        u32,
    _pad:         u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RenderInstanceGpu {
    world_matrix: [[f32; 4]; 4],
    geometry_id:  u32,
    diffuse_idx:  u32,
    normal_idx:   u32,
    rough_metal_idx: u32,
    _tex_pad:     u32,
    transparent:  u32,
    emissive:     [f32; 3],
    albedo:       [f32; 3],
    _pad:         u32,
}

// Punctual light for GPU consumption (surfel integrate). Scalar layout; mirror in surfel.glsl.
#[repr(C)]
#[derive(Clone, Copy)]
struct GpuLight {
    position:  [f32; 3],
    kind:      u32,        // 0 = point, 1 = spot, 2 = directional
    color:     [f32; 3],
    _p0:       f32,
    direction: [f32; 3],
    _p1:       f32,
    atten:     [f32; 3],   // constant, linear, quadratic
    _p2:       f32,
}

const NO_TEX: u32 = 0xFFFF_FFFFu32;

// clod-build-setup.comp ops.
const SETUP_TRAVERSAL_RUN: u32 = 1;
const SETUP_DRAW: u32 = 2;

// Matches GLSL STREAMING_INVALID_ADDRESS_START
const STREAMING_INVALID_ADDRESS_START: u64 = 1u64 << 63;

struct Instance {
    model: Matrix4<f32>,
    geometry_index: u32,
    diffuse_idx: u32,
    normal_idx:  u32,
    rough_metal_idx: u32,
    transparent: bool,
    emissive:    [f32; 3],
    albedo:      [f32; 3],
}

/// Push data shared by every clod pipeline. `mode` is the shader's own push field (build-setup op,
/// raster mode); the rest are heap slots the pipelines read their set-0 bindings from.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ClodPush {
    mode: u32,
    frame_ubo: u32,
    readback: u32,
    geometries: u32,
    instances: u32,
    build: u32,
    ao: u32,
    ao_sampler: u32,
}

const BND_FRAME_UBO: u32 = 0;
const BND_READBACK: u32 = 1;
const BND_GEOMETRIES: u32 = 2;
const BND_INSTANCES: u32 = 3;
const BND_BUILDING: u32 = 4;
const BND_TEXTURES: u32 = 5;
const BND_TEXTURE_SAMPLER: u32 = 6;
const BND_AO: u32 = 15;

fn push_binding(binding: u32, kind: BindingKind, push_offset: usize) -> ShaderBinding {
    ShaderBinding {
        set: 0, binding, count: 1, kind,
        source: BindingSource::PushIndex { push_offset: push_offset as u32, sampler_push_offset: None },
    }
}

fn frame_ubo_binding() -> ShaderBinding { push_binding(BND_FRAME_UBO, BindingKind::UniformBuffer, offset_of!(ClodPush, frame_ubo)) }
fn readback_binding() -> ShaderBinding { push_binding(BND_READBACK, BindingKind::StorageBuffer, offset_of!(ClodPush, readback)) }
fn geometries_binding() -> ShaderBinding { push_binding(BND_GEOMETRIES, BindingKind::StorageBuffer, offset_of!(ClodPush, geometries)) }
fn instances_binding() -> ShaderBinding { push_binding(BND_INSTANCES, BindingKind::StorageBuffer, offset_of!(ClodPush, instances)) }
fn build_binding() -> ShaderBinding { push_binding(BND_BUILDING, BindingKind::StorageBuffer, offset_of!(ClodPush, build)) }


pub struct ClodSystem {
    gpu: Arc<gpuapi::Device>,

    /// Static scene buffers, destroyed with the system.
    owned_buffers: Vec<BufferHandle>,
    geometries_slots: [ResourceIndex; FRAMES_IN_FLIGHT],
    stream_tables: Vec<BufferId>,
    patch_queues: [Vec<BnanStreamGroupPatch>; FRAMES_IN_FLIGHT],
    instances_address: u64,
    instances_slot: ResourceIndex,
    lights_address: u64,
    light_count: u32,

    frame_ubo: BufferId,
    build_ssbo: BufferId,
    readback: BufferId,
    traversal_q: BufferId,
    cluster_list: BufferId,
    visible_list: BufferId,
    pub visible_mask: BufferId,
    load_requests: BufferId,
    textures: ImageStreamId,
    mesh_groups: BufferSetId,
    pub vis_buffer: ImageId,
    pub vis_depth: ImageId,
    msaa_color: ImageId,
    msaa_depth: ImageId,

    // Texture mip-tier streaming, one pool over all 4 categories (Key=(cat,slot)).
    // Owns tier images + heap rebinds; QFOT to graphics via the graph's
    // streams_in/out. ArcMut so main.rs can wire it into the pass providers.
    tex_pool: ArcMut<BnanStreamingPool<BnanTextureStream>>,
    texture_seed: Option<BnanTextureSeed>,

    pipe_setup: PipelineHandle,
    pipe_init: PipelineHandle,
    pipe_run: PipelineHandle,
    // GPU streaming address-table patch (replaces the host vkCmdUpdateBuffer that raced across frames).
    pipe_stream_patch: PipelineHandle,
    // Reused scratch so collecting patches doesn't allocate each frame.
    stream_patch_scratch: Vec<BnanStreamGroupPatch>,
    pipe_vis: PipelineHandle,
    pipe_lighting: PipelineHandle,
    pipe_transparent: PipelineHandle,

    num_instances: u32,
    num_geometries: u32,

    // Per-slot world positions of referencing instances. Drives view-independent
    // proximity demand so rotation alone never triggers reloads.
    slot_instance_positions: [Vec<Vec<Vector3<f32>>>; 3],
    texture_sampler: SamplerIndex,
    ao_sampler: SamplerIndex,

    pending_sb: SceneBuildingGpu,
    // Pinned coarsest groups are seeded resident at startup; finer groups arrive via GPU
    // feedback -> `request` -> `prepare`/`record`, publishing the group address into
    // `streaming_group_addresses`. Plain field: `ClodSystem` lives behind a Mutex.
    mesh_pool: BnanStreamingPool<BnanMeshGroupStream>,

    // Static SDF storage: one device-local buffer per finest-LOD group (in `owned_buffers`).
    // `sdf_geometry_tables` holds each geometry's SDF address table so the splat shader can index
    // by geometry_id.
    sdf_geometry_tables_address: u64,

    // Static SDF-splat job list (instance × finest-group), independent of the rasterizer.
    splat_jobs: Vec<SplatJob>,

    // Debug freeze: holds traversal view/view_proj/threshold at their last live
    // value so the cluster set stops changing while the raster camera moves.
    freeze_traversal: bool,
    frozen_view:      [[f32; 4]; 4],
    frozen_view_proj: [[f32; 4]; 4],
    frozen_threshold: f32,
}

struct ClodGeometryAssets {
    header: BnanClusterMeshGeometryHeader,
    group_bytes: Vec<Vec<u8>>,
    sdf_blobs: Vec<(Vec<u8>, Option<(Vector3<f32>, Vector3<f32>)>)>,
}

pub struct ClodAssets {
    reader: Arc<BpkReader>,
    scene: BpkSceneHeader,
    geometries: Vec<ClodGeometryAssets>,
    tex_sources: Vec<Vec<BnanTextureSource>>,
    coarsest: HashMap<BnanTextureKey, Vec<u8>>,
}

impl ClodAssets {
    pub async fn load(executor: Arc<Executor>, scene_bpk_path: String) -> Result<Self> {
        init_component_registry();

        let reader = Arc::new(BpkReader::open(&scene_bpk_path)?);
        let root = {
            let roots = reader.toc().scene_roots();
            let [root] = roots[..] else { bail!("{scene_bpk_path}: expected exactly one scene, found {roots:?}") };
            root.to_string()
        };
        let span = reader.span(&[format!("{root}/scene.meta")])?;
        let scene = executor.cpu(move || span.load_scene(&root)).await?;

        let headers = join_all(scene.meshes.iter().map(|mesh_path| {
            let (span, path) = (reader.span(&[format!("{mesh_path}/mesh.meta")]), mesh_path.clone());
            let executor = executor.clone();
            async move { executor.cpu(move || span?.load_mesh_geometry_header(&path)).await }
        })).await.into_iter().collect::<Result<Vec<_>>>()?;

        let geometries = join_all(scene.meshes.iter().zip(headers)
            .map(|(mesh_path, header)| Self::load_geometry(&executor, &reader, mesh_path, header)));
        let textures = async {
            let categories = [&scene.diffuse_textures, &scene.normal_textures, &scene.rough_metal_textures];
            let tex_sources = categories.iter()
                .map(|paths| paths.iter().map(|p| ClodSystem::load_texture_source(&reader, p)).collect::<Result<Vec<_>>>())
                .collect::<Result<Vec<_>>>()?;
            let coarsest = BnanTextureStream::decode_coarsest(&executor, &tex_sources).await?;
            Ok((tex_sources, coarsest))
        };
        let (geometries, textures) = join(geometries, textures).await;
        let geometries = geometries.into_iter().collect::<Result<Vec<_>>>()?;
        let (tex_sources, coarsest) = textures?;
        Ok(Self { reader, scene, geometries, tex_sources, coarsest })
    }

    async fn load_geometry(executor: &Executor, reader: &BpkReader, mesh_path: &str, header: BnanClusterMeshGeometryHeader) -> Result<ClodGeometryAssets> {
        let group_count = header.group_count as usize;
        let sdf_lod = &header.lod_levels[0];
        let last_lod = header.lod_levels.last().unwrap();
        let pinned = last_lod.group_offset as usize..(last_lod.group_offset + last_lod.group_count) as usize;
        let finest = sdf_lod.group_offset as usize..(sdf_lod.group_offset + sdf_lod.group_count) as usize;
        let group_path = |gi: usize| format!("{}/groups/group{}", mesh_path, gi);

        let mut packed = Vec::with_capacity(pinned.len());
        for gi in pinned {
            let (span, path) = (reader.span(&group_mesh_files(&group_path(gi)))?, group_path(gi));
            packed.push(executor.cpu(move || Ok((gi, ClodSystem::pack_group(&span.load_group_mesh(&path)?).0))));
        }
        let mut baked = Vec::new();
        for gi in finest.filter(|&gi| reader.toc().contains(&format!("{}/sdf.descs", group_path(gi)))) {
            let (span, path) = (reader.span(&group_sdf_files(&group_path(gi)))?, group_path(gi));
            baked.push(executor.cpu(move || {
                let sdfs = span.load_group_sdf(&path)?;
                Ok((gi, (sdfs.to_gpu_blob(), ClodSystem::sdf_local_bounds(&sdfs.descs))))
            }));
        }
        let (packed, baked) = join(join_all(packed), join_all(baked)).await;

        let mut group_bytes = vec![Vec::new(); group_count];
        for result in packed {
            let (gi, bytes) = result?;
            group_bytes[gi] = bytes;
        }
        let mut sdf_blobs = vec![(Vec::new(), None); group_count];
        for result in baked {
            let (gi, sdf) = result?;
            sdf_blobs[gi] = sdf;
        }
        Ok(ClodGeometryAssets { header, group_bytes, sdf_blobs })
    }
}

impl ClodSystem {
    pub fn new(ctx: &mut Context, scene_path: String) -> Result<Res<ClodSystem>> {
        let executor = ctx.executor().clone();
        let assets = ctx.load(ClodAssets::load(executor.clone(), scene_path))?;
        let (color_format, msaa_samples) = (ctx.swapchain_format(), ctx.gpu().info().limits.max_samples);
        ctx.system(|ctx| Self::build(ctx, assets, color_format, DEPTH_FORMAT, msaa_samples, executor))
    }

    fn build(
        ctx: &mut Context,
        assets: ClodAssets,
        color_format: Format,
        depth_format: Format,
        msaa_samples: SampleCount,
        executor: Arc<Executor>,
    ) -> Result<Self> {
        let gpu = ctx.gpu().clone();
        let ClodAssets { reader, scene, geometries, tex_sources, coarsest } = assets;

        // Shared per-object streaming arena. Pinned coarsest groups are allocated
        // from it here and seeded resident into `mesh_pool` below; runtime finer
        // groups allocate from the same arena via the pool's `prepare`.
        let mesh_arena = BnanStreamingArena::new(gpu.clone())?;
        // Shared by mesh and texture streaming; a full ring defers uploads to later frames.
        let staging_ring = Arc::new(BnanStagingRing::new(gpu.clone(), STAGING_RING_BYTES)?);
        let mut seed_residencies: Vec<(BnanMeshGroupKey, BnanMeshGroupResidency)> = Vec::new();

        let mut upload = UploadBatch::new(&gpu)?;
        let mut sdf_table_addrs: Vec<u64> = Vec::with_capacity(scene.meshes.len());
        let mut geometries_gpu: Vec<Geometry> = Vec::with_capacity(scene.meshes.len());

        // Per-geometry finest-LOD group range `(start, count)`. These groups' SDF blobs are
        // seeded permanently resident (below), so the SDF gdf splat is driven from a STATIC
        // instance×finest-group job list — independent of the rasterizer's cluster-LOD cut.
        let mut sdf_groups_per_geom: Vec<(u32, u32)> = Vec::with_capacity(scene.meshes.len());
        // Local-space bounds of each finest group's baked SDF volumes, parallel to the range above.
        let mut sdf_group_bounds: Vec<Vec<Option<(Vector3<f32>, Vector3<f32>)>>> = Vec::with_capacity(scene.meshes.len());
        // Per-geometry local-space AABB (union of all LOD node bboxes), for the emitter lights.
        let mut geom_local_bbox: Vec<(Vector3<f32>, Vector3<f32>)> = Vec::with_capacity(scene.meshes.len());
        let mut total_sdf_seed_bytes: u64 = 0;

        let mut table_copies: Vec<[BufferHandle; FRAMES_IN_FLIGHT]> = Vec::with_capacity(scene.meshes.len());

        for (geometry_index, geometry) in geometries.into_iter().enumerate() {
            let ClodGeometryAssets { header, group_bytes: group_bytes_all, sdf_blobs: sdf_all } = geometry;

            let group_count = header.group_count as usize;

            // The SDF field is built from the FINEST LOD only: any decimated LOD's SDF
            // zero-surface bulges past the real geometry, and mixing LOD levels across
            // geometries made overlapping hulls flicker as the gdf recomposed. Only
            // this range's blobs are materialized — converting every LOD's blob held
            // gigabytes of host RAM for nothing.
            let sdf_lod = &header.lod_levels[0];
            let sdf_start = sdf_lod.group_offset as usize;
            let sdf_end   = (sdf_lod.group_offset + sdf_lod.group_count) as usize;

            let last_lod = header.lod_levels.last().unwrap();
            let coarsest_start = last_lod.group_offset as usize;
            let coarsest_end   = (last_lod.group_offset + last_lod.group_count) as usize;

            sdf_groups_per_geom.push((sdf_start as u32, (sdf_end - sdf_start) as u32));
            sdf_group_bounds.push(sdf_all[sdf_start..sdf_end].iter().map(|(_, b)| *b).collect());

            let mut blo = Vector3::new(f32::MAX, f32::MAX, f32::MAX);
            let mut bhi = Vector3::new(f32::MIN, f32::MIN, f32::MIN);
            for bb in &header.lod_nodes_bboxes {
                blo = Vector3::new(blo.x.min(bb.low.x), blo.y.min(bb.low.y), blo.z.min(bb.low.z));
                bhi = Vector3::new(bhi.x.max(bb.high.x), bhi.y.max(bb.high.y), bhi.z.max(bb.high.z));
            }
            geom_local_bbox.push((blo, bhi));

            // Pinned coarsest-LOD groups: each gets its own buffer from the shared mesh arena (the
            // same path runtime streaming uses), uploaded now and seeded resident below so GPU
            // feedback never re-requests it. Its address goes into both the pinned
            // `preloaded_groups` table and the dynamic `streaming_group_addresses` table.
            let mut group_addrs_init: Vec<u64> = vec![0u64; group_count];
            let mut streaming_group_addrs: Vec<u64> = vec![STREAMING_INVALID_ADDRESS_START; group_count];
            let mut sdf_addrs: Vec<u64> = vec![STREAMING_INVALID_ADDRESS_START; group_count];
            for gi in coarsest_start..coarsest_end {
                let bytes = &group_bytes_all[gi];
                let buffer = mesh_arena.alloc(bytes.len() as u64, "mesh-group")?;
                let address = gpu.buffer_device_address(buffer)?;
                upload.copy_into(bytes, buffer)?;
                group_addrs_init[gi]      = address;
                streaming_group_addrs[gi] = address;
                seed_residencies.push(((geometry_index as u32, gi as u32), BnanMeshGroupResidency { buffer, address }));
            }

            // Upload the finest-LOD SDF blobs into their own static device buffers, publishing
            // each address into the sdf table so the splat can dereference it.
            for gi in sdf_start..sdf_end {
                let blob = &sdf_all[gi].0;
                let buffer = upload.buffer(blob, BufferUsage::STORAGE, "sdf-group")?;
                sdf_addrs[gi] = gpu.buffer_device_address(buffer)?;
                total_sdf_seed_bytes += blob.len() as u64;
            }

            let low_detail_group_id = header.lod_levels.last().unwrap().group_offset;
            let nodes = upload.buffer(Self::struct_slice_bytes(&header.lod_nodes), BufferUsage::STORAGE, "lod-nodes")?;
            let nodes_bboxes = upload.buffer(Self::struct_slice_bytes(&header.lod_nodes_bboxes), BufferUsage::STORAGE, "lod-node-bboxes")?;
            let lod_levels = upload.buffer(Self::struct_slice_bytes(&header.lod_levels), BufferUsage::STORAGE, "lod-levels")?;
            let group_addrs = upload.buffer(Self::struct_slice_bytes(&group_addrs_init), BufferUsage::STORAGE, "preloaded-groups")?;
            let copies = (0..FRAMES_IN_FLIGHT)
                .map(|_| upload.buffer(Self::struct_slice_bytes(&streaming_group_addrs), BufferUsage::STORAGE, "streaming-group-addresses"))
                .collect::<Result<Vec<_>>>()?;
            table_copies.push(copies.try_into().unwrap());

            // SDF per-group address table (parallel to streaming_group_addresses).
            let sdf_table = upload.buffer(Self::struct_slice_bytes(&sdf_addrs), BufferUsage::STORAGE, "sdf-group-addresses")?;
            sdf_table_addrs.push(gpu.buffer_device_address(sdf_table)?);

            geometries_gpu.push(Geometry {
                instance_offset: 0,
                instance_count: 0,
                lod_levels_count: header.lod_levels.len() as u8,
                cached_blas_lod_level: 0,
                low_detail_triangles: 0,
                low_detail_group_id,
                low_detail_blas_address: 0,
                cached_blas_address: 0,
                bbox: header.bbox,
                lod_levels_rw_ref: gpu.buffer_device_address(lod_levels)?,
                nodes_ro_ref: gpu.buffer_device_address(nodes)?,
                nodes_bboxes_ro_ref: gpu.buffer_device_address(nodes_bboxes)?,
                streaming_group_addresses_rw_ref: 0,
                preloaded_groups_ro_ref: gpu.buffer_device_address(group_addrs)?,
                preloaded_cluster_clas_addresses_ro_ref: 0,
                preloaded_cluster_clas_sizes_ro_ref: 0,
            });
        }
        eprintln!("[sdf] seeded SDF field from finest LOD: {} MiB resident", total_sdf_seed_bytes / (1024 * 1024));

        let instances = Self::build_instances(&scene.world);

        // Texture sources (CPU mip pyramids); tier images are owned by `tex_pool`.
        let tex_counts = [tex_sources[0].len(), tex_sources[1].len(), tex_sources[2].len()];

        // Per-(cat, slot) instance-position lists. Translation = model_matrix column 3.
        let mut slot_instance_positions: [Vec<Vec<Vector3<f32>>>; 3] = Default::default();
        for (cat, positions) in slot_instance_positions.iter_mut().enumerate() {
            positions.resize_with(tex_counts[cat], Vec::new);
        }
        for inst in &instances {
            let pos = Vector3::new(inst.model.w.x, inst.model.w.y, inst.model.w.z);
            for (cat, idx) in [inst.diffuse_idx, inst.normal_idx, inst.rough_metal_idx].into_iter().enumerate() {
                if idx != NO_TEX && (idx as usize) < slot_instance_positions[cat].len() {
                    slot_instance_positions[cat][idx as usize].push(pos);
                }
            }
        }

        // ---- texture streaming pool ----
        // Preload every slot's coarsest mip and seed those as the always-resident base tiers.
        let mut stream = BnanTextureStream::new(gpu.clone(), staging_ring.clone(), tex_sources, FRAMES_IN_FLIGHT as u64, executor.clone())?;
        let (initial, texture_seed) = stream.build_initial(coarsest)?;
        // Instances reference textures by heap slot; slots without data read as NO_TEX.
        let heap_slot = |cat: u32, idx: u32| -> u32 {
            if idx == NO_TEX { return NO_TEX; }
            stream.heap_index((cat, idx)).map_or(NO_TEX, |r| r.0)
        };
        let instances_gpu: Vec<RenderInstanceGpu> = instances.iter().map(|inst| RenderInstanceGpu {
            world_matrix: Self::mat4_to_arr(inst.model),
            geometry_id: inst.geometry_index,
            diffuse_idx: heap_slot(0, inst.diffuse_idx),
            normal_idx:  heap_slot(1, inst.normal_idx),
            rough_metal_idx: heap_slot(2, inst.rough_metal_idx),
            _tex_pad:    0,
            transparent: inst.transparent as u32,
            emissive: inst.emissive,
            albedo: inst.albedo,
            _pad: 0,
        }).collect();
        let tex_pool = {
            let mut pool = BnanStreamingPool::new(stream, TEX_FREE_HEADROOM, staging_ring.clone());
            pool.set_evictable(false); // textures keep seeded base tiers; defer-only, no eviction
            for (key, residency) in initial {
                pool.seed_resident(key, residency);
            }
            if let Some(seed) = &texture_seed {
                pool.publish_stream_images(0, seed.images());
            }
            make_arcmut(pool)
        };

        let mut geometries_buffers = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for slot in 0..FRAMES_IN_FLIGHT {
            let mut per_slot = geometries_gpu.clone();
            for (geometry, copies) in per_slot.iter_mut().zip(&table_copies) {
                geometry.streaming_group_addresses_rw_ref = gpu.buffer_device_address(copies[slot])?;
            }
            geometries_buffers.push(upload.buffer(Self::struct_slice_bytes(&per_slot), BufferUsage::STORAGE, "geometries")?);
        }
        let instances_buffer = upload.buffer(Self::struct_slice_bytes(&instances_gpu), BufferUsage::STORAGE, "instances")?;

        // Punctual lights extracted from the scene. Keep at least one entry so the buffer is
        // non-empty; light_count gates the shader loop.
        let mut lights_gpu = Self::build_lights(&scene.world);
        lights_gpu.extend(Self::build_emitters(&instances, &geom_local_bbox));
        let light_count = lights_gpu.len() as u32;
        if lights_gpu.is_empty() {
            lights_gpu.push(GpuLight {
                position: [0.0; 3], kind: 0xFFFF_FFFF, color: [0.0; 3], _p0: 0.0,
                direction: [0.0; 3], _p1: 0.0, atten: [1.0, 0.0, 0.0], _p2: 0.0,
            });
        }
        eprintln!("[clod] {} punctual lights extracted", light_count);
        let lights_buffer = upload.buffer(Self::struct_slice_bytes(&lights_gpu), BufferUsage::STORAGE, "lights")?;

        // Static SDF-splat job list: one (instance, finest-group) per resident SDF blob, so the
        // splat is independent of what the rasterizer draws. A dummy keeps it non-empty.
        let mut splat_jobs: Vec<SplatJob> = Vec::new();
        for (i, inst) in instances.iter().enumerate() {
            let geometry = inst.geometry_index as usize;
            let (start, _) = sdf_groups_per_geom[geometry];
            for (k, bounds) in sdf_group_bounds[geometry].iter().enumerate() {
                let Some((lo, hi)) = *bounds else { continue };
                let (min, max) = Self::world_bounds(&inst.model, lo, hi);
                splat_jobs.push(SplatJob { instance_id: i as u32, group_index: start + k as u32, min, max });
            }
        }

        // One u64 per geometry: the address of that geometry's SDF address table, indexed by
        // RenderInstance.geometry_id in the splat shader.
        let sdf_geometry_tables = upload.buffer(Self::struct_slice_bytes(&sdf_table_addrs), BufferUsage::STORAGE, "sdf-geometry-tables")?;

        let owned_buffers = upload.submit_and_wait()?;

        let stream_tables = table_copies.iter().enumerate()
            .map(|(i, &copies)| ctx.import_per_frame_buffer(&format!("clod-stream-table-{i}"), copies))
            .collect::<Result<Vec<_>>>()?;
        let per_frame = |ctx: &mut Context, name: &str, desc: frame_graph::BufferDesc| ctx.per_frame_buffer(name, desc);
        let traversal_q = per_frame(ctx, "clod-traversal-queue", frame_graph::BufferDesc::new(MAX_TRAVERSAL_INFOS as u64 * 8))?;
        let cluster_list = per_frame(ctx, "clod-cluster-list", frame_graph::BufferDesc::new(MAX_RENDER_CLUSTERS as u64 * 8))?;
        let visible_list = per_frame(ctx, "clod-visible-list", frame_graph::BufferDesc::new(MAX_RENDER_CLUSTERS as u64 * 4))?;
        let visible_mask = per_frame(ctx, "clod-visible-mask", frame_graph::BufferDesc::new(MAX_RENDER_CLUSTERS as u64 / 32 * 4))?;
        let load_requests = per_frame(ctx, "clod-load-requests", frame_graph::BufferDesc::new(MAX_STREAMING_LOAD_REQUESTS as u64 * size_of::<StreamingLoadRequestGpu>() as u64).readback())?;
        let build_ssbo = per_frame(ctx, "clod-scene-building", frame_graph::BufferDesc::new(size_of::<SceneBuildingGpu>() as u64))?;
        let readback = per_frame(ctx, "clod-readback", frame_graph::BufferDesc::new(size_of::<ReadbackGpu>() as u64).readback())?;
        let frame_ubo = per_frame(ctx, "clod-frame-ubo", frame_graph::BufferDesc::new(size_of::<FrameUbo>() as u64).upload().uniform())?;
        let textures = ctx.image_stream("clod-tex", image_stream_provider(&tex_pool.lock().unwrap()));
        let mesh_groups = ctx.buffer_set("clod-mesh-groups");
        let vis_buffer = ctx.image("clod-vis-buffer", ImageDesc::new(Format::R32G32Uint))?;
        let vis_depth = ctx.image("clod-vis-depth", ImageDesc::new(depth_format))?;
        let msaa_color = ctx.image("clod-msaa-color", ImageDesc::new(color_format).msaa(msaa_samples))?;
        let msaa_depth = ctx.image("clod-msaa-depth", ImageDesc::new(depth_format).msaa(msaa_samples))?;

        let storage_slot = |buffer| gpu.create_descriptor(&ResourceDescriptor::StorageBuffer { buffer, offset: 0, size: None });
        let mut geometries_slots = [ResourceIndex(0); FRAMES_IN_FLIGHT];
        for (slot, &buffer) in geometries_slots.iter_mut().zip(&geometries_buffers) {
            *slot = storage_slot(buffer)?;
        }
        let instances_slot = storage_slot(instances_buffer)?;

        let texture_sampler = gpu.create_sampler(&SamplerDesc { max_lod: f32::MAX, ..SamplerDesc::LINEAR_REPEAT })?;
        // Linear-clamp sampler for the full-res AO buffer (screen-space lookup).
        let ao_sampler = gpu.create_sampler(&SamplerDesc { max_lod: 0.0, ..SamplerDesc::LINEAR_CLAMP })?;

        // ---- pipelines ----
        let compute = |name: &str, bindings: &[ShaderBinding]| -> Result<PipelineHandle> {
            let code = std::fs::read(Self::shader_path(&format!("{name}.comp.spv")))?;
            gpu.create_compute_pipeline(&ComputePipelineDesc { shader: Shader::spirv(&code), bindings, name })
        };
        let pipe_setup = compute("clod-build-setup", &[build_binding(), readback_binding()])?;
        let traversal_bindings = [frame_ubo_binding(), geometries_binding(), instances_binding(), build_binding()];
        let pipe_init = compute("clod-traversal-init", &traversal_bindings)?;
        let pipe_run = compute("clod-traversal-run", &traversal_bindings)?;
        let pipe_stream_patch = compute("clod-stream-patch", &[])?;

        let material_bindings = |ao: bool| {
            let mut b = vec![
                frame_ubo_binding(), geometries_binding(), instances_binding(), build_binding(),
                ShaderBinding {
                    set: 0, binding: BND_TEXTURES, count: gpu.resource_heap_capacity(), kind: BindingKind::SampledImage,
                    source: BindingSource::Heap { resource: 0, sampler: None },
                },
                ShaderBinding {
                    set: 0, binding: BND_TEXTURE_SAMPLER, count: 1, kind: BindingKind::Sampler,
                    source: BindingSource::Heap { resource: texture_sampler.0, sampler: None },
                },
            ];
            if ao {
                b.push(ShaderBinding {
                    set: 0, binding: BND_AO, count: 1, kind: BindingKind::CombinedImageSampler,
                    source: BindingSource::PushIndex {
                        push_offset: offset_of!(ClodPush, ao) as u32,
                        sampler_push_offset: Some(offset_of!(ClodPush, ao_sampler) as u32),
                    },
                });
            }
            b
        };
        let mesh_pipeline = |name: &str, mesh: &str, frag: &str, bindings: &[ShaderBinding], color: Format, samples: SampleCount, alpha_to_coverage: bool, compare: CompareOp| -> Result<PipelineHandle> {
            let mesh = std::fs::read(Self::shader_path(mesh))?;
            let frag = std::fs::read(Self::shader_path(frag))?;
            gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
                shaders: GraphicsShaders::Mesh { task: None, mesh: Shader::spirv(&mesh), fragment: Shader::spirv(&frag) },
                bindings,
                color_formats: &[color],
                depth_format: Some(depth_format),
                raster: RasterState::default(),
                depth: Some(DepthState::new(true, true, compare)),
                stencil: None,
                blend: BlendState::default(),
                multisample: MultisampleState { samples, alpha_to_coverage, ..Default::default() },
                dynamic: DynamicStates::empty(),
                viewport_count: 1,
                view_mask: 0,
                name,
            })
        };
        let shading = material_bindings(true);
        // Lighting: MSAA + alpha-to-coverage, opaque, depth GREATER + write.
        let pipe_lighting = mesh_pipeline("clod-lighting", "clod-raster.mesh.spv", "clod-raster.frag.spv", &shading, color_format, msaa_samples, true, CompareOp::Greater)?;
        // Transparent = cutout moss decals drawn in the lighting pass after the opaque. A2C turns
        // alpha into MSAA coverage; GREATER_OR_EQUAL lets coplanar decals win by draw order (no
        // z-fight, no bias) while still writing depth so later decals sort.
        let pipe_transparent = mesh_pipeline("clod-transparent", "clod-raster.mesh.spv", "clod-raster.frag.spv", &shading, color_format, msaa_samples, true, CompareOp::GreaterOrEqual)?;
        // Visibility: single-sample R32G32_UINT cluster IDs + depth.
        let pipe_vis = mesh_pipeline("clod-vis", "clod-vis.mesh.spv", "clod-vis.frag.spv", &material_bindings(false), Format::R32G32Uint, SampleCount::X1, false, CompareOp::Greater)?;

        // Mesh-group streaming pool: per-object buffers, publishing each group's address into the
        // per-geometry `streaming_group_addresses` tables. Seeding the coarsest residencies makes the
        // pool own them and keeps the GPU from ever re-requesting them.
        let mesh_reader = reader.clone();
        let mesh_paths = Arc::new(scene.meshes.clone());
        let loader: GroupLoader = Arc::new(move |(geometry, group)| {
            let reader = mesh_reader.clone();
            let path = format!("{}/groups/group{}", mesh_paths[geometry as usize], group);
            let span = reader.span(&group_mesh_files(&path))?;
            Ok(Self::pack_group(&span.load_group_mesh(&path)?).0)
        });
        let mesh_stream = BnanMeshGroupStream::new(gpu.clone(), mesh_arena, loader, executor.clone())?;
        // Dynamic residency budget: the pool queries real free device memory each frame and
        // defers new uploads when free would drop below MESH_FREE_HEADROOM.
        let mut mesh_pool = BnanStreamingPool::new(mesh_stream, MESH_FREE_HEADROOM, staging_ring.clone());
        for (key, residency) in seed_residencies {
            mesh_pool.seed_resident(key, residency);
        }

        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        Ok(ClodSystem {
            owned_buffers,
            geometries_slots,
            stream_tables,
            patch_queues: Default::default(),
            instances_address: gpu.buffer_device_address(instances_buffer)?,
            instances_slot,
            lights_address: gpu.buffer_device_address(lights_buffer)?,
            light_count,
            frame_ubo,
            build_ssbo,
            readback,
            traversal_q,
            cluster_list,
            visible_list,
            visible_mask,
            load_requests,
            textures,
            mesh_groups,
            vis_buffer,
            vis_depth,
            msaa_color,
            msaa_depth,
            tex_pool,
            texture_seed,
            pipe_setup,
            pipe_init,
            pipe_run,
            pipe_stream_patch,
            stream_patch_scratch: Vec::new(),
            pipe_vis,
            pipe_lighting,
            pipe_transparent,
            num_instances: instances.len() as u32,
            num_geometries: scene.meshes.len() as u32,
            slot_instance_positions,
            texture_sampler,
            ao_sampler,
            pending_sb: SceneBuildingGpu::default(),
            mesh_pool,
            sdf_geometry_tables_address: gpu.buffer_device_address(sdf_geometry_tables)?,
            splat_jobs,
            freeze_traversal: false,
            frozen_view: identity,
            frozen_view_proj: identity,
            frozen_threshold: 0.0,
            gpu,
        })
    }

    pub fn toggle_freeze_traversal(&mut self) -> bool {
        self.freeze_traversal = !self.freeze_traversal;
        self.freeze_traversal
    }

    fn push(&self, cx: &PassContext, mode: u32) -> ClodPush {
        ClodPush {
            mode,
            frame_ubo: cx.buffer(self.frame_ubo).index().0,
            readback: cx.buffer(self.readback).index().0,
            geometries: self.geometries_slots[cx.slot()].0,
            instances: self.instances_slot.0,
            build: cx.buffer(self.build_ssbo).index().0,
            ao: 0,
            ao_sampler: self.ao_sampler.0,
        }
    }

    pub fn feedback_pass(clod: Res<ClodSystem>, camera: Res<FlyCamera>) -> Pass {
        Pass::new("Clod Feedback", move |cx| {
            let mut s = cx.get(clod);
            let frame = cx.frame();
            if frame >= FRAMES_IN_FLIGHT as u64 {
                let feedback = read_clod_feedback(cx.gpu(), cx.buffer(s.readback).buffer, cx.buffer(s.load_requests).buffer)?;
                s.apply_feedback(&feedback);
            }
            let position = cx.get(camera).camera.position;
            s.compute_proximity_demand(position);
            s.tex_pool.lock().unwrap().asset_mut().flush_rebinds(frame);
            Ok(())
        })
    }

    pub fn seed_pass(clod: Res<ClodSystem>) -> Pass {
        Pass::new("Clod Texture Seed", move |cx| {
            let mut s = cx.get(clod);
            let Some(seed) = s.texture_seed.take() else { return Ok(()) };
            ensure!(cx.slot() == 0, "texture seed must record in the first frame");
            seed.record(cx, s.textures)
        })
    }

    pub fn upload_pass(clod: Res<ClodSystem>) -> Pass {
        Pass::new("Clod Upload", move |cx| {
            let mut s = cx.get(clod);
            let (slot, observed, completed) = (cx.slot(), cx.frame(), cx.completed_frame());
            s.prepare_mesh_uploads(slot, observed, completed);
            s.tex_pool.lock().unwrap().prepare(slot, observed, completed)?;
            let textures = s.tex_pool.lock().unwrap().has_work(slot);
            let meshes = s.mesh_pool.has_work(slot);
            if !textures && !meshes {
                return Ok(());
            }
            if textures {
                s.tex_pool.lock().unwrap().record(slot, cx, s.textures)?;
            }
            if meshes {
                s.mesh_pool.record(slot, cx, s.mesh_groups)?;
            }
            Ok(())
        })
    }

    pub fn traversal_pass(clod: Res<ClodSystem>, camera: Res<FlyCamera>) -> Pass {
        Pass::new("Clod Traversal", move |cx| {
            let mut s = cx.write(clod);
            cx.read(s.mesh_groups);
            s.update_uniforms(cx, &cx.get(camera).camera, Vector3::new(-0.4, -1.0, -0.3))?;
            cx.fill(s.traversal_q, 0xFFFF_FFFF)?;
            cx.fill(s.readback, 0)?;
            cx.update(s.build_ssbo, 0, Self::push_bytes(&s.pending_sb))?;
            s.record_stream_patch(cx)?;

            cx.bind_pipeline(s.pipe_init);
            cx.push(&s.push(cx, 0));
            cx.dispatch(s.num_instances.div_ceil(WG_TRAVERSAL_INIT).max(1), 1, 1)?;
            cx.bind_pipeline(s.pipe_setup);
            cx.push(&s.push(cx, SETUP_TRAVERSAL_RUN));
            cx.dispatch(1, 1, 1)?;
            cx.bind_pipeline(s.pipe_run);
            cx.push(&s.push(cx, 0));
            cx.dispatch(TRAVERSAL_RUN_WGS, 1, 1)?;
            cx.bind_pipeline(s.pipe_setup);
            cx.push(&s.push(cx, SETUP_DRAW));
            cx.dispatch(1, 1, 1)
        })
    }

    pub fn visibility_pass(clod: Res<ClodSystem>) -> Pass {
        Pass::new("Clod Visibility", move |cx| {
            let s = cx.read(clod);
            cx.read(s.textures);
            cx.read(s.mesh_groups);
            cx.render(&[Attachment::clear(s.vis_buffer)], Some(Attachment::clear(s.vis_depth)), |cx| {
                cx.bind_pipeline(s.pipe_vis);
                cx.push(&s.push(cx, 0));
                cx.draw_mesh_tasks_indirect(s.build_ssbo, INDIRECT_DRAW_OFFSET, 1, 0)
            })
        })
    }

    pub fn lighting_pass(clod: Res<ClodSystem>, ao: ImageId) -> Pass {
        Pass::new("Clod Lighting", move |cx| {
            let s = cx.read(clod);
            cx.read(s.textures);
            cx.read(s.mesh_groups);
            let ao = cx.read(ao);
            let color = Attachment::clear(s.msaa_color).resolve(cx.backbuffer());
            cx.render(&[color], Some(Attachment::clear(s.msaa_depth)), |cx| {
                for (pipeline, offset, mode) in [(s.pipe_lighting, INDIRECT_DRAW_VISIBLE_OFFSET, 0), (s.pipe_transparent, INDIRECT_DRAW_OFFSET, 1)] {
                    cx.bind_pipeline(pipeline);
                    cx.push(&ClodPush { ao: ao.0, ..s.push(cx, mode) });
                    cx.draw_mesh_tasks_indirect(s.build_ssbo, offset, 1, 0)?;
                }
                Ok(())
            })
        })
    }

    fn update_uniforms(&mut self, cx: &PassContext, camera: &BnanCamera, light_dir: Vector3<f32>) -> Result<()> {
        let fovy = match camera.projection {
            BnanR::scene::camera::Projection::Perspective { fovy, .. } => fovy,
            _ => std::f32::consts::FRAC_PI_2,
        };
        let error_threshold = (fovy * 0.5).tan() * LOD_PIXEL_ERROR / DEFAULT_VIEWPORT_H;

        let proj    = Self::mat4_to_arr(camera.projection_matrix);
        let view    = Self::mat4_to_arr(camera.view_matrix);
        let view_pj = Self::mat4_to_arr(camera.projection_matrix * camera.view_matrix);
        let inv_v   = Self::mat4_to_arr(camera.inverse_view_matrix);
        let mut frustum_planes = [[0.0f32; 4]; 6];
        if let Some(planes) = camera.frustum_planes {
            for (i, p) in planes.iter().enumerate() {
                frustum_planes[i] = [p.x, p.y, p.z, p.w];
            }
        }

        let u = FrameUbo {
            projection: proj,
            view,
            view_proj: view_pj,
            inv_view: inv_v,
            frustum_planes,
            // .w = exposure multiplier (BNAN_EXPOSURE) applied pre-tonemap. Scenes with very bright
            // emitters (e.g. emissive 100) blow out without it.
            view_pos: [0.0, 0.0, 0.0, std::env::var("BNAN_EXPOSURE").ok()
                .and_then(|s| s.parse::<f32>().ok()).unwrap_or(1.0)],
            viewport: [cx.extent().width as f32, cx.extent().height as f32],
            _pad_view: [0.0, 0.0],
            // BNAN_SUN_OFF=1 kills the directional sun.
            light_dir: [light_dir.x, light_dir.y, light_dir.z, 0.0],
            light_color: if std::env::var_os("BNAN_SUN_OFF").is_some() { [0.0; 4] } else { [1.0; 4] },
            frame_index: cx.slot() as u32,
            light_count: self.light_count,
            lights_addr: [self.lights_address as u32, (self.lights_address >> 32) as u32],
        };
        self.gpu.write_buffer(cx.buffer(self.frame_ubo).buffer, 0, Self::push_bytes(&u))?;

        // Freeze: hold traversal view/view_proj/threshold at the last live value
        // (FrameUbo stays live, so the camera still moves over the frozen set).
        let (trav_view, trav_view_proj, trav_threshold) = if self.freeze_traversal {
            (self.frozen_view, self.frozen_view_proj, self.frozen_threshold)
        } else {
            self.frozen_view = view;
            self.frozen_view_proj = view_pj;
            self.frozen_threshold = error_threshold;
            (view, view_pj, error_threshold)
        };

        let address = |buffer| cx.buffer(buffer).address;
        self.pending_sb = SceneBuildingGpu {
            traversal_view_matrix: trav_view,
            traversal_view_proj: trav_view_proj,
            num_geometries: self.num_geometries,
            num_render_instances: self.num_instances,
            max_render_clusters: MAX_RENDER_CLUSTERS,
            max_traversal_infos: MAX_TRAVERSAL_INFOS,
            error_over_distance_threshold: trav_threshold,
            _pad_thresh0: 0.0, _pad_thresh1: 0.0, _pad_thresh2: 0.0,
            render_cluster_counter: 0,
            traversal_task_counter: 0,
            traversal_info_read_counter: 0,
            traversal_info_write_counter: 0,
            traversal_node_infos: address(self.traversal_q),
            render_cluster_infos: address(self.cluster_list),
            indirect_x: 0, indirect_y: 1, indirect_z: 1,
            num_rendered_clusters: 0,
            _pad_indirect: 0,
            streaming_load_request_counter: 0,
            max_streaming_load_requests:    MAX_STREAMING_LOAD_REQUESTS,
            _pad_streaming0:                0,
            streaming_load_requests_ref:    address(self.load_requests),
            cluster_visible_mask:    address(self.visible_mask),
            visible_cluster_infos:   address(self.visible_list),
            visible_cluster_counter: 0,
            _pad_vis0:               0,
            visible_x: 0, visible_y: 1, visible_z: 1,
            _pad_vis1: 0,
        };
        Ok(())
    }

    fn apply_feedback(&mut self, feedback: &ClodFeedback) {
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static TICK: AtomicU64 = AtomicU64::new(0);
            if TICK.fetch_add(1, Ordering::Relaxed) % 30 == 0 {
                eprintln!("[clod] clusters={} traversal_tasks={}", feedback.num_render_clusters, feedback.num_traversal_tasks);
            }
        }

        // `request` dedups against resident/pending keys. Pinned coarsest groups are preloaded and
        // never requested; the GPU only asks for finer groups.
        for &key in &feedback.requests {
            // Touch keeps a wanted group fresh for LRU even when it's already resident (and so
            // not re-requested), so eviction never drops the current near-camera working set.
            self.mesh_pool.touch(key);
            if !self.mesh_pool.is_resident(&key) {
                self.mesh_pool.request(key);
            }
        }
    }

    // Per-slot proximity demand: min camera distance to any referencing instance
    // → desired min_mip via the ramp. View-independent (rotation doesn't change
    // distances). Sets each slot's streaming target + requests an upload when it
    // differs from the resident tier (upgrade OR downgrade). Called pre-record in
    // the graph drain closure; `tex_pool.prepare(slot)` then performs the uploads.
    fn compute_proximity_demand(&self, camera_pos: Vector3<f32>) {
        let mut pool = self.tex_pool.lock().unwrap();
        for (cat_idx, positions_by_slot) in self.slot_instance_positions.iter().enumerate() {
            let cat_idx = cat_idx as u32;
            for (slot_idx, positions) in positions_by_slot.iter().enumerate() {
                if positions.is_empty() { continue; }
                let min_d = positions.iter()
                    .map(|p| (p - camera_pos).magnitude2())
                    .fold(f32::INFINITY, f32::min)
                    .sqrt();
                let key = (cat_idx, slot_idx as u32);
                let desired = Self::distance_to_mip(min_d, pool.asset().source_max_mip(key));
                pool.asset_mut().set_target(key, desired);
                if pool.residency(&key).map(|t| t.min_mip) != Some(desired) {
                    pool.request(key);
                }
            }
        }
    }

    /// Host side of one upload iteration (allocate + stage). The graph waited for this slot's
    /// previous iteration, so its staging is free to recycle; recording only emits the copies.
    fn prepare_mesh_uploads(&mut self, slot: usize, observed: u64, completed: Option<u64>) {
        if let Err(e) = self.mesh_pool.prepare(slot, observed, completed) {
            eprintln!("[stream] mesh group prepare failed: {}", e);
        }

        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static TICK: AtomicU64 = AtomicU64::new(0);
            if TICK.fetch_add(1, Ordering::Relaxed) % 30 == 0 {
                let free_mb = self.gpu.memory_budget().map(|b| b.device_local_free()).unwrap_or(0) / (1024 * 1024);
                eprintln!(
                    "[stream] free={}MiB | mesh res={} pend={} {}MiB",
                    free_mb,
                    self.mesh_pool.resident_count(),
                    self.mesh_pool.pending_count(),
                    self.mesh_pool.used_bytes() / (1024 * 1024),
                );
            }
        }
    }

    /// Address of the per-geometry SDF table array (one u64 table address per geometry).
    /// The SDF gdf splat shader receives this and indexes by `geometry_id`.
    pub fn sdf_geometry_tables_address(&self) -> u64 {
        self.sdf_geometry_tables_address
    }

    /// Address of the RenderInstance SSBO (world matrices + geometry/material ids).
    pub fn instances_address(&self) -> u64 {
        self.instances_address
    }

    /// The static SDF-splat job list (instance × finest-group) with world bounds.
    pub fn splat_jobs(&self) -> &[SplatJob] {
        &self.splat_jobs
    }

    pub fn build_ssbo(&self) -> BufferId {
        self.build_ssbo
    }

    fn record_stream_patch(&mut self, cx: &mut PassContext) -> Result<()> {
        let slot = cx.slot();
        let mut patches = std::mem::take(&mut self.stream_patch_scratch);
        self.mesh_pool.take_patches(&mut patches);
        for queue in &mut self.patch_queues {
            queue.extend_from_slice(&patches);
        }
        for &table in &self.stream_tables {
            cx.write(table);
        }
        let mut seen = HashSet::new();
        let queued = std::mem::take(&mut self.patch_queues[slot]);
        let entries: Vec<StreamPatchGpu> = queued.iter().rev()
            .filter(|p| seen.insert((p.table, p.slot)))
            .map(|p| StreamPatchGpu { table_addr: cx.buffer(self.stream_tables[p.table as usize]).address, value: p.value, slot: p.slot, _pad: 0 })
            .collect();
        let count = entries.len();
        if count > 0 {
            let patches_addr = cx.write_transient(Self::struct_slice_bytes(&entries), align_of::<StreamPatchGpu>() as u64)?.address;
            cx.bind_pipeline(self.pipe_stream_patch);
            cx.push(&StreamPatchPush { patches_addr, count: count as u32, _pad: 0 });
            cx.dispatch((count as u32).div_ceil(64), 1, 1)?;
        }
        patches.clear();
        self.stream_patch_scratch = patches;
        Ok(())
    }

    fn sdf_local_bounds(descs: &[ClusterSdfDesc]) -> Option<(Vector3<f32>, Vector3<f32>)> {
        descs.iter().map(|d| {
            let lo = Vector3::from(d.origin);
            let hi = lo + Vector3::new((d.dims[0] - 1) as f32, (d.dims[1] - 1) as f32, (d.dims[2] - 1) as f32) * d.voxel_size;
            (lo, hi)
        }).reduce(|(alo, ahi), (lo, hi)| (
            Vector3::new(alo.x.min(lo.x), alo.y.min(lo.y), alo.z.min(lo.z)),
            Vector3::new(ahi.x.max(hi.x), ahi.y.max(hi.y), ahi.z.max(hi.z)),
        ))
    }

    fn world_bounds(model: &Matrix4<f32>, lo: Vector3<f32>, hi: Vector3<f32>) -> ([f32; 3], [f32; 3]) {
        let mut min = [f32::MAX; 3];
        let mut max = [f32::MIN; 3];
        for k in 0..8 {
            let corner = Vector3::new(
                if k & 1 == 0 { lo.x } else { hi.x },
                if k & 2 == 0 { lo.y } else { hi.y },
                if k & 4 == 0 { lo.z } else { hi.z },
            );
            let w = model * corner.extend(1.0);
            for a in 0..3 {
                min[a] = min[a].min(w[a]);
                max[a] = max[a].max(w[a]);
            }
        }
        (min, max)
    }

    fn struct_slice_bytes<T>(slice: &[T]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
    }

    // Reinterprets a single value as raw bytes.
    fn push_bytes<T>(t: &T) -> &[u8] {
        unsafe { std::slice::from_raw_parts(t as *const T as *const u8, size_of::<T>()) }
    }

    // Column-major cgmath Matrix4 to the [[f32;4];4] the GPU structs expect.
    fn mat4_to_arr(m: Matrix4<f32>) -> [[f32; 4]; 4] {
        [[m.x.x, m.x.y, m.x.z, m.x.w],
         [m.y.x, m.y.y, m.y.z, m.y.w],
         [m.z.x, m.z.y, m.z.z, m.z.w],
         [m.w.x, m.w.y, m.w.z, m.w.w]]
    }

    // Rounds `v` up to a multiple of power-of-two `a`.
    fn align_up(v: usize, a: usize) -> usize { (v + a - 1) & !(a - 1) }

    // Camera-distance-to-mip ramp: mip 0 within BASE units, doubling each mip,
    // clamped to [0, max_mip]. GRACE_FACTOR demands a finer mip early so it lands
    // in VRAM before the fragment shader samples it (kills swap-on-arrival flicker).
    fn distance_to_mip(d: f32, max_mip: u32) -> u32 {
        const BASE: f32 = 4.0;
        const GRACE_FACTOR: f32 = 2.0;
        let d_eff = d / GRACE_FACTOR;
        if d_eff <= BASE { return 0; }
        let m = (d_eff / BASE).log2().floor();
        let m = if m < 0.0 { 0 } else { m as u32 };
        m.min(max_mip)
    }
}

impl Drop for ClodSystem {
    fn drop(&mut self) {
        // Streaming pools free their residencies through the gpuapi device, deferred past frames
        // in flight like everything below.
        for pipeline in [self.pipe_setup, self.pipe_init, self.pipe_run, self.pipe_stream_patch, self.pipe_vis, self.pipe_lighting, self.pipe_transparent] {
            self.gpu.destroy_pipeline(pipeline);
        }
        for slot in self.geometries_slots.into_iter().chain([self.instances_slot]) {
            self.gpu.destroy_descriptor(slot);
        }
        self.gpu.destroy_sampler(self.texture_sampler);
        self.gpu.destroy_sampler(self.ao_sampler);
        for buffer in self.owned_buffers.drain(..) {
            self.gpu.destroy_buffer(buffer);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ClusterPacked {
    triangle_count: u8,
    vertex_count:   u8,
    lod_level:      u8,
    group_child_index: u8,
    vertices: u32,
    indices:  u32,
}
const _: () = assert!(size_of::<ClusterPacked>() == 12);
const _: () = assert!(align_of::<ClusterPacked>() <= 4);

#[repr(C)]
#[derive(Clone, Copy)]
struct GroupPacked {
    resident_id:           u32,
    cluster_resident_id:   u32,
    lod_level:             u16,
    cluster_count:         u16,
    bs_x: f32, bs_y: f32, bs_z: f32, bs_r: f32, max_qe: f32,
}
const _: () = assert!(size_of::<GroupPacked>() == 32);

struct SubCluster {
    triangle_count: u8,
    lod_level: u8,
    group_child_index: u8,
    local_indices: Vec<u8>,
    unique_vertex_ids: Vec<u32>,
    parent_cluster_index: usize,
}

impl ClodSystem {
    fn shader_path(name: &str) -> String {
        let exe = std::env::current_exe().expect("current_exe");
        let dir = exe.parent().expect("exe parent");
        dir.join("build").join("BnanR-Sample-Shaders").join(name)
            .to_string_lossy().into_owned()
    }

    fn load_texture_source(
        reader: &Arc<BpkReader>,
        base_path: &str,
    ) -> Result<BnanTextureSource> {
        // Lazy: store per-mip headers only; payloads are decompressed straight
        // into cached staging at upload time (see BnanTextureSource), never cached.
        let mut paths = vec![base_path.to_string()];
        while reader.toc().contains(&format!("{}.LOD_{}.meta", base_path, paths.len())) {
            paths.push(format!("{}.LOD_{}", base_path, paths.len()));
        }
        let spans = paths.iter().map(|p| reader.span(&[format!("{p}.meta")])).collect::<Result<Vec<_>>>()?;
        let headers = paths.iter().zip(&spans).map(|(p, span)| span.image_header(p)).collect::<Result<Vec<_>>>()?;
        let format = bpk_image_format(headers[0].format)
            .ok_or_else(|| anyhow!("{base_path}: unsupported texture format {}", headers[0].format))?;
        let mips = paths.into_iter().zip(headers).map(|(path, h)| BnanTextureMip {
            path,
            extent: (h.width, h.height),
            byte_len: h.data_len as usize,
        }).collect();
        Ok(BnanTextureSource { reader: reader.clone(), mips, format })
    }

    fn build_lights(world: &World) -> Vec<GpuLight> {
        let mut out = Vec::new();
        for e in world.iter_entities().collect::<Vec<_>>() {
            let light = match world.get::<LightComponent>(e) {
                Some(l) => l.clone(),
                None => continue,
            };
            let pos = world.get::<TransformComponent>(e)
                .map(|t| t.translation)
                .unwrap_or(Vector3::new(0.0, 0.0, 0.0));
            out.push(GpuLight {
                position: [pos.x, pos.y, pos.z],
                kind: light.kind as u32,
                color: light.color,
                _p0: 0.0,
                direction: light.direction,
                _p1: 0.0,
                atten: [light.atten_constant, light.atten_linear, light.atten_quadratic],
                _p2: 0.0,
            });
        }
        out
    }

    // Emissive surfaces become area lights (kind = 3), sampled by NEE in surfel-integrate. Cornell's
    // only light is the ceiling emitter panel — without this, surfaces only get lit if a random GDF
    // bounce ray happens to hit the (sub-voxel-thin) panel, which never converges -> flat scene.
    // Each emitter: world-space AABB of the instance; `position` = centre, `direction` = half-extents.
    fn build_emitters(
        instances: &[Instance],
        geom_local_bbox: &[(Vector3<f32>, Vector3<f32>)],
    ) -> Vec<GpuLight> {
        let mut out = Vec::new();
        for inst in instances {
            let e = inst.emissive;
            if e[0] <= 0.0 && e[1] <= 0.0 && e[2] <= 0.0 { continue; }
            let (blo, bhi) = geom_local_bbox[inst.geometry_index as usize];
            if blo.x > bhi.x { continue; }   // geometry with no bboxes
            let mut mn = Vector3::new(f32::MAX, f32::MAX, f32::MAX);
            let mut mx = Vector3::new(f32::MIN, f32::MIN, f32::MIN);
            for k in 0..8u32 {
                let c = Vector3::new(
                    if k & 1 == 0 { blo.x } else { bhi.x },
                    if k & 2 == 0 { blo.y } else { bhi.y },
                    if k & 4 == 0 { blo.z } else { bhi.z },
                );
                let w = inst.model * Vector4::new(c.x, c.y, c.z, 1.0);
                mn = Vector3::new(mn.x.min(w.x), mn.y.min(w.y), mn.z.min(w.z));
                mx = Vector3::new(mx.x.max(w.x), mx.y.max(w.y), mx.z.max(w.z));
            }
            let center = (mn + mx) * 0.5;
            let he     = (mx - mn) * 0.5;
            eprintln!(
                "[emitter] color={:?} center=({:.2},{:.2},{:.2}) half_ext=({:.2},{:.2},{:.2})",
                e, center.x, center.y, center.z, he.x, he.y, he.z,
            );
            out.push(GpuLight {
                position:  [center.x, center.y, center.z],
                kind:      3,
                color:     e,
                _p0:       0.0,
                direction: [he.x, he.y, he.z],
                _p1:       0.0,
                atten:     [0.0, 0.0, 0.0],
                _p2:       0.0,
            });
        }
        out
    }

    fn build_instances(world: &World) -> Vec<Instance> {
        let mut out = Vec::new();
        for e in world.iter_entities().collect::<Vec<_>>() {
            let mesh = match world.get::<MeshComponent>(e) {
                Some(m) => m.clone(),
                None => continue,
            };
            let model = match world.get::<TransformComponent>(e) {
                Some(t) => t.model_matrix(),
                None => Matrix4::<f32>::identity(),
            };
            let diffuse = world.get::<DiffuseComponent>(e);
            let diffuse_idx = diffuse.map(|c| c.index).unwrap_or(NO_TEX);
            let transparent = diffuse.map(|c| c.transparent).unwrap_or(false);
            let normal_idx  = world.get::<NormalComponent>(e) .map(|c| c.index).unwrap_or(NO_TEX);
            let rough_metal_idx = world.get::<RoughMetalComponent>(e).map(|c| c.index).unwrap_or(NO_TEX);
            let emissive    = world.get::<EmissiveComponent>(e).map(|c| c.color).unwrap_or([0.0; 3]);
            let albedo      = world.get::<AlbedoComponent>(e).map(|c| c.color).unwrap_or([1.0; 3]);
            out.push(Instance {
                model,
                geometry_index: mesh.mesh_id,
                diffuse_idx, normal_idx, rough_metal_idx,
                transparent,
                emissive,
                albedo,
            });
        }
        out
    }

    fn split_cluster(gso: &GroupStorageObject, parent_idx: usize) -> Vec<SubCluster> {
        let src = &gso.clusters[parent_idx];
        let idx_end = if parent_idx + 1 < gso.clusters.len() {
            gso.clusters[parent_idx + 1].indices as usize
        } else {
            gso.indices.len()
        };
        let group_idx_start = src.indices as usize;
        let real_tris = idx_end.saturating_sub(group_idx_start) / 3;

        let mut out = Vec::new();
        let mut remap: std::collections::HashMap<u32, u8> = std::collections::HashMap::new();
        let mut cur = SubCluster {
            triangle_count: 0,
            lod_level: src.lod_level,
            group_child_index: src.group_child_index,
            local_indices: Vec::new(),
            unique_vertex_ids: Vec::new(),
            parent_cluster_index: parent_idx,
        };

        for t in 0..real_tris {
            let mut gv = [0u32; 3];
            let mut valid = true;
            for k in 0..3 {
                let si = group_idx_start + t * 3 + k;
                if si >= gso.indices.len() { valid = false; break; }
                gv[k] = gso.indices[si];
            }
            if !valid { continue; }

            let mut new_unique = 0u8;
            let mut seen = [u32::MAX; 3];
            for k in 0..3 {
                if remap.contains_key(&gv[k]) { continue; }
                if seen[..k].contains(&gv[k]) { continue; }
                seen[k] = gv[k];
                new_unique += 1;
            }
            let would_v = cur.unique_vertex_ids.len() + new_unique as usize;
            let would_t = cur.triangle_count as usize + 1;
            if would_v > MAX_VERTS_PER_SUB || would_t > MAX_TRIS_PER_SUB {
                out.push(std::mem::replace(&mut cur, SubCluster {
                    triangle_count: 0,
                    lod_level: src.lod_level,
                    group_child_index: src.group_child_index,
                    local_indices: Vec::new(),
                    unique_vertex_ids: Vec::new(),
                    parent_cluster_index: parent_idx,
                }));
                remap.clear();
            }
            for k in 0..3 {
                let li = *remap.entry(gv[k]).or_insert_with(|| {
                    let i = cur.unique_vertex_ids.len() as u8;
                    cur.unique_vertex_ids.push(gv[k]);
                    i
                });
                cur.local_indices.push(li);
            }
            cur.triangle_count += 1;
        }
        if cur.triangle_count > 0 { out.push(cur); }
        out
    }

    fn pack_group(gso: &GroupStorageObject) -> (Vec<u8>, usize, Vec<u32>) {
        let mut subs: Vec<SubCluster> = Vec::new();
        for i in 0..gso.clusters.len() {
            let mut parts = Self::split_cluster(gso, i);
            subs.append(&mut parts);
        }
        let n = subs.len();

        let clusters_off     = GROUP_HEADER_SIZE;
        let generating_off   = clusters_off + (n as u32) * CLUSTER_HEADER_SIZE;
        let bboxes_off       = Self::align_up((generating_off as usize) + n * 4, 16) as u32;
        let vertex_data_off  = bboxes_off + (n as u32) * 32;

        let mut cluster_payload_off: Vec<u32> = Vec::with_capacity(n);
        let mut cluster_index_off:   Vec<u32> = Vec::with_capacity(n);
        let mut cursor = vertex_data_off as usize;
        for s in &subs {
            let vc = s.unique_vertex_ids.len();
            let pos_bytes = vc * 12;
            let nrm_bytes = vc * 12;
            let uv_bytes  = vc * 8;
            let idx_bytes = s.local_indices.len();
            cluster_payload_off.push(cursor as u32);
            cluster_index_off.push((cursor + pos_bytes + nrm_bytes + uv_bytes) as u32);
            cursor += pos_bytes + nrm_bytes + uv_bytes + Self::align_up(idx_bytes, 4);
        }
        let total = cursor;
        let mut out = vec![0u8; total];

        let gp = GroupPacked {
            resident_id:           gso.group.resident_id,
            cluster_resident_id:   gso.group.cluster_resident_id,
            lod_level:             gso.group.lod_level,
            cluster_count:         (n as u16).min(u16::MAX),
            bs_x:  gso.group.traversal_metric.bounding_sphere_x,
            bs_y:  gso.group.traversal_metric.bounding_sphere_y,
            bs_z:  gso.group.traversal_metric.bounding_sphere_z,
            bs_r:  gso.group.traversal_metric.bounding_sphere_radius,
            max_qe: gso.group.traversal_metric.max_quadric_error,
        };
        out[..32].copy_from_slice(unsafe {
            std::slice::from_raw_parts(&gp as *const GroupPacked as *const u8, 32)
        });

        let mut header_offsets: Vec<u32> = Vec::with_capacity(n);

        for (i, s) in subs.iter().enumerate() {
            let header_at = (clusters_off + (i as u32) * CLUSTER_HEADER_SIZE) as usize;
            header_offsets.push(header_at as u32);
            let vc = s.unique_vertex_ids.len();
            let pay_at = cluster_payload_off[i] as usize;
            let idx_at = cluster_index_off[i] as usize;
            let vertices_rel = (pay_at - header_at) as u32;
            let indices_rel  = (idx_at - header_at) as u32;

            let cp = ClusterPacked {
                triangle_count: s.triangle_count,
                vertex_count: vc as u8,
                lod_level: s.lod_level,
                group_child_index: s.group_child_index,
                vertices: vertices_rel,
                indices: indices_rel,
            };
            out[header_at..header_at + 12].copy_from_slice(unsafe {
                std::slice::from_raw_parts(&cp as *const ClusterPacked as *const u8, 12)
            });

            // Propagate generating group from parent source cluster.
            let gen_idx = if s.parent_cluster_index < gso.cluster_generating_groups.len() {
                gso.cluster_generating_groups[s.parent_cluster_index]
            } else {
                SENTINEL_ORIGINAL_GROUP
            };
            let gen_at = (generating_off + (i as u32) * 4) as usize;
            out[gen_at..gen_at + 4].copy_from_slice(&gen_idx.to_le_bytes());

            let bb_at = (bboxes_off + (i as u32) * 32) as usize;
            let bb_src = if s.parent_cluster_index < gso.cluster_bboxes.len() {
                gso.cluster_bboxes[s.parent_cluster_index]
            } else {
                AABBox::default()
            };
            Self::write_bbox(&mut out[bb_at..bb_at + 32], &bb_src);

            for (j, &gv) in s.unique_vertex_ids.iter().enumerate() {
                let gv = gv as usize;
                let p = if gv < gso.positions.len() { gso.positions[gv] }
                        else { Vector3::new(0.0, 0.0, 0.0) };
                let pos_at = pay_at + j * 12;
                out[pos_at..pos_at + 4].copy_from_slice(&p.x.to_le_bytes());
                out[pos_at + 4..pos_at + 8].copy_from_slice(&p.y.to_le_bytes());
                out[pos_at + 8..pos_at + 12].copy_from_slice(&p.z.to_le_bytes());
                let nrm_at = pay_at + vc * 12 + j * 12;
                let uv_at  = pay_at + vc * 24 + j * 8;
                if gv < gso.vertices.len() {
                    let v = &gso.vertices[gv];
                    out[nrm_at..nrm_at + 4].copy_from_slice(&v.normal.x.to_le_bytes());
                    out[nrm_at + 4..nrm_at + 8].copy_from_slice(&v.normal.y.to_le_bytes());
                    out[nrm_at + 8..nrm_at + 12].copy_from_slice(&v.normal.z.to_le_bytes());
                    out[uv_at..uv_at + 4].copy_from_slice(&v.uv.x.to_le_bytes());
                    out[uv_at + 4..uv_at + 8].copy_from_slice(&v.uv.y.to_le_bytes());
                }
            }
            for (k, &li) in s.local_indices.iter().enumerate() {
                out[idx_at + k] = li;
            }
        }

        (out, n, header_offsets)
    }

    fn write_bbox(dst: &mut [u8], b: &AABBox) {
        dst[ 0.. 4].copy_from_slice(&b.low.x.to_le_bytes());
        dst[ 4.. 8].copy_from_slice(&b.low.y.to_le_bytes());
        dst[ 8..12].copy_from_slice(&b.low.z.to_le_bytes());
        dst[12..16].copy_from_slice(&b.high.x.to_le_bytes());
        dst[16..20].copy_from_slice(&b.high.y.to_le_bytes());
        dst[20..24].copy_from_slice(&b.high.z.to_le_bytes());
        dst[24..28].copy_from_slice(&b.shortest_edge.to_le_bytes());
        dst[28..32].copy_from_slice(&b.longest_edge.to_le_bytes());
    }
}

#[allow(dead_code)]
fn _unused_keep(_n: Node, _c: Cluster, _g: Group, _tm: TraversalMetric) {}

/// Startup uploads: device-local buffers filled through staging on the graphics queue.
struct UploadBatch<'a> {
    gpu: &'a gpuapi::Device,
    copies: Vec<(BufferHandle, BufferHandle, u64)>,
    created: Vec<BufferHandle>,
}

impl<'a> UploadBatch<'a> {
    fn new(gpu: &'a gpuapi::Device) -> Result<Self> {
        Ok(Self { gpu, copies: Vec::new(), created: Vec::new() })
    }

    /// A device-address storage buffer holding `bytes`, owned by the caller after `submit_and_wait`.
    fn buffer(&mut self, bytes: &[u8], usage: BufferUsage, name: &str) -> Result<BufferHandle> {
        let buffer = self.gpu.create_buffer(&BufferDesc {
            size: bytes.len().max(1) as u64,
            usage: usage | BufferUsage::DEVICE_ADDRESS | BufferUsage::TRANSFER_DST,
            memory: MemoryLocation::GpuOnly,
            sharing: Sharing::Concurrent, pool: None,
            name,
        })?;
        self.created.push(buffer);
        self.copy_into(bytes, buffer)?;
        Ok(buffer)
    }

    fn copy_into(&mut self, bytes: &[u8], dst: BufferHandle) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let staging = self.gpu.create_buffer(&BufferDesc {
            size: bytes.len() as u64, usage: BufferUsage::TRANSFER_SRC, memory: MemoryLocation::CpuToGpu, sharing: Sharing::Exclusive, pool: None, name: "upload-staging",
        })?;
        self.copies.push((staging, dst, bytes.len() as u64));
        self.gpu.write_buffer(staging, 0, bytes)
    }

    /// Returns the buffers made by `buffer`.
    fn submit_and_wait(self) -> Result<Vec<BufferHandle>> {
        let result = self.gpu.run_once(self.gpu.queue(QueueKind::Graphics)?, Stages::COPY, |cl| {
            for &(staging, dst, size) in &self.copies {
                cl.copy_buffer(staging, dst, &[BufferCopy { src_offset: 0, dst_offset: 0, size }]);
            }
            Ok(())
        });
        for &(staging, _, _) in &self.copies {
            self.gpu.destroy_buffer(staging);
        }
        result.map(|_| self.created)
    }
}

pub struct ClodFeedback {
    pub num_render_clusters: u32,
    pub num_traversal_tasks: u32,
    pub requests: Vec<(u32, u32)>,
}

pub fn read_clod_feedback(gpu: &gpuapi::Device, readback: BufferHandle, load_requests: BufferHandle) -> Result<ClodFeedback> {
    let mut rb = ReadbackGpu::default();
    let rb_bytes = unsafe {
        std::slice::from_raw_parts_mut((&mut rb) as *mut ReadbackGpu as *mut u8, size_of::<ReadbackGpu>())
    };
    gpu.read_buffer(readback, 0, rb_bytes)?;

    let n = rb.num_streaming_load_requests.min(MAX_STREAMING_LOAD_REQUESTS);
    let mut entries = vec![StreamingLoadRequestGpu::default(); n as usize];
    if n > 0 {
        let dst = unsafe {
            std::slice::from_raw_parts_mut(entries.as_mut_ptr() as *mut u8, n as usize * size_of::<StreamingLoadRequestGpu>())
        };
        gpu.read_buffer(load_requests, 0, dst)?;
    }
    Ok(ClodFeedback {
        num_render_clusters: rb.num_render_clusters,
        num_traversal_tasks: rb.num_traversal_tasks,
        requests: entries.iter().map(|req| (req.geometry_id, req.group_id)).collect(),
    })
}
