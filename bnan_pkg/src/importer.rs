use std::result::Result::Ok;
use std::path::{Path, PathBuf};
use std::collections::HashMap;
use std::mem::offset_of;
use anyhow::*;
use exr::prelude::*;
use asset_importer::*;
use asset_importer::node::Node;
use asset_importer::light::LightType;
use asset_importer::material::TextureType;
use asset_importer::postprocess::PostProcessSteps;
use image::ImageReader;
use image::imageops::FilterType;

use ash::*;
use cgmath::{Matrix4, Vector2, Vector3, Vector4, SquareMatrix, MetricSpace, Array, InnerSpace};
use serde::{Serialize, Deserialize};
use itertools::Itertools;
use meshopt::ffi::{meshopt_computeSphereBounds, meshopt_spatialClusterPoints};
use meshopt::{compute_sphere_bounds, PositionDataAdapter, RadiusDataAdapter, VertexDataAdapter};
use rayon::prelude::*;

use bnan_resource::mesh::Vertex;
use bnan_resource::clod_shaderio::*;

use bnan_resource::bpk::*;
use bnan_foundation::ecs::world::World;
use bnan_foundation::ecs::registry::register_component;
use bnan_foundation::ecs::component::Component;
use crate::clusterlod::{ClodBounds, ClodCluster, ClodConfig, ClodGroup, ClodMesh, ClodOutput};
use crate::sdf;
use crate::bcn::{self, EncodedMip};

#[derive(Clone, Serialize, Deserialize)]
pub struct TransformComponent {
    pub translation: Vector3<f32>,
    pub rotation: Vector3<f32>,
    pub scale: Vector3<f32>,
    pub transform: Option<Matrix4<f32>>,
}
impl Component for TransformComponent {}

#[derive(Clone, Serialize, Deserialize)]
pub struct MeshComponent {
    pub mesh_id: u32,
    pub mesh_offset: u32,
    pub meshlet_count: u32,
}
impl Component for MeshComponent {}

#[derive(Clone, Serialize, Deserialize)]
pub struct DiffuseComponent { pub index: u32, pub transparent: bool }
impl Component for DiffuseComponent {}

/// Emitted radiance (emissiveFactor × strength). Present only on emissive entities; the GI surface
/// cache treats these surfaces as area lights.
#[derive(Clone, Serialize, Deserialize)]
pub struct EmissiveComponent { pub color: [f32; 3] }
impl Component for EmissiveComponent {}

/// Constant albedo (baseColorFactor). Used when the entity has no diffuse texture.
#[derive(Clone, Serialize, Deserialize)]
pub struct AlbedoComponent { pub color: [f32; 3] }
impl Component for AlbedoComponent {}

#[derive(Clone, Serialize, Deserialize)]
pub struct NormalComponent { pub index: u32 }
impl Component for NormalComponent {}

#[derive(Clone, Serialize, Deserialize)]
pub struct RoughMetalComponent { pub index: u32 }
impl Component for RoughMetalComponent {}

/// Punctual light source extracted from the scene (assimp `aiLight`).
/// `kind`: 0 = point, 1 = spot, 2 = directional. Position lives on the
/// entity's `TransformComponent` (world-space). `direction`/cones unused for point.
#[derive(Clone, Serialize, Deserialize)]
pub struct LightComponent {
    pub kind: u8,
    pub color: [f32; 3],
    pub direction: [f32; 3],
    pub atten_constant: f32,
    pub atten_linear: f32,
    pub atten_quadratic: f32,
    pub inner_cone: f32,
    pub outer_cone: f32,
}
impl Component for LightComponent {}

fn init_component_registry() {
    register_component::<TransformComponent>("TransformComponent");
    register_component::<MeshComponent>("MeshComponent");
    register_component::<DiffuseComponent>("DiffuseComponent");
    register_component::<EmissiveComponent>("EmissiveComponent");
    register_component::<AlbedoComponent>("AlbedoComponent");
    register_component::<NormalComponent>("NormalComponent");
    register_component::<RoughMetalComponent>("RoughMetalComponent");
    register_component::<LightComponent>("LightComponent");
}

const CLUSTER_GROUP_MAX_VERTICES: usize = 64;

// Raised from 8 -> 16 so each group merges more clusters before simplification.
// Larger merged input gives meshopt more headroom to actually reduce triangle
// count, which drops the rate of "stuck" (err=f32::MAX) terminal emissions
// that were poisoning the DAG cut and forcing L=1 dominance at runtime.
const CLUSTER_GROUP_SIZE: usize = 16;
const NODE_WIDTH: usize = 8;

/// Representative world scale of an instance transform: the geometric mean of the three basis
/// column lengths. Robust to non-uniform scale and used to pick SDF scale buckets.
fn instance_scale(m: &Matrix4<f32>) -> f32 {
    let sx = m.x.truncate().magnitude();
    let sy = m.y.truncate().magnitude();
    let sz = m.z.truncate().magnitude();
    (sx * sy * sz).abs().cbrt().max(1e-6)
}

/// Walk the scene graph and collect, per mesh index, every world scale it is instanced at.
/// SDFs are baked per distinct scale bucket so voxels stay roughly constant in world space.
fn collect_mesh_scales(scene: &Scene) -> HashMap<usize, Vec<f32>> {
    let mut scales: HashMap<usize, Vec<f32>> = HashMap::new();

    struct Entry {
        node: Node,
        parent_transform: Matrix4<f32>,
    }

    let mut stack: Vec<Entry> = Vec::new();
    if let Some(root) = scene.root_node() {
        stack.push(Entry { node: root, parent_transform: Matrix4::identity() });
    }

    while let Some(entry) = stack.pop() {
        let global = entry.parent_transform * Matrix4::from(entry.node.transformation().to_cols_array_2d());
        let s = instance_scale(&global);

        for mesh_idx in entry.node.mesh_indices() {
            scales.entry(mesh_idx as usize).or_default().push(s);
        }
        for child in entry.node.children() {
            stack.push(Entry { node: child, parent_transform: global });
        }
    }

    scales
}

/// Scene world-space AABB: union of every mesh instance's local bbox transformed by its node's
/// global transform. Mirrors `ClodSystem::new`'s scene_aabb so the bake voxel matches the runtime
/// GDF placement. `mesh_local_bbox` is keyed by scene mesh index.
fn scene_world_aabb(
    scene: &Scene,
    mesh_local_bbox: &HashMap<usize, (Vector3<f32>, Vector3<f32>)>,
) -> Option<(Vector3<f32>, Vector3<f32>)> {
    let mut lo = Vector3::new(f32::MAX, f32::MAX, f32::MAX);
    let mut hi = Vector3::new(f32::MIN, f32::MIN, f32::MIN);

    struct Entry { node: Node, parent: Matrix4<f32> }
    let mut stack: Vec<Entry> = Vec::new();
    if let Some(root) = scene.root_node() {
        stack.push(Entry { node: root, parent: Matrix4::identity() });
    }
    while let Some(e) = stack.pop() {
        let global = e.parent * Matrix4::from(e.node.transformation().to_cols_array_2d());
        for mi in e.node.mesh_indices() {
            if let Some(&(blo, bhi)) = mesh_local_bbox.get(&(mi as usize)) {
                if blo.x > bhi.x { continue; } // empty / no verts
                for k in 0..8u32 {
                    let c = Vector4::new(
                        if k & 1 == 0 { blo.x } else { bhi.x },
                        if k & 2 == 0 { blo.y } else { bhi.y },
                        if k & 4 == 0 { blo.z } else { bhi.z },
                        1.0);
                    let w = global * c;
                    lo = Vector3::new(lo.x.min(w.x), lo.y.min(w.y), lo.z.min(w.z));
                    hi = Vector3::new(hi.x.max(w.x), hi.y.max(w.y), hi.z.max(w.z));
                }
            }
        }
        for child in e.node.children() {
            stack.push(Entry { node: child, parent: global });
        }
    }
    if lo.x > hi.x { None } else { Some((lo, hi)) }
}

/// Runtime GDF voxel size for a scene AABB: start at `SDF_VOXEL` and double until the cell/dim
/// budgets fit. The SDF is baked at THIS world pitch (no tuning factor) — the runtime field samples
/// it at exactly this resolution, so baking finer is pure waste (a 556-unit scene at the fixed 0.1
/// pitch = ~18 GB of bricks). Streaks are handled by the vector-JFA (sub-voxel seed positions), not
/// by SDF over-resolution. KEEP THESE CONSTANTS IN SYNC with `sdf_ao_system.rs`.
fn runtime_gdf_voxel(world_min: Vector3<f32>, world_max: Vector3<f32>) -> f32 {
    const SDF_VOXEL: f32 = 0.25;
    const FIELD_PAD_VOXELS: u32 = 4;
    const MAX_FIELD_CELLS: u64 = 32 * 1024 * 1024;
    const MAX_FIELD_DIM: u32 = 1023;
    let ext = world_max - world_min;
    let mut voxel = SDF_VOXEL;
    for _ in 0..32 {
        let dims = [ext.x, ext.y, ext.z]
            .map(|e| (e.max(0.0) / voxel).ceil() as u32 + 2 * FIELD_PAD_VOXELS);
        let cells = dims.iter().map(|&d| d as u64).product::<u64>();
        if cells <= MAX_FIELD_CELLS && dims.iter().all(|&d| d <= MAX_FIELD_DIM) {
            return voxel;
        }
        voxel *= 2.0;
    }
    voxel
}

pub fn process_mesh(positions: Vec<Vector3<f32>>, vertices: Vec<Vertex>, indices: Vec<u32>) -> (BnanClusterMeshGeometryHeader, Vec<GroupStorageObject>) {

    use bnan_resource::clod_shaderio::Node;

    let flat_positions = positions.iter().flat_map(|v| [v.x, v.y, v.z]).collect::<Vec<_>>();
    let flat_vertices = vertices.iter().flat_map(|v| [v.normal.x, v.normal.y, v.normal.z, v.uv.x, v.uv.y]).collect::<Vec<_>>();

    let mut config = ClodConfig::clod_default_config(124);
    config.max_vertices = CLUSTER_GROUP_MAX_VERTICES;
    config.partition_size = CLUSTER_GROUP_SIZE;
    config.partition_spatial = true;
    config.partition_sort = true;
    config.optimize_clusters = true;

    // Raised from default 0.85. stuck-detection rule:
    //   stuck iff simplified_triangles > merged_triangles * simplify_threshold
    // 0.85 marked any reduction <15% as stuck and emitted err=f32::MAX, which
    // poisoned gen-group cut tests and forced clusters into L=1 at runtime.
    // 0.95 accepts reductions as small as 5%, dramatically lowering the stuck
    // rate so the DAG's error metric stays in real-number land for more
    // levels.
    config.simplify_threshold = 0.95;

    while (config.partition_size + config.partition_size / 3) > CLUSTER_GROUP_SIZE {
        config.partition_size -= 1;
    }

    let mesh = ClodMesh {
        indices: &indices,
        vertex_count: positions.len(),
        vertex_positions: &flat_positions,
        vertex_position_stride: size_of::<Vector3<f32>>(),
        vertex_attributes: &flat_vertices,
        vertex_attribute_stride: size_of::<Vertex>(),
        vertex_lock: &[],
        attribute_weights: &[0.5; size_of::<Vertex>() / size_of::<f32>()],
        attribute_count: size_of::<Vertex>() / size_of::<f32>(),
        attribute_protect_mask: (1 << 3) | (1 << 4),
    };
    
    let mut geometry = Geometry::default();
    let mut group_data = Vec::new();
    let mut lod_levels = Vec::new();
    let mut lod_nodes = Vec::new();
    let mut lod_nodes_bboxes = Vec::new();

    // Sloppy fallback DISABLED. meshopt's sloppy simplifier is not attribute-aware
    // (it ignores the UV-seam Protect bit) and can fling vertices far enough to leave
    // "floating" geometry at coarse LODs. With it off, groups that can't be reduced by
    // attribute-aware permissive simplify get emitted verbatim as terminal roots, so a
    // mesh may end up with several disconnected root groups at the coarsest level
    // instead of one. We merge those into a single root group below (see
    // merge_coarsest_groups) to satisfy the renderer's single-root entry point.
    config.simplify_fallback_sloppy = false;

    {
        let mut output: ClodOutput = Box::new(|group: ClodGroup, clusters: &[ClodCluster]| -> i32 {

            let level = group.depth as u32;

            let mut storage = GroupStorageObject::empty();
            storage.clusters.reserve(clusters.len());
            storage.cluster_bboxes.reserve(clusters.len());
            storage.cluster_generating_groups.reserve(clusters.len());

            let mut index_map: HashMap<u32, u32> = HashMap::new();

            for temp_cluster in clusters.iter() {
                let vertex_offset = storage.positions.len();
                let triangle_offset = storage.indices.len();
                let triangle_count = u8::try_from(temp_cluster.indices.len() / 3).expect("cluster exceeds 255 triangles");

                for &global_idx in temp_cluster.indices.iter() {
                    let local_idx = *index_map.entry(global_idx).or_insert_with(|| {
                        let new_local_index = storage.vertices.len() as u32;

                        storage.positions.push(positions[global_idx as usize].clone());
                        storage.vertices.push(vertices[global_idx as usize].clone());

                        new_local_index
                    });

                    assert!(local_idx < u32::MAX);
                    storage.indices.push(local_idx);
                }

                let local_positions = storage.indices[triangle_offset..].iter().map(|i| storage.positions[*i as usize]).collect::<Vec<_>>();

                let (low, high) = local_positions.iter().map(|p| (p, p)).fold((Vector3::new(f32::MAX, f32::MAX, f32::MAX), Vector3::new(-f32::MAX, -f32::MAX, -f32::MAX)), |(acc_low, acc_high), (v_low, v_high)| (Vector3::new(acc_low.x.min(v_low.x), acc_low.y.min(v_low.y), acc_low.z.min(v_low.z)), Vector3::new(acc_high.x.max(v_high.x), acc_high.y.max(v_high.y), acc_high.z.max(v_high.z))));

                let (shortest_edge, longest_edge) = local_positions.iter().chunks(3).into_iter().map(|t| {
                    let triangle_positions = t.collect::<Vec<_>>();

                    (0..3).map(|e| {
                        let distance = triangle_positions[e].distance(*triangle_positions[(e + 1) % 3]);
                        (distance, distance)
                    }).fold((f32::MAX, -f32::MAX), |(acc_min, acc_max), (v_min, v_max)| (acc_min.min(v_min), acc_max.max(v_max)))
                }).fold((f32::MAX, -f32::MAX), |(acc_min, acc_max), (v_min, v_max)| (acc_min.min(v_min), acc_max.max(v_max)));

                let cluster_bbox = AABBox {
                    low,
                    high,
                    shortest_edge,
                    longest_edge,
                };
                
                let vertex_count = positions.len() as u8;

                let cluster = Cluster {
                    triangle_count,
                    vertex_count,
                    lod_level: level as u8,
                    group_child_index: clusters.len() as u8,
                    vertices: vertex_offset as u32,
                    indices: triangle_offset as u32,
                };

                storage.clusters.push(cluster);
                storage.cluster_bboxes.push(cluster_bbox);
                storage.cluster_generating_groups.push(temp_cluster.refined as u32);
            }

            let (group_bbox_low, group_bbox_high) = storage.cluster_bboxes.iter().map(|b| (b.low, b.high)).fold((Vector3::new(f32::MAX, f32::MAX, f32::MAX), Vector3::new(-f32::MAX, -f32::MAX, -f32::MAX)), |(acc_low, acc_high), (v_low, v_high)| (Vector3::new(acc_low.x.min(v_low.x), acc_low.y.min(v_low.y), acc_low.z.min(v_low.z)), Vector3::new(acc_high.x.max(v_high.x), acc_high.y.max(v_high.y), acc_high.z.max(v_high.z))));

            storage.group.lod_level = level as u16;
            storage.group.cluster_count = clusters.len() as u16;

            storage.group.traversal_metric.bounding_sphere_x = group.simplified.center[0];
            storage.group.traversal_metric.bounding_sphere_y = group.simplified.center[1];
            storage.group.traversal_metric.bounding_sphere_z = group.simplified.center[2];
            storage.group.traversal_metric.bounding_sphere_radius = group.simplified.radius;
            storage.group.traversal_metric.max_quadric_error = group.simplified.error;

            geometry.bbox.low.x = geometry.bbox.low.x.min(group_bbox_low.x);
            geometry.bbox.low.y = geometry.bbox.low.y.min(group_bbox_low.y);
            geometry.bbox.low.z = geometry.bbox.low.z.min(group_bbox_low.z);

            geometry.bbox.high.x = geometry.bbox.high.x.max(group_bbox_high.x);
            geometry.bbox.high.y = geometry.bbox.high.y.max(group_bbox_high.y);
            geometry.bbox.high.z = geometry.bbox.high.z.max(group_bbox_high.z);

            if lod_levels.len() <= level as usize {

                if level > 0 {
                    let prev: &LodLevel = lod_levels.last().unwrap();

                    let lod_level = LodLevel {
                        min_bounding_sphere_radius: f32::MAX,
                        min_max_quadric_error: f32::MAX,
                        group_offset: prev.group_offset + prev.group_count,
                        group_count: 0,
                        cluster_offset: prev.cluster_offset + prev.cluster_count,
                        cluster_count: 0,
                    };

                    lod_levels.push(lod_level);
                } else {
                    let lod_level = LodLevel {
                        min_bounding_sphere_radius: f32::MAX,
                        min_max_quadric_error: f32::MAX,
                        group_offset: 0,
                        group_count: 0,
                        cluster_offset: 0,
                        cluster_count: 0,
                    };

                    lod_levels.push(lod_level);
                }
            }
            
            lod_levels[level as usize].group_count += 1;
            lod_levels[level as usize].cluster_count += storage.group.cluster_count as u32;

            lod_levels[level as usize].min_bounding_sphere_radius = lod_levels[level as usize].min_bounding_sphere_radius.min(group.simplified.radius);
            lod_levels[level as usize].min_max_quadric_error = lod_levels[level as usize].min_max_quadric_error.min(group.simplified.error);

            group_data.push(storage);

            // println!("group index: {:?}", group_data.len() - 1);

            return group_data.len() as i32 - 1;
        });

        config.clod_build(&mesh, &mut output);
    }

    merge_coarsest_groups(&mut group_data, &mut lod_levels);

    assert!(lod_levels.last().unwrap().group_count >= 1);

    {
        let mut node_ranges = Vec::with_capacity(lod_levels.len());
        let mut node_offset = 1 + lod_levels.len() as u32;

        struct Range {
            offset: u32,
            count: u32,
        }

        for lod in &lod_levels {
            let mut node_count = lod.group_count;

            let mut iteration_count = node_count;
            while iteration_count > 1 {
                iteration_count = (iteration_count + NODE_WIDTH as u32 - 1) / NODE_WIDTH as u32;
                node_count += iteration_count;
            }

            node_count -= 1;

            node_ranges.push(Range { offset: node_offset, count: node_count });
            node_offset += node_count;
        }

        lod_nodes.resize(node_offset as usize, Node::default());

        (0..lod_levels.len()).for_each(|lod_level| {
            let level = &lod_levels[lod_level];

            let node_count = level.group_count;
            let mut node_offset = node_ranges[lod_level].offset;
            let mut last_node_offset = node_offset;

            let group_offset = level.group_offset;

            for g in 0..node_count {
                let group_id = g + group_offset;

                let node = if node_count == 1 { &mut lod_nodes[1 + lod_level] } else {
                    let tmp = node_offset;
                    node_offset += 1;
                    &mut lod_nodes[tmp as usize]
                };

                node.node_range = NodeRange::new_group(group_id, group_data[group_id as usize].clusters.len() as u32);
                node.traversal_metric = group_data[group_id as usize].group.traversal_metric.clone();
            }

            if node_count == 1 {
                node_offset += 1;
            }

            let mut iteration_count = node_count;
            let mut partitioned_indices = Vec::new();
            let mut old_nodes = Vec::new();

            while iteration_count > 1 {
                let last_node_count = iteration_count;

                {
                    let last_nodes = &mut lod_nodes[last_node_offset as usize..(last_node_offset + last_node_count) as usize];

                    partitioned_indices.resize(last_node_count as usize, 0u32);

                    unsafe {
                        meshopt_spatialClusterPoints(partitioned_indices.as_mut_ptr() as *mut std::ffi::c_uint, &mut last_nodes[0].traversal_metric.bounding_sphere_x as *const f32, last_node_count as usize, size_of::<Node>(), NODE_WIDTH);
                    }

                    old_nodes.clear();
                    old_nodes.extend_from_slice(last_nodes);

                    for n in 0..last_node_count as usize {
                        last_nodes[n] = old_nodes[partitioned_indices[n] as usize];
                    }
                }

                iteration_count = (last_node_count + NODE_WIDTH as u32 - 1) / NODE_WIDTH as u32;

                let new_nodes_offset = match iteration_count == 1 {
                    true => 1 + lod_level,
                    false => node_offset as usize,
                };

                for n in 0..iteration_count as usize {
                    let children_start = last_node_offset as usize + (n * NODE_WIDTH);
                    let child_count = ((n + 1) * NODE_WIDTH).min(last_node_count as usize) - n * NODE_WIDTH;
                    let children_nodes = &lod_nodes[children_start..children_start + child_count];

                    let max_quadric_error = children_nodes.iter().map(|node| node.traversal_metric.max_quadric_error).fold(0f32, |acc, x| acc.max(x));
                    let children_data = unsafe { std::slice::from_raw_parts(children_nodes.as_ptr() as *const u8, child_count * size_of::<Node>()) };

                    let merged = compute_sphere_bounds(
                        PositionDataAdapter {
                            data: children_data,
                            position_count: child_count,
                            position_stride: size_of::<Node>(),
                            position_offset: offset_of!(Node, traversal_metric.bounding_sphere_x)
                        },
                        Some(RadiusDataAdapter {
                            data: children_data,
                            radius_count: child_count,
                            radius_stride: size_of::<Node>(),
                            radius_offset: offset_of!(Node, traversal_metric.bounding_sphere_radius)
                        }),
                    );

                    lod_nodes[new_nodes_offset + n] = Node {
                        node_range: NodeRange::new_child(last_node_offset + (n * NODE_WIDTH) as u32, child_count as u32),
                        traversal_metric: TraversalMetric {
                            bounding_sphere_x: merged.center[0],
                            bounding_sphere_y: merged.center[1],
                            bounding_sphere_z: merged.center[2],
                            bounding_sphere_radius: merged.radius,
                            max_quadric_error,
                        },
                    };
                }

                last_node_offset = node_offset;
                node_offset += iteration_count;
            }

            node_offset -= 1;
            assert_eq!(node_ranges[lod_level].offset + node_ranges[lod_level].count, node_offset);
        });

        let lod_root_data = unsafe { std::slice::from_raw_parts(lod_nodes.as_ptr() as *const u8, lod_levels.len() * size_of::<Node>()) };

        let merged = compute_sphere_bounds(
            PositionDataAdapter {
                data: lod_root_data,
                position_count: lod_levels.len(),
                position_stride: size_of::<Node>(),
                position_offset: offset_of!(Node, traversal_metric.bounding_sphere_x)
            },
            Some(RadiusDataAdapter {
                data: lod_root_data,
                radius_count: lod_levels.len(),
                radius_stride: size_of::<Node>(),
                radius_offset: offset_of!(Node, traversal_metric.bounding_sphere_radius)
            }),
        );

        let children_nodes = &lod_nodes[1..(1 + lod_levels.len())];
        let max_quadric_error = children_nodes.iter().map(|node| node.traversal_metric.max_quadric_error).fold(0f32, |acc, x| acc.max(x));

        lod_nodes[0].node_range = NodeRange::new_child(1, lod_levels.len() as u32);
        lod_nodes[0].traversal_metric.bounding_sphere_x = merged.center[0];
        lod_nodes[0].traversal_metric.bounding_sphere_y = merged.center[1];
        lod_nodes[0].traversal_metric.bounding_sphere_z = merged.center[2];
        lod_nodes[0].traversal_metric.bounding_sphere_radius = merged.radius;
        lod_nodes[0].traversal_metric.max_quadric_error = max_quadric_error;

    }

    {
        let default_bbox = AABBox {
            low: Vector3 { x: f32::MAX, y: f32::MAX, z: f32::MAX },
            high: Vector3 { x: -f32::MAX, y: -f32::MAX, z: -f32::MAX },
            shortest_edge: 0.0,
            longest_edge: 0.0,
        };

        lod_nodes_bboxes.resize(lod_nodes.len(), default_bbox);

        fn compute_node_bboxes_recursive(
            lod_nodes: &[Node],
            lod_nodes_bboxes: &mut [AABBox],
            group_data: &[GroupStorageObject],
            i: usize
        ) -> AABBox {
            let node = &lod_nodes[i];

            let mut local_bbox = AABBox {
                low: Vector3 { x: f32::MAX, y: f32::MAX, z: f32::MAX },
                high: Vector3 { x: -f32::MAX, y: -f32::MAX, z: -f32::MAX },
                shortest_edge: 0.0,
                longest_edge: 0.0,
            };

            if node.node_range.is_group() {
                let group_index = node.node_range.get_group_index().unwrap() as usize;
                let group = &group_data[group_index];

                for cluster_bbox in &group.cluster_bboxes {
                    local_bbox.low.x = local_bbox.low.x.min(cluster_bbox.low.x);
                    local_bbox.low.y = local_bbox.low.y.min(cluster_bbox.low.y);
                    local_bbox.low.z = local_bbox.low.z.min(cluster_bbox.low.z);

                    local_bbox.high.x = local_bbox.high.x.max(cluster_bbox.high.x);
                    local_bbox.high.y = local_bbox.high.y.max(cluster_bbox.high.y);
                    local_bbox.high.z = local_bbox.high.z.max(cluster_bbox.high.z);
                }
            } else {
                let child_offset = node.node_range.get_child_offset().unwrap() as usize;
                let child_count = node.node_range.get_child_count().unwrap() as usize;

                for n in 0..child_count {
                    let child_index = child_offset + n;

                    let child_bbox = compute_node_bboxes_recursive(
                        lod_nodes,
                        lod_nodes_bboxes,
                        group_data,
                        child_index
                    );

                    local_bbox.low.x = local_bbox.low.x.min(child_bbox.low.x);
                    local_bbox.low.y = local_bbox.low.y.min(child_bbox.low.y);
                    local_bbox.low.z = local_bbox.low.z.min(child_bbox.low.z);

                    local_bbox.high.x = local_bbox.high.x.max(child_bbox.high.x);
                    local_bbox.high.y = local_bbox.high.y.max(child_bbox.high.y);
                    local_bbox.high.z = local_bbox.high.z.max(child_bbox.high.z);
                }
            }

            lod_nodes_bboxes[i] = local_bbox;
            local_bbox
        }

        compute_node_bboxes_recursive(&lod_nodes, &mut lod_nodes_bboxes, &group_data, 0);
    }

    let geometry_header = BnanClusterMeshGeometryHeader {
        bbox: lod_nodes_bboxes[0],
        lod_levels,
        lod_nodes,
        lod_nodes_bboxes,
        group_count: group_data.len() as u32,
    };

    (geometry_header, group_data)
}

/// Fold every group in the coarsest (last) LOD level, plus a copy of every terminal group
/// stuck at a shallower level, into as few root groups as the 255-cluster limit allows.
fn merge_coarsest_groups(group_data: &mut Vec<GroupStorageObject>, lod_levels: &mut Vec<LodLevel>) {
    let last = lod_levels.last().cloned().unwrap();
    let start = last.group_offset as usize;
    let lod_level = (lod_levels.len() - 1) as u16;

    let stuck: Vec<usize> = (0..start)
        .filter(|&g| group_data[g].group.traversal_metric.max_quadric_error == f32::MAX)
        .collect();
    if last.group_count <= 1 && stuck.is_empty() {
        return;
    }

    let mut sources: Vec<GroupStorageObject> = group_data.drain(start..).collect();
    for g in stuck {
        let mut copy = group_data[g].clone();
        copy.cluster_generating_groups.iter_mut().for_each(|refined| *refined = g as u32);
        sources.push(copy);
    }

    let mut chunks: Vec<Vec<GroupStorageObject>> = vec![Vec::new()];
    let mut chunk_clusters = 0usize;
    for src in sources {
        assert!(src.clusters.len() <= u8::MAX as usize, "coarsest group has {} clusters (> 255)", src.clusters.len());
        if chunk_clusters + src.clusters.len() > u8::MAX as usize {
            chunks.push(Vec::new());
            chunk_clusters = 0;
        }
        chunk_clusters += src.clusters.len();
        chunks.last_mut().unwrap().push(src);
    }

    let (mut cluster_count, mut min_radius) = (0u32, f32::MAX);
    let group_count = chunks.len() as u32;
    for chunk in chunks {
        let merged = merge_group_chunk(&chunk, lod_level);
        cluster_count += merged.clusters.len() as u32;
        min_radius = min_radius.min(merged.group.traversal_metric.bounding_sphere_radius);
        group_data.push(merged);
    }

    let last = lod_levels.last_mut().unwrap();
    last.group_count = group_count;
    last.cluster_count = cluster_count;
    last.min_bounding_sphere_radius = min_radius;
    last.min_max_quadric_error = f32::MAX;
}

fn merge_group_chunk(sources: &[GroupStorageObject], lod_level: u16) -> GroupStorageObject {
    let mut merged = GroupStorageObject::empty();
    merged.group.lod_level = lod_level;

    let mut bbox_low = Vector3::new(f32::MAX, f32::MAX, f32::MAX);
    let mut bbox_high = Vector3::new(-f32::MAX, -f32::MAX, -f32::MAX);

    for src in sources {
        let vertex_base = merged.positions.len() as u32;
        let index_base = merged.indices.len() as u32;

        merged.positions.extend_from_slice(&src.positions);
        merged.vertices.extend_from_slice(&src.vertices);
        merged.indices.extend_from_slice(&src.indices);

        for (i, cluster) in src.clusters.iter().enumerate() {
            let mut cluster = cluster.clone();
            cluster.vertices += vertex_base;
            cluster.indices += index_base;
            cluster.group_child_index = merged.clusters.len() as u8;
            cluster.lod_level = lod_level as u8;
            merged.clusters.push(cluster);

            let bbox = src.cluster_bboxes[i];
            merged.cluster_bboxes.push(bbox);
            merged.cluster_generating_groups.push(src.cluster_generating_groups[i]);

            bbox_low.x = bbox_low.x.min(bbox.low.x);
            bbox_low.y = bbox_low.y.min(bbox.low.y);
            bbox_low.z = bbox_low.z.min(bbox.low.z);
            bbox_high.x = bbox_high.x.max(bbox.high.x);
            bbox_high.y = bbox_high.y.max(bbox.high.y);
            bbox_high.z = bbox_high.z.max(bbox.high.z);
        }
    }

    let center = Vector3::new(
        (bbox_low.x + bbox_high.x) * 0.5,
        (bbox_low.y + bbox_high.y) * 0.5,
        (bbox_low.z + bbox_high.z) * 0.5,
    );
    let radius = ((bbox_high.x - center.x).powi(2)
        + (bbox_high.y - center.y).powi(2)
        + (bbox_high.z - center.z).powi(2))
        .sqrt();

    merged.group.cluster_count = merged.clusters.len() as u16;
    merged.group.traversal_metric = TraversalMetric {
        bounding_sphere_x: center.x,
        bounding_sphere_y: center.y,
        bounding_sphere_z: center.z,
        bounding_sphere_radius: radius,
        max_quadric_error: f32::MAX,
    };
    merged
}

pub fn import_meshlet_mesh(archive: &mut BpkWriter, mesh_path: &Path, internal_dir: &str) -> anyhow::Result<()> {
    println!("Processing mesh for meshlet DAG: {:?}", mesh_path);
    let scene = Scene::from_file_with_flags(
        mesh_path.to_str().ok_or_else(|| anyhow::anyhow!("Invalid path"))?,
        PostProcessSteps::CALC_TANGENT_SPACE |
        PostProcessSteps::TRIANGULATE |
        PostProcessSteps::MAKE_LEFT_HANDED |
        PostProcessSteps::FLIP_WINDING_ORDER |
        PostProcessSteps::JOIN_IDENTICAL_VERTICES |
        PostProcessSteps::SORT_BY_PTYPE |
        PostProcessSteps::FLIP_UVS |
        PostProcessSteps::GEN_SMOOTH_NORMALS |
        PostProcessSteps::GEN_UV_COORDS
    )?;

    if let Some(mesh) = scene.meshes().next() {
        // Extract positions as f32 array
        let positions_vec = mesh.vertices();
        let positions = positions_vec.iter()
            .map(|v| Vector3::new(v.x, v.y, v.z))
            .collect::<Vec<_>>();

        // Extract vertex attributes
        if !mesh.has_normals() {
            bail!("Mesh has no normals");
        }
        if !mesh.has_tangents() {
            bail!("Mesh has no tangents");
        }
        
        let normals_vec = mesh.normals().unwrap();
        let uvs_opt = mesh.texture_coords(0);

        let mut vertices: Vec<Vertex> = Vec::with_capacity(positions_vec.len());
        for i in 0..positions_vec.len() {
            let normal = Vector3 { x: normals_vec[i].x, y: normals_vec[i].y, z: normals_vec[i].z };
            let uv = if let Some(uvs) = &uvs_opt {
                if i < uvs.len() {
                    Vector2 { x: uvs[i].x, y: uvs[i].y }
                } else { Vector2 { x: 0.0, y: 0.0 } }
            } else { Vector2 { x: 0.0, y: 0.0 } };
            
            vertices.push(Vertex { normal, uv });
        }

        // Extract indices
        let indices: Vec<u32> = mesh.triangle_indices_iter().collect();

        println!("Mesh loaded: {} vertices, {} triangles", 
                    positions.len() / 3, indices.len() / 3);

        let (geometry, mut groups) = process_mesh(positions, vertices, indices);

        // Standalone mesh import has no scene instances, so bake a single unit-scale SDF set.
        // Finest LOD only — the runtime's static field never samples coarser LODs' SDFs.
        let lod0 = &geometry.lod_levels[0];
        let range = lod0.group_offset as usize..(lod0.group_offset + lod0.group_count) as usize;
        let sdfs = sdf::build_mesh_sdfs(&groups[range.clone()], &[1.0], sdf::SDF_WORLD_VOXEL_SIZE)?;
        sdf::attach_sdfs(&mut groups[range], sdfs);

        archive.add_mesh_geometry(internal_dir, &geometry, groups)?;

        Ok(())
    } else {
        bail!("No meshes found in file");
    }
}

/// Resolve a texture path referenced by a material to an existing file on disk.
/// Handles both Windows ('\\') and Unix ('/') separators and resolves relative
/// paths against the source asset's directory. Returns None if empty or missing.
fn file_name(path: &PathBuf) -> String {
    path.file_name().and_then(|n| n.to_str()).unwrap_or("unknown").to_string()
}

fn open_image(path: &Path) -> anyhow::Result<image::DynamicImage> {
    Ok(ImageReader::open(path)?.decode()?)
}

fn import_texture(
    archive: &mut BpkWriter,
    list: &mut Vec<String>,
    path: String,
    format: vk::Format,
    encode: impl FnOnce() -> anyhow::Result<Vec<EncodedMip>>,
) -> anyhow::Result<u32> {
    if let Some(index) = list.iter().position(|p| *p == path) {
        return Ok(index as u32);
    }
    let start = std::time::Instant::now();
    let mips = encode()?;
    for (level, mip) in mips.iter().enumerate() {
        let mip_path = if level == 0 { path.clone() } else { format!("{path}.LOD_{level}") };
        archive.add_image(&mip_path, mip.width, mip.height, 1, format, &mip.blocks)?;
    }
    println!("  {path}: {} mips, {:?} in {:.2?}", mips.len(), format, start.elapsed());
    list.push(path);
    Ok(list.len() as u32 - 1)
}

fn resolve_texture_path(raw: &str, source_dir: &Path) -> Option<PathBuf> {
    if raw.is_empty() { return None; }
    let tex_path: PathBuf = raw.split(['/', '\\']).collect();
    let full = if tex_path.is_relative() { source_dir.join(&tex_path) } else { tex_path };
    full.exists().then_some(full)
}

/// True if the image has an alpha channel with any sub-opaque texel. Images with
/// no alpha channel (e.g. JPEG) are always opaque. Decode/open failures are
/// treated as opaque so a bad path never forces an object into the slow path.
fn image_has_transparency(path: &Path) -> bool {
    // Allow tiny encoder noise below full opacity without flagging transparency.
    const ALPHA_OPAQUE_THRESHOLD: u8 = 250;
    let Ok(reader) = ImageReader::open(path) else { return false; };
    let Ok(img) = reader.decode() else { return false; };
    if !img.color().has_alpha() { return false; }
    img.to_rgba8().pixels().any(|p| p[3] < ALPHA_OPAQUE_THRESHOLD)
}

pub fn import_scene(
    archive: &mut BpkWriter,
    source_path: &Path,
    internal_root: &str
) -> anyhow::Result<()> {
    init_component_registry();
    
    println!("Importing scene: {:?}", source_path);
    
    let scene = Scene::from_file_with_flags(
        source_path.to_str().ok_or_else(|| anyhow::anyhow!("Invalid path"))?,
        PostProcessSteps::CALC_TANGENT_SPACE |
        PostProcessSteps::TRIANGULATE |
        PostProcessSteps::MAKE_LEFT_HANDED |
        PostProcessSteps::FLIP_WINDING_ORDER |
        PostProcessSteps::JOIN_IDENTICAL_VERTICES |
        PostProcessSteps::SORT_BY_PTYPE |
        PostProcessSteps::FLIP_UVS |
        PostProcessSteps::GEN_SMOOTH_NORMALS |
        PostProcessSteps::GEN_UV_COORDS
    )?;
    
    let source_dir = source_path.parent().unwrap_or(Path::new("."));

    // Gather per-mesh instance scales up front so each mesh's SDFs can be baked for every
    // world scale it actually appears at (constant world-space voxels).
    let mesh_scales = collect_mesh_scales(&scene);

    // ========== 2. Process Meshes ==========
    println!("Processing {} meshes...", scene.num_meshes());

    let mut mesh_paths: Vec<String> = Vec::new();
    let mut mesh_material_indices: Vec<usize> = Vec::new();

    // A built mesh awaiting its (batched) SDF bake + archive write.
    struct DagMesh {
        path: String,
        scene_idx: usize,
        geometry: BnanClusterMeshGeometryHeader,
        groups: Vec<GroupStorageObject>,
    }
    let mut dag_meshes: Vec<DagMesh> = Vec::new();
    // Per-(scene mesh index) local AABB -> scene world AABB -> adaptive bake voxel.
    let mut mesh_local_bbox: HashMap<usize, (Vector3<f32>, Vector3<f32>)> = HashMap::new();

    // ----- Phase A: build every mesh's cluster-LOD DAG (CPU) up front. -----
    for (mesh_idx, mesh) in scene.meshes().enumerate() {
        let mesh_path = format!("{}/meshes/mesh_{}", internal_root, mesh_idx);

        // Extract positions
        let positions_vec = mesh.vertices();
        let positions = positions_vec.iter()
            .map(|v| Vector3::new(v.x, v.y, v.z))
            .collect::<Vec<_>>();

        {
            let mut blo = Vector3::new(f32::MAX, f32::MAX, f32::MAX);
            let mut bhi = Vector3::new(f32::MIN, f32::MIN, f32::MIN);
            for p in &positions {
                blo = Vector3::new(blo.x.min(p.x), blo.y.min(p.y), blo.z.min(p.z));
                bhi = Vector3::new(bhi.x.max(p.x), bhi.y.max(p.y), bhi.z.max(p.z));
            }
            mesh_local_bbox.insert(mesh_idx, (blo, bhi));
        }

        if !mesh.has_normals() || !mesh.has_tangents() {
            println!("  Warning: Mesh {} missing normals or tangents, skipping", mesh_idx);
            continue;
        }

        let normals_vec = mesh.normals().unwrap();
        let tangents_vec = mesh.tangents().unwrap();
        let uvs_opt = mesh.texture_coords(0);

        let mut vertices: Vec<Vertex> = Vec::with_capacity(positions_vec.len());
        for i in 0..positions_vec.len() {
            let normal = Vector3 { x: normals_vec[i].x, y: normals_vec[i].y, z: normals_vec[i].z };
            let tangent = Vector3 { x: tangents_vec[i].x, y: tangents_vec[i].y, z: tangents_vec[i].z };
            let uv = if let Some(uvs) = &uvs_opt {
                if i < uvs.len() {
                    Vector2 { x: uvs[i].x, y: uvs[i].y }
                } else { Vector2 { x: 0.0, y: 0.0 } }
            } else { Vector2 { x: 0.0, y: 0.0 } };

            vertices.push(Vertex { normal, uv });
        }

        let indices: Vec<u32> = mesh.triangle_indices_iter().collect();

        println!("  Mesh {}: {} vertices, {} triangles", mesh_idx, positions.len() / 3, indices.len() / 3);

        let (geometry, groups) = process_mesh(positions, vertices, indices);

        dag_meshes.push(DagMesh { path: mesh_path.clone(), scene_idx: mesh_idx, geometry, groups });
        mesh_paths.push(mesh_path);
        mesh_material_indices.push(mesh.material_index());
    }

    // ----- Phase B: bake ALL meshes' SDFs on the CPU, then write. -----
    // Only the FINEST LOD's groups (lod_levels[0]) are baked: the runtime's static global SDF
    // field is built exclusively from finest-LOD blobs (coarser LODs' bulged zero-surfaces were
    // never sampled and quadrupled the archive size).
    println!("Baking finest-LOD SDFs for {} meshes...", dag_meshes.len());
    let finest_range = |m: &DagMesh| {
        let lod = &m.geometry.lod_levels[0];
        lod.group_offset as usize..(lod.group_offset + lod.group_count) as usize
    };
    let per_mesh_sdfs = {
        let empty: Vec<f32> = Vec::new();
        let bucket_vecs: Vec<Vec<f32>> = dag_meshes
            .iter()
            .map(|m| sdf::scale_buckets(mesh_scales.get(&m.scene_idx).unwrap_or(&empty)))
            .collect();
        let inputs: Vec<sdf::MeshSdfInput> = dag_meshes
            .iter()
            .zip(&bucket_vecs)
            .map(|(m, b)| sdf::MeshSdfInput { groups: &m.groups[finest_range(m)], scales: b })
            .collect();
        // Bake at the runtime GDF voxel pitch (derived from the scene AABB, no tuning factor): the
        // field samples the SDF at this resolution, and the vector-JFA recovers sub-voxel surface
        // positions so coarse SDF doesn't streak. Falls back to the fixed pitch if no AABB.
        let bake_voxel = match scene_world_aabb(&scene, &mesh_local_bbox) {
            Some((lo, hi)) => {
                let v = runtime_gdf_voxel(lo, hi).max(sdf::SDF_WORLD_VOXEL_SIZE);
                println!(
                    "Baking SDFs at world voxel {:.4} (scene ext {:.1}x{:.1}x{:.1}; fixed pitch {:.4})",
                    v, hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, sdf::SDF_WORLD_VOXEL_SIZE);
                v
            }
            None => sdf::SDF_WORLD_VOXEL_SIZE,
        };
        sdf::build_scene_sdfs(&inputs, bake_voxel)?
    };

    for (m, sdfs) in dag_meshes.iter_mut().zip(per_mesh_sdfs.into_iter()) {
        let range = finest_range(m);
        sdf::attach_sdfs(&mut m.groups[range], sdfs);
    }
    for m in dag_meshes {
        archive.add_mesh_geometry(&m.path, &m.geometry, m.groups)?;
    }

    // ========== 1. Process Materials and Textures ==========
    println!("Processing {} materials...", scene.num_materials());
    
    let mut materials: Vec<BpkMaterial> = Vec::new();
    let mut diffuse_textures: Vec<String> = Vec::new();
    let mut normal_textures: Vec<String> = Vec::new();
    let mut rough_metal_textures: Vec<String> = Vec::new();

    for mat in scene.materials() {
        // Emitted radiance = emissiveFactor × emissive_strength (assimp exposes the KHR strength as
        // emissive_intensity). Emissive surfaces become area lights via the GI surface cache.
        let ecol = mat.emissive_color().map(|c| [c.x, c.y, c.z]).unwrap_or([0.0, 0.0, 0.0]);
        let estr = mat.emissive_intensity().unwrap_or(1.0);
        let emissive = [ecol[0] * estr, ecol[1] * estr, ecol[2] * estr];
        // baseColorFactor (constant albedo) for untextured materials; falls back to diffuse color.
        let albedo = mat.base_color().map(|c| [c.x, c.y, c.z])
            .or_else(|| mat.diffuse_color().map(|c| [c.x, c.y, c.z]))
            .unwrap_or([1.0, 1.0, 1.0]);
        println!("  [emissive-dbg] mat: emissive={:?} albedo={:?}", emissive, albedo);

        let mut bpk_mat = BpkMaterial {
            diffuse_tex_index: None,
            normal_tex_index: None,
            rough_metal_tex_index: None,
            transparent: false,
            emissive,
            albedo,
        };
        
        let resolve = |info: Option<TextureInfo>| {
            let info = info.filter(|i| !i.path.is_empty())?;
            let path = resolve_texture_path(&info.path, source_dir);
            if path.is_none() {
                println!("  Warning: Texture not found: {:?}", info.path);
            }
            path
        };
        let texture_path = |category: &str, name: String| format!("{}/textures/{}/{}", internal_root, category, name);

        let diffuse_src = resolve(mat.texture(TextureType::Diffuse, 0).or_else(|| mat.texture(TextureType::BaseColor, 0)));
        if let Some(src) = &diffuse_src {
            let path = texture_path("diffuse", file_name(src));
            bpk_mat.diffuse_tex_index = Some(import_texture(archive, &mut diffuse_textures, path, vk::Format::BC7_SRGB_BLOCK,
                || Ok(bcn::albedo_chain(&open_image(src)?)))?);
        }

        if let Some(src) = resolve(mat.texture(TextureType::Normals, 0).or_else(|| mat.texture(TextureType::NormalCamera, 0))) {
            let path = texture_path("normal", file_name(&src));
            bpk_mat.normal_tex_index = Some(import_texture(archive, &mut normal_textures, path, vk::Format::BC5_UNORM_BLOCK,
                || Ok(bcn::normal_chain(&open_image(&src)?)))?);
        }

        let rough_src = resolve(mat.texture(TextureType::DiffuseRoughness, 0).or_else(|| mat.texture(TextureType::Shininess, 0)));
        let metal_src = resolve(mat.texture(TextureType::Metalness, 0));
        if rough_src.is_some() || metal_src.is_some() {
            let name = [&rough_src, &metal_src].into_iter().flatten().map(file_name).dedup().join("+");
            bpk_mat.rough_metal_tex_index = Some(import_texture(archive, &mut rough_metal_textures, texture_path("rough_metal", name), vk::Format::BC5_UNORM_BLOCK, || {
                let packed = rough_src.is_some() && rough_src == metal_src;
                let rough = rough_src.as_deref().map(open_image).transpose()?;
                let metal = if packed { None } else { metal_src.as_deref().map(open_image).transpose()? };
                let (rough_ch, metal_ch) = if packed { (bcn::Channel::G, bcn::Channel::B) } else { (bcn::Channel::R, bcn::Channel::R) };
                let metal = if packed { rough.as_ref() } else { metal.as_ref() };
                bcn::rough_metal_chain(rough.as_ref().map(|i| (i, rough_ch)), metal.map(|i| (i, metal_ch)))
            })?);
        }

        let diffuse_transparent = diffuse_src.as_deref().is_some_and(image_has_transparency);
        let opacity_transparent = mat.opacity().map(|o| o < 1.0).unwrap_or(false);
        bpk_mat.transparent = diffuse_transparent || opacity_transparent;

        materials.push(bpk_mat);
    }
    
    println!("  Imported {} diffuse, {} normal, {} rough/metal textures",
        diffuse_textures.len(), normal_textures.len(), rough_metal_textures.len());

    // ========== 3. Process Scene Nodes and Create World ==========
    println!("Processing scene hierarchy...");
    
    let mut world = World::new();
    let mut entity_count = 0u32;
    
    // Iterative node traversal using a stack
    struct NodeStackEntry {
        node: Node,
        parent_transform: Matrix4<f32>,
    }
    
    let mut stack: Vec<NodeStackEntry> = Vec::new();

    // node name -> world transform; assimp lights carry only a name, their world
    // placement lives on the node sharing that name. Resolved after traversal.
    let mut node_world: HashMap<String, Matrix4<f32>> = HashMap::new();

    if let Some(root) = scene.root_node() {
        stack.push(NodeStackEntry {
            node: root,
            parent_transform: Matrix4::identity(),
        });
    }

    while let Some(entry) = stack.pop() {
        let node = entry.node;
        let t = node.transformation();

        // Convert assimp Matrix4x4 to cgmath Matrix4
        // asset-importer Matrix4x4 uses x_axis, y_axis, z_axis, w_axis as Vector4 fields
        let local_transform = Matrix4::from(t.to_cols_array_2d());
        let global_transform = entry.parent_transform * local_transform;

        node_world.insert(node.name(), global_transform);

        // Create entities for nodes with meshes
        for mesh_idx in node.mesh_indices() {
            if mesh_idx as usize >= mesh_paths.len() {
                continue;
            }
            
            let entity = world.spawn();
            entity_count += 1;
            
            world.insert(entity, TransformComponent {
                translation: Vector3::new(global_transform.w.x, global_transform.w.y, global_transform.w.z),
                rotation: Vector3::new(0.0, 0.0, 0.0),
                scale: Vector3::new(1.0, 1.0, 1.0),
                transform: Some(global_transform),
            });
            
            world.insert(entity, MeshComponent {
                mesh_id: mesh_idx as u32,
                mesh_offset: 0, // To be filled in at load time  
                meshlet_count: 0, // To be filled in at load time
            });
            
            // Assign material textures
            let mat_idx = mesh_material_indices.get(mesh_idx as usize).copied().unwrap_or(0);
            if let Some(mat) = materials.get(mat_idx) {
                // Always carry the constant albedo (baseColorFactor); the shader uses it only when
                // there's no diffuse texture.
                world.insert(entity, AlbedoComponent { color: mat.albedo });
                if let Some(idx) = mat.diffuse_tex_index {
                    world.insert(entity, DiffuseComponent { index: idx, transparent: mat.transparent });
                }
                if let Some(idx) = mat.normal_tex_index {
                    world.insert(entity, NormalComponent { index: idx });
                }
                if let Some(idx) = mat.rough_metal_tex_index {
                    world.insert(entity, RoughMetalComponent { index: idx });
                }
                if mat.emissive[0] > 0.0 || mat.emissive[1] > 0.0 || mat.emissive[2] > 0.0 {
                    world.insert(entity, EmissiveComponent { color: mat.emissive });
                }
            }
        }
        
        // Push children to stack
        for child in node.children() {
            stack.push(NodeStackEntry {
                node: child,
                parent_transform: global_transform,
            });
        }
    }

    // ========== 3b. Extract punctual lights ==========
    let mut light_count = 0u32;
    for light in scene.lights() {
        let kind = match light.light_type() {
            LightType::Point => 0u8,
            LightType::Spot => 1u8,
            LightType::Directional => 2u8,
            // Ambient/Area/Undefined: not punctual, skip for now.
            _ => continue,
        };

        // Resolve world transform from the node sharing this light's name.
        let xf = node_world.get(&light.name()).copied().unwrap_or_else(Matrix4::identity);

        // Light position/direction are in the node's local space.
        let lp = light.position();
        let world_pos = xf * cgmath::Vector4::new(lp.x, lp.y, lp.z, 1.0);
        let ld = light.direction();
        let world_dir = (xf * cgmath::Vector4::new(ld.x, ld.y, ld.z, 0.0)).truncate();
        let world_dir = if world_dir.magnitude2() > 1e-12 {
            world_dir.normalize()
        } else {
            Vector3::new(0.0, 0.0, 0.0)
        };

        // assimp folds glTF KHR_lights_punctual `color * intensity` into mColorDiffuse.
        let col = light.color_diffuse();
        let color = [col.x, col.y, col.z];

        let entity = world.spawn();
        light_count += 1;

        world.insert(entity, TransformComponent {
            translation: Vector3::new(world_pos.x, world_pos.y, world_pos.z),
            rotation: Vector3::new(0.0, 0.0, 0.0),
            scale: Vector3::new(1.0, 1.0, 1.0),
            transform: Some(xf),
        });

        world.insert(entity, LightComponent {
            kind,
            color,
            direction: [world_dir.x, world_dir.y, world_dir.z],
            atten_constant: light.attenuation_constant(),
            atten_linear: light.attenuation_linear(),
            atten_quadratic: light.attenuation_quadratic(),
            inner_cone: light.angle_inner_cone(),
            outer_cone: light.angle_outer_cone(),
        });
    }

    // ========== 4. Create and Save Scene Header ==========
    let header = BpkSceneHeader {
        world,
        materials,
        meshes: mesh_paths,
        diffuse_textures,
        normal_textures,
        rough_metal_textures,
    };
    
    archive.add_scene(internal_root, &header)?;
    
    println!("Scene imported to '{}'", internal_root);
    println!("  {} entities created", entity_count);
    println!("  {} punctual lights extracted", light_count);
    
    Ok(())
}

pub fn merge_scenes(
    archive: &mut BpkWriter,
    scene_a_path: &str,
    scene_b_path: &str,
    mut header_a: BpkSceneHeader,
    header_b: BpkSceneHeader,
    output_path: &str
) -> anyhow::Result<()> {
    init_component_registry();
    
    println!("Merging scenes: '{}' and '{}'", scene_a_path, scene_b_path);
    

    let mesh_offset = header_a.meshes.len() as u32;
    let diffuse_offset = header_a.diffuse_textures.len() as u32;
    let normal_offset = header_a.normal_textures.len() as u32;
    let rough_metal_offset = header_a.rough_metal_textures.len() as u32;

    // 1. Merge resource paths
    header_a.meshes.extend(header_b.meshes);
    header_a.diffuse_textures.extend(header_b.diffuse_textures);
    header_a.normal_textures.extend(header_b.normal_textures);
    header_a.rough_metal_textures.extend(header_b.rough_metal_textures);

    // 2. Merge materials with remapping
    for mut mat in header_b.materials {
        if let Some(ref mut idx) = mat.diffuse_tex_index { *idx += diffuse_offset; }
        if let Some(ref mut idx) = mat.normal_tex_index { *idx += normal_offset; }
        if let Some(ref mut idx) = mat.rough_metal_tex_index { *idx += rough_metal_offset; }
        header_a.materials.push(mat);
    }

    // 3. Merge Worlds manually
    let mut entity_count = 0u32;
    for entity_b in header_b.world.iter_entities() {
        let entity_new = header_a.world.spawn();
        entity_count += 1;

        if let Some(comp) = header_b.world.get::<TransformComponent>(entity_b) {
            header_a.world.insert(entity_new, comp.clone());
        }

        if let Some(mut comp) = header_b.world.get::<MeshComponent>(entity_b).cloned() {
            comp.mesh_id += mesh_offset;
            header_a.world.insert(entity_new, comp);
        }

        if let Some(mut comp) = header_b.world.get::<DiffuseComponent>(entity_b).cloned() {
            comp.index += diffuse_offset;
            header_a.world.insert(entity_new, comp);
        }

        if let Some(mut comp) = header_b.world.get::<NormalComponent>(entity_b).cloned() {
            comp.index += normal_offset;
            header_a.world.insert(entity_new, comp);
        }

        if let Some(mut comp) = header_b.world.get::<RoughMetalComponent>(entity_b).cloned() {
            comp.index += rough_metal_offset;
            header_a.world.insert(entity_new, comp);
        }
    }

    // 4. Save merged scene
    archive.add_scene(output_path, &header_a)?;
    
    println!("Merged scenes into '{}'", output_path);
    println!("  {} entities from Scene B merged", entity_count);

    Ok(())
}


/// Import an image with explicit channel count
/// - 1 channel: R8_UNORM (for roughness, metallic)
/// - 4 channels: R8G8B8A8_UNORM (for diffuse, normal)
pub fn import_image_typed(archive: &mut BpkWriter, image_path: &Path, internal_path: &str, channels: u8) -> anyhow::Result<()> {
    let ext = image_path.extension().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
    
    if ext == "exr" {
        // EXR files use their own channel detection (HDR floats)
        let image = read_first_flat_layer_from_file(image_path)?;
        let resolution = image.attributes.display_window.size;
        let width = resolution.width() as u32;
        let height = resolution.height() as u32;
        
        let exr_channels = &image.layer_data.channel_data.list;
        let channel_count = exr_channels.len();
        
        if channel_count == 0 {
            bail!("EXR file has no channels");
        }
        
        let pixel_count = (width * height) as usize;
        
        // Detect sample type from first channel
        #[derive(Clone, Copy)]
        enum SampleType { F16, F32, U32 }
        
        let sample_type = match &exr_channels[0].sample_data {
            FlatSamples::F16(_) => SampleType::F16,
            FlatSamples::F32(_) => SampleType::F32,
            FlatSamples::U32(_) => SampleType::U32,
        };
        
        fn find_channel<S>(channels: &[AnyChannel<S>], names: &[&str]) -> Option<usize> {
            for (i, c) in channels.iter().enumerate() {
                if names.iter().any(|&n| c.name.to_string().to_lowercase() == n.to_lowercase() || c.name.to_string().to_lowercase().ends_with(&format!(".{}", n.to_lowercase()))) {
                    return Some(i);
                }
            }
            None
        }

        let r_idx = find_channel(exr_channels, &["R", "Red", "X"]);
        let g_idx = find_channel(exr_channels, &["G", "Green", "Y"]);
        let b_idx = find_channel(exr_channels, &["B", "Blue", "Z"]);
        let a_idx = find_channel(exr_channels, &["A", "Alpha", "W"]);

        // Determine channel indices to use
        let usage_indices: Vec<usize> = if r_idx.is_some() && g_idx.is_some() && b_idx.is_some() && a_idx.is_some() {
            vec![r_idx.unwrap(), g_idx.unwrap(), b_idx.unwrap(), a_idx.unwrap()]
        } else if r_idx.is_some() && g_idx.is_some() && b_idx.is_some() {
            vec![r_idx.unwrap(), g_idx.unwrap(), b_idx.unwrap()]
        } else if r_idx.is_some() && g_idx.is_some() {
            vec![r_idx.unwrap(), g_idx.unwrap()]
        } else if r_idx.is_some() {
            vec![r_idx.unwrap()]
        } else if channel_count == 1 {
            vec![0]
        } else if channel_count == 2 {
            vec![0, 1]
        } else if channel_count == 3 {
            vec![0, 1, 2]
        } else if channel_count >= 4 {
            vec![0, 1, 2, 3]
        } else {
            bail!("Unsure how to map {} channels", channel_count);
        };
        
        let num_channels = usage_indices.len();
        
        // Select format based on sample type and channel count
        let format = match (sample_type, num_channels) {
            (SampleType::F16, 1) => vk::Format::R16_SFLOAT,
            (SampleType::F16, 2) => vk::Format::R16G16_SFLOAT,
            (SampleType::F16, 3) => vk::Format::R16G16B16_SFLOAT,
            (SampleType::F16, 4) => vk::Format::R16G16B16A16_SFLOAT,
            (SampleType::F32, 1) => vk::Format::R32_SFLOAT,
            (SampleType::F32, 2) => vk::Format::R32G32_SFLOAT,
            (SampleType::F32, 3) => vk::Format::R32G32B32_SFLOAT,
            (SampleType::F32, 4) => vk::Format::R32G32B32A32_SFLOAT,
            (SampleType::U32, 1) => vk::Format::R32_UINT,
            (SampleType::U32, 2) => vk::Format::R32G32_UINT,
            (SampleType::U32, 3) => vk::Format::R32G32B32_UINT,
            (SampleType::U32, 4) => vk::Format::R32G32B32A32_UINT,
            _ => bail!("Unsure how to map {} channels", num_channels),
        };
        
        // Build raw data based on sample type
        let bytes_per_sample = match sample_type {
            SampleType::F16 => 2,
            SampleType::F32 | SampleType::U32 => 4,
        };
        
        let mut raw_data = Vec::with_capacity(pixel_count * num_channels * bytes_per_sample);
        
        for i in 0..pixel_count {
            for &c_idx in &usage_indices {
                match &exr_channels[c_idx].sample_data {
                    FlatSamples::F16(vec) => {
                        raw_data.extend_from_slice(&vec[i].to_bits().to_ne_bytes());
                    }
                    FlatSamples::F32(vec) => {
                        raw_data.extend_from_slice(&vec[i].to_ne_bytes());
                    }
                    FlatSamples::U32(vec) => {
                        raw_data.extend_from_slice(&vec[i].to_ne_bytes());
                    }
                }
            }
        }
        
        archive.add_image(internal_path, width, height, 1, format, &raw_data)?;

    } else {
        let img = ImageReader::open(image_path)?.decode()?;
        let mut width = img.width();
        let mut height = img.height();
        
        // Store base LOD (LOD 0)
        match channels {
            1 => {
                // Extract just R channel from RGBA (keeps linear space, unlike to_luma8())
                let rgba = img.to_rgba8();
                let data: Vec<u8> = rgba.pixels().map(|p| p[0]).collect();
                archive.add_image(internal_path, width, height, 1, vk::Format::R8_UNORM, &data)?;
            }
            _ => {
                let data = img.to_rgba8().into_raw();
                archive.add_image(internal_path, width, height, 1, vk::Format::R8G8B8A8_UNORM, &data)?;
            }
        }
        
        // Generate LOD chain
        let mut current_img = img;
        let mut lod_level = 1u32;
        
        while width > 1 || height > 1 {
            width = (width / 2).max(1);
            height = (height / 2).max(1);
            
            current_img = current_img.resize_exact(width, height, FilterType::Lanczos3);
            
            let lod_path = format!("{}.LOD_{}", internal_path, lod_level);
            
            match channels {
                1 => {
                    // Extract just R channel from RGBA (keeps linear space)
                    let rgba = current_img.to_rgba8();
                    let data: Vec<u8> = rgba.pixels().map(|p| p[0]).collect();
                    archive.add_image(&lod_path, width, height, 1, vk::Format::R8_UNORM, &data)?;
                }
                _ => {
                    let data = current_img.to_rgba8().into_raw();
                    archive.add_image(&lod_path, width, height, 1, vk::Format::R8G8B8A8_UNORM, &data)?;
                }
            }
            
            lod_level += 1;
        }

        
        println!("Generated {} LOD levels", lod_level);
    }
    
    println!("Imported image to '{}' ({} channels)", internal_path, channels);
    Ok(())
}

/// Import an image with default 4 channels (RGBA)
pub fn import_image(archive: &mut BpkWriter, image_path: &Path, internal_path: &str) -> anyhow::Result<()> {
    import_image_typed(archive, image_path, internal_path, 4)
}

pub fn import_auto(archive: &mut BpkWriter, source_path: &Path, internal_path: &str) -> anyhow::Result<()> {
    let ext = source_path.extension().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
    match ext.as_str() {
        "usd" | "usda" | "fbx" | "gltf" | "glb" => {
            // Full scene import
            import_scene(archive, source_path, internal_path)
        },
        "obj" | "blend" | "ply" | "stl" | "dae" => {
             // Single mesh import
             import_meshlet_mesh(archive, source_path, internal_path)
        },
        "png" | "jpg" | "jpeg" | "tga" | "bmp" | "exr" | "hdr" => {
            import_image(archive, source_path, internal_path)
        },
        _ => {
            // Default raw file import
            let data = std::fs::read(source_path).context(format!("Failed to read source file {:?}", source_path))?;
            archive.add_item(internal_path, data)?;
            println!("Added '{}' to archive.", internal_path);
            Ok(())
        }
    }
}
