// ported clusterlod.h from meshoptimizer

#![allow(dead_code)]

#[repr(u32)]
enum Simplify {
    /* Do not move vertices that are located on the topological border (vertices on triangle edges that don't have a paired triangle). Useful for simplifying portions of the larger mesh. */
    LockBorder = 1 << 0,
    /* Improve simplification performance assuming input indices are a sparse subset of the mesh. Note that error becomes relative to subset extents. */
    Sparse = 1 << 1,
    /* Treat error limit and resulting error as absolute instead of relative to mesh extents. */
    ErrorAbsolute = 1 << 2,
    /* Remove disconnected parts of the mesh during simplification incrementally, regardless of the topological restrictions inside components. */
    Prune = 1 << 3,
    /* Produce more regular triangle sizes and shapes during simplification, at some cost to geometric and attribute quality. */
    Regularize = 1 << 4,
    /* Experimental: Allow collapses across attribute discontinuities, except for vertices that are tagged with meshopt_SimplifyVertex_Protect in vertex_lock. */
    Permissive = 1 << 5,
}

#[repr(u32)]
enum SimplifyVertex {
    /* Do not move this vertex. */
    Lock = 1 << 0,
    /* Protect attribute discontinuity at this vertex; must be used together with meshopt_SimplifyPermissive option. */
    Protect = 1 << 1,
}

#[derive(Clone, Debug)]
pub struct ClodConfig {
    // configuration of each cluster, maps to meshopt_buildMeshlets* parameters
    pub max_vertices: usize,
    pub min_triangles: usize,
    pub max_triangles: usize,

    // partitioning setup, maps to meshopt_partitionClusters parameters (plus optional partition sorting)
    // note: partition size is the target size, not maximum, actual partitions may be up to 1/3 larger (e.g. target 24 results in maximum 32)
    pub partition_spatial: bool,
    pub partition_sort: bool,
    pub partition_size: usize,

    // clusterization setup, maps to meshopt_buildMeshletsSpatial / meshopt_buildMeshletsFlex
    pub cluster_spatial: bool,
    pub cluster_fill_weight: f32,
    pub cluster_split_factor: f32,

    // every level aims to reduce the number of triangles by ratio, and considers clusters that don't reach the threshold stuck
    pub simplify_ratio: f32,
    pub simplify_threshold: f32,

    // to compute the error of simplified clusters, we use the formula that combines previous accumulated error as follows:
    // max(previous_error * simplify_error_merge_previous, current_error) + current_error * simplify_error_merge_additive
    pub simplify_error_merge_previous: f32,
    pub simplify_error_merge_additive: f32,

    // amplify the error of clusters that go through sloppy simplification to account for appearance degradation
    pub simplify_error_factor_sloppy: f32,

    // experimental: limit error by edge length, aiming to remove subpixel triangles even if the attribute error is high
    pub simplify_error_edge_limit: f32,

    // use permissive simplification instead of regular simplification (make sure to use attribute_protect_mask if this is set!)
    pub simplify_permissive: f32,

    // use permissive or sloppy simplification but only if regular simplification gets stuck
    pub simplify_fallback_permissive: bool,
    pub simplify_fallback_sloppy: bool,

    // use regularization during simplification to make triangle density more uniform, at some cost to overall triangle count, recommended for deformable objects
    pub simplify_regularize: bool,

    // should clodCluster::bounds be computed based on the geometry of each cluster
    pub optimize_bounds: bool,

    // should clodCluster::indices be optimized for locality, helps with rasterization performance and ray tracing performance in fast-build modes
    pub optimize_clusters: bool,
}

#[derive(Clone, Debug)]
pub struct ClodMesh<'a> {
    // input triangle indices
    pub indices: &'a [u32],

    // total vertex count
    pub vertex_count: usize,

    // input vertex positions; must be 3 floats per vertex
    pub vertex_positions: &'a [f32],
    pub vertex_position_stride: usize,

    // input vertex attributes; used for attribute-aware simplification and permissive simplification
    pub vertex_attributes: &'a [f32],
    pub vertex_attribute_stride: usize,

    // input vertex locks; allows to preserve additional seams (when not using attribute_protect_mask) or lock vertices via meshopt_SimplifyVertex_* flags
    pub vertex_lock: &'a [u8],

    // attribute weights for attribute-aware simplification; maps to meshopt_simplifyWithAttributes parameters
    pub attribute_weights: &'a [f32],
    pub attribute_count: usize,

    // attribute mask to flag attribute discontinuities for permissive simplification; mask (1<<K) corresponds to attribute K
    pub attribute_protect_mask: u32,
}

// To compute approximate (perspective) projection error of a cluster in screen space (0..1; multiply by screen height to get pixels):
// - camera_proj is projection[1][1], or cot(fovy/2); camera_znear is *positive* near plane distance
// - for simplicity, we ignore perspective distortion and use rotationally invariant projection size estimation
// - return: bounds.error / max(distance(bounds.center, camera_position) - bounds.radius, camera_znear) * (camera_proj * 0.5f)
#[derive(Clone, Debug)]
pub struct ClodBounds {
    // sphere bounds, in mesh coordinate space
    pub center: [f32; 3],
    pub radius: f32,

    // combined simplification error, in mesh coordinate space
    pub error: f32
}

#[derive(Clone, Debug)]
pub struct ClodCluster<'a> {
    // index of more refined group (with more triangles) that produced this cluster during simplification, or -1 for original geometry
    pub refined: i32,

    // cluster bounds; should only be used for culling, as bounds.error is not monotonic across DAG
    pub bounds: ClodBounds,

    // cluster indices; refer to the original mesh vertex buffer
    pub indices: &'a [u32],
    pub index_count: usize,

    // cluster vertex count; indices[] has vertex_count unique entries
    pub vertex_count: usize,
}

#[derive(Clone, Debug)]
pub struct ClodGroup {
    // DAG level the group was generated at
    pub depth: i32,

    // simplified group bounds (reflects error for clusters with clodCluster::refined == group id; error is FLT_MAX for terminal groups)
    // cluster should be rendered if:
    // 1. clodGroup::simplified for the group it's in is over error threshold
    // 2. cluster.refined is -1 *or* clodGroup::simplified for groups[cluster.refined].simplified is at or under error threshold
    pub simplified: ClodBounds,
}

// gets called for each group in sequence
// returned value gets saved for clusters emitted from this group (clodCluster::refined)
pub type ClodOutput<'a> = Box<dyn FnMut(ClodGroup, &[ClodCluster]) -> i32 + 'a>;

// IMPLEMENTATION
// For reference, see the original Nanite paper:
// Brian Karis. Nanite: A Deep Dive. 2021

use meshopt::*;
use std::mem;
use std::mem::offset_of;

// Internal cluster representation used during DAG construction.
struct Cluster {
    vertices: usize,
    indices: Vec<u32>,
    group: i32,
    refined: i32,
    bounds: ClodBounds,
}

/// Helper to create a VertexDataAdapter from raw position floats with a given stride in bytes.
fn make_adapter(positions: &[f32], vertex_count: usize, stride: usize) -> VertexDataAdapter<'_> {
    let data: &[u8] = unsafe {
        std::slice::from_raw_parts(positions.as_ptr() as *const u8, vertex_count * stride)
    };
    VertexDataAdapter::new(data, stride, 0).unwrap()
}

fn bounds_compute(mesh: &ClodMesh, indices: &[u32], error: f32) -> ClodBounds {
    let adapter = make_adapter(mesh.vertex_positions, mesh.vertex_count, mesh.vertex_position_stride);
    let bounds = compute_cluster_bounds(indices, &adapter);

    ClodBounds {
        center: [bounds.center[0], bounds.center[1], bounds.center[2]],
        radius: bounds.radius,
        error,
    }
}

fn bounds_merge(clusters: &[Cluster], group: &[i32]) -> ClodBounds {
    // Collect per-cluster bounds for sphere merging
    let bounds_data: Vec<ClodBounds> = group.iter().map(|&j| clusters[j as usize].bounds.clone()).collect();

    // Build flat byte buffer with center + radius interleaved at ClodBounds stride
    let bounds_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            bounds_data.as_ptr() as *const u8,
            bounds_data.len() * size_of::<ClodBounds>(),
        )
    };
    
    let merged = compute_sphere_bounds(
        PositionDataAdapter {
            data: bounds_bytes,
            position_count: bounds_data.len(),
            position_stride: size_of::<ClodBounds>(),
            position_offset: offset_of!(ClodBounds, center)
        },
        Some(RadiusDataAdapter {
            data: bounds_bytes,
            radius_count: bounds_data.len(),
            radius_stride: size_of::<ClodBounds>(),
            radius_offset: offset_of!(ClodBounds, radius)
        }),
    );

    // merged bounds error must be conservative wrt cluster errors
    let max_error = group.iter()
        .map(|&j| clusters[j as usize].bounds.error)
        .fold(0.0f32, f32::max);

    ClodBounds {
        center: merged.center,
        radius: merged.radius,
        error: max_error,
    }
}

fn clusterize(config: &ClodConfig, mesh: &ClodMesh, indices: &[u32]) -> Vec<Cluster> {
    let adapter = make_adapter(mesh.vertex_positions, mesh.vertex_count, mesh.vertex_position_stride);

    let meshlets = if config.cluster_spatial {
        build_meshlets_spatial(
            indices, &adapter,
            config.max_vertices, config.min_triangles, config.max_triangles,
            config.cluster_fill_weight,
        )
    } else {
        build_meshlets_flex(
            indices, &adapter,
            config.max_vertices, config.min_triangles, config.max_triangles,
            0.0, config.cluster_split_factor,
        )
    };

    // note: meshopt's build_meshlets* functions already call optimizeMeshlet internally via finalize_meshlets,
    // so we don't need a separate optimize_clusters step here (the Rust crate does it automatically).

    let mut clusters = Vec::with_capacity(meshlets.len());

    for i in 0..meshlets.len() {
        let meshlet = meshlets.get(i);

        // note: we discard meshlet-local indices; they can be recovered by the caller using clod_local_indices
        let global_indices: Vec<u32> = meshlet.triangles.iter()
            .map(|&t| meshlet.vertices[t as usize])
            .collect();

        clusters.push(Cluster {
            vertices: meshlet.vertices.len(),
            indices: global_indices,
            group: -1,
            refined: -1,
            bounds: ClodBounds { center: [0.0; 3], radius: 0.0, error: 0.0 },
        });
    }

    clusters
}

fn partition(
    config: &ClodConfig,
    mesh: &ClodMesh,
    clusters: &[Cluster],
    pending: &[i32],
    remap: &[u32],
) -> Vec<Vec<i32>> {
    if pending.len() <= config.partition_size {
        return vec![pending.to_vec()];
    }

    let mut cluster_indices: Vec<u32> = Vec::new();
    let mut cluster_counts: Vec<u32> = Vec::with_capacity(pending.len());

    // copy cluster index data into a flat array for partitioning
    let total_index_count: usize = pending.iter()
        .map(|&p| clusters[p as usize].indices.len())
        .sum();
    cluster_indices.reserve(total_index_count);

    for &p in pending {
        let cluster = &clusters[p as usize];
        cluster_counts.push(cluster.indices.len() as u32);
        for &idx in &cluster.indices {
            cluster_indices.push(remap[idx as usize]);
        }
    }

    // partition clusters into groups; the output is a partition id per cluster
    let mut cluster_part: Vec<u32> = vec![0; pending.len()];
    let partition_count = if config.partition_spatial {
        let adapter = make_adapter(mesh.vertex_positions, remap.len(), mesh.vertex_position_stride);
        partition_clusters_with_positions(
            &mut cluster_part,
            &cluster_indices,
            &cluster_counts,
            &adapter,
            config.partition_size,
        )
    } else {
        partition_clusters(
            &mut cluster_part,
            &cluster_indices,
            &cluster_counts,
            remap.len(),
            config.partition_size,
        )
    };

    // preallocate partitions for worst case
    let mut partitions: Vec<Vec<i32>> = (0..partition_count)
        .map(|_| Vec::with_capacity(config.partition_size + config.partition_size / 3))
        .collect();

    let mut part_remap: Vec<u32> = Vec::new();

    if config.partition_sort {
        // compute partition points for sorting; any representative point will do, we use last cluster center for simplicity
        let mut partition_point: Vec<f32> = vec![0.0; partition_count * 3];
        for (i, &p) in pending.iter().enumerate() {
            let part_id = cluster_part[i] as usize;
            partition_point[part_id * 3..part_id * 3 + 3]
                .copy_from_slice(&clusters[p as usize].bounds.center);
        }

        // sort partitions spatially; the output is a remap table from old index (partition id) to new index
        part_remap.resize(partition_count, 0);
        unsafe {
            meshopt::ffi::meshopt_spatialSortRemap(
                part_remap.as_mut_ptr(),
                partition_point.as_ptr(),
                partition_count,
                size_of::<f32>() * 3,
            );
        }
    }

    // distribute clusters into partitions, applying spatial order if requested
    for (i, &p) in pending.iter().enumerate() {
        let part_id = if part_remap.is_empty() {
            cluster_part[i] as usize
        } else {
            part_remap[cluster_part[i] as usize] as usize
        };
        partitions[part_id].push(p);
    }

    // if connectivity-based partitioning produced all singletons (every cluster is its own group),
    // it means clusters are fully disconnected; fall back to grouping everything together
    // so that simplification can attempt to merge them (via sloppy fallback if needed)
    if partitions.iter().all(|p| p.len() <= 1) {
        return vec![pending.to_vec()];
    }

    partitions
}

fn lock_boundary(
    locks: &mut [u8],
    groups: &[Vec<i32>],
    clusters: &[Cluster],
    remap: &[u32],
    vertex_lock: &[u8],
) {
    // for each remapped vertex, use bit 7 as temporary storage to indicate that the vertex has been used by a different group previously
    for lock in locks.iter_mut() {
        *lock &= !((1u8 << 0) | (1u8 << 7));
    }

    for group in groups {
        // mark all remapped vertices as locked if seen by a prior group
        for &j in group {
            let cluster = &clusters[j as usize];
            for &v in &cluster.indices {
                let r = remap[v as usize] as usize;
                locks[r] |= locks[r] >> 7;
            }
        }

        // mark all remapped vertices as seen
        for &j in group {
            let cluster = &clusters[j as usize];
            for &v in &cluster.indices {
                let r = remap[v as usize] as usize;
                locks[r] |= 1u8 << 7;
            }
        }
    }

    for i in 0..locks.len() {
        let r = remap[i] as usize;

        // consistently lock all vertices with the same position; keep protect bit if set
        locks[i] = (locks[r] & 1) | (locks[i] & SimplifyVertex::Protect as u8);

        if !vertex_lock.is_empty() {
            locks[i] |= vertex_lock[i];
        }
    }
}

#[repr(C)]
struct SloppyVertex {
    x: f32,
    y: f32,
    z: f32,
    id: u32,
}

fn simplify_fallback(
    mesh: &ClodMesh,
    indices: &[u32],
    locks: &[u8],
    target_count: usize,
) -> (Vec<u32>, f32) {
    let positions_stride = mesh.vertex_position_stride / size_of::<f32>();

    // deindex the mesh subset to avoid calling simplifySloppy on the entire vertex buffer (which is prohibitively expensive without sparsity)
    let mut subset: Vec<SloppyVertex> = Vec::with_capacity(indices.len());
    let mut subset_locks: Vec<u8> = Vec::with_capacity(indices.len());

    for &v in indices {
        assert!((v as usize) < mesh.vertex_count);
        let v = v as usize;

        subset.push(SloppyVertex {
            x: mesh.vertex_positions[v * positions_stride + 0],
            y: mesh.vertex_positions[v * positions_stride + 1],
            z: mesh.vertex_positions[v * positions_stride + 2],
            id: v as u32,
        });
        subset_locks.push(locks[v]);
    }

    let mut lod: Vec<u32> = (0..indices.len() as u32).collect();

    // Build adapter over SloppyVertex array (position at offset 0, stride = sizeof(SloppyVertex))
    let sloppy_stride = size_of::<SloppyVertex>();
    let sloppy_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(subset.as_ptr() as *const u8, subset.len() * sloppy_stride)
    };
    let adapter = VertexDataAdapter::new(sloppy_bytes, sloppy_stride, 0).unwrap();

    let lock_bools: &[bool] = unsafe {
        std::slice::from_raw_parts(subset_locks.as_ptr() as *const bool, subset_locks.len())
    };

    let mut error = 0.0f32;
    lod = simplify_sloppy_with_locks(
        &lod, &adapter, &lock_bools,
        target_count, f32::MAX,
        Some(&mut error),
    );

    // convert error to absolute
    error *= simplify_scale(&adapter);

    // restore original vertex indices
    for idx in lod.iter_mut() {
        *idx = subset[*idx as usize].id;
    }

    (lod, error)
}

fn simplify(
    config: &ClodConfig,
    mesh: &ClodMesh,
    indices: &[u32],
    locks: &[u8],
    target_count: usize,
) -> (Vec<u32>, f32) {
    if target_count > indices.len() {
        return (indices.to_vec(), 0.0);
    }

    let adapter = make_adapter(mesh.vertex_positions, mesh.vertex_count, mesh.vertex_position_stride);
    let lock_bools = unsafe { std::slice::from_raw_parts(locks.as_ptr() as *const bool, locks.len()) };

    let mut options = SimplifyOptions::Sparse | SimplifyOptions::ErrorAbsolute;
    if config.simplify_permissive > 0.0 {
        options |= SimplifyOptions::Permissive;
    }
    if config.simplify_regularize {
        options |= SimplifyOptions::Regularize;
    }

    let mut error = 0.0f32;
    let mut lod = simplify_with_attributes_and_locks(
        indices, &adapter,
        mesh.vertex_attributes, mesh.attribute_weights,
        mesh.vertex_attribute_stride,
        &lock_bools,
        target_count, f32::MAX,
        options,
        Some(&mut error),
    );

    if lod.len() > target_count && config.simplify_fallback_permissive && config.simplify_permissive <= 0.0 {
        lod = simplify_with_attributes_and_locks(
            indices, &adapter,
            mesh.vertex_attributes, mesh.attribute_weights,
            mesh.vertex_attribute_stride,
            &lock_bools,
            target_count, f32::MAX,
            options | SimplifyOptions::Permissive,
            Some(&mut error),
        );
    }

    // while it's possible to call simplifySloppy directly, it doesn't support sparsity or absolute error, so we need to do some extra work
    if lod.len() > target_count && config.simplify_fallback_sloppy {
        let (sloppy_lod, sloppy_error) = simplify_fallback(mesh, indices, locks, target_count);
        lod = sloppy_lod;
        error = sloppy_error * config.simplify_error_factor_sloppy; // scale error up to account for appearance degradation
    }

    // optionally limit error by edge length, aiming to remove subpixel triangles even if the attribute error is high
    if config.simplify_error_edge_limit > 0.0 {
        let positions_stride = mesh.vertex_position_stride / mem::size_of::<f32>();
        let mut max_edge_sq: f32 = 0.0;

        for tri in indices.chunks(3) {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            assert!(a < mesh.vertex_count && b < mesh.vertex_count && c < mesh.vertex_count);

            let va = &mesh.vertex_positions[a * positions_stride..];
            let vb = &mesh.vertex_positions[b * positions_stride..];
            let vc = &mesh.vertex_positions[c * positions_stride..];

            // compute squared edge lengths
            let eab = (va[0] - vb[0]).powi(2) + (va[1] - vb[1]).powi(2) + (va[2] - vb[2]).powi(2);
            let eac = (va[0] - vc[0]).powi(2) + (va[1] - vc[1]).powi(2) + (va[2] - vc[2]).powi(2);
            let ebc = (vb[0] - vc[0]).powi(2) + (vb[1] - vc[1]).powi(2) + (vb[2] - vc[2]).powi(2);

            let emax = eab.max(eac).max(ebc);
            let emin = eab.min(eac).min(ebc);

            // we prefer using min edge length to reduce the number of triangles <1px thick, but need some stopgap for thin and long triangles like wires
            max_edge_sq = max_edge_sq.max(emin.max(emax / 4.0));
        }

        // adjust the error to limit it for dense clusters based on edge lengths
        error = error.min(max_edge_sq.sqrt() * config.simplify_error_edge_limit);
    }

    (lod, error)
}

fn output_group<'a>(
    config: &ClodConfig,
    mesh: &ClodMesh,
    clusters: &[Cluster],
    group: &[i32],
    simplified: &ClodBounds,
    depth: i32,
    output: &mut ClodOutput,
) -> i32 {
    let group_clusters: Vec<ClodCluster<'_>> = group.iter().map(|&j| {
        let cluster = &clusters[j as usize];
        let bounds = if config.optimize_bounds && cluster.refined != -1 {
            bounds_compute(mesh, &cluster.indices, cluster.bounds.error)
        } else {
            cluster.bounds.clone()
        };
        ClodCluster {
            refined: cluster.refined,
            bounds,
            indices: &cluster.indices,
            index_count: cluster.indices.len(),
            vertex_count: cluster.vertices,
        }
    }).collect();

    let clod_group = ClodGroup {
        depth,
        simplified: simplified.clone(),
    };

    output(clod_group, &group_clusters)
}

impl ClodConfig {
    // default configuration optimized for rasterization
    pub fn clod_default_config(max_triangles: usize) -> ClodConfig {
        assert!(max_triangles >= 4 && max_triangles <= 256);
        let mut min_triangles = (max_triangles / 3) as u32;
        min_triangles &= !3u32;

        ClodConfig {
            max_vertices: max_triangles,
            min_triangles: min_triangles as usize,
            max_triangles,

            partition_spatial: true,
            partition_sort: false,
            partition_size: 16,

            cluster_spatial: false,
            cluster_fill_weight: 0.0,
            cluster_split_factor: 2.0,

            simplify_ratio: 0.5,
            simplify_threshold: 0.85,
            simplify_error_merge_previous: 1.0,
            simplify_error_merge_additive: 0.0,
            simplify_error_factor_sloppy: 2.0,
            simplify_error_edge_limit: 0.0,
            simplify_permissive: 1.0, // note: by default we run in permissive mode, but it's also possible to disable that and use it only as a fallback
            simplify_fallback_permissive: false,
            simplify_fallback_sloppy: true,
            simplify_regularize: false,

            optimize_bounds: false,
            optimize_clusters: true,
        }
    }

    // default configuration optimized for ray tracing
    pub fn clod_default_config_rt(max_triangles: usize) -> ClodConfig {
        let mut config = Self::clod_default_config(max_triangles);

        // for ray tracing, we may want smaller clusters when that improves BVH quality further; for maximum ray tracing performance this could be reduced even further
        config.min_triangles = max_triangles / 4;

        // by default, we use larger max_vertices for RT; the vertex count is not important for ray tracing performance, and this helps improve cluster utilization
        config.max_vertices = 256.min(max_triangles * 2);

        config.cluster_spatial = true;
        config.cluster_fill_weight = 0.5;

        config
    }

    // build cluster LOD hierarchy, calling output callbacks as new clusters and groups are generated
    // returns the total number of clusters produced
    pub fn clod_build(&self, mesh: &ClodMesh, output: &mut ClodOutput) -> usize {
        assert!(mesh.vertex_attribute_stride % size_of::<f32>() == 0);
        assert!(mesh.attribute_count * size_of::<f32>() <= mesh.vertex_attribute_stride);
        assert!(mesh.attribute_protect_mask < (1u32 << (mesh.vertex_attribute_stride / size_of::<f32>())));

        let mut locks: Vec<u8> = vec![0; mesh.vertex_count];

        // for cluster connectivity, we need a position-only remap that maps vertices with the same position to the same index
        let adapter = make_adapter(mesh.vertex_positions, mesh.vertex_count, mesh.vertex_position_stride);
        let remap = generate_position_remap(&adapter);

        // set up protect bits on UV seams for permissive mode
        if mesh.attribute_protect_mask != 0 {
            let max_attributes = mesh.vertex_attribute_stride / size_of::<f32>();

            for i in 0..mesh.vertex_count {
                let r = remap[i] as usize; // canonical vertex with the same position

                for j in 0..max_attributes {
                    if r != i
                        && (mesh.attribute_protect_mask & (1u32 << j)) != 0
                        && mesh.vertex_attributes[i * max_attributes + j]
                        != mesh.vertex_attributes[r * max_attributes + j]
                    {
                        locks[i] |= SimplifyVertex::Protect as u8;
                    }
                }
            }
        }

        // initial clusterization splits the original mesh
        let mut clusters = clusterize(self, mesh, mesh.indices);

        // compute initial precise bounds; subsequent bounds will be using group-merged bounds
        for cluster in clusters.iter_mut() {
            cluster.bounds = bounds_compute(mesh, &cluster.indices, 0.0);
        }

        let mut pending: Vec<i32> = (0..clusters.len() as i32).collect();
        let mut depth: i32 = 0;

        // merge and simplify clusters until we can't merge anymore
        while pending.len() > 1 {
            let groups = partition(self, mesh, &clusters, &pending, &remap);

            pending.clear();

            // mark boundaries between groups with a lock bit to avoid gaps in simplified result
            lock_boundary(&mut locks, &groups, &clusters, &remap, mesh.vertex_lock);

            // every group needs to be simplified now
            for group in &groups {
                let mut merged: Vec<u32> = Vec::with_capacity(group.len() * self.max_triangles * 3);
                for &j in group {
                    merged.extend_from_slice(&clusters[j as usize].indices);
                }

                // ensure we request at least 1 triangle to avoid 0-target destroying all geometry
                let target_size = (((merged.len() / 3) as f32 * self.simplify_ratio) as usize * 3).max(3);

                // enforce bounds and error monotonicity
                // note: it is incorrect to use the precise bounds of the merged or simplified mesh, because this may violate monotonicity
                let mut bounds = bounds_merge(&clusters, group);

                let (simplified, error) = simplify(self, mesh, &merged, &locks, target_size);

                // if simplification returned empty, treat as terminal to avoid silently losing clusters
                if simplified.is_empty() {
                    bounds.error = f32::MAX;
                    output_group(self, mesh, &clusters, group, &bounds, depth, output);
                    continue;
                }

                if simplified.len() as f32 > merged.len() as f32 * self.simplify_threshold {
                    bounds.error = f32::MAX; // terminal group, won't simplify further
                    output_group(self, mesh, &clusters, group, &bounds, depth, output);
                    continue; // simplification is stuck; abandon the merge
                }

                // enforce error monotonicity (with an optional hierarchical factor to separate transitions more)
                bounds.error = (bounds.error * self.simplify_error_merge_previous).max(error)
                    + error * self.simplify_error_merge_additive;

                // output the new group with all clusters; the resulting id will be recorded in new clusters as ClodCluster::refined
                let refined = output_group(self, mesh, &clusters, group, &bounds, depth, output);

                // discard clusters from the group - they won't be used anymore
                for &j in group {
                    clusters[j as usize].indices = Vec::new();
                }

                let split = clusterize(self, mesh, &simplified);

                let terminal = groups.len() == 1 && split.len() > 1;
                let mut created = Vec::with_capacity(split.len());
                for mut cluster in split {
                    cluster.refined = refined;

                    // update cluster group bounds to the group-merged bounds; this ensures that we compute the group bounds for whatever group this cluster will be part of conservatively
                    cluster.bounds = bounds.clone();

                    clusters.push(cluster);
                    created.push(clusters.len() as i32 - 1);
                }
                if terminal {
                    let mut root = bounds.clone();
                    root.error = f32::MAX;
                    output_group(self, mesh, &clusters, &created, &root, depth + 1, output);
                } else {
                    pending.extend(created);
                }
            }

            depth += 1;
        }

        if !pending.is_empty() {
            assert_eq!(pending.len(), 1);
            let mut bounds = clusters[pending[0] as usize].bounds.clone();
            bounds.error = f32::MAX; // terminal group, won't simplify further

            output_group(self, mesh, &clusters, &pending, &bounds, depth, output);
        }

        clusters.len()
    }

    // extract meshlet-local indices from cluster indices produced by clod_build
    // fills triangles[] and vertices[] such that vertices[triangles[i]] == indices[i]
    // returns number of unique vertices (which will be equal to ClodCluster::vertex_count)
    pub fn clod_local_indices(vertices: &mut [u32], triangles: &mut [u8], indices: &[u32]) -> usize {
        let mut unique: usize = 0;

        // direct mapped cache for fast lookups based on low index bits; inspired by vk_lod_clusters from NVIDIA
        let mut cache: [i16; 1024] = [-1i16; 1024];

        for (i, &v) in indices.iter().enumerate() {
            let key = (v as usize) & (cache.len() - 1);
            let c = cache[key];

            // fast path: vertex has been seen before
            if c >= 0 && vertices[c as usize] == v {
                triangles[i] = c as u8;
                continue;
            }

            // fast path: vertex has never been seen before
            if c < 0 {
                cache[key] = unique as i16;
                triangles[i] = unique as u8;
                vertices[unique] = v;
                unique += 1;
                continue;
            }

            // slow path: hash collision with a different vertex, so we need to look through all vertices
            let mut pos: i32 = -1;
            for j in 0..unique {
                if vertices[j] == v {
                    pos = j as i32;
                    break;
                }
            }

            if pos < 0 {
                pos = unique as i32;
                vertices[unique] = v;
                unique += 1;
            }

            cache[key] = pos as i16;
            triangles[i] = pos as u8;
        }

        assert!(unique <= 256);
        unique
    }
}

/*
 * Copyright (c) 2016-2026 Arseny Kapoulkine
 *
 * Permission is hereby granted, free of charge, to any person
 * obtaining a copy of this software and associated documentation
 * files (the "Software"), to deal in the Software without
 * restriction, including without limitation the rights to use,
 * copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following
 * conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
 * OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
 * HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
 * WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */
