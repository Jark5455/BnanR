//! Per-cluster signed distance field baking.
//!
//! Only the finest LOD's clusters are baked (the runtime's static global field never samples
//! coarser LODs) — the caller passes just that LOD's groups. Voxels are kept roughly constant
//! sized in *world* space, so a mesh instanced at several world scales gets one volume per scale
//! bucket (`local_voxel = world_voxel / scale`).
//!
//! The volume is sized by the "spherical approximation" rule: outside the volume we intend to
//! approximate the distance with a fitted sphere `|p - center| - r_eff`. We grow the volume
//! until that approximation has < 5% relative error on the volume boundary (error decreases
//! outward, so the boundary is the worst case), then clamp the extent up to the cluster bbox
//! so the box always contains the geometry.
//!
//! Sign is derived from the surface normal: at the closest surface point we barycentrically
//! interpolate the cluster's angle-weighted vertex pseudonormals and take the sign of the dot
//! with `(p - closest)`.

use anyhow::Result;
use cgmath::{InnerSpace, Vector3};
use rayon::prelude::*;

use bnan_resource::clod_shaderio::{AABBox, GroupStorageObject};
use bnan_resource::sdf::{f32_to_f16_bits, ClusterSdfDesc, ClusterSdfVolume, GroupSdfStorage};

/// Target voxel pitch in world units. SDFs are baked per instance scale so this stays roughly
/// constant in world space regardless of how a mesh is scaled in the scene.
pub const SDF_WORLD_VOXEL_SIZE: f32 = 0.1;

/// Hard cap on grid samples per axis. A cluster whose bbox needs more than this many samples at
/// the world voxel pitch is TILED into several ≤`SDF_MAX_DIM` bricks (at the constant pitch)
/// instead of coarsening one volume to fit — coarsening produced a single scene-spanning low-res
/// desc whose gdf footprint exceeded the splat span cap and got dropped (hole in the field),
/// and whose blocky seeds caused JFA Voronoi streaks. Bricks keep the pitch fine and the footprint
/// small. See `size_cluster_volumes`.
pub const SDF_MAX_DIM: u32 = 48;

/// World-space half-thickness of the seed band a brick must contain around the cluster surface.
/// Each brick is padded this far past the cluster bbox so the runtime splat band (a few gdf
/// voxels) stays inside the baked volume on every face; bricks whose region can't reach the
/// surface within this margin are pruned (no desc emitted).
pub const SDF_BRICK_MARGIN: f32 = 1.0;

/// Relative-error tolerance for the far-field spherical approximation that sizes the volume.
pub const SDF_SPHERE_ERROR_TOL: f32 = 0.05;

/// Reduce a set of per-instance world scales to representative buckets (one per log2 step).
/// Empty input falls back to unit scale.
pub fn scale_buckets(instance_scales: &[f32]) -> Vec<f32> {
    use std::collections::BTreeSet;
    let mut ks: BTreeSet<i32> = BTreeSet::new();
    for &s in instance_scales {
        if s.is_finite() && s > 1e-6 {
            ks.insert(s.log2().round() as i32);
        }
    }
    if ks.is_empty() {
        return vec![1.0];
    }
    ks.into_iter().map(|k| 2.0f32.powi(k)).collect()
}

/// Bake SDFs for every group. Returns one [`GroupSdfStorage`] per group (same order).
/// One mesh's groups plus the world scales it is instanced at.
pub struct MeshSdfInput<'a> {
    pub groups: &'a [GroupStorageObject],
    pub scales: &'a [f32],
}

/// Bake SDFs for a single mesh (convenience wrapper over [`build_scene_sdfs`]).
pub fn build_mesh_sdfs(
    groups: &[GroupStorageObject],
    scales: &[f32],
    world_voxel: f32,
) -> Result<Vec<GroupSdfStorage>> {
    let mut per_mesh = build_scene_sdfs(&[MeshSdfInput { groups, scales }], world_voxel)?;
    Ok(per_mesh.pop().unwrap_or_default())
}

/// Bake SDFs for every group of every mesh on the CPU. Each (cluster, scale) volume is sized and
/// voxel-filled in parallel (one rayon task per volume); the per-voxel work is the exact signed
/// distance to the cluster's triangles. Returns `out[mesh][group]`.
pub fn build_scene_sdfs(
    meshes: &[MeshSdfInput],
    world_voxel: f32,
) -> Result<Vec<Vec<GroupSdfStorage>>> {
    let mesh_buckets: Vec<Vec<f32>> = meshes
        .iter()
        .map(|m| if m.scales.is_empty() { vec![1.0] } else { m.scales.to_vec() })
        .collect();

    // 1. Deindex every non-empty cluster of every mesh once (verts + angle-weighted pseudonormals).
    struct Entry { mesh_idx: usize, group_idx: usize, ci: u32, geom: ClusterGeom, bbox: AABBox }
    let mut entries: Vec<Entry> = Vec::new();
    for (mi, mesh) in meshes.iter().enumerate() {
        for (gi, group) in mesh.groups.iter().enumerate() {
            for ci in 0..group.clusters.len() {
                let geom = gather_cluster(group, ci);
                if geom.tris.is_empty() { continue; }
                entries.push(Entry { mesh_idx: mi, group_idx: gi, ci: ci as u32, geom, bbox: group.cluster_bboxes[ci] });
            }
        }
    }

    // 2. Flatten to one job per (cluster, scale). The flat order is deterministic so the per-group
    //    push order below is stable regardless of how rayon schedules the bakes.
    struct Job<'a> { entry: &'a Entry, scale: f32 }
    let jobs: Vec<Job> = entries
        .iter()
        .flat_map(|e| mesh_buckets[e.mesh_idx].iter().map(move |&scale| Job { entry: e, scale }))
        .collect();

    // 3. Size + fill every volume in parallel (CPU). A job may emit several bricks; flat_map_iter
    //    keeps each job's bricks contiguous and in job order, so the per-group push order below
    //    stays deterministic regardless of rayon scheduling.
    let volumes: Vec<(usize, usize, ClusterSdfVolume)> = jobs
        .par_iter()
        .flat_map_iter(|job| {
            let e = job.entry;
            let local_voxel = world_voxel / job.scale;
            let descs = size_cluster_volumes(&e.geom, &e.bbox, local_voxel, job.scale, e.ci);
            descs.into_iter().map(move |desc| {
                let voxels = fill_volume(&e.geom, &desc);
                (e.mesh_idx, e.group_idx, ClusterSdfVolume { desc, voxels })
            })
        })
        .collect();

    // 4. Assemble into per-mesh, per-group storage. `push` assigns each volume's voxel_offset.
    let mut out: Vec<Vec<GroupSdfStorage>> = meshes
        .iter()
        .map(|m| (0..m.groups.len()).map(|_| GroupSdfStorage::empty()).collect())
        .collect();
    let total_bricks = volumes.len();
    for (mesh_idx, group_idx, vol) in volumes {
        out[mesh_idx][group_idx].push(vol);
    }
    let unique_voxels: usize = out.iter().flatten().map(|g| g.voxels.len()).sum();
    let total_descs: usize = out.iter().flatten().map(|g| g.descs.len()).sum();
    eprintln!(
        "[sdf-dedup] bricks={} descs={} unique voxel pool={} MiB (dense would be the desc bricks)",
        total_bricks, total_descs, (unique_voxels * 2) >> 20);
    Ok(out)
}

/// Fill a sized volume's voxels: exact signed distance at each grid sample, encoded as f16 bits.
/// Voxel order is x-fastest, then y, then z (matches `ClusterSdfDesc::dims` indexing).
fn fill_volume(geom: &ClusterGeom, desc: &ClusterSdfDesc) -> Vec<u16> {
    let [dx, dy, dz] = desc.dims;
    let origin = Vector3::new(desc.origin[0], desc.origin[1], desc.origin[2]);
    let vs = desc.voxel_size;
    let mut out = Vec::with_capacity((dx * dy * dz) as usize);
    for z in 0..dz {
        for y in 0..dy {
            for x in 0..dx {
                let p = origin + Vector3::new(x as f32, y as f32, z as f32) * vs;
                out.push(f32_to_f16_bits(signed_distance(geom, p)));
            }
        }
    }
    out
}

/// Move baked SDFs into their owning groups (1:1 with `build_mesh_sdfs` output).
pub fn attach_sdfs(groups: &mut [GroupStorageObject], sdfs: Vec<GroupSdfStorage>) {
    for (group, sdf) in groups.iter_mut().zip(sdfs.into_iter()) {
        group.cluster_sdfs = sdf;
    }
}

// ---------------------------------------------------------------------------
// Cluster geometry
// ---------------------------------------------------------------------------

struct ClusterGeom {
    verts: Vec<Vector3<f32>>,
    /// Per-vertex angle-weighted pseudonormals (smooth normals), parallel to `verts`.
    vnormals: Vec<Vector3<f32>>,
    /// Triangles as triples of indices into `verts`.
    tris: Vec<[u32; 3]>,
}

/// Deindex one cluster into a compact local geometry with angle-weighted vertex normals.
fn gather_cluster(group: &GroupStorageObject, ci: usize) -> ClusterGeom {
    use std::collections::HashMap;

    let cluster = &group.clusters[ci];
    let start = cluster.indices as usize;
    let count = cluster.triangle_count as usize * 3;
    let slice = &group.indices[start..start + count];

    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut verts: Vec<Vector3<f32>> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(count / 3);

    for tri in slice.chunks_exact(3) {
        let mut local = [0u32; 3];
        for (k, &gi) in tri.iter().enumerate() {
            local[k] = *remap.entry(gi).or_insert_with(|| {
                let id = verts.len() as u32;
                verts.push(group.positions[gi as usize]);
                id
            });
        }
        tris.push(local);
    }

    // Angle-weighted vertex pseudonormals.
    let mut vnormals = vec![Vector3::new(0.0f32, 0.0, 0.0); verts.len()];
    for &[ia, ib, ic] in &tris {
        let a = verts[ia as usize];
        let b = verts[ib as usize];
        let c = verts[ic as usize];
        let face = (b - a).cross(c - a);
        let face_len = face.magnitude();
        if face_len < 1e-20 {
            continue; // degenerate triangle
        }
        let fn_unit = face / face_len;
        let corners = [(ia, a, b, c), (ib, b, c, a), (ic, c, a, b)];
        for (vi, p, q, r) in corners {
            let e0 = (q - p).normalize();
            let e1 = (r - p).normalize();
            let angle = e0.dot(e1).clamp(-1.0, 1.0).acos();
            vnormals[vi as usize] += fn_unit * angle;
        }
    }
    for n in vnormals.iter_mut() {
        let len = n.magnitude();
        *n = if len > 1e-20 { *n / len } else { Vector3::new(0.0, 0.0, 1.0) };
    }

    ClusterGeom { verts, vnormals, tris }
}

/// Closest point on triangle `abc` to `p` (Ericson, Real-Time Collision Detection), returning
/// the point and its barycentric coordinates `[wa, wb, wc]`.
fn closest_point_triangle(
    p: Vector3<f32>,
    a: Vector3<f32>,
    b: Vector3<f32>,
    c: Vector3<f32>,
) -> (Vector3<f32>, [f32; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (a + ab * v + ac * w, [1.0 - v - w, v, w])
}

/// Signed distance from `p` to the cluster surface. Sign comes from the barycentrically
/// interpolated angle-weighted pseudonormal at the closest surface point.
fn signed_distance(geom: &ClusterGeom, p: Vector3<f32>) -> f32 {
    let mut best_d2 = f32::MAX;
    let mut best_q = Vector3::new(0.0, 0.0, 0.0);
    let mut best_n = Vector3::new(0.0, 0.0, 1.0);

    for &[ia, ib, ic] in &geom.tris {
        let a = geom.verts[ia as usize];
        let b = geom.verts[ib as usize];
        let c = geom.verts[ic as usize];
        let (q, bary) = closest_point_triangle(p, a, b, c);
        let d2 = (p - q).magnitude2();
        if d2 < best_d2 {
            best_d2 = d2;
            best_q = q;
            let n = geom.vnormals[ia as usize] * bary[0]
                + geom.vnormals[ib as usize] * bary[1]
                + geom.vnormals[ic as usize] * bary[2];
            let len = n.magnitude();
            best_n = if len > 1e-20 { n / len } else { (b - a).cross(c - a).normalize() };
        }
    }

    let d = best_d2.sqrt();
    if (p - best_q).dot(best_n) >= 0.0 { d } else { -d }
}

// ---------------------------------------------------------------------------
// Volume sizing + sampling
// ---------------------------------------------------------------------------

/// Sample points on the surface of the cube of half-extent `e` centered at `c`, `res` per axis
/// per face.
fn cube_boundary_points(c: Vector3<f32>, e: f32, res: usize) -> Vec<Vector3<f32>> {
    let mut pts = Vec::with_capacity(res * res * 6);
    let step = if res > 1 { 2.0 * e / (res as f32 - 1.0) } else { 0.0 };
    for axis in 0..3 {
        for &sign in &[-1.0f32, 1.0] {
            for i in 0..res {
                for j in 0..res {
                    let u = -e + step * i as f32;
                    let v = -e + step * j as f32;
                    let mut p = c;
                    let (a0, a1, a2) = ((axis + 1) % 3, (axis + 2) % 3, axis);
                    p[a0] += u;
                    p[a1] += v;
                    p[a2] += sign * e;
                    pts.push(p);
                }
            }
        }
    }
    pts
}

/// Fit `r_eff` at half-extent `e` and return `(max_relative_error, r_eff)` of the spherical
/// approximation on the cube boundary.
fn sphere_fit_error(geom: &ClusterGeom, c: Vector3<f32>, e: f32, local_voxel: f32) -> (f32, f32) {
    let pts = cube_boundary_points(c, e, 5);
    // r_eff = mean(|p - c| - f(p)), the best constant offset for s(p) = |p-c| - r_eff.
    let mut sum_r = 0.0f32;
    let mut fs: Vec<(f32, f32)> = Vec::with_capacity(pts.len()); // (dist_to_center, f)
    for p in &pts {
        let d = (p - c).magnitude();
        let f = signed_distance(geom, *p);
        sum_r += d - f;
        fs.push((d, f));
    }
    let r_eff = sum_r / pts.len() as f32;

    let mut max_err = 0.0f32;
    for (d, f) in fs {
        let s = d - r_eff;
        let denom = f.abs().max(0.5 * local_voxel);
        max_err = max_err.max((f - s).abs() / denom);
    }
    (max_err, r_eff)
}

/// Size a cluster's SDF volume(s): origin / voxel pitch / dims (+ fitted far-field sphere) without
/// filling. Returns ONE volume for a cluster that fits in `SDF_MAX_DIM` samples/axis at the world
/// pitch; for a larger cluster (e.g. a big flat wall that is a single quad even at finest LOD)
/// returns several ≤`SDF_MAX_DIM` bricks tiling the bbox at the SAME pitch (no coarsening), so no
/// single desc spans the scene. Empty bricks (no surface within `SDF_BRICK_MARGIN`) are pruned.
fn size_cluster_volumes(
    geom: &ClusterGeom,
    bbox: &AABBox,
    local_voxel: f32,
    scale: f32,
    cluster_index: u32,
) -> Vec<ClusterSdfDesc> {
    let low = bbox.low;
    let high = bbox.high;
    let center = (low + high) * 0.5;
    let bbox_half = (high - low) * 0.5;
    let bbox_half_max = bbox_half.x.max(bbox_half.y).max(bbox_half.z).max(local_voxel);

    // Largest extent we allow before the grid would exceed SDF_MAX_DIM at this voxel pitch,
    // also capped at 8x the bbox so near-spherical clusters don't bake huge empty volumes.
    let dim_limited_half = (SDF_MAX_DIM as f32 - 1.0) * local_voxel * 0.5;
    let e_max = (8.0 * bbox_half_max).min(dim_limited_half).max(bbox_half_max);

    // Smallest half-extent in [bbox_half_max, e_max] where the spherical approximation is good
    // enough on the boundary. Error decreases outward, so binary-search the crossover. If the
    // bbox boundary already qualifies, the sphere-sufficient extent is <= bbox and we clamp to
    // the bbox; if even e_max doesn't qualify (e.g. a thin plane), we cap at e_max.
    let (e, r_eff) = {
        let (bbox_err, bbox_r) = sphere_fit_error(geom, center, bbox_half_max, local_voxel);
        if bbox_err < SDF_SPHERE_ERROR_TOL {
            (bbox_half_max, bbox_r)
        } else {
            let (err_max, r_max) = sphere_fit_error(geom, center, e_max, local_voxel);
            if err_max >= SDF_SPHERE_ERROR_TOL {
                (e_max, r_max)
            } else {
                let mut lo = bbox_half_max;
                let mut hi = e_max;
                let mut r_eff = r_max;
                for _ in 0..24 {
                    let mid = 0.5 * (lo + hi);
                    let (err, r) = sphere_fit_error(geom, center, mid, local_voxel);
                    if err < SDF_SPHERE_ERROR_TOL {
                        hi = mid;
                        r_eff = r;
                    } else {
                        lo = mid;
                    }
                }
                (hi, r_eff)
            }
        }
    };

    // Per-axis half-extent: at least the chosen sphere extent, never less than the bbox so the
    // volume always contains the geometry.
    let half = Vector3::new(e.max(bbox_half.x), e.max(bbox_half.y), e.max(bbox_half.z));

    // Grid dims at the target (world) voxel pitch. `e` is already capped at `dim_limited_half`,
    // so `max_raw > SDF_MAX_DIM` happens iff the BBOX itself needs more than the cap — that's the
    // case we brick instead of coarsen.
    let raw_dims = [
        (2.0 * half.x / local_voxel).ceil() as u32 + 1,
        (2.0 * half.y / local_voxel).ceil() as u32 + 1,
        (2.0 * half.z / local_voxel).ceil() as u32 + 1,
    ];
    let max_raw = raw_dims[0].max(raw_dims[1]).max(raw_dims[2]);

    if std::env::var_os("BNAN_SDF_BAKE_DEBUG").is_some() {
        eprintln!(
            "[bake] ci={} scale={:.5} local_voxel={:.5} world_voxel={:.5} bbox_local=({:.2},{:.2},{:.2}) raw_dims={:?} max_raw={} -> {}",
            cluster_index, scale, local_voxel, local_voxel * scale,
            2.0 * bbox_half.x, 2.0 * bbox_half.y, 2.0 * bbox_half.z,
            raw_dims, max_raw,
            if max_raw <= SDF_MAX_DIM { "ONE desc (no brick)" } else { "BRICKED" });
    }

    // SMALL cluster: one volume at the world pitch with its fitted far-field sphere (unchanged).
    if max_raw <= SDF_MAX_DIM {
        let dims = [raw_dims[0].max(2), raw_dims[1].max(2), raw_dims[2].max(2)];
        let grid_half = Vector3::new(
            (dims[0] - 1) as f32 * local_voxel * 0.5,
            (dims[1] - 1) as f32 * local_voxel * 0.5,
            (dims[2] - 1) as f32 * local_voxel * 0.5,
        );
        let origin = center - grid_half;
        return vec![ClusterSdfDesc {
            origin: [origin.x, origin.y, origin.z],
            voxel_size: local_voxel,
            sphere_center: [center.x, center.y, center.z],
            sphere_radius: r_eff,
            dims,
            voxel_offset: 0, // assigned during GroupSdfStorage::push
            scale,
            cluster_index,
            _pad: [0; 2],
        }];
    }

    // LARGE cluster: tile the bbox (padded by the seed band) into ≤SDF_MAX_DIM bricks at the SAME
    // world pitch. Adjacent bricks overlap by one sample (step = SDF_MAX_DIM-1) so no gdf cell
    // falls in a gap between them. Bricks that can't reach the surface within the margin are
    // pruned — far / interior regions of a large sparse cluster cost nothing.
    let margin = SDF_BRICK_MARGIN.max(2.0 * local_voxel);
    let plo = low - Vector3::new(margin, margin, margin);
    let phi = high + Vector3::new(margin, margin, margin);
    let n = [
        ((phi.x - plo.x) / local_voxel).ceil() as u32 + 1,
        ((phi.y - plo.y) / local_voxel).ceil() as u32 + 1,
        ((phi.z - plo.z) / local_voxel).ceil() as u32 + 1,
    ];
    let bx = axis_bricks(n[0], SDF_MAX_DIM);
    let by = axis_bricks(n[1], SDF_MAX_DIM);
    let bz = axis_bricks(n[2], SDF_MAX_DIM);

    let mut out = Vec::with_capacity(bx.len() * by.len() * bz.len());
    for &(sz, dz) in &bz {
        for &(sy, dy) in &by {
            for &(sx, dx) in &bx {
                let origin = plo + Vector3::new(sx as f32, sy as f32, sz as f32) * local_voxel;
                let dims = [dx, dy, dz];
                // Brick center + circumradius; if the nearest surface is farther than the brick can
                // reach (+band), no voxel in it is a valid seed -> skip the brick entirely.
                let bcenter = origin + Vector3::new(
                    (dx - 1) as f32 * local_voxel * 0.5,
                    (dy - 1) as f32 * local_voxel * 0.5,
                    (dz - 1) as f32 * local_voxel * 0.5,
                );
                let circum = 0.5 * local_voxel * Vector3::new(
                    (dx - 1) as f32, (dy - 1) as f32, (dz - 1) as f32,
                ).magnitude();
                if signed_distance(geom, bcenter).abs() > circum + margin {
                    continue;
                }
                out.push(ClusterSdfDesc {
                    origin: [origin.x, origin.y, origin.z],
                    voxel_size: local_voxel,
                    // Far-field sphere is unused by the splat (it only samples cells inside the
                    // volume); leave it as the brick center with zero radius.
                    sphere_center: [bcenter.x, bcenter.y, bcenter.z],
                    sphere_radius: 0.0,
                    dims,
                    voxel_offset: 0,
                    scale,
                    cluster_index,
                    _pad: [0; 2],
                });
            }
        }
    }
    out
}

/// Split `n` grid samples into bricks of at most `brick` samples, overlapping adjacent bricks by
/// one sample so trilinear lookups have no gap at the seam. Returns (start_sample, dim) pairs.
fn axis_bricks(n: u32, brick: u32) -> Vec<(u32, u32)> {
    if n <= brick {
        return vec![(0, n.max(2))];
    }
    let step = brick - 1; // one-sample overlap
    let mut out = Vec::new();
    let mut s = 0u32;
    loop {
        let d = brick.min(n - s);
        out.push((s, d.max(2)));
        if s + d >= n {
            break;
        }
        s += step;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // Axis-aligned quad in the z=0 plane spanning [-1,1]^2, normals +z.
    fn quad_geom() -> ClusterGeom {
        let verts = vec![
            Vector3::new(-1.0, -1.0, 0.0),
            Vector3::new(1.0, -1.0, 0.0),
            Vector3::new(1.0, 1.0, 0.0),
            Vector3::new(-1.0, 1.0, 0.0),
        ];
        let vnormals = vec![Vector3::new(0.0, 0.0, 1.0); 4];
        let tris = vec![[0, 1, 2], [0, 2, 3]];
        ClusterGeom { verts, vnormals, tris }
    }

    #[test]
    fn quad_signed_distance() {
        let g = quad_geom();
        // Above the center, along +z: positive distance ~ height.
        let above = signed_distance(&g, Vector3::new(0.0, 0.0, 0.7));
        assert!((above - 0.7).abs() < 1e-4, "above={above}");
        // Below the center, along -z: negative.
        let below = signed_distance(&g, Vector3::new(0.0, 0.0, -0.5));
        assert!((below + 0.5).abs() < 1e-4, "below={below}");
        // On the surface: ~0.
        let on = signed_distance(&g, Vector3::new(0.2, -0.3, 0.0));
        assert!(on.abs() < 1e-4, "on={on}");
    }

    #[test]
    fn planar_cluster_grows_past_bbox() {
        // Thin planar quad: bbox is flat in z, so the spherical approximation stays poor in the
        // quad plane and the volume must grow beyond the (degenerate) bbox half-extent.
        let g = quad_geom();
        let bbox = AABBox {
            low: Vector3::new(-1.0, -1.0, 0.0),
            high: Vector3::new(1.0, 1.0, 0.0),
            shortest_edge: 2.0,
            longest_edge: 2.0,
        };
        let descs = size_cluster_volumes(&g, &bbox, 0.25, 1.0, 0);
        // Small cluster -> one volume.
        assert_eq!(descs.len(), 1);
        let desc = descs[0];
        // z half-extent should have grown above the bbox's zero thickness.
        let grid_z_half = (desc.dims[2] - 1) as f32 * desc.voxel_size * 0.5;
        assert!(grid_z_half > 0.25, "z half {grid_z_half} did not grow");
    }

    #[test]
    fn large_planar_cluster_bricks_at_constant_pitch() {
        // A big flat quad (20m, single cluster) must NOT coarsen to one 48^3 blob; it tiles into
        // several bricks, every brick keeps the world voxel pitch, and none exceeds SDF_MAX_DIM.
        let g = quad_geom();
        let bbox = AABBox {
            low: Vector3::new(-10.0, -10.0, 0.0),
            high: Vector3::new(10.0, 10.0, 0.0),
            shortest_edge: 20.0,
            longest_edge: 20.0,
        };
        let lv = 0.1;
        let descs = size_cluster_volumes(&g, &bbox, lv, 1.0, 0);
        assert!(descs.len() > 1, "expected multiple bricks, got {}", descs.len());
        for d in &descs {
            assert!((d.voxel_size - lv).abs() < 1e-6, "brick coarsened: {}", d.voxel_size);
            assert!(d.dims.iter().all(|&n| n <= SDF_MAX_DIM), "brick over cap: {:?}", d.dims);
        }
    }

    #[test]
    fn axis_bricks_overlap_and_cover() {
        // Bricks overlap by one sample and the last reaches n; no interior gap.
        let bs = axis_bricks(100, 48);
        assert_eq!(bs[0], (0, 48));
        let (last_s, last_d) = *bs.last().unwrap();
        assert!(last_s + last_d >= 100, "last brick {last_s}+{last_d} < 100");
        for w in bs.windows(2) {
            // next start sits one sample before the previous end (shared boundary sample).
            assert_eq!(w[1].0, w[0].0 + 47);
        }
        assert_eq!(axis_bricks(30, 48), vec![(0, 30)]);
    }

    #[test]
    fn buckets_dedup_by_log2() {
        let b = scale_buckets(&[1.0, 1.1, 0.9, 4.0, 3.6]);
        assert_eq!(b, vec![1.0, 4.0]);
        assert_eq!(scale_buckets(&[]), vec![1.0]);
    }
}
