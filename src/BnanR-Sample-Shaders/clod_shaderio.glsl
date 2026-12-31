// Shared GLSL types/bindings/constants for the cluster-LOD rasterizer.
// Algorithm and data layout adapted from NVIDIA vk_lod_clusters (Apache 2.0).
// Implemented for BnanR's runtime; struct field ordering must match
// `BnanR::core::bnan_mesh::clod_shaderio` on the Rust side.

#ifndef CLOD_SHADERIO_GLSL
#define CLOD_SHADERIO_GLSL

#extension GL_EXT_shader_explicit_arithmetic_types_int8  : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_scalar_block_layout                    : require
#extension GL_EXT_buffer_reference                       : require
#extension GL_EXT_buffer_reference2                      : require
#extension GL_EXT_shader_atomic_int64                    : require
#extension GL_EXT_control_flow_attributes                : require
#extension GL_KHR_shader_subgroup_basic                  : require
#extension GL_KHR_shader_subgroup_ballot                 : require
#extension GL_KHR_shader_subgroup_arithmetic             : require
#extension GL_KHR_shader_subgroup_vote                   : require

// ---- descriptor binding numbers ----
#define BND_FRAME_UBO          0
#define BND_READBACK_SSBO      1
#define BND_GEOMETRIES_SSBO    2
#define BND_INSTANCES_SSBO     3
#define BND_BUILDING_SSBO      4
// 5 — material textures (whole resource heap), 6 — their sampler, 15 — AO

// ---- workgroup sizes ----
#define WG_TRAVERSAL_INIT  64
#define WG_TRAVERSAL_RUN   64
#define WG_BUILD_SETUP      1
#define WG_MESH            32

#define CLUSTER_VERTEX_LIMIT   64
#define CLUSTER_TRI_LIMIT     124

// build_setup push.op values
#define SETUP_TRAVERSAL_RUN  1u
#define SETUP_DRAW           2u

// streaming address sentinel; addresses >= this are not resident
#define STREAMING_INVALID_ADDRESS_START  (uint64_t(1) << 63)

// ============================================================
// scene types
// ============================================================

struct AABBox {
    vec3  low;
    vec3  high;
    float shortest_edge;
    float longest_edge;
};

struct TraversalMetric {
    float bounding_sphere_x;
    float bounding_sphere_y;
    float bounding_sphere_z;
    float bounding_sphere_radius;
    float max_quadric_error;
};

struct Cluster {
    uint8_t  triangle_count;
    uint8_t  vertex_count;
    uint8_t  lod_level;
    uint8_t  group_child_index;
    uint32_t vertices;
    uint32_t indices;
};

struct Group {
    uint32_t        resident_id;
    uint32_t        cluster_resident_id;
    uint16_t        lod_level;
    uint16_t        cluster_count;
    TraversalMetric traversal_metric;
};

// NodeRange packed encoding (matches Rust NodeRange):
//   bit  0      : is_group
//   inner node:
//     bits  1..26 : child_offset  (26 bits)
//     bits 27..31 : child_count   (5 bits, stored as raw count, not minus-one)
//   leaf (group):
//     bits  1..23 : group_index   (23 bits)
//     bits 24..31 : group_cluster_count (8 bits)
struct Node {
    uint32_t        packed;
    TraversalMetric traversal_metric;
};

bool node_is_group(uint p)              { return (p & 1u) != 0u; }
uint node_inner_child_offset(uint p)    { return (p >> 1) & 0x3FFFFFFu; }
uint node_inner_child_count(uint p)     { return (p >> 27) & 0x1Fu; }
uint node_leaf_group_index(uint p)      { return (p >> 1) & 0x7FFFFFu; }
uint node_leaf_cluster_count(uint p)    { return (p >> 24) & 0xFFu; }

struct LodLevel {
    float    min_bounding_sphere_radius;
    float    min_max_quadric_error;
    uint32_t group_offset;
    uint32_t group_count;
    uint32_t cluster_offset;
    uint32_t cluster_count;
};

struct Geometry {
    uint32_t instance_offset;
    uint32_t instance_count;
    uint8_t  lod_levels_count;
    uint8_t  cached_blas_lod_level;
    uint16_t low_detail_triangles;
    uint32_t low_detail_group_id;
    uint64_t low_detail_blas_address;
    uint64_t cached_blas_address;
    AABBox   bbox;
    uint64_t lod_levels_rw_ref;
    uint64_t nodes_ro_ref;
    uint64_t nodes_bboxes_ro_ref;
    uint64_t streaming_group_addresses_rw_ref;
    uint64_t preloaded_groups_ro_ref;
    uint64_t preloaded_cluster_clas_addresses_ro_ref;
    uint64_t preloaded_cluster_clas_sizes_ro_ref;
};

struct RenderInstance {
    mat4     world_matrix;       // mat4 (full) for simplicity; row 3 = identity
    uint32_t geometry_id;
    uint32_t diffuse_idx;
    uint32_t normal_idx;
    uint32_t rough_metal_idx;
    uint32_t _tex_pad;
    uint32_t transparent;        // 1 = not fully opaque (skip in vis/lighting; draw in transparent pass)
    vec3     emissive;           // emitted radiance (area-light source); shown directly on the emitter
    vec3     albedo;             // baseColorFactor; used when there's no diffuse texture
    uint32_t _pad;
};

#define NO_TEX 0xFFFFFFFFu

// 64-bit packed traversal queue item. ClusterInfo aliases this layout.
struct TraversalInfo {
    uint32_t instance_id;
    uint32_t packed_node;
};
// Packed render-list entry. The second u32 packs (cluster_idx << 24) | (group_index & 0x00FFFFFF):
//   - group_index identifies which group the cluster lives in (index into
//     streaming_group_addresses); 24 bits supports up to 16M groups per geometry.
//   - cluster_idx is the cluster's index inside that group; 8 bits supports up
//     to 255 clusters per group (importer CLUSTER_GROUP_SIZE is 16).
// The mesh shader fetches the cluster's BDA via streaming_group_addresses, so
// cluster addresses do not need to be pre-baked.
#define CLUSTER_INFO_GROUP_MASK  0x00FFFFFFu
#define CLUSTER_INFO_IDX_SHIFT   24u

// Packed per-group layout offsets. Must match `pack_group` in clod_system.rs.
const uint GROUP_HEADER_SIZE   = 32u;
const uint CLUSTER_HEADER_SIZE = 12u;

struct ClusterInfo {
    uint32_t instance_id;
    uint32_t packed_group_and_idx;
};

// ============================================================
// buffer_reference declarations
// ============================================================

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer NodesBuf {
    Node d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer BBoxesBuf {
    AABBox d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer GroupAddrsBuf {
    uint64_t d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer ClusterAddrsBuf {
    uint64_t d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer GroupHeader {
    Group d;
};
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer ClusterHeader {
    Cluster d;
};
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer U32sRO {
    uint32_t d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer F32sRO {
    float d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 1) readonly buffer U8sRO {
    uint8_t d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 8) coherent volatile buffer U64sCohVol {
    uint64_t d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer ClusterInfosRW {
    ClusterInfo d[];
};
// Visibility-buffer cull: compacted list of candidate-cluster indices (u32) and
// the per-cluster visibility bitmask (coherent, atomicOr'd by MARK).
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32sRW {
    uint32_t d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer U32sCoh {
    uint32_t d[];
};

// ============================================================
// host-side bookkeeping
// ============================================================

struct FrameUbo {
    mat4 projection;
    mat4 view;
    mat4 view_proj;
    mat4 inv_view;
    vec4 frustum_planes[6];
    vec4 view_pos;
    vec2 viewport;
    vec2 _pad_view;
    vec4 light_dir;
    vec4 light_color;
    uint frame_index;
    uint light_count;     // emitter/light count for per-pixel area-light NEE
    uvec2 lights_addr;    // BDA of the GpuLight buffer (lo,hi; packUint2x32 in the frag)
};

struct Readback {
    uint  num_render_clusters;
    uint  num_traversal_tasks;
    uint  num_rendered_clusters;
    uint  num_streaming_load_requests;
    uint64_t num_rendered_triangles;
};

struct IndirectDispatch {
    uint x; uint y; uint z;
};
struct IndirectDrawMeshTasksEXT {
    uint x; uint y; uint z;
};

struct SceneBuilding {
    mat4 traversal_view_matrix;
    mat4 traversal_view_proj;   // frozen-aware clip matrix for frustum cull

    uint num_geometries;
    uint num_render_instances;
    uint max_render_clusters;
    uint max_traversal_infos;

    float error_over_distance_threshold;
    float _pad_thresh0;
    float _pad_thresh1;
    float _pad_thresh2;

    uint render_cluster_counter;
    int  traversal_task_counter;
    uint traversal_info_read_counter;
    uint traversal_info_write_counter;

    uint64_t traversal_node_infos;   // U64sCohVol address (maxTraversalInfos slots)
    uint64_t render_cluster_infos;   // ClusterInfosRW address (maxRenderClusters slots)

    IndirectDrawMeshTasksEXT indirect_draw;
    uint                      num_rendered_clusters;
    uint                      _pad_indirect;

    // Streaming feedback: walker appends StreamingLoadRequest for each missing
    // group address into streaming_load_requests_ref (clamped to capacity).
    uint                      streaming_load_request_counter;
    uint                      max_streaming_load_requests;
    uint                      _pad_streaming0;
    uint64_t                  streaming_load_requests_ref;

    // ---- visibility-buffer cull (DOOM-style) ----
    // mask: 1 bit per candidate cluster (render_cluster_infos index). vis-cull
    // MARK sets a bit per cluster owning >=1 visible vis-buffer texel. COMPACT
    // scatters set bits into visible_cluster_infos (u32 candidate indices) and
    // bumps visible_cluster_counter. FINALIZE writes indirect_draw_visible.
    uint64_t                  cluster_visible_mask;    // U32sCoh address, ceil(max_render_clusters/32) words
    uint64_t                  visible_cluster_infos;   // U32sRW address, max_render_clusters slots
    uint                      visible_cluster_counter;
    uint                      _pad_vis0;
    IndirectDrawMeshTasksEXT  indirect_draw_visible;
    uint                      _pad_vis1;
};

struct StreamingLoadRequest {
    uint32_t geometry_id;
    uint32_t group_id;
};
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer StreamingLoadRequestsRW {
    StreamingLoadRequest d[];
};

// SceneBuilding by address — vis-cull reads the build SSBO via BDA (push constant)
// instead of the descriptor set, so it needs no clod descriptor binding.
layout(buffer_reference, scalar, buffer_reference_align = 8) coherent buffer SceneBuildingRef {
    SceneBuilding d;
};

// ============================================================
// helpers used in multiple shaders
// ============================================================

vec3 ts_get_center(TraversalMetric m) {
    return vec3(m.bounding_sphere_x, m.bounding_sphere_y, m.bounding_sphere_z);
}

float ts_uniform_scale(mat4 m) {
    return max(max(length(m[0].xyz), length(m[1].xyz)), length(m[2].xyz));
}

uint64_t pack_traversal(TraversalInfo t) {
    return packUint2x32(uvec2(t.instance_id, t.packed_node));
}
TraversalInfo unpack_traversal(uint64_t v) {
    uvec2 u = unpackUint2x32(v);
    TraversalInfo t;
    t.instance_id = u.x;
    t.packed_node = u.y;
    return t;
}
uint64_t pack_cluster(ClusterInfo c) {
    return packUint2x32(uvec2(c.instance_id, c.packed_group_and_idx));
}

uint pack_group_and_idx(uint group_index, uint cluster_idx) {
    return (cluster_idx << CLUSTER_INFO_IDX_SHIFT) | (group_index & CLUSTER_INFO_GROUP_MASK);
}
uint cluster_info_group(uint packed) { return packed & CLUSTER_INFO_GROUP_MASK; }
uint cluster_info_idx(uint packed)   { return packed >> CLUSTER_INFO_IDX_SHIFT; }

#endif // CLOD_SHADERIO_GLSL
