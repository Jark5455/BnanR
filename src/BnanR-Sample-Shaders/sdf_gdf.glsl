// Shared types/helpers for the global SDF gdf (AO compose + trace).
//
// The gdf is a camera-centered world-space distance field stored as a flat SSBO of
// orderable-uint distances so the splat pass can `atomicMin`. Per-cluster SDF blobs are
// streamed (see bnan_sdf.rs `to_gpu_blob`): [u32 desc_count][u32 voxel_count][descs][f16 voxels].

#ifndef SDF_GDF_GLSL
#define SDF_GDF_GLSL

#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_scalar_block_layout   : require
#extension GL_EXT_buffer_reference      : require
#extension GL_EXT_buffer_reference2     : require

// Matches BnanR::core::bnan_sdf::ClusterSdfDesc (repr(C), 64 bytes, scalar layout).
struct ClusterSdfDesc {
    vec3  origin;        float voxel_size;
    vec3  sphere_center; float sphere_radius;
    uvec3 dims;          uint  voxel_offset;
    float scale;         uint  cluster_index;
    uint  pad0;          uint  pad1;
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer SdfBlobHeader {
    uint d[];              // d[0]=desc_count, d[1]=voxel_count
};
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer SdfDescs {
    ClusterSdfDesc d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer SdfVoxels {
    uint16_t d[];         // f16 bits
};
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer AddrTable {
    uint64_t d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer GdfU32 {
    uint d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer ClaimU32 {
    uint d[];
};
// Jump-flood seed buffer (VECTOR JFA): each cell stores its nearest surface point as a SUB-VOXEL
// absolute position in gdf-cell coordinates, packed into a u64 so the splat can arbitrate the
// closest surface across overlapping bricks via atomicMin. Storing the sub-voxel surface point
// (not the integer seed cell) is what removes the lattice-quantization Voronoi facets ("streaks");
// it's resolution-independent, so the SDF can bake coarse.
//   bits [48..64): distance key (orderable u16, smaller = closer) — used only for the splat atomicMin
//   bits [32..48): qx   bits [16..32): qy   bits [0..16): qz   (cellpos * 64, range [0,1024) cells)
layout(buffer_reference, scalar, buffer_reference_align = 8) coherent buffer SeedU64 {
    uint64_t d[];
};

#define SDF_SEED_NONE 0xFFFFFFFFFFFFFFFFul

// Pack an absolute surface position (in gdf-cell coords) + a 16-bit distance key.
uint64_t sdf_seed_pack(vec3 cellpos, uint key) {
    uvec3 q = uvec3(clamp(cellpos * 64.0, vec3(0.0), vec3(65535.0)));
    return (uint64_t(key & 0xFFFFu) << 48)
         | (uint64_t(q.x) << 32) | (uint64_t(q.y) << 16) | uint64_t(q.z);
}
vec3 sdf_seed_unpack_pos(uint64_t s) {
    return vec3(uint((s >> 32) & 0xFFFFul), uint((s >> 16) & 0xFFFFul), uint(s & 0xFFFFul)) * (1.0 / 64.0);
}
bool sdf_seed_valid(uint64_t s) { return s != SDF_SEED_NONE; }

// ---- orderable-uint float encoding (monotonic; supports atomicMin over signed floats) ----
uint sdf_float_flip(float f) {
    uint i = floatBitsToUint(f);
    uint mask = uint(-int(i >> 31)) | 0x80000000u;
    return i ^ mask;
}
float sdf_float_unflip(uint u) {
    uint mask = ((u >> 31) - 1u) | 0x80000000u;
    return uintBitsToFloat(u ^ mask);
}

#define GDF_FAR 1.0e9

uint gdf_index(uvec3 cell, uvec3 dims) {
    return cell.x + dims.x * (cell.y + dims.y * cell.z);
}

// UNSIGNED trilinear sample of a cluster SDF: abs() per VOXEL, then interpolate. Interpolating
// signed values and abs()-ing the result manufactures phantom zero-crossings in open air
// wherever the baked sign is noisy (thin sheets, double-sided geometry, interpolated
// pseudonormal sign) — adjacent voxels +0.4 / -0.4 interpolate through 0 half a meter from any
// real surface. Per-voxel abs keeps the interpolant positive away from true surfaces; the only
// cost is distances flattening to ~half a voxel right AT the surface, which the splat band
// doesn't care about.
// `vox_count` is the blob's total f16 voxel count; every fetch is clamped to it so a bad
// voxel_offset/dims (or an in-flight/partial blob) can only return a wrong value, never an
// out-of-bounds BDA read (= DEVICE_LOST).
float sdf_sample_local(SdfVoxels voxels, ClusterSdfDesc d, vec3 p, uint vox_count) {
    vec3 g = (p - d.origin) / d.voxel_size;
    vec3 maxg = vec3(d.dims) - vec3(1.0);
    g = clamp(g, vec3(0.0), maxg);
    uvec3 g0 = uvec3(floor(g));
    uvec3 g1 = min(g0 + 1u, d.dims - 1u);
    vec3 f = g - vec3(g0);

    uint vmax = vox_count > 0u ? vox_count - 1u : 0u;
    #define VOX(ix, iy, iz) \
        abs(unpackHalf2x16(uint(voxels.d[min(d.voxel_offset + (ix) + d.dims.x * ((iy) + d.dims.y * (iz)), vmax)])).x)

    float c000 = VOX(g0.x, g0.y, g0.z);
    float c100 = VOX(g1.x, g0.y, g0.z);
    float c010 = VOX(g0.x, g1.y, g0.z);
    float c110 = VOX(g1.x, g1.y, g0.z);
    float c001 = VOX(g0.x, g0.y, g1.z);
    float c101 = VOX(g1.x, g0.y, g1.z);
    float c011 = VOX(g0.x, g1.y, g1.z);
    float c111 = VOX(g1.x, g1.y, g1.z);
    #undef VOX

    float c00 = mix(c000, c100, f.x);
    float c10 = mix(c010, c110, f.x);
    float c01 = mix(c001, c101, f.x);
    float c11 = mix(c011, c111, f.x);
    float c0 = mix(c00, c10, f.y);
    float c1 = mix(c01, c11, f.y);
    return mix(c0, c1, f.z);
}

// SIGNED trilinear sample of a cluster SDF (no per-voxel abs). Used ONLY by the splat to recover a
// surface NORMAL near the band (the unsigned field has no usable gradient at the zero crossing).
// Same clamping/indexing as sdf_sample_local; the sign is kept so a central difference gives the
// outward direction.
float sdf_sample_local_signed(SdfVoxels voxels, ClusterSdfDesc d, vec3 p, uint vox_count) {
    vec3 g = (p - d.origin) / d.voxel_size;
    vec3 maxg = vec3(d.dims) - vec3(1.0);
    g = clamp(g, vec3(0.0), maxg);
    uvec3 g0 = uvec3(floor(g));
    uvec3 g1 = min(g0 + 1u, d.dims - 1u);
    vec3 f = g - vec3(g0);

    uint vmax = vox_count > 0u ? vox_count - 1u : 0u;
    #define VOXS(ix, iy, iz) \
        unpackHalf2x16(uint(voxels.d[min(d.voxel_offset + (ix) + d.dims.x * ((iy) + d.dims.y * (iz)), vmax)])).x

    float c000 = VOXS(g0.x, g0.y, g0.z);
    float c100 = VOXS(g1.x, g0.y, g0.z);
    float c010 = VOXS(g0.x, g1.y, g0.z);
    float c110 = VOXS(g1.x, g1.y, g0.z);
    float c001 = VOXS(g0.x, g0.y, g1.z);
    float c101 = VOXS(g1.x, g0.y, g1.z);
    float c011 = VOXS(g0.x, g1.y, g1.z);
    float c111 = VOXS(g1.x, g1.y, g1.z);
    #undef VOXS

    float c00 = mix(c000, c100, f.x);
    float c10 = mix(c010, c110, f.x);
    float c01 = mix(c001, c101, f.x);
    float c11 = mix(c011, c111, f.x);
    float c0 = mix(c00, c10, f.y);
    float c1 = mix(c01, c11, f.y);
    return mix(c0, c1, f.z);
}

// Sample the assembled gdf (orderable-uint) trilinearly at a world point.
// Hardware-trilinear sample of the GDF stored as an R16F 3D texture (sampler3D). One filtered
// texture-cache fetch instead of the 8 dependent buffer loads + manual lerp + unflips below — the
// GDF march was VRAM/L2-bound on those scalar loads. Texel i holds cell i's distance, so the value
// sits at texcoord (i+0.5)/dim. Returns GDF_FAR outside the field (matches the buffer path).
float gdf_sample_tex(sampler3D gdf, vec3 world_p, vec3 gdf_origin, float gdf_voxel, uvec3 dims) {
    vec3 g = (world_p - gdf_origin) / gdf_voxel;
    if (any(lessThan(g, vec3(0.0))) || any(greaterThan(g, vec3(dims) - vec3(1.0)))) {
        return GDF_FAR;
    }
    vec3 uvw = (g + 0.5) / vec3(dims);
    return texture(gdf, uvw).r;
}

// Returns GDF_FAR when outside the gdf bounds.
float gdf_sample(GdfU32 gdf, vec3 world_p, vec3 gdf_origin, float gdf_voxel, uvec3 dims) {
    vec3 g = (world_p - gdf_origin) / gdf_voxel;
    if (any(lessThan(g, vec3(0.0))) || any(greaterThan(g, vec3(dims) - vec3(1.0)))) {
        return GDF_FAR;
    }
    uvec3 g0 = uvec3(floor(g));
    uvec3 g1 = min(g0 + 1u, dims - 1u);
    vec3 f = g - vec3(g0);

    #define CLP(ix, iy, iz) sdf_float_unflip(gdf.d[gdf_index(uvec3(ix, iy, iz), dims)])
    float c000 = CLP(g0.x, g0.y, g0.z);
    float c100 = CLP(g1.x, g0.y, g0.z);
    float c010 = CLP(g0.x, g1.y, g0.z);
    float c110 = CLP(g1.x, g1.y, g0.z);
    float c001 = CLP(g0.x, g0.y, g1.z);
    float c101 = CLP(g1.x, g0.y, g1.z);
    float c011 = CLP(g0.x, g1.y, g1.z);
    float c111 = CLP(g1.x, g1.y, g1.z);
    #undef CLP

    float c00 = mix(c000, c100, f.x);
    float c10 = mix(c010, c110, f.x);
    float c01 = mix(c001, c101, f.x);
    float c11 = mix(c011, c111, f.x);
    float c0 = mix(c00, c10, f.y);
    float c1 = mix(c01, c11, f.y);
    return mix(c0, c1, f.z);
}

#endif // SDF_GDF_GLSL
