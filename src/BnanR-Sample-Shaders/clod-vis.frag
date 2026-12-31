// Visibility-buffer fragment shader: write 64-bit IDs (no shading). Alpha-test
// masked-opaque texels so cutout coverage matches the later lighting pass.
//   .x = instance_id
//   .y = ((cluster_index + 1) << 8) | (gl_PrimitiveID & 0xFF)   (0 = empty)

#version 460
#extension GL_EXT_mesh_shader        : require
#extension GL_EXT_nonuniform_qualifier : require
#include "clod_shaderio.glsl"

layout(location = 0) in InBlock {
    flat uint instance_id;
    vec2      uv;
} v_in;

layout(location = 2) perprimitiveEXT in PrimBlock {
    flat uint cluster_index;
    flat uint tri;
} p_in;

layout(location = 0) out uvec2 out_id;

layout(scalar, set = 0, binding = BND_INSTANCES_SSBO) readonly buffer InstSsbo {
    RenderInstance instances[];
};
layout(set = 0, binding = 5) uniform texture2D u_textures[];
layout(set = 0, binding = 6) uniform sampler u_tex_sampler;

void main() {
    RenderInstance inst = instances[v_in.instance_id];

    if (inst.diffuse_idx != NO_TEX) {
        float a = texture(sampler2D(u_textures[nonuniformEXT(inst.diffuse_idx)], u_tex_sampler), v_in.uv).a;
        if (a < 0.05) discard;
    }

    out_id = uvec2(v_in.instance_id, ((p_in.cluster_index + 1u) << 8) | (p_in.tri & 0xFFu));
}
