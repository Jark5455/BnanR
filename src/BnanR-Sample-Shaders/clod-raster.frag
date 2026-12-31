// Cluster-LOD fragment shader: Cook-Torrance PBR + Kulla-Conty compensation.
// Material indices come from the flat instance_id (single indirect draw, no
// per-cluster push constants).

#version 460
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_buffer_reference     : require
#extension GL_EXT_buffer_reference2    : require
#extension GL_EXT_scalar_block_layout  : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#include "clod_shaderio.glsl"

layout(location = 0) in InBlock {
    flat uint instance_id;
    vec3      world_pos;
    vec3      normal;
    vec2      uv;
} v_in;


layout(location = 0) out vec4 frag_color;

layout(scalar, set = 0, binding = BND_FRAME_UBO) uniform FrameUboBlock {
    FrameUbo view;
};
layout(scalar, set = 0, binding = BND_INSTANCES_SSBO) readonly buffer InstSsbo {
    RenderInstance instances[];
};

// Full-res HBAO buffer (RG16F: .r = AO). Screen-space, sampled by gl_FragCoord.
layout(set = 0, binding = 15) uniform sampler2D u_ao;

// Material textures: instance texture indices are resource-heap slots.
layout(set = 0, binding = 5) uniform texture2D u_textures[];
layout(set = 0, binding = 6) uniform sampler u_tex_sampler;

vec4 sample_material(uint idx, vec2 uv) {
    return texture(sampler2D(u_textures[nonuniformEXT(idx)], u_tex_sampler), uv);
}

// Scene lights (BDA from FrameUbo.lights_addr). Mirrors clod_system GpuLight + surfel-integrate.
struct GpuLight {
    vec3 position;  uint  kind;       // 0 = point, 1 = spot, 2 = directional, 3 = emissive area
    vec3 color;     float _p0;
    vec3 direction; float _p1;        // kind 3: world half-extents of the emitter AABB
    vec3 atten;     float _p2;        // kind 0: (constant, linear, quadratic)
};
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer LightsRO { GpuLight d[]; };

const float PI = 3.14159265359;

// Per-pixel direct lighting from the scene's punctual lights. Two kinds handled (mirrors the same
// loop in surfel-integrate.comp): kind 0 PUNCTUAL POINT lights (Sponza) with attenuation, and kind 3
// emissive AREA emitters (the Cornell panel) sampled by NEE with a DETERMINISTIC stratified grid (no
// per-pixel/per-frame rng -> no screen-space noise). No shadow term yet (the frag has no GDF access;
// TODO: GDF shadow ray). Returns irradiance (multiply by albedo/PI for the Lambert diffuse response).
vec3 emitter_irradiance(vec3 P, vec3 N) {
    uint64_t addr = packUint2x32(view.lights_addr);
    if (addr == 0ul) return vec3(0.0);
    LightsRO lights = LightsRO(addr);
    const int GRID = 4;   // 4x4 = 16 fixed samples per area emitter
    vec3 total = vec3(0.0);
    for (uint li = 0u; li < view.light_count; ++li) {
        GpuLight lt = lights.d[li];
        if (lt.kind == 0u) {
            // ---- punctual point light: N.L * 1/(c + l.d + q.d^2) ----
            vec3  to   = lt.position - P;
            float dist = length(to);
            if (dist < 1e-4) continue;
            vec3  L    = to / dist;
            float nl   = max(0.0, dot(N, L));
            if (nl <= 0.0) continue;
            float att  = 1.0 / max(lt.atten.x + lt.atten.y * dist + lt.atten.z * dist * dist, 1e-4);
            total += lt.color * (nl * att);
            continue;
        }
        if (lt.kind != 3u) continue;
        vec3 he = lt.direction;
        vec3 eN; vec2 ext;
        if (he.x <= he.y && he.x <= he.z)      { eN = vec3(1,0,0); ext = vec2(he.y, he.z); }
        else if (he.y <= he.z)                 { eN = vec3(0,1,0); ext = vec2(he.x, he.z); }
        else                                   { eN = vec3(0,0,1); ext = vec2(he.x, he.y); }
        float area = 4.0 * ext.x * ext.y;
        vec3  ta = normalize(abs(eN.y) > 0.9 ? vec3(1,0,0) : cross(eN, vec3(0,1,0)));
        vec3  tb = cross(eN, ta);
        vec3 esum = vec3(0.0);
        for (int gy = 0; gy < GRID; ++gy)
        for (int gx = 0; gx < GRID; ++gx) {
            float u = (float(gx) + 0.5) / float(GRID) * 2.0 - 1.0;   // cell-centre in [-1,1]
            float v = (float(gy) + 0.5) / float(GRID) * 2.0 - 1.0;
            vec3  ep   = lt.position + ta * (u * ext.x) + tb * (v * ext.y);
            vec3  to   = ep - P;
            float dist = length(to);
            if (dist < 1e-3) continue;
            vec3  L  = to / dist;
            float nl = max(0.0, dot(N, L));
            if (nl <= 0.0) continue;
            float ecos = abs(dot(L, eN));                  // two-sided emitter
            float d2   = max(dist * dist, ext.x * ext.y);  // near-field clamp
            esum += lt.color * (nl * ecos / d2);
        }
        total += esum * (area / float(GRID * GRID));
    }
    return total;
}

// Standard real-time PBR (Karis/UE4, Filament). GGX NDF + fast height-correlated
// Smith visibility (the V term already folds in 1/(4·NdotL·NdotV)) + Schlick
// Fresnel. `a` is the linear roughness (perceptualRoughness²).

// Trowbridge-Reitz / GGX normal distribution.
float D_GGX(float NdotH, float a) {
    float a2 = a * a;
    float f  = (NdotH * a2 - NdotH) * NdotH + 1.0;
    return a2 / (PI * f * f);
}

// Height-correlated Smith visibility, fast approximation (no sqrt) — Filament's
// V_SmithGGXCorrelatedFast. Includes the 1/(4·NdotL·NdotV) denominator.
float V_SmithGGXFast(float NdotV, float NdotL, float a) {
    float v = mix(2.0 * NdotL * NdotV, NdotL + NdotV, a);
    return 0.5 / max(v, 1e-5);
}

// Schlick Fresnel (f90 = 1).
vec3 F_Schlick(float VdotH, vec3 F0) {
    float f = pow(1.0 - VdotH, 5.0);
    return F0 + (vec3(1.0) - F0) * f;
}

vec3 ACESFilm(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    RenderInstance inst = instances[v_in.instance_id];

    // Default to the material's constant albedo (baseColorFactor); a diffuse texture overrides it.
    vec3  albedo    = inst.albedo;
    float alpha     = 1.0;
    vec3  nmap      = vec3(0.0, 0.0, 1.0);
    float metallic  = 0.0;
    float roughness = 1.0;

    if (inst.diffuse_idx != NO_TEX) {
        vec4 d = sample_material(inst.diffuse_idx, v_in.uv);
        albedo = d.rgb;
        alpha  = d.a;
    }
    // Early-out for empty texels; the A2C gradient zone is handled by frag_color.a below.
    if (alpha < 0.05) discard;
    if (inst.normal_idx != NO_TEX) {
        vec2 xy = sample_material(inst.normal_idx, v_in.uv).rg * 2.0 - 1.0;
        nmap = vec3(xy, sqrt(max(1.0 - dot(xy, xy), 0.0)));
    }
    if (inst.rough_metal_idx != NO_TEX) {
        vec2 rm = sample_material(inst.rough_metal_idx, v_in.uv).rg;
        roughness = rm.x;
        metallic  = rm.y;
    }

    // Cotangent-frame tangent space (no tangents in stream).
    vec3 dp1  = dFdx(v_in.world_pos);
    vec3 dp2  = dFdy(v_in.world_pos);
    vec2 duv1 = dFdx(v_in.uv);
    vec2 duv2 = dFdy(v_in.uv);
    vec3 tangent   = normalize(duv2.y * dp1 - duv1.y * dp2);
    vec3 bitangent = normalize(-duv2.x * dp1 + duv1.x * dp2);

    vec3 n0 = normalize(v_in.normal);
    vec3 t0 = normalize(tangent   - n0 * dot(n0, tangent));
    vec3 b0 = normalize(bitangent - n0 * dot(n0, bitangent) - t0 * dot(t0, bitangent));
    mat3 TBN = mat3(t0, b0, n0);

    vec3 N = normalize(TBN * nmap);

    vec3 camera_pos = view.inv_view[3].xyz;
    vec3 V = normalize(camera_pos - v_in.world_pos);
    vec3 L = normalize(-view.light_dir.xyz);
    vec3 H = normalize(V + L);

    float NdotH = max(dot(N, H), 0.0);
    float NdotV = max(dot(N, V), 1e-4);
    float NdotL = max(dot(N, L), 1e-4);
    float VdotH = max(dot(V, H), 0.0);

    vec3 F0       = mix(vec3(0.04), albedo, metallic);
    vec3 radiance = view.light_color.xyz;

    // Cook-Torrance specular: D · V · F (single-scatter).
    float a        = roughness * roughness;
    float D        = D_GGX(NdotH, a);
    float Vis      = V_SmithGGXFast(NdotV, NdotL, a);
    vec3  F        = F_Schlick(VdotH, F0);
    vec3  specular = D * Vis * F;

    // Lambert diffuse, energy-balanced against specular; metals have none.
    vec3 kD      = (vec3(1.0) - F) * (1.0 - metallic);
    vec3 diffuse = kD * albedo / PI;

    // Ambient = constant ambient irradiance · albedo · AO. AO is an occlusion
    // factor (0..1), it scales the ambient fill — it is NOT the fill itself, so it
    // must multiply an intensity, not stand in for one. Tune AMBIENT_INTENSITY:
    // lower = darker shadows, higher = flatter fill.
    const float AMBIENT_INTENSITY = 0.02;
    // AO_VISIBILITY: how much the SDF AO darkens the FULL result (game-style), not just ambient.
    // 0 = AO only on ambient (physical, invisible on lit surfaces); 1 = AO fully modulates direct
    // light too (every concave/90° edge visibly darker). ~0.85 = strong but keeps lit areas lit.
    const float AO_VISIBILITY = 0.85;
    float ao     = texture(u_ao, gl_FragCoord.xy / view.viewport).r;
    vec3 Lo      = (diffuse + specular) * radiance * NdotL;

    vec3 ambient = vec3(AMBIENT_INTENSITY) * albedo;

    // Per-pixel DIRECT lighting from the emissive area emitter (Cornell panel), Lambert diffuse. This
    // is the sharp, high-frequency term the low-res surfel cache can't represent (it would show as
    // discs); the surfel GI blit adds the smooth INDIRECT bounce on top.
    vec3 emitter = albedo / PI * emitter_irradiance(v_in.world_pos, n0);

    // Emissive surfaces (e.g. the cornell light panel) emit directly — added as radiance, not
    // modulated by AO. Without this the emitter renders as a plain sun-lit diffuse (grey).
    vec3 color   = (ambient + Lo) * mix(1.0, ao, AO_VISIBILITY) + emitter + inst.emissive;
    // Exposure (view_pos.w = BNAN_EXPOSURE) before tonemap. The emitter is bright (high emissive so
    // the GI registers it), so the per-pixel direct needs scaling down into the ACES sweet spot.
    color        = ACESFilm(color * view.view_pos.w);

    // DEBUG: raw AO to screen. white = exposed (ao~1), black = occluded (ao~0). No tonemap.
#define DEBUG_AO_VIEW 0
#if DEBUG_AO_VIEW
    color = vec3(ao);
#endif

    // .a drives hardware alpha-to-coverage (pipeline has alphaToCoverageEnable);
    // no blending stage, so color stays un-premultiplied.
    frag_color = vec4(color, alpha);
}
