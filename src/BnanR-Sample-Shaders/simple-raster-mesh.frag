#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_nonuniform_qualifier : require

layout(location = 0) out vec4 frag_color;

layout(location = 0) in vec3 v_world;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;

layout(set = 0, binding = 0) uniform UBO {
    mat4 projection;
    mat4 view;
    mat4 invView;
    vec4 frustumPlanes[6];
    vec4 light_dir;
    vec4 light_color;
} ubo;

layout(set = 2, binding = 0) uniform EntityData {
    mat4 model[1024];
} entity_data;

layout(set = 2, binding = 0) uniform sampler2D diffuse_sampler[];
layout(set = 2, binding = 1) uniform sampler2D normal_sampler[];
layout(set = 2, binding = 2) uniform sampler2D metal_sampler[];
layout(set = 2, binding = 3) uniform sampler2D rough_sampler[];

const uint U32_MAX = 4294967295;

layout(push_constant) uniform Push {
    mat4 model;
    uint geometry_index;
    uint diffuse_idx;
    uint normal_idx;
    uint metal_idx;
    uint rough_idx;
} push;

const float PI = 3.14159265359;

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 fresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float DistributionGGX(vec3 N, vec3 H, float roughness) {
    float a      = roughness*roughness;
    float a2     = a*a;
    float NdotH  = max(dot(N, H), 0.0);
    float NdotH2 = NdotH*NdotH;

    float num   = a2;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    denom = PI * denom * denom;

    return num / denom;
}

float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = (roughness + 1.0);
    float k = (r*r) / 8.0;

    float num   = NdotV;
    float denom = NdotV * (1.0 - k) + k;

    return num / denom;
}

float SmithJointGGX(float NdotV, float NdotL, float roughness) {
    float a2 = roughness * roughness;
    float visV = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2);
    float visL = NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
    return 0.5 / (visV + visL);
}

float GeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    float NdotV = max(dot(N, V), 0.0);
    float NdotL = max(dot(N, L), 0.0);
    float ggx2  = GeometrySchlickGGX(NdotV, roughness);
    float ggx1  = GeometrySchlickGGX(NdotL, roughness);

    return ggx1 * ggx2;
}

vec3 AverageFresnel(vec3 F0) {
    return F0 + (vec3(1.0) - F0) * (1.0 / 21.0);
}

float DirectionalAlbedo(float NdotV, float roughness) {
    float a = roughness;
    float c = NdotV;
    float e = 1.0 - (0.15 * a * a + 0.35 * a) * (1.0 - c);
    return clamp(e, 0.0, 1.0);
}

vec3 ACESFilm(vec3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp((x*(a*x+b))/(x*(c*x+d)+e), 0.0, 1.0);
}

void main() {

    vec3 albedo = vec3(0.0, 0.0, 0.0);
    vec3 normal = vec3(0.5, 0.5, 1.0);
    float metallic = 0.0;
    float roughness = 1.0;

    if (push.diffuse_idx != U32_MAX) {
        albedo = texture(diffuse_sampler[push.diffuse_idx], v_uv).rgb;
    }

    if (push.normal_idx != U32_MAX) {
        normal = texture(normal_sampler[push.normal_idx], v_uv).rgb;
    }

    if (push.metal_idx != U32_MAX) {
        metallic = texture(metal_sampler[push.metal_idx], v_uv).x;
    }

    if (push.rough_idx != U32_MAX) {
        roughness = texture(rough_sampler[push.rough_idx], v_uv).x;
    }

    mat4 model = push.model;
    
    // Compute tangent from screen-space derivatives (tangent not available in streamed data)
    vec3 dp1 = dFdx(v_world);
    vec3 dp2 = dFdy(v_world);
    vec2 duv1 = dFdx(v_uv);
    vec2 duv2 = dFdy(v_uv);
    vec3 tangent = normalize(duv2.y * dp1 - duv1.y * dp2);
    vec3 bitangent = normalize(-duv2.x * dp1 + duv1.x * dp2);

    vec3 n0 = normalize(vec3(model * vec4(v_normal, 0.0)));
    vec3 t0 = normalize(tangent - n0 * dot(n0, tangent));
    vec3 b0 = normalize(bitangent - n0 * dot(n0, bitangent) - t0 * dot(t0, bitangent));
    mat3 TBN = mat3(t0, b0, n0);

    vec3 N = normalize(TBN * (normal * 2.0  - 1.0));

    vec3 camera_pos = ubo.invView[3].xyz;
    vec3 V = normalize(camera_pos - v_world);
    // vec3 N = normalize(v_normal);

    vec3 L = normalize(-ubo.light_dir.xyz);
    vec3 H = normalize(V + L);

    float NdotV = max(dot(N, V), 0.0001);
    float NdotL = max(dot(N, L), 0.0001);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    // 4. Material Setup
    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    vec3 radiance = ubo.light_color.xyz;

    // 5. Specular Single Scattering (Cook-Torrance)
    float D = DistributionGGX(N, H, roughness);
    float V_vis = SmithJointGGX(NdotV, NdotL, roughness);
    vec3 F = fresnelSchlickRoughness(VdotH, F0, roughness);
    vec3 fr_ss = D * V_vis * F;

    // 6. Kulla-Conty Energy Compensation (Multi-Scattering)
    float E_v = DirectionalAlbedo(NdotV, roughness);
    float E_l = DirectionalAlbedo(NdotL, roughness);
    float E_avg = 0.65; // Average directional albedo (can be precomputed)
    vec3 F_avg = AverageFresnel(F0);

    // Multi-scatter lobe
    vec3 f_ms = F_avg * F_avg * (1.0 - E_v) * (1.0 - E_l) / (PI * (1.0 - E_avg));
    vec3 specular = fr_ss + f_ms;

    // 7. Diffuse with Energy Conservation
    // Surfaces absorb light that is not reflected by specular (single or multi)
    vec3 kS = F;
    vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic);
    // Multiply by E_v to account for roughness-dependent energy loss in diffuse
    vec3 diffuse = kD * albedo * (E_v / PI);

    // 8. Final Composition
    vec3 Lo = (diffuse + specular) * radiance * NdotL;

    // Ambient (Ideally replaced by IBL Irradiance/Radiance)
    vec3 ambient = vec3(0.03) * albedo * E_v;
    vec3 color = ambient + Lo;

    // 9. Post-Processing
    color = ACESFilm(color);
    frag_color = vec4(color, 1.0);

    /*
    // 2. Radiance
    // Directional lights do not attenuate over distance.
    vec3 radiance = ubo.light_color.xyz;

    // 3. Cook-Torrance BRDF (same as point light)
    float NDF = DistributionGGX(N, H, roughness);
    float G   = GeometrySmith(N, V, L, roughness);

    vec3 F0 = vec3(0.04);
    F0      = mix(F0, albedo, metallic);
    vec3 F  = fresnelSchlickRoughness(max(dot(H, V), 0.0), F0, roughness);

    vec3 numerator    = NDF * G * F;
    float denominator = 4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 0.0001;
    vec3 specular     = numerator / denominator;

    // 4. Energy Conservation
    vec3 kS = F;
    vec3 kD = vec3(1.0) - kS;
    kD *= 1.0 - metallic;

    // 5. Final Outgoing Radiance (Lo)
    float NdotL = max(dot(N, L), 0.0);
    Lo += (kD * albedo / PI + specular) * radiance * NdotL;

    vec3 ambient = vec3(0.03) * albedo;
    vec3 color   = ambient + Lo;
    color = ACESFilm(color);

    frag_color = vec4(color, 1.0);
    */
}