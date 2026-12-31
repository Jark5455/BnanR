// HBAO+ (simplified single-pass) shared GLSL.
// Algorithm adapted from NVIDIA HBAO+ (GFSDK_SSAO) CoarseAO/ReconstructNormal/
// Blur shaders; reimplemented as compute for BnanR. The engine uses an infinite
// reverse-Z projection, so view depth is simply near/hwDepth.

#ifndef HBAO_COMMON_GLSL
#define HBAO_COMMON_GLSL

#extension GL_EXT_scalar_block_layout : require

#define HBAO_PI            3.14159265359
#define HBAO_NUM_DIRECTIONS 8
#define HBAO_NUM_STEPS      4
#define HBAO_KERNEL_RADIUS  8   // bilateral blur half-width (pixels)

// Push constants shared by hbao.comp + hbao-blur.comp. Host fills from BnanCamera.
layout(push_constant, scalar) uniform HbaoPush {
    vec2  inv_full_res;     // 1/width, 1/height
    vec2  uv_to_view_a;     // (2/proj00, 2/proj11)
    vec2  uv_to_view_b;     // (-1/proj00, -1/proj11)
    float near_plane;       // z_view = near/hwDepth (reverse-Z, infinite far)
    float radius_to_screen; // world AO radius projected to pixels = this / z_view
    float r2;               // (world radius)^2
    float neg_inv_r2;       // -1 / r2
    float ndotv_bias;       // horizon bias
    float ao_multiplier;    // AO strength (0 disables)
    float pow_exponent;     // contrast on final AO
    float blur_sharpness;   // cross-bilateral depth sharpness
    int   op;               // 0 = blurX, 1 = blurY (blur shader only)
} pc;

// Sentinel view depth written for background (no geometry) texels.
#define HBAO_BACKGROUND_Z 1.0e6

// Reverse-Z, infinite-far: clip.z/clip.w = near/z_view  =>  z_view = near/hwDepth.
float hbao_view_depth(float hw_depth) {
    return pc.near_plane / max(hw_depth, 1.0e-7);
}

// View-space position from screen UV + linear view depth.
vec3 hbao_uv_to_view(vec2 uv, float view_depth) {
    vec2 ndc = pc.uv_to_view_a * uv + pc.uv_to_view_b;
    return vec3(ndc * view_depth, view_depth);
}

#endif // HBAO_COMMON_GLSL
