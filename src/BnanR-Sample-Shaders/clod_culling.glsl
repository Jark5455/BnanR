// Frustum culling helpers. Algorithm from NVIDIA vk_lod_clusters' culling.glsl
// (Apache 2.0); implemented for BnanR.

#ifndef CLOD_CULLING_GLSL
#define CLOD_CULLING_GLSL

const float CLOD_CLIP_EPS = 1.2e-07;

// Guard band for the side (x/y) frustum planes. >1 widens the tested frustum so
// geometry just outside the screen edge stays in the draw set, avoiding a
// single-frame pop as it crosses the boundary while turning. Near/far (z) kept
// exact. 1.15 = ~15% wider horizontally/vertically.
const float CLOD_FRUSTUM_GUARD = 1.15;

// Returns culling-bit mask of clip-space position against the 6 planes.
uint cull_bits_of(vec4 h) {
    float gw = h.w * CLOD_FRUSTUM_GUARD;  // widened side-plane bound
    uint b = 0u;
    b |= h.x < -gw  ?  1u : 0u;
    b |= h.x >  gw  ?  2u : 0u;
    b |= h.y < -gw  ?  4u : 0u;
    b |= h.y >  gw  ?  8u : 0u;
    b |= h.z <  0.0 ? 16u : 0u;
    b |= h.z >  h.w ? 32u : 0u;
    b |= h.w <= 0.0 ? 64u : 0u;
    return b;
}

vec4 corner_of(vec3 lo, vec3 hi, int i) {
    return vec4(
        (i & 1) != 0 ? hi.x : lo.x,
        (i & 2) != 0 ? hi.y : lo.y,
        (i & 4) != 0 ? hi.z : lo.z,
        1.0
    );
}

// Frustum-cull an OBB given (object-space AABB, world matrix, view-proj).
// Returns true if the box may be visible (any corner inside frustum).
bool frustum_visible(mat4 view_proj, vec3 lo, vec3 hi, mat4 model) {
    mat4 mvp = view_proj * model;
    uint and_bits = ~0u;
    for (int i = 0; i < 8; i++) {
        vec4 h = mvp * corner_of(lo, hi, i);
        and_bits &= cull_bits_of(h);
    }
    return and_bits == 0u;
}

#endif // CLOD_CULLING_GLSL
