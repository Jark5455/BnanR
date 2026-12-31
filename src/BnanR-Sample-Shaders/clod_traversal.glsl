// LOD-DAG traversal metric (after NVIDIA vk_lod_clusters, Apache 2.0): compares
// projected geometric error against a pixel-error threshold. Coarse enough when
// error_over_distance >= threshold.

#ifndef CLOD_TRAVERSAL_GLSL
#define CLOD_TRAVERSAL_GLSL

// Returns true when the metric tells us we are coarse enough at this node.
// `instance_to_eye` maps object space to eye space for the current instance.
// `uniform_scale` is max( |row0|, |row1|, |row2| ) of the model matrix.
bool test_for_traversal(mat4 instance_to_eye,
                        float uniform_scale,
                        TraversalMetric metric,
                        float threshold,
                        float near_plane)
{
    vec3  sphere_obj = ts_get_center(metric);
    vec3  sphere_eye = (instance_to_eye * vec4(sphere_obj, 1.0)).xyz;
    float dist       = length(sphere_eye);
    float err_dist   = max(near_plane, dist - metric.bounding_sphere_radius * uniform_scale);
    float err_over_d = metric.max_quadric_error * uniform_scale / err_dist;
    return err_over_d >= threshold;
}

#endif // CLOD_TRAVERSAL_GLSL
