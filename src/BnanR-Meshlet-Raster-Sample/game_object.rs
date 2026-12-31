use cgmath::*;
use serde::{Serialize, Deserialize};
use bnan_derive::Component;


#[derive(Component, Serialize, Deserialize, Clone)]
pub struct TransformComponent {
    pub translation: Vector3<f32>,
    pub rotation: Vector3<f32>,
    pub scale: Vector3<f32>,

    pub transform: Option<Matrix4<f32>>,
}

impl TransformComponent {
    pub fn model_matrix(&self) -> Matrix4<f32> {
        
        if let Some(transform) = self.transform {
            return transform;
        }
        
        let c3 = self.rotation.z.cos();
        let s3 = self.rotation.z.sin();
        let c2 = self.rotation.y.cos();
        let s2 = self.rotation.y.sin();
        let c1 = self.rotation.x.cos();
        let s1 = self.rotation.x.sin();

        let mut mat = Matrix4::identity();

        mat[0][0] = self.scale.x * (c1 * c3 + s1 * s2 * s3);
        mat[0][1] = self.scale.x * (c2 * s3);
        mat[0][2] = self.scale.x * (c1 * s2 * s3 - c3 * s1);

        mat[1][0] = self.scale.y * (c3 * s1 * s2 - c1 * s3);
        mat[1][1] = self.scale.y * (c2 * s3);
        mat[1][2] = self.scale.y * (c1 * c3 * s2 + s1 * s3);

        mat[2][0] = self.scale.z * (c2 * s1);
        mat[2][1] = self.scale.z * (-s2);
        mat[2][2] = self.scale.z * (c1 * c2);

        mat[3][0] = self.translation.x;
        mat[3][1] = self.translation.y;
        mat[3][2] = self.translation.z;

        mat
    }
}

#[derive(Component, Serialize, Deserialize, Clone)]
pub struct MeshComponent {
    pub mesh_id: u32,
    pub mesh_offset: u32,
    pub meshlet_count: u32,
}

#[derive(Component, Serialize, Deserialize, Clone)]
pub struct DiffuseComponent {
    pub index: u32,
    /// True if this object is not fully opaque (diffuse alpha < 1 somewhere, or
    /// material opacity < 1). Render opaque objects before transparent ones.
    pub transparent: bool,
}

/// Emitted radiance (emissiveFactor × strength). Mirrors `bnan_pkg`'s `EmissiveComponent`
/// (bincode positional). Emissive surfaces act as area lights via the GI surface cache.
#[derive(Component, Serialize, Deserialize, Clone)]
pub struct EmissiveComponent {
    pub color: [f32; 3],
}

/// Constant albedo (baseColorFactor). Mirrors `bnan_pkg`'s `AlbedoComponent`. Used when the entity
/// has no diffuse texture (e.g. untextured glTF materials).
#[derive(Component, Serialize, Deserialize, Clone)]
pub struct AlbedoComponent {
    pub color: [f32; 3],
}


#[derive(Component, Serialize, Deserialize, Clone)]
pub struct NormalComponent {
    pub index: u32,
}

#[derive(Component, Serialize, Deserialize, Clone)]
pub struct RoughMetalComponent {
    pub index: u32,
}

/// Punctual light extracted from the scene. Mirrors `bnan_pkg`'s `LightComponent`
/// — field order/types must stay in sync (bincode is positional). `kind`: 0 =
/// point, 1 = spot, 2 = directional. World position is on `TransformComponent`.
#[derive(Component, Serialize, Deserialize, Clone)]
pub struct LightComponent {
    pub kind: u8,
    pub color: [f32; 3],
    pub direction: [f32; 3],
    pub atten_constant: f32,
    pub atten_linear: f32,
    pub atten_quadratic: f32,
    pub inner_cone: f32,
    pub outer_cone: f32,
}