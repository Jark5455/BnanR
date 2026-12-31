use cgmath::*;
use serde::{Serialize, Deserialize};

#[repr(C)]
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Vertex {
    pub normal: Vector3<f32>,
    pub uv: Vector2<f32>,
}
