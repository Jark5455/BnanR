use cgmath::Vector3;
use serde::{Deserialize, Serialize};
use anyhow::*;

use crate::mesh::Vertex;
use crate::sdf::GroupSdfStorage;

#[repr(C)]
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AABBox {
    pub low: Vector3<f32>,
    pub high: Vector3<f32>,
    pub shortest_edge: f32,
    pub longest_edge: f32,
}

impl Default for AABBox {
    fn default() -> Self {
        AABBox {
            low: Vector3::new(0.0, 0.0, 0.0),
            high: Vector3::new(0.0, 0.0, 0.0),
            shortest_edge: 0.0,
            longest_edge: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Cluster {
    pub triangle_count: u8,
    pub vertex_count: u8,
    pub lod_level: u8,
    pub group_child_index: u8,

    pub vertices: u32,
    pub indices: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct TraversalMetric {
    pub bounding_sphere_x: f32, // scalar on purpose to prevent autopacking / autoalignment
    pub bounding_sphere_y: f32,
    pub bounding_sphere_z: f32,
    pub bounding_sphere_radius: f32,
    pub max_quadric_error: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Group {
    pub resident_id: u32,
    pub cluster_resident_id: u32,

    pub lod_level: u16,
    pub cluster_count: u16,

    pub traversal_metric: TraversalMetric,
}

#[derive(Clone, Debug)]
pub struct GroupStorageObject {
    pub group: Group,
    pub clusters: Vec<Cluster>,
    pub cluster_generating_groups: Vec<u32>,
    pub cluster_bboxes: Vec<AABBox>,

    pub positions: Vec<Vector3<f32>>,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,

    // Per-cluster signed distance fields, packed into one shared voxel pool. Baked by the
    // importer and streamed alongside this group. Empty until baked.
    pub cluster_sdfs: GroupSdfStorage,
}

impl GroupStorageObject {
    pub fn empty() -> Self {
        GroupStorageObject {
            group: Default::default(),
            clusters: vec![],
            cluster_generating_groups: vec![],
            cluster_bboxes: vec![],
            positions: vec![],
            vertices: vec![],
            indices: vec![],
            cluster_sdfs: GroupSdfStorage::empty(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct NodeRange(u32);

impl NodeRange {
    pub fn set_child(&mut self, offset: u32, count: u32) {
        // Clear bit 0, then set it to 0
        self.0 = (self.0 & !0x1) | (false as u32);

        // Mask to 26 bits: 0x3FFFFFF
        // Shifted by 1 bit to skip isGroup
        let mask = 0x3FFFFFF << 1;
        self.0 = (self.0 & !mask) | ((offset & 0x3FFFFFF) << 1);

        // Mask to 5 bits: 0x1F
        // Shifted by 27 bits (1 + 26)
        let mask = 0x1F << 27;
        self.0 = (self.0 & !mask) | ((count & 0x1F) << 27);
    }

    pub fn new_child(offset: u32, count: u32) -> Self {
        let mut range = NodeRange(0);
        range.set_child(offset, count);
        range
    }

    pub fn set_group(&mut self, index: u32, count: u32) {
        // Clear bit 0, then set it to 1
        self.0 = (self.0 & !0x1) | (true as u32);

        // 23 bits starting at bit 1
        let mask = 0x7FFFFF << 1;
        self.0 = (self.0 & !mask) | ((index & 0x7FFFFF) << 1);

        // 8 bits starting at bit 24 (1 + 23)
        let mask = 0xFF << 24;
        self.0 = (self.0 & !mask) | ((count & 0xFF) << 24);
    }

    pub fn new_group(index: u32, count: u32) -> Self {
        let mut range = NodeRange(0);
        range.set_group(index, count);
        range
    }

    pub fn is_group(&self) -> bool {
        (self.0 & 0x1) != 0
    }

    pub fn get_child_offset(&self) -> Result<u32> {
        if self.is_group() { bail!("Node is a group, but get_child_offset() was called on it") }
        Ok((self.0 >> 1) & 0x3FFFFFF)
    }

    pub fn get_child_count(&self) -> Result<u32> {
        if self.is_group() { bail!("Node is a group, but get_child_count() was called on it") }
        Ok((self.0 >> 27) & 0x1F)
    }

    pub fn get_group_index(&self) -> Result<u32> {
        if !self.is_group() { bail!("Node is not a group, but get_group_index() was called on it") }
        Ok((self.0 >> 1) & 0x7FFFFF)
    }

    pub fn get_group_cluster_count(&self) -> Result<u32> {
        if !self.is_group() { bail!("Node is not a group, but get_group_cluster_count() was called on it") }
        Ok((self.0 >> 24) & 0xFF)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Node {
    pub node_range: NodeRange,
    pub traversal_metric: TraversalMetric,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct LodLevel {
    pub min_bounding_sphere_radius: f32,
    pub min_max_quadric_error: f32,
    pub group_offset: u32,
    pub group_count: u32,
    pub cluster_offset: u32,
    pub cluster_count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Geometry {
    pub instance_offset: u32,
    pub instance_count: u32,
    pub lod_levels_count: u8,
    pub cached_blas_lod_level: u8,

    pub low_detail_triangles: u16,
    pub low_detail_group_id: u32,
    pub low_detail_blas_address: u64,

    pub cached_blas_address: u64,
    pub bbox: AABBox,

    pub lod_levels_rw_ref: u64,
    pub nodes_ro_ref: u64,
    pub nodes_bboxes_ro_ref: u64,
    pub streaming_group_addresses_rw_ref: u64,
    pub preloaded_groups_ro_ref: u64,
    pub preloaded_cluster_clas_addresses_ro_ref: u64,
    pub preloaded_cluster_clas_sizes_ro_ref: u64,
}