use std::sync::Arc;

use anyhow::*;
use bincode;
use cgmath::Vector3;

use crate::bpk::codec;
use crate::bpk::format::*;
use crate::clod_shaderio::*;
use crate::mesh::Vertex;
use crate::sdf::{ClusterSdfDesc, GroupSdfStorage};

pub struct BpkSpan {
    toc: Arc<BpkToc>,
    data: Arc<dyn AsRef<[u8]> + Send + Sync>,
    start: u64,
    end: u64,
}

impl BpkSpan {
    pub fn new(toc: Arc<BpkToc>, data: Arc<dyn AsRef<[u8]> + Send + Sync>, start: u64, end: u64) -> Self {
        Self { toc, data, start, end }
    }

    pub fn file(&self, path: &str) -> Result<&[u8]> {
        match self.toc.get_node(path) {
            Some(BpkNode::File { offset, size }) => {
                if *offset < self.start || offset + size > self.end {
                    bail!("{} lies outside the span", path);
                }
                Ok(&(*self.data).as_ref()[*offset as usize..(offset + size) as usize])
            }
            Some(BpkNode::Directory { .. }) => bail!("{} is a directory, not a file", path),
            None => bail!("Path not found: {}", path),
        }
    }

    pub fn read_file(&self, path: &str) -> Result<Vec<u8>> {
        Ok(self.file(path)?.to_vec())
    }

    pub fn load_image(&self, path: &str) -> Result<(BpkImageHeader, Vec<u8>)> {
        let header_path = format!("{}.meta", path);

        let header_blob = self.read_file(header_path.as_str())?;
        let header: BpkImageHeader = bincode::deserialize(&header_blob)?;

        let uncompressed = codec::decompress(self.file(path)?, header.data_len as usize)?;

        let checksum = sha256::digest(&uncompressed);
        if checksum != header.data_checksum {
            bail!("Bad checksum");
        }

        Ok((header, uncompressed))
    }

    pub fn load_buffer(&self, path: &str) -> Result<(BpkBufferHeader, Vec<u8>)> {

        let header_path = format!("{}.meta", path);
        let header_blob = self.read_file(header_path.as_str())?;
        let header: BpkBufferHeader = bincode::deserialize(&header_blob)?;

        let uncompressed = codec::decompress(self.file(path)?, header.data_len as usize)?;

        let checksum = sha256::digest(&uncompressed);
        if checksum != header.data_checksum {
            bail!("Bad checksum");
        }

        Ok((header, uncompressed))
    }

    /// Returns the header for an image without decompressing the payload.
    /// Use `header.data_len` to size the destination slice for `load_image_into`.
    pub fn image_header(&self, path: &str) -> Result<BpkImageHeader> {
        let header_path = format!("{}.meta", path);
        let header_blob = self.read_file(header_path.as_str())?;
        Ok(bincode::deserialize(&header_blob)?)
    }

    /// Returns the header for a buffer without decompressing the payload.
    pub fn buffer_header(&self, path: &str) -> Result<BpkBufferHeader> {
        let header_path = format!("{}.meta", path);
        let header_blob = self.read_file(header_path.as_str())?;
        Ok(bincode::deserialize(&header_blob)?)
    }

    /// Decompress an image payload directly into `dst` (e.g. a mapped staging
    /// buffer), avoiding the intermediate owned `Vec` that `load_image` returns.
    ///
    /// `dst` must be at least `header.data_len` bytes. Returns the header and
    /// the number of bytes written. Checksum is skipped on the hot path; call
    /// `load_image` if verification is needed.
    pub fn load_image_into(&self, path: &str, dst: &mut [u8]) -> Result<(BpkImageHeader, usize)> {
        let header = self.image_header(path)?;
        let written = self.decompress_into(path, header.data_len as usize, dst)?;
        Ok((header, written))
    }

    /// Decompress a buffer payload directly into `dst`. See `load_image_into`.
    pub fn load_buffer_into(&self, path: &str, dst: &mut [u8]) -> Result<(BpkBufferHeader, usize)> {
        let header = self.buffer_header(path)?;
        let written = self.decompress_into(path, header.data_len as usize, dst)?;
        Ok((header, written))
    }

    pub fn decompress_into(&self, path: &str, data_len: usize, dst: &mut [u8]) -> Result<usize> {
        if dst.len() < data_len {
            bail!("dst too small: {} bytes, need {}", dst.len(), data_len);
        }

        let written = codec::decompress_into(self.file(path)?, &mut dst[..data_len])?;

        if written != data_len {
            bail!("decompressed {} bytes, expected {}", written, data_len);
        }

        Ok(written)
    }

    pub fn load_mesh(&self, meshlet_path: &str) -> Result<(Vec<Vector3<f32>>, Vec<Vertex>, Vec<u32>)> {
        let pos_path = format!("{}/positions", meshlet_path);
        let (positions_header, mut positions_data) = self.load_buffer(&pos_path)?;
        let positions_ptr = positions_data.as_mut_ptr() as *mut Vector3<f32>;
        std::mem::forget(positions_data);

        let positions = unsafe { Vec::from_raw_parts(positions_ptr, positions_header.instance_count as usize, positions_header.instance_count as usize) };

        let vert_path = format!("{}/vertices", meshlet_path);
        let (vertices_header, mut vertices_data) = self.load_buffer(&vert_path)?;
        let vertices_ptr = vertices_data.as_mut_ptr() as *mut Vertex;
        std::mem::forget(vertices_data);

        let vertices = unsafe { Vec::from_raw_parts(vertices_ptr, vertices_header.instance_count as usize, vertices_header.instance_count as usize) };

        let tri_path = format!("{}/triangles", meshlet_path);
        let (triangles_header, mut triangles_data) = self.load_buffer(&tri_path)?;
        let triangles_ptr = triangles_data.as_mut_ptr() as *mut u32;
        std::mem::forget(triangles_data);

        let triangles = unsafe { Vec::from_raw_parts(triangles_ptr, triangles_header.instance_count as usize, triangles_header.instance_count as usize) };

        Ok((positions, vertices, triangles))
    }

    pub fn load_group_header(&self, path: &str) -> Result<GroupStorageHeader> {
        let header_path = format!("{}/group.meta", path);
        let header_blob = self.read_file(header_path.as_str())?;
        let group_header: GroupStorageHeader = bincode::deserialize(&header_blob)?;

        Ok(group_header)
    }

    pub fn load_group_mesh(&self, path: &str) -> Result<GroupStorageObject> {
        let group_header = self.load_group_header(path)?;
        let (positions, vertices, indices) = self.load_mesh(format!("{}/data", path).as_str())?;

        let group_data = Group {
            resident_id: 0,
            cluster_resident_id: 0,
            lod_level: group_header.group.lod_level,
            cluster_count: group_header.group.cluster_count,
            traversal_metric: group_header.group.traversal_metric.clone(),
        };

        Ok(GroupStorageObject {
            group: group_data,
            clusters: group_header.clusters,
            cluster_generating_groups: group_header.cluster_generating_groups,
            cluster_bboxes: group_header.cluster_bboxes,
            positions,
            vertices,
            indices,
            cluster_sdfs: GroupSdfStorage::empty(),
        })
    }

    pub fn load_group_sdf(&self, path: &str) -> Result<GroupSdfStorage> {
        // Rebuild the SDF storage from the sibling descs file + voxel buffer. Both are absent
        // for pre-SDF archives or groups with no SDFs, so tolerate them being missing.
        let descs_path = format!("{}/sdf.descs", path);
        let sdf_path = format!("{}/sdf", path);
        Ok(if let Some(descs_blob) = self.read_file(&descs_path).ok() {
            let descs: Vec<ClusterSdfDesc> = bincode::deserialize(&descs_blob)?;
            let (_, bytes) = self.load_buffer(&sdf_path)?;
            let voxels = bytes
                .chunks_exact(size_of::<u16>())
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            GroupSdfStorage::from_parts(descs, voxels)
        } else {
            GroupSdfStorage::empty()
        })
    }

    pub fn load_group(&self, path: &str) -> Result<GroupStorageObject> {
        let mut group = self.load_group_mesh(path)?;
        group.cluster_sdfs = self.load_group_sdf(path)?;
        Ok(group)
    }

    pub fn load_mesh_geometry_header(&self, path: &str) -> Result<BnanClusterMeshGeometryHeader> {
        let header_path = format!("{}/mesh.meta", path);
        let header_blob = self.read_file(header_path.as_str())?;

        let header: BnanClusterMeshGeometryHeader = bincode::deserialize(&header_blob)?;

        Ok(header)
    }

    pub fn load_scene(&self, path: &str) -> Result<BpkSceneHeader> {
        let meta_path = format!("{}/scene.meta", path);
        let header_bytes = self.read_file(&meta_path)?;
        let header: BpkSceneHeader = bincode::deserialize(&header_bytes)?;
        Ok(header)
    }
}

pub fn group_mesh_files(group_path: &str) -> [String; 2] {
    [format!("{group_path}/data"), format!("{group_path}/group.meta")]
}

pub fn group_sdf_files(group_path: &str) -> [String; 3] {
    [format!("{group_path}/sdf"), format!("{group_path}/sdf.descs"), format!("{group_path}/sdf.meta")]
}
