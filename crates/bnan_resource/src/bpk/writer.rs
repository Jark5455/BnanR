use std::collections::BTreeMap;

use anyhow::*;
use ash::*;
use bincode;
use cgmath::Vector3;

use crate::bpk::codec;
use crate::bpk::format::*;
use crate::clod_shaderio::*;
use crate::mesh::Vertex;

pub enum Blob {
    Bytes(Vec<u8>),
    Source { offset: u64, size: u64 },
}

enum Entry {
    File(Blob),
    Directory(BTreeMap<String, Entry>),
}

pub enum BpkChunk<'a> {
    Bytes(&'a [u8]),
    Source { offset: u64, size: u64 },
}

pub struct BpkLayout<'a> {
    pub header: Vec<u8>,
    pub chunks: Vec<BpkChunk<'a>>,
}

pub struct BpkWriter {
    root: BTreeMap<String, Entry>,
}

fn split(path: &str) -> Vec<&str> {
    path.split('/').filter(|s| !s.is_empty()).collect()
}

fn import(node: &BpkNode) -> Entry {
    match node {
        BpkNode::File { offset, size } => Entry::File(Blob::Source { offset: *offset, size: *size }),
        BpkNode::Directory { children } => Entry::Directory(children.iter().map(|c| (c.name.clone(), import(&c.node))).collect()),
    }
}

fn flatten<'a>(dir: &'a BTreeMap<String, Entry>, parent: &str, out: &mut Vec<(String, Option<&'a Blob>)>) {
    for (name, entry) in dir {
        let path = if parent.is_empty() { name.clone() } else { format!("{parent}/{name}") };
        match entry {
            Entry::File(blob) => out.push((path, Some(blob))),
            Entry::Directory(children) => {
                out.push((path.clone(), None));
                flatten(children, &path, out);
            }
        }
    }
}

impl BpkWriter {
    pub fn new() -> Self {
        Self { root: BTreeMap::new() }
    }

    pub fn from_toc(toc: &BpkToc) -> Self {
        match import(toc.root()) {
            Entry::Directory(root) => Self { root },
            Entry::File(_) => Self::new(),
        }
    }

    pub fn contains(&self, path: &str) -> bool {
        let mut dir = &self.root;
        let parts = split(path);
        for (i, part) in parts.iter().enumerate() {
            match dir.get(*part) {
                Some(Entry::Directory(children)) => dir = children,
                Some(Entry::File(_)) => return i + 1 == parts.len(),
                None => return false,
            }
        }
        true
    }

    fn insert(&mut self, path: &str, entry: Entry) -> Result<()> {
        let parts = split(path);
        let Some((leaf, parents)) = parts.split_last() else { return Ok(()) };
        let mut dir = &mut self.root;
        for part in parents {
            let next = dir.entry(part.to_string()).or_insert_with(|| Entry::Directory(BTreeMap::new()));
            match next {
                Entry::Directory(children) => dir = children,
                Entry::File(_) => bail!("Path conflict: {} is a file, expected directory", part),
            }
        }
        match (dir.get(*leaf), &entry) {
            (Some(Entry::Directory(_)), Entry::Directory(_)) => {}
            _ => {
                dir.insert(leaf.to_string(), entry);
            }
        }
        Ok(())
    }

    pub fn add_directory(&mut self, path: &str) -> Result<()> {
        self.insert(path, Entry::Directory(BTreeMap::new()))
    }

    pub fn add_item(&mut self, path: &str, data: Vec<u8>) -> Result<()> {
        self.insert(path, Entry::File(Blob::Bytes(data)))
    }

    pub fn remove(&mut self, path: &str) -> bool {
        let parts = split(path);
        let Some((leaf, parents)) = parts.split_last() else { return false };
        let mut dir = &mut self.root;
        for part in parents {
            match dir.get_mut(*part) {
                Some(Entry::Directory(children)) => dir = children,
                _ => return false,
            }
        }
        dir.remove(*leaf).is_some()
    }

    pub fn layout(&self) -> BpkLayout<'_> {
        let mut entries = Vec::new();
        flatten(&self.root, "", &mut entries);

        let header_size: usize = 4 + 4 + 8 + entries.iter()
            .map(|(path, blob)| 4 + path.len() + 1 + if blob.is_some() { 16 } else { 0 })
            .sum::<usize>();
        let mut header = Vec::with_capacity(header_size);
        header.extend_from_slice(&BPK_MAGIC.to_le_bytes());
        header.extend_from_slice(&BPK_VERSION.to_le_bytes());
        header.extend_from_slice(&(entries.len() as u64).to_le_bytes());

        let mut chunks = Vec::new();
        let mut offset = header_size as u64;
        for (path, blob) in &entries {
            header.extend_from_slice(&(path.len() as u32).to_le_bytes());
            header.extend_from_slice(path.as_bytes());
            let Some(blob) = blob else {
                header.push(1);
                continue;
            };
            let (chunk, size) = match blob {
                Blob::Bytes(bytes) => (BpkChunk::Bytes(bytes), bytes.len() as u64),
                Blob::Source { offset, size } => (BpkChunk::Source { offset: *offset, size: *size }, *size),
            };
            header.push(0);
            header.extend_from_slice(&offset.to_le_bytes());
            header.extend_from_slice(&size.to_le_bytes());
            chunks.push(chunk);
            offset += size;
        }
        BpkLayout { header, chunks }
    }

    pub fn add_image(&mut self, path: &str, width: u32, height: u32, depth: u32, format: vk::Format, data: &[u8]) -> Result<()> {

        let checksum = sha256::digest(data);
        let compressed = codec::compress(data)?;

        let header = BpkImageHeader {
            width,
            height,
            depth,
            format: format.as_raw(),
            data_len: data.len() as u64,
            data_checksum: checksum
        };
         
        let header_bytes = bincode::serialize(&header)?;

        let header_path = format!("{}.meta", path);
        self.add_item(&header_path, header_bytes)?;
        self.add_item(path, compressed)
    }

    pub fn add_buffer(&mut self, path: &str, instance_size: vk::DeviceSize, instance_count: u32, data: &[u8]) -> Result<()> {

        let checksum = sha256::digest(data);
        let compressed = codec::compress(data)?;

        let header = BpkBufferHeader {
            instance_size,
            instance_count,
            data_len: data.len() as u64,
            data_checksum: checksum,
        };

        let header_bytes = bincode::serialize(&header)?;

        let header_path = format!("{}.meta", path);
        self.add_item(&header_path, header_bytes)?;
        self.add_item(path, compressed)
    }

    pub fn add_mesh(&mut self, path: &str, positions: &[Vector3<f32>], vertices: &[Vertex], triangles: &[u32]) -> Result<()> {
        self.add_directory(path)?;

        let pos_path = format!("{}/positions", path);
        self.add_buffer(&pos_path, size_of::<Vector3<f32>>() as vk::DeviceSize, positions.len() as u32, unsafe { std::slice::from_raw_parts(positions.as_ptr() as *const u8, positions.len() * size_of::<Vector3<f32>>()) })?;

        let vert_path = format!("{}/vertices", path);
        self.add_buffer(&vert_path, size_of::<Vertex>() as vk::DeviceSize, vertices.len() as u32, unsafe { std::slice::from_raw_parts(vertices.as_ptr() as *const u8, vertices.len() * size_of::<Vertex>()) })?;

        let tri_path = format!("{}/triangles", path);
        self.add_buffer(&tri_path, size_of::<u32>() as vk::DeviceSize, triangles.len() as u32, unsafe { std::slice::from_raw_parts(triangles.as_ptr() as *const u8, triangles.len() * size_of::<u32>()) })?;

        Ok(())
    }

    pub fn add_group(&mut self, path: &str, group: &GroupStorageObject) -> Result<()> {
        self.add_directory(path)?;

        let group_header = GroupHeader {
            lod_level: group.group.lod_level,
            cluster_count: group.group.cluster_count,
            traversal_metric: group.group.traversal_metric,
        };
        
        let storage_header = GroupStorageHeader {
            group: group_header,
            clusters: group.clusters.clone(),
            cluster_generating_groups: group.cluster_generating_groups.clone(),
            cluster_bboxes: group.cluster_bboxes.clone(),
        };

        let header_bytes = bincode::serialize(&storage_header)?;

        let header_path = format!("{}/group.meta", path);
        self.add_item(&header_path, header_bytes)?;
        self.add_mesh(format!("{}/data", path).as_str(), &group.positions, &group.vertices, &group.indices)?;

        // SDF stored as a sibling descriptor blob + f16 voxel buffer, kept OUT of group.meta
        // so the header layout stays backward-compatible with pre-SDF archives (bincode is
        // not self-describing). Written only when the group actually has SDFs.
        if !group.cluster_sdfs.descs.is_empty() {
            let descs_bytes = bincode::serialize(&group.cluster_sdfs.descs)?;
            // NB: not "sdf.meta" — that name is taken by the `sdf` buffer's own header.
            self.add_item(format!("{}/sdf.descs", path).as_str(), descs_bytes)?;
            self.add_buffer(
                format!("{}/sdf", path).as_str(),
                size_of::<u16>() as vk::DeviceSize,
                group.cluster_sdfs.voxels.len() as u32,
                group.cluster_sdfs.voxel_bytes(),
            )?;
        }

        Ok(())
    }

    pub fn add_mesh_geometry(&mut self, path: &str, geometry: &BnanClusterMeshGeometryHeader, groups: Vec<GroupStorageObject>) -> Result<()> {

        let header_bytes = bincode::serialize(&geometry)?;

        let header_path = format!("{}/mesh.meta", path);
        self.add_item(&header_path, header_bytes)?;
        self.add_directory(format!("{}/groups", path).as_str())?;
        
        groups.iter().enumerate().map(|(idx, group)| {
            self.add_group(format!("{}/groups/group{}", path, idx).as_str(), group)
        }).collect::<Result<Vec<_>>>()?;
        
        Ok(())
    }

    pub fn add_scene(&mut self, path: &str, header: &BpkSceneHeader) -> Result<()> {
        let header_bytes = bincode::serialize(header)?;
        let meta_path = format!("{}/scene.meta", path);
        // Ensure directory exists
        self.add_directory(path)?;
        self.add_item(&meta_path, header_bytes)?;
        Ok(())
    }
}

impl Default for BpkWriter {
    fn default() -> Self {
        Self::new()
    }
}
