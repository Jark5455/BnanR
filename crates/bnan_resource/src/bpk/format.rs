use std::io::{Cursor, Read};

use anyhow::*;
use serde::*;

use crate::clod_shaderio::*;
use bnan_foundation::ecs::world::World;

pub(crate) const BPK_MAGIC: u32 = 0x004B5042; // "BPK\0" in little endian
pub(crate) const BPK_VERSION: u32 = 1;

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct BpkImageHeader {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub format: i32,
    pub data_len: u64,
    pub data_checksum: String,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct BpkBufferHeader {
    pub(crate) instance_size: u64,
    pub(crate) instance_count: u32,
    pub(crate) data_len: u64,
    pub(crate) data_checksum: String,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct BpkMaterial {
    pub diffuse_tex_index: Option<u32>,
    pub normal_tex_index: Option<u32>,
    pub rough_metal_tex_index: Option<u32>,
    /// True if the material is not fully opaque: either the diffuse texture's
    /// alpha channel contains sub-opaque texels, or the material's opacity
    /// property is < 1.0. Used to split opaque/transparent draw passes.
    pub transparent: bool,
    /// Emitted radiance = emissiveFactor × emissive_strength (KHR_materials_emissive_strength).
    /// Emissive surfaces act as area lights through the GI surface cache.
    #[serde(default)]
    pub emissive: [f32; 3],
    /// baseColorFactor (constant albedo). Used when the material has no diffuse texture; defaults to
    /// white so textured materials are unaffected.
    #[serde(default = "default_albedo")]
    pub albedo: [f32; 3],
}

fn default_albedo() -> [f32; 3] { [1.0, 1.0, 1.0] }

#[derive(Serialize, Deserialize)]
pub struct BpkSceneHeader {
    pub world: World,
    pub materials: Vec<BpkMaterial>,

    // internal archive paths to resources
    pub meshes: Vec<String>,
    pub diffuse_textures: Vec<String>,
    pub normal_textures: Vec<String>,
    pub rough_metal_textures: Vec<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct GroupHeader {
    pub(crate) lod_level: u16,
    pub(crate) cluster_count: u16,
    pub(crate) traversal_metric: TraversalMetric
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct GroupStorageHeader {
    pub group: GroupHeader,
    pub clusters: Vec<Cluster>,
    pub cluster_generating_groups: Vec<u32>,
    pub cluster_bboxes: Vec<AABBox>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct BnanClusterMeshGeometryHeader {
    pub bbox: AABBox,
    pub lod_levels: Vec<LodLevel>,
    pub lod_nodes: Vec<Node>,
    pub lod_nodes_bboxes: Vec<AABBox>,
    pub group_count: u32,
}

#[derive(Debug, Clone)]
pub enum BpkNode {
    File { offset: u64, size: u64 },
    Directory { children: Vec<BpkEntry> },
}

#[derive(Debug, Clone)]
pub struct BpkEntry {
    pub name: String,
    pub node: BpkNode,
}

fn insert_node(root: &mut BpkNode, path: &str, new_node: BpkNode) -> Result<()> {
    let parts: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    if parts.is_empty() { return Ok(()); }
    
    let mut current_node = root;
    
    for i in 0..parts.len()-1 {
        let part = parts[i];
        
        if let BpkNode::Directory { children } = current_node {
            match children.binary_search_by(|e| e.name.as_str().cmp(part)) {
                Result::Ok(idx) => {
                     current_node = &mut children[idx].node;
                },
                Err(idx) => {
                    let new_dir = BpkEntry {
                        name: part.to_string(),
                        node: BpkNode::Directory { children: Vec::new() },
                    };
                    children.insert(idx, new_dir);
                    current_node = &mut children[idx].node;
                }
            }
        } else {
            bail!("Path conflict: {} is a file, expected directory", part);
        }
    }
    
    let leaf_name = parts.last().unwrap();
    if let BpkNode::Directory { children } = current_node {
        let entry = BpkEntry {
            name: leaf_name.to_string(),
            node: new_node,
        };
        match children.binary_search_by(|e| e.name.as_str().cmp(leaf_name)) {
            Result::Ok(idx) => {
                // If both are directories, do nothing (preserve existing content)
                // If mismatch or file-over-file, overwrite
                let is_existing_dir = matches!(children[idx].node, BpkNode::Directory { .. });
                let is_new_dir = matches!(entry.node, BpkNode::Directory { .. });

                if is_existing_dir && is_new_dir {
                    // Do nothing, directory already exists
                } else {
                    children[idx] = entry;
                }
            },
            Err(idx) => children.insert(idx, entry),
        }
    } else {
        bail!("Parent is not a directory");
    }

    Ok(())
}

fn read_toc(bytes: &[u8]) -> Result<BpkNode> {
    let mut cursor = Cursor::new(bytes);
    
    let mut magic_buf = [0u8; 4];
    cursor.read_exact(&mut magic_buf)?;
    if u32::from_le_bytes(magic_buf) != BPK_MAGIC {
        bail!("Invalid BPK file magic");
    }

    let mut version_buf = [0u8; 4];
    cursor.read_exact(&mut version_buf)?;
    let version = u32::from_le_bytes(version_buf);
    if version != BPK_VERSION {
         bail!("Unsupported BPK version: {}", version);
    }

    let mut count_buf = [0u8; 8];
    cursor.read_exact(&mut count_buf)?;
    let count = u64::from_le_bytes(count_buf);

    let mut root = BpkNode::Directory { children: Vec::new() };

    for _ in 0..count {
        // Read Path String
        let mut path_len_buf = [0u8; 4];
        cursor.read_exact(&mut path_len_buf)?;
        let path_len = u32::from_le_bytes(path_len_buf) as usize;

        let mut path_buf = vec![0u8; path_len];
        cursor.read_exact(&mut path_buf)?;
        let full_path = String::from_utf8(path_buf).context("Invalid UTF-8 in entry path")?;

        let mut type_buf = [0u8; 1];
        cursor.read_exact(&mut type_buf)?;
        let is_dir = type_buf[0] == 1;

        if is_dir {
            insert_node(&mut root, &full_path, BpkNode::Directory { children: Vec::new() })?;
        } else {
            let mut offset_buf = [0u8; 8];
            cursor.read_exact(&mut offset_buf)?;
            let offset = u64::from_le_bytes(offset_buf);

            let mut size_buf = [0u8; 8];
            cursor.read_exact(&mut size_buf)?;
            let size = u64::from_le_bytes(size_buf);

            let node = BpkNode::File { offset, size };
            
            insert_node(&mut root, &full_path, node)?;
        }
    }
    Ok(root)
}

pub enum TocParse {
    Complete(BpkNode),
    NeedMore(usize),
}

pub fn parse_toc(bytes: &[u8]) -> Result<TocParse> {
    match read_toc(bytes) {
        Result::Ok(root) => Ok(TocParse::Complete(root)),
        Err(e) if e.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind() == std::io::ErrorKind::UnexpectedEof) => {
            Ok(TocParse::NeedMore(bytes.len().max(32 * 1024) * 2))
        }
        Err(e) => Err(e),
    }
}

fn find_node<'a>(root: &'a BpkNode, path: &str) -> Option<&'a BpkNode> {
    let mut current = root;
    for part in path.split('/').filter(|s| !s.is_empty()) {
        let BpkNode::Directory { children } = current else { return None };
        current = &children[children.binary_search_by(|e| e.name.as_str().cmp(part)).ok()?].node;
    }
    Some(current)
}

fn extend_span(node: &BpkNode, span: &mut Option<(u64, u64)>) {
    match node {
        BpkNode::File { offset, size } => {
            let (lo, hi) = span.unwrap_or((*offset, *offset));
            *span = Some((lo.min(*offset), hi.max(offset + size)));
        }
        BpkNode::Directory { children } => children.iter().for_each(|c| extend_span(&c.node, span)),
    }
}

pub struct BpkToc {
    root: BpkNode,
}

impl BpkToc {
    pub fn new(root: BpkNode) -> Self {
        Self { root }
    }

    pub fn get_node(&self, path: &str) -> Option<&BpkNode> {
        find_node(&self.root, path)
    }

    pub fn contains(&self, path: &str) -> bool {
        self.get_node(path).is_some()
    }

    pub fn scene_roots(&self) -> Vec<&str> {
        let BpkNode::Directory { children } = &self.root else { return Vec::new() };
        children.iter()
            .filter(|e| self.contains(&format!("{}/scene.meta", e.name)))
            .map(|e| e.name.as_str())
            .collect()
    }

    pub fn span<S: AsRef<str>>(&self, paths: &[S]) -> Option<(u64, u64)> {
        let mut span = None;
        for node in paths.iter().filter_map(|p| self.get_node(p.as_ref())) {
            extend_span(node, &mut span);
        }
        span.map(|(lo, hi)| (lo, hi - lo))
    }

    pub fn root(&self) -> &BpkNode {
        &self.root
    }

    pub fn entries(&self) -> Vec<(String, Option<u64>)> {
        let mut out = Vec::new();
        walk(&self.root, String::new(), &mut out);
        out
    }
}

fn walk(node: &BpkNode, parent: String, out: &mut Vec<(String, Option<u64>)>) {
    let BpkNode::Directory { children } = node else { return };
    for child in children {
        let path = if parent.is_empty() { child.name.clone() } else { format!("{parent}/{}", child.name) };
        match &child.node {
            BpkNode::File { size, .. } => out.push((path, Some(*size))),
            BpkNode::Directory { .. } => {
                out.push((path.clone(), None));
                walk(&child.node, path, out);
            }
        }
    }
}
