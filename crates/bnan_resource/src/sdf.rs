//! Per-cluster signed distance field (SDF) storage.
//!
//! SDFs are baked per cluster by the asset importer (`bnan_pkg/src/sdf.rs`) and travel
//! with their owning group as part of streamed cluster data. Voxels are roughly constant
//! sized in *world* space, so a single cluster may carry several volumes baked at different
//! instance scales; each LOD's clusters get their own bake as well. Each [`ClusterSdfDesc`]
//! therefore identifies its cluster and the world scale it was baked for, and a runtime
//! consumer picks the bucket nearest to the instance's actual scale.
//!
//! This module only defines the data layout and the CPU-side packed form. GPU buffer
//! allocation / streaming residency and the AO/GI passes that consume these fields are
//! intentionally deferred to a later phase; [`GroupSdfStorage`] is already the packed
//! `(descriptor array, voxel pool)` representation a streamer would upload verbatim.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use serde::{Deserialize, Serialize};

/// Distance values outside the SDF volume are approximated by a fitted sphere
/// `|p - sphere_center| - sphere_radius`. The volume is sized so this approximation has
/// < 5% error outside the box (clamped up to the cluster bbox).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct ClusterSdfDesc {
    /// Local-space min corner of the volume (voxel sample [0,0,0] sits here).
    pub origin: [f32; 3],
    /// Local-space distance between adjacent voxel samples.
    pub voxel_size: f32,

    /// Fitted far-field sphere center (local space).
    pub sphere_center: [f32; 3],
    /// Fitted far-field sphere radius (`r_eff`).
    pub sphere_radius: f32,

    /// Grid sample counts along x/y/z.
    pub dims: [u32; 3],
    /// Offset of this volume's first voxel into the owning [`GroupSdfStorage::voxels`] pool,
    /// in u16 (f16) units.
    pub voxel_offset: u32,

    /// World scale this volume was baked for (bucket representative).
    pub scale: f32,
    /// Index of the owning cluster within its group.
    pub cluster_index: u32,
    pub _pad: [u32; 2],
}

impl ClusterSdfDesc {
    /// Total number of voxel samples in this volume.
    pub fn voxel_count(&self) -> usize {
        self.dims[0] as usize * self.dims[1] as usize * self.dims[2] as usize
    }
}

/// A single baked volume: its descriptor plus its f16 voxel samples (stored as raw bits).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ClusterSdfVolume {
    pub desc: ClusterSdfDesc,
    /// Signed distances in local units, encoded as f16 bits, x-fastest then y then z.
    pub voxels: Vec<u16>,
}

/// All SDF volumes belonging to a single group, packed into one shared voxel pool.
///
/// `descs` is flattened across the group's clusters and scale buckets; each entry's
/// `voxel_offset`/`dims` slices into `voxels`. This is the unit serialized with the group.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GroupSdfStorage {
    pub descs: Vec<ClusterSdfDesc>,
    pub voxels: Vec<u16>,
    /// Bake-time voxel-block dedup index: content hash -> existing (offset, len, dims) blocks.
    /// Identical bricks (e.g. every in-plane-translated tile of a flat wall has the same
    /// distance-to-plane grid) share one voxel block; only `voxel_offset` differs per desc, which
    /// the splat already indexes by. Skipped in serialization — only `descs`/`voxels` persist.
    #[serde(skip)]
    dedup: HashMap<u64, Vec<(u32, u32, [u32; 3])>>,
}

impl GroupSdfStorage {
    pub fn empty() -> Self {
        Self { descs: Vec::new(), voxels: Vec::new(), dedup: HashMap::new() }
    }

    /// Reconstruct from an already-pooled (descs, voxels) pair loaded from disk. The dedup index
    /// is only used during baking (`push`), so it stays empty here.
    pub fn from_parts(descs: Vec<ClusterSdfDesc>, voxels: Vec<u16>) -> Self {
        Self { descs, voxels, dedup: HashMap::new() }
    }

    pub fn is_empty(&self) -> bool {
        self.descs.is_empty()
    }

    /// Append a baked volume, rebasing its `voxel_offset` onto the shared pool. Deduplicates:
    /// if an identical voxel block (same bytes AND same dims) is already pooled, the new desc
    /// reuses that offset instead of appending a copy. A flat wall bricks into thousands of
    /// identical tiles — dedup collapses the voxel pool from ~GBs to the handful of distinct
    /// bricks, both in the bpk and once decoded in RAM/VRAM.
    pub fn push(&mut self, mut volume: ClusterSdfVolume) {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        volume.voxels.hash(&mut hasher);
        volume.desc.dims.hash(&mut hasher);
        let h = hasher.finish();

        if let Some(cands) = self.dedup.get(&h) {
            for &(off, len, dims) in cands {
                if dims == volume.desc.dims
                    && len as usize == volume.voxels.len()
                    && self.voxels[off as usize..off as usize + len as usize] == volume.voxels[..]
                {
                    volume.desc.voxel_offset = off;
                    self.descs.push(volume.desc);
                    return;
                }
            }
        }

        let off = self.voxels.len() as u32;
        let len = volume.voxels.len() as u32;
        volume.desc.voxel_offset = off;
        self.voxels.extend_from_slice(&volume.voxels);
        self.descs.push(volume.desc);
        self.dedup.entry(h).or_default().push((off, len, volume.desc.dims));
    }

    /// Voxel pool as a raw byte slice (little-endian f16 bits) for buffer upload/storage.
    pub fn voxel_bytes(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                self.voxels.as_ptr() as *const u8,
                self.voxels.len() * std::mem::size_of::<u16>(),
            )
        }
    }

    /// Serialize into the GPU-resident blob layout the SDF shaders dereference via BDA:
    ///
    /// ```text
    /// [u32 desc_count][u32 voxel_count][ClusterSdfDesc * desc_count][u16 * voxel_count]
    /// ```
    ///
    /// All members are 4-byte (descs) / 2-byte (voxels) aligned for scalar block layout.
    /// `ClusterSdfDesc` is `#[repr(C)]` with 16 `u32`-sized members (64 bytes), so it maps
    /// directly onto the GLSL struct. The voxel pool begins at `8 + 64*desc_count` (even).
    pub fn to_gpu_blob(&self) -> Vec<u8> {
        let desc_bytes = std::mem::size_of::<ClusterSdfDesc>();
        let mut out = Vec::with_capacity(8 + self.descs.len() * desc_bytes + self.voxels.len() * 2);
        out.extend_from_slice(&(self.descs.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.voxels.len() as u32).to_le_bytes());
        out.extend_from_slice(unsafe {
            std::slice::from_raw_parts(self.descs.as_ptr() as *const u8, self.descs.len() * desc_bytes)
        });
        out.extend_from_slice(self.voxel_bytes());
        out
    }
}

// ---------------------------------------------------------------------------
// f16 <-> f32 helpers (IEEE 754 half precision), stored as raw u16 bits.
// Kept hand-rolled to avoid pulling in the `half` crate.
// ---------------------------------------------------------------------------

/// Convert an `f32` to IEEE 754 half-precision bits, with round-to-nearest-even and
/// saturation to +/-inf on overflow. Subnormals and NaN are handled.
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf / NaN
        let nan = if mant != 0 { 0x0200 } else { 0 };
        return sign | 0x7c00 | nan;
    }

    // Unbias f32 (127) and rebias to f16 (15).
    let he = exp - 127 + 15;

    if he >= 0x1f {
        // Overflow -> inf
        return sign | 0x7c00;
    }

    if he <= 0 {
        // Subnormal or underflow to zero.
        if he < -10 {
            return sign;
        }
        // Add implicit leading 1, then shift into subnormal range with rounding.
        let mant_full = mant | 0x0080_0000;
        let shift = (14 - he) as u32;
        let half_mant = mant_full >> shift;
        // Round to nearest even.
        let round_bit = 1u32 << (shift - 1);
        let mut rounded = half_mant;
        if (mant_full & (round_bit - 1)) != 0 || (half_mant & 1) != 0 {
            if (mant_full & round_bit) != 0 {
                rounded += 1;
            }
        }
        return sign | rounded as u16;
    }

    // Normal number: take top 10 mantissa bits with round-to-nearest-even.
    let half_mant = (mant >> 13) as u16;
    let remainder = mant & 0x1fff;
    let mut out = sign | ((he as u16) << 10) | half_mant;
    if remainder > 0x1000 || (remainder == 0x1000 && (half_mant & 1) != 0) {
        out += 1; // mantissa carry naturally propagates into the exponent
    }
    out
}

/// Convert IEEE 754 half-precision bits to `f32`.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;

    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal: normalize.
            let mut e = -1i32;
            let mut m = mant;
            loop {
                e += 1;
                m <<= 1;
                if (m & 0x0400) != 0 {
                    break;
                }
            }
            let f32_exp = (127 - 15 - e) as u32;
            sign | (f32_exp << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 0x1f {
        // Inf / NaN
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        let f32_exp = exp + (127 - 15);
        sign | (f32_exp << 23) | (mant << 13)
    };

    f32::from_bits(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip() {
        for &v in &[0.0f32, 1.0, -1.0, 0.5, -0.25, 3.5, 100.0, -2048.0, 0.001] {
            let back = f16_bits_to_f32(f32_to_f16_bits(v));
            assert!((back - v).abs() <= v.abs() * 1e-2 + 1e-3, "v={v} back={back}");
        }
    }

    #[test]
    fn f16_special() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)).is_infinite());
    }

    #[test]
    fn group_push_rebases_offset() {
        let mut g = GroupSdfStorage::empty();
        g.push(ClusterSdfVolume { desc: ClusterSdfDesc::default(), voxels: vec![1, 2, 3] });
        g.push(ClusterSdfVolume { desc: ClusterSdfDesc::default(), voxels: vec![4, 5] });
        assert_eq!(g.descs[0].voxel_offset, 0);
        assert_eq!(g.descs[1].voxel_offset, 3);
        assert_eq!(g.voxels, vec![1, 2, 3, 4, 5]);
    }
}
