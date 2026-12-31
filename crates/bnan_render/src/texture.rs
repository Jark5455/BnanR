
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::*;
use bnan_foundation::executor::{Executor, Priority};

use bnan_platform::gpuapi::api::*;
use bnan_platform::gpuapi::Device;
use crate::frame_graph::{ImageStreamId, PassContext, StreamImage};
use crate::streaming::{BnanStagingArena, BnanStagingRing, BnanStreamRelease, Streamable};
use bnan_resource::bpk::BpkSpan;
use bnan_resource::io::BpkReader;

pub type BnanTextureKey = (u32, u32);

const TEXTURE_USAGE: ImageUsage = ImageUsage::SAMPLED.union(ImageUsage::TRANSFER_DST);

pub struct BnanTextureMip {
    pub path: String,
    pub extent: (u32, u32),
    pub byte_len: usize,
}

pub struct BnanTextureSource {
    pub reader: Arc<BpkReader>,
    pub mips: Vec<BnanTextureMip>,
    pub format: Format,
}

/// `.bpk` image headers store a `VkFormat` value; `None` for formats the api lacks.
pub fn bpk_image_format(raw: i32) -> Option<Format> {
    Some(match raw {
        9 => Format::R8Unorm,
        37 => Format::R8G8B8A8Unorm,
        43 => Format::R8G8B8A8Srgb,
        44 => Format::B8G8R8A8Unorm,
        50 => Format::B8G8R8A8Srgb,
        76 => Format::R16Sfloat,
        83 => Format::R16G16Sfloat,
        97 => Format::R16G16B16A16Sfloat,
        98 => Format::R32Uint,
        100 => Format::R32Sfloat,
        101 => Format::R32G32Uint,
        103 => Format::R32G32Sfloat,
        104 => Format::R32G32B32Uint,
        106 => Format::R32G32B32Sfloat,
        107 => Format::R32G32B32A32Uint,
        109 => Format::R32G32B32A32Sfloat,
        141 => Format::Bc5Unorm,
        145 => Format::Bc7Unorm,
        146 => Format::Bc7Srgb,
        _ => return None,
    })
}

impl BnanTextureSource {
    pub fn max_mip(&self) -> u32 {
        (self.mips.len().saturating_sub(1)) as u32
    }

    fn mip_files(&self, mips: std::ops::RangeInclusive<u32>) -> Vec<String> {
        mips.flat_map(|m| {
            let path = &self.mips[m as usize].path;
            [path.clone(), format!("{path}.meta")]
        }).collect()
    }
}

/// A tier decompressed into ring staging. Destroys the staging if dropped unused (abandoned job).
struct DecompressedTier {
    gpu: Arc<Device>,
    staging: Option<BufferHandle>,
    regions: Vec<(u32, u32, u64)>,
}

impl Drop for DecompressedTier {
    fn drop(&mut self) {
        if let Some(staging) = self.staging.take() {
            self.gpu.destroy_buffer(staging);
        }
    }
}

struct DecompressJob {
    target: u32,
    result: Arc<Mutex<Option<Result<DecompressedTier>>>>,
}

pub struct BnanTextureTier {
    pub min_mip: u32,
    pub image: ImageHandle,
    pub mip_count: u32,
}

pub struct BnanTexturePending {
    image: ImageHandle,
    src_buffer: BufferHandle,
    regions: Vec<BufferImageCopy>,
}

struct PendingRebind {
    ready_frame: u64,
    category: u32,
    slot: u32,
    image: ImageHandle,
}

pub struct BnanTextureStream {
    gpu: Arc<Device>,
    pool: MemoryPoolHandle,
    sources: Vec<Vec<BnanTextureSource>>,
    targets: Vec<Vec<u32>>,

    /// One heap slot per seeded `(category, slot)`; shaders index the heap with it.
    descriptors: Vec<Vec<Option<ResourceIndex>>>,
    rebind_delay: u64,
    pending_rebinds: Vec<PendingRebind>,

    jobs: HashMap<BnanTextureKey, DecompressJob>,
    executor: Arc<Executor>,
    /// Staging for decompress jobs is taken from here on the calling thread; workers only fill it.
    staging_ring: Arc<BnanStagingRing>,
}

impl BnanTextureStream {
    pub fn new(
        gpu: Arc<Device>,
        staging_ring: Arc<BnanStagingRing>,
        sources: Vec<Vec<BnanTextureSource>>,
        rebind_delay: u64,
        executor: Arc<Executor>,
    ) -> Result<Self> {
        // Block sizes vary on demand, so a tier larger than any fixed block (an 85 MB 4K chain) fits.
        let pool = gpu.create_memory_pool(&MemoryPoolDesc {
            kind: MemoryPoolKind::Images { format: Format::R8G8B8A8Unorm, usage: TEXTURE_USAGE },
            ring_capacity: None,
            name: "texture-tiers",
        })?;
        let targets: Vec<Vec<u32>> = sources
            .iter()
            .map(|cat| cat.iter().map(|s| s.max_mip()).collect())
            .collect();
        let descriptors = sources.iter().map(|cat| vec![None; cat.len()]).collect();
        Ok(Self {
            gpu,
            pool,
            sources,
            targets,
            descriptors,
            rebind_delay,
            pending_rebinds: Vec::new(),
            jobs: HashMap::new(),
            executor,
            staging_ring,
        })
    }

    fn clamped_target(&self, key: BnanTextureKey) -> u32 {
        let max_mip = self.sources[key.0 as usize][key.1 as usize].max_mip();
        self.targets[key.0 as usize][key.1 as usize].min(max_mip)
    }

    fn fill_tier(tier: &mut DecompressedTier, span: &BpkSpan, plan: &[(String, u32, u32, usize)]) -> Result<()> {
        let staging = tier.staging.ok_or_else(|| anyhow!("texture tier has no staging"))?;
        let total: usize = plan.iter().map(|p| p.3).sum();
        let dst = unsafe { std::slice::from_raw_parts_mut(tier.gpu.mapped_ptr(staging, 0, total as u64)?, total) };
        let mut cur = 0usize;
        for (path, w, h, len) in plan {
            span.load_image_into(path, &mut dst[cur..cur + *len])?;
            tier.regions.push((*w, *h, cur as u64));
            cur += *len;
        }
        tier.gpu.flush_buffer(staging, 0, total as u64)
    }

    pub async fn decode_coarsest(executor: &Executor, sources: &[Vec<BnanTextureSource>]) -> Result<HashMap<BnanTextureKey, Vec<u8>>> {
        let mut loads = Vec::new();
        for (c, cat) in sources.iter().enumerate() {
            for (s, src) in cat.iter().enumerate() {
                let target = src.max_mip();
                let mip = &src.mips[target as usize];
                if mip.byte_len == 0 {
                    continue;
                }
                let (path, len) = (mip.path.clone(), mip.byte_len);
                let span = src.reader.span(&src.mip_files(target..=target))?;
                let decoded = executor.cpu(move || {
                    let mut bytes = vec![0u8; len];
                    span.load_image_into(&path, &mut bytes)?;
                    Ok(bytes)
                });
                loads.push(async move { Ok(((c as u32, s as u32), decoded.await?)) });
            }
        }
        futures_util::future::join_all(loads).await.into_iter().collect()
    }

    /// Build the `(path, w, h, byte_len)` decompress plan for `key`'s tier.
    fn tier_plan(&self, key: BnanTextureKey, target: u32) -> Vec<(String, u32, u32, usize)> {
        let src = &self.sources[key.0 as usize][key.1 as usize];
        (target..=src.max_mip())
            .map(|m| {
                let mip = &src.mips[m as usize];
                (mip.path.clone(), mip.extent.0, mip.extent.1, mip.byte_len)
            })
            .collect()
    }

    /// Take the finished async tier for `key` iff a job exists for this exact
    /// `target` and the worker has written its result. `Err` results fall through
    /// to `None`.
    fn take_ready_tier(&mut self, key: BnanTextureKey, target: u32) -> Option<DecompressedTier> {
        let ready = matches!(self.jobs.get(&key), Some(j) if j.target == target)
            && self.jobs[&key].result.lock().unwrap().is_some();
        if !ready {
            return None;
        }
        let job = self.jobs.remove(&key).unwrap();
        match job.result.lock().unwrap().take() {
            Some(std::result::Result::Ok(tier)) => Some(tier),
            _ => None,
        }
    }

    fn create_tier_image(&self, format: Format, (w, h): (u32, u32), mip_count: u32) -> Result<ImageHandle> {
        self.gpu.create_image(&ImageDesc {
            dimension: ImageDimension::D2,
            extent: Extent3D::new_2d(w, h),
            format,
            mip_levels: mip_count,
            array_layers: 1,
            samples: SampleCount::X1,
            usage: TEXTURE_USAGE,
            sharing: Sharing::Concurrent, pool: Some(self.pool),
            name: "texture-tier",
        })
    }

    fn destroy_tier(&self, tier: BnanTextureTier) {
        self.gpu.destroy_image(tier.image);
    }

    /// Stage the coarsest mip of every slot and give it a heap slot. Returns the residencies to
    /// `seed_resident` into the owning pool, plus the copies a first-frame pass MUST record with
    /// `BnanTextureSeed::record` before anything samples them. Never streamed below this tier.
    pub fn build_initial(&mut self, coarsest: HashMap<BnanTextureKey, Vec<u8>>) -> Result<(Vec<(BnanTextureKey, BnanTextureTier)>, Option<BnanTextureSeed>)> {
        // Stage all coarsest mips contiguously.
        let mut total = 0u64;
        let mut plan: Vec<(u32, u32, u32, u64)> = Vec::new(); // (cat, slot, target, offset)
        for (c, cat) in self.sources.iter().enumerate() {
            for (s, src) in cat.iter().enumerate() {
                let target = src.max_mip();
                let bytes = src.mips[target as usize].byte_len as u64;
                if bytes == 0 { continue; }
                plan.push((c as u32, s as u32, target, total));
                total += bytes;
            }
        }
        let mut out: Vec<(BnanTextureKey, BnanTextureTier)> = Vec::new();
        if total == 0 { return Ok((out, None)); }

        // Cached staging: zstd decompresses straight into it (reads back from the
        // buffer for LZ matches, so it must NOT be write-combined).
        let staging = self.gpu.create_buffer(&BufferDesc {
            size: total, usage: BufferUsage::TRANSFER_SRC, memory: MemoryLocation::GpuToCpu, sharing: Sharing::Exclusive, pool: None, name: "texture-initial-staging",
        })?;
        let mut copies = Vec::with_capacity(plan.len());
        let result = self.stage_initial(&plan, &coarsest, staging, total, &mut out, &mut copies);
        if let Err(e) = result {
            self.gpu.destroy_buffer(staging);
            for (_, tier) in out {
                self.destroy_tier(tier);
            }
            return Err(e);
        }
        Ok((out, Some(BnanTextureSeed { gpu: self.gpu.clone(), staging, copies })))
    }

    fn stage_initial(&mut self, plan: &[(u32, u32, u32, u64)], coarsest: &HashMap<BnanTextureKey, Vec<u8>>, staging: BufferHandle, total: u64, out: &mut Vec<(BnanTextureKey, BnanTextureTier)>, copies: &mut Vec<(ImageHandle, BufferImageCopy)>) -> Result<()> {
        let mapped = unsafe { std::slice::from_raw_parts_mut(self.gpu.mapped_ptr(staging, 0, total)?, total as usize) };
        for &(c, s, target, offset) in plan {
            let src = &self.sources[c as usize][s as usize];
            let mip_count = src.max_mip() - target + 1; // = 1 at coarsest
            let len = src.mips[target as usize].byte_len;
            let bytes = coarsest.get(&(c, s)).ok_or_else(|| anyhow!("coarsest mip of {:?} was not decoded", (c, s)))?;
            mapped[offset as usize..offset as usize + len].copy_from_slice(&bytes[..len]);
            let extent = src.mips[target as usize].extent;
            let image = self.create_tier_image(src.format, extent, mip_count)?;
            out.push(((c, s), BnanTextureTier { min_mip: target, image, mip_count }));
            copies.push((image, mip_copy(offset, extent, 0)));
            self.descriptors[c as usize][s as usize] = Some(self.gpu.create_descriptor(&sampled(image))?);
        }
        self.gpu.flush_buffer(staging, 0, total)
    }

    /// Heap slot of a seeded texture, `None` if it has no data.
    pub fn heap_index(&self, key: BnanTextureKey) -> Option<ResourceIndex> {
        self.descriptors[key.0 as usize][key.1 as usize]
    }

    /// Set the desired `min_mip` (tier) for a slot. The caller then `request`s the
    /// key on its pool when this differs from the resident tier's `min_mip`.
    pub fn set_target(&mut self, key: BnanTextureKey, min_mip: u32) {
        let (c, s) = (key.0 as usize, key.1 as usize);
        if let Some(row) = self.targets.get_mut(c) {
            if let Some(t) = row.get_mut(s) {
                *t = min_mip;
            }
        }
    }

    pub fn target(&self, key: BnanTextureKey) -> u32 {
        self.targets[key.0 as usize][key.1 as usize]
    }

    /// Coarsest mip index of a slot's source (its always-resident base tier).
    pub fn source_max_mip(&self, key: BnanTextureKey) -> u32 {
        self.sources[key.0 as usize][key.1 as usize].max_mip()
    }

    /// Point each slot whose rebind `ready_frame` has passed at its new tier. Call once per frame
    /// with the current monotonic frame counter.
    pub fn flush_rebinds(&mut self, current_frame: u64) {
        let (ready, pending): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pending_rebinds)
            .into_iter()
            .partition(|r| r.ready_frame <= current_frame);
        self.pending_rebinds = pending;
        for r in ready {
            if let Some(index) = self.descriptors[r.category as usize][r.slot as usize] {
                if let Err(e) = self.gpu.update_descriptor(index, &sampled(r.image)) {
                    eprintln!("[stream] texture rebind failed: {e}");
                }
            }
        }
    }
}

impl Drop for BnanTextureStream {
    fn drop(&mut self) {
        // Abandoned jobs destroy their staging through `DecompressedTier::drop`.
        self.jobs.clear();
        for index in self.descriptors.iter().flatten().flatten() {
            self.gpu.destroy_descriptor(*index);
        }
        self.gpu.destroy_memory_pool(self.pool);
    }
}

fn sampled(image: ImageHandle) -> ResourceDescriptor {
    ResourceDescriptor::SampledImage { view: ImageViewDesc::whole(image), layout: ImageLayout::ShaderReadOnly }
}

pub struct BnanTextureSeed {
    gpu: Arc<Device>,
    staging: BufferHandle,
    copies: Vec<(ImageHandle, BufferImageCopy)>,
}

impl BnanTextureSeed {
    pub fn images(&self) -> Vec<StreamImage> {
        self.copies.iter().map(|&(image, _)| StreamImage { image, range: SubresourceRange { base_mip: 0, mip_count: 1, base_layer: 0, layer_count: 1 } }).collect()
    }

    pub fn record(self, cx: &mut PassContext, stream: ImageStreamId) -> Result<()> {
        for (image, copy) in &self.copies {
            cx.copy_buffer_to_image(stream, self.staging, *image, std::slice::from_ref(copy))?;
        }
        Ok(())
    }
}

impl Drop for BnanTextureSeed {
    fn drop(&mut self) {
        self.gpu.destroy_buffer(self.staging);
    }
}

fn mip_copy(buffer_offset: u64, (w, h): (u32, u32), mip: u32) -> BufferImageCopy {
    BufferImageCopy {
        buffer_offset,
        row_length: 0,
        image_height: 0,
        mip,
        base_layer: 0,
        layer_count: 1,
        image_offset: Offset3D { x: 0, y: 0, z: 0 },
        image_extent: Extent3D::new_2d(w, h),
    }
}

impl Streamable for BnanTextureStream {
    type Key = BnanTextureKey;
    type Residency = BnanTextureTier;
    type Retired = BnanTextureTier;
    type Pending = BnanTexturePending;
    type Target = ImageStreamId;

    fn estimate_bytes(&self, key: &Self::Key) -> u64 {
        let src = &self.sources[key.0 as usize][key.1 as usize];
        let target = self.targets[key.0 as usize][key.1 as usize].min(src.max_mip());
        (target..=src.max_mip()).map(|m| src.mips[m as usize].byte_len as u64).sum()
    }

    /// Kick a background decompress of the slot's current desired tier. Re-kicks
    /// (abandoning the old job) if the target moved since the last call.
    fn begin_async(&mut self, key: &Self::Key) {
        let target = self.clamped_target(*key);
        if matches!(self.jobs.get(key), Some(j) if j.target == target && !matches!(*j.result.lock().unwrap(), Some(Err(_)))) {
            return; // already decompressing / decompressed for this exact tier (failed jobs restart)
        }
        let plan = self.tier_plan(*key, target);
        let total: usize = plan.iter().map(|p| p.3).sum();
        // Staging comes from the ring here, on the calling thread. A full ring starts no job; the
        // streaming pool calls this again for keys that are not ready.
        let Result::Ok(staging) = self.staging_ring.alloc(total as u64) else { return };
        let src = &self.sources[key.0 as usize][key.1 as usize];
        let (reader, files) = (src.reader.clone(), src.mip_files(target..=src.max_mip()));
        let tier = DecompressedTier { gpu: self.gpu.clone(), staging: Some(staging), regions: Vec::with_capacity(plan.len()) };
        let result: Arc<Mutex<Option<Result<DecompressedTier>>>> = Arc::new(Mutex::new(None));
        let result_w = result.clone();
        self.executor.run(Priority::Background, move || {
            let out = reader.span(&files).and_then(|span| {
                let mut tier = tier;
                Self::fill_tier(&mut tier, &span, &plan).map(|_| tier)
            });
            *result_w.lock().unwrap() = Some(out);
        });
        self.jobs.insert(*key, DecompressJob { target, result });
    }

    /// Ready once the worker for the slot's CURRENT tier has decompressed it successfully, so
    /// `prepare` never has to allocate staging (and can never fail after taking the old tier). A
    /// failed job is dropped so the next `begin_async` retries it.
    fn is_ready(&self, key: &Self::Key) -> bool {
        let target = self.clamped_target(*key);
        matches!(self.jobs.get(key), Some(j) if j.target == target)
            && matches!(*self.jobs[key].result.lock().unwrap(), Some(Result::Ok(_)))
    }

    fn prepare(
        &mut self,
        key: &Self::Key,
        old: Option<Self::Residency>,
        submit_frame: u64,
        staging: &mut BnanStagingArena,
    ) -> Result<(Self::Residency, Option<Self::Retired>, Self::Pending)> {
        let target = self.clamped_target(*key);

        // `is_ready` guaranteed a finished decompress of exactly this tier.
        let mut tier = self.take_ready_tier(*key, target)
            .ok_or_else(|| anyhow!("texture {key:?} prepared without a decompressed tier"))?;
        let src_buffer = staging.adopt(tier.staging.take().unwrap()).buffer;

        let mip_count = tier.regions.len() as u32;
        let base = (tier.regions[0].0, tier.regions[0].1);
        let format = self.sources[key.0 as usize][key.1 as usize].format;
        let image = self.create_tier_image(format, base, mip_count)?;

        let regions = tier.regions.iter().enumerate()
            .map(|(i, &(w, h, offset))| mip_copy(offset, (w, h), i as u32))
            .collect();
        let pending = BnanTexturePending { image, src_buffer, regions };

        // Defer the bindless rebind until the upload (+ its acquire) is complete.
        self.pending_rebinds.push(PendingRebind {
            ready_frame: submit_frame + self.rebind_delay,
            category: key.0,
            slot: key.1,
            image,
        });

        Ok((BnanTextureTier { min_mip: target, image, mip_count }, old, pending))
    }

    fn record(&self, p: &Self::Pending, cx: &mut PassContext, target: ImageStreamId) -> Result<()> {
        cx.copy_buffer_to_image(target, p.src_buffer, p.image, &p.regions)
    }

    fn free_retired(&mut self, retired: Self::Retired) {
        self.destroy_tier(retired);
    }

    fn free_resident(&mut self, residency: Self::Residency) {
        self.destroy_tier(residency);
    }

    fn retire_delay(&self) -> u64 {
        self.rebind_delay
    }

    fn release(&self, residency: &Self::Residency) -> Option<BnanStreamRelease> {
        Some(BnanStreamRelease {
            image: residency.image,
            range: SubresourceRange { base_mip: 0, mip_count: residency.mip_count, base_layer: 0, layer_count: 1 },
        })
    }

    fn evict(&mut self, _key: &Self::Key, _residency: Self::Residency) -> (Self::Retired, Self::Pending) {
        // Texture tiers keep a seeded base mip and are not LRU-evicted (the pool is set
        // non-evictable), so this is never reached. Implementing tier downgrade would require
        // re-binding the descriptor to the base tier.
        unreachable!("texture stream pool is configured non-evictable");
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::*;

    #[test]
    fn bpk_formats_match_vulkan_ids() {
        let pairs = [
            (vk::Format::R8_UNORM, Format::R8Unorm),
            (vk::Format::R8G8B8A8_UNORM, Format::R8G8B8A8Unorm),
            (vk::Format::R8G8B8A8_SRGB, Format::R8G8B8A8Srgb),
            (vk::Format::B8G8R8A8_UNORM, Format::B8G8R8A8Unorm),
            (vk::Format::B8G8R8A8_SRGB, Format::B8G8R8A8Srgb),
            (vk::Format::R16_SFLOAT, Format::R16Sfloat),
            (vk::Format::R16G16_SFLOAT, Format::R16G16Sfloat),
            (vk::Format::R16G16B16A16_SFLOAT, Format::R16G16B16A16Sfloat),
            (vk::Format::R32_UINT, Format::R32Uint),
            (vk::Format::R32_SFLOAT, Format::R32Sfloat),
            (vk::Format::R32G32_UINT, Format::R32G32Uint),
            (vk::Format::R32G32_SFLOAT, Format::R32G32Sfloat),
            (vk::Format::R32G32B32_UINT, Format::R32G32B32Uint),
            (vk::Format::R32G32B32_SFLOAT, Format::R32G32B32Sfloat),
            (vk::Format::R32G32B32A32_UINT, Format::R32G32B32A32Uint),
            (vk::Format::R32G32B32A32_SFLOAT, Format::R32G32B32A32Sfloat),
        ];
        for (vk_format, format) in pairs {
            assert_eq!(bpk_image_format(vk_format.as_raw()), Some(format), "{vk_format:?}");
        }
    }
}
