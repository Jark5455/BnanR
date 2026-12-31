use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::{Arc, Mutex};

use anyhow::*;

use bnan_platform::gpuapi::api::*;
use bnan_platform::gpuapi::Device;
use bnan_platform::gpuapi::FRAMES_IN_FLIGHT;
use crate::frame_graph::{PassContext, StreamImage};

const STREAMED_BUFFER_USAGE: BufferUsage = BufferUsage::STORAGE.union(BufferUsage::DEVICE_ADDRESS).union(BufferUsage::TRANSFER_DST);

/// Device-local memory pool that streamed buffers are allocated from.
pub struct BnanStreamingArena {
    gpu: Arc<Device>,
    pool: MemoryPoolHandle,
}

impl BnanStreamingArena {
    pub fn new(gpu: Arc<Device>) -> Result<Self> {
        let pool = gpu.create_memory_pool(&MemoryPoolDesc {
            kind: MemoryPoolKind::Buffers { usage: STREAMED_BUFFER_USAGE, memory: MemoryLocation::GpuOnly },
            ring_capacity: None,
            name: "streaming-arena",
        })?;
        Ok(Self { gpu, pool })
    }

    pub fn alloc(&self, size: u64, name: &str) -> Result<BufferHandle> {
        self.gpu.create_buffer(&BufferDesc { size, usage: STREAMED_BUFFER_USAGE, memory: MemoryLocation::GpuOnly, sharing: Sharing::Concurrent, pool: Some(self.pool), name })
    }
}

impl Drop for BnanStreamingArena {
    fn drop(&mut self) {
        self.gpu.destroy_memory_pool(self.pool);
    }
}

/// The staging ring is full; the caller should retry next frame once older uploads retire.
#[derive(Debug)]
pub struct StagingFull;

impl std::fmt::Display for StagingFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("staging ring full")
    }
}

impl std::error::Error for StagingFull {}

/// All streaming uploads stage through one preallocated block of host-cached memory, allocated as a
/// ring: staging is freed in roughly allocation order (when its frame slot comes round again), so the
/// space recycles and streaming never allocates device memory. Cached because decompressors (zstd)
/// read back their own output while writing.
pub struct BnanStagingRing {
    gpu: Arc<Device>,
    pool: MemoryPoolHandle,
    capacity: u64,
}

impl BnanStagingRing {
    pub fn new(gpu: Arc<Device>, capacity: u64) -> Result<Self> {
        let pool = gpu.create_memory_pool(&MemoryPoolDesc {
            kind: MemoryPoolKind::Buffers { usage: BufferUsage::TRANSFER_SRC, memory: MemoryLocation::GpuToCpu },
            ring_capacity: Some(capacity),
            name: "staging-ring",
        })?;
        Ok(Self { gpu, pool, capacity })
    }

    pub fn gpu(&self) -> &Arc<Device> { &self.gpu }

    pub fn capacity(&self) -> u64 { self.capacity }

    /// A mapped staging buffer of `size` bytes, or `StagingFull` while the ring has no room.
    pub fn alloc(&self, size: u64) -> Result<BufferHandle> {
        if size > self.capacity {
            bail!("staging request of {size} bytes exceeds the {} byte ring", self.capacity);
        }
        self.gpu.create_buffer(&BufferDesc { size, usage: BufferUsage::TRANSFER_SRC, memory: MemoryLocation::GpuToCpu, sharing: Sharing::Exclusive, pool: Some(self.pool), name: "staging" })
            .map_err(|_| anyhow::Error::new(StagingFull))
    }
}

impl Drop for BnanStagingRing {
    fn drop(&mut self) {
        self.gpu.destroy_memory_pool(self.pool);
    }
}

/// One frame slot's staging buffers; destroyed when the slot is next prepared.
pub struct BnanStagingArena {
    ring: Arc<BnanStagingRing>,
    buffers: Vec<BufferHandle>,
}

pub struct BnanStagedSrc {
    pub buffer: BufferHandle,
    pub offset: u64,
}

impl BnanStagingArena {
    fn new(ring: Arc<BnanStagingRing>) -> Self {
        Self { ring, buffers: Vec::new() }
    }

    pub fn stage(&mut self, bytes: &[u8]) -> Result<BnanStagedSrc> {
        let buffer = self.ring.alloc(bytes.len() as u64)?;
        self.buffers.push(buffer);
        self.ring.gpu.write_buffer(buffer, 0, bytes)?;
        Ok(BnanStagedSrc { buffer, offset: 0 })
    }

    pub fn adopt(&mut self, buffer: BufferHandle) -> BnanStagedSrc {
        self.buffers.push(buffer);
        BnanStagedSrc { buffer, offset: 0 }
    }

    fn take(&mut self) -> Vec<BufferHandle> {
        std::mem::take(&mut self.buffers)
    }
}

/// An image uploaded on the transfer queue; the graph moves it to the consuming queue.
pub struct BnanStreamRelease {
    pub image: ImageHandle,
    pub range: SubresourceRange,
}

/// A single BDA-table slot write to be applied on the GPU (by a compute pass) instead of a host-side
/// transfer. Slot `slot` of address table `table` is set to `value`; the caller maps `table` to a BDA.
/// Lets a `Streamable` publish/invalidate its address-table entries through compute, so the writes are
/// ordered against the shader reads by ordinary compute barriers (no transfer↔compute cross-frame race
/// on a shared table). See `BnanMeshGroupStream` / `clod-stream-patch.comp`.
#[derive(Clone, Copy)]
pub struct BnanStreamGroupPatch {
    pub table:      u32,
    pub value:      u64,
    pub slot:       u32,
}

pub trait Streamable {
    // Send + Sync so a `BnanStreamingPool<Self>` can be shared (Arc<Mutex<…>>)
    // into a graph streaming-pass provider closure.
    type Key: Copy + Eq + Hash + Debug + Send + Sync;
    type Residency: Send + Sync;
    type Retired: Send + Sync;
    type Pending: Send + Sync;
    type Target: Copy;

    fn estimate_bytes(&self, key: &Self::Key) -> u64;
    fn begin_async(&mut self, _key: &Self::Key) {}
    fn is_ready(&self, _key: &Self::Key) -> bool { true }
    fn prepare(&mut self, key: &Self::Key, old: Option<Self::Residency>, submit_frame: u64, staging: &mut BnanStagingArena) -> Result<(Self::Residency, Option<Self::Retired>, Self::Pending)>;
    fn record(&self, pending: &Self::Pending, cx: &mut PassContext, target: Self::Target) -> Result<()>;
    /// GPU table patch for this pending op, if any (load = publish BDA, evict = sentinel). Applied by a
    /// compute pass instead of a host transfer write. Default: none (asset patches via `record`).
    fn gpu_patch(&self, _pending: &Self::Pending) -> Option<BnanStreamGroupPatch> { None }
    /// Evict a resident group: surrender its GPU buffer as `Retired` (freed via the retire queue
    /// after it can no longer be in flight) and return a `Pending` that, when recorded, writes the
    /// streaming sentinel into the group's address-table slot so the GPU stops dereferencing it.
    fn evict(&mut self, key: &Self::Key, residency: Self::Residency) -> (Self::Retired, Self::Pending);
    fn free_retired(&mut self, retired: Self::Retired);
    /// Frees a residency still held when the pool is dropped.
    fn free_resident(&mut self, residency: Self::Residency);
    fn retire_delay(&self) -> u64 { 0 }
    fn release(&self, residency: &Self::Residency) -> Option<BnanStreamRelease>;
}

pub fn image_stream_provider<S: Streamable>(pool: &BnanStreamingPool<S>) -> impl Fn(usize) -> Vec<StreamImage> + Send + Sync + 'static {
    let images = pool.stream_images.clone();
    move |slot| images.lock().unwrap()[slot].clone()
}

pub struct BnanStreamingPool<S: Streamable> {
    asset: S,
    staging_ring: Arc<BnanStagingRing>,

    resident: HashMap<S::Key, S::Residency>,
    pending: VecDeque<S::Key>,
    // Mirrors `pending` for O(1) dedup, so `request` doesn't scan the queue (which becomes O(n^2)
    // and tanks the frame to ~1fps once the queue grows while the pool is over budget).
    pending_set: HashSet<S::Key>,
    // Last epoch each resident/wanted group was touched, for LRU eviction. Updated by `touch`
    // (called for every group the GPU wants this frame, resident or not) and by `request`.
    last_used: HashMap<S::Key, u64>,
    // Seeded always-resident base groups (coarsest tiers). Never evicted — the GPU relies on them
    // as the fallback when finer tiers aren't resident.
    pinned: HashSet<S::Key>,

    staging_by_slot: Vec<Vec<BufferHandle>>,
    retire_queue: Vec<(u64, S::Retired)>,
    record_queue: Vec<Vec<S::Pending>>,
    published: Vec<BnanStreamGroupPatch>,

    budget_bytes: u64,
    used_bytes: u64,
    epoch: u64,
    // Whether this pool may LRU-evict resident groups when over budget. Off for assets whose
    // eviction isn't supported (e.g. textures keep a seeded base tier and only defer).
    evictable: bool,

    releases_by_slot: Vec<Vec<BnanStreamRelease>>,
    stream_images: Arc<Mutex<Vec<Vec<StreamImage>>>>,
}

impl<S: Streamable> BnanStreamingPool<S> {
    pub fn new(asset: S, budget_bytes: u64, staging_ring: Arc<BnanStagingRing>) -> Self {
        Self {
            asset,
            staging_ring,
            resident: HashMap::new(),
            pending: VecDeque::new(),
            pending_set: HashSet::new(),
            last_used: HashMap::new(),
            pinned: HashSet::new(),
            evictable: true,
            staging_by_slot: (0..FRAMES_IN_FLIGHT).map(|_| Vec::new()).collect(),
            retire_queue: Vec::new(),
            record_queue: (0..FRAMES_IN_FLIGHT).map(|_| Vec::new()).collect(),
            published: Vec::new(),
            releases_by_slot: (0..FRAMES_IN_FLIGHT).map(|_| Vec::new()).collect(),
            stream_images: Arc::new(Mutex::new(vec![Vec::new(); FRAMES_IN_FLIGHT])),
            budget_bytes,
            used_bytes: 0,
            epoch: 0,
        }
    }

    pub fn gpu(&self) -> &Arc<Device> { self.staging_ring.gpu() }
    pub fn asset(&self) -> &S { &self.asset }
    pub fn asset_mut(&mut self) -> &mut S { &mut self.asset }
    pub fn seed_resident(&mut self, key: S::Key, residency: S::Residency) {
        self.resident.insert(key, residency);
        self.pinned.insert(key); // base tiers are never evicted
    }

    pub fn residency(&self, key: &S::Key) -> Option<&S::Residency> {
        self.resident.get(key)
    }
    pub fn is_resident(&self, key: &S::Key) -> bool {
        self.resident.contains_key(key)
    }
    pub fn resident_count(&self) -> usize { self.resident.len() }
    pub fn pending_count(&self) -> usize { self.pending.len() }
    pub fn used_bytes(&self) -> u64 { self.used_bytes }

    // Cap the pending backlog. When the pool is sustained over budget, the GPU keeps re-requesting
    // groups that can't be uploaded; without a cap `pending` grows without bound. Dropped requests
    // are harmless — the GPU re-emits them next frame once there's headroom.
    const MAX_PENDING: usize = 8192;

    pub fn request(&mut self, key: S::Key) {
        if self.pending_set.contains(&key) {
            return;
        }
        if self.pending.len() >= Self::MAX_PENDING {
            return; // backlog full; GPU will re-request later
        }
        self.asset.begin_async(&key);
        self.pending.push_back(key);
        self.pending_set.insert(key);
    }

    // Max groups evicted in a single prepare, to bound the sort+evict cost per frame.
    const MAX_EVICT_PER_FRAME: usize = 512;
    const IN_USE_EPOCHS: u64 = FRAMES_IN_FLIGHT as u64 + 2;

    pub fn set_evictable(&mut self, v: bool) { self.evictable = v; }

    /// Mark a group as wanted this frame for LRU. Call for EVERY group the GPU currently wants,
    /// including already-resident ones (which `request` skips), so eviction doesn't drop the
    /// near-camera working set.
    pub fn touch(&mut self, key: S::Key) {
        if self.resident.contains_key(&key) || self.pending_set.contains(&key) {
            self.last_used.insert(key, self.epoch);
        }
    }

    /// Evict up to `MAX_EVICT_PER_FRAME` least-recently-used resident groups that aren't wanted
    /// this frame, until `target_bytes` is queued for retire. The freed VRAM becomes available a
    /// few frames later (retire is in-flight-safe), letting newly-near groups stream in.
    fn evict_lru(&mut self, slot: usize, observed_frame: u64, target_bytes: u64) {
        if !self.evictable || self.resident.is_empty() {
            return;
        }
        let mut cands: Vec<(u64, S::Key)> = self
            .resident
            .keys()
            .filter(|k| !self.pending_set.contains(k) && !self.pinned.contains(k))
            .map(|k| (*self.last_used.get(k).unwrap_or(&0), *k))
            .filter(|(t, _)| self.epoch.saturating_sub(*t) > Self::IN_USE_EPOCHS)
            .collect();
        cands.sort_by_key(|(t, _)| *t); // oldest first
        let mut freed = 0u64;
        for (_, key) in cands.into_iter().take(Self::MAX_EVICT_PER_FRAME) {
            if freed >= target_bytes {
                break;
            }
            if let Some(residency) = self.resident.remove(&key) {
                let bytes = self.asset.estimate_bytes(&key);
                let (retired, pending) = self.asset.evict(&key, residency);
                self.published.extend(self.asset.gpu_patch(&pending));
                self.record_queue[slot].push(pending);
                self.retire_queue.push((observed_frame + self.asset.retire_delay(), retired));
                self.used_bytes = self.used_bytes.saturating_sub(bytes);
                self.last_used.remove(&key);
                freed += bytes;
            }
        }
    }

    pub fn prepare(&mut self, slot: usize, observed_frame: u64, completed_frame: Option<u64>) -> Result<()> {
        let result = self.prepare_slot(slot, observed_frame, completed_frame);
        let images = self.releases_by_slot[slot].iter().map(|r| StreamImage { image: r.image, range: r.range }).collect();
        self.stream_images.lock().unwrap()[slot] = images;
        result
    }

    fn prepare_slot(&mut self, slot: usize, observed_frame: u64, completed_frame: Option<u64>) -> Result<()> {
        self.releases_by_slot[slot].clear();
        self.record_queue[slot].clear();

        self.free_staging(slot);

        let submit_frame = observed_frame;

        if let Some(completed) = completed_frame {
            let mut i = 0;
            while i < self.retire_queue.len() {
                if self.retire_queue[i].0 <= completed {
                    let (_, item) = self.retire_queue.swap_remove(i);
                    self.asset.free_retired(item);
                } else {
                    i += 1;
                }
            }
        }
        let mut staging = BnanStagingArena::new(self.staging_ring.clone());
        let mut deferred: VecDeque<S::Key> = VecDeque::new();
        // Dynamic budget: keep `budget_bytes` free on the device-local heap. Queried fresh per
        // group from VK_EXT_memory_budget (via vk-mem) so it reflects ALL current allocations
        // (textures, mesh, sdf, framebuffers) INCLUDING this frame's staging growth from groups
        // already uploaded in this loop. No per-device or per-scene tuning; `budget_bytes` is the
        // headroom to leave free, not a fixed cap. Querying per-iteration (not once up front) is
        // what actually prevents OUT_OF_DEVICE_MEMORY — a single pre-loop query undercounts the
        // staging/transient allocations made as the backlog drains.
        while let Some(key) = self.pending.pop_front() {
            if !self.asset.is_ready(&key) {
                // Re-kick: async work may not have started (e.g. the staging ring was full).
                self.asset.begin_async(&key);
                deferred.push_back(key);
                continue;
            }
            let bytes = self.asset.estimate_bytes(&key);
            let free = self.gpu().memory_budget().map(|b| b.device_local_free()).unwrap_or(0);
            if free.saturating_sub(bytes) < self.budget_bytes && !self.resident.is_empty() {
                // Out of headroom. Evict the stale (non-wanted) LRU resident groups so VRAM frees
                // over the next few frames, then defer the rest of this frame's backlog — they'll
                // stream in once the retires land. Target a healthy chunk so we recover quickly.
                self.evict_lru(slot, submit_frame, self.budget_bytes);
                deferred.push_back(key);
                while let Some(k) = self.pending.pop_front() { deferred.push_back(k); }
                break;
            }

            // Hand the asset the previously-resident residency (if any) so it can
            // surrender the old GPU object as `Retired`, freed when this slot is
            // next prepared — never dropped eagerly (= DEVICE_LOST).
            let old = self.resident.remove(&key);
            if old.is_some() {
                self.used_bytes = self.used_bytes.saturating_sub(bytes);
            }
            let (residency, retired, pending) = match self.asset.prepare(&key, old, submit_frame, &mut staging) {
                Result::Ok(prepared) => prepared,
                // Staging ring full: keep the rest of the backlog for a later frame.
                Err(e) if e.is::<StagingFull>() => {
                    deferred.push_back(key);
                    while let Some(k) = self.pending.pop_front() { deferred.push_back(k); }
                    break;
                }
                Err(e) => return Err(e),
            };
            if let Some(rel) = self.asset.release(&residency) {
                self.releases_by_slot[slot].push(rel);
            }
            if let Some(old) = retired {
                // Last frame that references the old handle is `submit_frame + retire_delay`;
                // it is freed once that frame has completed on every queue.
                self.retire_queue.push((submit_frame + self.asset.retire_delay(), old));
            }
            self.published.extend(self.asset.gpu_patch(&pending));
            self.record_queue[slot].push(pending);
            self.resident.insert(key, residency);
            // Stamp load-time as last_used. Without this a freshly-uploaded group has no
            // last_used entry → evict_lru reads `unwrap_or(&0)` = epoch 0 = "oldest" → the new
            // fine LOD is the FIRST thing evicted next time we're over budget (it never stays
            // resident). The GPU only re-requests non-resident groups, so a resident rendered
            // group is otherwise never touched; load-epoch LRU is the proxy for "recently wanted".
            self.last_used.insert(key, self.epoch);
            self.used_bytes += bytes;
        }
        self.pending = deferred;
        self.pending_set = self.pending.iter().copied().collect();

        self.staging_by_slot[slot] = staging.take();
        self.epoch = self.epoch.wrapping_add(1);
        Ok(())
    }

    pub fn publish_stream_images(&self, slot: usize, images: Vec<StreamImage>) {
        self.stream_images.lock().unwrap()[slot] = images;
    }

    pub fn has_work(&self, slot: usize) -> bool {
        !self.record_queue[slot].is_empty()
    }

    pub fn record(&self, slot: usize, cx: &mut PassContext, target: S::Target) -> Result<()> {
        for pending in &self.record_queue[slot] {
            self.asset.record(pending, cx, target)?;
        }
        Ok(())
    }

    fn free_staging(&mut self, slot: usize) {
        for buffer in self.staging_by_slot[slot].drain(..) {
            self.staging_ring.gpu().destroy_buffer(buffer);
        }
    }

    /// Take every GPU address-table patch published since the last call, so the caller can apply
    /// them in a compute pass. Cleared+refilled into `out`.
    pub fn take_patches(&mut self, out: &mut Vec<BnanStreamGroupPatch>) {
        out.clear();
        out.append(&mut self.published);
    }

    pub fn releases_for(&self, slot: usize) -> &[BnanStreamRelease] {
        &self.releases_by_slot[slot]
    }
}

impl<S: Streamable> Drop for BnanStreamingPool<S> {
    fn drop(&mut self) {
        for (_, residency) in std::mem::take(&mut self.resident) {
            self.asset.free_resident(residency);
        }
        for slot in 0..self.staging_by_slot.len() {
            self.free_staging(slot);
        }
        let retired: Vec<S::Retired> = self.retire_queue.drain(..).map(|(_, r)| r).collect();
        for item in retired {
            self.asset.free_retired(item);
        }
    }
}
