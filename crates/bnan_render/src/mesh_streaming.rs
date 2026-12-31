use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::*;
use bnan_foundation::executor::{Executor, Priority};

use bnan_platform::gpuapi::api::*;
use bnan_platform::gpuapi::{Device, FRAMES_IN_FLIGHT};
use crate::frame_graph::{BufferSetId, PassContext};
use crate::streaming::{
    BnanStagedSrc, BnanStagingArena, BnanStreamGroupPatch, BnanStreamRelease, BnanStreamingArena, Streamable,
};

// ============================================================================
// CLOD cluster-group streaming (`Streamable` impl) — see bnan_streaming.rs §10.
//
// A "group" is one cluster-LOD group blob, addressed by the mesh/compute shaders
// through a BDA stored in a per-geometry address table. Streaming = uploading a
// group's bytes into its own device buffer and writing that buffer's address into
// the table slot the shaders read.
//
// With the unbounded per-object `BnanStreamingArena`, this is upload-only: each
// group gets its own buffer (own VMA allocation) and stays resident; there is no
// fixed pool to bound, so the old fixed-pool eviction is unnecessary for
// correctness. (VRAM-bounding eviction can be added later as a cb-carrying
// invalidate that writes the table sentinel before freeing.)
//
// Same-queue (the upload is recorded inline before the compute traversal that
// reads it, fenced by an ordinary memory barrier), so there is no QFOT release.
// ============================================================================

/// Residency identity: `(geometry_index, group_index)`.
pub type BnanMeshGroupKey = (u32, u32);

/// A resident cluster group: its own device buffer + the BDA the shaders read.
pub struct BnanMeshGroupResidency {
    pub buffer: BufferHandle,
    pub address: u64,
}

/// Recorded-copy plan: the staged→device copy. The BDA publish into the table is NOT recorded here
/// anymore — it's emitted as a GPU patch (`gpu_patch`) and applied by a compute pass, so the shared
/// address table is never transfer-written (which raced across frames-in-flight).
/// `copy` is `None` for an eviction (sentinel patch only).
pub struct BnanMeshGroupPending {
    copy: Option<(BnanStagedSrc, BufferHandle, u64)>,
    table: u32,
    group_slot: u32,
    address: u64,
}

pub type GroupLoader = Arc<dyn Fn(BnanMeshGroupKey) -> Result<Vec<u8>> + Send + Sync>;
type LoadSlot = Arc<Mutex<Option<Result<Vec<u8>>>>>;

pub struct BnanMeshGroupStream {
    gpu: Arc<Device>,
    arena: BnanStreamingArena,
    loader: GroupLoader,
    executor: Arc<Executor>,
    loads: HashMap<BnanMeshGroupKey, LoadSlot>,
}

impl BnanMeshGroupStream {
    pub fn new(
        gpu: Arc<Device>,
        arena: BnanStreamingArena,
        loader: GroupLoader,
        executor: Arc<Executor>,
    ) -> Result<Self> {
        Ok(Self { gpu, arena, loader, executor, loads: HashMap::new() })
    }
}

impl Streamable for BnanMeshGroupStream {
    type Key = BnanMeshGroupKey;
    type Residency = BnanMeshGroupResidency;
    type Retired = BufferHandle;
    type Pending = BnanMeshGroupPending;
    type Target = BufferSetId;

    fn estimate_bytes(&self, key: &Self::Key) -> u64 {
        match self.loads.get(key).map(|slot| slot.lock().unwrap().as_ref().map(|r| r.as_ref().map(Vec::len).unwrap_or(0))) {
            Some(Some(len)) => len as u64,
            _ => 0,
        }
    }

    fn begin_async(&mut self, key: &Self::Key) {
        if let Some(slot) = self.loads.get(key) {
            match &*slot.lock().unwrap() {
                Some(Err(e)) => eprintln!("[stream] mesh group {key:?} load failed, retrying: {e:#}"),
                _ => return,
            }
        }
        let slot: LoadSlot = Arc::new(Mutex::new(None));
        let (loader, result, key_copy) = (self.loader.clone(), slot.clone(), *key);
        self.executor.run(Priority::Background, move || {
            let loaded = loader(key_copy);
            *result.lock().unwrap() = Some(loaded);
        });
        self.loads.insert(*key, slot);
    }

    fn is_ready(&self, key: &Self::Key) -> bool {
        self.loads.get(key).is_some_and(|slot| matches!(*slot.lock().unwrap(), Some(Result::Ok(_))))
    }

    fn prepare(
        &mut self,
        key: &Self::Key,
        _old: Option<Self::Residency>,
        _submit_frame: u64,
        staging: &mut BnanStagingArena,
    ) -> Result<(Self::Residency, Option<Self::Retired>, Self::Pending)> {
        let (g, gi) = (key.0 as usize, key.1 as usize);
        let bytes = match self.loads.remove(key).and_then(|slot| slot.lock().unwrap().take()) {
            Some(Result::Ok(bytes)) => bytes,
            Some(Err(e)) => return Err(e),
            None => bail!("mesh group {key:?} prepared before it loaded"),
        };
        let size = bytes.len() as u64;

        // Stage first: a full ring must fail before the group buffer exists.
        let src = match staging.stage(&bytes) {
            Result::Ok(src) => src,
            Err(e) => {
                self.loads.insert(*key, Arc::new(Mutex::new(Some(Result::Ok(bytes)))));
                return Err(e);
            }
        };
        // Each group gets its own BDA buffer (VMA grows the pool on demand).
        let buffer = self.arena.alloc(size, "mesh-group")?;
        let address = self.gpu.buffer_device_address(buffer)?;

        let pending = BnanMeshGroupPending {
            copy: Some((src, buffer, size)),
            table: g as u32,
            group_slot: gi as u32,
            address,
        };
        // Upload-only: a resident group is never re-uploaded in place (the bridge
        // gates with `is_resident`), so nothing is superseded here.
        Ok((BnanMeshGroupResidency { buffer, address }, None, pending))
    }

    fn record(&self, p: &Self::Pending, cx: &mut PassContext, target: BufferSetId) -> Result<()> {
        // Evictions have no copy: the table sentinel is a `gpu_patch`, so the shared table is never
        // transfer-written.
        if let Some((src, dst, size)) = &p.copy {
            cx.copy_into(target, src.buffer, *dst, &[BufferCopy { src_offset: src.offset, dst_offset: 0, size: *size }])?;
        }
        Ok(())
    }

    fn gpu_patch(&self, p: &Self::Pending) -> Option<BnanStreamGroupPatch> {
        // Publish (load) or invalidate (evict) the group's address in its table slot — applied on the
        // GPU by the compute patch pass so the write is a COMPUTE write (barrier-ordered vs the
        // traversal read) rather than a cross-frame-racing host transfer.
        Some(BnanStreamGroupPatch {
            table:      p.table,
            value:      p.address,
            slot:       p.group_slot,
        })
    }

    fn evict(&mut self, key: &Self::Key, residency: Self::Residency) -> (Self::Retired, Self::Pending) {
        // Sentinel-only pending: writes STREAMING_INVALID_ADDRESS_START (1<<63) so the traversal /
        // mesh shaders skip this group; the buffer is handed back as Retired for in-flight-safe free.
        let pending = BnanMeshGroupPending {
            copy: None,
            table: key.0,
            group_slot: key.1,
            address: 1u64 << 63,
        };
        (residency.buffer, pending)
    }

    fn free_retired(&mut self, retired: Self::Retired) {
        self.gpu.destroy_buffer(retired);
    }

    fn retire_delay(&self) -> u64 {
        FRAMES_IN_FLIGHT as u64 - 1
    }

    fn free_resident(&mut self, residency: Self::Residency) {
        self.gpu.destroy_buffer(residency.buffer);
    }

    fn release(&self, _residency: &Self::Residency) -> Option<BnanStreamRelease> {
        None // same-queue upload; no transfer→graphics ownership transfer
    }
}