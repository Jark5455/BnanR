use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Result};

use crate::gpuapi::api::*;
use crate::gpuapi::FRAMES_IN_FLIGHT;

const SLOT_BYTES: u64 = 64;
pub(crate) const TRANSIENT_CAPACITY: u64 = 16 << 20;

pub(crate) const TRANSIENT_USAGE: BufferUsage = BufferUsage::STORAGE
    .union(BufferUsage::UNIFORM)
    .union(BufferUsage::TRANSFER_SRC)
    .union(BufferUsage::INDIRECT)
    .union(BufferUsage::DEVICE_ADDRESS);

struct Copy {
    buffer: BufferHandle,
    address: u64,
    head: AtomicU64,
}

pub(crate) struct TransientHeap {
    copies: [Copy; FRAMES_IN_FLIGHT],
}

impl TransientHeap {
    pub fn new(mut create: impl FnMut() -> Result<(BufferHandle, u64)>) -> Result<Self> {
        let mut copies = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for _ in 0..FRAMES_IN_FLIGHT {
            let (buffer, address) = create()?;
            copies.push(Copy { buffer, address, head: AtomicU64::new(0) });
        }
        Ok(TransientHeap { copies: copies.try_into().ok().unwrap() })
    }

    pub fn reset(&self, frame_slot: usize) {
        self.copies[frame_slot].head.store(0, Ordering::Relaxed);
    }

    pub fn alloc(&self, frame_slot: usize, size: u64, align: u64) -> Result<TransientSlice> {
        if align > SLOT_BYTES {
            bail!("transient alignment {align} exceeds {SLOT_BYTES} bytes");
        }
        if size > TRANSIENT_CAPACITY {
            bail!("transient allocation of {size} bytes exceeds the {TRANSIENT_CAPACITY} byte heap");
        }
        let copy = &self.copies[frame_slot];
        let reserved = size.max(1).next_multiple_of(SLOT_BYTES);
        let offset = copy.head.fetch_add(reserved, Ordering::Relaxed);
        if offset + reserved > TRANSIENT_CAPACITY {
            bail!("transient heap full ({TRANSIENT_CAPACITY} bytes per frame), {size} more requested");
        }
        Ok(TransientSlice { buffer: copy.buffer, offset, size, address: copy.address + offset })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heap() -> TransientHeap {
        let buffers = bnan_foundation::pool::Pool::<BufferTag, ()>::new();
        TransientHeap::new(|| Ok((buffers.insert(()), 0x1000))).unwrap()
    }

    #[test]
    fn slices_are_adjacent_aligned_and_reset_rewinds() {
        let heap = heap();
        let a = heap.alloc(0, 100, 16).unwrap();
        let b = heap.alloc(0, 1, 4).unwrap();
        assert_eq!((a.offset, b.offset), (0, 128));
        assert_eq!(b.address, 0x1000 + 128);
        assert_eq!(heap.alloc(1, 8, 8).unwrap().offset, 0);
        heap.reset(0);
        assert_eq!(heap.alloc(0, 8, 8).unwrap().offset, 0);
    }

    #[test]
    fn full_heap_and_oversized_alignment_fail() {
        let heap = heap();
        assert!(heap.alloc(0, 8, 128).is_err());
        assert!(heap.alloc(0, TRANSIENT_CAPACITY, 64).is_ok());
        assert!(heap.alloc(0, 1, 1).is_err());
        heap.reset(0);
        assert!(heap.alloc(0, TRANSIENT_CAPACITY + 1, 64).is_err());
        assert!(heap.alloc(0, u64::MAX, 64).is_err());
    }

    #[test]
    fn concurrent_slices_never_overlap() {
        let heap = heap();
        let mut slices: Vec<(u64, u64)> = std::thread::scope(|s| {
            let workers: Vec<_> = (0..8).map(|t| {
                let heap = &heap;
                s.spawn(move || (0..1000).map(|i| {
                    let slice = heap.alloc(0, 1 + (i * 7 + t) % 300, 16).unwrap();
                    (slice.offset, slice.size)
                }).collect::<Vec<_>>())
            }).collect();
            workers.into_iter().flat_map(|w| w.join().unwrap()).collect()
        });
        slices.sort();
        for pair in slices.windows(2) {
            assert!(pair[0].0 + pair[0].1 <= pair[1].0);
        }
    }
}
