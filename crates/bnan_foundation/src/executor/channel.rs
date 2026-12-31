use std::sync::Mutex;

use crossbeam_channel::{select_biased, unbounded, Receiver, Sender};

use super::{Job, Priority, Queue};

/// Baseline queue for benchmarks: one shared MPMC channel per priority.
/// Every push and pop goes through shared state; no per-worker deques.
pub struct ChannelQueue {
    senders: [Sender<Job>; 2],
    receivers: [Receiver<Job>; 2],
    // Dropping this sender disconnects `stopped`, which wakes every `select_biased!`.
    stop: Mutex<Option<Sender<()>>>,
    stopped: Receiver<()>,
}

impl Queue for ChannelQueue {
    fn new(_workers: usize) -> Self {
        let (frame_tx, frame_rx) = unbounded();
        let (background_tx, background_rx) = unbounded();
        let (stop, stopped) = unbounded();
        ChannelQueue { senders: [frame_tx, background_tx], receivers: [frame_rx, background_rx], stop: Mutex::new(Some(stop)), stopped }
    }

    fn register_worker(&self, _index: usize) {}

    fn push(&self, priority: Priority, job: Job) {
        let _ = self.senders[priority as usize].send(job);
    }

    fn try_pop(&self, frame_only: bool) -> Option<Job> {
        if let Ok(job) = self.receivers[0].try_recv() {
            return Some(job);
        }
        if frame_only {
            return None;
        }
        self.receivers[1].try_recv().ok()
    }

    fn wait_pop(&self) -> Option<Job> {
        loop {
            if let Some(job) = self.try_pop(false) {
                return Some(job);
            }
            // Biased: checks arms in order, so stop wins, then Frame, then Background.
            select_biased! {
                recv(self.stopped) -> _ => return None,
                recv(self.receivers[0]) -> job => return job.ok(),
                recv(self.receivers[1]) -> job => return job.ok(),
            }
        }
    }

    fn shutdown(&self) {
        self.stop.lock().unwrap().take();
    }
}
