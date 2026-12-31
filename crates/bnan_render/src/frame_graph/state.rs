use bnan_platform::gpuapi::api::{Access, AccessFlags, ImageLayout, QueueKind, Stages};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Lane {
    pub id: usize,
    pub family: QueueKind,
}

impl Lane {
    pub const fn new(id: usize, family: QueueKind) -> Lane {
        Lane { id, family }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum At {
    Pass(usize),
    Done(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PassRef {
    pub lane: Lane,
    pub at: At,
}

impl PassRef {
    pub fn current(index: usize, lane: Lane) -> PassRef {
        PassRef { lane, at: At::Pass(index) }
    }

    pub fn done(value: u64, lane: Lane) -> PassRef {
        PassRef { lane, at: At::Done(value) }
    }

    pub fn index(&self) -> Option<usize> {
        match self.at {
            At::Pass(index) => Some(index),
            At::Done(_) => None,
        }
    }

    fn key(&self) -> (bool, u64) {
        match self.at {
            At::Pass(index) => (true, index as u64),
            At::Done(value) => (false, value),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Use {
    pub access: Access,
    pub layout: Option<ImageLayout>,
    pub disjoint: bool,
}

impl Use {
    pub fn buffer(stages: Stages, access: AccessFlags) -> Use {
        Use { access: Access::new(stages, access), layout: None, disjoint: false }
    }

    pub fn image(stages: Stages, access: AccessFlags, layout: ImageLayout) -> Use {
        Use { access: Access::new(stages, access), layout: Some(layout), disjoint: false }
    }

    pub fn disjoint(self) -> Use {
        Use { disjoint: true, ..self }
    }

    pub(crate) fn writes(&self) -> bool {
        self.access.access.is_write()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BarrierSpec {
    pub src: Access,
    pub dst: Access,
    pub old_layout: Option<ImageLayout>,
    pub new_layout: Option<ImageLayout>,
    pub transfer: Option<(QueueKind, QueueKind)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Release {
    pub by: PassRef,
    pub barrier: BarrierSpec,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sync {
    pub waits: Vec<(PassRef, Stages)>,
    pub release: Option<Release>,
    pub acquire: Option<BarrierSpec>,
    pub barrier: Option<BarrierSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourceState {
    layout: Option<ImageLayout>,
    writes: Vec<(PassRef, Access)>,
    reads: Vec<(PassRef, Access)>,
    visible: Vec<(Lane, Access)>,
    owner: Option<QueueKind>,
    tracks_owner: bool,
}

pub(crate) fn latest(a: PassRef, b: PassRef) -> PassRef {
    if a.key() >= b.key() { a } else { b }
}

fn merge(list: &mut Vec<(PassRef, Access)>, by: PassRef, access: Access) {
    match list.iter_mut().find(|(p, _)| *p == by) {
        Some((_, a)) => *a = union(*a, access),
        None => list.push((by, access)),
    }
}

fn union(a: Access, b: Access) -> Access {
    Access::new(a.stages | b.stages, a.access | b.access)
}

fn covers(have: Access, want: Access) -> bool {
    have.stages.contains(want.stages) && have.access.contains(want.access)
}

impl ResourceState {
    pub fn buffer() -> ResourceState {
        ResourceState { layout: None, writes: Vec::new(), reads: Vec::new(), visible: Vec::new(), owner: None, tracks_owner: true }
    }

    pub fn image(layout: ImageLayout) -> ResourceState {
        ResourceState { layout: Some(layout), ..ResourceState::buffer() }
    }

    pub fn layout(&self) -> Option<ImageLayout> {
        self.layout
    }

    pub fn current_writers(&self) -> impl Iterator<Item = (PassRef, Access)> + '_ {
        self.writes.iter().copied().filter(|(p, _)| p.index().is_some())
    }

    pub fn last_current_access(&self) -> Option<PassRef> {
        self.writes.iter().chain(&self.reads).map(|(p, _)| *p).filter(|p| p.index().is_some()).max_by_key(|p| p.index())
    }

    pub fn concurrent(self) -> ResourceState {
        ResourceState { tracks_owner: false, ..self }
    }

    pub fn owner(&self) -> Option<QueueKind> {
        self.owner
    }

    fn release(&self, from: QueueKind, to: QueueKind) -> Release {
        let on_owner = || self.writes.iter().chain(&self.reads).filter(|(p, _)| p.lane.family == from);
        let by = on_owner().map(|(p, _)| *p).reduce(latest).expect("an owned resource has an access on its owner");
        let src = on_owner().filter(|(p, _)| *p == by).fold(Access::NONE, |acc, &(_, a)| union(acc, a));
        Release {
            by,
            barrier: BarrierSpec {
                src: Access::new(src.stages, src.access.writes_only()),
                dst: Access::NONE,
                old_layout: self.layout,
                new_layout: self.layout,
                transfer: Some((from, to)),
            },
        }
    }

    pub fn access(&mut self, by: PassRef, use_: Use) -> Sync {
        let layout_change = match (self.layout, use_.layout) {
            (Some(old), Some(new)) => old != new,
            _ => false,
        };
        assert!(!(use_.disjoint && layout_change), "a disjoint write cannot change the image layout");
        let writes = use_.writes() || layout_change;

        let mut deps: Vec<(PassRef, Access)> = Vec::new();
        if writes && !use_.disjoint {
            deps.extend(self.reads.iter().map(|&(p, a)| (p, Access::new(a.stages, AccessFlags::empty()))));
            deps.extend(self.writes.iter().copied());
        } else if !writes {
            let visible = self.visible.iter().any(|&(q, a)| q == by.lane && covers(a, use_.access));
            if !visible {
                deps.extend(self.writes.iter().copied());
            }
        }
        deps.retain(|(p, _)| *p != by);

        let mut sync = Sync::default();
        let transferred = self.tracks_owner && !use_.disjoint && self.owner.is_some_and(|o| o != by.lane.family);
        if transferred {
            let release = self.release(self.owner.unwrap(), by.lane.family);
            sync.waits.push((release.by, release.barrier.src.stages));
            sync.acquire = Some(BarrierSpec {
                src: Access::NONE,
                dst: if layout_change { Access::new(use_.access.stages, AccessFlags::empty()) } else { use_.access },
                old_layout: self.layout,
                new_layout: self.layout,
                transfer: release.barrier.transfer,
            });
            sync.release = Some(release);
        }
        let mut src = Access::NONE;
        let mut same_queue = false;
        for (pass, access) in deps {
            if pass.lane == by.lane {
                src = union(src, Access::new(access.stages, access.access.writes_only()));
                same_queue = true;
            } else {
                match sync.waits.iter_mut().find(|(p, _)| *p == pass) {
                    Some((_, stages)) => *stages |= access.stages,
                    None => sync.waits.push((pass, access.stages)),
                }
            }
        }
        if layout_change && !same_queue && !sync.waits.is_empty() {
            src = Access::new(use_.access.stages, AccessFlags::empty());
        }
        if same_queue || layout_change {
            sync.barrier = Some(BarrierSpec {
                src,
                dst: use_.access,
                old_layout: self.layout,
                new_layout: use_.layout.or(self.layout),
                transfer: None,
            });
        }
        if self.tracks_owner && !use_.disjoint {
            self.owner = Some(by.lane.family);
        }

        if use_.disjoint {
            merge(&mut self.writes, by, use_.access);
            self.visible.clear();
        } else if writes && use_.writes() {
            self.writes = vec![(by, use_.access)];
            self.reads.clear();
            self.visible.clear();
        } else if writes {
            self.writes = vec![(by, Access::new(use_.access.stages, AccessFlags::empty()))];
            self.reads = vec![(by, use_.access)];
            self.visible = vec![(by.lane, use_.access)];
        } else {
            merge(&mut self.reads, by, use_.access);
            match self.visible.iter_mut().find(|(q, _)| *q == by.lane) {
                Some((_, a)) => *a = union(*a, use_.access),
                None => self.visible.push((by.lane, use_.access)),
            }
        }
        if use_.layout.is_some() {
            self.layout = use_.layout;
        }
        sync
    }

    pub fn seal(&self, resolve: impl Fn(Lane) -> u64) -> ResourceState {
        let age = |list: &Vec<(PassRef, Access)>| {
            let mut aged: Vec<(PassRef, Access)> = Vec::new();
            for &(p, a) in list {
                let value = match p.at {
                    At::Pass(_) => resolve(p.lane),
                    At::Done(value) => value,
                };
                match aged.iter_mut().find(|(q, _)| q.lane == p.lane) {
                    Some((q, b)) => {
                        *q = latest(*q, PassRef::done(value, p.lane));
                        *b = union(*b, a);
                    }
                    None => aged.push((PassRef::done(value, p.lane), a)),
                }
            }
            aged
        };
        ResourceState { writes: age(&self.writes), reads: age(&self.reads), ..self.clone() }
    }

    pub fn discarded(&self) -> ResourceState {
        ResourceState {
            layout: self.layout.map(|_| ImageLayout::Undefined),
            visible: Vec::new(),
            owner: None,
            ..self.clone()
        }
    }

    pub fn handed_off(&mut self, layout: ImageLayout) {
        self.layout = Some(layout);
        self.visible.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: Lane = Lane::new(0, QueueKind::Graphics);
    const C: Lane = Lane::new(1, QueueKind::Compute);
    const T: Lane = Lane::new(2, QueueKind::Transfer);

    fn storage_write() -> Use {
        Use::buffer(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_WRITE)
    }

    fn storage_read() -> Use {
        Use::buffer(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_READ)
    }

    #[test]
    fn read_after_write_on_one_queue_is_a_barrier() {
        let mut s = ResourceState::buffer();
        assert_eq!(s.access(PassRef::current(0, C), storage_write()), Sync::default());
        let sync = s.access(PassRef::current(1, C), storage_read());
        assert!(sync.waits.is_empty());
        assert_eq!(sync.barrier, Some(BarrierSpec {
            src: storage_write().access,
            dst: storage_read().access,
            old_layout: None,
            new_layout: None,
            transfer: None,
        }));
    }

    #[test]
    fn repeated_reads_need_no_second_barrier() {
        let mut s = ResourceState::buffer();
        s.access(PassRef::current(0, C), storage_write());
        assert!(s.access(PassRef::current(1, C), storage_read()).barrier.is_some());
        assert_eq!(s.access(PassRef::current(2, C), storage_read()), Sync::default());
    }

    #[test]
    fn cross_queue_read_waits_without_a_buffer_barrier() {
        let mut s = ResourceState::buffer();
        s.access(PassRef::current(0, T), Use::buffer(Stages::COPY, AccessFlags::TRANSFER_WRITE));
        let sync = s.access(PassRef::current(1, G), Use::buffer(Stages::MESH_SHADER, AccessFlags::SHADER_STORAGE_READ));
        assert_eq!(sync.waits, vec![(PassRef::current(0, T), Stages::COPY)]);
        assert_eq!(sync.barrier, None);
    }

    #[test]
    fn write_after_reads_waits_on_every_reader() {
        let mut s = ResourceState::buffer();
        s.access(PassRef::current(0, G), storage_write());
        s.access(PassRef::current(1, G), storage_read());
        s.access(PassRef::current(2, C), storage_read());
        let sync = s.access(PassRef::current(3, G), storage_write());
        assert_eq!(sync.waits, vec![(PassRef::current(2, C), Stages::COMPUTE_SHADER)]);
        let barrier = sync.barrier.unwrap();
        assert_eq!(barrier.src.stages, Stages::COMPUTE_SHADER);
        assert_eq!(barrier.src.access, AccessFlags::SHADER_STORAGE_WRITE);
    }

    #[test]
    fn image_layout_change_is_a_barrier_even_for_reads() {
        let mut s = ResourceState::image(ImageLayout::Undefined);
        let write = Use::image(Stages::COLOR_ATTACHMENT_OUTPUT, AccessFlags::COLOR_ATTACHMENT_WRITE, ImageLayout::ColorAttachment);
        let first = s.access(PassRef::current(0, G), write).barrier.unwrap();
        assert_eq!((first.old_layout, first.new_layout), (Some(ImageLayout::Undefined), Some(ImageLayout::ColorAttachment)));
        let read = Use::image(Stages::FRAGMENT_SHADER, AccessFlags::SHADER_SAMPLED_READ, ImageLayout::ShaderReadOnly);
        let second = s.access(PassRef::current(1, G), read).barrier.unwrap();
        assert_eq!(second.src, write.access);
        assert_eq!((second.old_layout, second.new_layout), (Some(ImageLayout::ColorAttachment), Some(ImageLayout::ShaderReadOnly)));
        assert_eq!(s.access(PassRef::current(2, G), read), Sync::default());
    }

    #[test]
    fn cross_queue_layout_change_waits_and_transitions() {
        let mut s = ResourceState::image(ImageLayout::General);
        s.access(PassRef::current(0, C), Use::image(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_WRITE, ImageLayout::General));
        let sync = s.access(PassRef::current(1, G), Use::image(Stages::FRAGMENT_SHADER, AccessFlags::SHADER_SAMPLED_READ, ImageLayout::ShaderReadOnly));
        assert_eq!(sync.waits, vec![(PassRef::current(0, C), Stages::COMPUTE_SHADER)]);
        let barrier = sync.barrier.unwrap();
        assert_eq!(barrier.src, Access::new(Stages::FRAGMENT_SHADER, AccessFlags::empty()));
        assert_eq!(barrier.new_layout, Some(ImageLayout::ShaderReadOnly));
    }

    #[test]
    fn disjoint_write_skips_earlier_readers_but_orders_later_ones() {
        let mut s = ResourceState::buffer();
        s.access(PassRef::current(0, G), Use::buffer(Stages::MESH_SHADER, AccessFlags::SHADER_STORAGE_READ));
        let upload = Use::buffer(Stages::COPY, AccessFlags::TRANSFER_WRITE).disjoint();
        assert_eq!(s.access(PassRef::current(1, T), upload), Sync::default());
        let read = s.access(PassRef::current(2, G), Use::buffer(Stages::MESH_SHADER, AccessFlags::SHADER_STORAGE_READ));
        assert_eq!(read.waits, vec![(PassRef::current(1, T), Stages::COPY)]);
        let overwrite = s.access(PassRef::current(3, G), storage_write());
        assert!(overwrite.waits.contains(&(PassRef::current(1, T), Stages::COPY)));
        assert_eq!(overwrite.barrier.unwrap().src.stages, Stages::MESH_SHADER);
    }

    #[test]
    fn cross_queue_image_use_releases_on_the_last_owner_access_and_acquires_before_transitioning() {
        let mut s = ResourceState::image(ImageLayout::Undefined);
        let write = Use::image(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_WRITE, ImageLayout::General);
        let read = Use::image(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_READ, ImageLayout::General);
        assert_eq!(s.access(PassRef::current(0, C), write).acquire, None);
        s.access(PassRef::current(1, C), read);
        let sampled = Use::image(Stages::FRAGMENT_SHADER, AccessFlags::SHADER_SAMPLED_READ, ImageLayout::ShaderReadOnly);
        let sync = s.access(PassRef::current(2, G), sampled);
        let release = sync.release.unwrap();
        assert_eq!(release.by, PassRef::current(1, C));
        assert_eq!(release.barrier.src.stages, Stages::COMPUTE_SHADER);
        assert_eq!((release.barrier.old_layout, release.barrier.new_layout), (Some(ImageLayout::General), Some(ImageLayout::General)));
        assert_eq!(release.barrier.transfer, Some((C.family, G.family)));
        assert_eq!(sync.waits, vec![(PassRef::current(1, C), Stages::COMPUTE_SHADER), (PassRef::current(0, C), Stages::COMPUTE_SHADER)]);
        let acquire = sync.acquire.unwrap();
        assert_eq!(acquire.dst, Access::new(Stages::FRAGMENT_SHADER, AccessFlags::empty()));
        assert_eq!((acquire.old_layout, acquire.new_layout), (Some(ImageLayout::General), Some(ImageLayout::General)));
        let transition = sync.barrier.unwrap();
        assert_eq!(transition.src, Access::new(Stages::FRAGMENT_SHADER, AccessFlags::empty()));
        assert_eq!((transition.old_layout, transition.new_layout), (Some(ImageLayout::General), Some(ImageLayout::ShaderReadOnly)));
        assert_eq!(transition.transfer, None);
        assert_eq!(s.owner(), Some(G.family));
    }

    #[test]
    fn buffer_acquire_carries_the_consumer_access_and_discard_skips_the_transfer() {
        let mut s = ResourceState::buffer();
        s.access(PassRef::current(0, T), Use::buffer(Stages::COPY, AccessFlags::TRANSFER_WRITE));
        let read = Use::buffer(Stages::MESH_SHADER, AccessFlags::SHADER_STORAGE_READ);
        let sync = s.access(PassRef::current(1, G), read);
        assert_eq!(sync.acquire.unwrap().dst, read.access);
        assert_eq!(sync.barrier, None);
        let mut next = s.seal(|_| 7).discarded();
        let sync = next.access(PassRef::current(0, T), Use::buffer(Stages::COPY, AccessFlags::TRANSFER_WRITE));
        assert_eq!((sync.release, sync.acquire), (None, None));
        assert_eq!(sync.waits, vec![(PassRef::done(7, G), Stages::MESH_SHADER)]);
    }

    #[test]
    fn disjoint_writes_keep_ownership() {
        let mut s = ResourceState::buffer();
        s.access(PassRef::current(0, G), Use::buffer(Stages::MESH_SHADER, AccessFlags::SHADER_STORAGE_READ));
        let sync = s.access(PassRef::current(1, T), Use::buffer(Stages::COPY, AccessFlags::TRANSFER_WRITE).disjoint());
        assert_eq!((sync.release, sync.acquire), (None, None));
        assert_eq!(s.owner(), Some(G.family));
    }

    #[test]
    fn concurrent_resources_cross_queues_with_waits_only() {
        let mut s = ResourceState::image(ImageLayout::General).concurrent();
        s.access(PassRef::current(0, C), Use::image(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_WRITE, ImageLayout::General));
        let sync = s.access(PassRef::current(1, G), Use::image(Stages::FRAGMENT_SHADER, AccessFlags::SHADER_STORAGE_READ, ImageLayout::General));
        assert_eq!((sync.release, sync.acquire, sync.barrier), (None, None, None));
        assert_eq!(sync.waits, vec![(PassRef::current(0, C), Stages::COMPUTE_SHADER)]);
        assert_eq!(s.owner(), None);
    }

    #[test]
    fn next_frame_ages_passes_and_discard_drops_contents() {
        let mut s = ResourceState::image(ImageLayout::Undefined);
        s.access(PassRef::current(0, G), Use::image(Stages::FRAGMENT_SHADER, AccessFlags::SHADER_SAMPLED_READ, ImageLayout::ShaderReadOnly));
        let mut next = s.seal(|_| 3).discarded();
        assert_eq!(next.layout(), Some(ImageLayout::Undefined));
        let sync = next.access(PassRef::current(0, G), Use::image(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_WRITE, ImageLayout::General));
        let barrier = sync.barrier.unwrap();
        assert_eq!(barrier.src.stages, Stages::FRAGMENT_SHADER);
        assert_eq!(barrier.old_layout, Some(ImageLayout::Undefined));
        assert!(next.current_writers().all(|(p, _)| p.index().is_some()));
    }
}
