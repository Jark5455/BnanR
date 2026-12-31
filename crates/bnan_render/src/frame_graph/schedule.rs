use bnan_platform::gpuapi::api::{Access, AccessFlags, ImageLayout, QueueKind, Sharing, Stages};

use crate::frame_graph::state::{latest, BarrierSpec, Lane, PassRef, ResourceState, Use};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ResId(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lifetime {
    Transient,
    Persistent,
    PerFrame,
    Swapchain,
    History { partner: ResId },
    Stream,
}

#[derive(Clone, Copy, Debug)]
pub struct ResourceDecl {
    pub lifetime: Lifetime,
    pub initial_layout: Option<ImageLayout>,
    pub sharing: Sharing,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SharingPolicy {
    #[default]
    Mixed,
    Exclusive,
    Concurrent,
}

fn reads_overlap_across_queues(uses: &[(QueueKind, Use)], wraps: bool) -> bool {
    let breaks = |i: usize| {
        let (_, use_) = uses[i];
        let previous = uses[(i + uses.len() - 1) % uses.len()].1;
        use_.writes() || use_.layout != previous.layout
    };
    let Some(start) = (0..uses.len()).find(|&i| breaks(i)) else { return wraps && uses.len() > 1 && uses.iter().any(|(q, _)| *q != uses[0].0) };
    let order: Vec<usize> = match wraps {
        true => (start..uses.len()).chain(0..start).collect(),
        false => (0..uses.len()).collect(),
    };
    let mut readers: Vec<QueueKind> = Vec::new();
    for i in order {
        if breaks(i) && (wraps || i > 0) {
            readers.clear();
        }
        let (queue, use_) = uses[i];
        if !use_.writes() && !readers.contains(&queue) {
            readers.push(queue);
            if readers.len() > 1 {
                return true;
            }
        }
    }
    false
}

pub fn choose_sharing(lifetimes: &[Lifetime], buffers: &[bool], passes: &[PassDecl], policy: SharingPolicy) -> Vec<Sharing> {
    (0..lifetimes.len()).map(|r| {
        let uses: Vec<(QueueKind, Use)> = passes.iter()
            .flat_map(|p| p.uses.iter().filter(|(res, _)| res.0 == r).map(|&(_, u)| (p.lane.family, u)))
            .collect();
        let single_queue = uses.iter().all(|(q, _)| *q == uses[0].0);
        if lifetimes[r] == Lifetime::Swapchain || single_queue {
            return Sharing::Exclusive;
        }
        let wraps = matches!(lifetimes[r], Lifetime::Persistent | Lifetime::History { .. });
        match policy {
            SharingPolicy::Exclusive => Sharing::Exclusive,
            SharingPolicy::Concurrent => Sharing::Concurrent,
            SharingPolicy::Mixed if buffers[r] || reads_overlap_across_queues(&uses, wraps) => Sharing::Concurrent,
            SharingPolicy::Mixed => Sharing::Exclusive,
        }
    }).collect()
}

#[derive(Clone, Debug)]
pub struct PassDecl {
    pub lane: Lane,
    pub uses: Vec<(ResId, Use)>,
    pub stages: Stages,
    pub after: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct TaskDecl {
    pub reads: Vec<ResId>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledPass {
    pub lane: Lane,
    pub acquires: Vec<(ResId, BarrierSpec)>,
    pub barriers: Vec<(ResId, BarrierSpec)>,
    pub post_barriers: Vec<(ResId, BarrierSpec)>,
    pub waits: Vec<(PassRef, Stages)>,
    pub signal: Stages,
    pub acquire: Option<Stages>,
    pub present: Option<Stages>,
    pub work: Stages,
}

impl ScheduledPass {
    fn stages(&self) -> Stages {
        let barriers = self.acquires.iter().chain(&self.barriers).chain(&self.post_barriers);
        barriers.fold(self.work, |stages, (_, b)| stages | b.src.stages | b.dst.stages).difference(Stages::HOST)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledTask {
    pub waits: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Submission {
    pub lane: Lane,
    pub passes: Vec<usize>,
    pub signal: Stages,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameSchedule {
    pub passes: Vec<ScheduledPass>,
    pub tasks: Vec<ScheduledTask>,
    pub submissions: Vec<Submission>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    pub first: FrameSchedule,
    pub steady: FrameSchedule,
}

pub type CrossRelease = (PassRef, ResId, BarrierSpec);

const HOST_READ: Access = Access::new(Stages::HOST, AccessFlags::HOST_READ);

fn initial(decl: &ResourceDecl) -> ResourceState {
    let state = match (decl.lifetime, decl.initial_layout) {
        (Lifetime::Swapchain, _) => ResourceState::image(ImageLayout::Undefined),
        (_, Some(layout)) => ResourceState::image(layout),
        (_, None) => ResourceState::buffer(),
    };
    match decl.sharing {
        Sharing::Exclusive => state,
        Sharing::Concurrent => state.concurrent(),
    }
}

fn begin_frame(resources: &[ResourceDecl], states: &[ResourceState]) -> Vec<ResourceState> {
    resources.iter().enumerate().map(|(r, decl)| match decl.lifetime {
        Lifetime::Transient => states[r].discarded(),
        Lifetime::Persistent | Lifetime::Stream => states[r].clone(),
        Lifetime::PerFrame | Lifetime::Swapchain => initial(decl),
        Lifetime::History { partner } => states[partner.0].clone(),
    }).collect()
}

fn add_wait(pass: &mut ScheduledPass, on: PassRef, stages: Stages) {
    match pass.waits.iter_mut().find(|(p, _)| p.lane == on.lane) {
        Some((p, s)) => {
            *p = latest(*p, on);
            *s |= stages;
        }
        None => pass.waits.push((on, stages)),
    }
}

type Releases = Vec<CrossRelease>;

fn simulate(resources: &[ResourceDecl], passes: &[PassDecl], tasks: &[TaskDecl], states: &mut [ResourceState]) -> (FrameSchedule, Releases) {
    let mut previous_releases = Vec::new();
    let mut out: Vec<ScheduledPass> = passes.iter().map(|p| ScheduledPass {
        lane: p.lane,
        acquires: Vec::new(),
        barriers: Vec::new(),
        post_barriers: Vec::new(),
        waits: Vec::new(),
        signal: Stages::empty(),
        acquire: None,
        present: None,
        work: match p.uses.iter().fold(Stages::empty(), |stages, (_, u)| stages | u.access.stages) {
            stages if stages.is_empty() => p.stages.difference(Stages::HOST),
            stages => stages,
        },
    }).collect();

    for (i, pass) in passes.iter().enumerate() {
        for &j in &pass.after {
            if passes[j].lane != pass.lane && !out[i].work.is_empty() {
                let stages = out[i].work;
                add_wait(&mut out[i], PassRef::current(j, passes[j].lane), stages);
                let work = out[j].work;
                out[j].signal |= work;
            }
        }
        for &(res, use_) in &pass.uses {
            if resources[res.0].lifetime == Lifetime::Stream && use_.writes() {
                states[res.0] = initial(&resources[res.0]);
            }
            let first_swapchain_use = resources[res.0].lifetime == Lifetime::Swapchain && states[res.0].last_current_access().is_none();
            let sync = states[res.0].access(PassRef::current(i, pass.lane), use_);
            for (wait, producer) in sync.waits {
                add_wait(&mut out[i], wait, use_.access.stages);
                if let Some(j) = wait.index() {
                    out[j].signal |= producer;
                }
            }
            if let Some(release) = sync.release {
                match release.by.index() {
                    Some(j) => out[j].post_barriers.push((res, release.barrier)),
                    None => previous_releases.push((release.by, res, release.barrier)),
                }
            }
            if let Some(acquire) = sync.acquire {
                out[i].acquires.push((res, acquire));
            }
            if let Some(mut barrier) = sync.barrier {
                if first_swapchain_use {
                    barrier.src = Access::new(use_.access.stages, AccessFlags::empty());
                }
                out[i].barriers.push((res, barrier));
            }
            if first_swapchain_use {
                out[i].acquire = Some(out[i].acquire.unwrap_or(Stages::empty()) | use_.access.stages);
            }
        }
    }

    let scheduled_tasks = tasks.iter().map(|task| {
        let mut waits = Vec::new();
        for &res in &task.reads {
            assert_eq!(resources[res.0].lifetime, Lifetime::PerFrame, "host tasks read only per-frame resources");
            for (writer, access) in states[res.0].current_writers() {
                let writer = writer.index().unwrap();
                let barrier = BarrierSpec { src: access, dst: HOST_READ, old_layout: None, new_layout: None, transfer: None };
                if !out[writer].post_barriers.contains(&(res, barrier)) {
                    out[writer].post_barriers.push((res, barrier));
                }
                out[writer].signal |= access.stages;
                if !waits.contains(&writer) {
                    waits.push(writer);
                }
            }
        }
        ScheduledTask { waits }
    }).collect();

    for (r, decl) in resources.iter().enumerate() {
        if decl.lifetime != Lifetime::Stream {
            continue;
        }
        let Some(last) = states[r].last_current_access().and_then(|p| p.index()) else { continue };
        let use_ = passes[last].uses.iter().rev().find(|(res, _)| res.0 == r).unwrap().1;
        if !use_.writes() || states[r].layout() == Some(ImageLayout::ShaderReadOnly) {
            continue;
        }
        out[last].post_barriers.push((ResId(r), BarrierSpec {
            src: Access::new(use_.access.stages, use_.access.access.writes_only()),
            dst: Access::new(use_.access.stages, AccessFlags::empty()),
            old_layout: states[r].layout(),
            new_layout: Some(ImageLayout::ShaderReadOnly),
            transfer: None,
        }));
        states[r].handed_off(ImageLayout::ShaderReadOnly);
    }

    for (r, decl) in resources.iter().enumerate() {
        if decl.lifetime != Lifetime::Swapchain {
            continue;
        }
        let Some(last) = states[r].last_current_access() else { continue };
        let last = last.index().unwrap();
        let use_ = passes[last].uses.iter().rev().find(|(res, _)| res.0 == r).unwrap().1;
        out[last].post_barriers.push((ResId(r), BarrierSpec {
            src: use_.access,
            dst: Access::new(use_.access.stages, AccessFlags::empty()),
            old_layout: states[r].layout(),
            new_layout: Some(ImageLayout::Present),
            transfer: None,
        }));
        out[last].present = Some(out[last].present.unwrap_or(Stages::empty()) | use_.access.stages);
    }

    let submissions = batch(&out);
    (FrameSchedule { passes: out, tasks: scheduled_tasks, submissions }, previous_releases)
}

pub fn batch(passes: &[ScheduledPass]) -> Vec<Submission> {
    let mut out: Vec<Submission> = Vec::new();
    for (i, pass) in passes.iter().enumerate() {
        let split = match out.last() {
            None => true,
            Some(current) => {
                let previous = &passes[i - 1];
                current.lane != pass.lane || !pass.waits.is_empty() || pass.acquire.is_some() || !previous.signal.is_empty() || previous.present.is_some()
            }
        };
        if split {
            out.push(Submission { lane: pass.lane, passes: Vec::new(), signal: Stages::empty() });
        }
        let current = out.last_mut().unwrap();
        current.passes.push(i);
        current.signal |= pass.signal;
    }
    signal_lane_work(passes, &mut out);
    out
}

fn signal_lane_work(passes: &[ScheduledPass], submissions: &mut [Submission]) {
    let mut lanes: Vec<Lane> = Vec::new();
    for pass in passes {
        if !lanes.contains(&pass.lane) {
            lanes.push(pass.lane);
        }
    }
    for lane in lanes {
        let work = passes.iter().filter(|p| p.lane == lane).fold(Stages::empty(), |stages, p| stages | p.stages());
        if let Some(last) = submissions.iter_mut().rev().find(|s| s.lane == lane) {
            last.signal |= work;
        }
    }
}

fn frames(resources: &[ResourceDecl], passes: &[PassDecl], tasks: &[TaskDecl], count: usize) -> Vec<FrameSchedule> {
    let mut states: Vec<ResourceState> = resources.iter().map(initial).collect();
    let mut out = Vec::with_capacity(count);
    for frame in 0..count {
        if frame > 0 {
            states = begin_frame(resources, &states);
        }
        let (schedule, releases) = simulate(resources, passes, tasks, &mut states);
        if let Some(previous) = out.last_mut() {
            for (by, res, barrier) in releases {
                let previous: &mut FrameSchedule = previous;
                let pass = passes.iter().rposition(|p| p.lane == by.lane).unwrap();
                previous.passes[pass].signal |= barrier.src.stages;
                previous.passes[pass].post_barriers.push((res, barrier));
            }
        }
        states = states.iter().map(|s| s.seal(|lane| lane.id as u64 + 1)).collect();
        out.push(schedule);
    }
    out
}

pub fn initial_states(resources: &[ResourceDecl]) -> Vec<ResourceState> {
    resources.iter().map(initial).collect()
}

pub fn schedule_batch(resources: &[ResourceDecl], passes: &[PassDecl], tasks: &[TaskDecl], states: &mut Vec<ResourceState>, begin: bool) -> (FrameSchedule, Vec<CrossRelease>) {
    if begin {
        *states = begin_frame(resources, states);
    }
    let (mut schedule, releases) = simulate(resources, passes, tasks, states);
    for submission in &mut schedule.submissions {
        submission.signal = submission.passes.iter().fold(Stages::empty(), |stages, &p| stages | schedule.passes[p].stages());
    }
    signal_lane_work(&schedule.passes, &mut schedule.submissions);
    (schedule, releases)
}

pub fn seal(states: &mut Vec<ResourceState>, resolve: impl Fn(Lane) -> u64) {
    *states = states.iter().map(|s| s.seal(&resolve)).collect();
}

pub fn build(resources: &[ResourceDecl], passes: &[PassDecl], tasks: &[TaskDecl]) -> Schedule {
    let mut frames = frames(resources, passes, tasks, 3);
    frames.pop();
    let mut steady = frames.pop().unwrap();
    let mut first = frames.pop().unwrap();
    for (a, b) in first.passes.iter_mut().zip(&mut steady.passes) {
        let signal = a.signal | b.signal;
        (a.signal, b.signal) = (signal, signal);
    }
    first.submissions = batch(&first.passes);
    steady.submissions = batch(&steady.passes);
    Schedule { first, steady }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: Lane = Lane::new(0, QueueKind::Graphics);
    const C: Lane = Lane::new(1, QueueKind::Compute);
    const T: Lane = Lane::new(2, QueueKind::Transfer);

    fn pass(lane: Lane, uses: Vec<(ResId, Use)>) -> PassDecl {
        let stages = uses.iter().fold(Stages::empty(), |s, (_, u)| s | u.access.stages).difference(Stages::HOST);
        PassDecl { lane, uses, stages, after: Vec::new() }
    }

    const LOD_POOL: ResId = ResId(0);
    const FEEDBACK: ResId = ResId(1);
    const DEPTH: ResId = ResId(2);
    const BACKBUFFER: ResId = ResId(3);

    fn streaming_frame() -> (Vec<ResourceDecl>, Vec<PassDecl>, Vec<TaskDecl>) {
        let resources = vec![
            ResourceDecl { lifetime: Lifetime::Persistent, initial_layout: None, sharing: Sharing::Exclusive },
            ResourceDecl { lifetime: Lifetime::PerFrame, initial_layout: None, sharing: Sharing::Exclusive },
            ResourceDecl { lifetime: Lifetime::Transient, initial_layout: Some(ImageLayout::Undefined), sharing: Sharing::Exclusive },
            ResourceDecl { lifetime: Lifetime::Swapchain, initial_layout: Some(ImageLayout::Undefined), sharing: Sharing::Exclusive },
        ];
        let passes = vec![
            pass(T, vec![(LOD_POOL, Use::buffer(Stages::COPY, AccessFlags::TRANSFER_WRITE).disjoint())]),
            pass(G, vec![
                (LOD_POOL, Use::buffer(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_READ)),
                (FEEDBACK, Use::buffer(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_WRITE)),
            ]),
            pass(G, vec![
                (LOD_POOL, Use::buffer(Stages::MESH_SHADER, AccessFlags::SHADER_STORAGE_READ)),
                (DEPTH, Use::image(Stages::EARLY_FRAGMENT_TESTS | Stages::LATE_FRAGMENT_TESTS, AccessFlags::DEPTH_STENCIL_WRITE, ImageLayout::DepthStencilAttachment)),
            ]),
            pass(G, vec![
                (DEPTH, Use::image(Stages::FRAGMENT_SHADER, AccessFlags::SHADER_SAMPLED_READ, ImageLayout::ShaderReadOnly)),
                (BACKBUFFER, Use::image(Stages::COLOR_ATTACHMENT_OUTPUT, AccessFlags::COLOR_ATTACHMENT_WRITE, ImageLayout::ColorAttachment)),
            ]),
        ];
        let tasks = vec![TaskDecl { reads: vec![FEEDBACK] }];
        (resources, passes, tasks)
    }

    #[test]
    fn upload_never_waits_on_the_previous_frame_but_traversal_waits_on_upload() {
        let (r, p, t) = streaming_frame();
        let s = build(&r, &p, &t);
        assert!(s.steady.passes[0].waits.is_empty());
        assert!(s.steady.passes[0].barriers.is_empty());
        assert_eq!(s.steady.passes[1].waits, vec![(PassRef::current(0, T), Stages::COMPUTE_SHADER)]);
        assert_eq!(s.steady.passes[0].signal, Stages::COPY);
    }

    #[test]
    fn host_task_waits_on_the_feedback_writer_after_a_host_barrier() {
        let (r, p, t) = streaming_frame();
        let s = build(&r, &p, &t);
        assert_eq!(s.steady.tasks, vec![ScheduledTask { waits: vec![1] }]);
        let traversal = &s.steady.passes[1];
        assert_eq!(traversal.signal, Stages::COMPUTE_SHADER);
        assert_eq!(traversal.post_barriers, vec![(FEEDBACK, BarrierSpec {
            src: Access::new(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_WRITE),
            dst: HOST_READ,
            old_layout: None,
            new_layout: None,
            transfer: None,
        })]);
    }

    #[test]
    fn transient_depth_waits_for_last_frames_reader_only_in_steady_state() {
        let (r, p, t) = streaming_frame();
        let s = build(&r, &p, &t);
        let depth = |f: &FrameSchedule| f.passes[2].barriers.iter().find(|(res, _)| *res == DEPTH).unwrap().1;
        assert_eq!(depth(&s.first).src, Access::NONE);
        assert_eq!(depth(&s.steady).src.stages, Stages::FRAGMENT_SHADER);
        assert_eq!(depth(&s.steady).old_layout, Some(ImageLayout::Undefined));
    }

    #[test]
    fn swapchain_is_acquired_at_first_use_and_presented_after_last() {
        let (r, p, t) = streaming_frame();
        let s = build(&r, &p, &t);
        let lighting = &s.steady.passes[3];
        assert_eq!(lighting.acquire, Some(Stages::COLOR_ATTACHMENT_OUTPUT));
        assert_eq!(lighting.present, Some(Stages::COLOR_ATTACHMENT_OUTPUT));
        let present = lighting.post_barriers.iter().find(|(res, _)| *res == BACKBUFFER).unwrap().1;
        assert_eq!((present.old_layout, present.new_layout), (Some(ImageLayout::ColorAttachment), Some(ImageLayout::Present)));
        assert_eq!(present.dst, Access::new(Stages::COLOR_ATTACHMENT_OUTPUT, AccessFlags::empty()));
        let to_color = lighting.barriers.iter().find(|(res, _)| *res == BACKBUFFER).unwrap().1;
        assert_eq!(to_color.old_layout, Some(ImageLayout::Undefined));
        assert_eq!(to_color.src, Access::new(Stages::COLOR_ATTACHMENT_OUTPUT, AccessFlags::empty()));
    }

    #[test]
    fn submissions_split_at_queue_changes_waits_signals_and_acquire() {
        let (r, p, t) = streaming_frame();
        let s = build(&r, &p, &t);
        let shape: Vec<(Lane, Vec<usize>)> = s.steady.submissions.iter().map(|s| (s.lane, s.passes.clone())).collect();
        assert_eq!(shape, vec![(T, vec![0]), (G, vec![1]), (G, vec![2]), (G, vec![3])]);
    }

    #[test]
    fn submissions_signal_only_what_waiters_and_frame_retirement_need() {
        let (r, p, t) = streaming_frame();
        let s = build(&r, &p, &t);
        let signals: Vec<Stages> = s.steady.submissions.iter().map(|s| s.signal).collect();
        let graphics_work = Stages::COMPUTE_SHADER | Stages::MESH_SHADER | Stages::EARLY_FRAGMENT_TESTS
            | Stages::LATE_FRAGMENT_TESTS | Stages::FRAGMENT_SHADER | Stages::COLOR_ATTACHMENT_OUTPUT;
        assert_eq!(signals, vec![Stages::COPY, Stages::COMPUTE_SHADER, Stages::empty(), graphics_work]);
    }

    #[test]
    fn steady_state_converges_after_one_frame() {
        let (r, p, t) = streaming_frame();
        let f = frames(&r, &p, &t, 5);
        assert_eq!(f[1], f[2]);
        assert_eq!(f[2], f[3]);
    }

    #[test]
    fn history_reads_last_frames_write_and_writes_after_last_frames_read() {
        let (current, previous) = (ResId(0), ResId(1));
        let resources = vec![
            ResourceDecl { lifetime: Lifetime::History { partner: previous }, initial_layout: Some(ImageLayout::Undefined), sharing: Sharing::Exclusive },
            ResourceDecl { lifetime: Lifetime::History { partner: current }, initial_layout: Some(ImageLayout::Undefined), sharing: Sharing::Exclusive },
        ];
        let write = Use::image(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_WRITE, ImageLayout::General);
        let read = Use::image(Stages::COMPUTE_SHADER, AccessFlags::SHADER_SAMPLED_READ, ImageLayout::ShaderReadOnly);
        let passes = vec![
            pass(G, vec![(previous, read)]),
            pass(G, vec![(current, write)]),
        ];
        let s = build(&resources, &passes, &[]);
        let read_barrier = s.steady.passes[0].barriers[0].1;
        assert_eq!(read_barrier.src, write.access);
        assert_eq!((read_barrier.old_layout, read_barrier.new_layout), (Some(ImageLayout::General), Some(ImageLayout::ShaderReadOnly)));
        let write_barrier = s.steady.passes[1].barriers[0].1;
        assert_eq!(write_barrier.src.stages, Stages::COMPUTE_SHADER);
        assert_eq!((write_barrier.old_layout, write_barrier.new_layout), (Some(ImageLayout::ShaderReadOnly), Some(ImageLayout::General)));
        let f = frames(&resources, &passes, &[], 5);
        assert_eq!(f[2], f[3]);
    }

    #[test]
    fn ownership_returns_through_a_release_in_the_previous_frame() {
        let image = ResId(0);
        let resources = vec![ResourceDecl { lifetime: Lifetime::Persistent, initial_layout: Some(ImageLayout::Undefined), sharing: Sharing::Exclusive }];
        let passes = vec![
            pass(C, vec![(image, Use::image(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_WRITE, ImageLayout::General))]),
            pass(G, vec![(image, Use::image(Stages::FRAGMENT_SHADER, AccessFlags::SHADER_SAMPLED_READ, ImageLayout::ShaderReadOnly))]),
        ];
        let s = build(&resources, &passes, &[]);
        let to_graphics = |f: &FrameSchedule| f.passes[0].post_barriers.iter().any(|(_, b)| b.transfer == Some((C.family, G.family)));
        let to_compute = |f: &FrameSchedule| f.passes[1].post_barriers.iter().any(|(_, b)| b.transfer == Some((G.family, C.family)));
        assert!(to_graphics(&s.first) && to_graphics(&s.steady));
        assert!(to_compute(&s.first) && to_compute(&s.steady));
        assert!(s.first.passes[0].acquires.is_empty());
        assert_eq!(s.steady.passes[0].acquires[0].1.transfer, Some((G.family, C.family)));
        assert_eq!(s.steady.passes[0].waits, vec![(PassRef::done(G.id as u64 + 1, G), Stages::COMPUTE_SHADER)]);
        assert_eq!(s.steady.passes[1].acquires[0].1.transfer, Some((C.family, G.family)));
        assert_eq!((s.first.passes[1].signal, s.steady.passes[1].signal), (Stages::FRAGMENT_SHADER, Stages::FRAGMENT_SHADER));
    }

    fn decl_uses(lane: Lane, uses: &[Use]) -> Vec<PassDecl> {
        uses.iter().map(|&u| pass(lane, vec![(ResId(0), u)])).collect()
    }

    #[test]
    fn mixed_policy_picks_concurrent_only_for_overlapping_cross_queue_reads_and_buffers() {
        let write = Use::image(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_WRITE, ImageLayout::General);
        let read = Use::image(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_READ, ImageLayout::General);
        let sampled = Use::image(Stages::FRAGMENT_SHADER, AccessFlags::SHADER_SAMPLED_READ, ImageLayout::ShaderReadOnly);
        let pick = |passes: Vec<PassDecl>, lifetime, buffer| choose_sharing(&[lifetime], &[buffer], &passes, SharingPolicy::Mixed)[0];

        let one_queue = [decl_uses(G, &[write, read]), decl_uses(G, &[read])].concat();
        assert_eq!(pick(one_queue, Lifetime::Transient, false), Sharing::Exclusive);

        let handoff = [decl_uses(C, &[write]), decl_uses(G, &[sampled])].concat();
        assert_eq!(pick(handoff.clone(), Lifetime::Persistent, false), Sharing::Exclusive);
        assert_eq!(pick(handoff, Lifetime::Persistent, true), Sharing::Concurrent);

        let shared_reads = [decl_uses(G, &[write, read]), decl_uses(C, &[read])].concat();
        assert_eq!(pick(shared_reads, Lifetime::Transient, false), Sharing::Concurrent);

        let relayout = [decl_uses(G, &[write, read]), decl_uses(C, &[sampled])].concat();
        assert_eq!(pick(relayout, Lifetime::Transient, false), Sharing::Exclusive);

        let across_frames = [decl_uses(C, &[read]), decl_uses(G, &[write, read])].concat();
        assert_eq!(pick(across_frames.clone(), Lifetime::Persistent, false), Sharing::Concurrent);
        assert_eq!(pick(across_frames, Lifetime::Transient, false), Sharing::Exclusive);
    }

    #[test]
    fn policy_overrides_cross_queue_choice_but_never_the_swapchain() {
        let passes = [decl_uses(C, &[Use::buffer(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_WRITE)]), decl_uses(G, &[Use::buffer(Stages::FRAGMENT_SHADER, AccessFlags::SHADER_STORAGE_READ)])].concat();
        assert_eq!(choose_sharing(&[Lifetime::Persistent], &[true], &passes, SharingPolicy::Exclusive), vec![Sharing::Exclusive]);
        assert_eq!(choose_sharing(&[Lifetime::Swapchain], &[false], &passes, SharingPolicy::Concurrent), vec![Sharing::Exclusive]);
    }

    #[test]
    fn concurrent_resources_schedule_without_ownership_transfers() {
        let resources = vec![ResourceDecl { lifetime: Lifetime::Persistent, initial_layout: Some(ImageLayout::Undefined), sharing: Sharing::Concurrent }];
        let passes = vec![
            pass(C, vec![(ResId(0), Use::image(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_WRITE, ImageLayout::General))]),
            pass(G, vec![(ResId(0), Use::image(Stages::FRAGMENT_SHADER, AccessFlags::SHADER_STORAGE_READ, ImageLayout::General))]),
        ];
        let s = build(&resources, &passes, &[]);
        assert!(s.steady.passes.iter().all(|p| p.acquires.is_empty() && p.post_barriers.is_empty()));
        assert_eq!(s.steady.passes[1].waits, vec![(PassRef::current(0, C), Stages::FRAGMENT_SHADER)]);
    }

    #[test]
    fn first_frame_signals_whatever_the_steady_state_waits_on() {
        let resources = vec![ResourceDecl { lifetime: Lifetime::Persistent, initial_layout: None, sharing: Sharing::Exclusive }];
        let passes = vec![
            pass(G, vec![(ResId(0), Use::buffer(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_READ))]),
            pass(T, vec![(ResId(0), Use::buffer(Stages::COPY, AccessFlags::TRANSFER_WRITE))]),
        ];
        let s = build(&resources, &passes, &[]);
        assert_eq!(s.steady.passes[0].waits, vec![(PassRef::done(T.id as u64 + 1, T), Stages::COMPUTE_SHADER)]);
        assert_eq!(s.steady.passes[1].waits, vec![(PassRef::current(0, G), Stages::COPY)]);
        assert_eq!(s.first.passes[1].signal, Stages::COPY);
    }

    #[test]
    fn an_exclusive_resource_from_an_earlier_batch_is_released_on_its_old_lane() {
        let resources = vec![ResourceDecl { lifetime: Lifetime::Persistent, initial_layout: Some(ImageLayout::Undefined), sharing: Sharing::Exclusive }];
        let mut states = initial_states(&resources);
        let write = pass(C, vec![(ResId(0), Use::image(Stages::COMPUTE_SHADER, AccessFlags::SHADER_STORAGE_WRITE, ImageLayout::General))]);
        let (_, releases) = schedule_batch(&resources, &[write], &[], &mut states, false);
        assert!(releases.is_empty());
        seal(&mut states, |_| 5);
        let read = pass(G, vec![(ResId(0), Use::image(Stages::FRAGMENT_SHADER, AccessFlags::SHADER_SAMPLED_READ, ImageLayout::ShaderReadOnly))]);
        let (s, releases) = schedule_batch(&resources, &[read], &[], &mut states, false);
        assert_eq!(releases.len(), 1);
        assert_eq!(releases[0].0, PassRef::done(5, C));
        assert_eq!(releases[0].2.transfer, Some((C.family, G.family)));
        assert_eq!((releases[0].2.old_layout, releases[0].2.new_layout), (Some(ImageLayout::General), Some(ImageLayout::General)));
        assert_eq!(s.passes[0].acquires[0].1.transfer, Some((C.family, G.family)));
        assert_eq!(s.passes[0].barriers[0].1.new_layout, Some(ImageLayout::ShaderReadOnly));
        assert!(s.passes[0].waits.iter().all(|(p, _)| *p == PassRef::done(5, C)));
    }

    #[test]
    fn a_stream_leaves_its_writer_sampled_and_resets_for_the_next_writer() {
        let resources = vec![ResourceDecl { lifetime: Lifetime::Stream, initial_layout: Some(ImageLayout::Undefined), sharing: Sharing::Concurrent }];
        let mut states = initial_states(&resources);
        let writer = pass(T, vec![(ResId(0), Use::image(Stages::COPY, AccessFlags::TRANSFER_WRITE, ImageLayout::TransferDst))]);
        let (s, _) = schedule_batch(&resources, &[writer.clone()], &[], &mut states, false);
        let handoff = s.passes[0].post_barriers[0].1;
        assert_eq!((handoff.old_layout, handoff.new_layout), (Some(ImageLayout::TransferDst), Some(ImageLayout::ShaderReadOnly)));
        assert_eq!(handoff.dst, Access::new(Stages::COPY, AccessFlags::empty()));
        seal(&mut states, |_| 9);
        let reader = pass(G, vec![(ResId(0), Use::image(Stages::FRAGMENT_SHADER, AccessFlags::SHADER_SAMPLED_READ, ImageLayout::ShaderReadOnly))]);
        let (s, _) = schedule_batch(&resources, &[reader], &[], &mut states, true);
        assert!(s.passes[0].barriers.is_empty());
        assert_eq!(s.passes[0].waits, vec![(PassRef::done(9, T), Stages::FRAGMENT_SHADER)]);
        seal(&mut states, |_| 10);
        let (s, _) = schedule_batch(&resources, &[writer], &[], &mut states, false);
        assert_eq!(s.passes[0].barriers[0].1.old_layout, Some(ImageLayout::Undefined));
        assert!(s.passes[0].waits.is_empty());
    }

    #[test]
    fn a_trigger_edge_waits_on_the_trigger_pass_across_lanes() {
        let resources = vec![ResourceDecl { lifetime: Lifetime::Persistent, initial_layout: None, sharing: Sharing::Concurrent }];
        let mut states = initial_states(&resources);
        let main = pass(G, vec![(ResId(0), Use::buffer(Stages::FRAGMENT_SHADER, AccessFlags::SHADER_STORAGE_READ))]);
        let mut upload = pass(T, vec![]);
        upload.uses.push((ResId(0), Use::buffer(Stages::COPY, AccessFlags::TRANSFER_WRITE).disjoint()));
        upload.after.push(0);
        let (s, _) = schedule_batch(&resources, &[main, upload], &[], &mut states, false);
        assert_eq!(s.passes[1].waits, vec![(PassRef::current(0, G), Stages::COPY)]);
        assert!(s.passes[0].signal.contains(Stages::FRAGMENT_SHADER));
    }
}
