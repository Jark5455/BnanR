use std::sync::{Arc, Mutex};

use bnan_foundation::executor::Executor;
use bnan_foundation::jobs::Store;
use bnan_platform::gpuapi::api::{BufferCopy, Extent2D, Filter, Format, QueueKind};
use bnan_platform::gpuapi::FRAMES_IN_FLIGHT;

use crate::frame_graph::{BufferDesc, FrameGraph, ImageDesc, Pass, Trigger};

const FRAMES: u64 = 12;

fn headless() -> FrameGraph {
    let gpu = Arc::new(crate::create_device().unwrap());
    FrameGraph::headless(gpu, Executor::new(), Arc::new(Store::new()), Extent2D { width: 64, height: 64 }).unwrap()
}

fn value(frame: u64) -> u32 {
    frame as u32 * 3 + 1
}

fn check(seen: &Mutex<Vec<(u64, u32)>>) {
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len() as u64, FRAMES - FRAMES_IN_FLIGHT as u64);
    for &(frame, got) in seen.iter() {
        assert_eq!(got, value(frame - FRAMES_IN_FLIGHT as u64), "frame {frame} read back the wrong value");
    }
}

fn run(mut graph: FrameGraph) {
    for _ in 0..FRAMES {
        graph.execute().unwrap();
    }
    graph.wait().unwrap();
}

fn read_back(seen: &Arc<Mutex<Vec<(u64, u32)>>>, cx: &crate::frame_graph::PassContext<'_>, readback: crate::frame_graph::BufferId) -> anyhow::Result<()> {
    if cx.frame() >= FRAMES_IN_FLIGHT as u64 {
        let mut bytes = [0u8; 4];
        cx.gpu().read_buffer(cx.buffer(readback).buffer, 0, &mut bytes)?;
        seen.lock().unwrap().push((cx.frame(), u32::from_le_bytes(bytes)));
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn a_write_in_one_pass_is_visible_to_the_next_and_to_the_host() {
    let mut graph = headless();
    let data = graph.buffer("data", BufferDesc::new(4)).unwrap();
    let readback = graph.per_frame_buffer("readback", BufferDesc::new(4).readback()).unwrap();
    graph.add_pass(Pass::new("fill", move |cx| cx.fill(data, value(cx.frame()))));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    graph.add_pass(Pass::new("copy", move |cx| {
        read_back(&log, cx, readback)?;
        cx.copy_buffer(data, readback, &[BufferCopy { src_offset: 0, dst_offset: 0, size: 4 }])
    }));
    run(graph);
    check(&seen);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn hazards_inside_one_pass_get_a_barrier() {
    let mut graph = headless();
    let data = graph.buffer("data", BufferDesc::new(4)).unwrap();
    let readback = graph.per_frame_buffer("readback", BufferDesc::new(4).readback()).unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    graph.add_pass(Pass::new("fill then copy", move |cx| {
        read_back(&log, cx, readback)?;
        cx.fill(data, value(cx.frame()))?;
        cx.copy_buffer(data, readback, &[BufferCopy { src_offset: 0, dst_offset: 0, size: 4 }])
    }));
    run(graph);
    check(&seen);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn a_transfer_queue_write_is_waited_on_by_the_graphics_queue() {
    let mut graph = headless();
    let data = graph.buffer("data", BufferDesc::new(4)).unwrap();
    let readback = graph.per_frame_buffer("readback", BufferDesc::new(4).readback()).unwrap();
    let transfer = graph.add_subgraph("transfer", QueueKind::Transfer).unwrap();
    graph.add_pass_to(transfer, Pass::new("upload", move |cx| cx.fill(data, value(cx.frame()))));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    graph.add_pass(Pass::new("copy", move |cx| {
        read_back(&log, cx, readback)?;
        cx.copy_buffer(data, readback, &[BufferCopy { src_offset: 0, dst_offset: 0, size: 4 }])
    }));
    run(graph);
    check(&seen);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn image_layouts_follow_each_use_across_passes_frames_and_resizes() {
    let mut graph = headless();
    let a = graph.persistent_image("a", ImageDesc::new(Format::R8G8B8A8Unorm)).unwrap();
    let b = graph.image("b", ImageDesc::new(Format::R8G8B8A8Unorm)).unwrap();
    graph.add_pass(Pass::new("a to b", move |cx| cx.blit(a, b, Filter::Nearest)));
    graph.add_pass(Pass::new("b to a", move |cx| cx.blit(b, a, Filter::Nearest)));
    for frame in 0..FRAMES {
        if frame == FRAMES / 2 {
            graph.resize(32, 48).unwrap();
        }
        graph.execute().unwrap();
    }
    graph.wait().unwrap();
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn recording_errors_reach_the_caller() {
    let mut graph = headless();
    graph.add_pass(Pass::new("fails", |_| anyhow::bail!("boom")));
    graph.set_overlap(false);
    let error = graph.execute().unwrap_err();
    assert!(format!("{error:#}").contains("boom"));
}

fn read_latest(seen: &Arc<Mutex<Vec<(u64, u32)>>>, cx: &crate::frame_graph::PassContext<'_>, readback: crate::frame_graph::BufferId) -> anyhow::Result<()> {
    if cx.frame() >= FRAMES_IN_FLIGHT as u64 {
        let mut bytes = [0u8; 4];
        cx.gpu().read_buffer(cx.buffer(readback).buffer, 0, &mut bytes)?;
        seen.lock().unwrap().push((cx.frame() - FRAMES_IN_FLIGHT as u64, u32::from_le_bytes(bytes)));
    }
    Ok(())
}

fn check_free_running(seen: &Mutex<Vec<(u64, u32)>>) {
    let seen = seen.lock().unwrap();
    assert!(!seen.is_empty());
    let mut last = 0;
    for &(frame, got) in seen.iter() {
        assert!(got >= last, "frame {frame} went back from iteration {last} to {got}");
        assert!(got as u64 <= frame + 1, "frame {frame} saw iteration {got} before it was triggered");
        last = got;
    }
    assert!(last > 1, "the subgraph never advanced");
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn a_free_running_subgraph_feeds_later_frames_in_order() {
    let mut graph = headless();
    let data = graph.buffer("data", BufferDesc::new(4)).unwrap();
    let readback = graph.per_frame_buffer("readback", BufferDesc::new(4).readback()).unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    let copy = graph.add_pass(Pass::new("copy", move |cx| {
        read_latest(&log, cx, readback)?;
        cx.copy_buffer(data, readback, &[BufferCopy { src_offset: 0, dst_offset: 0, size: 4 }])
    }));
    let uploads = graph.add_subgraph("uploads", QueueKind::Transfer).unwrap();
    graph.add_pass_to(uploads, Pass::new("upload", move |cx| cx.fill(data, cx.iteration() as u32 + 1)));
    graph.trigger(uploads, Trigger::After(copy)).unwrap();
    for _ in 0..FRAMES * 4 {
        graph.execute().unwrap();
    }
    graph.wait_subgraphs().unwrap();
    check_free_running(&seen);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn a_host_trigger_runs_one_iteration_per_signaled_value() {
    let mut graph = headless();
    let data = graph.buffer("data", BufferDesc::new(4)).unwrap();
    let readback = graph.per_frame_buffer("readback", BufferDesc::new(4).readback()).unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    graph.add_pass(Pass::new("copy", move |cx| {
        read_latest(&log, cx, readback)?;
        cx.copy_buffer(data, readback, &[BufferCopy { src_offset: 0, dst_offset: 0, size: 4 }])
    }));
    let uploads = graph.add_subgraph("uploads", QueueKind::Compute).unwrap();
    graph.add_pass_to(uploads, Pass::new("upload", move |cx| cx.fill(data, cx.iteration() as u32 + 1)));
    let host = graph.host_trigger().unwrap();
    graph.trigger(uploads, Trigger::Host(host.clone())).unwrap();
    for frame in 0..FRAMES * 4 {
        if frame % 3 == 0 {
            let value = host.promise();
            host.signal(value).unwrap();
        }
        graph.execute().unwrap();
    }
    graph.wait_subgraphs().unwrap();
    check_free_running(&seen);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn a_free_running_subgraph_rejects_per_frame_resources() {
    let mut graph = headless();
    let readback = graph.per_frame_buffer("readback", BufferDesc::new(4).readback()).unwrap();
    let uploads = graph.add_subgraph("uploads", QueueKind::Transfer).unwrap();
    graph.add_pass_to(uploads, Pass::new("upload", move |cx| cx.fill(readback, 1)));
    let host = graph.host_trigger().unwrap();
    graph.trigger(uploads, Trigger::Host(host.clone())).unwrap();
    graph.add_pass(Pass::new("idle", |_| Ok(())));
    graph.set_overlap(false);
    graph.execute().unwrap();
    host.signal(host.promise()).unwrap();
    let error = graph.wait_subgraphs().unwrap_err();
    assert!(format!("{error:#}").contains("lives for one frame"), "{error:#}");
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn a_panicking_iteration_fails_the_graph_without_hanging() {
    let mut graph = headless();
    let data = graph.buffer("data", BufferDesc::new(4)).unwrap();
    let uploads = graph.add_subgraph("uploads", QueueKind::Transfer).unwrap();
    graph.add_pass_to(uploads, Pass::new("upload", move |cx| {
        if cx.iteration() == 1 {
            panic!("boom");
        }
        cx.fill(data, 1)
    }));
    let host = graph.host_trigger().unwrap();
    graph.trigger(uploads, Trigger::Host(host.clone())).unwrap();
    graph.add_pass(Pass::new("idle", |_| Ok(())));
    graph.execute().unwrap();
    for _ in 0..3 {
        host.signal(host.promise()).unwrap();
    }
    let error = graph.wait_subgraphs().unwrap_err();
    assert!(format!("{error:#}").contains("boom"), "{error:#}");
    assert!(graph.execute().and_then(|_| graph.wait()).is_err());
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn a_subgraph_triggered_by_the_main_graph_runs_after_each_frame() {
    let mut graph = headless();
    let data = graph.buffer("data", BufferDesc::new(4)).unwrap();
    let readback = graph.per_frame_buffer("readback", BufferDesc::new(4).readback()).unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    graph.add_pass(Pass::new("copy", move |cx| {
        read_latest(&log, cx, readback)?;
        cx.copy_buffer(data, readback, &[BufferCopy { src_offset: 0, dst_offset: 0, size: 4 }])
    }));
    let uploads = graph.add_subgraph("uploads", QueueKind::Compute).unwrap();
    graph.add_pass_to(uploads, Pass::new("upload", move |cx| cx.fill(data, cx.iteration() as u32 + 1)));
    let main = graph.main();
    graph.trigger(uploads, Trigger::Subgraph(main)).unwrap();
    for _ in 0..FRAMES * 4 {
        graph.execute().unwrap();
    }
    graph.wait_subgraphs().unwrap();
    check_free_running(&seen);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn an_unsignaled_host_value_does_not_block_frames() {
    let mut graph = headless();
    let data = graph.buffer("data", BufferDesc::new(4)).unwrap();
    let runs = Arc::new(Mutex::new(0u32));
    let count = runs.clone();
    let uploads = graph.add_subgraph("uploads", QueueKind::Transfer).unwrap();
    graph.add_pass_to(uploads, Pass::new("upload", move |cx| {
        *count.lock().unwrap() += 1;
        cx.fill(data, 1)
    }));
    let host = graph.host_trigger().unwrap();
    graph.trigger(uploads, Trigger::Host(host.clone())).unwrap();
    graph.add_pass(Pass::new("idle", |_| Ok(())));
    let value = host.promise();
    for _ in 0..FRAMES {
        graph.execute().unwrap();
    }
    graph.wait_subgraphs().unwrap();
    assert_eq!(*runs.lock().unwrap(), 0);
    host.signal(value).unwrap();
    for _ in 0..FRAMES {
        graph.execute().unwrap();
    }
    graph.wait_subgraphs().unwrap();
    assert_eq!(*runs.lock().unwrap(), 1);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn trigger_cycles_are_rejected() {
    let mut graph = headless();
    let data = graph.buffer("data", BufferDesc::new(4)).unwrap();
    let a = graph.add_subgraph("a", QueueKind::Compute).unwrap();
    let b = graph.add_subgraph("b", QueueKind::Transfer).unwrap();
    let in_a = graph.add_pass_to(a, Pass::new("a", move |cx| cx.fill(data, 1)));
    let in_b = graph.add_pass_to(b, Pass::new("b", move |cx| cx.fill(data, 2)));
    graph.trigger(a, Trigger::After(in_b)).unwrap();
    assert!(graph.trigger(b, Trigger::After(in_a)).is_err());
    assert!(graph.trigger(a, Trigger::Subgraph(a)).is_err());
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn a_subgraph_that_records_nothing_on_frame_zero_stays_undecided() {
    let mut graph = headless();
    let data = graph.buffer("data", BufferDesc::new(4)).unwrap();
    let readback = graph.per_frame_buffer("readback", BufferDesc::new(4).readback()).unwrap();
    let fill = graph.add_pass(Pass::new("fill", move |cx| cx.fill(data, value(cx.frame()))));
    let late = graph.add_subgraph("late", QueueKind::Transfer).unwrap();
    graph.add_pass_to(late, Pass::new("copy", move |cx| {
        if cx.frame() == 0 {
            return Ok(());
        }
        cx.copy_buffer(data, readback, &[BufferCopy { src_offset: 0, dst_offset: 0, size: 4 }])
    }));
    graph.trigger(late, Trigger::After(fill)).unwrap();
    run(graph);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn an_after_trigger_on_a_free_running_pass_follows_its_iterations() {
    let mut graph = headless();
    let data = graph.buffer("data", BufferDesc::new(4)).unwrap();
    let echo = graph.buffer("echo", BufferDesc::new(4)).unwrap();
    let (produced, consumed) = (Arc::new(Mutex::new(0u32)), Arc::new(Mutex::new(0u32)));
    let (p, c) = (produced.clone(), consumed.clone());
    let producer = graph.add_subgraph("producer", QueueKind::Compute).unwrap();
    let source = graph.add_pass_to(producer, Pass::new("produce", move |cx| {
        *p.lock().unwrap() += 1;
        cx.fill(data, 1)
    }));
    let consumer = graph.add_subgraph("consumer", QueueKind::Transfer).unwrap();
    graph.add_pass_to(consumer, Pass::new("consume", move |cx| {
        *c.lock().unwrap() += 1;
        cx.copy_buffer(data, echo, &[BufferCopy { src_offset: 0, dst_offset: 0, size: 4 }])
    }));
    let host = graph.host_trigger().unwrap();
    graph.trigger(producer, Trigger::Host(host.clone())).unwrap();
    graph.trigger(consumer, Trigger::After(source)).unwrap();
    graph.add_pass(Pass::new("idle", |_| Ok(())));
    for frame in 0..FRAMES {
        if frame % 4 == 0 {
            host.signal(host.promise()).unwrap();
        }
        graph.execute().unwrap();
    }
    graph.wait_subgraphs().unwrap();
    let produced = *produced.lock().unwrap();
    assert_eq!(produced, (FRAMES as u32).div_ceil(4));
    assert_eq!(*consumed.lock().unwrap(), produced);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_EXT_descriptor_heap"]
fn a_first_iteration_waits_for_the_inline_run_of_its_slot() {
    let mut graph = headless();
    let data = graph.buffer("data", BufferDesc::new(4)).unwrap();
    let echo = graph.buffer("echo", BufferDesc::new(4)).unwrap();
    let main = graph.add_pass(Pass::new("main", move |cx| cx.fill(echo, 1)));
    let late = graph.add_subgraph("late", QueueKind::Transfer).unwrap();
    graph.add_pass_to(late, Pass::new("fill", move |cx| match cx.frame() {
        0 => Ok(()),
        _ => cx.fill(data, 1),
    }));
    graph.trigger(late, Trigger::After(main)).unwrap();
    graph.execute().unwrap();
    graph.execute().unwrap();
    graph.wait().unwrap();
    let core = super::lock(&graph.core);
    let sub = &core.subgraphs[late.0];
    assert!(sub.cadence == super::subgraph::Cadence::FreeRunning);
    assert_eq!(sub.iteration, 1);
    assert!(sub.next_value > 0);
    assert_eq!(core.iteration_wait(late.0).1, sub.next_value);
}
