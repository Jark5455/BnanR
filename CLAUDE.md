# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Comments

You have been banned from writing comments. You are not allowed to write comments. either with `//` or `/* */` or `///`.

## Workspace layout

One Cargo workspace (root `Cargo.toml`), one `Cargo.lock`, one `target/`. External dep versions live in `[workspace.dependencies]`; members use `dep.workspace = true`.

- **`crates/bnan_{foundation,platform,resource,render,scene}`** — the engine layers (see architecture). Each crate depends only on the layers below it, so the compiler enforces layering.
- **`/`** — `BnanR` facade (`src/BnanR/lib.rs`: `pub use bnan_render as render; …`) plus sample binaries (`BnanR-Meshlet-Sample`, `BnanR-Raytracing-Sample`), `tests/`, the `math_bench` Criterion bench and `build.rs`. Edition 2024.
- **`bnan_derive/`** — proc-macro crate: `#[derive(Component)]`, `#[derive(Randomizable)]`. Expands to `::bnan_foundation::…` paths, so the use site MUST depend on `bnan_foundation`.
- **`bnan_pkg/`** — `BnanPKG` CLI for building/inspecting `.bpk` archives. Depends on `bnan_foundation` + `bnan_resource` only. Edits go through `BpkWriter::from_toc` + `write_bpk` on a compio main. Subcommands: `create`, `list`, `add`, `read`, `remove`, `merge-scenes`, `recompress` (legacy zstd payloads → chunked lz4hc); `add-mesh`, `add-image`, `add-meshlet-mesh` are deprecated stubs that bail telling you to use `add` (which auto-detects).

`*.bpk` files are tracked via Git LFS (see `.gitattributes`).

## Build / run / test

```
cargo build --workspace --all-targets             # everything
cargo build --bin BnanR-Meshlet-Sample
cargo test --workspace
cargo test -p bnan_foundation                     # one layer
cargo bench --bench math_bench                    # Criterion math benches
cargo bench --bench math_bench -- 'Vec3 Dot'      # single bench filter
cargo run -p bnan_pkg -- <subcommand> ...
```

Local builds link the system SDL3. CI passes `--features bundled-sdl3`, which builds SDL3 from source and links it statically. Test workflow changes with `act` (Ubuntu job only).

### build.rs (`build/main.rs`)

Runs on every parent build:

1. **`build/shaders.rs`** — globs `src/BnanR-Sample-Shaders/**/*.{vert,frag,comp,mesh,task}`, compiles via `shaderc` to SPIR-V 1.6 / Vulkan 1.3, emits to `target/{profile}/build/BnanR-Sample-Shaders/<name>.<ext>.spv`; the samples load from `<exe dir>/build/`. The output dir is the `build` ancestor of `OUT_DIR` (`build_dir()`), so new cargo build-dir layouts keep working. Adding a new shader extension requires extending the `match ext` table.
2. **`build/assets.rs`** — copies `src/**/*.bpk` to the same `build/` dir.

## High-level architecture

`BnanR` is a Vulkan 1.3 renderer + ECS + asset pipeline, organized as the Khronos layered model. Layers (bottom → top) are crates under `crates/`, re-exported by the `BnanR` facade. A layer MAY use any layer below it and MUST NOT use a layer above it.

### `bnan_foundation` — shared by every layer
- `math.rs` — hand-rolled SIMD `Vec3` / `Vec4` / `Mat3` / `Mat4` (`std::arch::x86_64`, gated on `sse`/`avx`/`avx512f`). Benchmarked in `benches/math_bench.rs`. **Don't replace with `cgmath` for hot-path math**; `cgmath` is still used for convenience APIs.
- `rand.rs` — `Rand` PRNG + `Randomizable` (`#[derive(Randomizable)]` from `bnan_derive`).
- `executor/` — the process's one work-stealing pool (`Executor::new()`, cores−2 threads), created first in `main` and passed down. Priorities `Frame` > `Background`. `run(priority, f)` fire-and-forget; `spawn(priority, fut) -> Task<T>` (poll `try_take`, never block the render thread); `cpu(f)` = Background closure as a `Task`.
- `jobs/` — job graph. `JobGraphBuilder` declares `Job`s with reads/writes on `FrameRes<T>` (per frame slot) and `Store` `Res<T>` keys; edges come from declaration order, Store keys also order across frames. Compiled once; `kick_with(frame, ..)` starts a slot; gates are opened externally; `latest(res)` reads the newest finished value. `Store::get_mut` from the main thread waits for running job users.
- `pool.rs` — generational slot pool, epoch-retired.
- `sparse_set.rs`, `sync.rs` (`ArcMut<T> = Arc<Mutex<T>>`, `make_arcmut`).
- `ecs/` — sparse-set ECS. `World` serializes each storage by registered type name; **a component type not registered via `registry::register_component` is silently dropped on save**. Use `#[derive(Component)]`.

### `bnan_platform` — OS + GPU API abstraction
- `window.rs` — SDL3 window. `poll_events() -> Vec<WindowEvent>`; the app dispatches events (resize → swapchain, then render graph, then camera). `is_key_down(Key)`.
- `input.rs` — `Key` enum. SDL scancodes MUST NOT leak above `platform`.
- `gpuapi/` — graphics API abstraction in three parts:
  - `api/` — the only types upper layers MUST use: handles, `Format`, descs, `Stages`/`AccessFlags` barriers, `ResourceDescriptor`/`ShaderBinding`, `TimelinePoint`, swapchain.
  - `frontend/` — `Device<B>` / `CommandList<B>`: handle pools, deferred destruction (`begin_frame` / `retire_frames`), descriptor heaps (one CPU master + one GPU copy per frame in flight). Aliases `gpuapi::Device` / `gpuapi::CommandList` pick the backend via cargo feature `vulkan`; `gpuapi::create_device()` creates one.
  - `backend/` — crate-private. `trait Backend` + `backend/vulkan`: `backend.rs` implements the trait by delegating to one file per resource — `buffer.rs` (`BnanBuffer`), `image.rs` (`BnanImage` incl. 3D volumes, `AttachmentView` = real `vk::ImageView` for rendering, `DescriptorImageInfo` = view create-info for heap writes), `pipeline.rs` (`BnanPipeline`), `memory_pool.rs`, `swapchain.rs`, `command_pool.rs`; `gpu_device.rs` (`VulkanDevice`) wraps `device.rs` (`BnanDevice`); `convert.rs` maps api types. Descriptors use VK_EXT_descriptor_heap via TEMP hand-written bindings in `descriptor_heap_ext.rs` (ash 0.38 lacks them; ash master breaks vk-mem). Existing GLSL `set`/`binding` decls are mapped per pipeline; push data replaces push constants. Buffers with UNIFORM/STORAGE usage always get device-address usage (heap descriptors are written from addresses).
  - GPU tests: `cargo test -p bnan_platform -- --ignored` (serialized by `GPU_TEST_LOCK`).

### `bnan_resource` — CPU-side asset data, no GPU
- `bpk/` — `.bpk` format, sans-IO: magic `BPK\0` v1, a depth-first table of contents (`BpkNode::{File { offset, size }, Directory}`), then payloads in the same order, so a directory's files are contiguous. Typed headers via `serde + bincode` (`BpkImageHeader`, `BpkBufferHeader`, `BpkSceneHeader { world, .. }`, cluster-LOD headers).
  - `format.rs`: headers, `parse_toc(bytes)` (`NeedMore` until complete), `BpkToc` (`span(paths)`, `contains`, `scene_roots`, `entries`).
  - `source.rs`: `BpkSpan` = a contiguous range of the archive; `file(path) -> &[u8]` plus `load_*` decoders. Decoders MUST run on executor Background work, never on the render thread.
  - `codec.rs`: payloads are `BPKC` blobs = lz4hc-9 in independent 256 KiB chunks, decoded in parallel (cuts mip p99 ~8x vs one zstd frame). Legacy zstd frames still decode.
  - `writer.rs`: `BpkWriter` (`new`, `from_toc`, `add_*`, `remove`) → `layout()` = header bytes + chunks (new bytes, or ranges copied from the source archive).
- `io.rs` — `BpkReader::open` maps the archive once (one fd). `span(paths)` issues `madvise(WILLNEED)` for the range (random-access p99 halves vs plain faults) and returns a `BpkSpan`. `write_bpk(writer, source, path)` writes `<path>.bpk.tmp` then renames over `path`, so editing in place is safe even while mapped.
- `mesh.rs` (`Vertex`), `clod_shaderio.rs` (cluster-LOD structs shared with `clod_shaderio.glsl`), `sdf.rs` (baked SDF descs/storage).

### `bnan_render` — GPU residency + frame graph
- `context.rs` — `Context`: the app's one entry point. Owns window, executor, `Store`, `FrameGraph`. Systems register resources here (`ctx.system(|ctx| ..) -> Res<T>`; buffers created inside are owned by that system). `on_event`/`on_key`/`on_frame` callbacks run on the main thread between frames. `load(fut)` runs startup work on the executor while pumping the window. `run()` = loop { pump; execute }.
- `frame_graph/` — `FrameGraph` on gpuapi. Accesses are NOT declared: `Pass::new(name, |cx| ..)` records, and `cx.read(x)` / `cx.write(x)` mark resources live for every later shader action in the pass.
  - Stages are inferred: dispatch → compute; draws → the bound pipeline's stages (`Device::pipeline_stages`); `cx.fill/update/copy_buffer/blit` → transfer. Intra-pass hazards get inline barriers; a barrier needed inside `cx.render(..)` is an error.
  - `cx.write(Res<T>)` → `&mut T` and marks the system's owned buffers written. Passes record serially under one lock. A pass that records no command is dropped. A pass's stages = its uses' stages, else its recorded actions' stages.
  - There is no raw command list. Every command goes through a tracked `PassContext` call: `dispatch*`, `draw*`, `render`, `fill`/`fill_range`/`update`/`copy_buffer`/`blit`, `copy_buffer_to_image(stream, staging, image, ..)` (image MUST be in the stream's set for this slot), `copy_into(set, staging, dst, ..)`, `copy_image_to_buffer`, timestamps. Staging sources are host-written before submit and need no barrier. Stream providers MUST NOT take locks a pass holds (pools publish a per-slot image snapshot).
  - Subgraphs (`subgraph.rs`): `add_subgraph(name, QueueKind)` → own lane, timeline, allocators, iteration counter; `add_pass` = main subgraph (graphics), `add_pass_to(sub, ..)` / `ctx.subgraph(sub).add_pass(..)`. Several subgraphs MAY share one family's `VkQueue`.
    - Trigger = a timeline point: `Trigger::After(PassId)`, `Trigger::Subgraph(id)` (`graph.main()` = after every frame), `Trigger::Host(HostTrigger)` (`promise()` reserves a value; `signal(v)` signals it from the CPU and kicks one iteration per value up to `v`, so an unsignaled promise never blocks frames). One trigger per subgraph; cycles are rejected.
    - Cadence is inferred, never declared. No trigger → frame-locked (interleaved in `add_pass` order). `After(p)` on a frame-locked pass → the first frame that keeps one of its passes runs it after `p`; it stays frame-locked if it touched a per-frame/transient/history/swapchain resource, else it goes free-running. Host/subgraph triggers, and `After` on a free-running pass, are always free-running and MUST NOT touch per-frame resources (error).
    - Any batch error or panic poisons the graph: the kicker closes and every later frame/iteration fails, so no batch consumes a failed batch's side effects.
    - Free-running iterations record on Background work. They are attributed to the latest main frame, so `execute()` for that slot waits them too. Consumers wait the newest submitted iteration (`At::Done`), never a future one. `cx.frame()` = first main frame that can see the iteration; `cx.slot()` = iteration % FIF; `cx.completed_frame()` = newest main frame done on every queue.
  - `schedule.rs::schedule_batch` runs per batch (main frame or iteration) on the recorded `PassDecl`s with persisted `ResourceState`s → barriers, QFOT, timeline waits. After submit, `seal` turns batch-local pass refs into timeline values. An EXCLUSIVE resource whose owner is another batch's lane gets a graph-recorded release submission on that lane. Buffers CONCURRENT, images EXCLUSIVE, `image_stream` CONCURRENT; image usage inferred from format features.
  - `image_stream` (Lifetime::Stream): each writing pass starts from fresh images; the writer leaves them `ShaderReadOnly`, so readers in later batches only wait. Resize keeps stream, buffer and fixed-size image states; only resized images reset.
  - Resources: `image`/`persistent_image`/`history_image`, `buffer`/`per_frame_buffer` (`BufferDesc::new(size).upload()/.readback()/.uniform()`), `import_buffer`, `buffer_set`, `image_stream`. All MUST be added before the first frame.
  - Frame = one Priority::Frame task: record all frame-locked passes, schedule, submit, present, kick `After` triggers. `execute()` waits the previous task + this slot's timelines. Readback per-frame buffers read in a pass hold frame N−FIF's data.
- `streaming.rs`, `mesh_streaming.rs`, `texture.rs` — GPU upload/residency for cluster groups and texture tiers.
  - All work runs on the one `Executor` passed into `FrameGraph::new`/`headless` and the streams. Stream loads are plain Background closures (mmap IO is synchronous).
  - Pools are keyed on main frames, not their own epochs: `prepare(slot, cx.frame(), cx.completed_frame())`. A retired object is freed once `completed_frame >= observed + retire_delay` (last frame that can reference it). Patches are published to `take_patches`, not per slot. The sample's uploads are a free-running transfer subgraph triggered after lighting; feedback + texture rebinds stay in a main pass.
  - Mesh groups load lazily: `BnanMeshGroupStream` runs a `GroupLoader` closure per requested group: `span` then `decode`. Only pinned coarsest groups and finest-LOD SDFs load at startup.
  - Texture tiers: one span per tier, decoded straight into ring staging on Background work. `decode_coarsest` decodes every base mip concurrently at startup; `build_initial` only stages and returns a `BnanTextureSeed`, which the sample's first main pass records into the texture stream (slot 0 publishes the seed images).
  - Screenshots are a graph-internal last pass: tracked backbuffer copy into a per-frame readback buffer (resized with the swapchain), saved after the frame's timelines complete.

### `bnan_scene`
- `camera.rs` — `BnanCamera` (data + projection only; no input). Fly-camera input lives in the sample's `CameraController`.

### Samples (application layer)
`src/BnanR-Meshlet-Raster-Sample/` (bin `BnanR-Meshlet-Sample`): `main.rs` = `Context::new` → systems (`FlyCamera`, clod, material, sdf_ao, hbao) → `ctx.add_pass(..)` in order → `ctx.run()`. Each system is `new(ctx) -> Result<Res<Self>>` plus pass constructors. Features are slated to move into `bnan_render`.

`bnan_pkg/src/importer.rs` does format detection + asset-importer / `meshopt` / `exr` / `image` import; `clusterlod.rs` builds the cluster LOD hierarchy. `bcn.rs` encodes material textures (`intel_tex_2`):
- diffuse: BC7_SRGB, mips filtered in linear space.
- normal: BC5 XY, renormalized per mip; the shader rebuilds Z.
- rough/metal: one BC5 (R = roughness, G = metallic). A glTF metallicRoughness map supplies G/B; separate maps supply R. A missing channel is roughness 1 / metallic 0. `bnan_pkg` uses `foundation` + `resource` only.

## Conventions to know

- Engine objects are passed around as `ArcMut<T>`; lock at the use site and drop the guard before calling into another locked object.
- Anyhow everywhere. There's a `// TODO replace anyhow with thiserror` in `bnan_render/src/lib.rs` — flag rather than partially migrate.
- `#![allow(dead_code)] #![allow(unused_variables)]` is set at `bnan_render/src/lib.rs` and `bnan_platform/src/gpuapi/mod.rs` — don't rely on dead-code warnings there.
- Files / paths use the unconventional `BnanR` (capitalized) directory names; preserve casing when adding to them.
