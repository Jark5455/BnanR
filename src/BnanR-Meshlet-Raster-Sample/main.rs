mod camera_controller;
mod clod_system;
mod game_object;
mod gdf_system;
mod hbao_system;
mod material_system;
mod sdf_ao_system;

use anyhow::Result;

use BnanR::platform::gpuapi::api::QueueKind;
use BnanR::platform::input::Key;
use BnanR::render::context::Context;
use BnanR::render::frame_graph::Trigger;

use crate::camera_controller::FlyCamera;
use crate::clod_system::ClodSystem;
use crate::gdf_system::GdfSystem;
use crate::hbao_system::HbaoSystem;
use crate::material_system::MaterialSystem;
use crate::sdf_ao_system::SdfAoSystem;

fn scene_path() -> String {
    let exe = std::env::current_exe().expect("current_exe");
    exe.parent().expect("exe parent").join("build/sponza.bpk").to_string_lossy().into_owned()
}

fn main() -> Result<()> {
    let mut ctx = Context::new(1280, 720)?;
    let camera = FlyCamera::new(&mut ctx)?;
    let clod = ClodSystem::new(&mut ctx, scene_path())?;
    let material = MaterialSystem::new(&mut ctx, clod)?;
    let gdf = GdfSystem::new(&mut ctx)?;
    let sdf_ao = SdfAoSystem::new(&mut ctx)?;
    let aoz = ctx.get(sdf_ao).aoz;
    let hbao = HbaoSystem::new(&mut ctx, aoz)?;
    let ao = ctx.get(hbao).ao;

    let compute = ctx.add_subgraph("async compute", QueueKind::Compute)?;
    let uploads = ctx.add_subgraph("uploads", QueueKind::Transfer)?;

    ctx.add_pass(ClodSystem::seed_pass(clod));
    ctx.add_pass(ClodSystem::feedback_pass(clod, camera));
    ctx.subgraph(compute).add_pass(ClodSystem::traversal_pass(clod, camera));
    ctx.add_pass(ClodSystem::visibility_pass(clod));
    ctx.subgraph(compute).add_pass(GdfSystem::pass(gdf, clod, camera));
    ctx.subgraph(compute).add_pass(SdfAoSystem::pass(sdf_ao, gdf, clod, camera));
    ctx.subgraph(compute).add_pass(HbaoSystem::blur_pass(hbao, camera, true));
    ctx.subgraph(compute).add_pass(HbaoSystem::blur_pass(hbao, camera, false));
    ctx.subgraph(compute).add_pass(MaterialSystem::pass(material));
    let lighting = ctx.add_pass(ClodSystem::lighting_pass(clod, ao));
    ctx.subgraph(uploads).add_pass(ClodSystem::upload_pass(clod));
    ctx.subgraph(uploads).trigger(Trigger::After(lighting))?;

    ctx.on_key(Key::F, move |ctx| {
        let frozen = ctx.get(clod).toggle_freeze_traversal();
        eprintln!("[freeze] cluster traversal {}", if frozen { "FROZEN" } else { "live" });
        Ok(())
    });
    ctx.run()
}
