use anyhow::Result;
use cgmath::*;
use cgmath::num_traits::FloatConst;

use BnanR::foundation::jobs::Res;
use BnanR::render::context::Context;
use BnanR::scene::camera::BnanCamera;
use BnanR::platform::input::Key;
use BnanR::platform::window::{BnanWindow, WindowEvent};

pub struct CameraController {
    pub move_speed: f32,
    pub look_speed: f32,
}

impl CameraController {
    pub fn new() -> CameraController {
        CameraController { move_speed: 50.0, look_speed: 0.005 }
    }

    pub fn look(&self, camera: &mut BnanCamera, dx: f32, dy: f32) {
        let mut rot = camera.rotation + self.look_speed * Vector3::new(dy, dx, 0.0);
        rot.x = rot.x.clamp(-1.5, 1.5);
        rot.y = rot.y % (f32::PI() * 2.0);
        camera.set_view(camera.position, rot);
    }

    pub fn fly(&self, camera: &mut BnanCamera, window: &BnanWindow, dt: f32) {
        let yaw = camera.rotation.y;
        let forward = Vector3::new(yaw.sin(), 0.0, yaw.cos());
        let right = Vector3::new(forward.z, 0.0, -forward.x);
        let up = Vector3::unit_y();

        let mut dir = Vector3::zero();
        if window.is_key_down(Key::W) { dir += forward; }
        if window.is_key_down(Key::S) { dir -= forward; }
        if window.is_key_down(Key::A) { dir -= right; }
        if window.is_key_down(Key::D) { dir += right; }
        if window.is_key_down(Key::Space) { dir += up; }
        if window.is_key_down(Key::C) { dir -= up; }

        if dir.magnitude() > f32::EPSILON {
            let position = camera.position + dir.normalize() * dt * self.move_speed;
            camera.set_view(position, camera.rotation);
        }
    }
}

pub struct FlyCamera {
    pub camera: BnanCamera,
    controller: CameraController,
    anim_t: f32,
}

impl FlyCamera {
    pub fn new(ctx: &mut Context) -> Result<Res<FlyCamera>> {
        let mut camera = BnanCamera::new();
        camera.set_perspective_projection(f32::PI() / 2.5, ctx.window().aspect_ratio(), 0.1);
        let spawn = (Vector3::new(0.0, 2.0, 5.0), Vector3::new(0.0, 0.0, 0.0));
        let (position, rotation) = match std::env::var("BNAN_CAM").map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect::<Vec<f32>>()) {
            Ok(v) if v.len() == 5 => (Vector3::new(v[0], v[1], v[2]), Vector3::new(v[3], v[4], 0.0)),
            _ => spawn,
        };
        camera.set_view(position, rotation);
        let me = ctx.system(|_| Ok(FlyCamera { camera, controller: CameraController::new(), anim_t: 0.0 }))?;

        ctx.on_event(move |ctx, event| {
            match *event {
                WindowEvent::MouseMoved { dx, dy } => {
                    let mut fly = ctx.get(me);
                    let fly = &mut *fly;
                    fly.controller.look(&mut fly.camera, dx, dy);
                }
                WindowEvent::Resized { width, height } => ctx.get(me).camera.set_aspect(width as f32 / height as f32),
                _ => {}
            }
            Ok(())
        });
        ctx.on_frame(move |ctx, dt| {
            let mut fly = ctx.get(me);
            let fly = &mut *fly;
            fly.controller.fly(&mut fly.camera, ctx.window(), dt);
            if let Some(mode) = std::env::var_os("BNAN_CAM_ANIM") {
                fly.animate(&mode, dt);
            }
            Ok(())
        });
        Ok(me)
    }

    fn animate(&mut self, mode: &std::ffi::OsStr, dt: f32) {
        let t = self.anim_t;
        if mode == "descend" {
            let y = (40.0 - 8.0 * t).max(3.0);
            let pitch = 1.2 * ((y - 3.0) / 37.0);
            self.camera.set_view(Vector3::new(-8.0 + 1.5 * t, y, 0.0), Vector3::new(pitch, 1.57, 0.0));
        } else {
            let yaw = 1.57 + 0.6 * (t * 1.7).sin();
            self.camera.set_view(Vector3::new(-8.0 + 2.0 * t, 3.0, 0.0), Vector3::new(0.0, yaw, 0.0));
        }
        self.anim_t += if mode == "fixed" { 1.0 / 60.0 } else { dt };
    }
}
