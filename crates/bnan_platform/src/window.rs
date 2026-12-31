use anyhow::*;

use sdl3::event::{Event, WindowEvent as SdlWindowEvent};
use sdl3::video::Window;
use sdl3::{EventPump, Sdl, VideoSubsystem};

use crate::input::Key;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WindowEvent {
    Quit,
    Resized { width: u32, height: u32 },
    Minimized(bool),
    MouseMoved { dx: f32, dy: f32 },
    KeyDown(Key),
    KeyUp(Key),
}

pub struct BnanWindow {
    pub width: i32,
    pub height: i32,
    events: EventPump,
    window: Window,
    _video: VideoSubsystem,
    _sdl: Sdl,
}

impl BnanWindow {
    pub fn new(w: i32, h: i32) -> Result<BnanWindow> {
        let sdl = sdl3::init()?;
        let video = sdl.video()?;
        let window = video.window("BnanR", w as u32, h as u32).vulkan().high_pixel_density().resizable().build()?;
        let events = sdl.event_pump()?;
        Ok(BnanWindow { width: w, height: h, events, window, _video: video, _sdl: sdl })
    }

    pub(crate) fn sdl_window(&self) -> &Window {
        &self.window
    }

    pub fn extent(&self) -> (u32, u32) {
        (self.width as u32, self.height as u32)
    }

    pub fn aspect_ratio(&self) -> f32 {
        self.width as f32 / self.height as f32
    }

    pub fn is_key_down(&self, key: Key) -> bool {
        key.scancode().is_some_and(|scancode| self.events.keyboard_state().is_scancode_pressed(scancode))
    }

    pub fn poll_events(&mut self) -> Vec<WindowEvent> {
        let mut events = Vec::new();
        for event in self.events.poll_iter() {
            let event = match event {
                Event::Quit { .. } => WindowEvent::Quit,
                Event::Window { win_event: SdlWindowEvent::Resized(width, height), .. } => {
                    (self.width, self.height) = (width, height);
                    WindowEvent::Resized { width: width as u32, height: height as u32 }
                }
                Event::Window { win_event: SdlWindowEvent::Minimized, .. } => WindowEvent::Minimized(true),
                Event::Window { win_event: SdlWindowEvent::Restored, .. } => WindowEvent::Minimized(false),
                Event::MouseMotion { xrel, yrel, .. } => WindowEvent::MouseMoved { dx: xrel, dy: yrel },
                Event::KeyDown { scancode: Some(scancode), repeat: false, .. } => WindowEvent::KeyDown(Key::from_scancode(scancode)),
                Event::KeyUp { scancode: Some(scancode), .. } => WindowEvent::KeyUp(Key::from_scancode(scancode)),
                _ => continue,
            };
            events.push(event);
        }
        events
    }
}
