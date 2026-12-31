#![allow(dead_code)]
#![allow(unused_variables)]

pub mod context;
pub mod frame_graph;
pub mod mesh_streaming;
pub mod streaming;
pub mod texture;

pub fn create_device() -> anyhow::Result<bnan_platform::gpuapi::Device> {
    bnan_platform::gpuapi::create_device(&bnan_platform::gpuapi::api::DeviceDesc { queues: &frame_graph::QUEUE_KINDS })
}

// TODO replace anyhow with `thiserror`
