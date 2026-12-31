pub use bnan_foundation as foundation;
pub use bnan_platform as platform;
pub use bnan_render as render;
pub use bnan_resource as resource;
pub use bnan_scene as scene;

#[cfg(all(feature = "mimalloc", not(debug_assertions)))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
