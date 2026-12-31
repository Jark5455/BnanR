mod shaders;
mod assets;

use std::path::PathBuf;

use shaders::compile_shaders;
use assets::copy_assets;

fn build_dir() -> PathBuf {
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    out_dir.ancestors().find(|dir| dir.file_name().is_some_and(|name| name == "build")).expect("OUT_DIR has no build ancestor").to_path_buf()
}

fn main() {
    println!("cargo:rerun-if-changed=build/main.rs");
    println!("cargo:rerun-if-changed=build/shaders.rs");
    println!("cargo:rerun-if-changed=build/assets.rs");
    
    compile_shaders();
    copy_assets();
}