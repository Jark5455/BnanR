use std::fs;
use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use glob::glob;
use shaderc;

pub fn compile_shaders() {

    let build_dir = crate::build_dir();

    let compiler = shaderc::Compiler::new().unwrap();
    let mut options = shaderc::CompileOptions::new().unwrap();
    options.set_target_env(shaderc::TargetEnv::Vulkan, shaderc::EnvVersion::Vulkan1_3 as u32);
    options.set_target_spirv(shaderc::SpirvVersion::V1_6);
    // Profiling build: embed OpSource + OpLine for Nsight/RenderDoc source attribution. NOTE: this
    // DISABLES shaderc optimization (much slower shaders) — swap back to
    // `options.set_optimization_level(shaderc::OptimizationLevel::Performance);` for perf builds.
    options.set_generate_debug_info();
    // Hardcoded for now; vk_lod_clusters injects from properties11.subgroupSize.
    // 32 = NVIDIA. AMD GPUs (64) will need to override.
    options.add_macro_definition("SUBGROUP_SIZE", Some("32"));

    options.set_include_callback(|requested, _include_type, source_file, _depth| {
        let parent = Path::new(source_file)
            .parent()
            .unwrap_or_else(|| Path::new("."));
        let resolved = parent.join(requested);
        match fs::read_to_string(&resolved) {
            Ok(content) => Ok(shaderc::ResolvedInclude {
                resolved_name: resolved.to_string_lossy().into_owned(),
                content,
            }),
            Err(e) => Err(format!("failed to open include '{}' from '{}': {}",
                                  requested, source_file, e)),
        }
    });

    for entry in glob("src/BnanR-Sample-Shaders/**/*.*").expect("glob failed") {
        let path = entry.unwrap();

        let filename = path.file_name().unwrap().to_str().unwrap().to_owned();
        let ext = path.extension().unwrap().to_str().unwrap().to_owned();

        println!("cargo:rerun-if-changed={}", path.display());

        let shader_kind = match ext.as_str() {
            "vert" => shaderc::ShaderKind::Vertex,
            "frag" => shaderc::ShaderKind::Fragment,
            "comp" => shaderc::ShaderKind::Compute,
            "mesh" => shaderc::ShaderKind::Mesh,
            "task" => shaderc::ShaderKind::Task,
            // Header / include files (e.g. *.glsl) are picked up via the include
            // callback when referenced; skip them here.
            _ => { continue; }
        };

        let source = fs::read_to_string(path.clone()).unwrap().to_owned();

        // Pass the full path as source filename so the include callback can
        // resolve relative paths from the importing file's directory.
        let source_name = path.to_str().unwrap().to_owned();
        let binary = compiler.compile_into_spirv(source.as_str(), shader_kind, source_name.as_str(), "main", Some(&options))
            .unwrap_or_else(|e| panic!("Error while compile shader: {}\n{}", path.as_os_str().to_str().unwrap(), e));

        let mut components = path.components();
        components.next();

        let shader_path = components.as_path();
        let out_path = build_dir.join(shader_path).with_extension(format!("{}.spv", ext));
        let out_dir = out_path.parent().unwrap().to_owned();

        if !out_dir.exists() {
            fs::create_dir_all(out_dir).unwrap();
        }

        let mut file = OpenOptions::new()
            .truncate(true)
            .write(true)
            .create(true)
            .open(out_path.clone())
            .unwrap();

        file.seek(SeekFrom::Start(0)).unwrap();
        file.write_all(binary.as_binary_u8()).unwrap();

        println!("cargo:rerun-if-changed={}", out_path.display());

        let _ = filename;
    }
}
