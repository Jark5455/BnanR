use std::fs;
use std::path::Path;
use glob::glob;

pub fn copy_assets() {
    let build_dir = crate::build_dir();

    for entry in glob("src/**/*.bpk").expect("glob failed") {
        let path = entry.unwrap();

        println!("cargo:rerun-if-changed={}", path.display());

        let mut components = path.components();
        components.next();

        let assets_path = components.as_path();
        let out_path = build_dir.join(assets_path);
        let out_dir = out_path.parent().unwrap().to_owned();

        if !out_dir.exists() {
            fs::create_dir_all(out_dir).unwrap();
        }

        if is_current(&path, &out_path) {
            continue;
        }

        // Copy then rename: running samples mmap the archive, and an in-place overwrite (e.g. from
        // an IDE's background `cargo check`) truncates it under them (SIGBUS).
        let tmp_path = out_path.with_extension("bpk.tmp");
        fs::copy(&path, &tmp_path).unwrap();
        fs::rename(&tmp_path, &out_path).unwrap();
    }
}

// The copy is newer than the source and the same size.
fn is_current(src: &Path, dst: &Path) -> bool {
    let (Ok(src), Ok(dst)) = (fs::metadata(src), fs::metadata(dst)) else { return false };
    match (src.modified(), dst.modified()) {
        (Ok(s), Ok(d)) => src.len() == dst.len() && d >= s,
        _ => false,
    }
}
