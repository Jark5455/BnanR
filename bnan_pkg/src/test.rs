use super::importer;
use bnan_resource::bpk::BpkWriter;
use std::fs::File;
use std::io::Write;
use tempfile::tempdir;

#[test]
fn test_auto_detect_txt_fallback() {
    let dir = tempdir().unwrap();
    let _archive_path = dir.path().join("test_fallback.bpk");
    let txt_path = dir.path().join("test.txt");
    
    // Create dummy text file
    {
        let mut f = File::create(&txt_path).unwrap();
        f.write_all(b"Hello World").unwrap();
    }
    
    let mut archive = BpkWriter::new();
    
    // Should fallback to raw import
    importer::import_auto(&mut archive, &txt_path, "docs/test.txt").expect("Should succeed");
    
    // Verify it exists in archive (basic check)
    assert!(archive.contains("docs/test.txt"));
}

#[test]
fn test_auto_detect_image_dispatch() {
    // We can't easily mock the full image loading without a valid image file,
    // but we can check if it *attempts* to call the image loader.
    // A failure in `import_image` (due to invalid image content) means dispatch worked!
    // If it fell back to raw import, it would succeed (since raw import just reads bytes).
    // So:
    // 1. Create a dummy file named `test.png` with GARBAGE content.
    // 2. Call `import_auto`.
    // 3. Expect ERROR "Format error..." or similar from image crate, NOT success.
    // 4. If it returns OK, it means it just did a raw import (bad).
    
    let dir = tempdir().unwrap();
    let png_path = dir.path().join("test.png");
    
    {
        let mut f = File::create(&png_path).unwrap();
        f.write_all(b"NOT A PNG").unwrap();
    }
    
    let mut archive = BpkWriter::new();
    let result = importer::import_auto(&mut archive, &png_path, "textures/test.png");
    
    // We expect an error because "import_image" tries to decode "NOT A PNG".
    // If dispatch failed/fallback occurred, it would just save "NOT A PNG" as a raw file (Success).
    assert!(result.is_err(), "Should try to parse as PNG and fail, but got success (likely raw fallback)");
}

#[test]
fn test_auto_detect_mesh_dispatch() {
    // Similar to image: create dummy .obj with garbage.
    // import_meshlet_mesh should try to load it and fail.
    // Raw import would succeed.
    
    let dir = tempdir().unwrap();
    let obj_path = dir.path().join("test.obj");
    
    {
        let mut f = File::create(&obj_path).unwrap();
        f.write_all(b"NOT AN OBJ").unwrap();
    }
    
    let mut archive = BpkWriter::new();
    let result = importer::import_auto(&mut archive, &obj_path, "models/test");
    
    assert!(result.is_err(), "Should try to parse as Mesh and fail, but got success (likely raw fallback)");
}
