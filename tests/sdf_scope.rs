// Offline scope-scan of the baked SDF data in sponza.bpk. Counts, per geometry and per LOD
// level, how many groups have an SDF blob whose voxels are ALL zero vs. real data. Run with:
//   cargo test --test sdf_scope -- --nocapture --ignored
use BnanR::resource::bpk::group_sdf_files;
use BnanR::resource::io::BpkReader;

#[test]
#[ignore]
fn sdf_scope() {
    let path = std::env::var("SDF_SCOPE_BPK").unwrap_or_else(|_| "src/sponza.bpk".into());
    let reader = BpkReader::open(&path).expect("open bpk");
    let read = |files: Vec<String>| reader.span(&files).expect("read bpk");
    let scene = read(vec!["Sponza_Main/scene.meta".into()]).load_scene("Sponza_Main").expect("load scene");

    let mut total_groups = 0usize;
    let mut no_sdf = 0usize; // no sdf.descs entry at all
    let mut zero_groups = 0usize; // sdf present but every voxel == 0
    let mut data_groups = 0usize;
    let mut zero_geoms: Vec<usize> = Vec::new();
    let mut partial_geoms: Vec<(usize, usize, usize)> = Vec::new(); // (geom, zero, total)
    // Reconstruct the global bake-job voxel offsets (jobs were emitted in mesh/group order with
    // one flat voxel pool) to find the exact boundary where the GPU stopped writing.
    let mut global_voxels = 0u64;
    let mut first_zero_at: Option<(usize, usize, u64)> = None; // (geom, group, global voxel offset)
    let mut last_data_end = 0u64;

    // SDF bytes per LOD distance-from-coarsest (what SDF_LOD_FROM_COARSEST would seed resident).
    let mut bytes_per_k: Vec<u64> = Vec::new();

    for (geom_idx, mesh_path) in scene.meshes.iter().enumerate() {
        let header = read(vec![format!("{mesh_path}/mesh.meta")])
            .load_mesh_geometry_header(mesh_path)
            .expect("mesh header");
        let n_lods = header.lod_levels.len();
        for (li, lod) in header.lod_levels.iter().enumerate() {
            let k = n_lods - 1 - li; // 0 = coarsest
            if bytes_per_k.len() <= k {
                bytes_per_k.resize(k + 1, 0);
            }
            for gi in lod.group_offset..lod.group_offset + lod.group_count {
                let p = format!("{}/groups/group{}/sdf", mesh_path, gi);
                if let Some(BnanR::resource::bpk::BpkNode::File { size, .. }) = reader.toc().get_node(&p) {
                    bytes_per_k[k] += *size;
                }
            }
        }
        let mut g_zero = 0usize;
        let mut g_data = 0usize;
        let mut g_missing = 0usize;

        let group_paths: Vec<String> = (0..header.group_count as usize)
            .map(|gi| format!("{}/groups/group{}", mesh_path, gi))
            .collect();
        let with_sdf: Vec<usize> = (0..group_paths.len())
            .filter(|&gi| reader.toc().contains(&format!("{}/sdf.descs", group_paths[gi])))
            .collect();
        let spans: Vec<_> = with_sdf.iter().map(|&gi| read(group_sdf_files(&group_paths[gi]).to_vec())).collect();
        let mut spans = with_sdf.iter().copied().zip(spans).peekable();

        for gi in 0..group_paths.len() {
            let group_path = &group_paths[gi];
            total_groups += 1;
            let Some((_, span)) = spans.next_if(|(g, _)| *g == gi) else {
                no_sdf += 1;
                g_missing += 1;
                continue;
            };
            let (_, bytes) = span
                .load_buffer(&format!("{}/sdf", group_path))
                .expect("sdf buffer");
            let any_nonzero = bytes.chunks_exact(2).any(|c| c[0] != 0 || c[1] != 0);
            let group_voxels = (bytes.len() / 2) as u64;
            if any_nonzero {
                data_groups += 1;
                g_data += 1;
                last_data_end = global_voxels + group_voxels;
            } else {
                zero_groups += 1;
                g_zero += 1;
                if first_zero_at.is_none() {
                    first_zero_at = Some((geom_idx, gi, global_voxels));
                }
            }
            global_voxels += group_voxels;
        }

        if g_data == 0 && g_zero > 0 {
            zero_geoms.push(geom_idx);
        } else if g_zero > 0 {
            partial_geoms.push((geom_idx, g_zero, g_zero + g_data));
        }
        if g_missing > 0 {
            println!(
                "[scope] geom{}: {} groups missing sdf.descs entirely",
                geom_idx, g_missing
            );
        }
    }

    println!(
        "[scope] {} geoms, {} groups: {} with data, {} all-zero, {} missing sdf",
        scene.meshes.len(),
        total_groups,
        data_groups,
        zero_groups,
        no_sdf
    );
    println!(
        "[scope] fully-zero geoms ({}): {:?}",
        zero_geoms.len(),
        &zero_geoms[..zero_geoms.len().min(50)]
    );
    println!(
        "[scope] partially-zero geoms ({}): {:?}",
        partial_geoms.len(),
        &partial_geoms[..partial_geoms.len().min(50)]
    );
    println!(
        "[scope] total voxels {} ({} bytes); first zero group at geom{}/group{} = voxel offset {} ({} bytes); last data ends at voxel {} ({} bytes)",
        global_voxels,
        global_voxels * 2,
        first_zero_at.map(|f| f.0).unwrap_or(0),
        first_zero_at.map(|f| f.1).unwrap_or(0),
        first_zero_at.map(|f| f.2).unwrap_or(0),
        first_zero_at.map(|f| f.2 * 2).unwrap_or(0),
        last_data_end,
        last_data_end * 2,
    );
    for (k, b) in bytes_per_k.iter().enumerate() {
        println!("[scope] SDF_LOD_FROM_COARSEST={} -> {} MiB", k, b / (1024 * 1024));
    }
}
