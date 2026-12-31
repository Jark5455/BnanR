use std::path::PathBuf;

use bnan_resource::bpk::{parse_toc, BpkWriter, TocParse};
use bnan_resource::io::{write_bpk, BpkReader};

struct TempBpk(PathBuf);

impl Drop for TempBpk {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

fn payload(seed: u32, len: usize) -> Vec<u8> {
    (0..len as u32).map(|i| (i.wrapping_mul(31) ^ seed) as u8).collect()
}

fn block_on<F: std::future::Future>(future: F) -> F::Output {
    compio::runtime::Runtime::new().unwrap().block_on(future)
}

fn write_archive(name: &str, padding_entries: usize) -> TempBpk {
    let path = std::env::temp_dir().join(format!("bnan-{name}-{}.bpk", std::process::id()));
    let mut writer = BpkWriter::new();
    for g in 0..3u32 {
        writer.add_buffer(&format!("mesh/groups/group{g}/data/positions"), 4, 256, &payload(g, 1024)).unwrap();
        writer.add_item(&format!("mesh/groups/group{g}/group.meta"), payload(g + 10, 40)).unwrap();
        writer.add_item(&format!("mesh/groups/group{g}/sdf.descs"), payload(g + 20, 16)).unwrap();
    }
    for i in 0..padding_entries {
        writer.add_item(&format!("padding/entry-with-a-long-name-{i:06}"), vec![i as u8]).unwrap();
    }
    block_on(write_bpk(&writer, None, &path)).unwrap();
    TempBpk(path)
}

#[test]
fn toc_parse_asks_for_more_bytes_until_complete() {
    let file = write_archive("toc", 0);
    let bytes = std::fs::read(&file.0).unwrap();
    assert!(matches!(parse_toc(&bytes[..20]).unwrap(), TocParse::NeedMore(n) if n > 20));
    assert!(matches!(parse_toc(&bytes).unwrap(), TocParse::Complete(_)));
    assert!(parse_toc(b"NOPE0000000000000000").is_err());
}

#[test]
fn one_read_of_a_group_decodes_only_that_group() {
    let file = write_archive("span", 0);
    let reader = BpkReader::open(&file.0).unwrap();
    let span = reader.span(&["mesh/groups/group1/data", "mesh/groups/group1/group.meta"]).unwrap();
    assert_eq!(span.load_buffer("mesh/groups/group1/data/positions").unwrap().1, payload(1, 1024));
    assert_eq!(span.file("mesh/groups/group1/group.meta").unwrap(), payload(11, 40));
    assert!(span.file("mesh/groups/group1/sdf.descs").is_err());
    assert!(span.file("mesh/groups/group0/group.meta").is_err());
}

#[test]
fn reader_parses_a_large_toc() {
    let file = write_archive("large", 4000);
    let reader = BpkReader::open(&file.0).unwrap();
    assert!(reader.toc().contains("padding/entry-with-a-long-name-003999"));
    let span = reader.span(&["mesh/groups/group2/data", "mesh/groups/group2/group.meta"]).unwrap();
    assert_eq!(span.load_buffer("mesh/groups/group2/data/positions").unwrap().1, payload(2, 1024));
}

#[test]
fn editing_in_place_keeps_untouched_entries() {
    let file = write_archive("edit", 0);
    let reader = BpkReader::open(&file.0).unwrap();
    let mut writer = BpkWriter::from_toc(reader.toc());
    assert!(writer.remove("mesh/groups/group0"));
    writer.add_item("mesh/groups/group1/extra", payload(99, 7)).unwrap();
    block_on(write_bpk(&writer, Some(&reader), &file.0)).unwrap();
    let old = reader.span(&["mesh/groups/group0"]).unwrap();
    assert_eq!(old.file("mesh/groups/group0/sdf.descs").unwrap(), payload(20, 16));

    let edited = BpkReader::open(&file.0).unwrap();
    assert!(!edited.toc().contains("mesh/groups/group0/group.meta"));
    let span = edited.span(&["mesh/groups"]).unwrap();
    assert_eq!(span.file("mesh/groups/group1/extra").unwrap(), payload(99, 7));
    assert_eq!(span.load_buffer("mesh/groups/group2/data/positions").unwrap().1, payload(2, 1024));
    assert_eq!(span.file("mesh/groups/group2/sdf.descs").unwrap(), payload(22, 16));
    assert!(!file.0.with_extension("bpk.tmp").exists());
}
