use anyhow::Result;
use time::OffsetDateTime;

use bnan_platform::gpuapi::api::*;

pub(crate) fn save(extent: Extent2D, format: Format, mut data: Vec<u8>) -> Result<()> {
    if matches!(format, Format::R8G8B8A8Unorm | Format::R8G8B8A8Srgb) {
        for px in data.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
    }
    let mut bmp = Vec::with_capacity(54 + data.len());
    bmp.extend_from_slice(b"BM");
    bmp.extend_from_slice(&((54 + data.len()) as u32).to_le_bytes());
    bmp.extend_from_slice(&0u32.to_le_bytes());
    bmp.extend_from_slice(&54u32.to_le_bytes());
    bmp.extend_from_slice(&40u32.to_le_bytes());
    bmp.extend_from_slice(&(extent.width as i32).to_le_bytes());
    bmp.extend_from_slice(&(-(extent.height as i32)).to_le_bytes());
    bmp.extend_from_slice(&1u16.to_le_bytes());
    bmp.extend_from_slice(&32u16.to_le_bytes());
    bmp.extend_from_slice(&0u32.to_le_bytes());
    bmp.extend_from_slice(&(data.len() as u32).to_le_bytes());
    bmp.extend_from_slice(&[0u8; 16]);
    bmp.extend_from_slice(&data);

    let now = OffsetDateTime::now_local().unwrap_or(OffsetDateTime::now_utc());
    let fmt = time::format_description::parse("[year]-[month]-[day]_[hour]-[minute]-[second]").unwrap();
    let filename = format!("screenshot-{}.bmp", now.format(&fmt).unwrap());
    std::fs::write(&filename, bmp)?;
    println!("Screenshot saved to {}", filename);
    Ok(())
}
