use anyhow::{ensure, Result};
use image::imageops::{self, FilterType};
use image::{DynamicImage, Rgba, Rgba32FImage};
use intel_tex_2::{bc5, bc7, Surface};
use rayon::prelude::*;

const BLOCK_BYTES: usize = 16;
const STRIP_BLOCK_ROWS: usize = 16;

pub struct EncodedMip {
    pub width: u32,
    pub height: u32,
    pub blocks: Vec<u8>,
}

pub enum Channel {
    R,
    G,
    B,
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

fn unorm8(c: f32) -> u8 {
    (c.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn chain(base: Rgba32FImage, fix: impl Fn(&mut [f32]) + Sync, mut encode: impl FnMut(&Rgba32FImage) -> Vec<u8>) -> Vec<EncodedMip> {
    let mut mips = Vec::new();
    let mut current = base;
    loop {
        let (width, height) = current.dimensions();
        mips.push(EncodedMip { width, height, blocks: encode(&current) });
        if width == 1 && height == 1 {
            return mips;
        }
        current = imageops::resize(&current, (width / 2).max(1), (height / 2).max(1), FilterType::Lanczos3);
        current.par_chunks_mut(4).for_each(&fix);
    }
}

fn pack<const C: usize>(image: &Rgba32FImage, texel: impl Fn(&[f32]) -> [u8; C] + Sync) -> (Vec<u8>, u32, u32) {
    let (width, height) = image.dimensions();
    let (pw, ph) = (width.div_ceil(4) * 4, height.div_ceil(4) * 4);
    let mut out = vec![0u8; (pw * ph) as usize * C];
    out.par_chunks_mut(pw as usize * C).enumerate().for_each(|(y, row)| {
        let sy = (y as u32).min(height - 1);
        for (x, dst) in row.chunks_exact_mut(C).enumerate() {
            let sx = (x as u32).min(width - 1);
            dst.copy_from_slice(&texel(&image.get_pixel(sx, sy).0));
        }
    });
    (out, pw, ph)
}

fn compress<const C: usize>(data: &[u8], pw: u32, ph: u32, encode: impl Fn(&Surface<C>, &mut [u8]) + Sync) -> Vec<u8> {
    let row_bytes = (pw / 4) as usize * BLOCK_BYTES;
    let texel_row = pw as usize * C;
    let mut out = vec![0u8; (ph / 4) as usize * row_bytes];
    out.par_chunks_mut(row_bytes * STRIP_BLOCK_ROWS).enumerate().for_each(|(strip, dst)| {
        let rows = dst.len() / row_bytes * 4;
        let y0 = strip * STRIP_BLOCK_ROWS * 4;
        let surface = Surface { data: &data[y0 * texel_row..(y0 + rows) * texel_row], width: pw, height: rows as u32, stride: texel_row as u32 };
        encode(&surface, dst);
    });
    out
}

fn has_alpha(image: &Rgba32FImage) -> bool {
    image.pixels().any(|p| p.0[3] < 1.0)
}

pub fn albedo_chain(image: &DynamicImage) -> Vec<EncodedMip> {
    let mut base = image.to_rgba32f();
    base.par_chunks_mut(4).for_each(|p| {
        for c in &mut p[..3] {
            *c = srgb_to_linear(*c);
        }
    });
    let settings = if has_alpha(&base) { bc7::alpha_basic_settings() } else { bc7::opaque_basic_settings() };
    chain(base, |p| p[3] = p[3].clamp(0.0, 1.0), |mip| {
        let (data, pw, ph) = pack::<4>(mip, |p| [unorm8(linear_to_srgb(p[0])), unorm8(linear_to_srgb(p[1])), unorm8(linear_to_srgb(p[2])), unorm8(p[3])]);
        compress::<4>(&data, pw, ph, |s, dst| bc7::compress_blocks_into(&settings, s, dst))
    })
}

fn normalize(p: &mut [f32]) {
    let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    if len > 1e-6 {
        p[0] /= len;
        p[1] /= len;
        p[2] /= len;
    } else {
        p[..3].copy_from_slice(&[0.0, 0.0, 1.0]);
    }
}

pub fn normal_chain(image: &DynamicImage) -> Vec<EncodedMip> {
    let mut base = image.to_rgba32f();
    base.par_chunks_mut(4).for_each(|p| {
        for c in &mut p[..3] {
            *c = *c * 2.0 - 1.0;
        }
        normalize(p);
    });
    chain(base, normalize, |mip| {
        let (data, pw, ph) = pack::<2>(mip, |p| [unorm8(p[0] * 0.5 + 0.5), unorm8(p[1] * 0.5 + 0.5)]);
        compress::<2>(&data, pw, ph, |s, dst| bc5::compress_blocks_into(s, dst))
    })
}

fn channel(image: &Rgba32FImage, channel: &Channel, x: u32, y: u32) -> f32 {
    let p = image.get_pixel(x, y).0;
    match channel {
        Channel::R => p[0],
        Channel::G => p[1],
        Channel::B => p[2],
    }
}

pub fn rough_metal_chain(rough: Option<(&DynamicImage, Channel)>, metal: Option<(&DynamicImage, Channel)>) -> Result<Vec<EncodedMip>> {
    let (width, height) = rough.as_ref().or(metal.as_ref()).map(|(i, _)| (i.width(), i.height())).unwrap();
    let source = |src: Option<(&DynamicImage, Channel)>| {
        src.map(|(image, ch)| {
            let image = image.to_rgba32f();
            let image = if image.dimensions() == (width, height) { image } else { imageops::resize(&image, width, height, FilterType::Lanczos3) };
            (image, ch)
        })
    };
    let (rough, metal) = (source(rough), source(metal));
    ensure!(width > 0 && height > 0, "empty roughness/metallic texture");
    let mut base = Rgba32FImage::from_pixel(width, height, Rgba([1.0, 0.0, 0.0, 1.0]));
    base.enumerate_rows_mut().par_bridge().for_each(|(_, row)| {
        for (x, y, p) in row {
            if let Some((image, ch)) = &rough {
                p.0[0] = channel(image, ch, x, y);
            }
            if let Some((image, ch)) = &metal {
                p.0[1] = channel(image, ch, x, y);
            }
        }
    });
    Ok(chain(base, |_| {}, |mip| {
        let (data, pw, ph) = pack::<2>(mip, |p| [unorm8(p[0]), unorm8(p[1])]);
        compress::<2>(&data, pw, ph, |s, dst| bc5::compress_blocks_into(s, dst))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chains_reach_one_texel_with_block_sized_payloads() {
        let image = DynamicImage::ImageRgba8(image::RgbaImage::from_fn(13, 6, |x, y| Rgba([(x * 19) as u8, (y * 40) as u8, 128, 255])));
        for mips in [albedo_chain(&image), normal_chain(&image), rough_metal_chain(Some((&image, Channel::G)), None).unwrap()] {
            let dims: Vec<_> = mips.iter().map(|m| (m.width, m.height)).collect();
            assert_eq!(dims, [(13, 6), (6, 3), (3, 1), (1, 1)]);
            for m in &mips {
                assert_eq!(m.blocks.len(), (m.width.div_ceil(4) * m.height.div_ceil(4)) as usize * BLOCK_BYTES);
            }
        }
    }

    #[test]
    fn bc5_keeps_flat_channels() {
        let image = DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(8, 8, Rgba([0, 200, 30, 255])));
        let mips = rough_metal_chain(Some((&image, Channel::G)), Some((&image, Channel::B))).unwrap();
        let block = &mips[0].blocks[..16];
        assert!((block[0] as i32 - 200).abs() <= 1 && (block[1] as i32 - 200).abs() <= 1);
        assert!((block[8] as i32 - 30).abs() <= 1 && (block[9] as i32 - 30).abs() <= 1);
    }
}
