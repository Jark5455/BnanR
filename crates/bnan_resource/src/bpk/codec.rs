use anyhow::{bail, ensure, Result};
use rayon::prelude::*;

const MAGIC: [u8; 4] = *b"BPKC";
const ZSTD_MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];
const CODEC_LZ4: u8 = 1;
const HEADER_BYTES: usize = 24;
const LZ4HC_LEVEL: i32 = 9;

pub const CHUNK_BYTES: usize = 256 * 1024;

struct Chunked<'a> {
    raw_len: usize,
    chunk_raw: usize,
    sizes: &'a [u8],
    data: &'a [u8],
}

impl<'a> Chunked<'a> {
    fn parse(payload: &'a [u8]) -> Result<Self> {
        ensure!(payload.len() >= HEADER_BYTES && payload[..4] == MAGIC, "payload is not a BPKC blob");
        ensure!(payload[4] == CODEC_LZ4, "unknown BPKC codec {}", payload[4]);
        let u32_at = |at: usize| u32::from_le_bytes(payload[at..at + 4].try_into().unwrap()) as usize;
        let chunk_raw = u32_at(8);
        let raw_len = u64::from_le_bytes(payload[12..20].try_into().unwrap()) as usize;
        let count = u32_at(20);
        ensure!(chunk_raw > 0 && count == raw_len.div_ceil(chunk_raw), "corrupt BPKC chunk table");
        let table_end = HEADER_BYTES + count * 4;
        ensure!(payload.len() >= table_end, "truncated BPKC chunk table");
        Ok(Self { raw_len, chunk_raw, sizes: &payload[HEADER_BYTES..table_end], data: &payload[table_end..] })
    }

    fn sources(&self) -> Result<Vec<&'a [u8]>> {
        let mut cursor = 0usize;
        let mut out = Vec::with_capacity(self.sizes.len() / 4);
        for size in self.sizes.chunks_exact(4) {
            let size = u32::from_le_bytes(size.try_into().unwrap()) as usize;
            ensure!(cursor + size <= self.data.len(), "truncated BPKC chunk data");
            out.push(&self.data[cursor..cursor + size]);
            cursor += size;
        }
        Ok(out)
    }
}

pub fn compress(raw: &[u8]) -> Result<Vec<u8>> {
    let chunks = raw
        .par_chunks(CHUNK_BYTES)
        .map(|chunk| {
            let packed = lz4::block::compress(chunk, Some(lz4::block::CompressionMode::HIGHCOMPRESSION(LZ4HC_LEVEL)), false)?;
            Ok(if packed.len() < chunk.len() { packed } else { chunk.to_vec() })
        })
        .collect::<Result<Vec<Vec<u8>>>>()?;
    let body: usize = chunks.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(HEADER_BYTES + chunks.len() * 4 + body);
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&[CODEC_LZ4, 0, 0, 0]);
    out.extend_from_slice(&(CHUNK_BYTES as u32).to_le_bytes());
    out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for chunk in &chunks {
        out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
    }
    for chunk in &chunks {
        out.extend_from_slice(chunk);
    }
    Ok(out)
}

fn decode_chunk(src: &[u8], dst: &mut [u8]) -> Result<()> {
    if src.len() == dst.len() {
        dst.copy_from_slice(src);
        return Ok(());
    }
    let written = lz4::block::decompress_to_buffer(src, Some(dst.len() as i32), dst)?;
    ensure!(written == dst.len(), "lz4 chunk decoded {written} of {} bytes", dst.len());
    Ok(())
}

pub fn decompress_into(payload: &[u8], dst: &mut [u8]) -> Result<usize> {
    if payload.starts_with(&ZSTD_MAGIC) {
        return Ok(zstd::bulk::Decompressor::new()?.decompress_to_buffer(payload, dst)?);
    }
    let blob = Chunked::parse(payload)?;
    if dst.len() < blob.raw_len {
        bail!("dst too small: {} bytes, need {}", dst.len(), blob.raw_len);
    }
    let dst = &mut dst[..blob.raw_len];
    let sources = blob.sources()?;
    match sources.len() {
        0 => {}
        1 => decode_chunk(sources[0], dst)?,
        _ => dst.par_chunks_mut(blob.chunk_raw).zip(sources.par_iter()).try_for_each(|(d, s)| decode_chunk(s, d))?,
    }
    Ok(blob.raw_len)
}

pub fn decompress(payload: &[u8], raw_len: usize) -> Result<Vec<u8>> {
    let mut out = vec![0u8; raw_len];
    let written = decompress_into(payload, &mut out)?;
    ensure!(written == raw_len, "decompressed {written} bytes, expected {raw_len}");
    Ok(out)
}

pub fn decompressed_len(payload: &[u8]) -> Result<usize> {
    if payload.starts_with(&ZSTD_MAGIC) {
        return match zstd::zstd_safe::get_frame_content_size(payload) {
            std::result::Result::Ok(Some(len)) => Ok(len as usize),
            _ => bail!("zstd frame does not record its content size"),
        };
    }
    Ok(Chunked::parse(payload)?.raw_len)
}

pub fn is_legacy_zstd(payload: &[u8]) -> bool {
    payload.starts_with(&ZSTD_MAGIC)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_multi_chunk_and_incompressible_payloads() {
        let mut noise = 0x2545f4914f6cdd1du64;
        let mut raw: Vec<u8> = (0..CHUNK_BYTES * 3 + 1234).map(|i| (i / 97) as u8).collect();
        raw.extend((0..CHUNK_BYTES).map(|_| {
            noise ^= noise << 13;
            noise ^= noise >> 7;
            noise ^= noise << 17;
            noise as u8
        }));
        let packed = compress(&raw).unwrap();
        assert!(packed.len() < raw.len());
        assert_eq!(decompressed_len(&packed).unwrap(), raw.len());
        assert_eq!(decompress(&packed, raw.len()).unwrap(), raw);
        assert_eq!(decompress(&compress(&[]).unwrap(), 0).unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn legacy_zstd_payloads_still_decode() {
        let raw: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
        let legacy = zstd::bulk::compress(&raw, 4).unwrap();
        assert!(is_legacy_zstd(&legacy));
        assert_eq!(decompressed_len(&legacy).unwrap(), raw.len());
        assert_eq!(decompress(&legacy, raw.len()).unwrap(), raw);
    }
}
