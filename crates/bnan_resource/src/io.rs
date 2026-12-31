use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
use compio::fs::File;
use compio::io::AsyncWriteAtExt;
use compio::BufResult;
use memmap2::Mmap;

use crate::bpk::{parse_toc, BpkChunk, BpkSpan, BpkToc, BpkWriter, TocParse};

pub struct BpkReader {
    map: Arc<Mmap>,
    toc: Arc<BpkToc>,
}

impl BpkReader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = fs::File::open(path)?;
        let map = unsafe { Mmap::map(&file)? };
        match parse_toc(&map)? {
            TocParse::Complete(root) => Ok(Self { map: Arc::new(map), toc: Arc::new(BpkToc::new(root)) }),
            TocParse::NeedMore(_) => bail!("{}: truncated BPK table of contents", path.display()),
        }
    }

    pub fn toc(&self) -> &Arc<BpkToc> {
        &self.toc
    }

    pub fn span<S: AsRef<str>>(&self, paths: &[S]) -> Result<BpkSpan> {
        let (offset, len) = self.toc.span(paths).ok_or_else(|| anyhow!("{} not found in archive", paths.first().map_or("", |p| p.as_ref())))?;
        self.will_need(offset, len);
        Ok(BpkSpan::new(self.toc.clone(), self.map.clone(), offset, offset + len))
    }

    #[cfg(unix)]
    fn will_need(&self, offset: u64, len: u64) {
        const PAGE: u64 = 4096;
        let start = offset / PAGE * PAGE;
        self.map.advise_range(memmap2::Advice::WillNeed, start as usize, (offset + len - start) as usize).ok();
    }

    #[cfg(not(unix))]
    fn will_need(&self, _offset: u64, _len: u64) {}

    fn bytes(&self, offset: u64, size: u64) -> &[u8] {
        &self.map[offset as usize..(offset + size) as usize]
    }
}

const WRITE_CHUNK: usize = 8 * 1024 * 1024;

struct ChunkedWrite {
    file: File,
    pos: u64,
    pending: Vec<u8>,
}

impl ChunkedWrite {
    async fn append(&mut self, mut bytes: &[u8]) -> Result<()> {
        while !bytes.is_empty() {
            if self.pending.len() == WRITE_CHUNK {
                self.flush().await?;
            }
            let take = (WRITE_CHUNK - self.pending.len()).min(bytes.len());
            self.pending.extend_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
        }
        Ok(())
    }

    async fn flush(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let buf = std::mem::replace(&mut self.pending, Vec::with_capacity(WRITE_CHUNK));
        let len = buf.len() as u64;
        let BufResult(written, _) = (&self.file).write_all_at(buf, self.pos).await;
        written?;
        self.pos += len;
        Ok(())
    }
}

pub async fn write_bpk(writer: &BpkWriter, source: Option<&BpkReader>, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let tmp = path.with_extension("bpk.tmp");
    let layout = writer.layout();
    let mut out = ChunkedWrite { file: File::create(&tmp).await?, pos: 0, pending: Vec::with_capacity(WRITE_CHUNK) };
    out.append(&layout.header).await?;
    for chunk in &layout.chunks {
        match *chunk {
            BpkChunk::Bytes(bytes) => out.append(bytes).await?,
            BpkChunk::Source { offset, size } => {
                let src = source.ok_or_else(|| anyhow!("entry at {offset} needs the source archive"))?;
                out.append(src.bytes(offset, size)).await?;
            }
        }
    }
    out.flush().await?;
    out.file.sync_all().await?;
    drop(out);
    compio::fs::rename(&tmp, path).await?;
    Ok(())
}
