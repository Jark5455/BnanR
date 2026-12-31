use std::cell::RefCell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use memmap2::Mmap;
use rayon::prelude::*;

use bnan_resource::bpk::BpkNode;
use bnan_resource::io::BpkReader;

const DECODE_THREADS: usize = 8;
const BATCH: usize = 256;

#[derive(Clone, Copy, PartialEq)]
enum Codec {
    None,
    Zstd(i32),
    Lz4,
    Lz4Hc(i32),
    Bpkc,
}

impl Codec {
    fn name(self) -> String {
        match self {
            Codec::None => "none".into(),
            Codec::Zstd(l) => format!("zstd-{l}"),
            Codec::Lz4 => "lz4".into(),
            Codec::Lz4Hc(l) => format!("lz4hc-{l}"),
            Codec::Bpkc => "bpkc".into(),
        }
    }

    fn encode(self, raw: &[u8]) -> Result<Vec<u8>> {
        Ok(match self {
            Codec::None => raw.to_vec(),
            Codec::Zstd(l) => zstd::bulk::compress(raw, l)?,
            Codec::Lz4 => lz4::block::compress(raw, Some(lz4::block::CompressionMode::DEFAULT), false)?,
            Codec::Lz4Hc(l) => lz4::block::compress(raw, Some(lz4::block::CompressionMode::HIGHCOMPRESSION(l)), false)?,
            Codec::Bpkc => bnan_resource::bpk::codec::compress(raw)?,
        })
    }

    fn decode(self, src: &[u8], dst: &mut [u8]) -> Result<usize> {
        Ok(match self {
            Codec::None => {
                dst[..src.len()].copy_from_slice(src);
                src.len()
            }
            Codec::Zstd(_) => DECOMPRESSOR.with_borrow_mut(|d| d.decompress_to_buffer(src, dst))?,
            Codec::Lz4 | Codec::Lz4Hc(_) => lz4::block::decompress_to_buffer(src, Some(dst.len() as i32), dst)?,
            Codec::Bpkc => bnan_resource::bpk::codec::decompress_into(src, dst)?,
        })
    }
}

thread_local! {
    static DECOMPRESSOR: RefCell<zstd::bulk::Decompressor<'static>> = RefCell::new(zstd::bulk::Decompressor::new().unwrap());
    static SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

struct Blob {
    offset: u64,
    len: u64,
    raw: u64,
}

struct Corpus {
    raw_bytes: u64,
    files: Vec<(Codec, String, Vec<Blob>)>,
}

fn evict(path: &str) -> Result<()> {
    let file = File::open(path)?;
    if unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) } != 0 {
        bail!("posix_fadvise failed");
    }
    Ok(())
}

fn warm(path: &str) -> Result<()> {
    let map = unsafe { Mmap::map(&File::open(path)?)? };
    let mut sink = 0u8;
    for page in map.chunks(4096) {
        sink ^= page[0];
    }
    std::hint::black_box(sink);
    Ok(())
}

fn cpu_seconds() -> f64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    let t = |tv: libc::timeval| tv.tv_sec as f64 + tv.tv_usec as f64 * 1e-6;
    t(usage.ru_utime) + t(usage.ru_stime)
}

fn build(bpk: &Mmap, payloads: &[(u64, u64)], codecs: &[Codec], dir: &str, workload: &str) -> Result<Corpus> {
    let mut writers = codecs
        .iter()
        .map(|c| {
            let path = format!("{dir}/{workload}.{}.bin", c.name());
            Ok((*c, path.clone(), BufWriter::with_capacity(8 << 20, File::create(&path)?), 0u64, Vec::new()))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut raw_bytes = 0u64;
    for batch in payloads.chunks(BATCH) {
        let encoded = batch
            .par_iter()
            .map(|&(offset, size)| {
                let src = &bpk[offset as usize..(offset + size) as usize];
                let raw_len = zstd::zstd_safe::get_frame_content_size(src).ok().flatten().unwrap_or(0) as usize;
                let raw = zstd::bulk::decompress(src, raw_len)?;
                let outs = codecs.iter().map(|c| c.encode(&raw)).collect::<Result<Vec<_>>>()?;
                Ok((raw.len() as u64, outs))
            })
            .collect::<Result<Vec<_>>>()?;
        for (raw, outs) in encoded {
            raw_bytes += raw;
            for ((_, _, writer, cursor, blobs), out) in writers.iter_mut().zip(outs) {
                writer.write_all(&out)?;
                blobs.push(Blob { offset: *cursor, len: out.len() as u64, raw });
                *cursor += out.len() as u64;
            }
        }
    }
    let mut files = Vec::new();
    for (codec, path, mut writer, _, blobs) in writers {
        writer.flush()?;
        writer.get_ref().sync_all()?;
        files.push((codec, path, blobs));
    }
    Ok(Corpus { raw_bytes, files })
}

fn run(codec: Codec, path: &str, blobs: &[Blob]) -> Result<(Duration, f64, Vec<Duration>)> {
    let map = unsafe { Mmap::map(&File::open(path)?)? };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(DECODE_THREADS).build()?;
    let cpu = cpu_seconds();
    let start = Instant::now();
    let mut times = pool.install(|| {
        blobs
            .par_iter()
            .map(|blob| {
                let begin = Instant::now();
                SCRATCH.with_borrow_mut(|dst| {
                    if dst.len() < blob.raw as usize {
                        dst.resize(blob.raw as usize, 0);
                    }
                    let n = codec.decode(&map[blob.offset as usize..(blob.offset + blob.len) as usize], &mut dst[..blob.raw as usize])?;
                    if n != blob.raw as usize {
                        bail!("decoded {n} of {}", blob.raw);
                    }
                    Ok(())
                })?;
                Ok(begin.elapsed())
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let total = start.elapsed();
    times.sort();
    Ok((total, cpu_seconds() - cpu, times))
}

fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut x = seed | 1;
    for i in (1..n).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        order.swap(i, (x % (i as u64 + 1)) as usize);
    }
    order
}

fn work_unit(iters: u64) -> u64 {
    let mut x = 0x9e3779b97f4a7c15u64;
    for i in 0..iters {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(i);
    }
    x
}

fn calibrate() -> u64 {
    let mut iters = 1 << 16;
    loop {
        let t = Instant::now();
        std::hint::black_box(work_unit(iters));
        if t.elapsed() > Duration::from_millis(50) {
            return (iters as f64 * 1e-3 / t.elapsed().as_secs_f64()) as u64;
        }
        iters *= 2;
    }
}

fn frame_thread(stop: &AtomicBool, iters: u64) -> Vec<Duration> {
    let mut times = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        let t = Instant::now();
        std::hint::black_box(work_unit(iters));
        times.push(t.elapsed());
    }
    times
}

fn pct(sorted: &[Duration], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p) as usize].as_secs_f64() * 1e6
}

fn tail(codec: Codec, path: &str, blobs: &[Blob], mode: &str, inflight: usize, limit: usize, iters: u64) -> Result<(Vec<Duration>, Vec<Duration>)> {
    let file = File::open(path)?;
    let map = unsafe { Mmap::map(&file)? };
    evict(path)?;
    let order = shuffled(blobs.len(), 0x1234_5678);
    let order = &order[..limit.min(order.len())];
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let frames = scope.spawn(|| frame_thread(&stop, iters));
        let workers: Vec<_> = (0..inflight)
            .map(|_| {
                scope.spawn(|| -> Result<Vec<Duration>> {
                    let mut times = Vec::new();
                    let mut staging = Vec::new();
                    let mut dst = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&b) = order.get(i) else { break };
                        let blob = &blobs[b];
                        dst.resize(dst.len().max(blob.raw as usize), 0);
                        let t = Instant::now();
                        if mode == "mmap-wn" {
                            let start = blob.offset / 4096 * 4096;
                            map.advise_range(memmap2::Advice::WillNeed, start as usize, (blob.offset + blob.len - start) as usize)?;
                        }
                        let src = if mode == "pread" {
                            staging.resize(blob.len as usize, 0);
                            file.read_exact_at(&mut staging, blob.offset)?;
                            &staging[..]
                        } else {
                            &map[blob.offset as usize..(blob.offset + blob.len) as usize]
                        };
                        codec.decode(src, &mut dst[..blob.raw as usize])?;
                        times.push(t.elapsed());
                    }
                    Ok(times)
                })
            })
            .collect();
        let mut loads = Vec::new();
        for w in workers {
            loads.extend(w.join().unwrap()?);
        }
        stop.store(true, Ordering::Relaxed);
        let mut frames = frames.join().unwrap();
        loads.sort();
        frames.sort();
        Ok((loads, frames))
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 4 && args[3] == "tail" {
        return tail_main(&args[1], &args[2]);
    }
    let [_, bpk_path, dir] = &args[..] else {
        bail!("usage: bpk_codec_bench <bpk> <scratch-dir> [tail]");
    };
    let toc = BpkReader::open(bpk_path)?.toc().clone();
    let bpk = unsafe { Mmap::map(&File::open(bpk_path)?)? };
    let codecs = [Codec::None, Codec::Zstd(1), Codec::Zstd(4), Codec::Lz4, Codec::Lz4Hc(9)];

    for workload in ["group", "mip"] {
        let payloads: Vec<(u64, u64)> = toc
            .entries()
            .iter()
            .filter(|(p, size)| size.is_some() && !p.ends_with(".meta") && !p.ends_with(".descs"))
            .filter(|(p, _)| match workload {
                "group" => p.contains("/groups/") && !p.ends_with("/sdf"),
                _ => p.contains("/textures/"),
            })
            .filter_map(|(p, _)| match toc.get_node(p) {
                Some(BpkNode::File { offset, size }) => Some((*offset, *size)),
                _ => None,
            })
            .filter(|&(o, s)| s >= 4 && bpk[o as usize..o as usize + 4] == [0x28, 0xb5, 0x2f, 0xfd])
            .collect();
        let t = Instant::now();
        let corpus = build(&bpk, &payloads, &codecs, dir, workload)?;
        eprintln!("{workload}: {} blobs, raw {:.1} MiB, encoded in {:.1}s", payloads.len(), corpus.raw_bytes as f64 / 1048576.0, t.elapsed().as_secs_f64());
        for (codec, path, blobs) in &corpus.files {
            let stored: u64 = blobs.iter().map(|b| b.len).sum();
            for cache in ["warm", "cold"] {
                let mut runs = Vec::new();
                for _ in 0..3 {
                    match cache {
                        "warm" => warm(path)?,
                        _ => evict(path)?,
                    }
                    runs.push(run(*codec, path, blobs)?);
                }
                runs.sort_by_key(|r| r.0);
                let (total, cpu, times) = &runs[1];
                let pct = |p: f64| times[((times.len() - 1) as f64 * p) as usize].as_secs_f64() * 1e6;
                println!(
                    "{workload:5} {:9} {cache:4} stored_MiB={:8.1} ratio={:5.2} total_ms={:7.1} cpu_s={:5.2} p50_us={:8.1} p99_us={:9.1}",
                    codec.name(),
                    stored as f64 / 1048576.0,
                    corpus.raw_bytes as f64 / stored as f64,
                    total.as_secs_f64() * 1e3,
                    cpu,
                    pct(0.5),
                    pct(0.99),
                );
            }
            std::fs::remove_file(path)?;
        }
    }
    Ok(())
}

fn payloads(toc: &bnan_resource::bpk::BpkToc, bpk: &Mmap, workload: &str) -> Vec<(u64, u64)> {
    toc.entries()
        .iter()
        .filter(|(p, size)| size.is_some() && !p.ends_with(".meta") && !p.ends_with(".descs"))
        .filter(|(p, _)| match workload {
            "group" => p.contains("/groups/") && !p.ends_with("/sdf"),
            _ => p.contains("/textures/"),
        })
        .filter_map(|(p, _)| match toc.get_node(p) {
            Some(BpkNode::File { offset, size }) => Some((*offset, *size)),
            _ => None,
        })
        .filter(|&(o, s)| s >= 4 && bpk[o as usize..o as usize + 4] == [0x28, 0xb5, 0x2f, 0xfd])
        .collect()
}

fn tail_main(bpk_path: &str, dir: &str) -> Result<()> {
    let toc = BpkReader::open(bpk_path)?.toc().clone();
    let bpk = unsafe { Mmap::map(&File::open(bpk_path)?)? };
    let codecs = [Codec::Zstd(4), Codec::Lz4Hc(9), Codec::Bpkc];
    let iters = calibrate();
    for (workload, limit) in [("group", 4000), ("mip", 400)] {
        let corpus = build(&bpk, &payloads(&toc, &bpk, workload), &codecs, dir, workload)?;
        for inflight in [1, 4] {
            for (codec, path, blobs) in &corpus.files {
                for mode in ["mmap-wn"] {
                    let (loads, frames) = tail(*codec, path, blobs, mode, inflight, limit, iters)?;
                    let over = |p: f64| pct(&frames, p) - 1000.0;
                    println!(
                        "{workload:5} q={inflight} {:8} {:7} load_us p50={:8.1} p99={:9.1} p999={:9.1} max={:9.1} | frame_overrun_us p99={:7.1} p999={:7.1} max={:8.1}",
                        codec.name(),
                        mode,
                        pct(&loads, 0.5),
                        pct(&loads, 0.99),
                        pct(&loads, 0.999),
                        pct(&loads, 1.0),
                        over(0.99),
                        over(0.999),
                        over(1.0),
                    );
                }
            }
        }
        for (_, path, _) in &corpus.files {
            std::fs::remove_file(path)?;
        }
    }
    let stop = AtomicBool::new(false);
    let idle = std::thread::scope(|scope| {
        let h = scope.spawn(|| frame_thread(&stop, iters));
        std::thread::sleep(Duration::from_secs(2));
        stop.store(true, Ordering::Relaxed);
        h.join().unwrap()
    });
    let mut idle = idle;
    idle.sort();
    println!("idle frame_overrun_us p99={:7.1} p999={:7.1} max={:8.1}", pct(&idle, 0.99) - 1000.0, pct(&idle, 0.999) - 1000.0, pct(&idle, 1.0) - 1000.0);
    Ok(())
}
