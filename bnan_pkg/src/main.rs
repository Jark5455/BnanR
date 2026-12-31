use std::io::Write;

use clap::*;
use anyhow::*;
use cgmath::*;

use exr::prelude::*;

use bnan_resource::bpk::{codec, BpkNode, BpkWriter};
use bnan_resource::io::{write_bpk, BpkReader};
use rayon::prelude::*;

mod bcn;
mod importer;

#[cfg(test)]
mod test;
mod clusterlod;
mod sdf;

#[derive(Parser)]
#[command(name = "bpk")]
#[command(about = "CLI tool for managing .bpk archives", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Create {
        #[arg(help = "Path to the .bpk archive to create")]
        archive_path: std::path::PathBuf,
        
        #[arg(long, help = "Overwrite if exists")]
        force: bool,
    },

    List {
        #[arg(help = "Path to the .bpk archive")]
        archive_path: std::path::PathBuf,
    },

    Add {
        #[arg(help = "Path to the .bpk archive")]
        archive_path: std::path::PathBuf,
        
        #[arg(help = "Path to the file on disk to add")]
        source_path: std::path::PathBuf,
        
        #[arg(help = "Path inside the archive (e.g. 'textures/sky.png')")]
        internal_path: String,
        
        #[arg(long, help = "Overwrite if exists in archive")]
        overwrite: bool,
    },

    AddMesh {
        #[arg(help = "Path to the .bpk archive")]
        archive_path: std::path::PathBuf,

        #[arg(help = "Path to the mesh file on disk")]
        mesh_path: std::path::PathBuf,

        #[arg(help = "Directory inside the archive to place buffers (e.g. 'models/bunny')")]
        internal_dir: String,
    },

    AddImage {
        #[arg(help = "Path to the .bpk archive")]
        archive_path: std::path::PathBuf,
        
        #[arg(help = "Path to the image file on disk")]
        image_path: std::path::PathBuf,
        
        #[arg(help = "Path inside the archive (e.g. 'textures/sky.bnan')")]
        internal_path: String,
    },

    Remove {
        #[arg(help = "Path to the .bpk archive")]
        archive_path: std::path::PathBuf,
        
        #[arg(help = "Path inside the archive to remove")]
        internal_path: String,
    },

    Read {
        #[arg(help = "Path to the .bpk archive")]
        archive_path: std::path::PathBuf,
        
        #[arg(help = "Path inside the archive to read")]
        internal_path: String,
        
        #[arg(short, long, help = "Output file path (default: stdout)")]
        output: Option<std::path::PathBuf>,
    },

    AddMeshletMesh {
        #[arg(help = "Path to the .bpk archive")]
        archive_path: std::path::PathBuf,

        #[arg(help = "Path to the mesh file on disk")]
        mesh_path: std::path::PathBuf,

        #[arg(help = "Directory inside archive for meshlet data (e.g. 'models/bunny')")]
        internal_dir: String,
    },

    MergeScenes {
        #[arg(help = "Path to the .bpk archive")]
        archive_path: std::path::PathBuf,

        #[arg(help = "Path to the first scene (e.g. 'scenes/main')")]
        scene_a: String,

        #[arg(help = "Path to the second scene (e.g. 'scenes/addon')")]
        scene_b: String,

        #[arg(help = "Path for the merged scene (e.g. 'scenes/merged')")]
        output: String,
    },

    Recompress {
        #[arg(help = "Path to the .bpk archive whose zstd payloads are re-encoded as chunked lz4hc")]
        archive_path: std::path::PathBuf,
    },
}

#[compio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Create { archive_path, force } => {
            if archive_path.exists() && !force {
                return Err(anyhow!("File {:?} already exists. Use --force to overwrite.", archive_path));
            }
            write_bpk(&BpkWriter::new(), None, &archive_path).await?;
            println!("Created empty archive: {:?}", archive_path);
        }
        Commands::List { archive_path } => {
            let reader = BpkReader::open(&archive_path)?;
            println!("Contents of {:?}:", archive_path);
            for (path, size) in reader.toc().entries() {
                match size {
                    Some(size) => println!("FILE {} ({} bytes)", path, size),
                    None => println!("DIR  {}", path),
                }
            }
        }
        Commands::Add { archive_path, source_path, internal_path, overwrite } => {
            let source = match archive_path.exists() {
                true => Some(BpkReader::open(&archive_path)?),
                false => None,
            };
            let mut archive = source.as_ref().map_or_else(BpkWriter::new, |s| BpkWriter::from_toc(s.toc()));

            if !overwrite && archive.contains(&internal_path) {
                 return Err(anyhow!("Path '{}' already exists in archive. Use --overwrite to replace.", internal_path));
            }

            importer::import_auto(&mut archive, &source_path, &internal_path)?;

            write_bpk(&archive, source.as_ref(), &archive_path).await?;
        }
        Commands::AddMesh { archive_path: _, mesh_path: _, internal_dir: _ } => {
            println!("Deprecated: Use 'add' command instead which auto-detects mesh files.");
            // We can redirect or just fail. For now let's just error to encourage usage of new command
            bail!("Deprecated command. Please use 'bpk add' instead.");
        }
        Commands::AddImage { archive_path: _, image_path: _, internal_path: _ } => {
             println!("Deprecated: Use 'add' command instead which auto-detects image files.");
             bail!("Deprecated command. Please use 'bpk add' instead.");
        }
        Commands::Remove { archive_path, internal_path } => {
             let source = BpkReader::open(&archive_path)?;
             let mut archive = BpkWriter::from_toc(source.toc());
             match archive.remove(&internal_path) {
                 true => {
                     write_bpk(&archive, Some(&source), &archive_path).await?;
                     println!("Removed '{}' from archive.", internal_path);
                 }
                 false => println!("Path '{}' not found in archive.", internal_path),
             }
        }
        Commands::Read { archive_path, internal_path, output } => {
            let reader = BpkReader::open(&archive_path)?;
            let data = reader.span(&[&internal_path])?.read_file(&internal_path)?;
            
            if let Some(out_path) = output {
                std::fs::write(&out_path, data)?;
                println!("Extracted '{}' to {:?}", internal_path, out_path);
            } else {
                std::io::stdout().write_all(&data)?;
            }
        }
        Commands::MergeScenes { archive_path, scene_a, scene_b, output } => {
            let source = BpkReader::open(&archive_path)?;
            let header_a = source.span(&[format!("{scene_a}/scene.meta")])?.load_scene(&scene_a)?;
            let header_b = source.span(&[format!("{scene_b}/scene.meta")])?.load_scene(&scene_b)?;
            let mut archive = BpkWriter::from_toc(source.toc());
            importer::merge_scenes(&mut archive, &scene_a, &scene_b, header_a, header_b, &output)?;
            write_bpk(&archive, Some(&source), &archive_path).await?;
        }
        Commands::Recompress { archive_path } => {
            let source = BpkReader::open(&archive_path)?;
            let toc = source.toc().clone();
            let legacy: Vec<String> = toc.entries().into_iter()
                .filter(|(path, size)| size.is_some() && toc.contains(&format!("{path}.meta")))
                .map(|(path, _)| path)
                .filter(|path| source.span(&[path]).and_then(|span| Ok(codec::is_legacy_zstd(span.file(path)?))).unwrap_or(false))
                .collect();
            let encoded = legacy.par_iter()
                .map(|path| {
                    let span = source.span(&[path])?;
                    let payload = span.file(path)?;
                    let raw = codec::decompress(payload, codec::decompressed_len(payload)?)?;
                    Ok((path.clone(), codec::compress(&raw)?))
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            let mut archive = BpkWriter::from_toc(&toc);
            let (mut before, mut after) = (0u64, 0u64);
            for (path, bytes) in encoded {
                if let Some(BpkNode::File { size, .. }) = toc.get_node(&path) {
                    before += size;
                }
                after += bytes.len() as u64;
                archive.add_item(&path, bytes)?;
            }
            write_bpk(&archive, Some(&source), &archive_path).await?;
            println!("Re-encoded {} payloads: {} -> {} bytes", legacy.len(), before, after);
        }
        Commands::AddMeshletMesh { archive_path: _, mesh_path: _, internal_dir: _ } => {
            println!("Deprecated: Use 'add' command instead which auto-detects mesh files.");
            bail!("Deprecated command. Please use 'bpk add' instead.");
        }
    }

    Ok(())
}
