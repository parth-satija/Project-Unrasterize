// The engine lives in the workspace crates; these aliases keep the historical `crate::pipeline::...` paths of the app modules.
use unr_assets::asset;
#[cfg(feature = "dlss")]
use unr_gpu::dlss;
use unr_gpu::{pipeline, trt};
use unr_math::geom;
use unr_render::{scene, sr_plan};

mod bench_all;
mod bench_scene;
mod gui;
mod prep;
mod scene_cli;
mod session;
mod settings;
mod tools;
mod viewer;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "impostor_trt",
    about = "Rust + TensorRT runner for the neural impostor. Run it without arguments for the desktop GUI \
             (checkpoint -> ONNX -> TensorRT engine -> viewer, all in one window)."
)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Desktop GUI (default when no command is given)
    Gui,
    /// ONNX -> TensorRT engine (run once per checkpoint / GPU / TensorRT version; the GUI does this for you)
    Build(BuildArgs),
    /// Interactive command-line viewer
    Run(RunArgs),
    /// Headless throughput + per-stage timing
    Bench(BenchArgs),
    /// Parity check against a frame frozen by tools/dump_reference.py
    Check(CheckArgs),
    /// Scene files (.uscn): validate, fmt, diff, bake, import-json
    Scene {
        #[command(subcommand)]
        cmd: scene_cli::SceneCmd,
    },
    /// What DLSS can do on this machine (Super Resolution, Multi Frame Generation, DLSS 5); needs the Streamline DLLs
    #[cfg(all(feature = "dlss", windows))]
    DlssInfo(DlssInfoArgs),
    /// Upscale a synthetic object through the real CUDA -> D3D12 -> DLSS path and measure the result (add --sweep to calibrate)
    #[cfg(all(feature = "dlss", windows))]
    DlssSelftest(DlssSelftestArgs),
}

#[cfg(all(feature = "dlss", windows))]
#[derive(Args)]
struct DlssSelftestArgs {
    #[arg(long)]
    sl_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    app_id: u32,
    #[arg(long, default_value_t = 0)]
    cuda_device: usize,
    /// resolution the synthetic object is rendered at
    #[arg(long, default_value_t = 192)]
    render: u32,
    /// resolution DLSS upscales it to
    #[arg(long, default_value_t = 384)]
    out: u32,
    /// frames per configuration (DLSS needs history to converge)
    #[arg(long, default_value_t = 40)]
    frames: u32,
    /// try all four motion-vector / jitter sign conventions and report the best
    #[arg(long)]
    sweep: bool,
    /// write the ground truth and DLSS results as PPM images into this folder
    #[arg(long)]
    dump: Option<PathBuf>,
    #[arg(long)]
    verbose: bool,
}

#[cfg(all(feature = "dlss", windows))]
#[derive(Args)]
struct DlssInfoArgs {
    /// folder holding sl.interposer.dll (default: $STREAMLINE_DIR, next to the exe, third_party/streamline/bin/x64)
    #[arg(long)]
    sl_dir: Option<PathBuf>,
    /// NVIDIA-issued application id (required by NGX features in shipping builds)
    #[arg(long, default_value_t = 0)]
    app_id: u32,
    /// CUDA device the network runs on
    #[arg(long, default_value_t = 0)]
    cuda_device: usize,
    /// highest native network resolution (SR is only used above it)
    #[arg(long, default_value_t = 256)]
    native_cap: u32,
    /// Streamline verbose logging
    #[arg(long)]
    verbose: bool,
}

#[derive(Args)]
struct BuildArgs {
    #[arg(long)]
    onnx: PathBuf,
    #[arg(long)]
    engine: PathBuf,
    /// TensorRT builder optimisation level 0-5 (5 = slowest build, fastest engine)
    #[arg(long, default_value_t = 5)]
    opt_level: i32,
    #[arg(long, default_value_t = 4096)]
    workspace_mb: usize,
    /// build a DYNAMIC-resolution engine from an ONNX exported with `export_onnx.py --dynamic` (one engine, any size in
    /// --res-min..=--res-max, multiples of 8)
    #[arg(long)]
    dynamic: bool,
    #[arg(long, default_value_t = 32)]
    res_min: i32,
    /// resolution the kernels are tuned for (most used size)
    #[arg(long, default_value_t = 128)]
    res_opt: i32,
    #[arg(long, default_value_t = 256)]
    res_max: i32,
}

#[derive(Args, Clone)]
struct DataArgs {
    /// engine file; repeat it to load several target resolutions of a --multires model (the first one is shown first)
    #[arg(long, default_value = "engines/impostor_k3_fp16.engine")]
    engine: Vec<PathBuf>,
    #[arg(long, default_value = "../gpu_cache")]
    cache_dir: PathBuf,
    #[arg(long, default_value = "../assets2")]
    data_root: PathBuf,
    #[arg(long, default_value = "../runs/impostor/calib_cache")]
    calib_dir: PathBuf,
    /// start asset (default: first held-out asset)
    #[arg(long)]
    asset: Option<String>,
    /// do not capture a CUDA graph (debugging)
    #[arg(long)]
    no_graph: bool,
}

#[derive(Args)]
struct RunArgs {
    #[command(flatten)]
    d: DataArgs,
    /// integer upscale of the network frame (ignored with --tile)
    #[arg(long, default_value_t = 3)]
    scale: u32,
    /// size of one image tile in pixels (default: network resolution x scale)
    #[arg(long)]
    tile: Option<u32>,
    /// render every frame even when nothing changed (FPS benchmarking)
    #[arg(long)]
    continuous: bool,
    /// present the frame just submitted instead of the previous one (lower latency, lower throughput)
    #[arg(long)]
    sync: bool,
    /// frame limiter, 0 = unlimited
    #[arg(long, default_value_t = 0.0)]
    max_fps: f64,
}

#[derive(Args)]
struct BenchArgs {
    #[command(flatten)]
    d: DataArgs,
    #[arg(long, default_value_t = 2000)]
    frames: usize,
}

#[derive(Args)]
struct CheckArgs {
    #[command(flatten)]
    d: DataArgs,
    /// folder written by tools/dump_reference.py
    #[arg(long)]
    reference: PathBuf,
}

/// Loads the metadata of every engine; returns the base meta (of the first), the (resolution, file) list, and the first resolution.
fn load_engines(d: &DataArgs) -> Result<(pipeline::Meta, Vec<(usize, PathBuf)>)> {
    let mut list: Vec<(usize, PathBuf)> = Vec::new();
    let mut base: Option<pipeline::Meta> = None;
    for e in &d.engine {
        let m = pipeline::Meta::load(e)?;
        if let Some(b) = &base {
            if b.k != m.k || b.src_res() != m.src_res() || (b.fov_rad - m.fov_rad).abs() > 1e-9 || b.arch != m.arch {
                bail!("{} does not belong to the same model as {} (different model type / K / source resolution / camera)", e.display(), d.engine[0].display());
            }
        } else {
            base = Some(m.clone());
        }
        list.extend(m.expand(e)); // a dynamic engine serves every multiple of 8 in its range (first entry = its own `res`)
    }
    let base = base.context("no --engine given")?;
    println!(
        "[model] {} | {} | {} weights | {} | {} | target {} px (source {} px) | K={} | fov {:.1} deg",
        base.ckpt, base.arch_label(), base.weights, base.precision, if base.multires { "multires" } else { "standard" },
        list.iter().map(|(r, _)| r.to_string()).collect::<Vec<_>>().join("/"), base.src_res(), base.k, base.fov_rad.to_degrees()
    );
    Ok((base, list))
}

fn setup(d: &DataArgs) -> Result<(pipeline::Pipeline, pipeline::Meta)> {
    let (meta, list) = load_engines(d)?;
    let mut mv = 0;
    for n in asset::list_assets(&d.cache_dir)? {
        mv = mv.max(asset::peek_views(&d.cache_dir.join(format!("{n}.gzc")))?);
    }
    let initial = list[0].0;
    let pipe = pipeline::Pipeline::new(&meta, &list, initial, mv, !d.no_graph)?;
    Ok((pipe, meta))
}

fn load_start(d: &DataArgs, meta: &pipeline::Meta) -> Result<asset::HostAsset> {
    let names = asset::list_assets(&d.cache_dir)?;
    let name = d.asset.clone().or_else(|| names.iter().find(|n| meta.split.get(*n).map(|s| s == "VAL").unwrap_or(false)).cloned()).unwrap_or_else(|| names[0].clone());
    asset::load_asset(&name, &d.cache_dir, &d.data_root, &d.calib_dir, meta.src_res(), meta.fov_rad).with_context(|| format!("loading asset {name}"))
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        None | Some(Cmd::Gui) => gui::run()?,
        Some(Cmd::Build(a)) => {
            println!("[build] {} -> {} (this takes a few minutes at opt-level {})", a.onnx.display(), a.engine.display(), a.opt_level);
            if a.dynamic {
                if a.res_min < 16 || a.res_min > a.res_max {
                    bail!("--res-min {} must be between 16 and --res-max {}", a.res_min, a.res_max);
                }
                let opt = a.res_opt.clamp(a.res_min, a.res_max);
                println!("[build] dynamic resolution {}..={} px (tuned for {opt})", a.res_min, a.res_max);
                trt::build_dynamic_with_progress(&a.onnx, &a.engine, a.opt_level, a.workspace_mb, (a.res_min, opt, a.res_max), &mut |_, _, _| true)?;
            } else {
                trt::build(&a.onnx, &a.engine, a.opt_level, a.workspace_mb)?;
            }
            println!("[build] done. Keep {} next to the engine.", a.engine.with_extension("meta.json").display());
        }
        Some(Cmd::Run(a)) => {
            let (meta, list) = load_engines(&a.d)?;
            let initial = list[0].0;
            let tile = a.tile.unwrap_or(initial as u32 * a.scale.clamp(1, 4));
            let dirs = session::DataDirs { cache_dir: a.d.cache_dir.clone(), data_root: a.d.data_root.clone(), calib_dir: a.d.calib_dir.clone() };
            let s = session::Session::new(meta, list, initial, dirs, a.d.asset.clone(), tile, !a.d.no_graph)?;
            viewer::run(viewer::Config { continuous: a.continuous, sync: a.sync, max_fps: a.max_fps }, s)?;
        }
        Some(Cmd::Bench(a)) => {
            let (mut pipe, meta) = setup(&a.d)?;
            let mut asset = load_start(&a.d, &meta)?;
            pipe.load_asset(&asset)?;
            tools::bench(&mut pipe, &mut asset, a.frames)?;
        }
        #[cfg(all(feature = "dlss", windows))]
        Some(Cmd::DlssInfo(a)) => {
            dlss::probe::run(&dlss::probe::ProbeArgs {
                sl_dir: a.sl_dir,
                app_id: a.app_id,
                verbose: a.verbose,
                cuda_ordinal: a.cuda_device,
                native_cap: a.native_cap,
                out_sizes: vec![a.native_cap * 2, a.native_cap * 3],
            })?;
        }
        #[cfg(all(feature = "dlss", windows))]
        Some(Cmd::DlssSelftest(a)) => {
            dlss::selftest::run(&dlss::selftest::SelfTestArgs {
                sl_dir: a.sl_dir,
                app_id: a.app_id,
                verbose: a.verbose,
                cuda_ordinal: a.cuda_device,
                render: a.render,
                out: a.out,
                frames: a.frames,
                sweep: a.sweep,
                dump: a.dump,
            })?;
        }
        Some(Cmd::Scene { cmd }) => scene_cli::run(cmd)?,
        Some(Cmd::Check(a)) => {
            let (mut pipe, meta) = setup(&a.d)?;
            let rm: serde_json::Value = serde_json::from_slice(&std::fs::read(a.reference.join("meta.json"))?)?;
            let mut d = a.d.clone();
            d.asset = rm["asset"].as_str().map(|s| s.to_string());
            let mut asset = load_start(&d, &meta)?;
            pipe.load_asset(&asset)?;
            tools::check(&mut pipe, &mut asset, &a.reference)?;
        }
    }
    Ok(())
}
