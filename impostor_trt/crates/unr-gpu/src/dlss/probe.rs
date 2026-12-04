//! `dlss-info`: what this machine can do. Loads Streamline, creates the D3D12 device on the CUDA GPU and asks every feature
//! whether it is supported, what it needs, and (for Super Resolution) whether the engine's native resolution fits DLSS's range.
//! Windows only. This is the first thing to run after dropping the Streamline DLLs in place: it exercises the loader, the
//! struct ABI, adapter matching and device creation on real hardware without rendering anything.
use super::abi::*;
use super::d3d::{cuda_luid, Dx};
use super::sl::{locate_dir, InitCfg, Sl};
use anyhow::Result;
use std::path::PathBuf;

pub struct ProbeArgs {
    pub sl_dir: Option<PathBuf>,
    pub app_id: u32,
    pub verbose: bool,
    pub cuda_ordinal: usize,
    /// highest native network resolution (the LOD ladder cap): SR is only used above it
    pub native_cap: u32,
    /// output sizes to test SR against
    pub out_sizes: Vec<u32>,
}

fn ver(v: &Version) -> String {
    format!("{}.{}.{}", v.major, v.minor, v.build)
}

pub fn run(a: &ProbeArgs) -> Result<()> {
    let luid = cuda_luid(a.cuda_ordinal)?;
    let dir = locate_dir(a.sl_dir.as_deref())?;
    println!("Streamline  : {}", dir.display());
    let mut sl = Sl::load(&dir)?;
    let feats = vec![FEATURE_DLSS, FEATURE_DLSS_G, FEATURE_REFLEX, FEATURE_PCL, FEATURE_DLSS_NR];
    sl.init(&InitCfg { app_id: a.app_id, features: feats, verbose: a.verbose, show_console: false, log_dir: None })?;
    sl.resolve_feature_functions();
    let dx = Dx::create(&sl, luid)?;
    println!("GPU         : {} ({} MiB), LUID {:02x?}", dx.adapter_name, dx.vram_bytes >> 20, luid);

    let row = |name: &str, f: Feature| {
        let r = sl.feature_supported(f, luid);
        let ok = r == SL_OK;
        println!("{name:<28}: {}", if ok { "supported".to_string() } else { format!("NOT supported -> {} ({r})", result_name(r)) });
        if let Ok(v) = sl.version(f) {
            println!("{:<28}  plugin {} / NGX {}", "", ver(&v.version_sl), ver(&v.version_ngx));
        }
        if let Ok(q) = sl.requirements(f) {
            let ndet = ver(&q.driver_version_detected);
            let nreq = ver(&q.driver_version_required);
            println!("{:<28}  driver {ndet} (needs >= {nreq}), up to {} viewport(s), {} required tag(s)", "", q.max_num_viewports, q.num_required_tags);
        }
        ok
    };
    println!();
    let sr = row("DLSS Super Resolution", FEATURE_DLSS);
    let mfg = row("DLSS Multi Frame Generation", FEATURE_DLSS_G);
    let rfx = row("Reflex (required by MFG)", FEATURE_REFLEX);
    let pcl = row("PCL (required by MFG)", FEATURE_PCL);
    println!();
    let nr = sl.feature_supported(FEATURE_DLSS_NR, luid);
    println!(
        "DLSS 5 (neural rendering)   : {}",
        if nr == SL_OK {
            "the plugin loads on this machine, but its API (header, options, constants) is not public, so this program cannot drive it".to_string()
        } else {
            format!("not available -> {} ({nr}); its API is not public either, so nothing here can use it", result_name(nr))
        }
    );

    if sr && sl.has_dlss() {
        println!("\nSuper Resolution render-size ranges (native cap = {} px, SR is only used above it):", a.native_cap);
        for &out in &a.out_sizes {
            for (label, mode) in [("ultra-perf", DLSS_ULTRA_PERFORMANCE), ("perf", DLSS_MAX_PERFORMANCE), ("balanced", DLSS_BALANCED), ("quality", DLSS_MAX_QUALITY)] {
                let mut o = DlssOptions::new();
                o.mode = mode;
                o.output_width = out;
                o.output_height = out;
                match sl.dlss_optimal_settings(&o) {
                    Ok(s) => {
                        let fits = (s.render_width_min..=s.render_width_max).contains(&a.native_cap);
                        println!(
                            "  out {out:>4} {label:<10}: optimal render {:>4}, allowed {:>4}..{:<4}  native cap {} -> {}",
                            s.optimal_render_width,
                            s.render_width_min,
                            s.render_width_max,
                            a.native_cap,
                            if fits { "fits" } else { "OUTSIDE the range" }
                        );
                    }
                    Err(e) => println!("  out {out:>4} {label:<10}: {e}"),
                }
            }
        }
    }
    if mfg && sl.has_dlssg() {
        match sl.dlssg_state(0, None) {
            Ok(s) => println!(
                "\nMulti Frame Generation: up to {} generated frame(s) per rendered frame ({}x), min width/height {}, vsync {}, dynamic MFG {}, est. VRAM {} MiB, status {:#x}",
                s.num_frames_to_generate_max,
                s.num_frames_to_generate_max + 1,
                s.min_width_or_height,
                if s.is_vsync_support_available != 0 { "ok" } else { "n/a" },
                if s.is_dynamic_mfg_supported != 0 { "yes" } else { "no" },
                s.estimated_vram_usage_in_bytes >> 20,
                s.status
            ),
            Err(e) => println!("\nMulti Frame Generation state: {e}"),
        }
    }
    if !(sr && mfg && rfx && pcl) {
        println!("\nHints: DLSS needs an RTX GPU and a current NVIDIA driver; Multi Frame Generation also needs hardware-accelerated GPU scheduling (Windows Settings > System > Display > Graphics) and the nvngx_dlssg.dll / sl.dlss_g.dll / sl.reflex.dll / sl.pcl.dll files next to sl.interposer.dll.");
    }
    Ok(())
}
