//! Compiles the tiny C++ TensorRT shim (csrc/trt_shim.cpp) and links TensorRT.
//!
//! Environment:
//!   TENSORRT_DIR   TensorRT root (contains include/ and lib/)                 [required]
//!   CUDA_PATH      CUDA toolkit root (cuda_runtime_api.h is included by NvInfer.h) [required]
//!   TRT_LIB_SUFFIX library name suffix, default "_10" on Windows, "" elsewhere (TensorRT 10.x)
//!   IMPOSTOR_NO_TRT=1   skip everything (only useful for `cargo check` on a machine without TensorRT)
//!   IMPOSTOR_NO_PROGRESS=1   compile the shim without the IProgressMonitor part (no build progress bar / cancel in the GUI)
use std::{env, path::PathBuf};

#[allow(dead_code)]
#[path = "src/scene_layout.rs"]
mod scene_layout;

fn first_env(names: &[&str]) -> Option<PathBuf> {
    names.iter().find_map(|n| env::var_os(n).map(PathBuf::from))
}

fn main() {
    // the scene layout header kernels.cu is compiled with (needed even without TensorRT, so before the early return)
    println!("cargo:rerun-if-changed=src/scene_layout.rs");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    std::fs::write(out.join("scene_layout.h"), scene_layout::header()).expect("writing scene_layout.h");

    println!("cargo:rerun-if-changed=csrc/trt_shim.cpp");
    for v in ["TENSORRT_DIR", "TRT_DIR", "CUDA_PATH", "CUDA_HOME", "TRT_LIB_SUFFIX", "IMPOSTOR_NO_TRT", "IMPOSTOR_NO_PROGRESS"] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    if env::var_os("IMPOSTOR_NO_TRT").is_some() {
        println!("cargo:warning=IMPOSTOR_NO_TRT is set: the TensorRT shim is NOT built; the binary will not link.");
        return;
    }

    let trt = first_env(&["TENSORRT_DIR", "TRT_DIR"])
        .unwrap_or_else(|| panic!("set TENSORRT_DIR to your TensorRT folder (the one with include\\ and lib\\)"));
    let cuda = first_env(&["CUDA_PATH", "CUDA_HOME"])
        .unwrap_or_else(|| panic!("set CUDA_PATH to your CUDA toolkit folder"));
    let trt_inc = trt.join("include");
    let cuda_inc = cuda.join("include");
    assert!(trt_inc.join("NvInfer.h").exists(), "NvInfer.h not found in {}", trt_inc.display());
    assert!(cuda_inc.join("cuda_runtime_api.h").exists(), "cuda_runtime_api.h not found in {}", cuda_inc.display());

    let mut shim = cc::Build::new();
    shim.cpp(true).std("c++17").file("csrc/trt_shim.cpp").include(&trt_inc).include(&cuda_inc).warnings(false);
    if env::var_os("IMPOSTOR_NO_PROGRESS").is_some() {
        shim.define("IMPOSTOR_NO_PROGRESS", None);
    }
    shim.compile("trt_shim");

    let windows = env::var("CARGO_CFG_TARGET_OS").map(|s| s == "windows").unwrap_or(false);
    // Library names carry the major version on Windows (nvinfer_10.lib, nvinfer_11.lib): detect it from the folder.
    let mut suffix = env::var("TRT_LIB_SUFFIX").ok();
    if suffix.is_none() {
        let found = std::fs::read_dir(trt.join("lib")).ok().and_then(|rd| {
            rd.filter_map(|e| e.ok())
                .filter_map(|e| e.file_name().to_str().map(|s| s.to_string()))
                .find_map(|n| {
                    let stem = n.strip_suffix(".lib").or_else(|| n.strip_suffix(".dll"))?;
                    let v = stem.strip_prefix("nvinfer_")?;
                    v.chars().all(|c| c.is_ascii_digit()).then(|| format!("_{v}"))
                })
        });
        suffix = found;
    }
    let suffix = suffix.unwrap_or_else(|| if windows { "_10".into() } else { String::new() });
    println!("cargo:rustc-link-search=native={}", trt.join("lib").display());
    println!("cargo:rustc-link-lib=dylib=nvinfer{suffix}");
    println!("cargo:rustc-link-lib=dylib=nvonnxparser{suffix}");
}
