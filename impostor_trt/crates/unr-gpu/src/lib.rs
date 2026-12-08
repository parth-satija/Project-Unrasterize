//! GPU boundary: CUDA context / streams, kernels.cu, TensorRT (trt.rs + csrc/trt_shim.cpp), DLSS / Streamline.
//! Owns: every `unsafe` block and device handle. Must not depend on: world / render / app crates.
//! Inside this crate the old module paths (`crate::asset`, `crate::geom`) still resolve through these aliases.
pub(crate) use unr_assets::asset;
pub(crate) use unr_math::geom;

#[cfg(feature = "dlss")]
pub mod dlss;
pub mod pipeline;
pub mod scene_layout;
pub mod trt;

/// Name of CUDA device 0, or `None` when there is no usable CUDA GPU / driver.
pub fn device_name() -> Option<String> {
    cudarc::driver::CudaContext::new(0).ok().and_then(|c| c.name().ok())
}

#[cfg(test)]
mod layout_tests {
    #[test]
    fn kernels_do_not_redefine_the_generated_layout() {
        let header = crate::scene_layout::header();
        let names: Vec<&str> = header.lines().filter_map(|l| l.strip_prefix("#define ")?.split(' ').next()).collect();
        for line in include_str!("kernels.cu").lines() {
            if let Some(rest) = line.trim_start().strip_prefix("#define ") {
                let name = rest.split_whitespace().next().unwrap_or("");
                assert!(!names.contains(&name), "kernels.cu redefines {name}");
            }
        }
    }
}
