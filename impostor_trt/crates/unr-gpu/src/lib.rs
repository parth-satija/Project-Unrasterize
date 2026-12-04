//! GPU boundary: CUDA context / streams, kernels.cu, TensorRT (trt.rs + csrc/trt_shim.cpp), DLSS / Streamline.
//! Owns: every `unsafe` block and device handle. Must not depend on: world / render / app crates.
//! Inside this crate the old module paths (`crate::asset`, `crate::geom`) still resolve through these aliases.
pub(crate) use unr_assets::asset;
pub(crate) use unr_math::geom;

#[cfg(feature = "dlss")]
pub mod dlss;
pub mod pipeline;
pub mod trt;

/// Name of CUDA device 0, or `None` when there is no usable CUDA GPU / driver.
pub fn device_name() -> Option<String> {
    cudarc::driver::CudaContext::new(0).ok().and_then(|c| c.name().ok())
}
