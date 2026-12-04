//! D3D12 device on the GPU CUDA is running on, created through Streamline's proxied entry points. Windows only.
//!
//! DLSS runs on a D3D12 device; the network runs in CUDA. Both must live on the SAME physical GPU (matched by LUID), otherwise
//! every exchange would cross PCIe. The device and DXGI factory come from `sl.interposer.dll` so Streamline can hook them
//! (mandatory for the Multi Frame Generation swapchain proxy).
use super::sl::Sl;
use anyhow::{bail, Context, Result};
use std::ffi::{c_char, c_void};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_1;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;

/// LUID of CUDA device `ordinal` as the 8 bytes Streamline's `AdapterInfo` wants (LowPart, HighPart, little endian).
pub fn cuda_luid(ordinal: usize) -> Result<[u8; 8]> {
    use cudarc::driver::{result, sys};
    result::init().map_err(|e| anyhow::anyhow!("cuInit: {e:?}"))?;
    let dev = result::device::get(ordinal as i32).map_err(|e| anyhow::anyhow!("cuDeviceGet({ordinal}): {e:?}"))?;
    let mut luid = [0u8; 8];
    let mut mask: u32 = 0;
    let r = unsafe { sys::cuDeviceGetLuid(luid.as_mut_ptr() as *mut c_char, &mut mask, dev) };
    if r != sys::CUresult::CUDA_SUCCESS {
        bail!("cuDeviceGetLuid failed: {r:?} (CUDA exposes the LUID on Windows only)");
    }
    Ok(luid)
}

pub fn luid_bytes(l: windows::Win32::Foundation::LUID) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[..4].copy_from_slice(&l.LowPart.to_le_bytes());
    b[4..].copy_from_slice(&l.HighPart.to_le_bytes());
    b
}

pub struct Dx {
    pub factory: IDXGIFactory1,
    pub adapter: IDXGIAdapter1,
    pub adapter_name: String,
    pub vram_bytes: u64,
    pub luid: [u8; 8],
    pub device: ID3D12Device,
    pub queue: ID3D12CommandQueue,
}

impl Dx {
    /// Creates the factory + device on the adapter whose LUID is `luid` and hands the device to Streamline.
    /// `sl.init()` must already have been called, and nothing may have touched D3D12 / DXGI before it.
    pub fn create(sl: &Sl, luid: [u8; 8]) -> Result<Self> {
        let factory: IDXGIFactory1 = unsafe {
            let mut p: *mut c_void = std::ptr::null_mut();
            (sl.create_dxgi_factory1)(&IDXGIFactory1::IID, &mut p).ok().context("CreateDXGIFactory1 (Streamline proxy)")?;
            IDXGIFactory1::from_raw(p)
        };
        let mut found: Option<(IDXGIAdapter1, String, u64)> = None;
        let mut seen = Vec::new();
        for i in 0.. {
            let a = match unsafe { factory.EnumAdapters1(i) } {
                Ok(a) => a,
                Err(_) => break,
            };
            let d = unsafe { a.GetDesc1() }?;
            let name = String::from_utf16_lossy(&d.Description).trim_end_matches('\0').to_string();
            seen.push(name.clone());
            if luid_bytes(d.AdapterLuid) == luid {
                found = Some((a, name, d.DedicatedVideoMemory as u64));
                break;
            }
        }
        let (adapter, adapter_name, vram_bytes) =
            found.with_context(|| format!("no DXGI adapter matches the CUDA GPU (LUID {luid:02x?}); adapters seen: {seen:?}"))?;
        let device: ID3D12Device = unsafe {
            let mut p: *mut c_void = std::ptr::null_mut();
            (sl.d3d12_create_device)(adapter.as_raw(), D3D_FEATURE_LEVEL_12_1.0, &ID3D12Device::IID, &mut p)
                .ok()
                .context("D3D12CreateDevice (Streamline proxy) at feature level 12.1")?;
            ID3D12Device::from_raw(p)
        };
        sl.set_d3d_device(device.as_raw())?;
        let queue: ID3D12CommandQueue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
        }
        .context("CreateCommandQueue")?;
        Ok(Self { factory, adapter, adapter_name, vram_bytes, luid, device, queue })
    }
}
