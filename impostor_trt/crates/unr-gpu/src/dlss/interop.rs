//! CUDA <-> D3D12 sharing. Windows only.
//!
//! The network runs in CUDA, DLSS in D3D12. They exchange data through LINEAR D3D12 buffers that are also mapped into CUDA
//! (`cuImportExternalMemory` + `cuExternalMemoryGetMappedBuffer`): CUDA writes DLSS' inputs into them / reads its output from
//! them, D3D12 copies between them and the (optimally tiled) textures DLSS needs. Ordering across the two APIs is done with ONE
//! shared `ID3D12Fence` imported into CUDA as an external semaphore: CUDA signals value N when the inputs are written, the D3D12
//! queue waits for N, runs DLSS and signals N+1, CUDA waits for N+1 before it reads the result. No CPU round trip.
use anyhow::{bail, Context, Result};
use cudarc::driver::sys::{self, CUdeviceptr, CUexternalMemory, CUexternalSemaphore, CUstream};
use windows::core::PCWSTR;
use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

fn cu(what: &str, r: sys::CUresult) -> Result<()> {
    if r == sys::CUresult::CUDA_SUCCESS { Ok(()) } else { bail!("{what}: {r:?}") }
}

/// A zero-filled `T` whose enum field `type_` is set before the value is used. `std::mem::zeroed` cannot be used for the CUDA
/// descriptors: their `type_` enums have no variant 0, and current Rust aborts the process on `zeroed` of such a type.
macro_rules! desc_with_type {
    ($t:ty, $ty:expr) => {{
        let mut u = std::mem::MaybeUninit::<$t>::zeroed();
        unsafe {
            std::ptr::addr_of_mut!((*u.as_mut_ptr()).type_).write($ty);
            u.assume_init()
        }
    }};
}

pub const fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) / a * a
}

/// D3D12 requires the row pitch of buffer<->texture copies to be a multiple of 256 bytes
pub const fn row_pitch(width: u32, bytes_per_pixel: u32) -> u32 {
    align_up((width * bytes_per_pixel) as u64, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as u64) as u32
}

/// A linear buffer in a D3D12 DEFAULT heap, also addressable from CUDA as `dptr`.
pub struct SharedBuffer {
    pub resource: ID3D12Resource,
    /// requested size in bytes
    pub size: u64,
    pub dptr: CUdeviceptr,
    ext: CUexternalMemory,
}

impl SharedBuffer {
    pub fn new(device: &ID3D12Device, size: u64) -> Result<Self> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut res: Option<ID3D12Resource> = None;
        unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res) }
            .context("CreateCommittedResource (shared buffer)")?;
        let resource = res.context("CreateCommittedResource returned no resource")?;
        // CUDA wants the size of the whole allocation (rounded up by D3D12), not the requested size
        let alloc = unsafe { device.GetResourceAllocationInfo(0, &[desc]) }.SizeInBytes;
        let handle = unsafe { device.CreateSharedHandle(&resource, None, GENERIC_ALL.0, PCWSTR::null()) }.context("CreateSharedHandle (buffer)")?;
        let mut hd = desc_with_type!(sys::CUDA_EXTERNAL_MEMORY_HANDLE_DESC, sys::CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE);
        hd.handle.win32.handle = handle.0;
        hd.size = alloc;
        hd.flags = sys::CUDA_EXTERNAL_MEMORY_DEDICATED;
        let mut ext: CUexternalMemory = std::ptr::null_mut();
        let r = unsafe { sys::cuImportExternalMemory(&mut ext, &hd) };
        // CUDA keeps its own reference; the NT handle must be closed by us either way
        unsafe { CloseHandle(handle).ok() };
        cu("cuImportExternalMemory (the D3D12 device and the CUDA context must be on the same GPU)", r)?;
        let bd = sys::CUDA_EXTERNAL_MEMORY_BUFFER_DESC { offset: 0, size, flags: 0, reserved: [0; 16] };
        let mut dptr: CUdeviceptr = 0;
        cu("cuExternalMemoryGetMappedBuffer", unsafe { sys::cuExternalMemoryGetMappedBuffer(&mut dptr, ext, &bd) })?;
        Ok(Self { resource, size, dptr, ext })
    }
}

impl Drop for SharedBuffer {
    fn drop(&mut self) {
        unsafe {
            let _ = sys::cuMemFree_v2(self.dptr); // unmaps the buffer mapping
            let _ = sys::cuDestroyExternalMemory(self.ext);
        }
    }
}

/// One D3D12 fence shared with CUDA.
pub struct SharedFence {
    pub fence: ID3D12Fence,
    sem: CUexternalSemaphore,
}

impl SharedFence {
    pub fn new(device: &ID3D12Device) -> Result<Self> {
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_SHARED) }.context("CreateFence (shared)")?;
        let handle = unsafe { device.CreateSharedHandle(&fence, None, GENERIC_ALL.0, PCWSTR::null()) }.context("CreateSharedHandle (fence)")?;
        let mut sd = desc_with_type!(sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC, sys::CUexternalSemaphoreHandleType::CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE);
        sd.handle.win32.handle = handle.0;
        let mut sem: CUexternalSemaphore = std::ptr::null_mut();
        let r = unsafe { sys::cuImportExternalSemaphore(&mut sem, &sd) };
        unsafe { CloseHandle(handle).ok() };
        cu("cuImportExternalSemaphore", r)?;
        Ok(Self { fence, sem })
    }

    /// CUDA side: when everything queued so far on `stream` is done, set the fence to `value`
    pub fn cuda_signal(&self, stream: CUstream, value: u64) -> Result<()> {
        let mut p: sys::CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS = unsafe { std::mem::zeroed() };
        p.params.fence.value = value;
        cu("cuSignalExternalSemaphoresAsync", unsafe { sys::cuSignalExternalSemaphoresAsync(&self.sem, &p, 1, stream) })
    }
    /// CUDA side: make `stream` wait until the fence reaches `value` (signalled by the D3D12 queue)
    pub fn cuda_wait(&self, stream: CUstream, value: u64) -> Result<()> {
        let mut p: sys::CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS = unsafe { std::mem::zeroed() };
        p.params.fence.value = value;
        cu("cuWaitExternalSemaphoresAsync", unsafe { sys::cuWaitExternalSemaphoresAsync(&self.sem, &p, 1, stream) })
    }
}

impl Drop for SharedFence {
    fn drop(&mut self) {
        let _ = unsafe { sys::cuDestroyExternalSemaphore(self.sem) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pitch_is_256_aligned() {
        assert_eq!(row_pitch(256, 8), 2048);
        assert_eq!(row_pitch(192, 4), 768);
        assert_eq!(row_pitch(100, 8), 1024); // 800 -> 1024
        assert_eq!(row_pitch(8, 8) % 256, 0);
    }
}
