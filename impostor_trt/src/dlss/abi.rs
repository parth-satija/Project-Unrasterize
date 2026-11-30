//! #[repr(C)] mirrors of the Streamline 2.14 structs this program needs (core, DLSS-SR, DLSS-G, PCL, Reflex).
//!
//! Layouts are not trusted: `abi_layout_tests.rs` is generated from the real SDK headers (tools/sl_abi/gen.py) and
//! `cargo test dlss::abi` fails if any size / offset here differs. Defaults replicate the C++ member initialisers
//! (sl::float2() etc. default to INVALID_FLOAT, sl::Boolean to eInvalid): Streamline rejects constants it considers unset.
//!
//! This file is plain data and compiles on every platform; only `sl.rs` (the dynamic loader) is Windows-only.
#![allow(dead_code)]
use super::abi_guids::*;
use std::ffi::{c_char, c_void};
use std::ptr::null_mut;

pub const INVALID_FLOAT: f32 = f32::MAX; // 3.40282346638528859811704183484516925440e38f
pub const INVALID_UINT: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StructType {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

/// sl::BaseStructure: { next*, GUID, size_t version } = 32 bytes. (A u32 version would silently corrupt every struct.)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaseStructure {
    pub next: *mut BaseStructure,
    pub struct_type: StructType,
    pub struct_version: usize,
}
impl BaseStructure {
    pub const fn new(t: StructType, version: usize) -> Self {
        Self { next: null_mut(), struct_type: t, struct_version: version }
    }
}

/// sl::FrameToken is an abstract C++ class (it has a vtable): it is only ever created by Streamline. Opaque on our side.
#[repr(C)]
pub struct FrameToken {
    _opaque: [u8; 0],
}

// ---- plain value types ------------------------------------------------------------------------------------------------
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Float2 {
    pub x: f32,
    pub y: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Float3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Float4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}
/// row-major, like sl::float4x4
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Float4x4 {
    pub row: [Float4; 4],
}
impl Float2 {
    pub const INVALID: Self = Self { x: INVALID_FLOAT, y: INVALID_FLOAT };
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}
impl Float3 {
    pub const INVALID: Self = Self { x: INVALID_FLOAT, y: INVALID_FLOAT, z: INVALID_FLOAT };
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
}
impl Float4 {
    pub const INVALID: Self = Self { x: INVALID_FLOAT, y: INVALID_FLOAT, z: INVALID_FLOAT, w: INVALID_FLOAT };
}
impl Float4x4 {
    pub const INVALID: Self = Self { row: [Float4::INVALID; 4] };
    /// from a row-major [[f32;4];4]
    pub fn from_rows(m: [[f32; 4]; 4]) -> Self {
        let r = |i: usize| Float4 { x: m[i][0], y: m[i][1], z: m[i][2], w: m[i][3] };
        Self { row: [r(0), r(1), r(2), r(3)] }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extent {
    pub top: u32,
    pub left: u32,
    pub width: u32,
    pub height: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Version {
    pub major: u32,
    pub minor: u32,
    pub build: u32,
}

/// sl::Boolean is `enum : char`
pub type Boolean = i8;
pub const B_FALSE: Boolean = 0;
pub const B_TRUE: Boolean = 1;
pub const B_INVALID: Boolean = 2;
pub fn boolean(b: bool) -> Boolean {
    if b { B_TRUE } else { B_FALSE }
}

// ---- enums (as constants: the C++ ones are `enum class : uint32_t` or plain enums) -------------------------------------
pub type Feature = u32;
pub const FEATURE_DLSS: Feature = 0;
pub const FEATURE_REFLEX: Feature = 3;
pub const FEATURE_PCL: Feature = 4;
pub const FEATURE_DLSS_G: Feature = 1000;
/// DLSS 5 / 3D-guided neural rendering. Only the id is public; there is no header, guide or runtime for it (see dlss/mod.rs).
pub const FEATURE_DLSS_NR: Feature = 1004;
pub const FEATURE_COMMON: Feature = u32::MAX;

pub type BufferType = u32;
pub const BUF_DEPTH: BufferType = 0;
pub const BUF_MOTION_VECTORS: BufferType = 1;
pub const BUF_HUDLESS_COLOR: BufferType = 2;
pub const BUF_SCALING_INPUT_COLOR: BufferType = 3;
pub const BUF_SCALING_OUTPUT_COLOR: BufferType = 4;
pub const BUF_EXPOSURE: BufferType = 13;
pub const BUF_UI_COLOR_AND_ALPHA: BufferType = 23;
pub const BUF_BACKBUFFER: BufferType = 53;
pub const BUF_SCALING_OUTPUT_ALPHA: BufferType = 67;
pub const BUF_UI_ALPHA: BufferType = 69;
// DLSS 5 "uplift" slots, declared (and nothing else) in the public headers:
pub const BUF_UPLIFT_INPUT_COLOR: BufferType = 70;
pub const BUF_UPLIFT_OUTPUT_COLOR: BufferType = 71;
pub const BUF_UPLIFT_CONTROL_MASK: BufferType = 72;

/// sl::ResourceType (enum class : char)
pub const RES_TEX2D: i8 = 0;
pub const RES_BUFFER: i8 = 1;

/// sl::ResourceLifecycle
pub const LIFE_ONLY_VALID_NOW: u32 = 0;
pub const LIFE_VALID_UNTIL_PRESENT: u32 = 1;
pub const LIFE_VALID_UNTIL_EVALUATE: u32 = 2;

pub const RENDER_API_D3D12: u32 = 1;
pub const ENGINE_CUSTOM: u32 = 0;
pub const LOG_OFF: u32 = 0;
pub const LOG_DEFAULT: u32 = 1;
pub const LOG_VERBOSE: u32 = 2;

// PreferenceFlags (uint64)
pub const PREF_DISABLE_CL_STATE_TRACKING: u64 = 1 << 0;
pub const PREF_DISABLE_DEBUG_TEXT: u64 = 1 << 1;
pub const PREF_USE_MANUAL_HOOKING: u64 = 1 << 2;
pub const PREF_ALLOW_OTA: u64 = 1 << 3;
pub const PREF_BYPASS_OS_VERSION_CHECK: u64 = 1 << 4;
pub const PREF_USE_DXGI_FACTORY_PROXY: u64 = 1 << 5;
pub const PREF_LOAD_DOWNLOADED_PLUGINS: u64 = 1 << 6;
pub const PREF_USE_FRAME_BASED_RESOURCE_TAGGING: u64 = 1 << 7;

/// sl::DLSSMode
pub const DLSS_OFF: u32 = 0;
pub const DLSS_MAX_PERFORMANCE: u32 = 1;
pub const DLSS_BALANCED: u32 = 2;
pub const DLSS_MAX_QUALITY: u32 = 3;
pub const DLSS_ULTRA_PERFORMANCE: u32 = 4;
pub const DLSS_ULTRA_QUALITY: u32 = 5;
pub const DLSS_DLAA: u32 = 6;

/// sl::DLSSGMode
pub const DLSSG_OFF: u32 = 0;
pub const DLSSG_ON: u32 = 1;
pub const DLSSG_AUTO: u32 = 2;
pub const DLSSG_DYNAMIC: u32 = 3;
/// sl::DLSSGStatus bits
pub const DLSSG_STATUS_OK: u32 = 0;

/// sl::PCLMarker
pub const PCL_SIMULATION_START: u32 = 0;
pub const PCL_SIMULATION_END: u32 = 1;
pub const PCL_RENDER_SUBMIT_START: u32 = 2;
pub const PCL_RENDER_SUBMIT_END: u32 = 3;
pub const PCL_PRESENT_START: u32 = 4;
pub const PCL_PRESENT_END: u32 = 5;

/// sl::ReflexMode
pub const REFLEX_OFF: u32 = 0;
pub const REFLEX_LOW_LATENCY: u32 = 1;
pub const REFLEX_LOW_LATENCY_BOOST: u32 = 2;

/// sl::Result (enum class, int). Only the ones we branch on; everything else is reported by number.
pub const SL_OK: i32 = 0;
pub fn result_name(r: i32) -> &'static str {
    const N: [&str; 40] = [
        "eOk", "eErrorIO", "eErrorDriverOutOfDate", "eErrorOSOutOfDate", "eErrorOSDisabledHWS", "eErrorDeviceNotCreated",
        "eErrorNoSupportedAdapterFound", "eErrorAdapterNotSupported", "eErrorNoPlugins", "eErrorVulkanAPI", "eErrorDXGIAPI",
        "eErrorD3DAPI", "eErrorNRDAPI", "eErrorNVAPI", "eErrorReflexAPI", "eErrorNGXFailed", "eErrorJSONParsing",
        "eErrorMissingProxy", "eErrorMissingResourceState", "eErrorInvalidIntegration", "eErrorMissingInputParameter",
        "eErrorNotInitialized", "eErrorComputeFailed", "eErrorInitNotCalled", "eErrorExceptionHandler",
        "eErrorInvalidParameter", "eErrorMissingConstants", "eErrorDuplicatedConstants", "eErrorMissingOrInvalidAPI",
        "eErrorCommonConstantsMissing", "eErrorUnsupportedInterface", "eErrorFeatureMissing", "eErrorFeatureNotSupported",
        "eErrorFeatureMissingHooks", "eErrorFeatureFailedToLoad", "eErrorFeatureWrongPriority",
        "eErrorFeatureMissingDependency", "eErrorFeatureManagerInvalidState", "eErrorInvalidState", "eWarnOutOfVRAM",
    ];
    N.get(r as usize).copied().unwrap_or("unknown sl::Result")
}

// ---- structs --------------------------------------------------------------------------------------------------------------
pub type LogCallback = Option<unsafe extern "C" fn(log_type: u32, msg: *const c_char)>;

#[repr(C)]
pub struct Preferences {
    pub base: BaseStructure,
    pub show_console: bool,
    pub log_level: u32,
    pub paths_to_plugins: *const *const u16,
    pub num_paths_to_plugins: u32,
    pub path_to_logs_and_data: *const u16,
    pub allocate_callback: *const c_void,
    pub release_callback: *const c_void,
    pub log_message_callback: LogCallback,
    pub flags: u64,
    pub features_to_load: *const Feature,
    pub num_features_to_load: u32,
    pub application_id: u32,
    pub engine: u32,
    pub engine_version: *const c_char,
    pub project_id: *const c_char,
    pub render_api: u32,
}
impl Preferences {
    pub fn new() -> Self {
        Self {
            base: BaseStructure::new(GUID_PREFERENCES, VER_PREFERENCES),
            show_console: false,
            log_level: LOG_DEFAULT,
            paths_to_plugins: std::ptr::null(),
            num_paths_to_plugins: 0,
            path_to_logs_and_data: std::ptr::null(),
            allocate_callback: std::ptr::null(),
            release_callback: std::ptr::null(),
            log_message_callback: None,
            flags: PREF_DISABLE_CL_STATE_TRACKING | PREF_ALLOW_OTA | PREF_LOAD_DOWNLOADED_PLUGINS,
            features_to_load: std::ptr::null(),
            num_features_to_load: 0,
            application_id: 0,
            engine: ENGINE_CUSTOM,
            engine_version: std::ptr::null(),
            project_id: std::ptr::null(),
            render_api: RENDER_API_D3D12,
        }
    }
}

#[repr(C)]
pub struct Constants {
    pub base: BaseStructure,
    pub camera_view_to_clip: Float4x4,
    pub clip_to_camera_view: Float4x4,
    pub clip_to_lens_clip: Float4x4,
    pub clip_to_prev_clip: Float4x4,
    pub prev_clip_to_clip: Float4x4,
    pub jitter_offset: Float2,
    pub mvec_scale: Float2,
    pub camera_pinhole_offset: Float2,
    pub camera_pos: Float3,
    pub camera_up: Float3,
    pub camera_right: Float3,
    pub camera_fwd: Float3,
    pub camera_near: f32,
    pub camera_far: f32,
    pub camera_fov: f32,
    pub camera_aspect_ratio: f32,
    pub motion_vectors_invalid_value: f32,
    pub depth_inverted: Boolean,
    pub camera_motion_included: Boolean,
    pub motion_vectors3_d: Boolean,
    pub reset: Boolean,
    pub orthographic_projection: Boolean,
    pub motion_vectors_dilated: Boolean,
    pub motion_vectors_jittered: Boolean,
    pub min_relative_linear_depth_object_separation: f32,
}
impl Constants {
    pub fn new() -> Self {
        Self {
            base: BaseStructure::new(GUID_CONSTANTS, VER_CONSTANTS),
            camera_view_to_clip: Float4x4::INVALID,
            clip_to_camera_view: Float4x4::INVALID,
            clip_to_lens_clip: Float4x4::INVALID,
            clip_to_prev_clip: Float4x4::INVALID,
            prev_clip_to_clip: Float4x4::INVALID,
            jitter_offset: Float2::INVALID,
            mvec_scale: Float2::INVALID,
            camera_pinhole_offset: Float2::INVALID,
            camera_pos: Float3::INVALID,
            camera_up: Float3::INVALID,
            camera_right: Float3::INVALID,
            camera_fwd: Float3::INVALID,
            camera_near: INVALID_FLOAT,
            camera_far: INVALID_FLOAT,
            camera_fov: INVALID_FLOAT,
            camera_aspect_ratio: INVALID_FLOAT,
            motion_vectors_invalid_value: INVALID_FLOAT,
            depth_inverted: B_INVALID,
            camera_motion_included: B_INVALID,
            motion_vectors3_d: B_INVALID,
            reset: B_INVALID,
            orthographic_projection: B_FALSE,
            motion_vectors_dilated: B_FALSE,
            motion_vectors_jittered: B_FALSE,
            min_relative_linear_depth_object_separation: 40.0,
        }
    }
}

#[repr(C)]
pub struct Resource {
    pub base: BaseStructure,
    pub kind: i8,
    pub native: *mut c_void,
    pub memory: *mut c_void,
    pub view: *mut c_void,
    pub state: u32,
    pub width: u32,
    pub height: u32,
    pub native_format: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub gpu_virtual_address: u64,
    pub flags: u32,
    pub usage: u32,
    pub internal_flags: u16,
    pub reserved: u16,
}
impl Resource {
    /// a D3D12 texture in `state` (a D3D12_RESOURCE_STATES value; SL transitions it itself, but needs to know the current one)
    pub fn tex2d(native: *mut c_void, state: u32, width: u32, height: u32, dxgi_format: u32) -> Self {
        Self {
            base: BaseStructure::new(GUID_RESOURCE, VER_RESOURCE),
            kind: RES_TEX2D,
            native,
            memory: null_mut(),
            view: null_mut(),
            state,
            width,
            height,
            native_format: dxgi_format,
            mip_levels: 1,
            array_layers: 1,
            gpu_virtual_address: 0,
            flags: 0,
            usage: 0,
            internal_flags: 0,
            reserved: 0,
        }
    }
}

#[repr(C)]
pub struct ResourceTag {
    pub base: BaseStructure,
    pub resource: *mut Resource,
    pub kind: BufferType,
    pub lifecycle: u32,
    pub extent: Extent,
}
impl ResourceTag {
    pub fn new(resource: *mut Resource, kind: BufferType, lifecycle: u32, extent: Extent) -> Self {
        Self { base: BaseStructure::new(GUID_RESOURCE_TAG, VER_RESOURCE_TAG), resource, kind, lifecycle, extent }
    }
}

#[repr(C)]
pub struct AdapterInfo {
    pub base: BaseStructure,
    pub device_luid: *mut u8,
    pub device_luid_size_in_bytes: u32,
    pub vk_physical_device: *mut c_void,
}
impl AdapterInfo {
    /// `luid` = the 8 bytes of the adapter's LUID; must outlive the call
    pub fn from_luid(luid: &mut [u8; 8]) -> Self {
        Self {
            base: BaseStructure::new(GUID_ADAPTER_INFO, VER_ADAPTER_INFO),
            device_luid: luid.as_mut_ptr(),
            device_luid_size_in_bytes: 8,
            vk_physical_device: null_mut(),
        }
    }
}

#[repr(C)]
pub struct FeatureRequirements {
    pub base: BaseStructure,
    pub flags: u32,
    pub max_num_cpu_threads: u32,
    pub max_num_viewports: u32,
    pub num_required_tags: u32,
    pub required_tags: *const BufferType,
    pub os_version_detected: Version,
    pub os_version_required: Version,
    pub driver_version_detected: Version,
    pub driver_version_required: Version,
    pub vk_num_compute_queues_required: u32,
    pub vk_num_graphics_queues_required: u32,
    pub vk_num_device_extensions: u32,
    pub vk_device_extensions: *const *const c_char,
    pub vk_num_instance_extensions: u32,
    pub vk_instance_extensions: *const *const c_char,
    pub vk_num_features12: u32,
    pub vk_features12: *const *const c_char,
    pub vk_num_features13: u32,
    pub vk_features13: *const *const c_char,
    pub vk_num_optical_flow_queues_required: u32,
}
impl FeatureRequirements {
    pub fn new() -> Self {
        Self {
            base: BaseStructure::new(GUID_FEATURE_REQUIREMENTS, VER_FEATURE_REQUIREMENTS),
            flags: 0,
            max_num_cpu_threads: 0,
            max_num_viewports: 0,
            num_required_tags: 0,
            required_tags: std::ptr::null(),
            os_version_detected: Version::default(),
            os_version_required: Version::default(),
            driver_version_detected: Version::default(),
            driver_version_required: Version::default(),
            vk_num_compute_queues_required: 0,
            vk_num_graphics_queues_required: 0,
            vk_num_device_extensions: 0,
            vk_device_extensions: std::ptr::null(),
            vk_num_instance_extensions: 0,
            vk_instance_extensions: std::ptr::null(),
            vk_num_features12: 0,
            vk_features12: std::ptr::null(),
            vk_num_features13: 0,
            vk_features13: std::ptr::null(),
            vk_num_optical_flow_queues_required: 0,
        }
    }
}

#[repr(C)]
pub struct FeatureVersion {
    pub base: BaseStructure,
    pub version_sl: Version,
    pub version_ngx: Version,
}
impl FeatureVersion {
    pub fn new() -> Self {
        Self { base: BaseStructure::new(GUID_FEATURE_VERSION, VER_FEATURE_VERSION), version_sl: Version::default(), version_ngx: Version::default() }
    }
}

#[repr(C)]
pub struct ViewportHandle {
    pub base: BaseStructure,
    pub value: u32,
}
impl ViewportHandle {
    pub fn new(v: u32) -> Self {
        Self { base: BaseStructure::new(GUID_VIEWPORT_HANDLE, VER_VIEWPORT_HANDLE), value: v }
    }
}

// ---- DLSS Super Resolution (sl_dlss.h) -----------------------------------------------------------------------------------
#[repr(C)]
pub struct DlssOptions {
    pub base: BaseStructure,
    pub mode: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub sharpness: f32,
    pub pre_exposure: f32,
    pub exposure_scale: f32,
    pub color_buffers_hdr: Boolean,
    pub indicator_invert_axis_x: Boolean,
    pub indicator_invert_axis_y: Boolean,
    pub dlaa_preset: u32,
    pub quality_preset: u32,
    pub balanced_preset: u32,
    pub performance_preset: u32,
    pub ultra_performance_preset: u32,
    pub ultra_quality_preset: u32,
    pub use_auto_exposure: Boolean,
    pub alpha_upscaling_enabled: Boolean,
}
impl DlssOptions {
    pub fn new() -> Self {
        Self {
            base: BaseStructure::new(GUID_DLSS_OPTIONS, VER_DLSS_OPTIONS),
            mode: DLSS_OFF,
            output_width: INVALID_UINT,
            output_height: INVALID_UINT,
            sharpness: 0.0,
            pre_exposure: 1.0,
            exposure_scale: 1.0,
            color_buffers_hdr: B_TRUE,
            indicator_invert_axis_x: B_FALSE,
            indicator_invert_axis_y: B_FALSE,
            dlaa_preset: 0,
            quality_preset: 0,
            balanced_preset: 0,
            performance_preset: 0,
            ultra_performance_preset: 0,
            ultra_quality_preset: 0,
            use_auto_exposure: B_FALSE,
            alpha_upscaling_enabled: B_FALSE,
        }
    }
}

#[repr(C)]
pub struct DlssOptimalSettings {
    pub base: BaseStructure,
    pub optimal_render_width: u32,
    pub optimal_render_height: u32,
    pub optimal_sharpness: f32,
    pub render_width_min: u32,
    pub render_height_min: u32,
    pub render_width_max: u32,
    pub render_height_max: u32,
}
impl DlssOptimalSettings {
    pub fn new() -> Self {
        Self {
            base: BaseStructure::new(GUID_DLSS_OPTIMAL_SETTINGS, VER_DLSS_OPTIMAL_SETTINGS),
            optimal_render_width: 0,
            optimal_render_height: 0,
            optimal_sharpness: 0.0,
            render_width_min: 0,
            render_height_min: 0,
            render_width_max: 0,
            render_height_max: 0,
        }
    }
}

#[repr(C)]
pub struct DlssState {
    pub base: BaseStructure,
    pub estimated_vram_usage_in_bytes: u64,
}
impl DlssState {
    pub fn new() -> Self {
        Self { base: BaseStructure::new(GUID_DLSS_STATE, VER_DLSS_STATE), estimated_vram_usage_in_bytes: 0 }
    }
}

// ---- DLSS Frame Generation / Multi Frame Generation (sl_dlss_g.h) -----------------------------------------------------
#[repr(C)]
pub struct DlssgOptions {
    pub base: BaseStructure,
    pub mode: u32,
    /// frames generated between two rendered ones: 1 = 2x, 2 = 3x, 3 = 4x ... (<= DlssgState::num_frames_to_generate_max)
    pub num_frames_to_generate: u32,
    pub flags: u32,
    pub dynamic_res_width: u32,
    pub dynamic_res_height: u32,
    pub num_back_buffers: u32,
    pub mvec_depth_width: u32,
    pub mvec_depth_height: u32,
    pub color_width: u32,
    pub color_height: u32,
    pub color_buffer_format: u32,
    pub mvec_buffer_format: u32,
    pub depth_buffer_format: u32,
    pub hud_less_buffer_format: u32,
    pub ui_buffer_format: u32,
    pub on_error_callback: *const c_void,
    pub reserved15: Boolean,
    pub queue_parallelism_mode: u32,
    pub enable_user_interface_recomposition: Boolean,
    pub dynamic_target_frame_rate: f32,
}
impl DlssgOptions {
    pub fn new() -> Self {
        Self {
            base: BaseStructure::new(GUID_DLSSG_OPTIONS, VER_DLSSG_OPTIONS),
            mode: DLSSG_OFF,
            num_frames_to_generate: 1,
            flags: 0,
            dynamic_res_width: 0,
            dynamic_res_height: 0,
            num_back_buffers: 0,
            mvec_depth_width: 0,
            mvec_depth_height: 0,
            color_width: 0,
            color_height: 0,
            color_buffer_format: 0,
            mvec_buffer_format: 0,
            depth_buffer_format: 0,
            hud_less_buffer_format: 0,
            ui_buffer_format: 0,
            on_error_callback: std::ptr::null(),
            reserved15: B_INVALID,
            queue_parallelism_mode: 0,
            enable_user_interface_recomposition: B_FALSE,
            dynamic_target_frame_rate: 0.0,
        }
    }
}

#[repr(C)]
pub struct DlssgState {
    pub base: BaseStructure,
    pub estimated_vram_usage_in_bytes: u64,
    pub status: u32,
    pub min_width_or_height: u32,
    pub num_frames_actually_presented: u32,
    pub num_frames_to_generate_max: u32,
    pub reserved4: Boolean,
    pub is_vsync_support_available: Boolean,
    pub inputs_processing_completion_fence: *mut c_void,
    pub last_present_inputs_processing_completion_fence_value: u64,
    pub is_dynamic_mfg_supported: Boolean,
}
impl DlssgState {
    pub fn new() -> Self {
        Self {
            base: BaseStructure::new(GUID_DLSSG_STATE, VER_DLSSG_STATE),
            estimated_vram_usage_in_bytes: 0,
            status: 0,
            min_width_or_height: 0,
            num_frames_actually_presented: 0,
            num_frames_to_generate_max: 0,
            reserved4: B_FALSE,
            is_vsync_support_available: B_FALSE,
            inputs_processing_completion_fence: null_mut(),
            last_present_inputs_processing_completion_fence_value: 0,
            is_dynamic_mfg_supported: B_FALSE,
        }
    }
}

// ---- PCL + Reflex (sl_pcl.h, sl_reflex.h): DLSS-G refuses to run without them ----------------------------------------
#[repr(C)]
pub struct PclOptions {
    pub base: BaseStructure,
    pub virtual_key: i16,
    pub id_thread: u32,
}
impl PclOptions {
    pub fn new() -> Self {
        Self { base: BaseStructure::new(GUID_PCL_OPTIONS, VER_PCL_OPTIONS), virtual_key: 0, id_thread: 0 }
    }
}

#[repr(C)]
pub struct ReflexOptions {
    pub base: BaseStructure,
    pub mode: u32,
    pub frame_limit_us: u32,
    pub use_markers_to_optimize: bool,
    pub virtual_key: u16,
    pub id_thread: u32,
}
impl ReflexOptions {
    pub fn new() -> Self {
        Self {
            base: BaseStructure::new(GUID_REFLEX_OPTIONS, VER_REFLEX_OPTIONS),
            mode: REFLEX_OFF,
            frame_limit_us: 0,
            use_markers_to_optimize: false,
            virtual_key: 0,
            id_thread: 0,
        }
    }
}
