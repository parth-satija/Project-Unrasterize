#!/usr/bin/env python3
"""Generates the Streamline ABI pieces from the REAL SDK headers (single source of truth):

  python tools/sl_abi/gen.py <path-to-Streamline>/include

writes  tools/sl_abi/layout.cpp        C++ program that prints sizeof/alignof/offsetof of every mirrored struct
        src/dlss/abi_guids.rs          struct GUIDs + struct versions parsed from the headers
and, when g++ is available, compiles + runs layout.cpp and writes
        src/dlss/abi_layout_tests.rs   Rust tests asserting that our #[repr(C)] mirrors have exactly those layouts.
Re-run it after upgrading Streamline; a failing `cargo test dlss::abi` then tells you which struct changed.
"""
import re, subprocess, sys, pathlib, tempfile

INC = pathlib.Path(sys.argv[1])
HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent.parent / "src" / "dlss"

# C++ struct -> (rust type, [C++ field names]).  Fields of the BaseStructure are tested once under BaseStructure.
SPEC = {
 "BaseStructure": ("BaseStructure", ["next", "structType", "structVersion"]),
 "Extent": ("Extent", ["top", "left", "width", "height"]),
 "Version": ("Version", ["major", "minor", "build"]),
 "Preferences": ("Preferences", ["showConsole","logLevel","pathsToPlugins","numPathsToPlugins","pathToLogsAndData","allocateCallback","releaseCallback","logMessageCallback","flags","featuresToLoad","numFeaturesToLoad","applicationId","engine","engineVersion","projectId","renderAPI"]),
 "Constants": ("Constants", ["cameraViewToClip","clipToCameraView","clipToLensClip","clipToPrevClip","prevClipToClip","jitterOffset","mvecScale","cameraPinholeOffset","cameraPos","cameraUp","cameraRight","cameraFwd","cameraNear","cameraFar","cameraFOV","cameraAspectRatio","motionVectorsInvalidValue","depthInverted","cameraMotionIncluded","motionVectors3D","reset","orthographicProjection","motionVectorsDilated","motionVectorsJittered","minRelativeLinearDepthObjectSeparation"]),
 "Resource": ("Resource", ["type","native","memory","view","state","width","height","nativeFormat","mipLevels","arrayLayers","gpuVirtualAddress","flags","usage","internalFlags","reserved"]),
 "ResourceTag": ("ResourceTag", ["resource","type","lifecycle","extent"]),
 "AdapterInfo": ("AdapterInfo", ["deviceLUID","deviceLUIDSizeInBytes","vkPhysicalDevice"]),
 "FeatureRequirements": ("FeatureRequirements", ["flags","maxNumCPUThreads","maxNumViewports","numRequiredTags","requiredTags","osVersionDetected","osVersionRequired","driverVersionDetected","driverVersionRequired","vkNumComputeQueuesRequired","vkNumGraphicsQueuesRequired","vkNumDeviceExtensions","vkDeviceExtensions","vkNumInstanceExtensions","vkInstanceExtensions","vkNumFeatures12","vkFeatures12","vkNumFeatures13","vkFeatures13","vkNumOpticalFlowQueuesRequired"]),
 "FeatureVersion": ("FeatureVersion", ["versionSL","versionNGX"]),
 "ViewportHandle": ("ViewportHandle", ["value"]),
 "DLSSOptions": ("DlssOptions", ["mode","outputWidth","outputHeight","sharpness","preExposure","exposureScale","colorBuffersHDR","indicatorInvertAxisX","indicatorInvertAxisY","dlaaPreset","qualityPreset","balancedPreset","performancePreset","ultraPerformancePreset","ultraQualityPreset","useAutoExposure","alphaUpscalingEnabled"]),
 "DLSSOptimalSettings": ("DlssOptimalSettings", ["optimalRenderWidth","optimalRenderHeight","optimalSharpness","renderWidthMin","renderHeightMin","renderWidthMax","renderHeightMax"]),
 "DLSSState": ("DlssState", ["estimatedVRAMUsageInBytes"]),
 "DLSSGOptions": ("DlssgOptions", ["mode","numFramesToGenerate","flags","dynamicResWidth","dynamicResHeight","numBackBuffers","mvecDepthWidth","mvecDepthHeight","colorWidth","colorHeight","colorBufferFormat","mvecBufferFormat","depthBufferFormat","hudLessBufferFormat","uiBufferFormat","onErrorCallback","bReserved15","queueParallelismMode","enableUserInterfaceRecomposition","dynamicTargetFrameRate"]),
 "DLSSGState": ("DlssgState", ["estimatedVRAMUsageInBytes","status","minWidthOrHeight","numFramesActuallyPresented","numFramesToGenerateMax","bReserved4","bIsVsyncSupportAvailable","inputsProcessingCompletionFence","lastPresentInputsProcessingCompletionFenceValue","bIsDynamicMFGSupported"]),
 "PCLOptions": ("PclOptions", ["virtualKey","idThread"]),
 "ReflexOptions": ("ReflexOptions", ["mode","frameLimitUs","useMarkersToOptimize","virtualKey","idThread"]),
}
OVERRIDE = {"type": "kind", "bReserved15": "reserved15", "bReserved4": "reserved4",
            "bIsVsyncSupportAvailable": "is_vsync_support_available", "bIsDynamicMFGSupported": "is_dynamic_mfg_supported"}

def snake(n):
    if n in OVERRIDE: return OVERRIDE[n]
    n = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", n)
    n = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", n)
    return n.lower()

def rust_name(t):  # DLSSOptions -> DLSS_OPTIONS for const names
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", t)).upper()

# ---- 1. GUIDs + versions straight from the headers -------------------------------------------------------------------
pat = re.compile(r"SL_STRUCT_(?:PROTECTED_)?BEGIN\(\s*(\w+)\s*,\s*StructType\(\{\s*(0x[0-9a-fA-F]+)\s*,\s*(0x[0-9a-fA-F]+)\s*,\s*(0x[0-9a-fA-F]+)\s*,\s*\{([^}]*)\}\s*\}\)\s*,\s*kStructVersion(\d)\s*\)")
guids = {}
for h in sorted(INC.glob("sl*.h")):
    for m in pat.finditer(h.read_text(errors="ignore")):
        guids[m.group(1)] = (m.group(2), m.group(3), m.group(4), [x.strip() for x in m.group(5).split(",") if x.strip()], int(m.group(6)))
sdk = {}
v = (INC / "sl_version.h").read_text()
for k in ("MAJOR","MINOR","PATCH"):
    sdk[k] = int(re.search(rf"SL_VERSION_{k}\s+(\d+)", v).group(1))
out = ["// @generated by tools/sl_abi/gen.py from the Streamline headers. Do not edit.", "use super::abi::StructType;", ""]
out.append(f"pub const SL_VERSION: (u64, u64, u64) = ({sdk['MAJOR']}, {sdk['MINOR']}, {sdk['PATCH']});")
out.append("/// sl::kSDKVersion (passed to slInit)")
out.append(f"pub const SDK_VERSION: u64 = ({sdk['MAJOR']}u64 << 48) | ({sdk['MINOR']}u64 << 32) | ({sdk['PATCH']}u64 << 16) | 0xfedc;")
out.append("")
for cpp in SPEC:
    if cpp in guids:
        a,b,c,d,ver = guids[cpp]
        out.append(f"pub const GUID_{rust_name(cpp)}: StructType = StructType {{ data1: {a}, data2: {b}, data3: {c}, data4: [{', '.join(d)}] }};")
        out.append(f"pub const VER_{rust_name(cpp)}: usize = {ver};")
for cpp in ("ViewportHandle",):
    pass
missing = [c for c in SPEC if c not in guids and c not in ("BaseStructure","Extent","Version")]
assert not missing, f"no GUID found for {missing}"
(SRC / "abi_guids.rs").write_text("\n".join(out) + "\n")

# ---- 2. layout.cpp -----------------------------------------------------------------------------------------------------
cpp = ['// @generated by tools/sl_abi/gen.py. Prints the real layout of the Streamline structs the Rust side mirrors.',
       '#include <cstdio>', '#include <cstddef>', '#include <vector>', '#include <string>', '#include <cassert>', '#include <cstdint>', '#include <type_traits>',
       '#define private public', '#define protected public',
       '#include "sl.h"', '#include "sl_consts.h"', '#include "sl_dlss.h"', '#include "sl_dlss_g.h"', '#include "sl_reflex.h"', '#include "sl_pcl.h"',
       '#pragma GCC diagnostic ignored "-Winvalid-offsetof"', 'using namespace sl;', 'int main() {']
for t, (_, fields) in SPEC.items():
    cpp.append(f'  std::printf("S {t} %zu %zu\\n", sizeof(sl::{t}), alignof(sl::{t}));')
    for f in fields:
        cpp.append(f'  std::printf("F {t} {f} %zu %zu\\n", (size_t)__builtin_offsetof(sl::{t}, {f}), sizeof(((sl::{t}*)0)->{f}));')
cpp.append('  return 0; }')
(HERE / "layout.cpp").write_text("\n".join(cpp) + "\n")

# ---- 3. run it, emit the Rust layout tests -----------------------------------------------------------------------------
with tempfile.TemporaryDirectory() as td:
    exe = pathlib.Path(td) / "layout"
    r = subprocess.run(["g++", "-std=c++17", "-I", str(INC), str(HERE / "layout.cpp"), "-o", str(exe)], capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[-3000:]); sys.exit(1)
    lines = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.splitlines()
t = ["// @generated by tools/sl_abi/gen.py from the real Streamline headers (g++ layout, x86-64: identical to MSVC for these POD-like types).",
     "// If a check fails after a Streamline upgrade, that struct changed: update abi.rs and re-run the generator.",
     "use super::abi::*;", "use core::mem::{align_of, offset_of, size_of};", "",
     "macro_rules! sz { ($t:ty, $size:expr, $align:expr) => { assert_eq!((size_of::<$t>(), align_of::<$t>()), ($size, $align), concat!(\"size/align of \", stringify!($t))); }; }",
     "macro_rules! off { ($t:ty, $f:ident, $o:expr) => { assert_eq!(offset_of!($t, $f), $o, concat!(stringify!($t), \".\", stringify!($f))); }; }", "",
     "#[test]", "fn streamline_struct_layouts_match_the_headers() {"]
for ln in lines:
    p_ = ln.split()
    if p_[0] == "S":
        t.append(f"    sz!({SPEC[p_[1]][0]}, {int(p_[2])}, {int(p_[3])});")
    else:
        t.append(f"    off!({SPEC[p_[1]][0]}, {snake(p_[2])}, {int(p_[3])});")
t.append("}")
(SRC / "abi_layout_tests.rs").write_text("\n".join(t) + "\n")
print("ok:", len(guids), "GUIDs parsed;", sum(1 for l in lines if l[0]=='F'), "fields checked across", sum(1 for l in lines if l[0]=='S'), "structs; Streamline", sdk)
