// trt_shim.cpp - minimal C ABI over the TensorRT 10.x builder / runtime for the Rust runner.
//
// * Networks are STRONGLY TYPED: precision comes from the ONNX element types (tools/export_onnx.py writes an FP16
//   graph for --precision fp16). That is the forward-compatible path (no deprecated kFP16 builder flag).
// * The runtime side is deliberately tiny: load a plan, bind device pointers by tensor name, enqueueV3 on a stream.
//   enqueueV3 is CUDA-graph-capturable once it has run once, which the Rust side relies on.
// * trt_build2 additionally reports builder progress through a callback (used by the GUI's progress bar) and lets the
//   callback cancel the build. Set the environment variable IMPOSTOR_NO_PROGRESS=1 when running `cargo build` to compile
//   without the IProgressMonitor part (the build then simply has no progress / cancel).
#include <NvInfer.h>
#include <NvOnnxParser.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace nvinfer1;

namespace {

class Logger : public ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        // set IMPOSTOR_TRT_VERBOSE=1 to see every builder message (e.g. the real NVRTC error text)
        static const bool verbose = std::getenv("IMPOSTOR_TRT_VERBOSE") != nullptr;
        if (severity <= Severity::kWARNING || verbose) std::fprintf(stderr, "[TensorRT] %s\n", msg);
    }
};

Logger& logger() {
    static Logger l;
    return l;
}

void set_err(char* err, size_t n, const std::string& m) {
    if (err && n) std::snprintf(err, n, "%s", m.c_str());
}

// callback(phase, step, nsteps, user) -> non-zero = cancel the build
typedef int (*ProgressFn)(const char* phase, int step, int nsteps, void* user);

#ifndef IMPOSTOR_NO_PROGRESS
class BuildProgress : public IProgressMonitor {
public:
    BuildProgress(ProgressFn fn, void* user) : fn_(fn), user_(user) {}

    void phaseStart(char const* phaseName, char const* parentPhase, int32_t nbSteps) noexcept override {
        (void)parentPhase;
        const char* nm = phaseName ? phaseName : "";
        try {
            steps_[nm] = nbSteps;
        } catch (...) {
        }
        if (fn_ && fn_(nm, 0, nbSteps, user_) != 0) cancelled_ = true;
    }

    bool stepComplete(char const* phaseName, int32_t step) noexcept override {
        const char* nm = phaseName ? phaseName : "";
        int n = 0;
        try {
            auto it = steps_.find(nm);
            if (it != steps_.end()) n = it->second;
        } catch (...) {
        }
        if (fn_ && fn_(nm, step + 1, n, user_) != 0) cancelled_ = true;
        return !cancelled_;  // false aborts the build
    }

    void phaseFinish(char const* phaseName) noexcept override { (void)phaseName; }

    bool cancelled() const { return cancelled_; }

private:
    ProgressFn fn_;
    void* user_;
    bool cancelled_ = false;
    std::map<std::string, int> steps_;
};
#endif

}  // namespace

struct TrtEngine {
    std::unique_ptr<IRuntime> runtime;
    std::unique_ptr<ICudaEngine> engine;
    std::unique_ptr<IExecutionContext> context;
    int cur_res = 0;  // target resolution currently bound to the dynamic inputs (0 = none yet)
};

extern "C" {

// Runtime library version, e.g. 100900 for TensorRT 10.9.0 (used to detect stale engines).
int trt_version() { return static_cast<int>(getInferLibVersion()); }

// ONNX -> serialized engine file, with optional progress callback / cancel. Returns 0 on success, 7 if cancelled.
// res_max > 0 builds a DYNAMIC-resolution engine: every input dimension the ONNX marks dynamic (-1; tools/export_onnx.py --dynamic)
// is the square target resolution, with an optimisation profile min / opt / max = res_min / res_opt / res_max. res_max == 0: static.
int trt_build3(const char* onnx_path, const char* engine_path, int opt_level, size_t workspace_mb, int res_min, int res_opt,
               int res_max, ProgressFn progress, void* user, char* err, size_t err_len) {
    try {
        std::unique_ptr<IBuilder> builder(createInferBuilder(logger()));
        if (!builder) {
            set_err(err, err_len, "createInferBuilder failed (is the NVIDIA driver / CUDA available?)");
            return 1;
        }
#if NV_TENSORRT_MAJOR >= 11
        const uint32_t flags = 0;  // TensorRT 11: networks are always strongly typed
#else
        const uint32_t flags = 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kSTRONGLY_TYPED);
#endif
        std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(flags));
        if (!network) {
            set_err(err, err_len, "createNetworkV2 failed");
            return 2;
        }
        std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger()));
        if (!parser->parseFromFile(onnx_path, static_cast<int>(ILogger::Severity::kWARNING))) {
            std::string m = "ONNX parse failed:";
            for (int i = 0; i < parser->getNbErrors(); ++i) {
                m += "\n  ";
                m += parser->getError(i)->desc();
            }
            set_err(err, err_len, m);
            return 3;
        }
        std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
        config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, static_cast<size_t>(workspace_mb) << 20);
        config->setBuilderOptimizationLevel(opt_level);
        if (res_max > 0) {
            IOptimizationProfile* prof = builder->createOptimizationProfile();
            int n_dyn = 0;
            for (int i = 0; i < network->getNbInputs(); ++i) {
                ITensor* t = network->getInput(i);
                const Dims d = t->getDimensions();
                Dims lo = d, op = d, hi = d;
                bool dyn = false;
                for (int j = 0; j < d.nbDims; ++j) {
                    if (d.d[j] == -1) {
                        lo.d[j] = res_min;
                        op.d[j] = res_opt;
                        hi.d[j] = res_max;
                        dyn = true;
                    }
                }
                if (!dyn) continue;
                ++n_dyn;
                prof->setDimensions(t->getName(), OptProfileSelector::kMIN, lo);
                prof->setDimensions(t->getName(), OptProfileSelector::kOPT, op);
                prof->setDimensions(t->getName(), OptProfileSelector::kMAX, hi);
            }
            if (n_dyn == 0) {
                set_err(err, err_len, "the ONNX has no dynamic input dimension: export it with tools/export_onnx.py --dynamic");
                return 8;
            }
            if (!prof->isValid()) {
                set_err(err, err_len, "invalid optimisation profile (need 0 < min <= opt <= max)");
                return 9;
            }
            config->addOptimizationProfile(prof);
        }
#ifndef IMPOSTOR_NO_PROGRESS
        BuildProgress monitor(progress, user);
        if (progress) config->setProgressMonitor(&monitor);
#else
        (void)progress;
        (void)user;
#endif
        std::unique_ptr<IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
#ifndef IMPOSTOR_NO_PROGRESS
        if (progress && monitor.cancelled()) {
            set_err(err, err_len, "cancelled");
            return 7;
        }
#endif
        if (!plan || plan->size() == 0) {
            set_err(err, err_len, "buildSerializedNetwork failed (see [TensorRT] messages above)");
            return 4;
        }
        std::ofstream f(engine_path, std::ios::binary);
        if (!f) {
            set_err(err, err_len, std::string("cannot write ") + engine_path);
            return 5;
        }
        f.write(static_cast<const char*>(plan->data()), static_cast<std::streamsize>(plan->size()));
        return f.good() ? 0 : 6;
    } catch (const std::exception& e) {
        set_err(err, err_len, e.what());
        return 99;
    }
}

// static-shape build (kept for the existing callers)
int trt_build2(const char* onnx_path, const char* engine_path, int opt_level, size_t workspace_mb, ProgressFn progress,
               void* user, char* err, size_t err_len) {
    return trt_build3(onnx_path, engine_path, opt_level, workspace_mb, 0, 0, 0, progress, user, err, err_len);
}

// ONNX -> serialized engine file. Returns 0 on success.
int trt_build(const char* onnx_path, const char* engine_path, int opt_level, size_t workspace_mb, char* err,
              size_t err_len) {
    return trt_build2(onnx_path, engine_path, opt_level, workspace_mb, nullptr, nullptr, err, err_len);
}

TrtEngine* trt_load(const char* engine_path, char* err, size_t err_len) {
    try {
        std::ifstream f(engine_path, std::ios::binary | std::ios::ate);
        if (!f) {
            set_err(err, err_len, std::string("cannot open engine file ") + engine_path);
            return nullptr;
        }
        const std::streamsize size = f.tellg();
        f.seekg(0);
        std::vector<char> blob(static_cast<size_t>(size));
        f.read(blob.data(), size);

        auto e = std::make_unique<TrtEngine>();
        e->runtime.reset(createInferRuntime(logger()));
        if (!e->runtime) {
            set_err(err, err_len, "createInferRuntime failed");
            return nullptr;
        }
        e->engine.reset(e->runtime->deserializeCudaEngine(blob.data(), blob.size()));
        if (!e->engine) {
            set_err(err, err_len,
                    "deserializeCudaEngine failed: the engine was built with a different TensorRT version or GPU; "
                    "rebuild it (the GUI does this for you, or `impostor_trt build`)");
            return nullptr;
        }
        e->context.reset(e->engine->createExecutionContext());
        if (!e->context) {
            set_err(err, err_len, "createExecutionContext failed (out of device memory?)");
            return nullptr;
        }
        return e.release();
    } catch (const std::exception& ex) {
        set_err(err, err_len, ex.what());
        return nullptr;
    }
}

int trt_num_io(TrtEngine* e) { return e->engine->getNbIOTensors(); }

// Describes I/O tensor i. dtype: 0 float, 1 half, 2 int8, 3 int32, 4 bool, 5 uint8, ...
int trt_io_desc(TrtEngine* e, int i, char* name, size_t name_len, int* is_input, int* dtype, int* nd, int64_t* dims) {
    const char* nm = e->engine->getIOTensorName(i);
    if (!nm) return 1;
    std::snprintf(name, name_len, "%s", nm);
    *is_input = e->engine->getTensorIOMode(nm) == TensorIOMode::kINPUT ? 1 : 0;
    *dtype = static_cast<int>(e->engine->getTensorDataType(nm));
    const Dims d = e->engine->getTensorShape(nm);
    *nd = d.nbDims;
    for (int j = 0; j < d.nbDims && j < 8; ++j) dims[j] = d.d[j];
    return 0;
}

int trt_set_addr(TrtEngine* e, const char* name, void* ptr) { return e->context->setTensorAddress(name, ptr) ? 0 : 1; }

int trt_enqueue(TrtEngine* e, void* stream) { return e->context->enqueueV3(static_cast<cudaStream_t>(stream)) ? 0 : 1; }

// ---- dynamic target resolution -------------------------------------------------------------------------------------------
// 1 if some input has a dynamic dimension (the engine was built from a --dynamic ONNX)
int trt_is_dynamic(TrtEngine* e) {
    for (int i = 0; i < e->engine->getNbIOTensors(); ++i) {
        const char* nm = e->engine->getIOTensorName(i);
        if (e->engine->getTensorIOMode(nm) != TensorIOMode::kINPUT) continue;
        const Dims d = e->engine->getTensorShape(nm);
        for (int j = 0; j < d.nbDims; ++j)
            if (d.d[j] == -1) return 1;
    }
    return 0;
}

// smallest / largest target resolution of optimisation profile 0
int trt_res_range(TrtEngine* e, int* lo, int* hi) {
    for (int i = 0; i < e->engine->getNbIOTensors(); ++i) {
        const char* nm = e->engine->getIOTensorName(i);
        if (e->engine->getTensorIOMode(nm) != TensorIOMode::kINPUT) continue;
        const Dims d = e->engine->getTensorShape(nm);
        for (int j = 0; j < d.nbDims; ++j) {
            if (d.d[j] != -1) continue;
            const Dims mn = e->engine->getProfileShape(nm, 0, OptProfileSelector::kMIN);
            const Dims mx = e->engine->getProfileShape(nm, 0, OptProfileSelector::kMAX);
            *lo = mn.d[j];
            *hi = mx.d[j];
            return 0;
        }
    }
    return 1;
}

// Binds every dynamic input dimension to the square target resolution `res`. Cheap no-op when `res` is already bound. The tensor
// addresses survive a shape change; only the shapes are (re)set. Host-side only: safe to call while a CUDA graph is captured.
int trt_set_res(TrtEngine* e, int res) {
    if (e->cur_res == res) return 0;
    for (int i = 0; i < e->engine->getNbIOTensors(); ++i) {
        const char* nm = e->engine->getIOTensorName(i);
        if (e->engine->getTensorIOMode(nm) != TensorIOMode::kINPUT) continue;
        Dims d = e->engine->getTensorShape(nm);
        bool dyn = false;
        for (int j = 0; j < d.nbDims; ++j) {
            if (d.d[j] == -1) {
                d.d[j] = res;
                dyn = true;
            }
        }
        if (dyn && !e->context->setInputShape(nm, d)) return 1;
    }
    if (!e->context->allInputDimensionsSpecified()) return 2;
    e->cur_res = res;
    return 0;
}

void trt_free(TrtEngine* e) { delete e; }

}  // extern "C"
