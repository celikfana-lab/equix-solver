#include "cuda_driver.hpp"
#include "paths.hpp"

#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

namespace equix {

namespace {

using cuInit_t = int (*)(unsigned);
using cuDeviceGetCount_t = int (*)(int *);
using cuDeviceGet_t = int (*)(int *, int);
using cuDeviceGetName_t = int (*)(char *, int, int);
using cuDeviceComputeCapability_t = int (*)(int *, int *, int);
using cuDeviceGetAttribute_t = int (*)(int *, int, int);
using cuDevicePrimaryCtxRetain_t = int (*)(void **, int);
using cuCtxSetCurrent_t = int (*)(void *);
using cuCtxSynchronize_t = int (*)();
using cuModuleLoadData_t = int (*)(void **, const void *);
using cuModuleGetFunction_t = int (*)(void **, void *, const char *);
using cuModuleUnload_t = int (*)(void *);
using cuMemAlloc_t = int (*)(unsigned long long *, size_t);
using cuMemFree_t = int (*)(unsigned long long);
using cuMemcpyHtoD_t = int (*)(unsigned long long, const void *, size_t);
using cuMemcpyDtoH_t = int (*)(void *, unsigned long long, size_t);
using cuMemsetD8_t = int (*)(unsigned long long, unsigned char, size_t);
using cuLaunchKernel_t = int (*)(void *, unsigned, unsigned, unsigned,
                                 unsigned, unsigned, unsigned, unsigned,
                                 void *, void **, void **);
using cuEventCreate_t = int (*)(void **, unsigned);
using cuEventRecord_t = int (*)(void *, void *);
using cuEventSynchronize_t = int (*)(void *);
using cuEventElapsedTime_t = int (*)(float *, void *, void *);
using cuEventDestroy_t = int (*)(void *);

using nvrtcCreateProgram_t = int (*)(void **, const char *, const char *, int,
                                     const char **, const char **);
using nvrtcCompileProgram_t = int (*)(void *, int, const char **);
using nvrtcGetProgramLogSize_t = int (*)(void *, size_t *);
using nvrtcGetProgramLog_t = int (*)(void *, char *);
using nvrtcGetPTXSize_t = int (*)(void *, size_t *);
using nvrtcGetPTX_t = int (*)(void *, char *);
using nvrtcDestroyProgram_t = int (*)(void **);

struct DriverApi {
    cuInit_t cuInit = nullptr;
    cuDeviceGetCount_t cuDeviceGetCount = nullptr;
    cuDeviceGet_t cuDeviceGet = nullptr;
    cuDeviceGetName_t cuDeviceGetName = nullptr;
    cuDeviceComputeCapability_t cuDeviceComputeCapability = nullptr;
    cuDeviceGetAttribute_t cuDeviceGetAttribute = nullptr;
    cuDevicePrimaryCtxRetain_t cuDevicePrimaryCtxRetain = nullptr;
    cuCtxSetCurrent_t cuCtxSetCurrent = nullptr;
    cuCtxSynchronize_t cuCtxSynchronize = nullptr;
    cuModuleLoadData_t cuModuleLoadData = nullptr;
    cuModuleGetFunction_t cuModuleGetFunction = nullptr;
    cuModuleUnload_t cuModuleUnload = nullptr;
    cuMemAlloc_t cuMemAlloc = nullptr;
    cuMemFree_t cuMemFree = nullptr;
    cuMemcpyHtoD_t cuMemcpyHtoD = nullptr;
    cuMemcpyDtoH_t cuMemcpyDtoH = nullptr;
    cuMemsetD8_t cuMemsetD8 = nullptr;
    cuLaunchKernel_t cuLaunchKernel = nullptr;
    cuEventCreate_t cuEventCreate = nullptr;
    cuEventRecord_t cuEventRecord = nullptr;
    cuEventSynchronize_t cuEventSynchronize = nullptr;
    cuEventElapsedTime_t cuEventElapsedTime = nullptr;
    cuEventDestroy_t cuEventDestroy = nullptr;
};

template <class T>
bool load_sym(void *lib, const char *name, T &out)
{
    void *p = dlsym(lib, name);
    if (p == nullptr) {
        return false;
    }
    out = reinterpret_cast<T>(p);
    return true;
}

std::string cuda_error(const char *what, int rc)
{
    std::ostringstream s;
    s << what << " failed (CUresult " << rc << ")";
    return s.str();
}

bool read_file(const std::string &path, std::string &out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

} // namespace

Cuda::Cuda() = default;

Cuda::~Cuda()
{
    shutdown();
}

bool Cuda::load_symbols(std::string &err)
{
    const char *candidates[] = {
        "libcuda.so.1",
        "libcuda.so",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
        "/usr/local/nvidia/lib64/libcuda.so.1",
    };
    for (const char *name : candidates) {
        lib_ = dlopen(name, RTLD_NOW | RTLD_GLOBAL);
        if (lib_ != nullptr) {
            break;
        }
    }
    if (lib_ == nullptr) {
        err = "libcuda.so.1 not found; on Colab attach a GPU runtime";
        return false;
    }
    DriverApi *a = new DriverApi();
    bool ok = true;
    ok &= load_sym(lib_, "cuInit", a->cuInit);
    ok &= load_sym(lib_, "cuDeviceGetCount", a->cuDeviceGetCount);
    ok &= load_sym(lib_, "cuDeviceGet", a->cuDeviceGet);
    ok &= load_sym(lib_, "cuDeviceGetName", a->cuDeviceGetName);
    ok &= load_sym(lib_, "cuDeviceComputeCapability", a->cuDeviceComputeCapability);
    ok &= load_sym(lib_, "cuDeviceGetAttribute", a->cuDeviceGetAttribute);
    ok &= load_sym(lib_, "cuDevicePrimaryCtxRetain", a->cuDevicePrimaryCtxRetain);
    ok &= load_sym(lib_, "cuCtxSetCurrent", a->cuCtxSetCurrent);
    ok &= load_sym(lib_, "cuCtxSynchronize", a->cuCtxSynchronize);
    ok &= load_sym(lib_, "cuModuleLoadData", a->cuModuleLoadData);
    ok &= load_sym(lib_, "cuModuleGetFunction", a->cuModuleGetFunction);
    ok &= load_sym(lib_, "cuModuleUnload", a->cuModuleUnload);
    ok &= load_sym(lib_, "cuMemAlloc_v2", a->cuMemAlloc);
    ok &= load_sym(lib_, "cuMemFree_v2", a->cuMemFree);
    ok &= load_sym(lib_, "cuMemcpyHtoD_v2", a->cuMemcpyHtoD);
    ok &= load_sym(lib_, "cuMemcpyDtoH_v2", a->cuMemcpyDtoH);
    ok &= load_sym(lib_, "cuMemsetD8_v2", a->cuMemsetD8);
    ok &= load_sym(lib_, "cuLaunchKernel", a->cuLaunchKernel);
    ok &= load_sym(lib_, "cuEventCreate", a->cuEventCreate);
    ok &= load_sym(lib_, "cuEventRecord", a->cuEventRecord);
    ok &= load_sym(lib_, "cuEventSynchronize", a->cuEventSynchronize);
    ok &= load_sym(lib_, "cuEventElapsedTime", a->cuEventElapsedTime);
    ok &= load_sym(lib_, "cuEventDestroy_v2", a->cuEventDestroy);
    if (!ok) {
        delete a;
        dlclose(lib_);
        lib_ = nullptr;
        err = "libcuda is missing one of the required entry points";
        return false;
    }
    api_ = a;
    return true;
}

bool Cuda::init(int device, std::string &err)
{
    if (!load_symbols(err)) {
        return false;
    }
    DriverApi *a = static_cast<DriverApi *>(api_);
    int rc = a->cuInit(0);
    if (rc != 0) {
        err = cuda_error("cuInit", rc);
        return false;
    }
    int count = 0;
    rc = a->cuDeviceGetCount(&count);
    if (rc != 0 || count <= 0) {
        err = "no CUDA device is visible";
        return false;
    }
    if (device < 0 || device >= count) {
        err = "device index out of range";
        return false;
    }
    int dev = 0;
    rc = a->cuDeviceGet(&dev, device);
    if (rc != 0) {
        err = cuda_error("cuDeviceGet", rc);
        return false;
    }
    rc = a->cuDevicePrimaryCtxRetain(&ctx_, dev);
    if (rc != 0) {
        err = cuda_error("cuDevicePrimaryCtxRetain", rc);
        return false;
    }
    rc = a->cuCtxSetCurrent(ctx_);
    if (rc != 0) {
        err = cuda_error("cuCtxSetCurrent", rc);
        return false;
    }
    char name[256] = {0};
    a->cuDeviceGetName(name, sizeof(name) - 1, dev);
    name_ = name;
    a->cuDeviceComputeCapability(&cc_major_, &cc_minor_, dev);
    a->cuDeviceGetAttribute(&sm_count_, 16, dev); /* MULTIPROCESSOR_COUNT */
    device_index_ = device;
    blocks_ = sm_count_ > 0 ? sm_count_ * 4 : 128;
    if (blocks_ > 1024) {
        blocks_ = 1024;
    }
    if (blocks_ < 1) {
        blocks_ = 1;
    }
    rc = a->cuEventCreate(&ev_start_, 0);
    if (rc == 0) {
        rc = a->cuEventCreate(&ev_stop_, 0);
    }
    have_events_ = (rc == 0);
    ready_ = true;
    return true;
}

void Cuda::shutdown()
{
    DriverApi *a = static_cast<DriverApi *>(api_);
    if (a != nullptr && lib_ != nullptr) {
        if (have_events_) {
            a->cuEventDestroy(ev_start_);
            a->cuEventDestroy(ev_stop_);
        }
        if (ctx_ != nullptr) {
            /* The primary context is owned by the driver/runtime. */
        }
        delete a;
    }
    api_ = nullptr;
    if (lib_ != nullptr) {
        dlclose(lib_);
        lib_ = nullptr;
    }
    ready_ = false;
    have_events_ = false;
    ev_start_ = ev_stop_ = nullptr;
    ctx_ = nullptr;
}

bool Cuda::set_thread_context(std::string &err)
{
    if (!ready_) {
        err = "CUDA is not initialized";
        return false;
    }
    DriverApi *a = static_cast<DriverApi *>(api_);
    int rc = a->cuCtxSetCurrent(ctx_);
    if (rc != 0) {
        err = cuda_error("cuCtxSetCurrent(worker)", rc);
        return false;
    }
    return true;
}

std::string Cuda::info() const
{
    std::ostringstream s;
    s << name_ << " sm_" << cc_major_ << cc_minor_ << ", " << sm_count_
      << " SMs, " << blocks_ << " blocks x 256 threads";
    if (!load_kind_.empty()) {
        s << ", kernels=" << load_kind_;
    }
    return s.str();
}

bool Cuda::load_module_data(const void *data, size_t len, CudaModule &mod,
                            std::string &err)
{
    if (!ready_) {
        err = "CUDA is not initialized";
        return false;
    }
    DriverApi *a = static_cast<DriverApi *>(api_);
    std::vector<char> buf(len + 1, 0);
    if (len > 0) {
        std::memcpy(buf.data(), data, len);
    }
    mod.handle = nullptr;
    int rc = a->cuModuleLoadData(&mod.handle, buf.data());
    if (rc != 0) {
        err = cuda_error("cuModuleLoadData", rc);
        return false;
    }
    return true;
}

bool Cuda::load_module_text(const std::string &text, CudaModule &mod,
                            std::string &err)
{
    return load_module_data(text.c_str(), text.size(), mod, err);
}

bool Cuda::get_function(CudaModule &mod, const char *name, void *&fn,
                        std::string &err)
{
    DriverApi *a = static_cast<DriverApi *>(api_);
    fn = nullptr;
    int rc = a->cuModuleGetFunction(&fn, mod.handle, name);
    if (rc != 0) {
        err = cuda_error(name, rc);
        return false;
    }
    return true;
}

void Cuda::unload_module(CudaModule &mod)
{
    DriverApi *a = static_cast<DriverApi *>(api_);
    if (a != nullptr && mod.handle != nullptr) {
        a->cuModuleUnload(mod.handle);
        mod.handle = nullptr;
    }
}

bool Cuda::load_equix_kernels(CudaModule &mod, std::string &err)
{
    std::string path;
    if (cc_major_ == 7 && cc_minor_ == 5) {
        path = find_repo_file("kernels/equix_kernel_sm75.cubin");
        if (!path.empty()) {
            std::string data;
            if (read_file(path, data) &&
                load_module_data(data.data(), data.size(), mod, err)) {
                load_kind_ = "sm_75 cubin";
                return true;
            }
        }
    }
    path = find_repo_file("kernels/equix_kernel.ptx");
    if (!path.empty()) {
        std::string data;
        if (read_file(path, data) &&
            load_module_text(data, mod, err)) {
            load_kind_ = "driver-JIT PTX";
            return true;
        }
    }
    /* Last resort: C++ host asks NVRTC for PTX matching this driver. */
    path = find_repo_file("cuda/equix_kernel.cu");
    if (path.empty()) {
        err = "kernels/equix_kernel.{cubin,ptx} and cuda/equix_kernel.cu not found";
        return false;
    }
    std::string source;
    if (!read_file(path, source)) {
        err = "cannot read " + path;
        return false;
    }
    std::string ptx;
    if (!compile_nvrtc(source, ptx, err)) {
        return false;
    }
    if (!load_module_text(ptx, mod, err)) {
        return false;
    }
    load_kind_ = "NVRTC";
    return true;
}

bool Cuda::compile_nvrtc(const std::string &source, std::string &ptx,
                         std::string &err)
{
    const char *env = std::getenv("EQUIX_NVRTC");
    const char *cands[] = {
        env,
        "libnvrtc.so.12",
        "libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so.12",
    };
    void *lib = nullptr;
    for (const char *c : cands) {
        if (c != nullptr) {
            lib = dlopen(c, RTLD_NOW | RTLD_GLOBAL);
            if (lib != nullptr) {
                break;
            }
        }
    }
    if (lib == nullptr) {
        err = "libnvrtc not found (set EQUIX_NVRTC)";
        return false;
    }
    nvrtcCreateProgram_t create = nullptr;
    nvrtcCompileProgram_t compile = nullptr;
    nvrtcGetProgramLogSize_t log_size = nullptr;
    nvrtcGetProgramLog_t get_log = nullptr;
    nvrtcGetPTXSize_t ptx_size = nullptr;
    nvrtcGetPTX_t get_ptx = nullptr;
    nvrtcDestroyProgram_t destroy = nullptr;
    bool ok = true;
    ok &= load_sym(lib, "nvrtcCreateProgram", create);
    ok &= load_sym(lib, "nvrtcCompileProgram", compile);
    ok &= load_sym(lib, "nvrtcGetProgramLogSize", log_size);
    ok &= load_sym(lib, "nvrtcGetProgramLog", get_log);
    ok &= load_sym(lib, "nvrtcGetPTXSize", ptx_size);
    ok &= load_sym(lib, "nvrtcGetPTX", get_ptx);
    ok &= load_sym(lib, "nvrtcDestroyProgram", destroy);
    if (!ok) {
        dlclose(lib);
        err = "libnvrtc is missing an entry point";
        return false;
    }
    void *prog = nullptr;
    int rc = create(&prog, source.c_str(), "equix_kernel.cu", 0, nullptr, nullptr);
    if (rc != 0) {
        dlclose(lib);
        err = "nvrtcCreateProgram failed";
        return false;
    }
    char arch[64];
    std::snprintf(arch, sizeof(arch), "--gpu-architecture=compute_%d%d",
                  cc_major_, cc_minor_);
    const char *opts[] = {arch, "--std=c++17"};
    rc = compile(prog, 2, opts);
    size_t log_n = 0;
    log_size(prog, &log_n);
    std::string log(log_n + 1, '\0');
    if (log_n > 0) {
        get_log(prog, &log[0]);
    }
    if (rc != 0) {
        destroy(&prog);
        dlclose(lib);
        err = "NVRTC compile failed: " + log;
        return false;
    }
    size_t ptx_n = 0;
    rc = ptx_size(prog, &ptx_n);
    if (rc != 0) {
        destroy(&prog);
        dlclose(lib);
        err = "nvrtcGetPTXSize failed";
        return false;
    }
    ptx.assign(ptx_n, '\0');
    rc = get_ptx(prog, &ptx[0]);
    destroy(&prog);
    dlclose(lib);
    if (rc != 0) {
        err = "nvrtcGetPTX failed";
        return false;
    }
    return true;
}

bool Cuda::alloc(uint64_t &dev, size_t bytes, std::string &err)
{
    DriverApi *a = static_cast<DriverApi *>(api_);
    unsigned long long p = 0;
    int rc = a->cuMemAlloc(&p, bytes);
    if (rc != 0) {
        err = cuda_error("cuMemAlloc", rc);
        return false;
    }
    dev = p;
    return true;
}

bool Cuda::free_mem(uint64_t dev, std::string &err)
{
    DriverApi *a = static_cast<DriverApi *>(api_);
    int rc = a->cuMemFree(dev);
    if (rc != 0) {
        err = cuda_error("cuMemFree", rc);
        return false;
    }
    return true;
}

bool Cuda::htod(uint64_t dev, const void *host, size_t bytes, std::string &err)
{
    DriverApi *a = static_cast<DriverApi *>(api_);
    int rc = a->cuMemcpyHtoD(dev, host, bytes);
    if (rc != 0) {
        err = cuda_error("cuMemcpyHtoD", rc);
        return false;
    }
    return true;
}

bool Cuda::dtoh(void *host, uint64_t dev, size_t bytes, std::string &err)
{
    DriverApi *a = static_cast<DriverApi *>(api_);
    int rc = a->cuMemcpyDtoH(host, dev, bytes);
    if (rc != 0) {
        err = cuda_error("cuMemcpyDtoH", rc);
        return false;
    }
    return true;
}

bool Cuda::zero(uint64_t dev, size_t bytes, std::string &err)
{
    DriverApi *a = static_cast<DriverApi *>(api_);
    int rc = a->cuMemsetD8(dev, 0, bytes);
    if (rc != 0) {
        err = cuda_error("cuMemsetD8", rc);
        return false;
    }
    return true;
}

bool Cuda::launch(void *fn, unsigned grid, unsigned block, unsigned shared,
                  void **params, double *out_ms, std::string &err)
{
    DriverApi *a = static_cast<DriverApi *>(api_);
    if (have_events_) {
        a->cuEventRecord(ev_start_, nullptr);
    }
    int rc = a->cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, shared, nullptr,
                               params, nullptr);
    if (rc != 0) {
        err = cuda_error("cuLaunchKernel", rc);
        return false;
    }
    if (have_events_) {
        a->cuEventRecord(ev_stop_, nullptr);
        rc = a->cuEventSynchronize(ev_stop_);
        if (rc != 0) {
            err = cuda_error("cuEventSynchronize", rc);
            return false;
        }
        float ms = 0.0f;
        if (a->cuEventElapsedTime(&ms, ev_start_, ev_stop_) == 0 &&
            out_ms != nullptr) {
            *out_ms = (double)ms;
        }
    } else {
        rc = a->cuCtxSynchronize();
        if (rc != 0) {
            err = cuda_error("cuCtxSynchronize", rc);
            return false;
        }
    }
    return true;
}

bool Cuda::sync(std::string &err)
{
    DriverApi *a = static_cast<DriverApi *>(api_);
    int rc = a->cuCtxSynchronize();
    if (rc != 0) {
        err = cuda_error("cuCtxSynchronize", rc);
        return false;
    }
    return true;
}

} // namespace equix
