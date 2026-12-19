#ifndef EQUIX_CUDA_DRIVER_HPP
#define EQUIX_CUDA_DRIVER_HPP

#include <cstddef>
#include <cstdint>
#include <string>

namespace equix {

struct CudaModule {
    void *handle = nullptr;
};

/*
 * Minimal CUDA driver API wrapper.  libcuda.so.1 is opened with dlopen(), so
 * the binary builds on a machine with no driver or CUDA headers and only
 * needs the driver at run time (the Colab T4 case).
 */
class Cuda {
public:
    Cuda();
    ~Cuda();
    Cuda(const Cuda &) = delete;
    Cuda &operator=(const Cuda &) = delete;

    bool init(int device, std::string &err);
    void shutdown();
    bool ready() const { return ready_; }
    /* Make this thread's current context the one init() retained.  Worker
     * threads use this before cuModuleLoadData(). */
    bool set_thread_context(std::string &err);

    bool load_module_data(const void *data, size_t len, CudaModule &mod,
                          std::string &err);
    bool load_module_text(const std::string &text, CudaModule &mod,
                          std::string &err);
    /* sm_75 CUBIN, then checked-in PTX, then NVRTC on cuda/equix_kernel.cu. */
    bool load_equix_kernels(CudaModule &mod, std::string &err);
    bool get_function(CudaModule &mod, const char *name, void *&fn,
                      std::string &err);
    void unload_module(CudaModule &mod);

    bool alloc(uint64_t &dev, size_t bytes, std::string &err);
    bool free_mem(uint64_t dev, std::string &err);
    bool htod(uint64_t dev, const void *host, size_t bytes, std::string &err);
    bool dtoh(void *host, uint64_t dev, size_t bytes, std::string &err);
    bool zero(uint64_t dev, size_t bytes, std::string &err);
    bool launch(void *fn, unsigned grid, unsigned block, unsigned shared,
                void **params, double *out_ms, std::string &err);
    bool sync(std::string &err);

    int device() const { return device_index_; }
    int sm_count() const { return sm_count_; }
    int cc_major() const { return cc_major_; }
    int cc_minor() const { return cc_minor_; }
    int blocks() const { return blocks_; }
    const std::string &name() const { return name_; }
    const std::string &load_kind() const { return load_kind_; }
    std::string info() const;

private:
    void *lib_ = nullptr;
    void *api_ = nullptr;
    void *ctx_ = nullptr;
    bool ready_ = false;
    bool have_events_ = false;
    int device_index_ = 0;
    int sm_count_ = 0;
    int cc_major_ = 0;
    int cc_minor_ = 0;
    int blocks_ = 1;
    std::string name_;
    std::string load_kind_;
    void *ev_start_ = nullptr;
    void *ev_stop_ = nullptr;

    bool load_symbols(std::string &err);
    bool compile_nvrtc(const std::string &source, std::string &ptx,
                       std::string &err);
    bool load_cubin_or_ptx(const void *data, size_t len, CudaModule &mod,
                           std::string &err);
};

} // namespace equix

#endif
