/*
 * equix-solver -- C++ host for the Equi-X GPU solver.
 *
 * Paths:
 *   solve  : C-emitted program-specialized HashX PTX (driver-JIT) +
 *            precompiled Equi-X reducer kernel
 *   solve --cpu : Tor's reference C solver
 *   tor    : Tor hs_pow_solve() loop; generic HashX interpreter kernel because
 *            every nonce changes the HashX program
 *   bench  : kernel-only throughput of the JIT + reducer
 */

#include "cuda_driver.hpp"
#include "hashx_jit.h"
#include "sass_jit.h"
#include "paths.hpp"

#include "../native/equix_shim.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr size_t INDEX_SPACE = 65536;
constexpr size_t MAX_JOBS = 8192;
constexpr size_t HEAP_SIZE = 2927616;
constexpr size_t SMEM_TOTAL = 4096 + 3 * 3584 + 16 + 8 * 8 * 2;
constexpr size_t RESULT_SIZE = 136;
constexpr size_t TOR_HIT_SIZE = 44;
constexpr unsigned BLOCK_SIZE = 256;
constexpr size_t MAX_SOLS = 8;

struct EquixResult {
    uint32_t count;
    uint32_t pad;
    uint16_t idx[MAX_SOLS][8];
};
struct TorHit {
    uint32_t found;
    uint32_t job;
    uint32_t pad;
    uint16_t idx[8];
    uint8_t nonce[16];
};
static_assert(sizeof(EquixResult) == RESULT_SIZE, "result ABI");
static_assert(sizeof(TorHit) == TOR_HIT_SIZE, "Tor hit ABI");

const char PSTRING[] = "Tor hs intro v1";
constexpr size_t PSTRING_LEN = 16;
constexpr size_t PREFIX_LEN = 80;
constexpr size_t NONCE_LEN = 16;
constexpr size_t CHALLENGE_LEN = 100;
constexpr size_t SOLUTION_LEN = 16;

int fail(const std::string &msg)
{
    std::cerr << "equix-solver: " << msg << "\n";
    return 1;
}

std::string arg_value(int argc, char **argv, const std::string &name,
                      const std::string &fallback = std::string())
{
    for (int i = 2; i + 1 < argc; i++) {
        if (name == argv[i]) {
            return argv[i + 1];
        }
    }
    return fallback;
}

bool has_flag(int argc, char **argv, const std::string &name)
{
    for (int i = 2; i < argc; i++) {
        if (name == argv[i]) {
            return true;
        }
    }
    return false;
}

int hex_nibble(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

bool parse_hex(const std::string &s, std::vector<uint8_t> &out)
{
    if (s.size() % 2 != 0) {
        return false;
    }
    out.resize(s.size() / 2);
    for (size_t i = 0; i < out.size(); i++) {
        int hi = hex_nibble(s[2 * i]);
        int lo = hex_nibble(s[2 * i + 1]);
        if (hi < 0 || lo < 0) {
            return false;
        }
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return true;
}

std::string to_hex(const uint8_t *p, size_t n)
{
    static const char digits[] = "0123456789abcdef";
    std::string s;
    s.resize(n * 2);
    for (size_t i = 0; i < n; i++) {
        s[2 * i] = digits[p[i] >> 4];
        s[2 * i + 1] = digits[p[i] & 15];
    }
    return s;
}

std::string idx_text(const uint16_t idx[8])
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%04x %04x %04x %04x %04x %04x %04x %04x",
                  idx[0], idx[1], idx[2], idx[3], idx[4], idx[5], idx[6], idx[7]);
    return buf;
}

void idx_bytes(const uint16_t idx[8], uint8_t out[16])
{
    for (int i = 0; i < 8; i++) {
        out[2 * i] = (uint8_t)(idx[i] & 0xff);
        out[2 * i + 1] = (uint8_t)(idx[i] >> 8);
    }
}

void random_bytes(uint8_t *out, size_t n)
{
    std::ifstream f("/dev/urandom", std::ios::binary);
    if (f && f.read(reinterpret_cast<char *>(out), (std::streamsize)n)) {
        return;
    }
    for (size_t i = 0; i < n; i++) {
        out[i] = (uint8_t)(std::rand() & 0xff);
    }
}

std::vector<uint8_t> build_prefix(const std::vector<uint8_t> &id,
                                  const std::vector<uint8_t> &seed)
{
    std::vector<uint8_t> p;
    p.insert(p.end(), PSTRING, PSTRING + PSTRING_LEN);
    p.insert(p.end(), id.begin(), id.end());
    p.insert(p.end(), seed.begin(), seed.end());
    return p;
}

std::vector<uint8_t> build_challenge(const std::vector<uint8_t> &prefix,
                                     const uint8_t nonce[16], uint32_t effort)
{
    std::vector<uint8_t> c = prefix;
    c.insert(c.end(), nonce, nonce + 16);
    c.push_back((uint8_t)(effort >> 24));
    c.push_back((uint8_t)(effort >> 16));
    c.push_back((uint8_t)(effort >> 8));
    c.push_back((uint8_t)effort);
    return c;
}

void increment_nonce(uint8_t nonce[16])
{
    for (int i = 0; i < 16; i++) {
        uint8_t prev = nonce[i];
        nonce[i] = (uint8_t)(prev + 1);
        if (nonce[i] > prev) {
            break;
        }
    }
}

uint32_t solution_effort_r(const std::vector<uint8_t> &challenge,
                           const uint16_t idx[8])
{
    uint8_t sol[16];
    idx_bytes(idx, sol);
    std::vector<uint8_t> msg = challenge;
    msg.insert(msg.end(), sol, sol + 16);
    uint8_t digest[4] = {0, 0, 0, 0};
    if (ex_ref_blake2b4(msg.data(), msg.size(), digest) != 0) {
        return 0xffffffffu;
    }
    return ((uint32_t)digest[0] << 24) | ((uint32_t)digest[1] << 16) |
           ((uint32_t)digest[2] << 8) | (uint32_t)digest[3];
}

struct Ref {
    ex_ref_ctx *ctx = nullptr;
    Ref()
    {
        ctx = ex_ref_alloc();
    }
    ~Ref()
    {
        if (ctx != nullptr) {
            ex_ref_free(ctx);
        }
    }
    int export_prog(const std::vector<uint8_t> &challenge, uint64_t keys[4],
                    uint64_t prog[512], uint32_t *count)
    {
        return ex_ref_export(ctx, challenge.data(), challenge.size(), keys,
                             prog, count);
    }
    std::vector<std::array<uint16_t, 8>> solve(const std::vector<uint8_t> &ch)
    {
        uint16_t out[8][8];
        uint32_t count = 0, flags = 0;
        std::vector<std::array<uint16_t, 8>> result;
        int rc = ex_ref_solve(ctx, ch.data(), ch.size(), out, &count, &flags);
        if (rc != 0) {
            return result;
        }
        for (uint32_t i = 0; i < count && i < 8; i++) {
            std::array<uint16_t, 8> a;
            std::memcpy(a.data(), out[i], sizeof(a));
            result.push_back(a);
        }
        return result;
    }
};

/*
 * Launch the C-emitted PTX hash kernel for one fixed challenge.  The module
 * and function have already been created (possibly by a producer thread).
 */
bool launch_hash_kernel(equix::Cuda &cuda, void *fn, const uint64_t keys[4],
                        uint64_t d_hashes, double *hash_ms, std::string &err)
{
    uint64_t k0 = keys[0], k1 = keys[1], k2 = keys[2], k3 = keys[3];
    uint64_t out = d_hashes;
    uint32_t start = 0, count = (uint32_t)INDEX_SPACE;
    void *params[] = {&k0, &k1, &k2, &k3, &out, &start, &count};
    return cuda.launch(fn,
                       (unsigned)((INDEX_SPACE + BLOCK_SIZE - 1) / BLOCK_SIZE),
                       BLOCK_SIZE, 0, params, hash_ms, err);
}

/*
 * JIT-load one challenge and fill a 65536-entry device hash table.
 * Returns the module and function through caller-owned handles.
 */
bool jit_hashes(equix::Cuda &cuda, Ref &ref, const std::vector<uint8_t> &challenge,
                uint64_t d_hashes, equix::CudaModule &jit_mod, std::string &err,
                double *hash_ms, int hash_repeats = 1,
                std::vector<double> *hash_times = nullptr,
                bool use_sass = false)
{
    uint64_t keys[4], prog[512];
    uint32_t n = 0;
    int rc = ref.export_prog(challenge, keys, prog, &n);
    if (rc != 0) {
        err = "HashX rejected the challenge seed";
        return false;
    }
    bool ok = false;
    if (use_sass) {
        size_t cubin_len = 0;
        char *cubin = equix_hashx_sass_generate(keys, prog, &cubin_len);
        if (cubin == nullptr) {
            err = "direct SASS emitter failed";
            return false;
        }
        ok = cuda.load_module_data(cubin, cubin_len, jit_mod, err);
        equix_hashx_sass_free(cubin);
    } else {
        size_t ptx_len = 0;
        char *ptx = equix_hashx_ptx_generate(keys, prog, &ptx_len);
        if (ptx == nullptr) {
            err = "C PTX emitter failed";
            return false;
        }
        ok = cuda.load_module_text(std::string(ptx, ptx_len), jit_mod, err);
        equix_hashx_ptx_free(ptx);
    }
    if (!ok) {
        return false;
    }
    void *fn = nullptr;
    if (!cuda.get_function(jit_mod, "equix_hashx_jit", fn, err)) {
        return false;
    }
    double best = 1.0e300;
    for (int r = 0; r < hash_repeats; r++) {
        double ms = 0.0;
        if (!launch_hash_kernel(cuda, fn, keys, d_hashes, &ms, err)) {
            return false;
        }
        if (hash_times != nullptr) {
            hash_times->push_back(ms);
        }
        if (ms < best) {
            best = ms;
        }
    }
    if (hash_ms != nullptr) {
        *hash_ms = best;
    }
    return true;
}

int cmd_solve(int argc, char **argv)
{
    std::vector<uint8_t> challenge;
    std::string hex = arg_value(argc, argv, "--challenge");
    std::string text = arg_value(argc, argv, "--text");
    if (!hex.empty()) {
        if (!parse_hex(hex, challenge) || challenge.size() != CHALLENGE_LEN) {
            return fail("--challenge must be a 100-byte Tor challenge in hex");
        }
    } else if (!text.empty()) {
        challenge.assign(text.begin(), text.end());
    } else {
        return fail("give --challenge HEX (Tor) or --text STRING");
    }

    Ref ref;
    if (ref.ctx == nullptr) {
        return fail("cannot allocate the CPU reference");
    }
    if (has_flag(argc, argv, "--cpu")) {
        auto sols = ref.solve(challenge);
        for (const auto &s : sols) {
            std::cout << idx_text(s.data()) << "\n";
        }
        std::cerr << sols.size() << " solution(s) (CPU)\n";
        return 0;
    }

    int device = std::atoi(arg_value(argc, argv, "--device", "0").c_str());
    equix::Cuda cuda;
    std::string err;
    if (!cuda.init(device, err)) {
        return fail(err);
    }
    equix::CudaModule base;
    if (!cuda.load_equix_kernels(base, err)) {
        return fail(err);
    }
    if (has_flag(argc, argv, "--interpret")) {
        /* No PTX JIT: the precompiled CUBIN reads the HashX program as data
         * and interprets it.  This is the "CUBIN gets the input" path. */
        void *fn_solve = nullptr;
        if (!cuda.get_function(base, "equix_solve_kernel", fn_solve, err)) {
            return fail(err);
        }
        uint64_t keys[4], prog[512];
        uint32_t n = 0;
        int erc = ref.export_prog(challenge, keys, prog, &n);
        if (erc == 1) {
            std::cerr << "HashX rejected the challenge seed\n";
            return 0;
        }
        if (erc != 0) {
            return fail("HashX export failed");
        }
        uint64_t d_keys = 0, d_prog = 0, d_work = 0, d_results = 0;
        if (!cuda.alloc(d_keys, sizeof(keys), err) ||
            !cuda.alloc(d_prog, sizeof(prog), err) ||
            !cuda.alloc(d_work, (size_t)cuda.blocks() * HEAP_SIZE, err) ||
            !cuda.alloc(d_results, RESULT_SIZE, err) ||
            !cuda.htod(d_keys, keys, sizeof(keys), err) ||
            !cuda.htod(d_prog, prog, sizeof(prog), err) ||
            !cuda.zero(d_results, RESULT_SIZE, err)) {
            return fail(err);
        }
        uint32_t jobs = 1;
        void *params[] = {&d_keys, &d_prog, &d_work, &d_results, &jobs};
        double ms = 0.0;
        if (!cuda.launch(fn_solve, 1, BLOCK_SIZE, SMEM_TOTAL, params, &ms, err)) {
            return fail(err);
        }
        EquixResult result;
        if (!cuda.dtoh(&result, d_results, RESULT_SIZE, err)) {
            return fail(err);
        }
        uint32_t count = std::min<uint32_t>(result.count, 8);
        for (uint32_t i = 0; i < count; i++) {
            if (ex_ref_verify(ref.ctx, challenge.data(), challenge.size(),
                              result.idx[i]) != 0) {
                return fail("GPU interpreter produced an invalid solution");
            }
            std::cout << idx_text(result.idx[i]) << "\n";
        }
        std::cerr << count << " solution(s) (GPU: " << cuda.info()
                  << ", precompiled interpreter CUBIN, no JIT, " << ms
                  << " ms)\n";
        cuda.free_mem(d_results, err);
        cuda.free_mem(d_work, err);
        cuda.free_mem(d_prog, err);
        cuda.free_mem(d_keys, err);
        cuda.unload_module(base);
        return 0;
    }
    void *fn_reduce = nullptr;
    if (!cuda.get_function(base, "equix_from_hashes_kernel", fn_reduce, err)) {
        return fail(err);
    }
    uint64_t d_hashes = 0, d_work = 0, d_results = 0;
    if (!cuda.alloc(d_hashes, INDEX_SPACE * 8, err) ||
        !cuda.alloc(d_work, (size_t)cuda.blocks() * HEAP_SIZE, err) ||
        !cuda.alloc(d_results, RESULT_SIZE, err)) {
        return fail(err);
    }
    equix::CudaModule jit;
    bool use_sass = has_flag(argc, argv, "--sass");
    double hash_ms = 0.0;
    if (!jit_hashes(cuda, ref, challenge, d_hashes, jit, err, &hash_ms,
                    1, nullptr, use_sass)) {
        return fail(err);
    }
    if (!cuda.zero(d_results, RESULT_SIZE, err)) {
        return fail(err);
    }
    uint64_t hp = d_hashes, wp = d_work, rp = d_results;
    uint32_t jobs = 1, hash_jobs = 1;
    void *params[] = {&hp, &wp, &rp, &jobs, &hash_jobs};
    double reduce_ms = 0.0;
    if (!cuda.launch(fn_reduce, 1, BLOCK_SIZE, SMEM_TOTAL, params, &reduce_ms,
                     err)) {
        return fail(err);
    }
    EquixResult result;
    if (!cuda.dtoh(&result, d_results, RESULT_SIZE, err)) {
        return fail(err);
    }
    uint32_t count = std::min<uint32_t>(result.count, 8);
    for (uint32_t i = 0; i < count; i++) {
        if (ex_ref_verify(ref.ctx, challenge.data(), challenge.size(),
                          result.idx[i]) != 0) {
            return fail("GPU produced an invalid Equi-X solution");
        }
        std::cout << idx_text(result.idx[i]) << "\n";
    }
    std::cerr << count << " solution(s) (GPU: " << cuda.info()
              << (use_sass ? ", C-emitted HashX SASS (direct CUBIN)"
                           : ", C-emitted HashX PTX")
              << ", hash " << hash_ms
              << " ms, reduce " << reduce_ms << " ms)\n";
    cuda.unload_module(jit);
    cuda.free_mem(d_results, err);
    cuda.free_mem(d_work, err);
    cuda.free_mem(d_hashes, err);
    cuda.unload_module(base);
    return 0;
}

int cmd_verify(int argc, char **argv)
{
    std::vector<uint8_t> ch, sol;
    std::string ch_hex = arg_value(argc, argv, "--challenge");
    std::string sol_hex = arg_value(argc, argv, "--solution");
    if (ch_hex.empty() || !parse_hex(ch_hex, ch) || ch.size() != CHALLENGE_LEN) {
        return fail("--challenge must be a 100-byte Tor challenge in hex");
    }
    if (sol_hex.empty() || !parse_hex(sol_hex, sol) || sol.size() != SOLUTION_LEN) {
        return fail("--solution must be the 16-byte packed Equi-X solution");
    }
    uint16_t idx[8];
    for (int i = 0; i < 8; i++) {
        idx[i] = (uint16_t)(sol[2 * i] | ((uint16_t)sol[2 * i + 1] << 8));
    }
    Ref ref;
    if (ref.ctx == nullptr) {
        return fail("cannot allocate the CPU reference");
    }
    int result = ex_ref_verify(ref.ctx, ch.data(), ch.size(), idx);
    uint32_t r = solution_effort_r(ch, idx);
    std::cout << "equix_result=" << result << "\n";
    std::cout << "effort_r=" << r << "\n";
    std::cout << "effort_ok_for_effort_1=" << (r <= 0xffffffffu ? 1 : 0) << "\n";
    return result == 0 ? 0 : 1;
}

int cmd_tor(int argc, char **argv)
{
    std::vector<uint8_t> id, seed, prefix;
    std::string id_hex = arg_value(argc, argv, "--blinded-id");
    std::string seed_hex = arg_value(argc, argv, "--seed");
    if (id_hex.empty() || !parse_hex(id_hex, id) || id.size() != 32) {
        return fail("--blinded-id must be 32 bytes in hex");
    }
    if (seed_hex.empty() || !parse_hex(seed_hex, seed) || seed.size() != 32) {
        return fail("--seed must be 32 bytes in hex");
    }
    prefix = build_prefix(id, seed);
    uint32_t effort = (uint32_t)std::strtoul(
        arg_value(argc, argv, "--effort", "1").c_str(), nullptr, 0);
    if (effort == 0) {
        return fail("--effort must be positive");
    }
    uint8_t nonce[16];
    std::string nonce_hex = arg_value(argc, argv, "--nonce");
    if (nonce_hex.empty()) {
        random_bytes(nonce, sizeof(nonce));
    } else {
        std::vector<uint8_t> n;
        if (!parse_hex(nonce_hex, n) || n.size() != NONCE_LEN) {
            return fail("--nonce must be 16 bytes in hex");
        }
        std::memcpy(nonce, n.data(), 16);
    }
    int chunk = std::max(1, std::atoi(
        arg_value(argc, argv, "--initial-chunk", "64").c_str()));
    int max_chunk = std::max(1, std::atoi(
        arg_value(argc, argv, "--max-chunk", "4096").c_str()));
    max_chunk = std::min<int>(max_chunk, (int)MAX_JOBS);
    chunk = std::min(chunk, max_chunk);
    bool have_max = !arg_value(argc, argv, "--max-attempts").empty();
    uint64_t max_attempts = have_max
        ? std::strtoull(arg_value(argc, argv, "--max-attempts").c_str(), nullptr, 0)
        : 0;
    bool have_limit = !arg_value(argc, argv, "--time-limit").empty();
    double time_limit = have_limit
        ? std::atof(arg_value(argc, argv, "--time-limit").c_str())
        : 0.0;
    int device = std::atoi(arg_value(argc, argv, "--device", "0").c_str());
    bool json = has_flag(argc, argv, "--json");
    bool verbose = has_flag(argc, argv, "--verbose");

    Ref ref;
    if (ref.ctx == nullptr) {
        return fail("cannot allocate the CPU reference");
    }
    equix::Cuda cuda;
    std::string err;
    if (!cuda.init(device, err)) {
        return fail(err);
    }
    equix::CudaModule base;
    if (!cuda.load_equix_kernels(base, err)) {
        return fail(err);
    }
    void *fn_tor = nullptr;
    if (!cuda.get_function(base, "equix_tor_kernel", fn_tor, err)) {
        return fail(err);
    }
    if (verbose) {
        std::cerr << "device: " << cuda.info() << "\n";
    }
    uint64_t d_work = 0, d_keys = 0, d_prog = 0, d_nonces = 0, d_prefix = 0,
             d_hit = 0, d_stop = 0;
    size_t blocks = (size_t)cuda.blocks();
    bool ok = cuda.alloc(d_work, blocks * HEAP_SIZE, err) &&
              cuda.alloc(d_keys, MAX_JOBS * 32, err) &&
              cuda.alloc(d_prog, MAX_JOBS * 512 * 8, err) &&
              cuda.alloc(d_nonces, MAX_JOBS * NONCE_LEN, err) &&
              cuda.alloc(d_prefix, PREFIX_LEN, err) &&
              cuda.alloc(d_hit, TOR_HIT_SIZE, err) &&
              cuda.alloc(d_stop, 4, err);
    if (!ok || !cuda.htod(d_prefix, prefix.data(), PREFIX_LEN, err)) {
        return fail(err);
    }

    auto start_time = std::chrono::steady_clock::now();
    uint64_t attempts = 0, chunks = 0;
    int current_chunk = chunk;
    while (true) {
        if (have_limit) {
            double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start_time).count();
            if (elapsed >= time_limit) {
                std::cerr << "no solution within the time limit\n";
                return 1;
            }
        }
        if (have_max && attempts >= max_attempts) {
            std::cerr << "no solution within --max-attempts\n";
            return 1;
        }
        uint64_t n = (uint64_t)current_chunk;
        if (have_max) {
            n = std::min<uint64_t>(n, max_attempts - attempts);
        }
        if (n == 0) {
            std::cerr << "no solution within --max-attempts\n";
            return 1;
        }
        std::vector<uint64_t> keys((size_t)n * 4);
        std::vector<uint64_t> progs((size_t)n * 512);
        std::vector<uint8_t> nonces((size_t)n * NONCE_LEN);
        uint64_t valid = 0;
        for (uint64_t j = 0; j < n; j++) {
            std::vector<uint8_t> ch = build_challenge(prefix, nonce, effort);
            uint64_t k[4], p[512];
            uint32_t pc = 0;
            if (ref.export_prog(ch, k, p, &pc) == 0) {
                std::memcpy(&keys[(size_t)valid * 4], k, sizeof(k));
                std::memcpy(&progs[(size_t)valid * 512], p, sizeof(p));
                std::memcpy(&nonces[(size_t)valid * NONCE_LEN], nonce, NONCE_LEN);
                valid++;
            }
            increment_nonce(nonce);
        }
        attempts += n;
        chunks++;
        if (valid > 0) {
            ok = cuda.htod(d_keys, keys.data(), valid * 32, err) &&
                 cuda.htod(d_prog, progs.data(), valid * 4096, err) &&
                 cuda.htod(d_nonces, nonces.data(), valid * NONCE_LEN, err) &&
                 cuda.zero(d_hit, TOR_HIT_SIZE, err) &&
                 cuda.zero(d_stop, 4, err);
            if (!ok) {
                return fail(err);
            }
            uint32_t valid32 = (uint32_t)valid;
            uint32_t effort_arg = effort;
            void *params[] = {&d_keys, &d_prog, &d_nonces, &d_prefix,
                              &d_work, &d_hit, &d_stop, &valid32, &effort_arg};
            double kernel_ms = 0.0;
            if (!cuda.launch(fn_tor, (unsigned)std::min<uint64_t>(blocks, valid),
                             BLOCK_SIZE, SMEM_TOTAL, params, &kernel_ms, err)) {
                return fail(err);
            }
            TorHit hit;
            if (!cuda.dtoh(&hit, d_hit, TOR_HIT_SIZE, err)) {
                return fail(err);
            }
            if (hit.found) {
                std::vector<uint8_t> ch = build_challenge(prefix, hit.nonce, effort);
                if (ex_ref_verify(ref.ctx, ch.data(), ch.size(), hit.idx) != 0) {
                    return fail("GPU returned an invalid Equi-X solution");
                }
                uint32_t r = solution_effort_r(ch, hit.idx);
                if ((uint64_t)r * effort > 0xffffffffULL) {
                    return fail("GPU solution failed Tor's effort test");
                }
                uint8_t sol[16];
                idx_bytes(hit.idx, sol);
                double elapsed = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - start_time).count();
                if (json) {
                    std::cout << "{\n"
                              << "  \"nonce_hex\": \"" << to_hex(hit.nonce, 16) << "\",\n"
                              << "  \"solution\": \"" << to_hex(sol, 16) << "\",\n"
                              << "  \"effort\": " << effort << ",\n"
                              << "  \"effort_r\": " << r << ",\n"
                              << "  \"verified\": true,\n"
                              << "  \"idx\": [" << hit.idx[0] << ", " << hit.idx[1]
                              << ", " << hit.idx[2] << ", " << hit.idx[3] << ", "
                              << hit.idx[4] << ", " << hit.idx[5] << ", "
                              << hit.idx[6] << ", " << hit.idx[7] << "],\n"
                              << "  \"attempts\": " << attempts << ",\n"
                              << "  \"chunks\": " << chunks << ",\n"
                              << "  \"kernel_ms\": " << kernel_ms << ",\n"
                              << "  \"total_s\": " << elapsed << "\n"
                              << "}\n";
                } else {
                    std::cout << "device:   " << cuda.info() << "\n"
                              << "nonce:    " << to_hex(hit.nonce, 16) << "\n"
                              << "solution: " << to_hex(sol, 16) << "\n"
                              << "idx:      " << idx_text(hit.idx) << "\n"
                              << "effort:   " << effort << "  R=" << r
                              << "  verified=true\n"
                              << "attempts: " << attempts << " nonces in "
                              << chunks << " chunk(s), kernel=" << kernel_ms
                              << " ms, total=" << elapsed << " s\n";
                }
                return 0;
            }
        }
        current_chunk = std::min(current_chunk * 2, max_chunk);
    }
}

/*
 * Live pipeline for many distinct challenges.
 *
 * Producer thread: build the next Tor challenge, export its HashX program,
 * C-emit the program-specialized PTX, and ask the CUDA driver to JIT/load the
 * module -- all while the GPU is busy with earlier challenges.  Consumer
 * thread: launch the hash kernel and reducer as soon as a prepared challenge
 * is ready.  Nothing is batched up front; a small bounded queue supplies the
 * GPU continuously.
 */
int cmd_stream(int argc, char **argv)
{
    int count = std::max(1, std::atoi(
        arg_value(argc, argv, "--count", "200").c_str()));
    int prefetch = std::max(1, std::atoi(
        arg_value(argc, argv, "--prefetch", "2").c_str()));
    int device = std::atoi(arg_value(argc, argv, "--device", "0").c_str());
    bool verbose = has_flag(argc, argv, "--verbose");
    bool debug_hashes = has_flag(argc, argv, "--debug-hashes");
    bool use_sass = has_flag(argc, argv, "--sass");

    std::vector<uint8_t> id(32), seed(32), prefix;
    for (int i = 0; i < 32; i++) {
        id[i] = (uint8_t)(1 + i);
        seed[i] = (uint8_t)(32 + i);
    }
    prefix = build_prefix(id, seed);

    equix::Cuda cuda;
    std::string err;
    if (!cuda.init(device, err)) {
        return fail(err);
    }
    equix::CudaModule base;
    if (!cuda.load_equix_kernels(base, err)) {
        return fail(err);
    }
    void *fn_reduce = nullptr;
    if (!cuda.get_function(base, "equix_from_hashes_kernel", fn_reduce, err)) {
        return fail(err);
    }
    if (verbose) {
        std::cerr << "device: " << cuda.info() << "\n";
    }

    size_t blocks = (size_t)cuda.blocks();
    uint64_t d_hashes = 0, d_work = 0, d_results = 0;
    if (!cuda.alloc(d_hashes, INDEX_SPACE * 8, err) ||
        !cuda.alloc(d_work, blocks * HEAP_SIZE, err) ||
        !cuda.alloc(d_results, RESULT_SIZE, err)) {
        return fail(err);
    }

    struct Prepared {
        uint64_t index = 0;
        std::vector<uint8_t> challenge;
        uint64_t keys[4] = {0, 0, 0, 0};
        equix::CudaModule mod;
        void *fn = nullptr;
        bool error = false;
        std::string err;
    };
    std::mutex mu;
    std::condition_variable cv_prod, cv_cons;
    std::deque<Prepared> queue;
    bool producer_done = false;
    std::atomic<bool> abort{false};

    auto producer = [&]() {
        Ref pref;
        std::string perr;
        if (pref.ctx == nullptr) {
            std::lock_guard<std::mutex> lk(mu);
            Prepared p;
            p.error = true;
            p.err = "producer cannot allocate the CPU reference";
            queue.push_back(std::move(p));
            producer_done = true;
            cv_cons.notify_one();
            return;
        }
        if (!cuda.set_thread_context(perr)) {
            std::lock_guard<std::mutex> lk(mu);
            Prepared p;
            p.error = true;
            p.err = perr;
            queue.push_back(std::move(p));
            producer_done = true;
            cv_cons.notify_one();
            return;
        }
        for (int i = 0; i < count && !abort.load(); i++) {
            Prepared item;
            item.index = (uint64_t)i;
            uint8_t nonce[16] = {0};
            for (int b = 0; b < 8; b++) {
                nonce[b] = (uint8_t)((uint64_t)i >> (8 * b));
            }
            item.challenge = build_challenge(prefix, nonce, 1);
            uint64_t prog[512];
            uint32_t pn = 0;
            int erc = pref.export_prog(item.challenge, item.keys, prog, &pn);
            if (erc != 0) {
                item.error = true;
                item.err = "HashX rejected a stream challenge seed";
            } else {
                if (use_sass) {
                    size_t cubin_len = 0;
                    char *cubin = equix_hashx_sass_generate(item.keys, prog,
                                                            &cubin_len);
                    if (cubin == nullptr) {
                        item.error = true;
                        item.err = "direct SASS emitter failed in stream producer";
                    } else {
                        if (!cuda.load_module_data(cubin, cubin_len, item.mod,
                                                   perr)) {
                            item.error = true;
                            item.err = perr;
                        } else if (!cuda.get_function(item.mod,
                                                      "equix_hashx_jit",
                                                      item.fn, perr)) {
                            item.error = true;
                            item.err = perr;
                        }
                        equix_hashx_sass_free(cubin);
                    }
                } else {
                    size_t ptx_len = 0;
                    char *ptx = equix_hashx_ptx_generate(item.keys, prog,
                                                         &ptx_len);
                    if (ptx == nullptr) {
                        item.error = true;
                        item.err = "C PTX emitter failed in stream producer";
                    } else {
                        if (!cuda.load_module_text(std::string(ptx, ptx_len),
                                                   item.mod, perr)) {
                            item.error = true;
                            item.err = perr;
                        } else if (!cuda.get_function(item.mod,
                                                      "equix_hashx_jit",
                                                      item.fn, perr)) {
                            item.error = true;
                            item.err = perr;
                        }
                        equix_hashx_ptx_free(ptx);
                    }
                }
            }
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_prod.wait(lk, [&]() {
                    return abort.load() || queue.size() < (size_t)prefetch;
                });
                if (abort.load()) {
                    if (item.mod.handle != nullptr) {
                        cuda.unload_module(item.mod);
                    }
                    break;
                }
                queue.push_back(std::move(item));
            }
            cv_cons.notify_one();
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            producer_done = true;
        }
        cv_cons.notify_one();
    };

    Ref ref;
    if (ref.ctx == nullptr) {
        return fail("cannot allocate the CPU reference");
    }
    auto started = std::chrono::steady_clock::now();
    std::thread prod(producer);
    uint64_t completed = 0, total_solutions = 0;
    double hash_total_ms = 0.0, reducer_total_ms = 0.0;
    bool consumer_error = false;
    std::string consumer_err;
    while (true) {
        Prepared item;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_cons.wait(lk, [&]() {
                return !queue.empty() || producer_done;
            });
            if (queue.empty() && producer_done) {
                break;
            }
            item = std::move(queue.front());
            queue.pop_front();
        }
        cv_prod.notify_one();
        if (item.error) {
            consumer_error = true;
            consumer_err = item.err;
            abort.store(true);
            cv_prod.notify_all();
            break;
        }
        double hms = 0.0, rms = 0.0;
        if (!launch_hash_kernel(cuda, item.fn, item.keys, d_hashes, &hms, err) ||
            !cuda.zero(d_results, RESULT_SIZE, err)) {
            consumer_error = true;
            consumer_err = err;
            abort.store(true);
            cv_prod.notify_all();
            cuda.unload_module(item.mod);
            break;
        }
        if (debug_hashes) {
            bool bad = false;
            std::string bad_msg;
            std::vector<uint64_t> gpu_hashes(INDEX_SPACE);
            std::vector<uint64_t> cpu_hashes(INDEX_SPACE);
            if (!cuda.dtoh(gpu_hashes.data(), d_hashes,
                           INDEX_SPACE * sizeof(uint64_t), err)) {
                bad = true;
                bad_msg = err;
            } else if (ex_ref_hashx_table(ref.ctx, item.challenge.data(),
                                           item.challenge.size(),
                                           cpu_hashes.data()) != 0) {
                bad = true;
                bad_msg = "CPU HashX table failed";
            } else {
                uint32_t mismatches = 0, first = 0;
                uint32_t zero_gpu = 0;
                uint32_t first_idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (uint32_t in = 0; in < (uint32_t)INDEX_SPACE; in++) {
                    if (gpu_hashes[in] != cpu_hashes[in]) {
                        if (mismatches == 0) {
                            first = in;
                        }
                        if (mismatches < 8) {
                            first_idx[mismatches] = in;
                        }
                        if (gpu_hashes[in] == 0) {
                            zero_gpu++;
                        }
                        mismatches++;
                    }
                }
                if (mismatches != 0) {
                    bad = true;
                    char b[400];
                    std::snprintf(b, sizeof(b),
                                  "stream hash mismatch at challenge index %llu: "
                                  "%u/%u entries differ, zero_gpu=%u, "
                                  "first input %u gpu=%016llx cpu=%016llx, "
                                  "first8=%u,%u,%u,%u,%u,%u,%u,%u",
                                  (unsigned long long)item.index, mismatches,
                                  (unsigned)INDEX_SPACE, zero_gpu, first,
                                  (unsigned long long)gpu_hashes[first],
                                  (unsigned long long)cpu_hashes[first],
                                  first_idx[0], first_idx[1], first_idx[2],
                                  first_idx[3], first_idx[4], first_idx[5],
                                  first_idx[6], first_idx[7]);
                    bad_msg = b;
                }
            }
            if (bad) {
                consumer_error = true;
                consumer_err = bad_msg;
                abort.store(true);
                cv_prod.notify_all();
                cuda.unload_module(item.mod);
                break;
            }
        }
        uint64_t hp = d_hashes, wp = d_work, rp = d_results;
        uint32_t jobs = 1, hash_jobs = 1;
        void *params[] = {&hp, &wp, &rp, &jobs, &hash_jobs};
        if (!cuda.launch(fn_reduce, 1, BLOCK_SIZE, SMEM_TOTAL, params, &rms,
                         err)) {
            consumer_error = true;
            consumer_err = err;
            abort.store(true);
            cv_prod.notify_all();
            cuda.unload_module(item.mod);
            break;
        }
        EquixResult result;
        if (!cuda.dtoh(&result, d_results, RESULT_SIZE, err)) {
            consumer_error = true;
            consumer_err = err;
            abort.store(true);
            cv_prod.notify_all();
            cuda.unload_module(item.mod);
            break;
        }
        uint32_t sc = std::min<uint32_t>(result.count, 8);
        for (uint32_t s = 0; s < sc; s++) {
            int vr = ex_ref_verify(ref.ctx, item.challenge.data(),
                                   item.challenge.size(), result.idx[s]);
            if (vr != 0) {
                consumer_error = true;
                consumer_err =
                    "stream produced an invalid Equi-X solution at challenge index " +
                    std::to_string(item.index) + " (solution " +
                    std::to_string(s) + " of " + std::to_string(sc) +
                    ", equix_verify=" + std::to_string(vr) + ")";
                abort.store(true);
                cv_prod.notify_all();
                break;
            }
        }
        cuda.unload_module(item.mod);
        if (consumer_error) {
            break;
        }
        completed++;
        total_solutions += sc;
        hash_total_ms += hms;
        reducer_total_ms += rms;
    }
    prod.join();
    double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    cuda.free_mem(d_results, err);
    cuda.free_mem(d_work, err);
    cuda.free_mem(d_hashes, err);
    cuda.unload_module(base);
    if (consumer_error) {
        return fail(consumer_err);
    }
    std::cout << "{\n"
              << "  \"challenges\": " << completed << ",\n"
              << "  \"solutions\": " << total_solutions << ",\n"
              << "  \"total_s\": " << elapsed << ",\n"
              << "  \"challenges_per_s\": "
              << (completed ? (double)completed / elapsed : 0.0) << ",\n"
              << "  \"avg_ms_per_challenge\": "
              << (completed ? elapsed * 1000.0 / (double)completed : 0.0)
              << ",\n"
              << "  \"hash_kernel_ms_total\": " << hash_total_ms << ",\n"
              << "  \"reducer_ms_total\": " << reducer_total_ms << ",\n"
              << "  \"prefetch\": " << prefetch << ",\n"
              << "  \"mode\": \"live producer: HashX + C "
              << (use_sass ? "direct SASS/CUBIN" : "PTX + driver JIT")
              << " overlaps GPU solve\"\n"
              << "}\n";
    return 0;
}

int cmd_bench(int argc, char **argv)
{
    std::vector<uint8_t> challenge;
    std::string hex = arg_value(argc, argv, "--challenge");
    if (!hex.empty()) {
        if (!parse_hex(hex, challenge) || challenge.size() != CHALLENGE_LEN) {
            return fail("--challenge must be 100 bytes in hex");
        }
    } else {
        std::vector<uint8_t> id(32), seed(32);
        uint8_t nonce[16] = {0};
        for (int i = 0; i < 32; i++) {
            id[i] = (uint8_t)(i + 1);
            seed[i] = (uint8_t)(32 + i);
        }
        challenge = build_challenge(build_prefix(id, seed), nonce, 1);
    }
    int jobs = std::atoi(arg_value(argc, argv, "--jobs", "1024").c_str());
    int repeats = std::max(1, std::atoi(
        arg_value(argc, argv, "--repeats", "3").c_str()));
    jobs = std::max(1, std::min<int>(jobs, (int)MAX_JOBS));
    int device = std::atoi(arg_value(argc, argv, "--device", "0").c_str());
    bool verbose = has_flag(argc, argv, "--verbose");
    bool use_sass = has_flag(argc, argv, "--sass");

    Ref ref;
    if (ref.ctx == nullptr) {
        return fail("cannot allocate the CPU reference");
    }
    equix::Cuda cuda;
    std::string err;
    if (!cuda.init(device, err)) {
        return fail(err);
    }
    equix::CudaModule base;
    if (!cuda.load_equix_kernels(base, err)) {
        return fail(err);
    }
    void *fn_reduce = nullptr;
    if (!cuda.get_function(base, "equix_from_hashes_kernel", fn_reduce, err)) {
        return fail(err);
    }
    if (verbose) {
        std::cerr << "device: " << cuda.info() << "\n";
    }
    size_t blocks = (size_t)cuda.blocks();
    uint64_t d_hashes = 0, d_work = 0, d_results = 0;
    if (!cuda.alloc(d_hashes, INDEX_SPACE * 8, err) ||
        !cuda.alloc(d_work, blocks * HEAP_SIZE, err) ||
        !cuda.alloc(d_results, (size_t)jobs * RESULT_SIZE, err)) {
        return fail(err);
    }
    equix::CudaModule jit;
    double hash_ms = 0.0;
    std::vector<double> hash_times;
    if (!jit_hashes(cuda, ref, challenge, d_hashes, jit, err, &hash_ms,
                    std::max(5, repeats), &hash_times, use_sass)) {
        return fail(err);
    }
    std::vector<double> times;
    uint32_t first_count = 0;
    for (int r = 0; r < repeats; r++) {
        if (!cuda.zero(d_results, (size_t)jobs * RESULT_SIZE, err)) {
            return fail(err);
        }
        uint64_t hp = d_hashes, wp = d_work, rp = d_results;
        uint32_t nj = (uint32_t)jobs, hj = 1;
        void *params[] = {&hp, &wp, &rp, &nj, &hj};
        double ms = 0.0;
        if (!cuda.launch(fn_reduce,
                         (unsigned)std::min<size_t>(blocks, (size_t)jobs),
                         BLOCK_SIZE, SMEM_TOTAL, params, &ms, err)) {
            return fail(err);
        }
        times.push_back(ms);
    }
    EquixResult first_result;
    if (!cuda.dtoh(&first_result, d_results, RESULT_SIZE, err)) {
        return fail(err);
    }
    first_count = std::min<uint32_t>(first_result.count, 8);
    double best = *std::min_element(times.begin(), times.end());
    double nonces_s = (double)jobs / (best / 1000.0);
    double reducer_equiv_s =
        (double)jobs * (double)INDEX_SPACE / (best / 1000.0);
    double hash_kernel_s = (double)INDEX_SPACE / (hash_ms / 1000.0);
    std::cout << "{\n"
              << "  \"jobs\": " << jobs << ",\n"
              << "  \"hash_kernel_ms\": " << hash_ms << ",\n"
              << "  \"hash_kernel_ms_runs\": [";
    for (size_t i = 0; i < hash_times.size(); i++) {
        std::cout << (i ? ", " : "") << hash_times[i];
    }
    std::cout << "],\n"
              << "  \"kernel_ms\": [";
    for (size_t i = 0; i < times.size(); i++) {
        std::cout << (i ? ", " : "") << times[i];
    }
    std::cout << "],\n"
              << "  \"best_ms\": " << best << ",\n"
              << "  \"nonces_per_s\": " << nonces_s << ",\n"
              << "  \"hash_kernel_hashes_per_s\": " << hash_kernel_s << ",\n"
              << "  \"reducer_equiv_hashes_per_s\": " << reducer_equiv_s << ",\n"
              << "  \"first_solution_count\": " << first_count << ",\n"
              << "  \"first_solution_idx\": [" << first_result.idx[0][0] << ", "
              << first_result.idx[0][1] << ", " << first_result.idx[0][2] << ", "
              << first_result.idx[0][3] << ", " << first_result.idx[0][4] << ", "
              << first_result.idx[0][5] << ", " << first_result.idx[0][6] << ", "
              << first_result.idx[0][7]
              << "]\n}\n";
    cuda.unload_module(jit);
    cuda.free_mem(d_results, err);
    cuda.free_mem(d_work, err);
    cuda.free_mem(d_hashes, err);
    cuda.unload_module(base);
    return 0;
}

void usage(const char *argv0)
{
    std::cerr
        << "Usage:\n"
        << "  " << argv0 << " solve --text STRING | --challenge HEX [--cpu|--interpret|--sass]\n"
        << "  " << argv0 << " verify --challenge HEX --solution HEX\n"
        << "  " << argv0 << " tor --blinded-id HEX --seed HEX --effort N [--json]\n"
        << "  " << argv0 << " stream [--count N] [--prefetch N] [--sass]\n"
        << "  " << argv0 << " bench [--challenge HEX] [--jobs N] [--repeats N] [--sass]\n"
        << "Common options: --device N --verbose\n";
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2) {
        usage(argv[0]);
        return 2;
    }
    std::string cmd = argv[1];
    if (cmd == "solve") return cmd_solve(argc, argv);
    if (cmd == "verify") return cmd_verify(argc, argv);
    if (cmd == "tor") return cmd_tor(argc, argv);
    if (cmd == "stream") return cmd_stream(argc, argv);
    if (cmd == "bench") return cmd_bench(argc, argv);
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        usage(argv[0]);
        return 0;
    }
    std::cerr << "unknown command: " << cmd << "\n";
    usage(argv[0]);
    return 2;
}
