#ifndef EQUIX_PATHS_HPP
#define EQUIX_PATHS_HPP

#include <cstdlib>
#include <filesystem>
#include <string>
#include <unistd.h>

namespace equix {

/* Locate a file in the source tree, whether the binary is run from the repo
 * root or from bin/.  EQUIX_ROOT overrides all guesses. */
inline std::string find_repo_file(const std::string &relative)
{
    namespace fs = std::filesystem;
    if (const char *root = std::getenv("EQUIX_ROOT")) {
        fs::path p = fs::path(root) / relative;
        if (fs::exists(p)) {
            return p.string();
        }
    }
    fs::path cwd = fs::current_path() / relative;
    if (fs::exists(cwd)) {
        return cwd.string();
    }
    char exe_buf[4096];
    ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) {
        exe_buf[n] = '\0';
        fs::path exe_dir = fs::path(exe_buf).parent_path();
        for (const fs::path &base : {exe_dir, exe_dir.parent_path()}) {
            fs::path p = base / relative;
            if (fs::exists(p)) {
                return p.string();
            }
        }
    }
    return std::string();
}

} // namespace equix

#endif
