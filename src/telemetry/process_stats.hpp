#pragma once

#include <cstddef>
#include <cstdio>
#include <limits>
#include <optional>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace drawremake {

namespace process_stats_detail {

[[nodiscard]] inline std::optional<std::size_t> residentBytesFromPageCount(const unsigned long pages,
                                                                           const long page_size_bytes) {
    if (page_size_bytes <= 0) {
        return std::nullopt;
    }
    const auto page_bytes = static_cast<std::size_t>(page_size_bytes);
    if (pages > std::numeric_limits<std::size_t>::max() / page_bytes) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(pages) * page_bytes;
}

}  // namespace process_stats_detail

// Resident set size in bytes, or nullopt where the platform cannot report it (e.g. macOS).
// Used by the perf report to prove the "no unexplained memory growth" promise instead of
// trusting it. Linux-only implementation on purpose: no new dependency, no procps.
[[nodiscard]] inline std::optional<std::size_t> residentSetSizeBytes() {
#if defined(__linux__)
    std::FILE* file = std::fopen("/proc/self/statm", "r");
    if (file == nullptr) {
        return std::nullopt;
    }
    unsigned long pages_total = 0;
    unsigned long pages_resident = 0;
    const int matched = std::fscanf(file, "%lu %lu", &pages_total, &pages_resident);
    std::fclose(file);
    if (matched != 2 || pages_resident == 0) {
        return std::nullopt;
    }
    return process_stats_detail::residentBytesFromPageCount(pages_resident, ::sysconf(_SC_PAGESIZE));
#else
    return std::nullopt;
#endif
}

}  // namespace drawremake
