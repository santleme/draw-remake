#pragma once

#include <cstddef>
#include <cstdio>
#include <optional>

namespace drawremake {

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
    constexpr std::size_t kPageBytes = 4096;
    return static_cast<std::size_t>(pages_resident) * kPageBytes;
#else
    return std::nullopt;
#endif
}

}  // namespace drawremake
