#pragma once

#include <cmath>
#include <optional>
#include <ostream>

namespace drawremake {

// JSON has no representation for NaN or infinity. Streaming a non-finite double straight into a
// JSONL line produces `nan`/`inf`, which every strict parser rejects, so one bad homography would
// corrupt the whole evaluation file. Non-finite numbers become `null` (valid JSON, and the field
// is optional in our schema anyway).
[[nodiscard]] inline std::optional<double> finiteOrNull(double value) {
    if (!std::isfinite(value)) {
        return std::nullopt;
    }
    return value;
}

inline void writeFiniteOrNull(std::ostream& output, double value) {
    const auto finite = finiteOrNull(value);
    if (!finite.has_value()) {
        output << "null";
        return;
    }
    output << *finite;
}

}  // namespace drawremake
