#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#include "core/geometry.hpp"

namespace drawremake {

// Twice the signed area of the quadrilateral in image coordinates (x right, y down).
// Positive means the vertex order runs clockwise on screen, like TL -> TR -> BR -> BL.
[[nodiscard]] inline double quadSignedArea(const Quad& quad) {
    double twice_area = 0.0;
    for (std::size_t i = 0; i < quad.size(); ++i) {
        const Point2f& a = quad[i];
        const Point2f& b = quad[(i + 1) % quad.size()];
        twice_area += static_cast<double>(a.x) * static_cast<double>(b.y) -
                      static_cast<double>(b.x) * static_cast<double>(a.y);
    }
    return 0.5 * twice_area;
}

// Orders four paper corners clockwise on screen, starting from the corner that keeps the
// identity of `identity_hint` (usually the previous frame's corners). Without a hint the
// start is the top-left-most corner; a sheet rotated ~45 degrees makes that anchor genuinely
// ambiguous, so callers that need an absolute orientation must pass a hint or calibrate.
[[nodiscard]] inline Quad orderQuadCorners(const Quad& input, const Quad* identity_hint = nullptr) {
    double centre_x = 0.0;
    double centre_y = 0.0;
    for (const auto& point : input) {
        centre_x += static_cast<double>(point.x) / static_cast<double>(input.size());
        centre_y += static_cast<double>(point.y) / static_cast<double>(input.size());
    }

    Quad ordered = input;
    std::sort(ordered.begin(), ordered.end(), [centre_x, centre_y](const Point2f& a, const Point2f& b) {
        const double angle_a = std::atan2(static_cast<double>(a.y) - centre_y, static_cast<double>(a.x) - centre_x);
        const double angle_b = std::atan2(static_cast<double>(b.y) - centre_y, static_cast<double>(b.x) - centre_x);
        return angle_a < angle_b;
    });

    // Angle-ascending order runs clockwise on screen because y grows downwards. Enforce it
    // anyway: a mirrored or flipped detection must never produce a mirrored homography.
    if (quadSignedArea(ordered) < 0.0) {
        std::reverse(ordered.begin() + 1, ordered.end());
    }

    std::size_t start = 0;
    if (identity_hint != nullptr) {
        double best_cost = std::numeric_limits<double>::infinity();
        for (std::size_t offset = 0; offset < ordered.size(); ++offset) {
            double cost = 0.0;
            for (std::size_t corner = 0; corner < ordered.size(); ++corner) {
                const auto& candidate = ordered[(offset + corner) % ordered.size()];
                const auto& hint = (*identity_hint)[corner];
                const double dx = static_cast<double>(candidate.x) - static_cast<double>(hint.x);
                const double dy = static_cast<double>(candidate.y) - static_cast<double>(hint.y);
                cost += dx * dx + dy * dy;
            }
            if (cost < best_cost) {
                best_cost = cost;
                start = offset;
            }
        }
    } else {
        double best_sum = std::numeric_limits<double>::infinity();
        for (std::size_t index = 0; index < ordered.size(); ++index) {
            const double sum = static_cast<double>(ordered[index].x) + static_cast<double>(ordered[index].y);
            if (sum < best_sum) {
                best_sum = sum;
                start = index;
            }
        }
    }

    Quad result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = ordered[(start + i) % ordered.size()];
    }
    return result;
}

}  // namespace drawremake
