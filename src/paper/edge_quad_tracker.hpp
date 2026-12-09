#pragma once

#include <array>
#include <optional>

#include "core/frame.hpp"
#include "core/geometry.hpp"

namespace drawremake {

struct EdgeQuadTrackerConfig {
    int search_radius_px = 24;
    float min_edge_contrast = 35.0F;
    float inlier_distance_px = 2.5F;
    float min_side_support = 0.2F;
    float max_corner_step_px = 40.0F;
    int iterations = 2;
};

struct EdgeQuadFit {
    Quad corners{};
    float support = 0.0F;  // mean fraction of edge samples that agree, [0, 1]
    std::array<bool, 4> supported_sides{};
};

// Refines a calibrated sheet quad (clockwise from top-left) against the bright-to-dark
// transition along each side. Three supported sides may refine the internal search seed, but
// callers must not publish a quad unless supported_sides is true for all four sides.
[[nodiscard]] std::optional<EdgeQuadFit> trackQuadEdges(const FramePacket& frame,
                                                        const Quad& previous,
                                                        const EdgeQuadTrackerConfig& config = {});

}  // namespace drawremake
