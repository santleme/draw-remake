#pragma once

#include <array>
#include <optional>

#include "core/frame.hpp"
#include "core/geometry.hpp"

namespace drawremake {

struct EdgeQuadTrackerConfig {
    // How far along the side normal the edge may have moved since the previous frame. The
    // displacement is NOT uniform along a side: rotating the sheet by theta about its centre
    // shifts the middle of an edge by roughly r*sin(theta) but its ends by about half the side
    // length times sin(theta). For a 440 px side turned 10 degrees that is ~38 px at the ends,
    // so a small radius truncates the samples nearest the corners. Those samples then lock onto
    // the side's own perpendicular edge and poison the fit. Sized for ~10-12 deg of per-frame
    // rotation; larger jumps are handed to full detection by max_corner_step_px.
    int search_radius_px = 48;
    float min_edge_contrast = 35.0F;
    float inlier_distance_px = 2.5F;
    // Fraction of a side's samples that must agree before its fitted line is trusted, so a side
    // with almost no consistent evidence is dropped and the corner is rebuilt from the other
    // three. Half a side's worth of agreeing samples is the bar: an occluded side normally keeps
    // a clear majority of honest samples, and the line itself is fitted only to its consensus
    // set, so partial occlusion is handled inside the fit rather than by raising this.
    float min_side_support = 0.5F;
    float max_corner_step_px = 64.0F;
    int iterations = 2;
};

struct EdgeQuadFit {
    Quad corners{};
    float support = 0.0F;  // mean fraction of edge samples that agree, [0, 1]
    // How many of the four sides were actually corroborated by image evidence. A fit with fewer
    // than four keeps the previous line for the rest, which is fine for refining the other sides
    // but is NOT a full measurement of the quad: the caller can then decide to widen the search
    // instead of publishing a partially measured geometry.
    int corroborated_sides = 0;
};

// Refines a calibrated sheet quad (clockwise from top-left) against the bright-to-dark
// transition along each side. At most one side may be unsupported (occluded); it keeps
// its previous line. Returns nullopt instead of guessing when evidence is insufficient.
[[nodiscard]] std::optional<EdgeQuadFit> trackQuadEdges(const FramePacket& frame,
                                                        const Quad& previous,
                                                        const EdgeQuadTrackerConfig& config = {});

}  // namespace drawremake
