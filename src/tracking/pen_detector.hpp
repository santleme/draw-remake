#pragma once

#include <array>
#include <cstddef>
#include <optional>

#include "core/frame.hpp"
#include "core/geometry.hpp"
#include "paper/paper_tracker.hpp"

namespace drawremake {

struct PenDetection {
    Point2f tip_image{};
    Point2f tail_image{};
    Point2f axis_image{};
    float confidence = 0.0F;
    float length_px = 0.0F;
    float width_px = 0.0F;
    int area_px = 0;
};

struct PenDetectionSet {
    std::array<PenDetection, 4> candidates{};
    std::size_t count = 0;
};

struct SimplePenDetectorConfig {
    float dark_threshold = 105.0F;
    int min_component_area_px = 35;
    int max_component_area_px = 2800;
    float min_length_px = 28.0F;
    float max_length_px = 145.0F;
    float min_aspect_ratio = 2.0F;
    float max_width_px = 22.0F;
    float min_detection_confidence = 0.42F;
};

class SimplePenDetector {
public:
    SimplePenDetector() = default;
    explicit SimplePenDetector(SimplePenDetectorConfig config) : config_(config) {}

    [[nodiscard]] std::optional<PenDetection> detect(const FramePacket& frame, const PaperState& paper) const;
    [[nodiscard]] PenDetectionSet detectCandidates(const FramePacket& frame, const PaperState& paper) const;

private:
    SimplePenDetectorConfig config_;
};

}  // namespace drawremake
