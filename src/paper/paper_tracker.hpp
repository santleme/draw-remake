#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

#include "core/frame.hpp"
#include "core/geometry.hpp"
#include "core/homography.hpp"
#include "paper/edge_quad_tracker.hpp"

namespace drawremake {

enum class PaperStatus {
    Lost,
    Detecting,
    Locked,
    Degraded,
};

std::string_view toString(PaperStatus status);

struct PaperState {
    PaperStatus status = PaperStatus::Lost;
    std::uint64_t sequence = 0;
    TimestampNs timestamp_ns = 0;
    Quad corners_image{};
    std::optional<Homography> image_to_normalized;
    float confidence = 0.0F;
};

struct PaperTrackerConfig {
    std::optional<Quad> fixed_corners_normalized;
    // Manual calibration that is then followed edge by edge; overrides automatic detection.
    std::optional<Quad> calibrated_corners_normalized;
    EdgeQuadTrackerConfig edge_tracking;
    int detection_width = 480;
    float min_area_fraction = 0.08F;
    int consecutive_detections_required = 3;
    int max_coast_frames = 15;
};

class PaperTracker {
public:
    PaperTracker() = default;
    explicit PaperTracker(PaperTrackerConfig config) : config_(config) {}

    [[nodiscard]] PaperState update(const FramePacket& frame);

private:
    [[nodiscard]] PaperState updateCalibrated(const FramePacket& frame);

    PaperTrackerConfig config_;
    Quad previous_corners_{};
    Quad last_locked_corners_{};
    std::optional<Homography> previous_homography_;
    bool has_previous_corners_ = false;
    bool has_last_locked_corners_ = false;
    int consecutive_detections_ = 0;
    int missed_frames_ = 0;
};

}  // namespace drawremake
