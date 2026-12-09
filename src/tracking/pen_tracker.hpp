#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "core/frame.hpp"
#include "core/geometry.hpp"
#include "paper/paper_tracker.hpp"
#include "tracking/one_euro_filter.hpp"
#include "tracking/pen_detector.hpp"

namespace drawremake {

enum class PenTrackingState {
    Lost,
    Acquiring,
    Tracking,
    Coasting,
    Occluded,
};

std::string_view toString(PenTrackingState status);

struct PenObservation {
    PenTrackingState status = PenTrackingState::Lost;
    std::uint64_t sequence = 0;
    TimestampNs timestamp_ns = 0;
    std::optional<Point2f> tip_image;
    std::optional<Point2f> tip_image_raw;
    std::optional<Point2f> tip_normalized;
    std::optional<Point2f> axis_image;
    bool tip_visible = false;
    float confidence = 0.0F;
    float template_match_score = 0.0F;
    float axis_confidence = 0.0F;
    std::optional<float> contact_probability;
};

struct PenTrackerConfig {
    std::optional<Point2f> assisted_tip_normalized;
    bool automatic_acquisition = true;
    int template_radius = 18;
    int search_radius = 32;
    int acquisition_search_radius = 80;
    float min_match_score = 0.45F;
    float velocity_smoothing = 0.35F;
    int max_coast_frames = 8;
    int reacquire_after_coast_frames = 2;
    int reacquisition_scan_interval_frames = 3;
    float max_reacquisition_jump_px = 160.0F;
    float min_template_stddev = 4.0F;
    bool smoothing_enabled = true;
    float one_euro_min_cutoff_hz = 1.0F;
    float one_euro_beta = 0.007F;
    float one_euro_derivative_cutoff_hz = 1.0F;
    int axis_radius_px = 20;
    float axis_smoothing = 0.35F;
    // Used only until the first timestamp delta is observed (a 30 FPS webcam is the target,
    // not the 60 Hz reference rig). Real timing comes from FramePacket::timestamp_ns.
    float nominal_fps = 30.0F;
};

// Anything that turns frames into honest tip observations.
class PenObserver {
public:
    virtual ~PenObserver() = default;
    [[nodiscard]] virtual PenObservation update(const FramePacket& frame, const PaperState& paper) = 0;
};

class PenTracker : public PenObserver {
public:
    PenTracker() : PenTracker(PenTrackerConfig{}) {}
    explicit PenTracker(PenTrackerConfig config)
        : config_(config),
          output_filter_(config.one_euro_min_cutoff_hz, config.one_euro_beta, config.one_euro_derivative_cutoff_hz),
          last_dt_seconds_(1.0 / static_cast<double>(config.nominal_fps > 1.0F ? config.nominal_fps : 30.0F)) {}

    [[nodiscard]] PenObservation update(const FramePacket& frame, const PaperState& paper) override;

private:
    PenTrackerConfig config_;
    bool initialized_ = false;
    std::vector<unsigned char> template_pixels_;
    int template_width_ = 0;
    int template_height_ = 0;
    Point2f last_tip_image_{};
    Point2f velocity_px_per_second_{};
    TimestampNs last_timestamp_ns_ = 0;
    int coast_frames_ = 0;
    int acquisition_settling_frames_ = 0;
    bool requires_identity_check_ = false;
    OneEuroPointFilter output_filter_;
    SimplePenDetector detector_;
    std::optional<Point2f> axis_image_;
    float axis_confidence_ = 0.0F;
    double last_dt_seconds_ = 1.0 / 30.0;
};

}  // namespace drawremake
