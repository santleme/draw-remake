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
    // A segmentation failure (e.g. Otsu splitting a featureless frame) produces a contour that
    // coincides with the frame border; a real sheet framed tightly against the edges does not - its
    // contour lies strictly inside, however little room is left over. Distinguish the two by how
    // much of the contour lies in a NARROW band along the border, so the common "sheet fills the
    // picture" framing still yields a homography instead of being rejected for being large.
    //
    // The measure is the summed length sitting in the band along any frame edge, over the contour
    // perimeter. OpenCV clips a contour at the image edge, so a contour that fills the frame can
    // never expose its full outside perimeter - it saturates at 1.0. Measured on 1280x720 with a
    // 5 px band: a sheet flush against three sides (all four corners visible) reaches 0.853, a
    // sheet flush against four sides reaches 1.000, and the clipped frame outline reaches 1.000.
    // The threshold therefore separates "a real sheet, however tightly framed" from "the frame".
    float frame_border_perimeter_fraction = 0.95F;
    // Band width in pixels. Deliberately absolute rather than a fraction of the frame: a wide band
    // swallows real sheets that sit close to the edge.
    float frame_border_margin_px = 5.0F;
    int consecutive_detections_required = 3;
    // While locked, re-run full detection only every Nth frame and when the confident pad is
    // being written on. In between, the sheet edges are followed every frame instead: it is a
    // perimeter-only cost (~0.2 ms at 1080p) and it keeps the published quad from freezing.
    int detection_interval_frames = 5;
    int max_coast_frames = 15;
    float temporal_smoothing_alpha = 0.35F;
    float max_smoothing_jump_px = 30.0F;
};

class PaperTracker {
public:
    PaperTracker() = default;
    explicit PaperTracker(PaperTrackerConfig config) : config_(config) {}

    [[nodiscard]] PaperState update(const FramePacket& frame);

    // Optional hint from the paper-side consumer: lets detection stay on its slow cadence while
    // a stroke is confirmed and drop back to per-frame detection when nothing is being written.
    void notifyPenTipNormalized(const std::optional<Point2f>& tip_normalized) {
        pen_tip_normalized_ = tip_normalized;
    }

private:
    [[nodiscard]] PaperState updateCalibrated(const FramePacket& frame);

    PaperTrackerConfig config_;
    Quad previous_corners_{};
    std::optional<Homography> previous_homography_;
    bool has_previous_corners_ = false;
    int consecutive_detections_ = 0;
    int missed_frames_ = 0;
    int frames_since_detection_ = 0;
    bool has_last_detection_confidence_ = false;
    float last_detection_confidence_ = 0.0F;
    // After a partial fast fit, contour segmentation can mistake an interior shadow boundary for
    // the missing sheet edge. Keep the map withheld until all four physical edges are corroborated.
    bool needs_full_edge_confirmation_ = false;
    // The local search is deliberately bounded. After it expires, retain the last trusted page
    // outline while global detection reacquires a complete, stable contour; an inset shadow must
    // not become a new page just because the local search ran out of room.
    bool needs_full_page_reacquisition_ = false;
    std::optional<Quad> full_edge_confirmation_reference_;
    std::optional<Quad> reacquisition_candidate_;
    int reacquisition_candidate_frames_ = 0;
    // Rotation accumulated by the per-frame edge tracking since the last FULL detection, in
    // radians and signed. Corner identity is anchored on the reference quad from that detection,
    // so once the sheet has turned far enough the nearest-older-position match stops describing
    // the same physical corner. Feeding this back into the hint preserves the identity.
    double tracked_rotation_since_detection_ = 0.0;
    std::optional<Point2f> pen_tip_normalized_;
};

}  // namespace drawremake
