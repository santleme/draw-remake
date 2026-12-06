#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "contact/contact_classifier.hpp"
#include "core/frame.hpp"
#include "core/geometry.hpp"
#include "tracking/pen_tracker.hpp"

namespace drawremake {

struct InkTrailEvidenceConfig {
    int sample_count = 4;
    float first_trailing_distance_px = 24.0F;
    float trailing_spacing_px = 4.0F;
    int sample_radius_px = 2;
    float dark_threshold = 145.0F;
    float min_direction_length_px = 1.0F;
    int reference_history_frames = 6;
    float pen_mask_radius_px = 9.0F;
    float pen_mask_length_px = 72.0F;
};

class InkTrailContactEvidenceExtractor final : public ContactEvidenceExtractor {
public:
    InkTrailContactEvidenceExtractor() = default;
    explicit InkTrailContactEvidenceExtractor(InkTrailEvidenceConfig config) : config_(config) {}

    [[nodiscard]] ContactFeatures extract(const FramePacket& frame, const PenObservation& pen) override;
    void reset();

private:
    // Fixed-size ring of reference frames. Buffers are allocated once per geometry change, never
    // per frame: at 1080p the old per-frame vector meant a fresh 2 MB allocation plus a full-frame
    // copy on every call, inside a stage budgeted at 1.0 ms.
    struct GrayHistoryEntry {
        std::vector<unsigned char> pixels;
        int width = 0;
        int height = 0;
        bool valid = false;
    };

    [[nodiscard]] const GrayHistoryEntry* oldestReference(int width, int height) const;
    void pushReference(const unsigned char* data, std::size_t row_bytes, int width, int height);
    // Drops every stored reference, used when the pen is not visible for a whole frame. The ink
    // score cannot be produced while the pen is lost anyway (no tip means no direction, and the
    // measurement needs one), so this is housekeeping rather than a score fix: it stops the ring
    // from carrying references recorded before a gap into a comparison after it, where they would
    // describe a stroke that is no longer being observed.
    void clearReferences();

    InkTrailEvidenceConfig config_;
    std::optional<Point2f> previous_tip_image_;
    Point2f last_direction_{1.0F, 0.0F};
    bool has_direction_ = false;
    std::vector<GrayHistoryEntry> gray_history_;
    std::size_t history_capacity_ = 6;
    std::size_t history_next_ = 0;
    std::size_t history_count_ = 0;
    float novelty_memory_ = 0.0F;
};

}  // namespace drawremake
