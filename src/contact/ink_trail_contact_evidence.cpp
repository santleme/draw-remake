#include "contact/ink_trail_contact_evidence.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <opencv2/imgproc.hpp>

#include "core/frame_view.hpp"

namespace drawremake {
namespace {

float minimumIntensityNear(const cv::Mat& gray, const Point2f& center, const int radius) {
    const int cx = static_cast<int>(std::lround(center.x));
    const int cy = static_cast<int>(std::lround(center.y));
    const int x0 = std::max(0, cx - radius);
    const int y0 = std::max(0, cy - radius);
    const int x1 = std::min(gray.cols - 1, cx + radius);
    const int y1 = std::min(gray.rows - 1, cy + radius);
    if (x1 < x0 || y1 < y0) {
        return 255.0F;
    }

    int minimum = 255;
    for (int y = y0; y <= y1; ++y) {
        const auto* row = gray.ptr<unsigned char>(y);
        for (int x = x0; x <= x1; ++x) {
            minimum = std::min(minimum, static_cast<int>(row[x]));
        }
    }
    return static_cast<float>(minimum);
}


bool insidePenShaftMask(const Point2f& sample,
                        const Point2f& tip,
                        const std::optional<Point2f>& axis,
                        const float mask_radius,
                        const float mask_length) {
    if (!axis.has_value()) {
        return false;
    }
    const float axis_length = std::hypot(axis->x, axis->y);
    if (axis_length < 1.0e-4F) {
        return false;
    }
    const float ux = axis->x / axis_length;
    const float uy = axis->y / axis_length;
    const float dx = sample.x - tip.x;
    const float dy = sample.y - tip.y;
    const float along = dx * ux + dy * uy;
    if (along < 0.0F || along > mask_length) {
        return false;
    }
    const float perpendicular = std::abs(dx * uy - dy * ux);
    return perpendicular <= mask_radius;
}

}  // namespace

void InkTrailContactEvidenceExtractor::reset() {
    previous_tip_image_.reset();
    last_direction_ = {1.0F, 0.0F};
    has_direction_ = false;
    for (auto& entry : gray_history_) {
        entry.valid = false;
        entry.pixels.clear();
        entry.pixels.shrink_to_fit();
    }
    gray_history_.clear();
    history_next_ = 0;
    history_count_ = 0;
}

void InkTrailContactEvidenceExtractor::clearReferences() {
    history_next_ = 0;
    history_count_ = 0;
    for (auto& entry : gray_history_) {
        entry.valid = false;
    }
}

const InkTrailContactEvidenceExtractor::GrayHistoryEntry* InkTrailContactEvidenceExtractor::oldestReference(
    int width, int height) const {
    if (history_count_ == 0 || gray_history_.empty()) {
        return nullptr;
    }
    // Oldest entry is the one that will be overwritten next.
    const std::size_t oldest = history_count_ < history_capacity_ ? 0 : history_next_;
    const GrayHistoryEntry& entry = gray_history_[oldest];
    if (!entry.valid || entry.width != width || entry.height != height) {
        return nullptr;
    }
    return &entry;
}

void InkTrailContactEvidenceExtractor::pushReference(const unsigned char* data,
                                                     std::size_t row_bytes,
                                                     int width,
                                                     int height) {
    if (data == nullptr || width <= 0 || height <= 0) {
        return;
    }
    const auto capacity = static_cast<std::size_t>(std::max(2, config_.reference_history_frames));
    const bool geometry_changed = gray_history_.empty() || gray_history_.front().width != width ||
                                  gray_history_.front().height != height;
    if (geometry_changed || capacity != history_capacity_ || gray_history_.size() != capacity) {
        gray_history_.assign(capacity, GrayHistoryEntry{});
        history_capacity_ = capacity;
        history_next_ = 0;
        history_count_ = 0;
        for (auto& entry : gray_history_) {
            entry.width = width;
            entry.height = height;
            entry.pixels.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
        }
    }

    GrayHistoryEntry& slot = gray_history_[history_next_];
    const auto row_bytes_to_copy = std::min(row_bytes, static_cast<std::size_t>(width));
    for (int row = 0; row < height; ++row) {
        std::memcpy(slot.pixels.data() + static_cast<std::size_t>(row) * static_cast<std::size_t>(width),
                    data + static_cast<std::size_t>(row) * row_bytes, row_bytes_to_copy);
    }
    slot.width = width;
    slot.height = height;
    slot.valid = true;
    history_next_ = (history_next_ + 1) % history_capacity_;
    history_count_ = std::min(history_count_ + 1, history_capacity_);
}

ContactFeatures InkTrailContactEvidenceExtractor::extract(const FramePacket& frame, const PenObservation& pen) {
    ContactFeatures features;
    features.sequence = frame.sequence;
    features.timestamp_ns = frame.timestamp_ns;
    const auto measurement_tip = pen.tip_image_raw.has_value() ? pen.tip_image_raw : pen.tip_image;
    features.pen_visible = pen.tip_visible && measurement_tip.has_value();
    if (!features.pen_visible || !frame.isValid()) {
        previous_tip_image_.reset();
        has_direction_ = false;
        novelty_memory_ = 0.0F;
        // The measurement path cannot reach a score without a pen direction, so nothing above
        // depends on the ring here; dropping it keeps pre-gap frames from being compared against
        // post-gap ones.
        clearReferences();
        return features;
    }

    const Point2f tip = *measurement_tip;
    if (previous_tip_image_.has_value()) {
        const float dx = tip.x - previous_tip_image_->x;
        const float dy = tip.y - previous_tip_image_->y;
        const float length = std::hypot(dx, dy);
        if (length >= config_.min_direction_length_px) {
            last_direction_ = {dx / length, dy / length};
            has_direction_ = true;
        }
    }
    previous_tip_image_ = tip;

    if (!has_direction_) {
        features.touch_score = 0.0F;
        features.evidence_confidence = 0.0F;
        return features;
    }

    const cv::Mat gray = grayView(frame);
    int dark_samples = 0;
    int valid_samples = 0;
    int samples_with_reference = 0;
    float darkness_sum = 0.0F;
    float maximum_novelty = 0.0F;
    for (int index = 0; index < std::max(1, config_.sample_count); ++index) {
        const float distance = config_.first_trailing_distance_px +
                               static_cast<float>(index) * config_.trailing_spacing_px;
        const Point2f sample{tip.x - last_direction_.x * distance, tip.y - last_direction_.y * distance};
        if (sample.x < 0.0F || sample.y < 0.0F || sample.x >= static_cast<float>(gray.cols) ||
            sample.y >= static_cast<float>(gray.rows) ||
            insidePenShaftMask(sample, tip, pen.axis_image, config_.pen_mask_radius_px, config_.pen_mask_length_px)) {
            continue;
        }
        ++valid_samples;
        const float minimum = minimumIntensityNear(gray, sample, std::max(0, config_.sample_radius_px));
        const auto* reference = oldestReference(gray.cols, gray.rows);
        if (reference == nullptr) {
            // "No reference" means there is no evidence of new ink yet - not that the paper used to
            // be white. Seeding the baseline with 255 made every probe read a drop of 255 - paper,
            // so on dim paper (~130) plain, untouched paper scored 0.84-0.93 as new ink on the
            // frames right after the ring was cleared. Skipping samples with no baseline keeps
            // "nothing to compare against" out of the score entirely.
            continue;
        }
        const cv::Mat reference_view(reference->height, reference->width, CV_8UC1,
                                     const_cast<unsigned char*>(reference->pixels.data()));
        const float reference_minimum =
            minimumIntensityNear(reference_view, sample, std::max(0, config_.sample_radius_px));
        ++samples_with_reference;
        const float intensity_drop = reference_minimum - minimum;
        const float novelty = std::clamp((intensity_drop - 60.0F) / 120.0F, 0.0F, 1.0F);
        if (minimum <= config_.dark_threshold && novelty > 0.0F) {
            ++dark_samples;
        }
        darkness_sum += novelty;
        maximum_novelty = std::max(maximum_novelty, novelty);
    }

    if (valid_samples == 0) {
        // Keep the original semantics: a frame where nothing could be sampled does not become a
        // reference frame, so the ring ages exactly like the old deque did.
        features.touch_score = 0.0F;
        features.evidence_confidence = 0.0F;
        return features;
    }
    if (samples_with_reference == 0) {
        // Not one probe had a baseline to compare against (typically the first frames after the
        // ring is cleared). No comparison happened, so nothing was observed - report no evidence
        // rather than a confident "new ink" made of a placeholder value. The frame still becomes a
        // reference below, which is how the ring refills.
        features.touch_score = 0.0F;
        features.new_ink_score = 0.0F;
        features.new_ink_confidence = 0.0F;
        features.evidence_confidence = 0.0F;
        novelty_memory_ = 0.0F;
        pushReference(gray.ptr<unsigned char>(0), gray.step, gray.cols, gray.rows);
        return features;
    }

    pushReference(gray.ptr<unsigned char>(0), gray.step, gray.cols, gray.rows);

    const float dark_ratio = static_cast<float>(dark_samples) / static_cast<float>(samples_with_reference);
    const float mean_darkness = darkness_sum / static_cast<float>(samples_with_reference);
    const float instantaneous_novelty = std::clamp(0.65F * dark_ratio + 0.35F * maximum_novelty, 0.0F, 1.0F);
    novelty_memory_ = std::max(instantaneous_novelty, novelty_memory_ * 0.94F);
    (void)mean_darkness;
    features.touch_score = 0.0F;
    features.new_ink_score = novelty_memory_;
    features.new_ink_confidence = std::clamp(0.25F + 0.55F * static_cast<float>(samples_with_reference) /
                                                        static_cast<float>(std::max(1, config_.sample_count)),
                                              0.0F, 0.8F);
    features.evidence_confidence = features.new_ink_confidence;
    return features;
}

}  // namespace drawremake
