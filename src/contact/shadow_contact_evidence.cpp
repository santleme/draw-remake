#include "contact/shadow_contact_evidence.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

#include "core/frame_view.hpp"

namespace drawremake {
namespace {

float shadowBandResponseNear(const cv::Mat& gray, const Point2f& center, const int radius, const float dark_floor,
                             const float light_ceiling) {
    const int cx = static_cast<int>(std::lround(center.x));
    const int cy = static_cast<int>(std::lround(center.y));
    const int x0 = std::max(0, cx - radius);
    const int y0 = std::max(0, cy - radius);
    const int x1 = std::min(gray.cols - 1, cx + radius);
    const int y1 = std::min(gray.rows - 1, cy + radius);
    if (x1 < x0 || y1 < y0) {
        return 0.0F;
    }
    int shadow_pixels = 0;
    int count = 0;
    for (int y = y0; y <= y1; ++y) {
        const auto* row = gray.ptr<unsigned char>(y);
        for (int x = x0; x <= x1; ++x) {
            const float intensity = static_cast<float>(row[x]);
            if (intensity >= dark_floor && intensity <= light_ceiling) {
                ++shadow_pixels;
            }
            ++count;
        }
    }
    return count == 0 ? 0.0F : static_cast<float>(shadow_pixels) / static_cast<float>(count);
}

}  // namespace

ContactFeatures ShadowContactEvidenceExtractor::extract(const FramePacket& frame, const PenObservation& pen) {
    ContactFeatures features;
    features.sequence = frame.sequence;
    features.timestamp_ns = frame.timestamp_ns;
    const auto measurement_tip = pen.tip_image_raw.has_value() ? pen.tip_image_raw : pen.tip_image;
    features.pen_visible = pen.tip_visible && measurement_tip.has_value();
    if (!features.pen_visible || !frame.isValid()) {
        return features;
    }

    const float direction_length = std::hypot(config_.shadow_direction_image.x, config_.shadow_direction_image.y);
    if (direction_length < 1.0e-3F) {
        return features;
    }
    const Point2f direction{config_.shadow_direction_image.x / direction_length,
                            config_.shadow_direction_image.y / direction_length};
    const cv::Mat gray = grayView(frame);
    float response_sum = 0.0F;
    int valid_samples = 0;
    float previous_response = 0.0F;
    float onset_distance = -1.0F;

    for (float distance = 0.0F; distance <= config_.max_separation_px; distance += config_.scan_step_px) {
        const Point2f sample{measurement_tip->x + direction.x * distance, measurement_tip->y + direction.y * distance};
        if (sample.x < 0.0F || sample.y < 0.0F || sample.x >= static_cast<float>(gray.cols) ||
            sample.y >= static_cast<float>(gray.rows)) {
            continue;
        }
        ++valid_samples;
        const float response = shadowBandResponseNear(gray, sample, std::max(0, config_.sample_radius_px),
                                                       config_.shadow_dark_floor, config_.shadow_light_ceiling);
        response_sum += response;
        if (onset_distance < 0.0F && response >= 0.20F && previous_response >= 0.20F) {
            onset_distance = distance - config_.scan_step_px;
        }
        previous_response = response;
    }

    if (valid_samples == 0 || onset_distance < 0.0F) {
        return features;
    }
    const float centerline_separation = onset_distance + 0.5F * config_.expected_shadow_width_px;
    features.shadow_score = std::clamp(1.0F - centerline_separation / config_.max_separation_px, 0.0F, 1.0F);
    features.shadow_confidence = std::clamp(response_sum / 3.0F, 0.0F, 0.75F);
    features.evidence_confidence = features.shadow_confidence;
    return features;
}

}  // namespace drawremake
