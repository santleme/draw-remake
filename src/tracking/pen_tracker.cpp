#include "tracking/pen_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <opencv2/imgproc.hpp>

namespace drawremake {
namespace {

cv::Mat frameView(const FramePacket& frame) {
    const int type = frame.format == PixelFormat::Gray8 ? CV_8UC1 : CV_8UC3;
    return {frame.height, frame.width, type, const_cast<std::byte*>(frame.data()),
            static_cast<std::size_t>(frame.stride_bytes)};
}

cv::Mat grayImage(const FramePacket& frame) {
    const cv::Mat view = frameView(frame);
    cv::Mat gray;
    if (frame.format == PixelFormat::Gray8) {
        gray = view;
    } else if (frame.format == PixelFormat::Bgr8) {
        cv::cvtColor(view, gray, cv::COLOR_BGR2GRAY);
    } else {
        cv::cvtColor(view, gray, cv::COLOR_RGB2GRAY);
    }
    return gray;
}

bool extractTemplate(const cv::Mat& gray,
                     const Point2f& center,
                     const int radius,
                     const float min_stddev,
                     std::vector<unsigned char>& pixels,
                     int& width,
                     int& height) {
    if (radius < 3) {
        return false;
    }
    cv::Mat patch;
    cv::getRectSubPix(gray, cv::Size(radius * 2 + 1, radius * 2 + 1), cv::Point2f(center.x, center.y), patch);
    if (patch.empty() || patch.type() != CV_8UC1) {
        return false;
    }

    cv::Scalar mean;
    cv::Scalar stddev;
    cv::meanStdDev(patch, mean, stddev);
    if (stddev[0] < static_cast<double>(min_stddev)) {
        return false;
    }

    width = patch.cols;
    height = patch.rows;
    pixels.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
    for (int y = 0; y < height; ++y) {
        std::memcpy(pixels.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(width),
                    patch.ptr<unsigned char>(y), static_cast<std::size_t>(width));
    }
    return true;
}

float rotationCompensatedTemplateScore(const std::vector<unsigned char>& reference_pixels,
                                      const int width,
                                      const int height,
                                      const std::vector<unsigned char>& candidate_pixels) {
    const std::size_t expected_size = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (width <= 0 || height <= 0 || reference_pixels.size() != expected_size ||
        candidate_pixels.size() != expected_size) {
        return 0.0F;
    }
    cv::Mat reference(height, width, CV_8UC1, const_cast<unsigned char*>(reference_pixels.data()));
    cv::Mat candidate(height, width, CV_8UC1, const_cast<unsigned char*>(candidate_pixels.data()));
    float best_score = 0.0F;
    cv::Mat rotated = reference;
    for (int rotation = 0; rotation < 4; ++rotation) {
        cv::Mat matches;
        cv::matchTemplate(candidate, rotated, matches, cv::TM_CCOEFF_NORMED);
        const float score = matches.at<float>(0, 0);
        if (std::isfinite(score)) {
            best_score = std::max(best_score, std::clamp(score, 0.0F, 1.0F));
        }
        cv::Mat next;
        cv::rotate(rotated, next, cv::ROTATE_90_CLOCKWISE);
        rotated = std::move(next);
    }
    return best_score;
}

float parabolicOffset(const float left, const float center, const float right) {
    const float denominator = left - 2.0F * center + right;
    if (std::abs(denominator) < 1.0e-6F) {
        return 0.0F;
    }
    return std::clamp(0.5F * (left - right) / denominator, -1.0F, 1.0F);
}

struct MatchResult {
    bool valid = false;
    Point2f center{};
    float score = 0.0F;
};

MatchResult matchTemplateInRoi(const cv::Mat& gray,
                               const std::vector<unsigned char>& template_pixels,
                               const int template_width,
                               const int template_height,
                               const Point2f& predicted_center,
                               const int search_radius) {
    MatchResult result;
    if (template_width <= 0 || template_height <= 0 || gray.cols < template_width || gray.rows < template_height) {
        return result;
    }

    const int template_radius_x = template_width / 2;
    const int template_radius_y = template_height / 2;
    const int margin_x = search_radius + template_radius_x;
    const int margin_y = search_radius + template_radius_y;
    const cv::Rect desired(static_cast<int>(std::lround(predicted_center.x)) - margin_x,
                           static_cast<int>(std::lround(predicted_center.y)) - margin_y,
                           margin_x * 2 + 1,
                           margin_y * 2 + 1);
    const cv::Rect image_bounds(0, 0, gray.cols, gray.rows);
    const cv::Rect roi_rect = desired & image_bounds;
    if (roi_rect.width < template_width + 2 || roi_rect.height < template_height + 2) {
        return result;
    }

    const cv::Mat roi = gray(roi_rect);
    cv::Mat template_image(template_height, template_width, CV_8UC1,
                           const_cast<unsigned char*>(template_pixels.data()));
    cv::Mat matches;
    cv::matchTemplate(roi, template_image, matches, cv::TM_CCOEFF_NORMED);

    double minimum = 0.0;
    double maximum = 0.0;
    cv::Point minimum_location;
    cv::Point maximum_location;
    cv::minMaxLoc(matches, &minimum, &maximum, &minimum_location, &maximum_location);
    if (!std::isfinite(maximum)) {
        return result;
    }

    float subpixel_x = 0.0F;
    float subpixel_y = 0.0F;
    if (maximum_location.x > 0 && maximum_location.x + 1 < matches.cols) {
        subpixel_x = parabolicOffset(matches.at<float>(maximum_location.y, maximum_location.x - 1),
                                     matches.at<float>(maximum_location.y, maximum_location.x),
                                     matches.at<float>(maximum_location.y, maximum_location.x + 1));
    }
    if (maximum_location.y > 0 && maximum_location.y + 1 < matches.rows) {
        subpixel_y = parabolicOffset(matches.at<float>(maximum_location.y - 1, maximum_location.x),
                                     matches.at<float>(maximum_location.y, maximum_location.x),
                                     matches.at<float>(maximum_location.y + 1, maximum_location.x));
    }

    result.valid = true;
    result.score = static_cast<float>(std::clamp(maximum, 0.0, 1.0));
    result.center = {static_cast<float>(roi_rect.x + maximum_location.x + template_radius_x) + subpixel_x,
                     static_cast<float>(roi_rect.y + maximum_location.y + template_radius_y) + subpixel_y};
    return result;
}


struct AxisMeasurement {
    bool valid = false;
    Point2f axis{};
    float confidence = 0.0F;
};

AxisMeasurement estimatePenAxis(const cv::Mat& gray,
                                const Point2f& center,
                                const int radius,
                                const std::optional<Point2f>& prior_axis) {
    AxisMeasurement result;
    const int cx = static_cast<int>(std::lround(center.x));
    const int cy = static_cast<int>(std::lround(center.y));
    const int x0 = std::max(0, cx - radius);
    const int y0 = std::max(0, cy - radius);
    const int x1 = std::min(gray.cols - 1, cx + radius);
    const int y1 = std::min(gray.rows - 1, cy + radius);
    if (x1 <= x0 || y1 <= y0) {
        return result;
    }

    double weight_sum = 0.0;
    double mean_x = 0.0;
    double mean_y = 0.0;
    for (int y = y0; y <= y1; ++y) {
        const auto* row = gray.ptr<unsigned char>(y);
        for (int x = x0; x <= x1; ++x) {
            const float dx = static_cast<float>(x) - center.x;
            const float dy = static_cast<float>(y) - center.y;
            const float distance = std::hypot(dx, dy);
            if (distance < 3.0F || distance > static_cast<float>(radius)) {
                continue;
            }
            const double weight = std::max(0, 145 - static_cast<int>(row[x]));
            if (weight <= 0.0) {
                continue;
            }
            weight_sum += weight;
            mean_x += weight * dx;
            mean_y += weight * dy;
        }
    }
    if (weight_sum < 30.0) {
        return result;
    }
    mean_x /= weight_sum;
    mean_y /= weight_sum;

    double covariance_xx = 0.0;
    double covariance_xy = 0.0;
    double covariance_yy = 0.0;
    for (int y = y0; y <= y1; ++y) {
        const auto* row = gray.ptr<unsigned char>(y);
        for (int x = x0; x <= x1; ++x) {
            const float dx = static_cast<float>(x) - center.x;
            const float dy = static_cast<float>(y) - center.y;
            const float distance = std::hypot(dx, dy);
            if (distance < 3.0F || distance > static_cast<float>(radius)) {
                continue;
            }
            const double weight = std::max(0, 145 - static_cast<int>(row[x]));
            if (weight <= 0.0) {
                continue;
            }
            const double centered_x = static_cast<double>(dx) - mean_x;
            const double centered_y = static_cast<double>(dy) - mean_y;
            covariance_xx += weight * centered_x * centered_x;
            covariance_xy += weight * centered_x * centered_y;
            covariance_yy += weight * centered_y * centered_y;
        }
    }
    covariance_xx /= weight_sum;
    covariance_xy /= weight_sum;
    covariance_yy /= weight_sum;

    const double trace = covariance_xx + covariance_yy;
    const double determinant_term = std::sqrt(std::max(0.0, (covariance_xx - covariance_yy) *
                                                                    (covariance_xx - covariance_yy) +
                                                                4.0 * covariance_xy * covariance_xy));
    const double largest_eigenvalue = 0.5 * (trace + determinant_term);
    const double smallest_eigenvalue = 0.5 * (trace - determinant_term);
    if (largest_eigenvalue < 4.0 || smallest_eigenvalue < 0.0) {
        return result;
    }

    double axis_x = covariance_xy;
    double axis_y = largest_eigenvalue - covariance_xx;
    double length = std::hypot(axis_x, axis_y);
    if (length < 1.0e-6) {
        axis_x = 1.0;
        axis_y = 0.0;
        length = 1.0;
    }
    axis_x /= length;
    axis_y /= length;

    const double mean_projection = mean_x * axis_x + mean_y * axis_y;
    if (mean_projection < 0.0) {
        axis_x = -axis_x;
        axis_y = -axis_y;
    }
    if (prior_axis.has_value() &&
        static_cast<float>(axis_x) * prior_axis->x + static_cast<float>(axis_y) * prior_axis->y < 0.0F) {
        axis_x = -axis_x;
        axis_y = -axis_y;
    }

    const double anisotropy = largest_eigenvalue / std::max(0.1, smallest_eigenvalue);
    const double mean_length = std::hypot(mean_x, mean_y);
    result.valid = true;
    result.axis = {static_cast<float>(axis_x), static_cast<float>(axis_y)};
    result.confidence = static_cast<float>(std::clamp(0.15 * anisotropy + 0.04 * mean_length, 0.0, 0.9));
    return result;
}

void updateAxisEstimate(const cv::Mat& gray,
                        const Point2f& tip,
                        const PenTrackerConfig& config,
                        std::optional<Point2f>& axis_state,
                        float& axis_confidence) {
    const auto measurement = estimatePenAxis(gray, tip, std::max(8, config.axis_radius_px), axis_state);
    if (!measurement.valid) {
        axis_confidence *= 0.92F;
        return;
    }
    if (axis_state.has_value() && axis_confidence > 0.35F) {
        const float consistency = axis_state->x * measurement.axis.x + axis_state->y * measurement.axis.y;
        if (consistency < 0.90F) {
            axis_confidence *= 0.97F;
            return;
        }
    }
    const float alpha = std::clamp(config.axis_smoothing, 0.0F, 1.0F);
    if (!axis_state.has_value()) {
        axis_state = measurement.axis;
    } else {
        Point2f blended{alpha * measurement.axis.x + (1.0F - alpha) * axis_state->x,
                        alpha * measurement.axis.y + (1.0F - alpha) * axis_state->y};
        const float length = std::hypot(blended.x, blended.y);
        if (length > 1.0e-5F) {
            blended.x /= length;
            blended.y /= length;
            axis_state = blended;
        }
    }
    axis_confidence = std::max(measurement.confidence, axis_confidence * 0.90F);
}


double frameDeltaSeconds(const TimestampNs newer, const TimestampNs older) {
    if (newer <= older) {
        return 0.0;
    }
    return static_cast<double>(newer - older) / 1.0e9;
}

std::optional<Point2f> normalizedFromImage(const PaperState& paper, const Point2f& image_point) {
    if (!paper.image_to_normalized.has_value()) {
        return std::nullopt;
    }
    return paper.image_to_normalized->apply(image_point);
}

}  // namespace

std::string_view toString(PenTrackingState status) {
    switch (status) {
        case PenTrackingState::Lost:
            return "lost";
        case PenTrackingState::Acquiring:
            return "acquiring";
        case PenTrackingState::Tracking:
            return "tracking";
        case PenTrackingState::Coasting:
            return "coasting";
        case PenTrackingState::Occluded:
            return "occluded";
    }
    return "unknown";
}

PenObservation PenTracker::update(const FramePacket& frame, const PaperState& paper) {
    PenObservation observation;
    observation.sequence = frame.sequence;
    observation.timestamp_ns = frame.timestamp_ns;
    if (!frame.isValid()) {
        initialized_ = false;
        return observation;
    }

    const cv::Mat gray = grayImage(frame);
    if (!initialized_) {
        if (!paper.image_to_normalized.has_value()) {
            return observation;
        }

        std::optional<Point2f> initial_tip;
        std::optional<Point2f> initial_normalized;
        bool automatically_acquired = false;
        float acquisition_confidence = 0.65F;
        std::optional<Point2f> detected_axis;
        if (config_.assisted_tip_normalized.has_value()) {
            const auto normalized_to_image = paper.image_to_normalized->inverted();
            if (!normalized_to_image.has_value()) {
                return observation;
            }
            initial_tip = normalized_to_image->apply(*config_.assisted_tip_normalized);
            initial_normalized = config_.assisted_tip_normalized;
        } else if (config_.automatic_acquisition) {
            const auto detection = detector_.detect(frame, paper);
            if (!detection.has_value()) {
                observation.status = PenTrackingState::Lost;
                return observation;
            }
            initial_tip = detection->tip_image;
            initial_normalized = normalizedFromImage(paper, detection->tip_image);
            detected_axis = detection->axis_image;
            automatically_acquired = true;
            acquisition_confidence = detection->confidence;
        } else {
            return observation;
        }

        if (!initial_tip.has_value() ||
            !extractTemplate(gray, *initial_tip, config_.template_radius, config_.min_template_stddev, template_pixels_,
                             template_width_, template_height_)) {
            observation.status = automatically_acquired ? PenTrackingState::Acquiring : PenTrackingState::Lost;
            return observation;
        }

        initialized_ = true;
        coast_frames_ = 0;
        acquisition_settling_frames_ = 2;
        last_tip_image_ = *initial_tip;
        velocity_px_per_second_ = {};
        last_timestamp_ns_ = frame.timestamp_ns;
        axis_image_.reset();
        axis_confidence_ = 0.0F;
        if (detected_axis.has_value()) {
            axis_image_ = detected_axis;
            axis_confidence_ = 0.75F;
        }
        if (!detected_axis.has_value()) {
            updateAxisEstimate(gray, *initial_tip, config_, axis_image_, axis_confidence_);
        }

        observation.status = automatically_acquired ? PenTrackingState::Acquiring : PenTrackingState::Tracking;
        output_filter_.reset();
        const Point2f filtered_initial = output_filter_.filter(*initial_tip, 1.0 / 60.0);
        observation.tip_image = filtered_initial;
        observation.tip_image_raw = *initial_tip;
        observation.tip_normalized = initial_normalized;
        observation.tip_visible = true;
        observation.confidence = acquisition_confidence;
        observation.template_match_score = automatically_acquired ? 0.0F : 1.0F;
        observation.axis_image = axis_image_;
        observation.axis_confidence = axis_confidence_;
        return observation;
    }

    const double dt_seconds = std::min(0.1, frameDeltaSeconds(frame.timestamp_ns, last_timestamp_ns_));
    Point2f predicted = last_tip_image_;
    if (dt_seconds > 0.0) {
        predicted.x += velocity_px_per_second_.x * static_cast<float>(dt_seconds);
        predicted.y += velocity_px_per_second_.y * static_cast<float>(dt_seconds);
    }

    const int effective_search_radius = acquisition_settling_frames_ > 0
                                              ? std::max(config_.search_radius, config_.acquisition_search_radius)
                                              : config_.search_radius;
    const MatchResult match = matchTemplateInRoi(gray, template_pixels_, template_width_, template_height_, predicted,
                                                 effective_search_radius);
    if (match.valid && match.score >= config_.min_match_score) {
        if (dt_seconds > 1.0e-4) {
            const float inverse_dt = static_cast<float>(1.0 / dt_seconds);
            const Point2f instantaneous_velocity{(match.center.x - last_tip_image_.x) * inverse_dt,
                                                 (match.center.y - last_tip_image_.y) * inverse_dt};
            const float alpha = std::clamp(config_.velocity_smoothing, 0.0F, 1.0F);
            velocity_px_per_second_.x = alpha * instantaneous_velocity.x + (1.0F - alpha) * velocity_px_per_second_.x;
            velocity_px_per_second_.y = alpha * instantaneous_velocity.y + (1.0F - alpha) * velocity_px_per_second_.y;
        }

        last_tip_image_ = match.center;
        last_timestamp_ns_ = frame.timestamp_ns;
        coast_frames_ = 0;
        if (acquisition_settling_frames_ > 0) {
            --acquisition_settling_frames_;
        }
        updateAxisEstimate(gray, match.center, config_, axis_image_, axis_confidence_);

        Point2f output_center = match.center;
        if (config_.smoothing_enabled) {
            output_center = output_filter_.filter(match.center, dt_seconds > 1.0e-6 ? dt_seconds : 1.0 / 60.0);
        }

        observation.status = PenTrackingState::Tracking;
        observation.tip_image = output_center;
        observation.tip_image_raw = match.center;
        observation.tip_normalized = normalizedFromImage(paper, output_center);
        observation.tip_visible = true;
        observation.confidence = match.score;
        observation.template_match_score = match.score;
        observation.axis_image = axis_image_;
        observation.axis_confidence = axis_confidence_;
        return observation;
    }

    ++coast_frames_;
    const int first_scan_frame = std::max(1, config_.reacquire_after_coast_frames);
    const int scan_interval = std::max(1, config_.reacquisition_scan_interval_frames);
    const bool scan_due = coast_frames_ >= first_scan_frame && (coast_frames_ - first_scan_frame) % scan_interval == 0;
    if (config_.automatic_acquisition && scan_due) {
        const float speed = std::hypot(velocity_px_per_second_.x, velocity_px_per_second_.y);
        const float occlusion_seconds = static_cast<float>(coast_frames_) / 60.0F;
        const float allowed_jump = std::min(config_.max_reacquisition_jump_px,
                                            42.0F + speed * occlusion_seconds + 8.0F * static_cast<float>(coast_frames_));
        std::optional<PenDetection> redetected;
        std::vector<unsigned char> redetected_template;
        int redetected_width = 0;
        int redetected_height = 0;
        float redetected_appearance = 0.0F;
        float best_evidence = -1.0F;
        const PenDetectionSet candidates = detector_.detectCandidates(frame, paper);
        for (std::size_t candidate_index = 0; candidate_index < candidates.count; ++candidate_index) {
            const PenDetection& candidate = candidates.candidates[candidate_index];
            const float jump = std::min(std::hypot(candidate.tip_image.x - predicted.x,
                                                    candidate.tip_image.y - predicted.y),
                                        std::hypot(candidate.tip_image.x - last_tip_image_.x,
                                                   candidate.tip_image.y - last_tip_image_.y));
            if (jump > allowed_jump) {
                continue;
            }
            std::vector<unsigned char> candidate_template;
            int candidate_width = 0;
            int candidate_height = 0;
            if (!extractTemplate(gray, candidate.tip_image, config_.template_radius, config_.min_template_stddev,
                                 candidate_template, candidate_width, candidate_height)) {
                continue;
            }
            const float appearance = rotationCompensatedTemplateScore(
                template_pixels_, template_width_, template_height_, candidate_template);
            if (appearance < config_.min_match_score) {
                continue;
            }
            const float axis_alignment = axis_image_.has_value()
                                             ? std::clamp(candidate.axis_image.x * axis_image_->x +
                                                              candidate.axis_image.y * axis_image_->y,
                                                          -1.0F, 1.0F)
                                             : 1.0F;
            const float axis_evidence = axis_confidence_ > 0.35F ? 0.5F * (1.0F + axis_alignment) : 1.0F;
            const float evidence = 0.75F * appearance + 0.25F * axis_evidence;
            if (evidence > best_evidence) {
                best_evidence = evidence;
                redetected = candidate;
                redetected_template = std::move(candidate_template);
                redetected_width = candidate_width;
                redetected_height = candidate_height;
                redetected_appearance = appearance;
            }
        }

        if (redetected.has_value()) {
            template_pixels_ = std::move(redetected_template);
            template_width_ = redetected_width;
            template_height_ = redetected_height;
            last_tip_image_ = redetected->tip_image;
            velocity_px_per_second_ = {};
            last_timestamp_ns_ = frame.timestamp_ns;
            coast_frames_ = 0;
            acquisition_settling_frames_ = 2;
            axis_image_ = redetected->axis_image;
            axis_confidence_ = 0.75F;
            updateAxisEstimate(gray, redetected->tip_image, config_, axis_image_, axis_confidence_);
            output_filter_.reset();
            const Point2f filtered = output_filter_.filter(redetected->tip_image, 1.0 / 60.0);
            observation.status = PenTrackingState::Acquiring;
            observation.tip_image = filtered;
            observation.tip_image_raw = redetected->tip_image;
            observation.tip_normalized = normalizedFromImage(paper, redetected->tip_image);
            observation.tip_visible = true;
            observation.confidence = redetected->confidence;
            observation.template_match_score = redetected_appearance;
            observation.axis_image = axis_image_;
            observation.axis_confidence = axis_confidence_;
            return observation;
        }
    }
    if (coast_frames_ <= config_.max_coast_frames) {
        observation.status = PenTrackingState::Coasting;
        observation.tip_image = predicted;
        observation.tip_image_raw = predicted;
        observation.tip_normalized = normalizedFromImage(paper, predicted);
        observation.tip_visible = false;
        observation.confidence = static_cast<float>(
            0.3 * (1.0 - static_cast<double>(coast_frames_) / static_cast<double>(std::max(1, config_.max_coast_frames))));
        observation.template_match_score = match.valid ? match.score : 0.0F;
        observation.axis_image = axis_image_;
        observation.axis_confidence = axis_confidence_ * 0.8F;
        return observation;
    }

    observation.status = PenTrackingState::Lost;
    observation.tip_visible = false;
    observation.confidence = 0.0F;
    observation.template_match_score = match.valid ? match.score : 0.0F;
    return observation;
}

}  // namespace drawremake
