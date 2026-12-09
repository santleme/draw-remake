#include "paper/paper_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <utility>
#include <vector>

namespace drawremake {
namespace {

// Bright, low-chroma pixels keep white paper separate from skin and wood in color frames.
constexpr int kPaperSaturationMax = 40;
constexpr int kPaperValueMin = 145;
constexpr int kFrameBorderMargin = 2;

struct Detection {
    Quad corners{};
    double area_fraction = 0.0;
    double solidity = 0.0;
    bool rectangle_fallback = false;
};

cv::Mat makeFrameView(const FramePacket& frame) {
    const int type = frame.format == PixelFormat::Gray8 ? CV_8UC1 : CV_8UC3;
    return {frame.height, frame.width, type, const_cast<std::byte*>(frame.data()),
            static_cast<std::size_t>(frame.stride_bytes)};
}

Quad normalizedPaperCorners() {
    return {{{0.0F, 0.0F}, {1.0F, 0.0F}, {1.0F, 1.0F}, {0.0F, 1.0F}}};
}

Quad orderCorners(const std::vector<cv::Point2f>& input) {
    cv::Point2f center(0.0F, 0.0F);
    for (const auto& point : input) {
        center.x += point.x / static_cast<float>(input.size());
        center.y += point.y / static_cast<float>(input.size());
    }

    std::vector<cv::Point2f> ordered = input;
    std::sort(ordered.begin(), ordered.end(), [center](const cv::Point2f& a, const cv::Point2f& b) {
        const float angle_a = std::atan2(a.y - center.y, a.x - center.x);
        const float angle_b = std::atan2(b.y - center.y, b.x - center.x);
        return angle_a < angle_b;
    });

    std::size_t top_left_index = 0;
    float top_left_sum = std::numeric_limits<float>::max();
    for (std::size_t i = 0; i < ordered.size(); ++i) {
        const float sum = ordered[i].x + ordered[i].y;
        if (sum < top_left_sum) {
            top_left_sum = sum;
            top_left_index = i;
        }
    }

    Quad result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        const auto& point = ordered[(top_left_index + i) % ordered.size()];
        result[i] = {point.x, point.y};
    }
    return result;
}

bool hasFourSupportedSides(const EdgeQuadFit& fit) {
    return std::all_of(fit.supported_sides.begin(), fit.supported_sides.end(), [](const bool supported) {
        return supported;
    });
}

float frameLuma(const FramePacket& frame, float x, float y) {
    x = std::clamp(x, 0.0F, static_cast<float>(frame.width - 1));
    y = std::clamp(y, 0.0F, static_cast<float>(frame.height - 1));
    const auto* pixel = frame.data() + static_cast<std::ptrdiff_t>(std::lround(y)) * frame.stride_bytes +
                        static_cast<std::ptrdiff_t>(std::lround(x)) *
                            static_cast<std::ptrdiff_t>(bytesPerPixel(frame.format));
    const auto channel = [pixel](const int index) { return static_cast<float>(std::to_integer<int>(pixel[index])); };
    if (frame.format == PixelFormat::Gray8) {
        return channel(0);
    }
    const bool bgr = frame.format == PixelFormat::Bgr8;
    return 0.299F * channel(bgr ? 2 : 0) + 0.587F * channel(1) + 0.114F * channel(bgr ? 0 : 2);
}

// A shadow band attached to the page can merge with it in the threshold mask and move the
// external contour outward. Reject that contour when most samples on one side have a darker
// strip just inside the proposed edge, followed by the brighter sheet farther inward.
bool hasPersistentInteriorShadowBand(const FramePacket& frame, const Quad& corners) {
    if (!frame.isValid()) {
        return false;
    }
    constexpr int kSamples = 12;
    constexpr float kNearDepths[] = {3.0F, 6.0F};
    constexpr float kMinimumBandContrast = 40.0F;
    constexpr float kMinimumBandFraction = 0.65F;
    const float minimum_side = std::min({
        std::hypot(corners[1].x - corners[0].x, corners[1].y - corners[0].y),
        std::hypot(corners[2].x - corners[1].x, corners[2].y - corners[1].y),
        std::hypot(corners[3].x - corners[2].x, corners[3].y - corners[2].y),
        std::hypot(corners[0].x - corners[3].x, corners[0].y - corners[3].y)});
    const float max_depth = std::min(48.0F, minimum_side * 0.2F);
    if (max_depth < 20.0F) {
        return false;
    }

    for (std::size_t side = 0; side < corners.size(); ++side) {
        const Point2f& a = corners[side];
        const Point2f& b = corners[(side + 1) % corners.size()];
        const float length = std::hypot(b.x - a.x, b.y - a.y);
        if (length < 20.0F) {
            continue;
        }
        const Point2f tangent{(b.x - a.x) / length, (b.y - a.y) / length};
        const Point2f inward{-tangent.y, tangent.x};
        int band_samples = 0;
        for (int sample = 0; sample < kSamples; ++sample) {
            const float t = 0.08F + 0.84F * static_cast<float>(sample) / static_cast<float>(kSamples - 1);
            const Point2f base{a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t};
            const auto profile = [&](const float depth) {
                return frameLuma(frame, base.x + inward.x * depth, base.y + inward.y * depth);
            };

            float near_luma = 0.0F;
            for (const float depth : kNearDepths) {
                near_luma = std::max(near_luma, profile(depth));
            }
            float inner_luma = std::max(profile(std::max(12.0F, max_depth * 0.5F)), profile(max_depth));
            band_samples += inner_luma - near_luma >= kMinimumBandContrast ? 1 : 0;
        }
        if (static_cast<float>(band_samples) / static_cast<float>(kSamples) >= kMinimumBandFraction) {
            return true;
        }
    }
    return false;
}

bool pointInsideConvexQuad(const Point2f& point, const Quad& quad) {
    bool positive = false;
    bool negative = false;
    for (std::size_t side = 0; side < quad.size(); ++side) {
        const Point2f& a = quad[side];
        const Point2f& b = quad[(side + 1) % quad.size()];
        const float cross = (b.x - a.x) * (point.y - a.y) - (b.y - a.y) * (point.x - a.x);
        const float length = std::hypot(b.x - a.x, b.y - a.y);
        if (length < 1.0F) {
            return false;
        }
        const float signed_distance = cross / length;
        positive = positive || signed_distance > 2.0F;
        negative = negative || signed_distance < -2.0F;
        if (positive && negative) {
            return false;
        }
    }
    return true;
}

bool correspondingSideNear(const Quad& reference, const Quad& candidate, const std::size_t side,
                           const float max_offset_px) {
    const Point2f& a = reference[side];
    const Point2f& b = reference[(side + 1) % reference.size()];
    const Point2f& c = candidate[side];
    const Point2f& d = candidate[(side + 1) % candidate.size()];
    const Point2f reference_delta{b.x - a.x, b.y - a.y};
    const Point2f candidate_delta{d.x - c.x, d.y - c.y};
    const float reference_length = std::hypot(reference_delta.x, reference_delta.y);
    const float candidate_length = std::hypot(candidate_delta.x, candidate_delta.y);
    if (reference_length < 20.0F || candidate_length < 20.0F) {
        return false;
    }

    const float direction_alignment = std::abs(reference_delta.x * candidate_delta.x +
                                               reference_delta.y * candidate_delta.y) /
                                     (reference_length * candidate_length);
    if (direction_alignment < 0.9659F) {  // more than 15 degrees apart
        return false;
    }

    const Point2f normal{-reference_delta.y / reference_length, reference_delta.x / reference_length};
    const Point2f center_delta{0.5F * (c.x + d.x - a.x - b.x), 0.5F * (c.y + d.y - a.y - b.y)};
    return std::abs(center_delta.x * normal.x + center_delta.y * normal.y) <= max_offset_px;
}

// A segmented bright fragment can look like a valid smaller page when an interior shadow hides
// one edge. If three candidate sides still coincide with the last verified page and the fourth
// moved inward, wait for the hidden physical edge to return. A genuinely smaller page has all four
// newly visible sides away from the old boundary and remains eligible for reacquisition.
bool looksLikeInsetContourFragment(const Quad& candidate, const Quad& last_locked, const float side_tolerance_px) {
    Point2f center{};
    for (const Point2f& corner : candidate) {
        center.x += 0.25F * corner.x;
        center.y += 0.25F * corner.y;
    }
    if (!pointInsideConvexQuad(center, last_locked)) {
        return false;
    }

    int aligned_sides = 0;
    for (std::size_t side = 0; side < candidate.size(); ++side) {
        aligned_sides += correspondingSideNear(last_locked, candidate, side, side_tolerance_px) ? 1 : 0;
    }
    return aligned_sides == 3;
}

std::vector<cv::Point2f> largestContourRectangle(const std::vector<std::vector<cv::Point>>& contours,
                                                 const cv::Size frame_size,
                                                 const double minimum_area,
                                                 double& largest_valid_area,
                                                 double& solidity) {
    const std::vector<cv::Point>* largest = nullptr;
    double largest_area = 0.0;
    for (const auto& contour : contours) {
        const cv::Rect bounds = cv::boundingRect(contour);
        if (bounds.x <= kFrameBorderMargin || bounds.y <= kFrameBorderMargin ||
            bounds.x + bounds.width >= frame_size.width - kFrameBorderMargin ||
            bounds.y + bounds.height >= frame_size.height - kFrameBorderMargin) {
            continue;
        }
        const double area = cv::contourArea(contour);
        if (area > largest_area) {
            largest_area = area;
            largest = &contour;
        }
    }
    if (largest == nullptr || largest_area < minimum_area) {
        return {};
    }

    const cv::RotatedRect rectangle = cv::minAreaRect(*largest);
    cv::Point2f rectangle_points[4];
    rectangle.points(rectangle_points);

    std::vector<cv::Point2f> points;
    points.reserve(4);
    for (const auto& point : rectangle_points) {
        points.push_back(point);
    }

    std::vector<cv::Point> hull;
    cv::convexHull(*largest, hull);
    const double hull_area = hull.empty() ? largest_area : cv::contourArea(hull);
    solidity = hull_area > 0.0 ? std::clamp(largest_area / hull_area, 0.0, 1.0) : 0.0;
    largest_valid_area = largest_area;
    return points;
}

Detection detectPaper(const FramePacket& frame, const PaperTrackerConfig& config) {
    Detection result;
    if (!frame.isValid()) {
        return result;
    }

    const cv::Mat view = makeFrameView(frame);
    double scale = 1.0;
    cv::Mat processing;
    cv::Mat processing_color;
    if (frame.format == PixelFormat::Gray8) {
        processing = view;
        if (config.detection_width > 0 && view.cols > config.detection_width) {
            scale = static_cast<double>(config.detection_width) / static_cast<double>(view.cols);
            const int resized_height =
                std::max(1, static_cast<int>(std::lround(static_cast<double>(view.rows) * scale)));
            cv::resize(view, processing, cv::Size(config.detection_width, resized_height), 0.0, 0.0, cv::INTER_AREA);
        }
    } else {
        if (config.detection_width > 0 && view.cols > config.detection_width) {
            scale = static_cast<double>(config.detection_width) / static_cast<double>(view.cols);
            const int resized_height =
                std::max(1, static_cast<int>(std::lround(static_cast<double>(view.rows) * scale)));
            cv::resize(view, processing_color, cv::Size(config.detection_width, resized_height), 0.0, 0.0,
                       cv::INTER_AREA);
        } else {
            processing_color = view;
        }
    }

    cv::Mat mask;
    if (frame.format == PixelFormat::Gray8) {
        double min_intensity = 0.0;
        double max_intensity = 0.0;
        cv::minMaxLoc(processing, &min_intensity, &max_intensity);
        if (max_intensity - min_intensity < 20.0) {
            return result;
        }
        cv::Mat blurred;
        cv::GaussianBlur(processing, blurred, cv::Size(5, 5), 0.0);
        cv::threshold(blurred, mask, 0.0, 255.0, cv::THRESH_BINARY + cv::THRESH_OTSU);
    } else {
        cv::Mat hsv;
        cv::cvtColor(processing_color, hsv,
                     frame.format == PixelFormat::Bgr8 ? cv::COLOR_BGR2HSV : cv::COLOR_RGB2HSV);
        cv::inRange(hsv, cv::Scalar(0, 0, kPaperValueMin),
                    cv::Scalar(179, kPaperSaturationMax, 255), mask);
    }

    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel, cv::Point(-1, -1),
                     frame.format == PixelFormat::Gray8 ? 1 : 2);
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    const cv::Mat& detection_image = frame.format == PixelFormat::Gray8 ? processing : processing_color;
    const double frame_area = static_cast<double>(detection_image.cols) * static_cast<double>(detection_image.rows);
    const double minimum_area = frame_area * static_cast<double>(config.min_area_fraction);

    double best_area = 0.0;
    double best_solidity = 0.0;
    std::vector<cv::Point2f> best_corners;

    for (const auto& contour : contours) {
        const cv::Rect bounds = cv::boundingRect(contour);
        if (bounds.x <= kFrameBorderMargin || bounds.y <= kFrameBorderMargin ||
            bounds.x + bounds.width >= detection_image.cols - kFrameBorderMargin ||
            bounds.y + bounds.height >= detection_image.rows - kFrameBorderMargin) {
            continue;
        }
        const double area = cv::contourArea(contour);
        if (area < minimum_area || area <= best_area) {
            continue;
        }

        const double perimeter = cv::arcLength(contour, true);
        if (perimeter <= 0.0) {
            continue;
        }

        for (const double epsilon_fraction : {0.01, 0.02, 0.035, 0.05}) {
            std::vector<cv::Point> approximated;
            cv::approxPolyDP(contour, approximated, perimeter * epsilon_fraction, true);
            if (approximated.size() != 4 || !cv::isContourConvex(approximated)) {
                continue;
            }

            std::vector<cv::Point> hull;
            cv::convexHull(contour, hull);
            const double hull_area = hull.empty() ? area : cv::contourArea(hull);
            const double contour_solidity = hull_area > 0.0 ? std::clamp(area / hull_area, 0.0, 1.0) : 0.0;

            best_area = area;
            best_solidity = contour_solidity;
            best_corners.clear();
            for (const auto& point : approximated) {
                best_corners.emplace_back(static_cast<float>(point.x), static_cast<float>(point.y));
            }
            break;
        }
    }

    bool rectangle_fallback = false;
    if (best_corners.empty() && frame.format == PixelFormat::Gray8) {
        double fallback_area = 0.0;
        double fallback_solidity = 0.0;
        best_corners = largestContourRectangle(contours, processing.size(), minimum_area, fallback_area,
                                               fallback_solidity);
        best_area = fallback_area;
        best_solidity = fallback_solidity * 0.8;
        rectangle_fallback = !best_corners.empty();
    }

    if (best_corners.size() != 4) {
        return result;
    }

    Quad ordered = orderCorners(best_corners);
    const double inverse_scale = 1.0 / scale;
    for (auto& corner : ordered) {
        corner.x = static_cast<float>(static_cast<double>(corner.x) * inverse_scale);
        corner.y = static_cast<float>(static_cast<double>(corner.y) * inverse_scale);
    }

    result.corners = ordered;
    result.area_fraction = best_area / frame_area;
    result.solidity = best_solidity;
    result.rectangle_fallback = rectangle_fallback;
    return result;
}

float detectionConfidence(const Detection& detection) {
    if (detection.area_fraction <= 0.0) {
        return 0.0F;
    }
    const double area_score = std::clamp(detection.area_fraction / 0.45, 0.0, 1.0);
    const double solidity_score = std::clamp((detection.solidity - 0.70) / 0.30, 0.0, 1.0);
    double confidence = 0.30 + 0.40 * area_score + 0.25 * solidity_score + 0.05;
    if (detection.rectangle_fallback) {
        confidence -= 0.20;
    }
    return static_cast<float>(std::clamp(confidence, 0.0, 1.0));
}

}  // namespace

std::string_view toString(PaperStatus status) {
    switch (status) {
        case PaperStatus::Lost:
            return "lost";
        case PaperStatus::Detecting:
            return "detecting";
        case PaperStatus::Locked:
            return "locked";
        case PaperStatus::Degraded:
            return "degraded";
    }
    return "unknown";
}

PaperState PaperTracker::updateCalibrated(const FramePacket& frame) {
    PaperState state;
    state.sequence = frame.sequence;
    state.timestamp_ns = frame.timestamp_ns;
    if (!frame.isValid()) {
        return state;
    }
    if (!has_previous_corners_) {
        previous_corners_ = *config_.calibrated_corners_normalized;
        for (auto& corner : previous_corners_) {
            corner.x *= static_cast<float>(frame.width - 1);
            corner.y *= static_cast<float>(frame.height - 1);
        }
        has_previous_corners_ = true;
    }

    const auto fit = trackQuadEdges(frame, previous_corners_, config_.edge_tracking);
    if (fit.has_value() && hasFourSupportedSides(*fit) &&
        !hasPersistentInteriorShadowBand(frame, fit->corners)) {
        auto homography = Homography::fromPointCorrespondences(fit->corners, normalizedPaperCorners());
        if (homography.has_value()) {
            previous_corners_ = fit->corners;
            last_locked_corners_ = fit->corners;
            has_last_locked_corners_ = true;
            previous_homography_ = homography;
            missed_frames_ = 0;
            state.corners_image = fit->corners;
            state.image_to_normalized = homography;
            state.confidence = fit->support;
            state.status = PaperStatus::Locked;
            return state;
        }
    } else if (fit.has_value() && !hasFourSupportedSides(*fit)) {
        previous_corners_ = fit->corners;
    }

    // The last verified quad remains a search seed; partial current evidence never publishes its map.
    if (previous_homography_.has_value() && missed_frames_ < config_.max_coast_frames) {
        ++missed_frames_;
        state.status = PaperStatus::Degraded;
        state.confidence = static_cast<float>(
            0.5 * (1.0 - static_cast<double>(missed_frames_) / static_cast<double>(std::max(1, config_.max_coast_frames))));
        return state;
    }
    previous_homography_.reset();
    return state;
}

PaperState PaperTracker::update(const FramePacket& frame) {
    if (config_.calibrated_corners_normalized.has_value()) {
        return updateCalibrated(frame);
    }
    PaperState state;
    state.sequence = frame.sequence;
    state.timestamp_ns = frame.timestamp_ns;

    if (config_.fixed_corners_normalized.has_value() && frame.isValid()) {
        Quad corners = *config_.fixed_corners_normalized;
        for (auto& corner : corners) {
            corner.x *= static_cast<float>(frame.width - 1);
            corner.y *= static_cast<float>(frame.height - 1);
        }
        auto homography = Homography::fromPointCorrespondences(corners, normalizedPaperCorners());
        if (homography.has_value()) {
            last_locked_corners_ = corners;
            has_last_locked_corners_ = true;
            state.corners_image = corners;
            state.image_to_normalized = homography;
            state.confidence = 1.0F;
            state.status = PaperStatus::Locked;
            return state;
        }
    }

    bool tracked_quad_has_shadow = false;
    bool tracked_quad_has_partial_fit = false;
    const bool tracking_locked_quad = has_previous_corners_ && previous_homography_.has_value() &&
                                      consecutive_detections_ >= config_.consecutive_detections_required;
    const bool reacquiring_from_last_lock = !previous_homography_.has_value() && has_last_locked_corners_;
    Detection reacquisition_detection;
    bool has_reacquisition_detection = false;
    bool reacquisition_candidate_rejected = false;
    bool reacquisition_candidate_inset = false;
    if (frame.isValid() && reacquiring_from_last_lock) {
        reacquisition_detection = detectPaper(frame, config_);
        has_reacquisition_detection = true;
        if (reacquisition_detection.area_fraction > 0.0) {
            reacquisition_candidate_inset = looksLikeInsetContourFragment(
                reacquisition_detection.corners, last_locked_corners_,
                std::max(8.0F, static_cast<float>(config_.edge_tracking.search_radius_px)));
            const bool detection_has_shadow = hasPersistentInteriorShadowBand(frame, reacquisition_detection.corners);
            reacquisition_candidate_rejected = reacquisition_candidate_inset || detection_has_shadow;
        }
    }
    const bool try_local_reacquisition = reacquiring_from_last_lock &&
                                         (reacquisition_detection.area_fraction <= 0.0 ||
                                          (reacquisition_candidate_rejected && !reacquisition_candidate_inset));
    if (frame.isValid() && (tracking_locked_quad || try_local_reacquisition)) {
        const Quad& seed = previous_homography_.has_value()
                               ? previous_corners_
                               : (has_previous_corners_ ? previous_corners_ : last_locked_corners_);
        const auto fit = trackQuadEdges(frame, seed, config_.edge_tracking);
        if (fit.has_value() && hasFourSupportedSides(*fit)) {
            bool rejected_by_global_candidate = reacquiring_from_last_lock && reacquisition_candidate_rejected;
            if (rejected_by_global_candidate) {
                float max_candidate_delta = 0.0F;
                for (std::size_t i = 0; i < fit->corners.size(); ++i) {
                    max_candidate_delta = std::max(
                        max_candidate_delta,
                        std::hypot(fit->corners[i].x - reacquisition_detection.corners[i].x,
                                   fit->corners[i].y - reacquisition_detection.corners[i].y));
                }
                // A distant segmented fragment cannot overrule a local fit supported on all four sides.
                const float search_envelope = static_cast<float>(config_.edge_tracking.search_radius_px) +
                                              config_.edge_tracking.max_corner_step_px;
                rejected_by_global_candidate = reacquisition_candidate_inset || max_candidate_delta <= search_envelope;
            }
            tracked_quad_has_shadow = hasPersistentInteriorShadowBand(frame, fit->corners) ||
                                      rejected_by_global_candidate;
            if (!tracked_quad_has_shadow) {
                auto homography = Homography::fromPointCorrespondences(fit->corners, normalizedPaperCorners());
                if (homography.has_value()) {
                    previous_corners_ = fit->corners;
                    last_locked_corners_ = fit->corners;
                    has_last_locked_corners_ = true;
                    previous_homography_ = homography;
                    consecutive_detections_ = config_.consecutive_detections_required;
                    missed_frames_ = 0;
                    state.corners_image = fit->corners;
                    state.image_to_normalized = homography;
                    state.confidence = fit->support;
                    state.status = PaperStatus::Locked;
                    return state;
                }
            }
        } else if (fit.has_value() && !hasFourSupportedSides(*fit)) {
            previous_corners_ = fit->corners;
            has_previous_corners_ = true;
            tracked_quad_has_partial_fit = true;
        }
    }

    // A partial local fit may still use a fresh four-corner contour, checked against the trusted quad below.
    const Detection detection = has_reacquisition_detection
                                    ? reacquisition_detection
                                    : (tracked_quad_has_shadow ? Detection{} : detectPaper(frame, config_));
    const bool inset_fragment = detection.area_fraction > 0.0 && has_last_locked_corners_ &&
                                looksLikeInsetContourFragment(
                                    detection.corners, last_locked_corners_,
                                    std::max(8.0F, static_cast<float>(config_.edge_tracking.search_radius_px)));
    const bool detection_has_shadow = detection.area_fraction > 0.0 &&
                                     hasPersistentInteriorShadowBand(frame, detection.corners);
    if (detection.area_fraction > 0.0 && !detection_has_shadow && !inset_fragment) {
        const Quad corners = detection.corners;

        auto homography = Homography::fromPointCorrespondences(corners, normalizedPaperCorners());
        if (homography.has_value()) {
            ++consecutive_detections_;
            missed_frames_ = 0;
            previous_corners_ = corners;
            previous_homography_ = homography;
            has_previous_corners_ = true;

            state.confidence = detectionConfidence(detection);
            state.status = consecutive_detections_ >= config_.consecutive_detections_required ? PaperStatus::Locked
                                                                                             : PaperStatus::Detecting;
            if (state.status == PaperStatus::Locked) {
                last_locked_corners_ = corners;
                has_last_locked_corners_ = true;
                state.corners_image = corners;
                state.image_to_normalized = homography;
                state.confidence = std::min(1.0F, state.confidence + 0.05F);
            }
            return state;
        }
    }

    if (!tracked_quad_has_partial_fit) {
        consecutive_detections_ = 0;
    }
    if (has_previous_corners_ && previous_homography_.has_value() && missed_frames_ < config_.max_coast_frames) {
        ++missed_frames_;
        state.status = PaperStatus::Degraded;
        const double remaining = 1.0 - static_cast<double>(missed_frames_) /
                                            static_cast<double>(std::max(1, config_.max_coast_frames));
        state.confidence = static_cast<float>(0.5 * std::clamp(remaining, 0.0, 1.0));
        return state;
    }

    if (!tracked_quad_has_partial_fit) {
        has_previous_corners_ = false;
        previous_homography_.reset();
        missed_frames_ = 0;
    }
    consecutive_detections_ = 0;
    state.status = PaperStatus::Lost;
    state.confidence = 0.0F;
    return state;
}

}  // namespace drawremake
