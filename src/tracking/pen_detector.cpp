#include "tracking/pen_detector.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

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
    if (frame.format == PixelFormat::Gray8) {
        return view.clone();
    }
    cv::Mat gray;
    cv::cvtColor(view, gray, frame.format == PixelFormat::Bgr8 ? cv::COLOR_BGR2GRAY : cv::COLOR_RGB2GRAY);
    return gray;
}

float clamp01(const float value) {
    return std::clamp(value, 0.0F, 1.0F);
}

}  // namespace

std::optional<PenDetection> SimplePenDetector::detect(const FramePacket& frame, const PaperState& paper) const {
    const PenDetectionSet candidates = detectCandidates(frame, paper);
    if (candidates.count == 0) {
        return std::nullopt;
    }
    return candidates.candidates[0];
}

PenDetectionSet SimplePenDetector::detectCandidates(const FramePacket& frame, const PaperState& paper) const {
    if (!frame.isValid() || !paper.image_to_normalized.has_value() || paper.confidence < 0.2F) {
        return {};
    }

    const cv::Mat gray = grayImage(frame);
    cv::Mat paper_mask = cv::Mat::zeros(gray.rows, gray.cols, CV_8UC1);
    std::vector<cv::Point> polygon;
    polygon.reserve(paper.corners_image.size());
    for (const auto& corner : paper.corners_image) {
        polygon.emplace_back(static_cast<int>(std::lround(corner.x)), static_cast<int>(std::lround(corner.y)));
    }
    if (polygon.size() != 4) {
        return {};
    }
    cv::fillConvexPoly(paper_mask, polygon, cv::Scalar(255), cv::LINE_8);

    cv::Mat dark_mask;
    cv::threshold(gray, dark_mask, static_cast<double>(config_.dark_threshold), 255.0, cv::THRESH_BINARY_INV);
    cv::bitwise_and(dark_mask, paper_mask, dark_mask);
    cv::morphologyEx(dark_mask, dark_mask, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));

    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int component_count = cv::connectedComponentsWithStats(dark_mask, labels, stats, centroids, 8, CV_32S);

    PenDetectionSet candidates;
    for (int component = 1; component < component_count; ++component) {
        const int area = stats.at<int>(component, cv::CC_STAT_AREA);
        if (area < config_.min_component_area_px || area > config_.max_component_area_px) {
            continue;
        }
        const int left = stats.at<int>(component, cv::CC_STAT_LEFT);
        const int top = stats.at<int>(component, cv::CC_STAT_TOP);
        const int width = stats.at<int>(component, cv::CC_STAT_WIDTH);
        const int height = stats.at<int>(component, cv::CC_STAT_HEIGHT);
        if (left <= 1 || top <= 1 || left + width >= gray.cols - 1 || top + height >= gray.rows - 1) {
            continue;
        }

        std::vector<cv::Point2f> component_points;
        component_points.reserve(static_cast<std::size_t>(area));
        const int right = left + width;
        const int bottom = top + height;
        for (int y = top; y < bottom; ++y) {
            const int* label_row = labels.ptr<int>(y);
            for (int x = left; x < right; ++x) {
                if (label_row[x] == component) {
                    component_points.emplace_back(static_cast<float>(x), static_cast<float>(y));
                }
            }
        }
        if (component_points.size() < 8) {
            continue;
        }

        cv::Mat data(static_cast<int>(component_points.size()), 2, CV_64F);
        for (int row = 0; row < data.rows; ++row) {
            data.at<double>(row, 0) = component_points[static_cast<std::size_t>(row)].x;
            data.at<double>(row, 1) = component_points[static_cast<std::size_t>(row)].y;
        }
        cv::PCA pca(data, cv::Mat(), cv::PCA::DATA_AS_ROW);
        if (pca.eigenvectors.rows < 1) {
            continue;
        }
        const double axis_x = pca.eigenvectors.at<double>(0, 0);
        const double axis_y = pca.eigenvectors.at<double>(0, 1);
        const double mean_x = pca.mean.at<double>(0, 0);
        const double mean_y = pca.mean.at<double>(0, 1);
        const double perpendicular_x = -axis_y;
        const double perpendicular_y = axis_x;

        double minimum_projection = 1.0e100;
        double maximum_projection = -1.0e100;
        double minimum_width_projection = 1.0e100;
        double maximum_width_projection = -1.0e100;
        for (const auto& point : component_points) {
            const double dx = static_cast<double>(point.x) - mean_x;
            const double dy = static_cast<double>(point.y) - mean_y;
            const double projection = dx * axis_x + dy * axis_y;
            const double width_projection = dx * perpendicular_x + dy * perpendicular_y;
            minimum_projection = std::min(minimum_projection, projection);
            maximum_projection = std::max(maximum_projection, projection);
            minimum_width_projection = std::min(minimum_width_projection, width_projection);
            maximum_width_projection = std::max(maximum_width_projection, width_projection);
        }

        const float length = static_cast<float>(maximum_projection - minimum_projection);
        const float component_width = static_cast<float>(maximum_width_projection - minimum_width_projection);
        if (length < config_.min_length_px || length > config_.max_length_px || component_width > config_.max_width_px ||
            component_width < 1.0F) {
            continue;
        }
        const float aspect_ratio = length / std::max(1.0F, component_width);
        if (aspect_ratio < config_.min_aspect_ratio) {
            continue;
        }

        const cv::Point2f endpoint_a(static_cast<float>(mean_x + axis_x * minimum_projection),
                                     static_cast<float>(mean_y + axis_y * minimum_projection));
        const cv::Point2f endpoint_b(static_cast<float>(mean_x + axis_x * maximum_projection),
                                     static_cast<float>(mean_y + axis_y * maximum_projection));
        const cv::Point2f tip = endpoint_a.y >= endpoint_b.y ? endpoint_a : endpoint_b;
        const cv::Point2f tail = endpoint_a.y >= endpoint_b.y ? endpoint_b : endpoint_a;
        const float axis_length = std::hypot(tail.x - tip.x, tail.y - tip.y);
        if (axis_length < 1.0F) {
            continue;
        }

        const float ideal_length = 70.0F;
        const float length_score = clamp01(1.0F - std::abs(length - ideal_length) / ideal_length);
        const float aspect_score = clamp01((aspect_ratio - config_.min_aspect_ratio) / 4.0F);
        const float fill_ratio = static_cast<float>(area) / std::max(1.0F, length * std::max(1.0F, component_width));
        const float fill_score = clamp01(fill_ratio / 0.45F);
        const float confidence = clamp01(0.20F + 0.30F * length_score + 0.30F * aspect_score + 0.20F * fill_score);
        if (confidence < config_.min_detection_confidence) {
            continue;
        }

        PenDetection detection;
        detection.tip_image = {tip.x, tip.y};
        detection.tail_image = {tail.x, tail.y};
        detection.axis_image = {(tail.x - tip.x) / axis_length, (tail.y - tip.y) / axis_length};
        detection.confidence = confidence;
        detection.length_px = length;
        detection.width_px = component_width;
        detection.area_px = area;
        std::size_t position = 0;
        while (position < candidates.count && candidates.candidates[position].confidence >= confidence) {
            ++position;
        }
        if (position == candidates.candidates.size()) {
            continue;
        }
        const std::size_t next_count = std::min(candidates.count + 1, candidates.candidates.size());
        for (std::size_t index = next_count; index > position + 1; --index) {
            candidates.candidates[index - 1] = candidates.candidates[index - 2];
        }
        candidates.candidates[position] = detection;
        candidates.count = next_count;
    }
    return candidates;
}

}  // namespace drawremake
