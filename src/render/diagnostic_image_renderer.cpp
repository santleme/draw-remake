#include "render/diagnostic_image_renderer.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

namespace drawremake {
namespace {

cv::Mat colorImage(const FramePacket& frame) {
    const int type = frame.format == PixelFormat::Gray8 ? CV_8UC1 : CV_8UC3;
    const cv::Mat view(frame.height, frame.width, type, const_cast<std::byte*>(frame.data()),
                       static_cast<std::size_t>(frame.stride_bytes));
    cv::Mat color;
    if (frame.format == PixelFormat::Bgr8) {
        color = view.clone();
    } else if (frame.format == PixelFormat::Rgb8) {
        cv::cvtColor(view, color, cv::COLOR_RGB2BGR);
    } else {
        cv::cvtColor(view, color, cv::COLOR_GRAY2BGR);
    }
    return color;
}

cv::Scalar contactColor(const ContactAssessment* contact) {
    if (contact == nullptr) {
        return {180.0, 180.0, 180.0};
    }
    switch (contact->state) {
        case ContactState::Touch:
            return {40.0, 180.0, 40.0};
        case ContactState::Hover:
            return {220.0, 160.0, 40.0};
        case ContactState::Uncertain:
            return {40.0, 200.0, 230.0};
    }
    return {180.0, 180.0, 180.0};
}

std::string contactLabel(const ContactAssessment* contact) {
    if (contact == nullptr) {
        return "contact: disabled";
    }
    std::ostringstream label;
    label << "contact: " << toString(contact->state) << " p=" << std::fixed << std::setprecision(2)
          << contact->touch_probability;
    return label.str();
}

cv::Point canvasPoint(const Point2f& normalized, const cv::Rect& area) {
    return {area.x + static_cast<int>(std::lround(normalized.x * static_cast<float>(area.width - 1))),
            area.y + static_cast<int>(std::lround(normalized.y * static_cast<float>(area.height - 1)))};
}

}  // namespace

DiagnosticImageRenderer::DiagnosticImageRenderer(DiagnosticImageRendererConfig config) : config_(std::move(config)) {
    if (config_.output_directory.empty()) {
        throw std::runtime_error("diagnostic renderer requires an output directory");
    }
    std::filesystem::create_directories(config_.output_directory);
    if (!std::filesystem::is_directory(config_.output_directory)) {
        throw std::runtime_error("diagnostic renderer output path is not a directory");
    }
}

void DiagnosticImageRenderer::render(const ReplayFrameSnapshot& snapshot) {
    ++frames_seen_;
    if (config_.frame_stride > 1 && (frames_seen_ - 1U) % static_cast<std::uint64_t>(config_.frame_stride) != 0U) {
        return;
    }

    cv::Mat source = colorImage(snapshot.frame);
    const double source_scale = static_cast<double>(config_.canvas_height) / static_cast<double>(std::max(1, source.rows));
    cv::resize(source, source, cv::Size(), source_scale, source_scale, cv::INTER_AREA);

    std::vector<cv::Point> paper_polygon;
    for (const auto& corner : snapshot.paper.corners_image) {
        paper_polygon.emplace_back(static_cast<int>(std::lround(corner.x * static_cast<float>(source_scale))),
                                   static_cast<int>(std::lround(corner.y * static_cast<float>(source_scale))));
    }
    if (paper_polygon.size() == 4) {
        cv::polylines(source, paper_polygon, true, cv::Scalar(60.0, 220.0, 60.0), 2, cv::LINE_AA);
    }
    if (snapshot.pen != nullptr && snapshot.pen->tip_image.has_value()) {
        cv::Point center(static_cast<int>(std::lround(snapshot.pen->tip_image->x * static_cast<float>(source_scale))),
                         static_cast<int>(std::lround(snapshot.pen->tip_image->y * static_cast<float>(source_scale))));
        const cv::Scalar color = contactColor(snapshot.contact);
        if (snapshot.pen->tip_visible) {
            cv::circle(source, center, 7, color, 2, cv::LINE_AA);
            cv::circle(source, center, 2, color, cv::FILLED, cv::LINE_AA);
        } else {
            cv::circle(source, center, 7, cv::Scalar(80.0, 80.0, 220.0), 1, cv::LINE_AA);
        }
    }
    cv::putText(source, contactLabel(snapshot.contact), cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.65,
                contactColor(snapshot.contact), 2, cv::LINE_AA);
    cv::putText(source, std::string("paper: ") + std::string(toString(snapshot.paper.status)), cv::Point(12, 55),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(230.0, 230.0, 230.0), 1, cv::LINE_AA);

    cv::Mat canvas(config_.canvas_height, config_.canvas_width, CV_8UC3, cv::Scalar(245.0, 245.0, 245.0));
    const cv::Rect paper_area(24, 24, config_.canvas_width - 48, config_.canvas_height - 72);
    cv::rectangle(canvas, paper_area, cv::Scalar(255.0, 255.0, 255.0), cv::FILLED);
    cv::rectangle(canvas, paper_area, cv::Scalar(120.0, 120.0, 120.0), 1);

    if (snapshot.ink != nullptr) {
        for (const auto& stroke : snapshot.ink->strokes()) {
            if (stroke.points.size() == 1U) {
                cv::circle(canvas, canvasPoint(stroke.points.front().position_normalized, paper_area), 2,
                           cv::Scalar(25.0, 25.0, 25.0), cv::FILLED, cv::LINE_AA);
                continue;
            }
            for (std::size_t index = 1; index < stroke.points.size(); ++index) {
                cv::line(canvas, canvasPoint(stroke.points[index - 1U].position_normalized, paper_area),
                         canvasPoint(stroke.points[index].position_normalized, paper_area), cv::Scalar(25.0, 25.0, 25.0), 2,
                         cv::LINE_AA);
            }
        }
    }
    if (snapshot.pen != nullptr && snapshot.pen->tip_normalized.has_value()) {
        const auto center = canvasPoint(*snapshot.pen->tip_normalized, paper_area);
        cv::circle(canvas, center, 6, contactColor(snapshot.contact), snapshot.pen->tip_visible ? 2 : 1, cv::LINE_AA);
    }
    std::ostringstream sequence_label;
    sequence_label << "seq " << snapshot.frame.sequence;
    cv::putText(canvas, sequence_label.str(), cv::Point(24, config_.canvas_height - 18), cv::FONT_HERSHEY_SIMPLEX,
                0.55, cv::Scalar(90.0, 90.0, 90.0), 1, cv::LINE_AA);

    cv::Mat composite;
    cv::hconcat(source, canvas, composite);
    std::ostringstream filename;
    filename << "frame_" << std::setw(6) << std::setfill('0') << snapshot.frame.sequence << ".png";
    if (!cv::imwrite((config_.output_directory / filename.str()).string(), composite)) {
        throw std::runtime_error("failed to write diagnostic frame");
    }
    ++frames_written_;
}

// The sheet region of one committed block, seen from straight above: the frame is warped through the
// paper homography, so the crop has no perspective and carries whatever is in front of the paper right now.
std::string saveRectifiedCrop(const std::string& directory, const StrokeCommitEvent& commit,
                              const ReplayFrameSnapshot& snapshot) {
    if (!snapshot.paper.image_to_normalized.has_value()) {
        return {};
    }
    const auto to_image = snapshot.paper.image_to_normalized->inverted();
    if (!to_image.has_value()) {
        return {};
    }
    constexpr float kPad = 0.02F;
    const auto& b = commit.bbox_normalized;
    const float x1 = std::max(0.0F, b.x1 - kPad), y1 = std::max(0.0F, b.y1 - kPad);
    const float x2 = std::min(1.0F, b.x2 + kPad), y2 = std::min(1.0F, b.y2 + kPad);
    const auto& c = snapshot.paper.corners_image;  // TL TR BR BL: output size follows the sheet's own proportions
    const auto length = [](const Point2f& a, const Point2f& d) { return std::hypot(a.x - d.x, a.y - d.y); };
    const int width = std::max(16, static_cast<int>((x2 - x1) * 0.5F * (length(c[0], c[1]) + length(c[3], c[2]))));
    const int height = std::max(16, static_cast<int>((y2 - y1) * 0.5F * (length(c[0], c[3]) + length(c[1], c[2]))));
    const Point2f corners[4] = {{x1, y1}, {x2, y1}, {x2, y2}, {x1, y2}};
    std::vector<cv::Point2f> source;
    const std::vector<cv::Point2f> target{{0, 0}, {static_cast<float>(width), 0},
                                            {static_cast<float>(width), static_cast<float>(height)}, {0, static_cast<float>(height)}};
    for (const auto& corner : corners) {
        const auto p = to_image->apply(corner);
        source.emplace_back(p.x, p.y);
    }
    const cv::Mat bgr = colorImage(snapshot.frame);
    cv::Mat crop;
    cv::warpPerspective(bgr, crop, cv::getPerspectiveTransform(source, target), cv::Size(width, height), cv::INTER_AREA);
    const std::string path = directory + "/commit_" + std::to_string(commit.commit_id) + ".png";
    return cv::imwrite(path, crop) ? path : std::string{};
}

}  // namespace drawremake
