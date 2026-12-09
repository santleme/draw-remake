#include "paper/edge_quad_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace drawremake {
namespace {

constexpr int kSamples = 48;
constexpr int kMaxRadius = 48;
constexpr int kGradientSpan = 4;

struct Line {
    Point2f a{};
    Point2f b{};
};

float luma(const FramePacket& frame, const int x, const int y) {
    const auto* pixel = frame.data() + static_cast<std::ptrdiff_t>(y) * frame.stride_bytes +
                        static_cast<std::ptrdiff_t>(x) * bytesPerPixel(frame.format);
    const auto channel = [pixel](const int i) { return static_cast<float>(std::to_integer<int>(pixel[i])); };
    if (frame.format == PixelFormat::Gray8) {
        return channel(0);
    }
    const bool bgr = frame.format == PixelFormat::Bgr8;
    return 0.299F * channel(bgr ? 2 : 0) + 0.587F * channel(1) + 0.114F * channel(bgr ? 0 : 2);
}

float bilinear(const FramePacket& frame, float x, float y) {
    x = std::clamp(x, 0.0F, static_cast<float>(frame.width - 1));
    y = std::clamp(y, 0.0F, static_cast<float>(frame.height - 1));
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const int x1 = std::min(x0 + 1, frame.width - 1);
    const int y1 = std::min(y0 + 1, frame.height - 1);
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);
    const float top = luma(frame, x0, y0) * (1.0F - fx) + luma(frame, x1, y0) * fx;
    const float bottom = luma(frame, x0, y1) * (1.0F - fx) + luma(frame, x1, y1) * fx;
    return top * (1.0F - fy) + bottom * fy;
}

// Deterministic consensus line fit of normal offset as a function of position along the side.
std::optional<Line> fitSide(const FramePacket& frame,
                            const Point2f& a,
                            const Point2f& b,
                            const EdgeQuadTrackerConfig& config,
                            float& support) {
    support = 0.0F;
    const float length = std::hypot(b.x - a.x, b.y - a.y);
    if (!(length > 16.0F)) {
        return std::nullopt;
    }
    const Point2f normal{(b.y - a.y) / length, -(b.x - a.x) / length};  // outward
    const int radius = std::clamp(config.search_radius_px, 4, kMaxRadius);

    std::array<float, kSamples> position{};
    std::array<float, kSamples> offset{};
    int count = 0;
    std::array<float, 2 * kMaxRadius + 1 + kGradientSpan + 2> profile{};
    const int first = -radius - 2;
    const int profile_size = 2 * radius + 1 + kGradientSpan;
    for (int sample = 0; sample < kSamples; ++sample) {
        const float t = 0.04F + 0.92F * static_cast<float>(sample) / static_cast<float>(kSamples - 1);
        const Point2f base{a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t};
        for (int i = 0; i < profile_size; ++i) {
            const float distance = static_cast<float>(first + i);
            profile[static_cast<std::size_t>(i)] =
                bilinear(frame, base.x + normal.x * distance, base.y + normal.y * distance);
        }
        float best_drop = config.min_edge_contrast;
        int best = -1;
        for (int i = 0; i + kGradientSpan < profile_size; ++i) {
            const float drop = profile[static_cast<std::size_t>(i)] - profile[static_cast<std::size_t>(i + kGradientSpan)];
            if (drop > best_drop) {
                best_drop = drop;
                best = i;
            }
        }
        if (best >= 0) {
            position[static_cast<std::size_t>(count)] = t;
            offset[static_cast<std::size_t>(count)] = static_cast<float>(first + best + kGradientSpan / 2);
            ++count;
        }
    }

    float best_score = -1.0e9F;
    float best_slope = 0.0F;
    float best_intercept = 0.0F;
    for (int i = 0; i < count; i += 2) {
        for (int j = i + 6; j < count; j += 3) {
            const auto ui = static_cast<std::size_t>(i);
            const auto uj = static_cast<std::size_t>(j);
            const float slope = (offset[uj] - offset[ui]) / (position[uj] - position[ui]);
            if (std::abs(slope) > 16.0F) {
                continue;
            }
            const float intercept = offset[ui] - slope * position[ui];
            int inliers = 0;
            for (std::size_t k = 0; k < static_cast<std::size_t>(count); ++k) {
                inliers += std::abs(offset[k] - (slope * position[k] + intercept)) < config.inlier_distance_px ? 1 : 0;
            }
            // Prefer the candidate closest to the previous side when consensus ties.
            const float score = static_cast<float>(inliers) - 0.02F * std::abs(intercept + 0.5F * slope);
            if (score > best_score) {
                best_score = score;
                best_slope = slope;
                best_intercept = intercept;
            }
        }
    }

    float n = 0.0F;
    float sum_t = 0.0F;
    float sum_o = 0.0F;
    float sum_tt = 0.0F;
    float sum_to = 0.0F;
    for (std::size_t k = 0; k < static_cast<std::size_t>(count); ++k) {
        if (std::abs(offset[k] - (best_slope * position[k] + best_intercept)) < config.inlier_distance_px) {
            n += 1.0F;
            sum_t += position[k];
            sum_o += offset[k];
            sum_tt += position[k] * position[k];
            sum_to += position[k] * offset[k];
        }
    }
    const float denominator = n * sum_tt - sum_t * sum_t;
    if (n < 10.0F || std::abs(denominator) < 1.0e-6F) {
        return std::nullopt;
    }
    const float slope = (n * sum_to - sum_t * sum_o) / denominator;
    const float intercept = (sum_o - slope * sum_t) / n;
    support = n / static_cast<float>(kSamples);
    return Line{{a.x + normal.x * intercept, a.y + normal.y * intercept},
                {b.x + normal.x * (intercept + slope), b.y + normal.y * (intercept + slope)}};
}

std::optional<Point2f> intersect(const Line& first, const Line& second) {
    const Point2f r{first.b.x - first.a.x, first.b.y - first.a.y};
    const Point2f s{second.b.x - second.a.x, second.b.y - second.a.y};
    const float denominator = r.x * s.y - r.y * s.x;
    if (std::abs(denominator) < 1.0e-3F) {
        return std::nullopt;
    }
    const float t = ((second.a.x - first.a.x) * s.y - (second.a.y - first.a.y) * s.x) / denominator;
    return Point2f{first.a.x + t * r.x, first.a.y + t * r.y};
}

}  // namespace

std::optional<EdgeQuadFit> trackQuadEdges(const FramePacket& frame,
                                          const Quad& previous,
                                          const EdgeQuadTrackerConfig& config) {
    if (!frame.isValid()) {
        return std::nullopt;
    }
    EdgeQuadFit fit{previous, 0.0F};
    for (int iteration = 0; iteration < std::max(1, config.iterations); ++iteration) {
        std::array<Line, 4> lines{};
        std::array<bool, 4> supported_sides{};
        int supported = 0;
        float total_support = 0.0F;
        for (std::size_t side = 0; side < 4; ++side) {
            const Point2f& a = fit.corners[side];
            const Point2f& b = fit.corners[(side + 1) % 4];
            float support = 0.0F;
            const auto line = fitSide(frame, a, b, config, support);
            if (line.has_value() && support >= config.min_side_support) {
                lines[side] = *line;
                supported_sides[side] = true;
                ++supported;
                total_support += support;
            } else {
                lines[side] = {a, b};
            }
        }
        if (supported < 3) {
            return std::nullopt;
        }
        Quad refined{};
        for (std::size_t corner = 0; corner < 4; ++corner) {
            const auto point = intersect(lines[(corner + 3) % 4], lines[corner]);
            if (!point.has_value() || std::hypot(point->x - previous[corner].x, point->y - previous[corner].y) >
                                          config.max_corner_step_px) {
                return std::nullopt;
            }
            refined[corner] = *point;
        }
        fit = {refined, total_support / static_cast<float>(supported), supported_sides};
    }
    return fit;
}

}  // namespace drawremake
