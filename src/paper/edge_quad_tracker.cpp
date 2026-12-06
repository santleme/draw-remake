#include "paper/edge_quad_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace drawremake {
namespace {

constexpr int kSamples = 48;
constexpr int kMaxRadius = 48;
constexpr int kGradientSpan = 4;
// How far to either side of a candidate edge the paper/background check probes. Must clear the
// thickness of a printed stroke (a few px, widened by blur) so both probes land on paper when the
// line is print, and on paper/desk when it is the real edge.
constexpr float kSheetProbeInset = 14.0F;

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
                            const int radius_px,
                            float& support) {
    support = 0.0F;
    const float length = std::hypot(b.x - a.x, b.y - a.y);
    if (!(length > 16.0F)) {
        return std::nullopt;
    }
    const Point2f normal{(b.y - a.y) / length, -(b.x - a.x) / length};  // outward
    const int radius = std::clamp(radius_px, 4, kMaxRadius);

    std::array<float, kSamples> position{};
    std::array<float, kSamples> offset{};
    int count = 0;
    // The profile must span the same distance on BOTH sides of the guess. It used to start
    // `kGradientSpan` px further out on the inner side, so tracking worked in one rotation
    // direction and found nothing in the other - an asymmetry that only shows up once the sheet
    // actually moves (calibrated drifting scenes move by a pixel or two and never exposed it).
    std::array<float, 2 * kMaxRadius + 1> profile{};
    const int first = -radius;
    const int profile_size = 2 * radius + 1;
    for (int sample = 0; sample < kSamples; ++sample) {
        const float t = 0.04F + 0.92F * static_cast<float>(sample) / static_cast<float>(kSamples - 1);
        const Point2f base{a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t};
        for (int i = 0; i < profile_size; ++i) {
            const float distance = static_cast<float>(first + i);
            profile[static_cast<std::size_t>(i)] =
                bilinear(frame, base.x + normal.x * distance, base.y + normal.y * distance);
        }
        // A gradient needs kGradientSpan samples after the edge, so the usable offsets are
        // [first, first + profile_size - kGradientSpan].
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
            // Centre of the gradient span, not its start: the calibrated path relies on
            // sub-pixel accuracy and biasing every offset by half the span shifted every refined
            // corner by ~3 px.
            offset[static_cast<std::size_t>(count)] = static_cast<float>(first + best + kGradientSpan / 2);
            ++count;
        }
    }

    if (count < 8) {
        return std::nullopt;
    }

    // Robust line fit. The samples are a clean straight line except where a hand, the pen or a
    // shadow hides part of the side: there the gradient latches onto the occluder's own edge and
    // the samples jump sideways by a large, constant amount. Least squares - even Huber-weighted -
    // is dragged by that step, because the contaminated samples are a contiguous run and can be
    // nearly half the side. So pick the largest consistent run first, then fit only its samples.
    //
    // Hypotheses come from sample pairs that are at least a third of the side apart: two nearby
    // samples give a line whose slope is determined by a few pixels of noise, and such degenerate
    // hypotheses out-scored the real edge before.
    constexpr int kMinInliers = 10;
    const int min_index_gap = std::max(1, count / 3);
    int best_inliers = 0;
    float best_slope = 0.0F;
    float best_intercept = 0.0F;
    for (int i = 0; i < count; ++i) {
        for (int j = i + min_index_gap; j < count; ++j) {
            const float dx = position[static_cast<std::size_t>(j)] - position[static_cast<std::size_t>(i)];
            if (dx < 1.0e-3F) {
                continue;
            }
            const float slope = (offset[static_cast<std::size_t>(j)] - offset[static_cast<std::size_t>(i)]) / dx;
            const float intercept = offset[static_cast<std::size_t>(i)] - slope * position[static_cast<std::size_t>(i)];
            int inliers = 0;
            for (int k = 0; k < count; ++k) {
                if (std::abs(offset[static_cast<std::size_t>(k)] -
                             (slope * position[static_cast<std::size_t>(k)] + intercept)) <
                    config.inlier_distance_px) {
                    ++inliers;
                }
            }
            if (inliers > best_inliers) {
                best_inliers = inliers;
                best_slope = slope;
                best_intercept = intercept;
            }
        }
    }
    if (best_inliers < kMinInliers) {
        return std::nullopt;
    }
    // Least squares over the winning consensus only, so the answer is not quantised to a pair.
    float sum_n = 0.0F;
    float sum_t = 0.0F;
    float sum_o = 0.0F;
    float sum_tt = 0.0F;
    float sum_to = 0.0F;
    for (int k = 0; k < count; ++k) {
        if (std::abs(offset[static_cast<std::size_t>(k)] -
                     (best_slope * position[static_cast<std::size_t>(k)] + best_intercept)) >=
            config.inlier_distance_px) {
            continue;
        }
        sum_n += 1.0F;
        sum_t += position[static_cast<std::size_t>(k)];
        sum_o += offset[static_cast<std::size_t>(k)];
        sum_tt += position[static_cast<std::size_t>(k)] * position[static_cast<std::size_t>(k)];
        sum_to += position[static_cast<std::size_t>(k)] * offset[static_cast<std::size_t>(k)];
    }
    const float denominator = sum_n * sum_tt - sum_t * sum_t;
    const float slope = std::abs(denominator) < 1.0e-6F
                            ? 0.0F
                            : (sum_n * sum_to - sum_t * sum_o) / denominator;
    const float intercept = (sum_o - slope * sum_t) / sum_n;
    // No slope guard here on purpose. A side whose edge has moved by a different amount at each
    // end - exactly what a rotated sheet produces - is fitted by a legitimately steep line
    // (about 38 px across a side for a 10 degree turn). The old 16.0 guard rejected precisely
    // those fits, so tracking only worked when the sheet barely moved. Support is the real
    // signal: a side with no consistent evidence scores far below min_side_support and is
    // dropped by the caller.

    float n = 0.0F;
    for (std::size_t k = 0; k < static_cast<std::size_t>(count); ++k) {
        n += std::abs(offset[k] - (slope * position[k] + intercept)) < config.inlier_distance_px ? 1.0F : 0.0F;
    }
    if (n < 10.0F) {
        return std::nullopt;
    }
    support = n / static_cast<float>(kSamples);
    return Line{{a.x + normal.x * intercept, a.y + normal.y * intercept},
                {b.x + normal.x * (intercept + slope), b.y + normal.y * (intercept + slope)}};
}

// A line found in the WIDE window is only allowed to replace a side if it actually separates the
// sheet from what is behind it: paper (bright) on the inside, background (dark) on the outside.
// The wide window reaches printed content inside the sheet - a ruled line, a logo, a table - and
// such a line has paper on BOTH sides, which is what distinguishes it from the physical edge.
//
// Measured: a printed line 34 px inside the sheet crossing the top edge survived the shadow that
// hid the real edge, the fit locked onto the print, and once the shadow lifted the real edge was
// ~40 px outside the close window while the print stayed inside it - so the top stayed 40 px off
// for every subsequent frame and every stroke was addressed against the wrong rectangle.
bool separatesSheetFromBackground(const FramePacket& frame, const Point2f& a, const Point2f& b, const Line& line,
                                  const float inset_px) {
    const float length = std::hypot(b.x - a.x, b.y - a.y);
    if (!(length > 16.0F)) {
        return false;
    }
    const Point2f normal{(b.y - a.y) / length, -(b.x - a.x) / length};  // outward
    const float line_length = std::hypot(line.b.x - line.a.x, line.b.y - line.a.y);
    if (!(line_length > 16.0F)) {
        return false;
    }
    // Probe a band on each side and take the BRIGHTEST sample, not the mean at one distance: a
    // printed stroke is only a few px thick, so a single probe distance can land inside it and make
    // print look like an edge (measured: a 5 px rule gave in=245 / out=5 with a 6 px inset, which
    // is exactly what a real paper/desk step looks like).
    float inside_sum = 0.0F;
    float outside_sum = 0.0F;
    int samples = 0;
    constexpr int kProbes = 12;
    constexpr int kDepths = 4;
    for (int index = 0; index < kProbes; ++index) {
        const float t = 0.15F + 0.70F * static_cast<float>(index) / static_cast<float>(kProbes - 1);
        const Point2f base{line.a.x + (line.b.x - line.a.x) * t, line.a.y + (line.b.y - line.a.y) * t};
        float inside_best = 0.0F;
        float outside_best = 0.0F;
        for (int depth = 1; depth <= kDepths; ++depth) {
            const float distance = inset_px * static_cast<float>(depth) / static_cast<float>(kDepths);
            inside_best = std::max(inside_best, bilinear(frame, base.x - normal.x * distance,
                                                         base.y - normal.y * distance));
            outside_best = std::max(outside_best, bilinear(frame, base.x + normal.x * distance,
                                                           base.y + normal.y * distance));
        }
        inside_sum += inside_best;
        outside_sum += outside_best;
        ++samples;
    }
    if (samples == 0) {
        return false;
    }
    const float mean_inside = inside_sum / static_cast<float>(samples);
    const float mean_outside = outside_sum / static_cast<float>(samples);
    const float contrast = mean_inside - mean_outside;
    // Paper is brighter than a desk by a wide margin even in poor light, and the step is what
    // separates a sheet border from printed content inside the sheet.
    if (contrast <= 30.0F) {
        return false;
    }
    // The contrast alone is not enough: a dark printed rule also has a 200+ step where it meets the
    // paper, just in the other direction. Paper is brighter than the desk, so the INSIDE of a real
    // border is brighter than the outside - that is what rules out a printed line, and it needs no
    // absolute floor. A fixed "inside > 90" used to do this job and quietly dropped a real border
    // under low exposure: with paper at 85 and desk at 25 the step is 60, well past the contrast
    // minimum, yet the border failed validation and the calibrated tracker kept the previous line
    // forever (top stuck at y=101 against a true 70, confidence pinned at 0.75).
    constexpr float kMinimumInsideOutsideRatio = 1.25F;
    constexpr float kMinimumInsideOverOutside = 12.0F;
    return mean_inside > std::max(mean_outside * kMinimumInsideOutsideRatio,
                                  mean_outside + kMinimumInsideOverOutside);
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
    // Two-pass search. The wide window (config.search_radius_px) is what makes a rotated side
    // trackable: rotation moves a side's ends by ~(side/2)*sin(theta), so a narrow window truncates
    // exactly the samples that leave the window first. But a wide window also reaches printed
    // content INSIDE the sheet - a border, a ruled frame, a heavy logo - and that content usually
    // has more contrast than the sheet-to-desk step, so "pick the strongest gradient" latches onto
    // it and silently shifts the page mapping by the inset distance even when the sheet is still.
    //
    // So: try the close window first and accept it when the physical edge is corroborated; only a
    // side with no coherent close fit gets the wide recovery window. A static sheet is then
    // anchored by the edge it was calibrated on, while a rotating one still recovers.
    // One refinement pass over the four sides. Sides that the given window cannot corroborate keep
    // their previous line - but only so the OTHER sides can still refine; a caller that sees fewer
    // than four corroborated sides knows the quad is not fully measured (see EdgeQuadFit).
    const auto solve = [&](const int radius_px, const bool widen_missing) -> std::optional<EdgeQuadFit> {
        EdgeQuadFit fit{previous, 0.0F};
        for (int iteration = 0; iteration < std::max(1, config.iterations); ++iteration) {
            std::array<Line, 4> lines{};
            int supported = 0;
            float total_support = 0.0F;
            for (std::size_t side = 0; side < 4; ++side) {
                const Point2f& a = fit.corners[side];
                const Point2f& b = fit.corners[(side + 1) % 4];
                float support = 0.0F;
                auto line = fitSide(frame, a, b, config, radius_px, support);
                // A side this window cannot corroborate still gets the wide window before its old
                // line is kept: rotation moves ONE side out of the close window at a time, and
                // keeping that line left the tracked quad frozen on the stale edge for as long as
                // the sheet stayed put (measured: a 30 px top-edge shift stayed at the old height
                // for every frame, in calibrated mode, with the sheet perfectly still).
                if (widen_missing && (!line.has_value() || support < config.min_side_support) &&
                    radius_px < kMaxRadius) {
                    float wide_support = 0.0F;
                    const auto wide = fitSide(frame, a, b, config, kMaxRadius, wide_support);
                    // Only accept it if it is the sheet/desk transition and not printed content
                    // inside the sheet; otherwise keep the calibrated line and stay degraded.
                    if (wide.has_value() && wide_support >= config.min_side_support &&
                        separatesSheetFromBackground(frame, a, b, *wide, kSheetProbeInset)) {
                        line = wide;
                        support = wide_support;
                    }
                }
                if (line.has_value() && support >= config.min_side_support) {
                    lines[side] = *line;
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
                if (!point.has_value() ||
                    std::hypot(point->x - previous[corner].x, point->y - previous[corner].y) >
                        config.max_corner_step_px) {
                    return std::nullopt;
                }
                refined[corner] = *point;
            }
            fit = {refined, total_support / 4.0F, supported};
        }
        return fit;
    };

    // Close window first, so a static sheet is anchored by the edge it was calibrated on rather
    // than by printed content inside it. The close pass already retries a side it cannot
    // corroborate in the wide window, so if it produced anything usable it has done all the
    // widening that is safe.
    //
    // Returning the close-window fit even when it has three corroborated sides is load-bearing: a
    // global wide pass re-fit the sides that WERE corroborated, and with an occluded side those
    // three sides are wide open to high-contrast printed content inside the sheet. Measured with a
    // U-shaped printed border inset 40 px and a shadow over the top edge: the global pass replaced
    // left/right/bottom with the print (203/437/337 against a true 160/480/380) and stayed there
    // for every frame after the shadow was removed, so the strokes were addressed to the inside of
    // the U. A three-sided fit keeps those sides on the edge the sheet was calibrated on.
    if (const auto close = solve(config.search_radius_px / 2, true); close.has_value()) {
        return close;
    }
    // Nothing in the close window at all (the whole quad moved, e.g. a fast slide): only then is a
    // global wide pass the right tool.
    return solve(config.search_radius_px, false);
}

}  // namespace drawremake
