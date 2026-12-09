#include "paper/edge_quad_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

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

float lineSeparation(const Line& first, const Line& second) {
    return std::max(std::hypot(first.a.x - second.a.x, first.a.y - second.a.y),
                    std::hypot(first.b.x - second.b.x, first.b.y - second.b.y));
}

float lineDisplacement(const Point2f& a, const Point2f& b, const Line& candidate) {
    return std::max(std::hypot(candidate.a.x - a.x, candidate.a.y - a.y),
                    std::hypot(candidate.b.x - b.x, candidate.b.y - b.y));
}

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

enum class EdgeCandidatePreference {
    Strongest,
    ClosestToPrevious,
};

// Deterministic consensus line fit of normal offset as a function of position along the side.
std::optional<Line> fitSide(const FramePacket& frame,
                            const Point2f& a,
                            const Point2f& b,
                            const EdgeQuadTrackerConfig& config,
                            const int radius_px,
                            float& support,
                            const EdgeCandidatePreference preference) {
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
        const int gradient_count = profile_size - kGradientSpan;
        std::array<float, 2 * kMaxRadius + 1> gradient{};
        for (int i = 0; i < gradient_count; ++i) {
            gradient[static_cast<std::size_t>(i)] =
                profile[static_cast<std::size_t>(i)] -
                profile[static_cast<std::size_t>(i + kGradientSpan)];
        }
        struct GradientPeak {
            float offset = 0.0F;
            float strength = 0.0F;
        };
        std::array<GradientPeak, 2 * kMaxRadius + 1> peaks{};
        int peak_count = 0;
        // Overlapping windows produce a short plateau around a sharp edge. Consolidate that local
        // maximum, not the whole above-threshold run: a broad inward shadow ramp can also exceed
        // the contrast threshold, but its response rises toward the physical paper boundary.
        constexpr float kPeakPlateauTolerance = 1.0F;
        for (int i = 0; i < gradient_count;) {
            if (gradient[static_cast<std::size_t>(i)] <= config.min_edge_contrast) {
                ++i;
                continue;
            }
            const float plateau_level = gradient[static_cast<std::size_t>(i)];
            int plateau_end = i;
            while (plateau_end + 1 < gradient_count &&
                   gradient[static_cast<std::size_t>(plateau_end + 1)] > config.min_edge_contrast &&
                   std::abs(gradient[static_cast<std::size_t>(plateau_end + 1)] - plateau_level) <=
                       kPeakPlateauTolerance) {
                ++plateau_end;
            }
            const float left = i == 0 ? -std::numeric_limits<float>::infinity()
                                      : gradient[static_cast<std::size_t>(i - 1)];
            const float right = plateau_end + 1 == gradient_count
                                    ? -std::numeric_limits<float>::infinity()
                                    : gradient[static_cast<std::size_t>(plateau_end + 1)];
            const bool is_local_maximum = plateau_level >= left - kPeakPlateauTolerance &&
                                          plateau_level >= right - kPeakPlateauTolerance &&
                                          (plateau_level > left + kPeakPlateauTolerance ||
                                           plateau_level > right + kPeakPlateauTolerance);
            if (!is_local_maximum) {
                i = plateau_end + 1;
                continue;
            }

            float weighted_offset = 0.0F;
            float total_weight = 0.0F;
            for (int peak = i; peak <= plateau_end; ++peak) {
                const float response = gradient[static_cast<std::size_t>(peak)];
                const float weight = response - config.min_edge_contrast;
                const float candidate_offset =
                    static_cast<float>(first + peak + kGradientSpan / 2);
                weighted_offset += candidate_offset * weight;
                total_weight += weight;
            }
            if (total_weight > 0.0F) {
                const GradientPeak candidate{weighted_offset / total_weight, plateau_level};
                // Minor response fluctuations can split one transition into nearby maxima. Merge
                // only maxima whose four-pixel windows still overlap; separated edges stay apart.
                if (peak_count > 0 &&
                    candidate.offset - peaks[static_cast<std::size_t>(peak_count - 1)].offset <
                        static_cast<float>(kGradientSpan)) {
                    GradientPeak& previous_peak = peaks[static_cast<std::size_t>(peak_count - 1)];
                    const float combined_strength = previous_peak.strength + candidate.strength;
                    previous_peak.offset =
                        (previous_peak.offset * previous_peak.strength +
                         candidate.offset * candidate.strength) /
                        combined_strength;
                    previous_peak.strength = std::max(previous_peak.strength, candidate.strength);
                } else {
                    peaks[static_cast<std::size_t>(peak_count++)] = candidate;
                }
            }
            i = plateau_end + 1;
        }

        int best = -1;
        float best_distance = static_cast<float>(radius + kGradientSpan + 1);
        for (int peak = 0; peak < peak_count; ++peak) {
            const GradientPeak& candidate = peaks[static_cast<std::size_t>(peak)];
            bool better = false;
            if (preference == EdgeCandidatePreference::Strongest) {
                better = best < 0 || candidate.strength > peaks[static_cast<std::size_t>(best)].strength;
            } else {
                const float distance = std::abs(candidate.offset);
                better = distance < best_distance - 1.0e-3F ||
                         (std::abs(distance - best_distance) <= 1.0e-3F &&
                          (best < 0 || candidate.strength > peaks[static_cast<std::size_t>(best)].strength));
            }
            if (better) {
                best = peak;
                best_distance = std::abs(candidate.offset);
            }
        }
        if (best >= 0) {
            position[static_cast<std::size_t>(count)] = t;
            // Use the response-weighted center of the consolidated peak. Unlike choosing one
            // window, this is stable when a sharp transition straddles adjacent samples.
            offset[static_cast<std::size_t>(count)] = peaks[static_cast<std::size_t>(best)].offset;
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

// A line is only allowed to replace a side if it actually separates the sheet from what is
// behind it: paper (bright) on the inside, background (dark) on the outside. Either search window
// can reach printed content inside the sheet - a ruled line, a logo, a table - and such a line
// has paper on BOTH sides, which is what distinguishes it from the physical edge.
//
// Measured: a printed line 34 px inside the sheet crossing the top edge survived the shadow that
// hid the real edge, the fit locked onto the print, and once the shadow lifted the real edge was
// ~40 px outside the close window while the print stayed inside it - so the top stayed 40 px off
// for every subsequent frame and every stroke was addressed against the wrong rectangle.
struct SheetBackgroundValidation {
    bool separates = false;
    bool has_unambiguous_background = false;
};

SheetBackgroundValidation validateSheetBackground(const FramePacket& frame,
                                                  const Point2f& a,
                                                  const Point2f& b,
                                                  const Line& line,
                                                  const float inset_px,
                                                  const float min_edge_contrast) {
    const float length = std::hypot(b.x - a.x, b.y - a.y);
    if (!(length > 16.0F)) {
        return {};
    }
    const Point2f normal{(b.y - a.y) / length, -(b.x - a.x) / length};  // outward
    const float line_length = std::hypot(line.b.x - line.a.x, line.b.y - line.a.y);
    if (!(line_length > 16.0F)) {
        return {};
    }
    // Probe a band on each side. A printed stroke is only a few px thick, so a single probe
    // distance can land inside it and make print look like an edge (measured: a 5 px rule gave
    // in=245 / out=5 with a 6 px inset, which is exactly what a real paper/desk step looks like).
    int separating_probes = 0;
    int unambiguous_probes = 0;
    int samples = 0;
    constexpr int kProbes = 12;
    constexpr int kDepths = 4;
    for (int index = 0; index < kProbes; ++index) {
        const float t = 0.15F + 0.70F * static_cast<float>(index) / static_cast<float>(kProbes - 1);
        const Point2f base{line.a.x + (line.b.x - line.a.x) * t, line.a.y + (line.b.y - line.a.y) * t};
        float inside_best = 0.0F;
        std::array<float, kDepths> outside_by_depth{};
        for (int depth = 1; depth <= kDepths; ++depth) {
            const float distance = inset_px * static_cast<float>(depth) / static_cast<float>(kDepths);
            inside_best = std::max(inside_best, bilinear(frame, base.x - normal.x * distance,
                                                         base.y - normal.y * distance));
            outside_by_depth[static_cast<std::size_t>(depth - 1)] =
                bilinear(frame, base.x + normal.x * distance, base.y + normal.y * distance);
        }
        // Validate the near side of the boundary. A printed rule returns to paper within a few
        // pixels, so it fails the second outward sample; a real edge can have a bright wall/object
        // farther behind a dark desk strip, and that unrelated region must not veto the boundary.
        const bool sustained_near_background =
            inside_best > outside_by_depth[0] + min_edge_contrast &&
            inside_best > outside_by_depth[1] + min_edge_contrast;
        // A thick printed rule also keeps the two near outward samples dark. What gives it away
        // is the far end of the short band returning to the same paper surface. A separate bright
        // object beyond a dark desk strip can produce a similar local number, so this is recorded
        // as ambiguity rather than used as a hard rejection.
        const float far_best = std::max(outside_by_depth[2], outside_by_depth[3]);
        const bool returns_to_paper = inside_best < far_best + min_edge_contrast;
        if (sustained_near_background) {
            ++separating_probes;
            if (!returns_to_paper) {
                ++unambiguous_probes;
            }
        }
        ++samples;
    }
    // The separation must be sustained along the side, not a mean produced by a few lucky probes.
    // Printed content is bounded by paper, so its outward probe becomes bright again and fails the
    // inside-minus-outside test even though its local gradient is strong. Use the configured
    // absolute contrast rather than a brightness ratio: on a light desk paper at 240 over desk at
    // 200 is a real 40-level step above the default floor of 35, but its ratio is only 1.20.
    SheetBackgroundValidation validation;
    validation.separates = samples > 0 && separating_probes * 2 >= samples;
    // One quarter of the side is enough to establish that a genuinely separate background exists.
    // Requiring more would reject the bright-surroundings case, where most probes see the object;
    // requiring none would call a closed printed rule a physical edge.
    validation.has_unambiguous_background = unambiguous_probes * 4 >= samples;
    return validation;
}

// Fit a side and admit only a line that is the physical paper/background transition. Strongest
// gradient is tried first because it is the least noise-sensitive under motion. When that line is
// print rather than the border, also try the edge candidate nearest the previous geometry: a
// static or slowly moving sheet normally has its real border there, while the high-contrast print
// is farther inside the page.
std::optional<Line> fitValidatedSide(const FramePacket& frame,
                                     const Point2f& a,
                                     const Point2f& b,
                                     const EdgeQuadTrackerConfig& config,
                                     const int radius_px,
                                     float& support,
                                     bool& unresolved_ambiguity) {
    support = 0.0F;
    unresolved_ambiguity = false;
    float strongest_support = 0.0F;
    const auto strongest = fitSide(frame, a, b, config, radius_px, strongest_support,
                                   EdgeCandidatePreference::Strongest);
    SheetBackgroundValidation strongest_validation;
    const bool strongest_usable = strongest.has_value() && strongest_support >= config.min_side_support;
    if (strongest_usable) {
        strongest_validation = validateSheetBackground(frame, a, b, *strongest, kSheetProbeInset,
                                                       config.min_edge_contrast);
        if (strongest_validation.separates && strongest_validation.has_unambiguous_background) {
            support = strongest_support;
            return strongest;
        }
    }

    float nearest_support = 0.0F;
    const auto nearest = fitSide(frame, a, b, config, radius_px, nearest_support,
                                 EdgeCandidatePreference::ClosestToPrevious);
    SheetBackgroundValidation nearest_validation;
    const bool nearest_usable = nearest.has_value() && nearest_support >= config.min_side_support;
    if (nearest_usable) {
        nearest_validation = validateSheetBackground(frame, a, b, *nearest, kSheetProbeInset,
                                                     config.min_edge_contrast);
        if (nearest_validation.separates && nearest_validation.has_unambiguous_background) {
            support = nearest_support;
            return nearest;
        }
    }

    // Both lines can have paper on one side and dark pixels on the other: the physical edge may
    // have a dark desk strip with a bright object farther outside, while a printed rule has paper
    // beyond the ink. Distinct ambiguous fits must not move the calibrated prior onto print. If
    // strongest and nearest agree on one consolidated gradient peak, though, they are one edge
    // measurement; overlapping windows around that edge must not turn it into a false conflict.
    if (nearest_usable && nearest_validation.separates) {
        const float distinct_line_px = std::max(1.0F, config.inlier_distance_px);
        const bool nearest_is_distinct_from_prior =
            lineDisplacement(a, b, *nearest) > distinct_line_px;
        const bool candidates_disagree = strongest_usable && strongest_validation.separates &&
                                         lineSeparation(*strongest, *nearest) > distinct_line_px;
        const bool candidates_agree_on_ambiguous_edge = strongest_usable &&
                                                        strongest_validation.separates &&
                                                        !candidates_disagree;
        if (candidates_disagree ||
            (!nearest_validation.has_unambiguous_background && nearest_is_distinct_from_prior &&
             !candidates_agree_on_ambiguous_edge)) {
            unresolved_ambiguity = true;
            return std::nullopt;
        }
        if (!nearest_is_distinct_from_prior || candidates_agree_on_ambiguous_edge) {
            support = nearest_support;
            return nearest;
        }
    }
    return std::nullopt;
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
            bool unresolved_ambiguity = false;
            for (std::size_t side = 0; side < 4; ++side) {
                const Point2f& a = fit.corners[side];
                const Point2f& b = fit.corners[(side + 1) % 4];
                float support = 0.0F;
                bool side_unresolved_ambiguity = false;
                auto line = fitValidatedSide(frame, a, b, config, radius_px, support,
                                             side_unresolved_ambiguity);
                // A side this window cannot corroborate still gets the wide window before its old
                // line is kept: rotation moves ONE side out of the close window at a time, and
                // keeping that line left the tracked quad frozen on the stale edge for as long as
                // the sheet stayed put (measured: a 30 px top-edge shift stayed at the old height
                // for every frame, in calibrated mode, with the sheet perfectly still).
                if (widen_missing && (!line.has_value() || support < config.min_side_support) &&
                    radius_px < kMaxRadius) {
                    float wide_support = 0.0F;
                    bool wide_unresolved_ambiguity = false;
                    const auto wide = fitValidatedSide(frame, a, b, config, kMaxRadius, wide_support,
                                                       wide_unresolved_ambiguity);
                    // Only accept it if it is the sheet/desk transition and not printed content
                    // inside the sheet; otherwise keep the calibrated line and stay degraded.
                    if (wide.has_value() && wide_support >= config.min_side_support) {
                        line = wide;
                        support = wide_support;
                        side_unresolved_ambiguity = false;
                    } else {
                        side_unresolved_ambiguity =
                            side_unresolved_ambiguity || wide_unresolved_ambiguity;
                    }
                }
                unresolved_ambiguity = unresolved_ambiguity || side_unresolved_ambiguity;
                if (line.has_value() && support >= config.min_side_support) {
                    lines[side] = *line;
                    ++supported;
                    total_support += support;
                } else {
                    lines[side] = {a, b};
                }
            }
            if (unresolved_ambiguity) {
                return std::nullopt;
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
