#include "paper/paper_tracker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <utility>
#include <vector>

#include "core/corner_ordering.hpp"
#include "core/frame_view.hpp"

namespace drawremake {
namespace {

// Bright, low-chroma pixels keep white paper separate from skin and wood in color frames.
constexpr int kPaperSaturationMax = 40;
constexpr int kPaperValueMin = 145;
constexpr float kStableReacquisitionCornerDistancePx = 8.0F;

struct Detection {
    Quad corners{};
    double area_fraction = 0.0;
    double solidity = 0.0;
    bool rectangle_fallback = false;
};

Quad normalizedPaperCorners() {
    return {{{0.0F, 0.0F}, {1.0F, 0.0F}, {1.0F, 1.0F}, {0.0F, 1.0F}}};
}

// True when a contour essentially traces the frame border. This is the signature of a
// segmentation failure - thresholding a featureless frame yields the whole image - as opposed to a
// real sheet that merely fills the picture: a sheet against the edges still has corners and long
// sides that live strictly inside the border.
//
// Measured on the contour itself rather than on the candidate area on purpose: an area ceiling
// cannot tell "the frame" from "a sheet framed tightly", and rejecting by area used to make the
// common close-up framing produce no homography at all.
// Mean angle each corner has to travel around the quad centre, signed and wrapped to (-pi, pi],
// so a small rotation is measured as a small number instead of jumping by 2*pi at the seam.
double quadRotationBetween(const Quad& from, const Quad& to) {
    Point2f from_centre{0.0F, 0.0F};
    Point2f to_centre{0.0F, 0.0F};
    for (std::size_t index = 0; index < from.size(); ++index) {
        from_centre.x += from[index].x / static_cast<float>(from.size());
        from_centre.y += from[index].y / static_cast<float>(from.size());
        to_centre.x += to[index].x / static_cast<float>(to.size());
        to_centre.y += to[index].y / static_cast<float>(to.size());
    }
    double total = 0.0;
    for (std::size_t index = 0; index < from.size(); ++index) {
        const double from_angle =
            std::atan2(static_cast<double>(from[index].y - from_centre.y), static_cast<double>(from[index].x - from_centre.x));
        const double to_angle =
            std::atan2(static_cast<double>(to[index].y - to_centre.y), static_cast<double>(to[index].x - to_centre.x));
        total += std::remainder(to_angle - from_angle, 2.0 * 3.14159265358979323846);
    }
    return total / static_cast<double>(from.size());
}

// A contour that touches the frame border may do so because the sheet really runs off the picture,
// or because the downscale + blur + morphological CLOSE bridged a narrow margin. The mask cannot
// tell the two apart; the ORIGINAL image can. For each span of a border that the contour touches,
// look in the original image for a sheet/background transition just inside that border.
//
// The answer is per-side on purpose. A sheet can be close to one border (margin bridged, real
// transition present) and genuinely cut on the opposite one (no transition at all), and accepting
// the contour as soon as any side showed a transition let the whole fragment through as if it were
// the whole page.

// Original-resolution evidence used only when a contour touches the frame border.
struct OriginalValidationImages {
    cv::Mat gray;
    cv::Mat hsv;
};

// One run of contour points that sits on the same frame border.
struct BorderContact {
    int edge = 0;              // 0 left, 1 top, 2 right, 3 bottom
    int from_px = 0;           // extent along the border, in the same units as the contour
    int to_px = 0;
};

// Does one inward-looking intensity profile cross from the background class to the paper class?
// The frame edge itself must start as background: once the sheet is
// cropped, shading or print inside the sheet can produce the same magnitude of gradient, but it
// does not prove that the camera can see the physical border.
bool profileShowsBackgroundToPaperStep(const std::vector<double>& profile,
                                       const std::vector<std::uint8_t>& paper_profile,
                                       const std::vector<std::uint8_t>& saturated_profile,
                                       bool& saturated_background_only) {
    saturated_background_only = false;
    if (profile.size() < 5 || paper_profile.size() != profile.size() ||
        (!saturated_profile.empty() && saturated_profile.size() != profile.size())) {
        return false;
    }
    const int band = static_cast<int>(profile.size()) - 1;

    // Anchor the outside class at the frame edge, not just immediately before whatever gradient
    // was found. Without this, a dark printed rule inside a cropped sheet can impersonate the desk.
    // A soft physical margin can make one boundary pixel cross the paper cutoff. Reject only
    // when both frame-edge samples are already paper; the aggregate vote below decides mixed cases.
    if (paper_profile[0] != 0 && paper_profile[1] != 0) {
        return false;
    }
    // A mixed class at the frame edge is acceptable only when brightness continues inward. A
    // paper-to-dark-to-paper dip is the signature of a printed rule on an already cropped sheet;
    // counting its first paper pixel in a tied outside vote would invent a visible margin.
    if (paper_profile[0] != 0 && paper_profile[1] == 0 &&
        profile[1] + 3.0 < profile[0]) {
        return false;
    }

    // Locate the positive (background -> paper) rise before choosing endpoint samples. Fixed
    // endpoint averages straddle very narrow margins: at a two-pixel margin the third "outside"
    // pixel is already paper and dilutes the background estimate.
    double largest_rise = 0.0;
    int peak = -1;
    for (int index = 0; index < band; ++index) {
        const double rise = profile[static_cast<std::size_t>(index + 1)] -
                            profile[static_cast<std::size_t>(index)];
        if (rise > largest_rise) {
            largest_rise = rise;
            peak = index;
        }
    }
    if (peak < 0 || largest_rise < 3.0) {
        return false;
    }
    const double rise_floor = std::max(1.5, largest_rise * 0.25);
    int first_rise = peak;
    while (first_rise > 0 &&
           profile[static_cast<std::size_t>(first_rise)] -
                   profile[static_cast<std::size_t>(first_rise - 1)] >=
               rise_floor) {
        --first_rise;
    }
    int last_rise = peak;
    while (last_rise + 1 < band &&
           profile[static_cast<std::size_t>(last_rise + 2)] -
                   profile[static_cast<std::size_t>(last_rise + 1)] >=
               rise_floor) {
        ++last_rise;
    }

    // The first positive difference starts after first_rise, so samples through first_rise are on
    // the outer side. Samples from last_rise+1 onward are on the inner side. Require the two outer
    // pixels a real two-pixel margin provides, plus a small inner plateau.
    if (first_rise < 1 || last_rise + 3 > band) {
        return false;
    }
    double outside_sum = 0.0;
    int outside_count = 0;
    int outside_paper = 0;
    int outside_saturated_background = 0;
    for (int index = std::max(0, first_rise - 2); index <= first_rise; ++index) {
        outside_sum += profile[static_cast<std::size_t>(index)];
        outside_paper += paper_profile[static_cast<std::size_t>(index)] != 0 ? 1 : 0;
        if (!saturated_profile.empty() && paper_profile[static_cast<std::size_t>(index)] == 0 &&
            saturated_profile[static_cast<std::size_t>(index)] != 0) {
            ++outside_saturated_background;
        }
        ++outside_count;
    }
    double inside_sum = 0.0;
    int inside_count = 0;
    int inside_paper = 0;
    for (int index = last_rise + 1; index <= std::min(band, last_rise + 3); ++index) {
        inside_sum += profile[static_cast<std::size_t>(index)];
        inside_paper += paper_profile[static_cast<std::size_t>(index)] != 0 ? 1 : 0;
        ++inside_count;
    }
    const double outside_mean = outside_sum / static_cast<double>(outside_count);
    const double inside_mean = inside_sum / static_cast<double>(inside_count);

    // Blur distributes the physical step over several pixels, so adjacent-pixel slope alone is the
    // wrong measurement. A separated positive difference captures the same coherent step without
    // accepting the opposite sign of illumination inside a cropped sheet.
    const int separation = std::clamp((band + 3) / 4, 1, 6);
    double biggest_positive_separated = 0.0;
    for (int start = 0; start + separation <= band; ++start) {
        biggest_positive_separated =
            std::max(biggest_positive_separated,
                     profile[static_cast<std::size_t>(start + separation)] -
                         profile[static_cast<std::size_t>(start)]);
    }
    // Twenty levels is the same minimum dynamic range below which detection refuses the frame at
    // all. It is a coherence floor, not an exposure assumption: the threshold itself adapts with
    // Otsu, so low-exposure and light-desk scenes are evaluated by class membership rather than by
    // absolute brightness or a brightness ratio.
    constexpr double kMinimumCoherentStep = 20.0;
    const bool outside_is_background = outside_paper * 2 <= outside_count;
    const bool inside_is_paper = inside_paper * 2 >= inside_count;
    saturated_background_only = outside_saturated_background * 2 >= outside_count;
    return outside_is_background && inside_is_paper &&
           inside_mean - outside_mean >= kMinimumCoherentStep &&
           biggest_positive_separated >= kMinimumCoherentStep;
}

int circularHueDistance(const int first, const int second) {
    const int direct = std::abs(first - second);
    return std::min(direct, 180 - direct);
}

bool similarSaturatedSurface(const cv::Vec3b& reference, const cv::Vec3b& pixel) {
    return reference[1] > kPaperSaturationMax && pixel[1] > kPaperSaturationMax &&
           circularHueDistance(reference[0], pixel[0]) <= 12 &&
           std::abs(static_cast<int>(reference[2]) - static_cast<int>(pixel[2])) <= 80;
}

struct FarSheetEdgeEstimate {
    int last_paper_pixel = 0;
    int contour_footprint = 0;
};

// A saturated strip at the frame edge is ambiguous: it may be backing, or print on a cropped sheet.
// Corroborate it only when the same color continues beyond the contact span and past an independently
// visible far sheet edge in the original image.
template <typename FarSheetDistanceAt>
bool saturatedSurfaceContinuesBeyondSpan(const cv::Mat& hsv,
                                         const int edge,
                                         const int first,
                                         const int last,
                                         const cv::Vec3b& reference,
                                         const int required_past_footprint,
                                         FarSheetDistanceAt&& far_sheet_distance_at) {
    if (hsv.empty()) {
        return false;
    }
    const int width = hsv.cols;
    const int height = hsv.rows;
    const int span = (edge == 0 || edge == 2) ? height : width;
    // Closing can erase a narrow mat margin. Look immediately beyond each end of the contour's
    // contact span so a short but continuous backing run remains independent evidence. A printed
    // frame can also extend beyond the low-chroma contour, so compare its inward run with the
    // independently measured far sheet edge before counting it as backing.
    constexpr int kMaximumExtension = 24;
    // A two-pixel rule can sit just beyond the contour at both ends and mimic backing. Require a
    // longer contiguous tangent run before either end can contribute corroborating evidence.
    constexpr int kRequiredRun = 3;
    constexpr int kMinimumInwardBand = 3;
    constexpr int kRequiredPastSheet = 2;
    enum class InwardColorEvidence { None, Shallow, Ambiguous, Backing };
    const auto inwardColorEvidenceAt = [&](const int tangent) {
        const int inward_limit = (edge == 0 || edge == 2) ? width : height;
        const std::optional<FarSheetEdgeEstimate> far_sheet_edge = far_sheet_distance_at(tangent);
        int matching_depth = 0;
        bool reaches_opposite_frame = false;
        for (int depth = 0; depth < inward_limit; ++depth) {
            int x = 0;
            int y = 0;
            switch (edge) {
                case 0: x = depth; y = tangent; break;
                case 1: x = tangent; y = depth; break;
                case 2: x = width - 1 - depth; y = tangent; break;
                default: x = tangent; y = height - 1 - depth; break;
            }
            if (!similarSaturatedSurface(reference, hsv.at<cv::Vec3b>(y, x))) {
                break;
            }
            ++matching_depth;
            reaches_opposite_frame = depth + 1 == inward_limit;
        }
        // A run reaching the far image border has no in-frame stopping point. It is usable only
        // because the caller separately verified the opposite sheet edge in the original pixels.
        if (reaches_opposite_frame && matching_depth >= kMinimumInwardBand) {
            return InwardColorEvidence::Backing;
        }
        if (!far_sheet_edge.has_value()) {
            return matching_depth >= kMinimumInwardBand ? InwardColorEvidence::Ambiguous
                                                        : InwardColorEvidence::None;
        }
        if (matching_depth < far_sheet_edge->last_paper_pixel + 1) {
            return InwardColorEvidence::Shallow;
        }
        if (matching_depth == far_sheet_edge->last_paper_pixel + 1) {
            return InwardColorEvidence::None;  // the color ends on the measured white-to-print edge
        }
        // A saturated print may begin just after the last white pixel. Treat the processed
        // contour footprint as a second, conservative boundary: color that clears only the white
        // transition can still be ink inside the sheet.
        const int pixels_past_paper = matching_depth - (far_sheet_edge->last_paper_pixel + 1);
        if (pixels_past_paper < kRequiredPastSheet) {
            return InwardColorEvidence::None;
        }
        const int required_depth =
            std::max(far_sheet_edge->last_paper_pixel, far_sheet_edge->contour_footprint) +
            required_past_footprint + 1;
        if (matching_depth >= required_depth) {
            return InwardColorEvidence::Backing;
        }
        return matching_depth >= kMinimumInwardBand ? InwardColorEvidence::Ambiguous
                                                    : InwardColorEvidence::None;
    };
    std::array<int, 2> ambiguous_runs{};
    std::array<int, 2> shallow_runs{};
    const std::array<int, 2> directions{-1, 1};
    for (std::size_t side = 0; side < directions.size(); ++side) {
        const int direction = directions[side];
        int matching_run = 0;
        int confirmed_backing_run = 0;
        int ambiguous_inward_run = 0;
        int shallow_inward_run = 0;
        for (int distance = 1; distance <= kMaximumExtension; ++distance) {
            const int tangent = direction < 0 ? first - distance : last + distance;
            if (tangent < 2 || tangent >= span - 2) {
                break;
            }
            bool matches = false;
            for (int step = 0; step <= 1; ++step) {
                int x = 0;
                int y = 0;
                switch (edge) {
                    case 0: x = step; y = tangent; break;
                    case 1: x = tangent; y = step; break;
                    case 2: x = width - 1 - step; y = tangent; break;
                    default: x = tangent; y = height - 1 - step; break;
                }
                if (similarSaturatedSurface(reference, hsv.at<cv::Vec3b>(y, x))) {
                    matches = true;
                    break;
                }
            }
            if (!matches) {
                break;
            }
            ++matching_run;
            switch (inwardColorEvidenceAt(tangent)) {
                case InwardColorEvidence::Backing:
                    ++confirmed_backing_run;
                    ambiguous_inward_run = 0;
                    shallow_inward_run = 0;
                    break;
                case InwardColorEvidence::Ambiguous:
                    ++ambiguous_inward_run;
                    confirmed_backing_run = 0;
                    shallow_inward_run = 0;
                    break;
                case InwardColorEvidence::Shallow:
                    ++shallow_inward_run;
                    confirmed_backing_run = 0;
                    ambiguous_inward_run = 0;
                    break;
                case InwardColorEvidence::None:
                    confirmed_backing_run = 0;
                    ambiguous_inward_run = 0;
                    shallow_inward_run = 0;
                    break;
            }
            if (confirmed_backing_run >= kRequiredRun) {
                return true;  // later tapering cannot erase three already verified backing lines
            }
        }
        if (matching_run >= kRequiredRun && confirmed_backing_run >= kRequiredRun) {
            return true;
        }
        ambiguous_runs[side] = ambiguous_inward_run;
        shallow_runs[side] = shallow_inward_run;
    }
    // A two-pixel mat band can fall short of the projected far edge, and a downscaled footprint
    // can hide one of two real backing pixels. Accept those weak cases only when the same color
    // cue appears at both ends; a one-sided printed rule cannot corroborate itself.
    return (ambiguous_runs[0] >= kRequiredRun && ambiguous_runs[1] >= kRequiredRun) ||
           (shallow_runs[0] >= kRequiredRun && shallow_runs[1] >= kRequiredRun);
}

// Is there a real sheet/background transition in the original image, within `band_px` of `edge`,
// over the tangent range [from_px, to_px]?
//
// `from_px`/`to_px`/`band_px` are in CONTOUR (processed image) coordinates; the samples are taken
// from `original` at its own scale. Mixing the two scales was once a silent bug: a 6 px margin on a
// 1920-wide frame was walked for 7 px in a 480-wide image, six real pixels, and never reached the
// transition, so every narrow margin read as a cut.
bool originalShowsSheetEdgeInSpan(const cv::Mat& gray,
                                  const cv::Mat* hsv,
                                  const int edge,
                                  const int from_px,
                                  const int to_px,
                                  const int band_px,
                                  const std::vector<cv::Point>& contour,
                                  const int processed_width,
                                  const int processed_height,
                                  const double foreground_threshold) {
    if (gray.empty() || processed_width <= 0 || processed_height <= 0) {
        return false;
    }
    const int width = gray.cols;
    const int height = gray.rows;
    const bool horizontal = edge == 0 || edge == 2;  // left/right run along y
    const int limit = horizontal ? width : height;    // the coordinate the edge fixes
    const int span = horizontal ? height : width;     // the coordinate that varies along it
    if (limit <= 2 || span <= 2) {
        return false;
    }
    const double scale_x = static_cast<double>(width) / static_cast<double>(processed_width);
    const double scale_y = static_cast<double>(height) / static_cast<double>(processed_height);
    const double scale_tangent = horizontal ? scale_y : scale_x;
    const double scale_normal = horizontal ? scale_x : scale_y;
    const auto to_original_tangent = [&](const int value) {
        const int mapped = static_cast<int>(std::lround(static_cast<double>(value) * scale_tangent));
        return std::clamp(mapped, 0, span - 1);
    };
    // A processed pixel covers a range of original pixels. Use the full footprint at the far side;
    // mapping only its index points at the first pixel in that range and can put the physical edge
    // several pixels farther out than the backing cutoff.
    const auto to_original_normal_first = [&](const int value) {
        const int mapped = static_cast<int>(std::floor(static_cast<double>(value) * scale_normal));
        return std::clamp(mapped, 0, limit - 1);
    };
    const auto to_original_normal_last = [&](const int value) {
        const double footprint_end = static_cast<double>(value + 1) * scale_normal;
        const int mapped = static_cast<int>(std::ceil(footprint_end)) - 1;
        return std::clamp(mapped, 0, limit - 1);
    };
    const bool far_side_is_high = edge == 0 || edge == 1;
    float minimum_normal = std::numeric_limits<float>::infinity();
    float maximum_normal = -std::numeric_limits<float>::infinity();
    for (const cv::Point& point : contour) {
        const float normal = static_cast<float>(horizontal ? point.x : point.y);
        minimum_normal = std::min(minimum_normal, normal);
        maximum_normal = std::max(maximum_normal, normal);
    }
    // Only segments that run along the side opposite the frame contact can support a projection
    // beyond the contour span. The near corner and the slanted top/bottom can be closer, but they
    // are not evidence for where the far sheet edge continues.
    const auto isFarSideSegment = [&](const cv::Point& first_point, const cv::Point& second_point) {
        const float first_tangent = static_cast<float>(horizontal ? first_point.y : first_point.x);
        const float second_tangent = static_cast<float>(horizontal ? second_point.y : second_point.x);
        const float first_normal = static_cast<float>(horizontal ? first_point.x : first_point.y);
        const float second_normal = static_cast<float>(horizontal ? second_point.x : second_point.y);
        const float tangent_length = std::abs(second_tangent - first_tangent);
        const float normal_length = std::abs(second_normal - first_normal);
        if (tangent_length < normal_length) {
            return false;
        }
        const float midpoint = (first_normal + second_normal) * 0.5F;
        const float halfway = (minimum_normal + maximum_normal) * 0.5F;
        return far_side_is_high ? midpoint >= halfway : midpoint <= halfway;
    };
    // Find the far-side contour intersection on each scanline. If a scanline falls just outside
    // the contact span, project only the opposite-side contour segment; never promote a nearby
    // near-corner segment to a physical sheet edge.
    const auto contourFarSheetDistanceAt = [&](const int tangent) -> std::optional<int> {
        if (contour.size() < 3) {
            return std::nullopt;
        }
        const float processed_tangent = static_cast<float>(tangent) / static_cast<float>(scale_tangent);
        float far_normal = far_side_is_high ? -std::numeric_limits<float>::infinity()
                                            : std::numeric_limits<float>::infinity();
        bool found_intersection = false;
        const auto consider = [&](const float candidate) {
            far_normal = far_side_is_high ? std::max(far_normal, candidate)
                                          : std::min(far_normal, candidate);
            found_intersection = true;
        };
        for (std::size_t index = 0; index < contour.size(); ++index) {
            const cv::Point& first_point = contour[index];
            const cv::Point& second_point = contour[(index + 1) % contour.size()];
            const float first_tangent = static_cast<float>(horizontal ? first_point.y : first_point.x);
            const float second_tangent = static_cast<float>(horizontal ? second_point.y : second_point.x);
            const float first_normal = static_cast<float>(horizontal ? first_point.x : first_point.y);
            const float second_normal = static_cast<float>(horizontal ? second_point.x : second_point.y);
            if (std::abs(second_tangent - first_tangent) < 1.0e-4F) {
                if (std::abs(processed_tangent - first_tangent) <= 0.5F) {
                    consider(first_normal);
                    consider(second_normal);
                }
                continue;
            }
            if (processed_tangent < std::min(first_tangent, second_tangent) - 0.5F ||
                processed_tangent > std::max(first_tangent, second_tangent) + 0.5F) {
                continue;
            }
            const float fraction = std::clamp((processed_tangent - first_tangent) /
                                                  (second_tangent - first_tangent),
                                              0.0F, 1.0F);
            consider(first_normal + fraction * (second_normal - first_normal));
        }
        const int processed_limit = horizontal ? processed_width : processed_height;
        if (!found_intersection) {
            // The color evidence lies just outside the contact span. Project only the far-side
            // contour segment selected above, and withhold the hint when its tangent is too far
            // from this scanline.
            constexpr float kMaximumProjectionOriginalPixels = 24.0F;
            const float max_projection =
                kMaximumProjectionOriginalPixels / static_cast<float>(scale_tangent);
            float best_tangent_gap = std::numeric_limits<float>::infinity();
            for (std::size_t index = 0; index < contour.size(); ++index) {
                const cv::Point& first_point = contour[index];
                const cv::Point& second_point = contour[(index + 1) % contour.size()];
                if (!isFarSideSegment(first_point, second_point)) {
                    continue;
                }
                const float first_tangent = static_cast<float>(horizontal ? first_point.y : first_point.x);
                const float second_tangent = static_cast<float>(horizontal ? second_point.y : second_point.x);
                const float tangent_delta = second_tangent - first_tangent;
                if (std::abs(tangent_delta) < 1.0e-4F) {
                    continue;
                }
                const float nearest_tangent = std::clamp(processed_tangent,
                                                         std::min(first_tangent, second_tangent),
                                                         std::max(first_tangent, second_tangent));
                const float tangent_gap = std::abs(processed_tangent - nearest_tangent);
                if (tangent_gap > max_projection || tangent_gap > best_tangent_gap + 0.5F) {
                    continue;
                }
                if (tangent_gap + 0.5F < best_tangent_gap) {
                    best_tangent_gap = tangent_gap;
                    far_normal = far_side_is_high ? -std::numeric_limits<float>::infinity()
                                                  : std::numeric_limits<float>::infinity();
                    found_intersection = false;
                }
                const float fraction = (processed_tangent - first_tangent) / tangent_delta;
                const float candidate = static_cast<float>(horizontal ? first_point.x : first_point.y) +
                                        fraction * static_cast<float>(horizontal
                                                                          ? second_point.x - first_point.x
                                                                          : second_point.y - first_point.y);
                consider(candidate);
            }
            if (!found_intersection) {
                return std::nullopt;
            }
        }
        if (far_normal < 0.0F || far_normal > static_cast<float>(processed_limit - 1)) {
            return std::nullopt;
        }
        const int processed_index = std::clamp(
            far_side_is_high ? static_cast<int>(std::ceil(far_normal))
                             : static_cast<int>(std::floor(far_normal)),
            0, processed_limit - 1);
        const int original_coordinate = far_side_is_high ? to_original_normal_last(processed_index)
                                                         : to_original_normal_first(processed_index);
        return far_side_is_high ? original_coordinate : (limit - 1) - original_coordinate;
    };
    // The mask contour can stop inside a printed border. Confirm the far edge again on original
    // pixels along this contact line: paper must continue up to a coherent transition to a
    // non-paper surface near the full source footprint of the local opposite-side intersection.
    const auto originalFarSheetDistanceAt =
        [&](const int tangent) -> std::optional<FarSheetEdgeEstimate> {
        if (hsv == nullptr || hsv->empty()) {
            return std::nullopt;
        }
        const std::optional<int> contour_far_edge = contourFarSheetDistanceAt(tangent);
        if (!contour_far_edge.has_value()) {
            return std::nullopt;
        }
        const int search_radius = std::max(8, static_cast<int>(std::ceil(scale_normal * 6.0)));
        const int first_boundary = std::max(3, *contour_far_edge - search_radius);
        const int last_boundary = std::min(limit - 2, *contour_far_edge + search_radius);
        const auto is_paper = [&](const int distance) {
            int x = 0;
            int y = 0;
            switch (edge) {
                case 0: x = distance; y = tangent; break;
                case 1: x = tangent; y = distance; break;
                case 2: x = width - 1 - distance; y = tangent; break;
                default: x = tangent; y = height - 1 - distance; break;
            }
            const cv::Vec3b pixel = hsv->at<cv::Vec3b>(y, x);
            return pixel[2] >= kPaperValueMin && pixel[1] <= kPaperSaturationMax;
        };

        int best_boundary = -1;
        int best_score = -1;
        int best_hint_distance = std::numeric_limits<int>::max();
        for (int boundary = first_boundary; boundary <= last_boundary; ++boundary) {
            int paper_inside = 0;
            int paper_outside = 0;
            for (int sample = 1; sample <= 3; ++sample) {
                paper_inside += is_paper(boundary - sample) ? 1 : 0;
                const int outside_distance = boundary + sample - 1;
                if (outside_distance < limit) {
                    paper_outside += is_paper(outside_distance) ? 1 : 0;
                }
            }
            const int outside_samples = std::min(3, limit - boundary);
            if (paper_inside < 2 || outside_samples < 2 || paper_outside * 2 > outside_samples) {
                continue;
            }
            const int score = paper_inside + (outside_samples - paper_outside);
            const int hint_distance = std::abs((boundary - 1) - *contour_far_edge);
            if (score > best_score || (score == best_score && hint_distance < best_hint_distance)) {
                best_boundary = boundary;
                best_score = score;
                best_hint_distance = hint_distance;
            }
        }
        if (best_boundary < 0) {
            return std::nullopt;
        }
        return FarSheetEdgeEstimate{best_boundary - 1, *contour_far_edge};
    };
    const int band = std::clamp(
        static_cast<int>(std::lround(static_cast<double>(band_px) * scale_normal)), 1, limit - 1);
    const int first = to_original_tangent(std::min(from_px, to_px));
    const int last = to_original_tangent(std::max(from_px, to_px));
    if (last <= first) {
        return false;
    }
    // Sample a handful of parallel lines inside the contact span. A real border shows the step on
    // most of them; a bridged margin shows it too, because the margin is really there. A genuine
    // cut shows nothing: the sheet fills the band, so every line reads flat paper.
    constexpr int kLines = 9;
    std::array<int, kLines> offsets{};
    std::array<std::optional<FarSheetEdgeEstimate>, kLines> verified_far_edges{};
    std::vector<std::pair<int, FarSheetEdgeEstimate>> verified_far_edge_samples;
    for (int line = 0; line < kLines; ++line) {
        const int offset = first + (last - first) * line / std::max(1, kLines - 1);
        offsets[static_cast<std::size_t>(line)] = offset;
        verified_far_edges[static_cast<std::size_t>(line)] = originalFarSheetDistanceAt(offset);
        if (verified_far_edges[static_cast<std::size_t>(line)].has_value()) {
            verified_far_edge_samples.emplace_back(offset, *verified_far_edges[static_cast<std::size_t>(line)]);
        }
    }
    constexpr int kMaximumSupportGap = 24;
    for (const int direction : {-1, 1}) {
        const int endpoint = direction < 0 ? first : last;
        const std::size_t endpoint_sample = direction < 0 ? 0U : static_cast<std::size_t>(kLines - 1);
        if (verified_far_edges[endpoint_sample].has_value()) {
            continue;
        }
        for (int gap = 1; gap <= kMaximumSupportGap; ++gap) {
            const int tangent = endpoint - direction * gap;
            if (tangent <= first || tangent >= last) {
                break;
            }
            const std::optional<FarSheetEdgeEstimate> edge_sample = originalFarSheetDistanceAt(tangent);
            if (edge_sample.has_value()) {
                verified_far_edge_samples.emplace_back(tangent, *edge_sample);
                break;
            }
        }
    }
    std::sort(verified_far_edge_samples.begin(), verified_far_edge_samples.end(),
              [](const auto& first_sample, const auto& second_sample) {
                  return first_sample.first < second_sample.first;
              });
    verified_far_edge_samples.erase(
        std::unique(verified_far_edge_samples.begin(), verified_far_edge_samples.end(),
                    [](const auto& first_sample, const auto& second_sample) {
                        return first_sample.first == second_sample.first;
                    }),
        verified_far_edge_samples.end());
    const auto projectVerifiedFarSheetDistanceAt =
        [&](const int tangent) -> std::optional<FarSheetEdgeEstimate> {
        if (verified_far_edge_samples.empty()) {
            return std::nullopt;
        }
        const auto upper = std::lower_bound(
            verified_far_edge_samples.begin(), verified_far_edge_samples.end(), tangent,
            [](const std::pair<int, FarSheetEdgeEstimate>& sample, const int value) {
                return sample.first < value;
            });
        std::size_t nearest = upper == verified_far_edge_samples.end()
                                  ? verified_far_edge_samples.size() - 1
                                  : static_cast<std::size_t>(upper - verified_far_edge_samples.begin());
        if (nearest > 0 &&
            std::abs(verified_far_edge_samples[nearest - 1].first - tangent) <
                std::abs(verified_far_edge_samples[nearest].first - tangent)) {
            --nearest;
        }
        if (std::abs(verified_far_edge_samples[nearest].first - tangent) > kMaximumSupportGap) {
            return std::nullopt;
        }
        if (verified_far_edge_samples.size() == 1) {
            return verified_far_edge_samples.front().second;
        }

        std::size_t first_sample = 0;
        std::size_t second_sample = 1;
        if (upper != verified_far_edge_samples.begin() && upper != verified_far_edge_samples.end()) {
            first_sample = static_cast<std::size_t>(upper - verified_far_edge_samples.begin() - 1);
            second_sample = first_sample + 1;
        } else if (upper == verified_far_edge_samples.end()) {
            second_sample = verified_far_edge_samples.size() - 1;
            first_sample = second_sample - 1;
        }
        const auto& first_sample_value = verified_far_edge_samples[first_sample];
        const auto& second_sample_value = verified_far_edge_samples[second_sample];
        const double tangent_delta = static_cast<double>(second_sample_value.first - first_sample_value.first);
        if (tangent_delta <= 0.0) {
            return std::nullopt;
        }
        const double fraction = static_cast<double>(tangent - first_sample_value.first) / tangent_delta;
        const auto interpolate = [&](const int first_distance, const int second_distance) {
            return static_cast<double>(first_distance) +
                   fraction * static_cast<double>(second_distance - first_distance);
        };
        const double projected_paper =
            interpolate(first_sample_value.second.last_paper_pixel,
                        second_sample_value.second.last_paper_pixel);
        const double projected_footprint =
            interpolate(first_sample_value.second.contour_footprint,
                        second_sample_value.second.contour_footprint);
        if (projected_paper < 0.0 || projected_paper >= static_cast<double>(limit) ||
            projected_footprint < 0.0 || projected_footprint >= static_cast<double>(limit)) {
            return std::nullopt;
        }
        return FarSheetEdgeEstimate{static_cast<int>(std::lround(projected_paper)),
                                    static_cast<int>(std::lround(projected_footprint))};
    };
    int lines_with_step = 0;
    for (int line = 0; line < kLines; ++line) {
        const int offset = offsets[static_cast<std::size_t>(line)];
        std::vector<double> profile(static_cast<std::size_t>(band) + 1U);
        std::vector<std::uint8_t> paper_profile(static_cast<std::size_t>(band) + 1U);
        std::vector<std::uint8_t> saturated_profile(static_cast<std::size_t>(band) + 1U);
        for (int step = 0; step <= band; ++step) {
            int x = 0;
            int y = 0;
            switch (edge) {
                case 0: x = step; y = offset; break;
                case 1: x = offset; y = step; break;
                case 2: x = width - 1 - step; y = offset; break;
                default: x = offset; y = height - 1 - step; break;
            }
            profile[static_cast<std::size_t>(step)] = static_cast<double>(gray.at<unsigned char>(y, x));
            if (hsv != nullptr) {
                const cv::Vec3b hsv_pixel = hsv->at<cv::Vec3b>(y, x);
                paper_profile[static_cast<std::size_t>(step)] =
                    hsv_pixel[2] >= kPaperValueMin && hsv_pixel[1] <= kPaperSaturationMax ? 1U : 0U;
                saturated_profile[static_cast<std::size_t>(step)] =
                    hsv_pixel[1] > kPaperSaturationMax ? 1U : 0U;
            } else {
                paper_profile[static_cast<std::size_t>(step)] =
                    gray.at<unsigned char>(y, x) > foreground_threshold ? 1U : 0U;
            }
        }

        bool saturated_background_only = false;
        if (profileShowsBackgroundToPaperStep(profile, paper_profile, saturated_profile,
                                              saturated_background_only)) {
            bool corroborated = !saturated_background_only;
            if (saturated_background_only && hsv != nullptr) {
                int edge_x = 0;
                int edge_y = 0;
                switch (edge) {
                    case 0: edge_x = 0; edge_y = offset; break;
                    case 1: edge_x = offset; edge_y = 0; break;
                    case 2: edge_x = width - 1; edge_y = offset; break;
                    default: edge_x = offset; edge_y = height - 1; break;
                }
                cv::Vec3b reference = hsv->at<cv::Vec3b>(edge_y, edge_x);
                for (int step = 1; step <= std::min(2, band) && reference[1] <= kPaperSaturationMax;
                     ++step) {
                    int x = edge_x;
                    int y = edge_y;
                    switch (edge) {
                        case 0: x = step; break;
                        case 1: y = step; break;
                        case 2: x = width - 1 - step; break;
                        default: y = height - 1 - step; break;
                    }
                    const cv::Vec3b candidate = hsv->at<cv::Vec3b>(y, x);
                    if (candidate[1] > kPaperSaturationMax) {
                        reference = candidate;
                    }
                }
                const std::optional<FarSheetEdgeEstimate> original_far_edge =
                    verified_far_edges[static_cast<std::size_t>(line)];
                corroborated = original_far_edge.has_value() &&
                               saturatedSurfaceContinuesBeyondSpan(*hsv, edge, first, last, reference,
                                                                   std::max(3, static_cast<int>(
                                                                                   std::ceil(scale_normal * 3.0))),
                                                                   projectVerifiedFarSheetDistanceAt);
            }
            if (corroborated) {
                ++lines_with_step;
            }
        }
    }
    // Every sampled line of a real margin crosses the step; requiring most of them tolerates a
    // stray pixel without letting a single lucky line carry the whole side.
    return lines_with_step * 3 >= kLines * 2;
}

template <typename OriginalGrayProvider>
bool coincidesWithFrameBorder(const std::vector<cv::Point>& contour,
                              const int width,
                              const int height,
                              const PaperTrackerConfig& config,
                              OriginalGrayProvider&& original_gray_provider,
                              const double foreground_threshold) {
    if (width <= 0 || height <= 0 || contour.size() < 3) {
        return false;
    }
    // Small on purpose: the band only has to be wide enough to catch a contour that literally
    // traces the frame. A wide band would also swallow a real sheet framed close to the edges,
    // which is exactly the framing this criterion exists to keep alive. Inside std::max both
    // operands must share a type (a mixed float/double call returns a reference to a temporary).
    const float margin_px = std::max(0.0F, config.frame_border_margin_px);
    const double margin = std::max(1.0, static_cast<double>(margin_px));
    const double left = margin;
    const double top = margin;
    const double right = static_cast<double>(width - 1) - margin;
    const double bottom = static_cast<double>(height - 1) - margin;


    // Sum how much contour length lies in the narrow band along ANY frame edge, as a fraction of
    // the contour perimeter. A contour that traces the frame itself covers each of the four edges
    // once, so the four contributions add up to ~1.25 of the perimeter (the 0.25 slack is the
    // corners being counted twice: a point in the corner band belongs to two edges). A real sheet
    // is flush with at most three sides - the fourth is strictly inside - so it tops out near
    // 0.98. An earlier version compared this sum against a single fraction, and a sheet filling
    // most of a 1280x720 frame (from (8,8) to (1100,711), all four corners visible) reached ~0.98
    // and was rejected every frame, so no homography was ever produced.
    //
    // Measured separation on 1280x720, band 5 px: three-sided sheet 0.980, four-sided sheet
    // 1.253, frame outline 1.250. The threshold sits between them; the four-sided sheet stays
    // rejected on purpose - indistinguishable from the frame.
    double perimeter = 0.0;
    double border_length = 0.0;
    for (std::size_t index = 0; index < contour.size(); ++index) {
        const cv::Point& a = contour[index];
        const cv::Point& b = contour[(index + 1) % contour.size()];
        const double length = std::hypot(static_cast<double>(b.x - a.x), static_cast<double>(b.y - a.y));
        if (length <= 0.0) {
            continue;
        }
        perimeter += length;
        // Sample the segment rather than only its endpoints: the frame outline is frequently
        // delivered as a handful of long chords, so endpoint-only tests would undercount.
        constexpr int kSegmentSamples = 8;
        double covered = 0.0;
        for (int sample = 0; sample < kSegmentSamples; ++sample) {
            const double t = static_cast<double>(sample) / static_cast<double>(kSegmentSamples - 1);
            const double x = static_cast<double>(a.x) + t * static_cast<double>(b.x - a.x);
            const double y = static_cast<double>(a.y) + t * static_cast<double>(b.y - a.y);
            const bool on_vertical = x <= left || x >= right;
            const bool on_horizontal = y <= top || y >= bottom;
            if (on_vertical || on_horizontal) {
                covered += 1.0 / static_cast<double>(kSegmentSamples);
            }
        }
        border_length += length * covered;
    }

    if (perimeter <= 0.0) {
        return false;
    }

    // A contour that runs off the frame is not a sheet: when the sheet leaves the picture, Otsu's
    // foreground ends at the image boundary, so the contour follows the CROP instead of the
    // physical edge and the estimated corners are fabricated (measured: a 1280x720 frame with only
    // the sheet's right edge in view produced the contour (113,0) (113,269) (449,269) (449,0), and
    // that quad was mapped onto the whole unit square, so every exported address and every crop
    // was computed against a rectangle the camera never saw).
    //
    // Such a contour always exposes at least one vertex sitting exactly on the image boundary - the
    // corners of the visible fragment. A sheet that is merely CLOSE to the frame has all four
    // corners strictly inside (a sheet 6 px from the border still has its corners at x=3, y=3, not
    // at 0). So: reject any quad whose corner lands on the frame edge.
    const double edge_x = static_cast<double>(width - 1);
    const double edge_y = static_cast<double>(height - 1);
    const auto on_frame_edge = [edge_x, edge_y](const cv::Point& point) {
        return point.x <= 0 || point.y <= 0 || static_cast<double>(point.x) >= edge_x ||
               static_cast<double>(point.y) >= edge_y;
    };
    // Group the contour points that sit on the border into per-edge contacts, keeping the tangent
    // span each contact covers. Only the parts of a border the contour actually runs along are
    // evidence of a cut; a point merely stopping at the border for one pixel is not.
    std::array<std::vector<BorderContact>, 4> contacts;
    std::array<int, 4> contact_length{0, 0, 0, 0};
    for (std::size_t i = 0; i < contour.size(); ++i) {
        const cv::Point& point = contour[i];
        if (!on_frame_edge(point)) {
            continue;
        }
        const cv::Point& next = contour[(i + 1) % contour.size()];
        int edge = -1;
        if (point.y <= 0 && next.y <= 0) {
            edge = 1;
        } else if (point.y >= height - 1 && next.y >= height - 1) {
            edge = 3;
        } else if (point.x <= 0 && next.x <= 0) {
            edge = 0;
        } else if (point.x >= width - 1 && next.x >= width - 1) {
            edge = 2;
        }
        if (edge < 0) {
            continue;
        }
        const int tangent_from = (edge == 0 || edge == 2) ? point.y : point.x;
        const int tangent_to = (edge == 0 || edge == 2) ? next.y : next.x;
        contact_length[static_cast<std::size_t>(edge)] += std::abs(tangent_to - tangent_from);
        std::vector<BorderContact>& list = contacts[static_cast<std::size_t>(edge)];
        if (!list.empty() && std::abs(list.back().to_px - tangent_from) <= 2) {
            list.back().to_px = tangent_to;
        } else {
            list.push_back(BorderContact{edge, tangent_from, tangent_to});
        }
    }

    bool touches_frame_edge = false;
    for (const int length : contact_length) {
        touches_frame_edge = touches_frame_edge || length > 0;
    }
    if (touches_frame_edge) {
        const OriginalValidationImages& original = original_gray_provider();
        if (original.gray.empty()) {
            return true;
        }
        // The mask touches the frame edge. That can be a real crop - or an artefact of the
        // downscale + blur + morphological CLOSE, which bridges a small margin and makes a fully
        // visible sheet look cut. Measured: a 1920x1080 frame with the sheet 6 px from the left
        // border had min 55 along the mid-row after thresholding and 0 after the close, so the
        // sheet was rejected while wholly inside the picture.
        //
        // Confirm EACH touched edge separately, on the original image. A sheet that is close to the
        // left border but genuinely runs off the right one touches both, and the left transition
        // says nothing about the right cut: accepting the contour on the first edge that showed a
        // margin let that fragment through as though it were the whole page. Any contact that stays
        // unexplained means the mask followed the frame, not the sheet.
        // A margin of up to ~1.5x the configured border margin can be bridged by the close.
        const int contour_band =
            std::max(2, static_cast<int>(std::lround(static_cast<double>(config.frame_border_margin_px) /
                                                     std::max(1.0e-6, 0.75))));
        for (int edge = 0; edge < 4; ++edge) {
            const std::vector<BorderContact>& list = contacts[static_cast<std::size_t>(edge)];
            if (list.empty() && contact_length[static_cast<std::size_t>(edge)] == 0) {
                continue;
            }
            bool explained = false;
            if (list.empty()) {
                // Degenerate: length recorded but no usable span. Fall back to the whole border.
                explained = originalShowsSheetEdgeInSpan(
                    original.gray, original.hsv.empty() ? nullptr : &original.hsv, edge, 0,
                    (edge == 0 || edge == 2) ? height - 1 : width - 1, contour_band, contour,
                    width, height, foreground_threshold);
            } else {
                for (const BorderContact& contact : list) {
                    if (originalShowsSheetEdgeInSpan(original.gray,
                                                     original.hsv.empty() ? nullptr : &original.hsv,
                                                     edge, contact.from_px, contact.to_px, contour_band,
                                                     contour, width, height, foreground_threshold)) {
                        explained = true;
                        break;
                    }
                }
            }
            if (!explained) {
                return true;  // this border is genuinely cut: the contour is a fragment
            }
        }
        return false;  // every touched border shows a real margin in the original
    }

    return border_length / perimeter >= static_cast<double>(config.frame_border_perimeter_fraction);
}

// Corner identity is continuous, not heuristic: the previous frame's corners anchor the winding
// so a sheet rotated away from the camera diagonal never silently swaps TL/TR/BR/BL.
Quad orderCorners(const std::vector<cv::Point2f>& input, const Quad* identity_hint) {
    Quad quad{};
    if (input.size() != quad.size()) {
        return quad;
    }
    for (std::size_t i = 0; i < quad.size(); ++i) {
        quad[i] = {input[i].x, input[i].y};
    }
    return orderQuadCorners(quad, identity_hint);
}

float meanCornerDistance(const Quad& a, const Quad& b) {
    float sum = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += std::hypot(a[i].x - b[i].x, a[i].y - b[i].y);
    }
    return sum / static_cast<float>(a.size());
}

double quadArea(const Quad& quad) {
    double twice_area = 0.0;
    for (std::size_t i = 0; i < quad.size(); ++i) {
        const Point2f& a = quad[i];
        const Point2f& b = quad[(i + 1) % quad.size()];
        twice_area += static_cast<double>(a.x) * b.y - static_cast<double>(a.y) * b.x;
    }
    return std::abs(twice_area) * 0.5;
}

bool containsQuad(const Quad& outer, const Quad& inner) {
    const double orientation = quadSignedArea(outer) >= 0.0 ? 1.0 : -1.0;
    for (const Point2f& point : inner) {
        for (std::size_t i = 0; i < outer.size(); ++i) {
            const Point2f& a = outer[i];
            const Point2f& b = outer[(i + 1) % outer.size()];
            const double cross = (static_cast<double>(b.x) - a.x) * (static_cast<double>(point.y) - a.y) -
                                 (static_cast<double>(b.y) - a.y) * (static_cast<double>(point.x) - a.x);
            if (cross * orientation < -1.0) {
                return false;
            }
        }
    }
    return true;
}

bool looksLikeInsetContourFragment(const Quad& contour, const Quad& trusted_quad, const float max_corner_step_px) {
    if (quadArea(contour) >= quadArea(trusted_quad) || !containsQuad(trusted_quad, contour)) {
        return false;
    }
    float largest_corner_shift = 0.0F;
    for (std::size_t i = 0; i < contour.size(); ++i) {
        largest_corner_shift = std::max(largest_corner_shift,
                                        std::hypot(contour[i].x - trusted_quad[i].x,
                                                   contour[i].y - trusted_quad[i].y));
    }
    // A contour wholly inside the last trusted page and beyond the per-frame fit bound is more
    // consistent with an interior shadow/print than a newly observed page boundary.
    return largest_corner_shift > max_corner_step_px;
}

std::vector<cv::Point2f> largestContourRectangle(const std::vector<std::vector<cv::Point>>& contours,
                                                 const double minimum_area,
                                                 double& largest_valid_area,
                                                 double& solidity,
                                                 const std::vector<cv::Point>*& source) {
    source = nullptr;
    const std::vector<cv::Point>* largest = nullptr;
    double largest_area = 0.0;
    for (const auto& contour : contours) {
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
    source = largest;
    return points;
}

Detection detectPaper(const FramePacket& frame,
                     const PaperTrackerConfig& config,
                     const Quad* identity_hint) {
    Detection result;
    if (!frame.isValid()) {
        return result;
    }

    const cv::Mat view = frameView(frame);
    cv::Mat gray;
    if (frame.format == PixelFormat::Gray8) {
        gray = view;
    }

    double scale = 1.0;
    cv::Mat processing;
    if (config.detection_width > 0 && frame.width > config.detection_width) {
        scale = static_cast<double>(config.detection_width) / static_cast<double>(frame.width);
        const int resized_height =
            std::max(1, static_cast<int>(std::lround(static_cast<double>(frame.height) * scale)));
        cv::resize(frame.format == PixelFormat::Gray8 ? gray : view, processing,
                   cv::Size(config.detection_width, resized_height), 0.0, 0.0, cv::INTER_AREA);
    } else {
        processing = frame.format == PixelFormat::Gray8 ? gray : view;
    }

    cv::Mat mask;
    double foreground_threshold = static_cast<double>(kPaperValueMin);
    if (frame.format == PixelFormat::Gray8) {
        double min_intensity = 0.0;
        double max_intensity = 0.0;
        cv::minMaxLoc(processing, &min_intensity, &max_intensity);
        if (max_intensity - min_intensity < 20.0) {
            return result;
        }
        cv::Mat blurred;
        cv::GaussianBlur(processing, blurred, cv::Size(5, 5), 0.0);
        foreground_threshold =
            cv::threshold(blurred, mask, 0.0, 255.0, cv::THRESH_BINARY + cv::THRESH_OTSU);
    } else {
        cv::Mat hsv;
        cv::cvtColor(processing, hsv,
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

    // Crop validation samples the ORIGINAL resolution. Color detection itself uses the low-chroma
    // HSV mask and does not need a full-frame grayscale conversion; pay that cost only in the rare
    // case where a contour touches the frame border and the margin/crop distinction is required.
    OriginalValidationImages validation_images;
    validation_images.gray = gray;
    const auto original_validation_images = [&]() -> const OriginalValidationImages& {
        if (frame.format != PixelFormat::Gray8) {
            if (validation_images.gray.empty()) {
                cv::cvtColor(view, validation_images.gray,
                             frame.format == PixelFormat::Bgr8 ? cv::COLOR_BGR2GRAY : cv::COLOR_RGB2GRAY);
            }
            if (validation_images.hsv.empty()) {
                cv::cvtColor(view, validation_images.hsv,
                             frame.format == PixelFormat::Bgr8 ? cv::COLOR_BGR2HSV : cv::COLOR_RGB2HSV);
            }
        }
        return validation_images;
    };

    const double frame_area = static_cast<double>(processing.cols) * static_cast<double>(processing.rows);
    const double minimum_area = frame_area * static_cast<double>(config.min_area_fraction);

    double best_area = 0.0;
    double best_solidity = 0.0;
    std::vector<cv::Point2f> best_corners;

    for (const auto& contour : contours) {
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

            // Reject contours that trace the frame border: that is a segmentation failure (Otsu
            // on a featureless frame describes the whole image), never a sheet. Deliberately not
            // an area ceiling - a real sheet framed tightly against the edges is large too.
            if (coincidesWithFrameBorder(contour, processing.cols, processing.rows, config,
                                         original_validation_images, foreground_threshold)) {
                continue;
            }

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
        const std::vector<cv::Point>* fallback_source = nullptr;
        double fallback_area = 0.0;
        double fallback_solidity = 0.0;
        best_corners = largestContourRectangle(contours, minimum_area, fallback_area, fallback_solidity,
                                               fallback_source);
        // Same criterion as the quad path: the frame itself must never become the sheet.
        if (fallback_source != nullptr &&
            coincidesWithFrameBorder(*fallback_source, processing.cols, processing.rows, config,
                                     original_validation_images, foreground_threshold)) {
            best_corners.clear();
        }
        best_area = fallback_area;
        best_solidity = fallback_solidity * 0.8;
        rectangle_fallback = !best_corners.empty();
    }

    if (best_corners.size() != 4) {
        return result;
    }

    std::optional<Quad> scaled_hint;
    if (identity_hint != nullptr) {
        Quad hint = *identity_hint;
        for (auto& corner : hint) {
            corner.x = static_cast<float>(static_cast<double>(corner.x) * scale);
            corner.y = static_cast<float>(static_cast<double>(corner.y) * scale);
        }
        scaled_hint = hint;
    }
    // The hint arrives in ORIGINAL frame coordinates while detection runs on the resized image.
    // Passing it straight through made the sort anchors and the smoothing blend mix two coordinate
    // systems whenever detection_width scaled the frame - the corners were then wrong by the scale
    // factor, which is what silently broke edge tracking on every frame larger than 480 px wide.
    Quad ordered = orderCorners(best_corners, scaled_hint.has_value() ? &*scaled_hint : nullptr);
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
        Quad calibrated = *config_.calibrated_corners_normalized;
        for (auto& corner : calibrated) {
            corner.x *= static_cast<float>(frame.width - 1);
            corner.y *= static_cast<float>(frame.height - 1);
        }
        // The operator's TL..BL order is the identity: keep the start corner and only fix the winding.
        if (quadSignedArea(calibrated) < 0.0) {
            std::reverse(calibrated.begin() + 1, calibrated.end());
        }
        previous_corners_ = calibrated;
        has_previous_corners_ = true;
    }

    const auto fit = trackQuadEdges(frame, previous_corners_, config_.edge_tracking);
    if (fit.has_value() && fit->corroborated_sides == 4) {
        // Edge lines are unlabelled, so an intersection can come back reordered. Re-anchor every
        // refined quad to the calibrated orientation instead of trusting the tracker's order.
        const Quad refined = orderQuadCorners(fit->corners, &previous_corners_);
        auto homography = Homography::fromPointCorrespondences(refined, normalizedPaperCorners());
        if (homography.has_value()) {
            previous_corners_ = refined;
            previous_homography_ = homography;
            missed_frames_ = 0;
            state.corners_image = refined;
            state.image_to_normalized = homography;
            state.confidence = fit->support;
            state.status = PaperStatus::Locked;
            return state;
        }
    }

    // A partial fit still gives a useful search seed: its supported sides are measured now, and
    // the unsupported side retains its last verified line. Advancing this private seed lets the
    // tracker recover after gradual motion while withholding a homography until the hidden edge
    // returns. The old quad remains only a coast status, never a current map.
    if (fit.has_value() && fit->corroborated_sides >= 3) {
        previous_corners_ = orderQuadCorners(fit->corners, &previous_corners_);
    }

    // The last verified quad stays as the search seed, but is only published for a short coast.
    if (previous_homography_.has_value() && missed_frames_ < config_.max_coast_frames) {
        ++missed_frames_;
        state.status = PaperStatus::Degraded;
        state.corners_image = previous_corners_;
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
        // Fixed corners are hand-entered; normalise their winding before trusting them.
        if (quadSignedArea(corners) < 0.0) {
            corners = orderQuadCorners(corners, nullptr);
        }
        auto homography = Homography::fromPointCorrespondences(corners, normalizedPaperCorners());
        if (homography.has_value()) {
            state.corners_image = corners;
            state.image_to_normalized = homography;
            state.confidence = 1.0F;
            state.status = PaperStatus::Locked;
            return state;
        }
    }

    // A confident locked quad is republished without re-running Otsu + morphology + contours on
    // every frame: detection is only scheduled periodically, or when something is actually
    // writing on the sheet (the quad then has to keep up with the hand).
    ++frames_since_detection_;
    const bool periodic_due = frames_since_detection_ >= std::max(1, config_.detection_interval_frames);
    // The republish path may only SKIP work that would confirm a sheet that is already trusted.
    // Three conditions are load-bearing:
    //  - the lock is already established (consecutive_detections_ >= required): otherwise a single
    //    good frame would be republished as "locked" and the warm-up contract, and the golden
    //    "detecting, detecting, locked..." sequence, would be skipped;
    //  - missed_frames_ == 0: once a detection has failed the sheet is degraded and must be coasted
    //    (and eventually lost), not served as Locked off a stale confidence;
    //  - previous_homography_: the address is dropped when the sheet is gone, so there is nothing
    //    to republish. Without the last two a tracker that lost the sheet re-locked onto nothing
    //    every detection_interval_frames and never reached Lost.
    const bool already_locked =
        consecutive_detections_ >= std::max(1, config_.consecutive_detections_required);
    const bool high_confidence = already_locked && has_last_detection_confidence_ &&
                                 last_detection_confidence_ >= 0.90F && missed_frames_ == 0 &&
                                 previous_homography_.has_value();

    if (needs_full_edge_confirmation_) {
        const auto followed = trackQuadEdges(frame, previous_corners_, config_.edge_tracking);
        if (followed.has_value() && followed->corroborated_sides == 4) {
            const Quad refined = orderQuadCorners(followed->corners, &previous_corners_);
            auto homography = Homography::fromPointCorrespondences(refined, normalizedPaperCorners());
            if (homography.has_value()) {
                needs_full_edge_confirmation_ = false;
                needs_full_page_reacquisition_ = false;
                full_edge_confirmation_reference_.reset();
                reacquisition_candidate_.reset();
                reacquisition_candidate_frames_ = 0;
                tracked_rotation_since_detection_ += quadRotationBetween(previous_corners_, refined);
                previous_corners_ = refined;
                previous_homography_ = homography;
                missed_frames_ = 0;
                state.status = PaperStatus::Locked;
                state.corners_image = refined;
                state.image_to_normalized = homography;
                state.confidence = std::min(1.0F, last_detection_confidence_ + 0.05F);
                return state;
            }
        }
        if (followed.has_value() && followed->corroborated_sides >= 3) {
            previous_corners_ = orderQuadCorners(followed->corners, &previous_corners_);
        }
        ++missed_frames_;
        if (missed_frames_ <= config_.max_coast_frames) {
            state.status = PaperStatus::Degraded;
            state.corners_image = previous_corners_;
            state.confidence = static_cast<float>(
                0.5 * std::clamp(1.0 - static_cast<double>(missed_frames_) /
                                           static_cast<double>(std::max(1, config_.max_coast_frames)),
                                 0.0, 1.0));
            return state;
        }

        // The local edge search has exhausted its bounded coast window. Resume full-frame
        // detection, but retain the last trusted page outline so an inset shadow/print contour
        // cannot become a new page during global reacquisition.
        needs_full_edge_confirmation_ = false;
        needs_full_page_reacquisition_ = true;
        reacquisition_candidate_.reset();
        reacquisition_candidate_frames_ = 0;
        has_previous_corners_ = false;
        consecutive_detections_ = 0;
        previous_homography_.reset();
        if (!full_edge_confirmation_reference_.has_value()) {
            full_edge_confirmation_reference_ = previous_corners_;
        }
    }

    bool edge_follow_requires_detection = false;
    std::optional<Quad> partial_edge_seed;
    if (high_confidence && !periodic_due) {
        // Republishing the previous quad verbatim used to mean the published corners froze for
        // the whole detection interval: measured drift reached half the sheet (~212 px on a
        // 440 px sheet turning 10 deg/frame) while the state still reported `locked` with
        // confidence 1.0. Follow the four edges every frame instead - it costs a perimeter walk,
        // not a segmentation - and fall back to the stored quad only when the edges are not
        // confidently visible.
        //
        // Measured before letting the reported pen tip gate this path: forcing full detection while
        // writing made the published geometry WORSE, not better, on a sheet sliding under a stroke
        // (at 4/8/16 px of movement the fast fit was within 1.6-1.8 px while detection - smoothed
        // with temporal_smoothing_alpha, see below - landed 4.1/7.3/13.7 px away). The fast fit is
        // seeded from the previous quad and follows all four edges each frame, so a partially
        // supported side does not persist the way a periodic detection gap would. Leaving the tip
        // out of this branch is therefore deliberate.
        if (previous_homography_.has_value()) {
            const auto followed = trackQuadEdges(frame, previous_corners_, config_.edge_tracking);
            if (followed.has_value() && followed->corroborated_sides == 4) {
                const Quad refined = orderQuadCorners(followed->corners, &previous_corners_);
                auto homography = Homography::fromPointCorrespondences(refined, normalizedPaperCorners());
                if (homography.has_value()) {
                    tracked_rotation_since_detection_ += quadRotationBetween(previous_corners_, refined);
                    previous_corners_ = refined;
                    previous_homography_ = homography;
                    state.status = PaperStatus::Locked;
                    state.corners_image = refined;
                    state.image_to_normalized = homography;
                    state.confidence = std::min(1.0F, last_detection_confidence_ + 0.05F);
                    return state;
                }
            }
            if (followed.has_value() && followed->corroborated_sides >= 3) {
                // The contour path can recover a genuine edge that moves outside this search
                // window, so keep it available. The result is checked below for an inset contour
                // whose apparent edge moved farther than the fit could verify.
                partial_edge_seed = orderQuadCorners(followed->corners, &previous_corners_);
                edge_follow_requires_detection = true;
            }
            // A partial fit retains the old line for the unsupported side. Do not publish that
            // mixed geometry or coast it as Locked; run full contour detection and let its crop
            // validation either measure a new quad or mark the current map degraded.
            edge_follow_requires_detection = true;
        }
        const bool stroke_in_progress =
            pen_tip_normalized_.has_value() && pen_tip_normalized_->x >= -0.1F && pen_tip_normalized_->x <= 1.1F &&
            pen_tip_normalized_->y >= -0.1F && pen_tip_normalized_->y <= 1.1F;
        if (!stroke_in_progress && !edge_follow_requires_detection) {
            state.status = PaperStatus::Locked;
            state.corners_image = previous_corners_;
            state.image_to_normalized = previous_homography_;
            state.confidence = std::min(1.0F, last_detection_confidence_ + 0.05F);
            return state;
        }
    }

    // Hand detection the last geometry the tracker actually observed. previous_corners_ is updated
    // by the edge follower every frame, so it ALREADY follows the sheet's rotation; rotating it
    // again by tracked_rotation_since_detection_ predicted the next frame instead and handed
    // detection a reference one full interval ahead of the sheet. On a square sheet that extra turn
    // is exactly what picks a neighbouring corner, and the wrong permutation then becomes the new
    // reference (measured: a sheet truly at 48 deg produced a hint at 72 deg). The accumulated
    // rotation is only a diagnostic now.
    std::optional<Quad> identity_hint;
    if (has_previous_corners_) {
        identity_hint = previous_corners_;
    }
    const Detection detection = detectPaper(frame, config_, identity_hint.has_value() ? &*identity_hint : nullptr);
    tracked_rotation_since_detection_ = 0.0;
    frames_since_detection_ = 0;
    if (needs_full_page_reacquisition_) {
        if (detection.area_fraction <= 0.0) {
            // No complete page contour is available. Keep the address withheld and wait for
            // global evidence to change.
            reacquisition_candidate_.reset();
            reacquisition_candidate_frames_ = 0;
            state.status = PaperStatus::Lost;
            state.confidence = 0.0F;
            return state;
        }

        Quad candidate = detection.corners;
        if (full_edge_confirmation_reference_.has_value()) {
            candidate = orderQuadCorners(candidate, &*full_edge_confirmation_reference_);
            if (looksLikeInsetContourFragment(candidate, *full_edge_confirmation_reference_,
                                              config_.edge_tracking.max_corner_step_px)) {
                // A complete-looking contour inside the last trusted page is still an inset
                // shadow/print candidate, not evidence that the sheet was reacquired.
                reacquisition_candidate_.reset();
                reacquisition_candidate_frames_ = 0;
                state.status = PaperStatus::Lost;
                state.confidence = 0.0F;
                return state;
            }
        }
        if (reacquisition_candidate_.has_value()) {
            candidate = orderQuadCorners(candidate, &*reacquisition_candidate_);
            if (meanCornerDistance(candidate, *reacquisition_candidate_) <=
                kStableReacquisitionCornerDistancePx) {
                ++reacquisition_candidate_frames_;
            } else {
                reacquisition_candidate_frames_ = 1;
            }
        } else {
            reacquisition_candidate_frames_ = 1;
        }
        reacquisition_candidate_ = candidate;

        state.status = PaperStatus::Detecting;
        state.corners_image = candidate;
        state.confidence = detectionConfidence(detection);
        if (reacquisition_candidate_frames_ < std::max(1, config_.consecutive_detections_required)) {
            return state;
        }

        const auto homography = Homography::fromPointCorrespondences(candidate, normalizedPaperCorners());
        if (!homography.has_value()) {
            reacquisition_candidate_.reset();
            reacquisition_candidate_frames_ = 0;
            state.status = PaperStatus::Lost;
            state.confidence = 0.0F;
            return state;
        }

        needs_full_page_reacquisition_ = false;
        full_edge_confirmation_reference_.reset();
        reacquisition_candidate_.reset();
        reacquisition_candidate_frames_ = 0;
        needs_full_edge_confirmation_ = false;
        previous_corners_ = candidate;
        previous_homography_ = homography;
        has_previous_corners_ = true;
        missed_frames_ = 0;
        consecutive_detections_ = std::max(1, config_.consecutive_detections_required);
        last_detection_confidence_ = state.confidence;
        has_last_detection_confidence_ = true;
        state.status = PaperStatus::Locked;
        state.image_to_normalized = homography;
        state.confidence = std::min(1.0F, state.confidence + 0.05F);
        return state;
    }
    if (detection.area_fraction > 0.0 && partial_edge_seed.has_value() && previous_homography_.has_value() &&
        looksLikeInsetContourFragment(detection.corners, previous_corners_,
                                      config_.edge_tracking.max_corner_step_px)) {
        // A strong shadow inside the page can create a complete bright rectangle, despite one
        // physical edge being unobservable. Do not promote that smaller in-frame contour. Keep
        // confirmed sides only as a moving search seed and wait for the fourth physical edge.
        needs_full_edge_confirmation_ = true;
        full_edge_confirmation_reference_ = previous_corners_;
        previous_corners_ = *partial_edge_seed;
        ++missed_frames_;
        state.status = PaperStatus::Degraded;
        state.corners_image = previous_corners_;
        state.confidence = static_cast<float>(
            0.5 * std::clamp(1.0 - static_cast<double>(missed_frames_) /
                                       static_cast<double>(std::max(1, config_.max_coast_frames)),
                             0.0, 1.0));
        return state;
    }
    if (detection.area_fraction > 0.0) {
        Quad corners = detection.corners;
        if (!edge_follow_requires_detection && has_previous_corners_ &&
            meanCornerDistance(corners, previous_corners_) <= config_.max_smoothing_jump_px) {
            const float alpha = std::clamp(config_.temporal_smoothing_alpha, 0.0F, 1.0F);
            for (std::size_t i = 0; i < corners.size(); ++i) {
                corners[i].x = alpha * corners[i].x + (1.0F - alpha) * previous_corners_[i].x;
                corners[i].y = alpha * corners[i].y + (1.0F - alpha) * previous_corners_[i].y;
            }
        }

        auto homography = Homography::fromPointCorrespondences(corners, normalizedPaperCorners());
        if (homography.has_value()) {
            ++consecutive_detections_;
            missed_frames_ = 0;
            previous_corners_ = corners;
            previous_homography_ = homography;
            has_previous_corners_ = true;

            state.corners_image = corners;
            state.image_to_normalized = homography;
            const float detection_confidence = detectionConfidence(detection);
            last_detection_confidence_ = detection_confidence;
            has_last_detection_confidence_ = true;
            state.confidence = detection_confidence;
            state.status = consecutive_detections_ >= config_.consecutive_detections_required ? PaperStatus::Locked
                                                                                             : PaperStatus::Detecting;
            if (state.status == PaperStatus::Locked) {
                state.confidence = std::min(1.0F, state.confidence + 0.05F);
            }
            return state;
        }
    }

    consecutive_detections_ = 0;
    if (has_previous_corners_ && previous_homography_.has_value() && missed_frames_ < config_.max_coast_frames) {
        ++missed_frames_;
        state.status = PaperStatus::Degraded;
        state.corners_image = previous_corners_;
        const double remaining = 1.0 - static_cast<double>(missed_frames_) /
                                            static_cast<double>(std::max(1, config_.max_coast_frames));
        state.confidence = static_cast<float>(0.5 * std::clamp(remaining, 0.0, 1.0));
        return state;
    }

    has_previous_corners_ = false;
    previous_homography_.reset();
    missed_frames_ = 0;
    has_last_detection_confidence_ = false;
    last_detection_confidence_ = 0.0F;
    consecutive_detections_ = 0;
    state.status = PaperStatus::Lost;
    state.confidence = 0.0F;
    return state;
}

}  // namespace drawremake
