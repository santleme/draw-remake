#include "paper/paper_tracker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <utility>
#include <vector>

#include "core/corner_ordering.hpp"
#include "core/frame_view.hpp"

namespace drawremake {
namespace {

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

// One run of contour points that sits on the same frame border.
struct BorderContact {
    int edge = 0;              // 0 left, 1 top, 2 right, 3 bottom
    int from_px = 0;           // extent along the border, in the same units as the contour
    int to_px = 0;
};

// Is there a real sheet/background transition in the original image, within `band_px` of `edge`,
// over the tangent range [from_px, to_px]?
//
// `from_px`/`to_px`/`band_px` are in CONTOUR (processed image) coordinates; the samples are taken
// from `original` at its own scale. Mixing the two scales was once a silent bug: a 6 px margin on a
// 1920-wide frame was walked for 7 px in a 480-wide image, six real pixels, and never reached the
// transition, so every narrow margin read as a cut.
bool originalShowsSheetEdgeInSpan(const cv::Mat& gray,
                                  const int edge,
                                  const int from_px,
                                  const int to_px,
                                  const int band_px,
                                  const int processed_width,
                                  const int processed_height) {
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
    int lines_with_step = 0;
    for (int line = 0; line < kLines; ++line) {
        const int offset = first + (last - first) * line / std::max(1, kLines - 1);
        double previous = -1.0;
        double biggest = 0.0;
        for (int step = 0; step <= band; ++step) {
            int x = 0;
            int y = 0;
            switch (edge) {
                case 0: x = step; y = offset; break;
                case 1: x = offset; y = step; break;
                case 2: x = width - 1 - step; y = offset; break;
                default: x = offset; y = height - 1 - step; break;
            }
            const double value = static_cast<double>(gray.at<unsigned char>(y, x));
            if (previous >= 0.0) {
                biggest = std::max(biggest, std::abs(value - previous));
            }
            previous = value;
        }
        if (biggest >= 40.0) {
            ++lines_with_step;
        }
    }
    // Every sampled line of a real margin crosses the step; requiring most of them tolerates a
    // stray pixel without letting a single lucky line carry the whole side.
    return lines_with_step * 3 >= kLines * 2;
}

bool coincidesWithFrameBorder(const std::vector<cv::Point>& contour,
                              const int width,
                              const int height,
                              const PaperTrackerConfig& config,
                              const cv::Mat& original = cv::Mat()) {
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
        if (original.empty()) {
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
                    original, edge, 0,
                    (edge == 0 || edge == 2) ? height - 1 : width - 1, contour_band, width, height);
            } else {
                for (const BorderContact& contact : list) {
                    if (originalShowsSheetEdgeInSpan(original, edge, contact.from_px,
                                                     contact.to_px, contour_band, width, height)) {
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
    } else if (frame.format == PixelFormat::Bgr8) {
        cv::cvtColor(view, gray, cv::COLOR_BGR2GRAY);
    } else {
        cv::cvtColor(view, gray, cv::COLOR_RGB2GRAY);
    }

    double min_intensity = 0.0;
    double max_intensity = 0.0;
    cv::minMaxLoc(gray, &min_intensity, &max_intensity);
    if (max_intensity - min_intensity < 20.0) {
        return result;
    }

    double scale = 1.0;
    cv::Mat processing = gray;
    if (config.detection_width > 0 && gray.cols > config.detection_width) {
        scale = static_cast<double>(config.detection_width) / static_cast<double>(gray.cols);
        const int resized_height = std::max(1, static_cast<int>(std::lround(static_cast<double>(gray.rows) * scale)));
        cv::resize(gray, processing, cv::Size(config.detection_width, resized_height), 0.0, 0.0, cv::INTER_AREA);
    }

    cv::Mat blurred;
    cv::GaussianBlur(processing, blurred, cv::Size(5, 5), 0.0);
    cv::Mat mask;
    cv::threshold(blurred, mask, 0.0, 255.0, cv::THRESH_BINARY + cv::THRESH_OTSU);

    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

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
            if (coincidesWithFrameBorder(contour, processing.cols, processing.rows, config, gray)) {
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
    if (best_corners.empty()) {
        const std::vector<cv::Point>* fallback_source = nullptr;
        double fallback_area = 0.0;
        double fallback_solidity = 0.0;
        best_corners = largestContourRectangle(contours, minimum_area, fallback_area, fallback_solidity, fallback_source);
        // Same criterion as the quad path: the frame itself must never become the sheet.
        if (fallback_source != nullptr &&
            coincidesWithFrameBorder(*fallback_source, processing.cols, processing.rows, config, gray)) {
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
        previous_corners_ = orderQuadCorners(calibrated, nullptr);
        has_previous_corners_ = true;
    }

    const auto fit = trackQuadEdges(frame, previous_corners_, config_.edge_tracking);
    if (fit.has_value()) {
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
            if (followed.has_value()) {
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
        }
        const bool stroke_in_progress =
            pen_tip_normalized_.has_value() && pen_tip_normalized_->x >= -0.1F && pen_tip_normalized_->x <= 1.1F &&
            pen_tip_normalized_->y >= -0.1F && pen_tip_normalized_->y <= 1.1F;
        if (!stroke_in_progress) {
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
    if (detection.area_fraction > 0.0) {
        Quad corners = detection.corners;
        if (has_previous_corners_ &&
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
