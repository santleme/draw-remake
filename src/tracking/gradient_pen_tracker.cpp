#include "tracking/gradient_pen_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace drawremake {
namespace {

cv::Mat grayView(const FramePacket& frame) {
    const int type = frame.format == PixelFormat::Gray8 ? CV_8UC1 : CV_8UC3;
    return cv::Mat(frame.height, frame.width, type, const_cast<std::byte*>(frame.data()),
                   static_cast<std::size_t>(frame.stride_bytes));
}

// Float gray crop of `size` x `size` centered on `center`; empty when the window leaves the frame.
cv::Mat cropGray(const FramePacket& frame, const cv::Mat& view, cv::Point center, int size) {
    const cv::Rect rect(center.x - size / 2, center.y - size / 2, size, size);
    if (rect.x < 0 || rect.y < 0 || rect.x + size > frame.width || rect.y + size > frame.height) {
        return {};
    }
    cv::Mat gray;
    if (frame.format == PixelFormat::Gray8) {
        gray = view(rect);
    } else {
        cv::cvtColor(view(rect), gray, frame.format == PixelFormat::Bgr8 ? cv::COLOR_BGR2GRAY : cv::COLOR_RGB2GRAY);
    }
    cv::Mat out;
    gray.convertTo(out, CV_32F);
    return out;
}

struct LkResult {
    cv::Point2f flow{};
    float texture = 0.0F;
    float residual = 1.0F;
};

// Translation-only pyramidal Lucas-Kanade between two same-sized patches.
LkResult lucasKanade(const cv::Mat& prev, const cv::Mat& cur, int levels, int iterations) {
    std::vector<cv::Mat> p{prev};
    std::vector<cv::Mat> c{cur};
    for (int l = 1; l < levels; ++l) {
        p.emplace_back();
        c.emplace_back();
        cv::pyrDown(p[static_cast<std::size_t>(l) - 1], p.back());
        cv::pyrDown(c[static_cast<std::size_t>(l) - 1], c.back());
    }
    LkResult result;
    cv::Point2f d{};
    for (int l = levels - 1; l >= 0; --l) {
        const cv::Mat& t = p[static_cast<std::size_t>(l)];
        const cv::Mat& image = c[static_cast<std::size_t>(l)];
        cv::Mat gx;
        cv::Mat gy;
        cv::Sobel(t, gx, CV_32F, 1, 0, 3, 1.0 / 8.0);
        cv::Sobel(t, gy, CV_32F, 0, 1, 3, 1.0 / 8.0);
        cv::Mat window;
        cv::getGaussianKernel(t.rows, t.rows * 0.35, CV_32F).copyTo(window);
        const cv::Mat w = window * window.t();
        const cv::Mat wgx = gx.mul(w);
        const cv::Mat wgy = gy.mul(w);
        const double a = wgx.dot(gx);
        const double b = wgx.dot(gy);
        const double e = wgy.dot(gy);
        const double det = a * e - b * b;
        const double trace = a + e;
        const double eig_min = 0.5 * (trace - std::sqrt(std::max(0.0, trace * trace - 4.0 * det)));
        result.texture = static_cast<float>(eig_min / cv::sum(w)[0] * 255.0);
        if (det < 1e-3) {
            result.texture = 0.0F;
            return result;
        }
        for (int it = 0; it < iterations; ++it) {
            cv::Mat shifted;
            cv::getRectSubPix(image, t.size(),
                              cv::Point2f(static_cast<float>(t.cols) * 0.5F - 0.5F + d.x,
                                          static_cast<float>(t.rows) * 0.5F - 0.5F + d.y),
                              shifted);
            const cv::Mat gt = shifted - t;
            const double bx = -wgx.dot(gt);
            const double by = -wgy.dot(gt);
            const auto dx = static_cast<float>((e * bx - b * by) / det);
            const auto dy = static_cast<float>((a * by - b * bx) / det);
            d += cv::Point2f(dx, dy);
            if (std::abs(dx) + std::abs(dy) < 0.01F) {
                break;
            }
        }
        if (l > 0) {
            d *= 2.0F;
        } else {
            cv::Mat shifted;
            cv::getRectSubPix(image, t.size(),
                              cv::Point2f(static_cast<float>(t.cols) * 0.5F - 0.5F + d.x,
                                          static_cast<float>(t.rows) * 0.5F - 0.5F + d.y),
                              shifted);
            const cv::Mat gt = shifted - t;
            const double num = cv::sum(w.mul(gt).mul(gt))[0];
            const double den = cv::sum(w.mul(t - cv::mean(t)[0]).mul(t - cv::mean(t)[0]))[0] + 1.0;
            result.residual = static_cast<float>(std::min(1.0, num / den));
        }
    }
    result.flow = d;
    return result;
}

struct Axis {
    cv::Point2f direction{};  // unit, sign arbitrary
    float coherence = 0.0F;
};

// Pen edges are parallel lines, so the dominant gradient direction is perpendicular to the pen axis.
Axis structureTensorAxis(const cv::Mat& gx, const cv::Mat& gy) {
    cv::Mat window;
    cv::getGaussianKernel(gx.rows, gx.rows * 0.30, CV_32F).copyTo(window);
    const cv::Mat w = window * window.t();
    const double jxx = w.dot(gx.mul(gx));
    const double jxy = w.dot(gx.mul(gy));
    const double jyy = w.dot(gy.mul(gy));
    const double theta = 0.5 * std::atan2(2.0 * jxy, jxx - jyy);  // dominant gradient angle
    const double root = std::sqrt((jxx - jyy) * (jxx - jyy) + 4.0 * jxy * jxy);
    Axis axis;
    axis.direction = {static_cast<float>(-std::sin(theta)), static_cast<float>(std::cos(theta))};
    axis.coherence = jxx + jyy > 1e-6 ? static_cast<float>(root / (jxx + jyy)) : 0.0F;
    return axis;
}

float sampleAt(const cv::Mat& image, float x, float y) {
    if (x < 0.0F || y < 0.0F || x > static_cast<float>(image.cols - 1) || y > static_cast<float>(image.rows - 1)) {
        return 0.0F;
    }
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const int x1 = std::min(x0 + 1, image.cols - 1);
    const int y1 = std::min(y0 + 1, image.rows - 1);
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);
    return (1 - fy) * ((1 - fx) * image.at<float>(y0, x0) + fx * image.at<float>(y0, x1)) +
           fy * ((1 - fx) * image.at<float>(y1, x0) + fx * image.at<float>(y1, x1));
}

// Mean gradient energy in a thin strip around the axis, from distance s0 to s1 along `u` from `origin`.
float stripEnergy(const cv::Mat& mag, cv::Point2f origin, cv::Point2f u, float s0, float s1) {
    const cv::Point2f v(-u.y, u.x);
    float sum = 0.0F;
    int n = 0;
    for (float s = s0; s <= s1; s += 1.0F) {
        for (float t = -3.0F; t <= 3.0F; t += 1.5F) {
            const cv::Point2f q = origin + u * s + v * t;
            sum += sampleAt(mag, q.x, q.y);
            ++n;
        }
    }
    return n > 0 ? sum / static_cast<float>(n) : 0.0F;
}

}  // namespace

PenObservation GradientPenTracker::update(const FramePacket& frame, const PaperState& paper) {
    PenObservation observation;
    observation.sequence = frame.sequence;
    observation.timestamp_ns = frame.timestamp_ns;
    const auto weakEvidence = [this, &observation](float confidence) {
        observation.confidence = std::clamp(confidence, 0.0F, 1.0F);
        observation.tip_visible = false;
        if (tracking_ && coast_frames_ < config_.max_coast_frames) {
            ++coast_frames_;
            observation.status = PenTrackingState::Coasting;
        } else {
            tracking_ = false;
            coast_frames_ = 0;
            observation.status = PenTrackingState::Lost;
        }
        return observation;
    };
    if (!frame.isValid() || !paper.image_to_normalized.has_value()) {
        tracking_ = false;
        coast_frames_ = 0;
        return observation;
    }
    const cv::Mat view = grayView(frame);
    const int patch = config_.patch_px;
    const int radius = config_.axis_radius_px;
    const int window = 2 * radius + 1;

    cv::Point2f tip;
    float quality = 1.0F;
    cv::Point2f motion{};
    const bool seeding = !seeded_ && frame.sequence >= config_.seed_sequence;
    if (seeding) {
        seeded_ = true;
        tip = {config_.seed_tip_image.x, config_.seed_tip_image.y};
    } else if (tracking_) {
        const cv::Mat cur = cropGray(frame, view, cv::Point(prev_x_, prev_y_), patch);
        if (cur.empty()) {
            return weakEvidence(0.0F);
        }
        const LkResult lk = lucasKanade(cv::Mat(patch, patch, CV_32F, prev_patch_.data()), cur, config_.pyramid_levels, config_.lk_iterations);
        if (lk.texture < config_.min_lk_texture || lk.residual > config_.max_lk_residual) {
            return weakEvidence(0.0F);
        }
        quality = 1.0F - lk.residual;
        motion = lk.flow;
        tip = {tip_.x + motion.x, tip_.y + motion.y};
    } else {
        return observation;
    }

    cv::Point2f axis_image{};
    float axis_confidence = 0.0F;
    float confidence = std::clamp(quality, 0.0F, 1.0F);
    if (config_.axis_gate_enabled) {
        const cv::Point center(static_cast<int>(std::lround(tip.x)), static_cast<int>(std::lround(tip.y)));
        const cv::Mat local = cropGray(frame, view, center, window + 2 * config_.tip_search_px);
        if (local.empty()) {
            return weakEvidence(0.0F);
        }
        cv::Mat gx;
        cv::Mat gy;
        cv::Sobel(local, gx, CV_32F, 1, 0, 3, 1.0 / 8.0);
        cv::Sobel(local, gy, CV_32F, 0, 1, 3, 1.0 / 8.0);
        cv::Mat mag;
        cv::magnitude(gx, gy, mag);
        const cv::Rect core(config_.tip_search_px, config_.tip_search_px, window, window);
        Axis axis = structureTensorAxis(gx(core), gy(core));
        if (axis.coherence < config_.min_axis_coherence) {
            return weakEvidence(axis.coherence);
        }

        // Local frame of `local`: pixel (c, c) is `center`.
        const float c = static_cast<float>(local.cols / 2);
        const cv::Point2f origin(c + (tip.x - static_cast<float>(center.x)), c + (tip.y - static_cast<float>(center.y)));
        cv::Point2f u = axis.direction;
        if (tracking_) {
            // Sign continuity with the previous axis (tip -> body).
            if (u.x * axis_.x + u.y * axis_.y < 0.0F) {
                u = -u;
            }
        } else {
            // Seeded on the tip: the body extends behind it, so the side with more energy is the body.
            if (stripEnergy(mag, origin, u, 4.0F, 20.0F) < stripEnergy(mag, origin, -u, 4.0F, 20.0F)) {
                u = -u;
            }
        }

        // E(s) = l1 * E_image + l3 * s^2 along the axis; E_geometry is the axis itself (s moves on the line).
        float best_s = 0.0F;
        float best_cost = 1e30F;
        for (float s = -static_cast<float>(config_.tip_search_px); s <= static_cast<float>(config_.tip_search_px);
             s += 0.5F) {
            const cv::Point2f p = origin + u * s;
            const float body = stripEnergy(mag, p, u, 2.0F, 12.0F);
            const float beyond = stripEnergy(mag, p, -u, 2.0F, 8.0F);
            const float cost = -config_.lambda_image * (body - beyond) + config_.lambda_motion * s * s;
            if (cost < best_cost) {
                best_cost = cost;
                best_s = s;
            }
        }
        tip = {tip.x + (-u.x) * best_s, tip.y + (-u.y) * best_s};

        axis_image = u;
        axis_confidence = axis.coherence;
        confidence = std::clamp(axis.coherence * quality, 0.0F, 1.0F);
    }
    if (confidence < config_.min_confidence) {
        return weakEvidence(confidence);
    }

    const cv::Point next_center(static_cast<int>(std::lround(tip.x)), static_cast<int>(std::lround(tip.y)));
    cv::Mat next_patch = cropGray(frame, view, next_center, patch);
    if (next_patch.empty()) {
        return weakEvidence(0.0F);
    }
    if (config_.update_template || prev_patch_.empty()) {
        prev_patch_.assign(next_patch.begin<float>(), next_patch.end<float>());
    }
    prev_x_ = next_center.x;
    prev_y_ = next_center.y;
    tip_ = {tip.x, tip.y};
    axis_ = {axis_image.x, axis_image.y};
    tracking_ = true;
    coast_frames_ = 0;

    observation.status = PenTrackingState::Tracking;
    observation.tip_image = tip_;
    observation.tip_image_raw = tip_;
    observation.tip_normalized = paper.image_to_normalized->apply(tip_);
    if (config_.axis_gate_enabled) {
        observation.axis_image = axis_;
    }
    observation.tip_visible = true;
    observation.confidence = confidence;
    observation.axis_confidence = axis_confidence;
    return observation;
}

}  // namespace drawremake
