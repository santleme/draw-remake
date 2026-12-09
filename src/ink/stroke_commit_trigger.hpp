#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "core/frame.hpp"
#include "core/geometry.hpp"
#include "ink/ink_engine.hpp"
#include "tracking/pen_tracker.hpp"

namespace drawremake {

struct StrokeCommitConfig {
    TimestampNs settle_duration_ns = 600'000'000;  // 600 ms without new ink
    int min_points = 4;
    float pen_guard_margin = 0.04F;
};

struct StrokeCommitEvent {
    std::uint64_t commit_id = 0;
    std::uint64_t sequence = 0;
    TimestampNs timestamp_ns = 0;
    NormalizedRect bbox_normalized{};
    int point_count = 0;
};

// Sistema 1 -> Sistema 2 commit trigger driven directly by InkEngine strokes.
// Zero pixel heuristics: accumulates the normalized bbox of committed ink points
// and fires a single clean commit once writing pauses and the pen leaves the bbox.
class StrokeCommitTrigger {
public:
    explicit StrokeCommitTrigger(StrokeCommitConfig config = {}) : config_(config) {}

    [[nodiscard]] std::optional<StrokeCommitEvent> update(std::uint64_t sequence,
                                                          TimestampNs timestamp_ns,
                                                          const std::vector<InkEvent>& ink_events,
                                                          const PenObservation* pen = nullptr) {
        for (const auto& ev : ink_events) {
            if (ev.kind != InkEventKind::PointCommitted) {
                continue;
            }
            // std::clamp returns NaN for NaN input, and min/max keep it: one NaN point would poison the bbox
            // and silently disable the pen guard. A point without a finite position bounds nothing.
            if (!std::isfinite(ev.point.position_normalized.x) || !std::isfinite(ev.point.position_normalized.y)) {
                continue;
            }
            const float x = std::clamp(ev.point.position_normalized.x, 0.0F, 1.0F);
            const float y = std::clamp(ev.point.position_normalized.y, 0.0F, 1.0F);
            if (!has_pending_) {
                pending_bbox_ = {x, y, x, y};
                has_pending_ = true;
            } else {
                pending_bbox_.x1 = std::min(pending_bbox_.x1, x);
                pending_bbox_.y1 = std::min(pending_bbox_.y1, y);
                pending_bbox_.x2 = std::max(pending_bbox_.x2, x);
                pending_bbox_.y2 = std::max(pending_bbox_.y2, y);
            }
            ++pending_points_;
            last_ink_ts_ = ev.timestamp_ns;
        }

        if (!has_pending_ || pending_points_ < config_.min_points) {
            return std::nullopt;
        }
        if (timestamp_ns - last_ink_ts_ < config_.settle_duration_ns) {
            return std::nullopt;
        }
        if (pen != nullptr && pen->status == PenTrackingState::Tracking && pen->tip_normalized.has_value()) {
            const float m = config_.pen_guard_margin;
            const auto& p = *pen->tip_normalized;
            if (p.x >= pending_bbox_.x1 - m && p.x <= pending_bbox_.x2 + m &&
                p.y >= pending_bbox_.y1 - m && p.y <= pending_bbox_.y2 + m) {
                return std::nullopt;
            }
        }

        StrokeCommitEvent out;
        out.commit_id = next_commit_id_++;
        out.sequence = sequence;
        out.timestamp_ns = timestamp_ns;
        out.bbox_normalized = pending_bbox_;
        out.point_count = pending_points_;
        reset();
        return out;
    }

    void reset() {
        has_pending_ = false;
        pending_points_ = 0;
        pending_bbox_ = {};
        last_ink_ts_ = 0;
    }

private:
    StrokeCommitConfig config_;
    bool has_pending_ = false;
    int pending_points_ = 0;
    NormalizedRect pending_bbox_{};
    TimestampNs last_ink_ts_ = 0;
    std::uint64_t next_commit_id_ = 1;
};

}  // namespace drawremake
