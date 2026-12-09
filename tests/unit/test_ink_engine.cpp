#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <vector>

#include "contact/contact_classifier.hpp"
#include "ink/ink_engine.hpp"
#include "ink/stroke_commit_trigger.hpp"
#include "tracking/pen_tracker.hpp"

namespace {

using drawremake::ContactAssessment;
using drawremake::ContactState;
using drawremake::InkEngine;
using drawremake::PenObservation;
using drawremake::PenTrackingState;
using drawremake::Point2f;

PenObservation pen(std::uint64_t sequence, Point2f normalized, bool visible = true,
                   PenTrackingState status = PenTrackingState::Tracking) {
    PenObservation observation;
    observation.sequence = sequence;
    observation.timestamp_ns = static_cast<drawremake::TimestampNs>(sequence) * 16'666'666;
    observation.status = status;
    observation.tip_normalized = normalized;
    observation.tip_visible = visible;
    observation.confidence = 0.9F;
    return observation;
}

ContactAssessment contact(std::uint64_t sequence, ContactState state, bool committed) {
    ContactAssessment assessment;
    assessment.sequence = sequence;
    assessment.timestamp_ns = static_cast<drawremake::TimestampNs>(sequence) * 16'666'666;
    assessment.state = state;
    assessment.touch_committed = committed;
    assessment.touch_probability = committed ? 0.9F : 0.1F;
    assessment.confidence = 0.9F;
    return assessment;
}

TEST(InkEngineTest, CommitsOnlyVisibleTouchPointsIntoActiveStroke) {
    InkEngine ink;
    ink.update(pen(0, {0.10F, 0.10F}), contact(0, ContactState::Touch, true));
    ink.update(pen(1, {0.12F, 0.12F}), contact(1, ContactState::Touch, true));
    ink.update(pen(2, {0.20F, 0.20F}), contact(2, ContactState::Uncertain, false));
    ink.update(pen(3, {0.21F, 0.21F}), contact(3, ContactState::Hover, false));

    const auto strokes = ink.strokes();
    ASSERT_EQ(strokes.size(), 1U);
    ASSERT_EQ(strokes[0].points.size(), 2U);
    EXPECT_NEAR(strokes[0].points[0].position_normalized.x, 0.10F, 1e-6F);
    EXPECT_NEAR(strokes[0].points[1].position_normalized.y, 0.12F, 1e-6F);
}

TEST(InkEngineTest, StartsNewStrokeAfterContactGap) {
    InkEngine ink;
    ink.update(pen(0, {0.10F, 0.10F}), contact(0, ContactState::Touch, true));
    ink.update(pen(1, {0.20F, 0.20F}), contact(1, ContactState::Hover, false));
    ink.update(pen(2, {0.30F, 0.30F}), contact(2, ContactState::Touch, true));

    const auto strokes = ink.strokes();
    ASSERT_EQ(strokes.size(), 2U);
    EXPECT_EQ(strokes[0].points.size(), 1U);
    EXPECT_EQ(strokes[1].points.size(), 1U);
    EXPECT_FALSE(strokes[0].active);
    EXPECT_TRUE(strokes[1].active);
}

TEST(InkEngineTest, RejectsCoastingAndLowConfidencePointsEvenWhenTouchIsCommitted) {
    InkEngine ink;
    auto coasting = pen(0, {0.10F, 0.10F}, false, PenTrackingState::Coasting);
    ink.update(coasting, contact(0, ContactState::Touch, true));

    auto weak = pen(1, {0.11F, 0.11F});
    weak.confidence = 0.05F;
    ink.update(weak, contact(1, ContactState::Touch, true));

    EXPECT_TRUE(ink.strokes().empty());
}

TEST(InkEngineTest, SuppressesSubPixelDuplicateNormalizedPoints) {
    InkEngine ink;
    ink.update(pen(0, {0.10F, 0.10F}), contact(0, ContactState::Touch, true));
    ink.update(pen(1, {0.1002F, 0.1001F}), contact(1, ContactState::Touch, true));
    ink.update(pen(2, {0.1030F, 0.1030F}), contact(2, ContactState::Touch, true));

    ASSERT_EQ(ink.strokes().size(), 1U);
    EXPECT_EQ(ink.strokes()[0].points.size(), 2U);
}

TEST(StrokeCommitTriggerTest, EmitsSingleCommitAfterSettleAndPenExit) {
    InkEngine ink;
    drawremake::StrokeCommitTrigger trigger(
        drawremake::StrokeCommitConfig{.settle_duration_ns = 500'000'000, .min_points = 3});

    std::vector<Point2f> pts{{0.20F, 0.30F}, {0.25F, 0.32F}, {0.30F, 0.35F}};
    for (std::size_t i = 0; i < pts.size(); ++i) {
        const auto p = pen(i, pts[i]);
        const auto events = ink.update(p, contact(i, ContactState::Touch, true));
        EXPECT_FALSE(trigger.update(i, p.timestamp_ns, events, &p).has_value());
    }

    // After settle duration, pen is still resting inside the bbox -> hold commit.
    const auto pen_inside = pen(40, {0.26F, 0.33F});
    EXPECT_FALSE(trigger.update(40, pen_inside.timestamp_ns, {}, &pen_inside).has_value());

    // Pen moves away -> commit fires immediately with exact normalized bbox.
    const auto pen_away = pen(41, {0.80F, 0.80F});
    const auto commit = trigger.update(41, pen_away.timestamp_ns, {}, &pen_away);
    ASSERT_TRUE(commit.has_value());
    EXPECT_EQ(commit->commit_id, 1U);
    EXPECT_EQ(commit->point_count, 3);
    EXPECT_FLOAT_EQ(commit->bbox_normalized.x1, 0.20F);
    EXPECT_FLOAT_EQ(commit->bbox_normalized.y1, 0.30F);
    EXPECT_FLOAT_EQ(commit->bbox_normalized.x2, 0.30F);
    EXPECT_FLOAT_EQ(commit->bbox_normalized.y2, 0.35F);

    // Subsequent idle frame does not re-emit.
    EXPECT_FALSE(trigger.update(42, pen(42, {0.80F, 0.80F}).timestamp_ns, {}, &pen_away).has_value());
}

drawremake::InkEvent pointEvent(std::uint64_t sequence, drawremake::TimestampNs timestamp_ns, Point2f position) {
    drawremake::InkEvent event;
    event.kind = drawremake::InkEventKind::PointCommitted;
    event.sequence = sequence;
    event.timestamp_ns = timestamp_ns;
    event.point = drawremake::InkPoint{position, timestamp_ns, 0.9F};
    return event;
}

TEST(StrokeCommitTriggerTest, NonFinitePointDoesNotPoisonBboxOrPenGuard) {
    drawremake::StrokeCommitTrigger trigger(
        drawremake::StrokeCommitConfig{.settle_duration_ns = 500'000'000, .min_points = 2});
    const float nan = std::numeric_limits<float>::quiet_NaN();

    // A NaN point first in the block must not turn the bbox into NaN.
    const std::vector<drawremake::InkEvent> block{pointEvent(0, 0, {nan, 0.5F}),
                                                 pointEvent(1, 100'000'000, {0.20F, 0.30F}),
                                                 pointEvent(2, 200'000'000, {0.30F, 0.40F})};
    EXPECT_FALSE(trigger.update(2, 200'000'000, block).has_value());

    // Settled, but the pen is still inside the valid part of the bbox: hold the commit.
    const auto pen_inside = pen(72, {0.25F, 0.35F});
    EXPECT_FALSE(trigger.update(72, pen_inside.timestamp_ns, {}, &pen_inside).has_value());

    const auto pen_away = pen(80, {0.90F, 0.90F});
    const auto commit = trigger.update(80, pen_away.timestamp_ns, {}, &pen_away);
    ASSERT_TRUE(commit.has_value());
    EXPECT_EQ(commit->point_count, 2);
    EXPECT_FLOAT_EQ(commit->bbox_normalized.x1, 0.20F);
    EXPECT_FLOAT_EQ(commit->bbox_normalized.y1, 0.30F);
    EXPECT_FLOAT_EQ(commit->bbox_normalized.x2, 0.30F);
    EXPECT_FLOAT_EQ(commit->bbox_normalized.y2, 0.40F);
}

}  // namespace
