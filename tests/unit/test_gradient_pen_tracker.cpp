#include <gtest/gtest.h>

#include "capture/synthetic_frame_source.hpp"
#include "paper/paper_tracker.hpp"
#include "tracking/gradient_pen_tracker.hpp"

namespace {

using drawremake::GradientPenTracker;
using drawremake::GradientPenTrackerConfig;
using drawremake::PaperState;
using drawremake::PaperTracker;
using drawremake::PaperTrackerConfig;
using drawremake::PenTrackingState;
using drawremake::Point2f;
using drawremake::SyntheticFrameSource;
using drawremake::SyntheticSceneSpec;

PaperState fixedPaper(PaperTracker& paper_tracker, const drawremake::FramePacket& frame) {
    return paper_tracker.update(frame);
}

PaperTracker fixedPaperTracker(const SyntheticSceneSpec& spec) {
    PaperTrackerConfig config;
    config.fixed_corners_normalized = spec.paper_corners_normalized;
    return PaperTracker(config);
}

Point2f seedTipImage(const SyntheticSceneSpec& spec, const PaperState& paper) {
    const auto normalized_to_image = paper.image_to_normalized->inverted();
    EXPECT_TRUE(normalized_to_image.has_value());
    return normalized_to_image->apply(spec.pen_start_normalized);
}

GradientPenTrackerConfig seedConfig(const Point2f& tip_image) {
    GradientPenTrackerConfig config;
    config.seed_sequence = 0;
    config.seed_tip_image = tip_image;
    return config;
}

TEST(GradientPenTrackerTest, TracksMovingSyntheticPenInPaperCoordinates) {
    SyntheticSceneSpec spec;
    spec.frame_count = 30;
    spec.pen_enabled = true;
    SyntheticFrameSource source(spec);
    auto paper_tracker = fixedPaperTracker(spec);

    const auto first = source.next();
    ASSERT_TRUE(first.has_value());
    const auto first_paper = fixedPaper(paper_tracker, *first);
    GradientPenTracker tracker(seedConfig(seedTipImage(spec, first_paper)));
    drawremake::PenObservation last = tracker.update(*first, first_paper);

    while (const auto frame = source.next()) {
        const auto paper = fixedPaper(paper_tracker, *frame);
        last = tracker.update(*frame, paper);
    }

    EXPECT_EQ(last.status, PenTrackingState::Tracking);
    EXPECT_TRUE(last.tip_visible);
    ASSERT_TRUE(last.tip_normalized.has_value());
    EXPECT_NEAR(last.tip_normalized->x, spec.pen_end_normalized.x, 0.025F);
    EXPECT_NEAR(last.tip_normalized->y, spec.pen_end_normalized.y, 0.025F);
}

TEST(GradientPenTrackerTest, CoastingDoesNotClaimVisibilityAndCanRecoverAfterShortOcclusion) {
    SyntheticSceneSpec spec;
    spec.frame_count = 9;
    spec.pen_enabled = true;
    spec.pen_start_normalized = {0.42F, 0.42F};
    spec.pen_end_normalized = spec.pen_start_normalized;
    spec.pen_hidden_start_frame = 4;
    spec.pen_hidden_end_frame = 6;
    SyntheticFrameSource source(spec);
    auto paper_tracker = fixedPaperTracker(spec);

    const auto first = source.next();
    ASSERT_TRUE(first.has_value());
    const auto first_paper = fixedPaper(paper_tracker, *first);
    GradientPenTracker tracker(seedConfig(seedTipImage(spec, first_paper)));
    (void)tracker.update(*first, first_paper);

    bool saw_coasting_without_visibility = false;
    bool recovered = false;
    bool lost = false;
    while (const auto frame = source.next()) {
        const auto paper = fixedPaper(paper_tracker, *frame);
        const auto observation = tracker.update(*frame, paper);
        if (frame->sequence >= 4 && frame->sequence < 6 && observation.status == PenTrackingState::Coasting) {
            saw_coasting_without_visibility = saw_coasting_without_visibility || !observation.tip_visible;
            EXPECT_FALSE(observation.tip_image.has_value());
        }
        lost = lost || observation.status == PenTrackingState::Lost;
        if (frame->sequence >= 6 && observation.status == PenTrackingState::Tracking && observation.tip_visible) {
            recovered = true;
        }
    }

    EXPECT_TRUE(saw_coasting_without_visibility);
    EXPECT_TRUE(recovered);
    EXPECT_FALSE(lost);
}

}  // namespace
