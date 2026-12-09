#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "capture/synthetic_frame_source.hpp"
#include "paper/paper_tracker.hpp"
#include "tracking/pen_detector.hpp"
#include "tracking/pen_tracker.hpp"

namespace {

using drawremake::PaperTracker;
using drawremake::PenTracker;
using drawremake::PenTrackerConfig;
using drawremake::PenTrackingState;
using drawremake::Point2f;
using drawremake::SyntheticFrameSource;
using drawremake::SyntheticSceneSpec;

Point2f expectedPenPosition(const SyntheticSceneSpec& spec, std::uint64_t sequence) {
    const float denominator = static_cast<float>(spec.frame_count > 1 ? spec.frame_count - 1 : 1);
    const float t = static_cast<float>(sequence) / denominator;
    return {spec.pen_start_normalized.x + t * (spec.pen_end_normalized.x - spec.pen_start_normalized.x),
            spec.pen_start_normalized.y + t * (spec.pen_end_normalized.y - spec.pen_start_normalized.y)};
}

drawremake::PaperTrackerConfig fixedPaperConfig(const SyntheticSceneSpec& spec) {
    drawremake::PaperTrackerConfig config;
    config.fixed_corners_normalized = spec.paper_corners_normalized;
    return config;
}

drawremake::FramePacket makeGrayPenFrame(std::uint64_t sequence, int real_tip_x, bool horizontal,
                                         bool real_visible, bool printed_line) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width * height), std::byte{240});
    const auto fill = [&pixels](int x0, int y0, int x1, int y1) {
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                pixels[static_cast<std::size_t>(y * width + x)] = std::byte{20};
            }
        }
    };
    if (real_visible && horizontal) {
        fill(150, 198, 251, 203);
    } else if (real_visible) {
        fill(real_tip_x - 2, 100, real_tip_x + 3, 201);
    }
    if (printed_line) {
        fill(390, 158, 461, 163);
    }
    return drawremake::FramePacket::fromVector(sequence, static_cast<std::int64_t>(sequence) * 16'666'666,
                                                width, height, drawremake::PixelFormat::Gray8,
                                                std::move(pixels));
}

TEST(PenTrackerTest, AssistedAcquisitionProducesVisibleTipInPaperCoordinates) {
    SyntheticSceneSpec spec;
    spec.frame_count = 2;
    spec.pen_enabled = true;
    SyntheticFrameSource source(spec);
    const auto frame = source.next();
    ASSERT_TRUE(frame.has_value());

    PaperTracker paper_tracker(fixedPaperConfig(spec));
    const auto paper = paper_tracker.update(*frame);

    PenTrackerConfig config;
    config.assisted_tip_normalized = spec.pen_start_normalized;
    PenTracker tracker(config);
    const auto observation = tracker.update(*frame, paper);

    EXPECT_EQ(observation.status, PenTrackingState::Tracking);
    EXPECT_TRUE(observation.tip_visible);
    ASSERT_TRUE(observation.tip_image.has_value());
    ASSERT_TRUE(observation.tip_normalized.has_value());
    EXPECT_NEAR(observation.tip_normalized->x, spec.pen_start_normalized.x, 0.03F);
    EXPECT_NEAR(observation.tip_normalized->y, spec.pen_start_normalized.y, 0.03F);
    EXPECT_GT(observation.confidence, 0.4F);
}

TEST(PenTrackerTest, TracksMovingSyntheticPenWithSmallNormalizedError) {
    SyntheticSceneSpec spec;
    spec.frame_count = 12;
    spec.pen_enabled = true;
    spec.pen_start_normalized = {0.30F, 0.32F};
    spec.pen_end_normalized = {0.62F, 0.57F};
    SyntheticFrameSource source(spec);

    PaperTracker paper_tracker(fixedPaperConfig(spec));
    PenTrackerConfig config;
    config.assisted_tip_normalized = spec.pen_start_normalized;
    PenTracker tracker(config);
    drawremake::PenObservation last;

    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        last = tracker.update(*frame, paper);
    }

    const Point2f expected = expectedPenPosition(spec, static_cast<std::uint64_t>(spec.frame_count - 1));
    EXPECT_EQ(last.status, PenTrackingState::Tracking);
    EXPECT_TRUE(last.tip_visible);
    ASSERT_TRUE(last.tip_normalized.has_value());
    EXPECT_NEAR(last.tip_normalized->x, expected.x, 0.035F);
    EXPECT_NEAR(last.tip_normalized->y, expected.y, 0.035F);
}

TEST(PenTrackerTest, EstimatesPenAxisDirection) {
    SyntheticSceneSpec spec;
    spec.frame_count = 6;
    spec.pen_enabled = true;
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker(fixedPaperConfig(spec));
    PenTracker tracker;
    drawremake::PenObservation last;
    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        last = tracker.update(*frame, paper);
    }

    ASSERT_TRUE(last.axis_image.has_value());
    const float dot = last.axis_image->x * 0.5580F + last.axis_image->y * -0.8299F;
    EXPECT_GT(dot, 0.97F);
    EXPECT_GT(last.axis_confidence, 0.4F);
}

TEST(SimplePenDetectorTest, DetectsSyntheticPenTipWithoutAssistance) {
    SyntheticSceneSpec spec;
    spec.frame_count = 2;
    spec.pen_enabled = true;
    SyntheticFrameSource source(spec);
    const auto frame = source.next();
    ASSERT_TRUE(frame.has_value());

    PaperTracker paper_tracker(fixedPaperConfig(spec));
    const auto paper = paper_tracker.update(*frame);
    drawremake::SimplePenDetector detector;
    const auto detection = detector.detect(*frame, paper);

    ASSERT_TRUE(detection.has_value());
    const auto normalized_to_image = paper.image_to_normalized->inverted();
    ASSERT_TRUE(normalized_to_image.has_value());
    const auto expected_tip = normalized_to_image->apply(spec.pen_start_normalized);
    EXPECT_NEAR(detection->tip_image.x, expected_tip.x, 5.0F);
    EXPECT_NEAR(detection->tip_image.y, expected_tip.y, 5.0F);
    EXPECT_GT(detection->confidence, 0.55F);
    EXPECT_GT(detection->length_px, 45.0F);
}

TEST(SimplePenDetectorTest, DoesNotDetectBlankPaper) {
    SyntheticSceneSpec spec;
    spec.frame_count = 2;
    spec.pen_enabled = false;
    SyntheticFrameSource source(spec);
    const auto frame = source.next();
    ASSERT_TRUE(frame.has_value());

    PaperTracker paper_tracker(fixedPaperConfig(spec));
    const auto paper = paper_tracker.update(*frame);
    drawremake::SimplePenDetector detector;
    EXPECT_FALSE(detector.detect(*frame, paper).has_value());
}

TEST(PenTrackerTest, AutomaticallyAcquiresAndTracksMovingSyntheticPen) {
    SyntheticSceneSpec spec;
    spec.frame_count = 12;
    spec.pen_enabled = true;
    spec.pen_start_normalized = {0.30F, 0.32F};
    spec.pen_end_normalized = {0.62F, 0.57F};
    SyntheticFrameSource source(spec);

    PaperTracker paper_tracker(fixedPaperConfig(spec));
    PenTrackerConfig config;
    config.assisted_tip_normalized.reset();
    config.automatic_acquisition = true;
    PenTracker tracker(config);
    drawremake::PenObservation first;
    drawremake::PenObservation last;
    bool first_update = true;

    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        const auto observation = tracker.update(*frame, paper);
        if (first_update) {
            first = observation;
            first_update = false;
        }
        last = observation;
    }

    const Point2f expected = expectedPenPosition(spec, static_cast<std::uint64_t>(spec.frame_count - 1));
    EXPECT_EQ(first.status, PenTrackingState::Acquiring);
    EXPECT_TRUE(first.tip_visible);
    EXPECT_EQ(last.status, PenTrackingState::Tracking);
    EXPECT_TRUE(last.tip_visible);
    ASSERT_TRUE(last.tip_normalized.has_value());
    EXPECT_NEAR(last.tip_normalized->x, expected.x, 0.045F);
    EXPECT_NEAR(last.tip_normalized->y, expected.y, 0.045F);
}

TEST(PenTrackerTest, RemainsLostWhenAutomaticAcquisitionFindsNoPen) {
    SyntheticSceneSpec spec;
    spec.frame_count = 2;
    spec.pen_enabled = false;
    SyntheticFrameSource source(spec);
    const auto frame = source.next();
    ASSERT_TRUE(frame.has_value());

    PaperTracker paper_tracker(fixedPaperConfig(spec));
    const auto paper = paper_tracker.update(*frame);
    PenTrackerConfig config;
    config.assisted_tip_normalized.reset();
    config.automatic_acquisition = true;
    PenTracker tracker(config);
    const auto observation = tracker.update(*frame, paper);

    EXPECT_EQ(observation.status, PenTrackingState::Lost);
    EXPECT_FALSE(observation.tip_visible);
}

TEST(PenTrackerTest, KeepsTrackingThroughFastInitialMotion) {
    SyntheticSceneSpec spec;
    spec.frame_count = 4;
    spec.pen_enabled = true;
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker(fixedPaperConfig(spec));
    PenTracker tracker;

    int visible_tracking_frames = 0;
    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        const auto observation = tracker.update(*frame, paper);
        if (observation.tip_visible &&
            (observation.status == PenTrackingState::Tracking || observation.status == PenTrackingState::Acquiring)) {
            ++visible_tracking_frames;
        }
    }
    EXPECT_EQ(visible_tracking_frames, spec.frame_count);
}

TEST(PenTrackerTest, ReacquiresAfterTemporaryOcclusion) {
    SyntheticSceneSpec spec;
    spec.frame_count = 12;
    spec.pen_enabled = true;
    spec.pen_hidden_start_frame = 4;
    spec.pen_hidden_end_frame = 8;
    SyntheticFrameSource source(spec);

    PaperTracker paper_tracker(fixedPaperConfig(spec));
    PenTracker tracker;
    bool saw_invisible_coast = false;
    int first_tracking_after_occlusion = -1;
    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        const auto observation = tracker.update(*frame, paper);
        if (frame->sequence >= 4 && frame->sequence < 8 &&
            observation.status == PenTrackingState::Coasting && !observation.tip_visible) {
            saw_invisible_coast = true;
        }
        if (frame->sequence >= 8 && first_tracking_after_occlusion < 0 &&
            (observation.status == PenTrackingState::Tracking || observation.status == PenTrackingState::Acquiring) &&
            observation.tip_visible) {
            first_tracking_after_occlusion = static_cast<int>(frame->sequence);
        }
    }

    EXPECT_TRUE(saw_invisible_coast);
    EXPECT_GE(first_tracking_after_occlusion, 8);
    EXPECT_LE(first_tracking_after_occlusion, 10);
}

TEST(PenTrackerTest, ReacquiresAfterNinetyDegreeRotationAfterOcclusion) {
    drawremake::PaperTrackerConfig paper_config;
    paper_config.fixed_corners_normalized = drawremake::Quad{{{0.0F, 0.0F}, {1.0F, 0.0F},
                                                               {1.0F, 1.0F}, {0.0F, 1.0F}}};
    PaperTracker paper_tracker(paper_config);
    PenTrackerConfig config;
    config.assisted_tip_normalized = Point2f{200.0F / 639.0F, 200.0F / 479.0F};
    config.acquisition_search_radius = 32;
    config.reacquire_after_coast_frames = 1;
    config.reacquisition_scan_interval_frames = 1;
    PenTracker tracker(config);

    auto initial = makeGrayPenFrame(0, 200, false, true, false);
    const auto initial_state = paper_tracker.update(initial);
    ASSERT_EQ(tracker.update(initial, initial_state).status, PenTrackingState::Tracking);
    for (std::uint64_t sequence = 1; sequence <= 9; ++sequence) {
        auto hidden = makeGrayPenFrame(sequence, 200, false, false, false);
        (void)tracker.update(hidden, paper_tracker.update(hidden));
    }

    bool reacquired = false;
    for (std::uint64_t sequence = 10; sequence <= 15; ++sequence) {
        auto rotated = makeGrayPenFrame(sequence, 200, true, true, false);
        const auto observation = tracker.update(rotated, paper_tracker.update(rotated));
        reacquired = reacquired || (observation.tip_visible && observation.status != PenTrackingState::Coasting);
    }
    EXPECT_TRUE(reacquired);
}

TEST(PenTrackerTest, ReacquiresKnownPenInsteadOfHigherScoringPrintedLine) {
    drawremake::PaperTrackerConfig paper_config;
    paper_config.fixed_corners_normalized = drawremake::Quad{{{0.0F, 0.0F}, {1.0F, 0.0F},
                                                               {1.0F, 1.0F}, {0.0F, 1.0F}}};
    PaperTracker paper_tracker(paper_config);
    PenTrackerConfig config;
    config.assisted_tip_normalized = Point2f{300.0F / 639.0F, 200.0F / 479.0F};
    config.acquisition_search_radius = 32;
    config.reacquire_after_coast_frames = 1;
    config.reacquisition_scan_interval_frames = 1;
    PenTracker tracker(config);

    auto initial = makeGrayPenFrame(0, 300, false, true, false);
    ASSERT_EQ(tracker.update(initial, paper_tracker.update(initial)).status, PenTrackingState::Tracking);
    for (std::uint64_t sequence = 1; sequence <= 9; ++sequence) {
        auto hidden = makeGrayPenFrame(sequence, 300, false, false, false);
        (void)tracker.update(hidden, paper_tracker.update(hidden));
    }

    auto candidates = makeGrayPenFrame(10, 200, false, true, true);
    const auto paper = paper_tracker.update(candidates);
    const drawremake::SimplePenDetector detector;
    const auto detections = detector.detectCandidates(candidates, paper);
    ASSERT_GE(detections.count, 2U);
    const auto real = std::find_if(detections.candidates.begin(), detections.candidates.begin() +
                                                                  static_cast<std::ptrdiff_t>(detections.count),
                                   [](const auto& detection) { return std::abs(detection.tip_image.x - 200.0F) < 4.0F; });
    const auto printed = std::find_if(detections.candidates.begin(), detections.candidates.begin() +
                                                                     static_cast<std::ptrdiff_t>(detections.count),
                                      [](const auto& detection) { return detection.tip_image.x >= 390.0F; });
    ASSERT_NE(real, detections.candidates.begin() + static_cast<std::ptrdiff_t>(detections.count));
    ASSERT_NE(printed, detections.candidates.begin() + static_cast<std::ptrdiff_t>(detections.count));
    EXPECT_GT(printed->confidence, real->confidence);

    const auto observation = tracker.update(candidates, paper);
    ASSERT_TRUE(observation.tip_visible);
    EXPECT_EQ(observation.status, PenTrackingState::Acquiring);
    ASSERT_TRUE(observation.tip_image_raw.has_value());
    EXPECT_NEAR(observation.tip_image_raw->x, 200.0F, 4.0F);
}

TEST(PenTrackerTest, CoastsWithoutVisibilityThenBecomesLost) {
    SyntheticSceneSpec spec;
    spec.frame_count = 2;
    spec.pen_enabled = true;
    SyntheticFrameSource pen_source(spec);
    const auto initial = pen_source.next();
    ASSERT_TRUE(initial.has_value());

    PaperTracker paper_tracker(fixedPaperConfig(spec));
    const auto initial_paper = paper_tracker.update(*initial);
    PenTrackerConfig config;
    config.assisted_tip_normalized = spec.pen_start_normalized;
    config.max_coast_frames = 3;
    PenTracker tracker(config);
    ASSERT_EQ(tracker.update(*initial, initial_paper).status, PenTrackingState::Tracking);

    SyntheticSceneSpec blank_spec = spec;
    blank_spec.pen_enabled = false;
    blank_spec.frame_count = 5;
    SyntheticFrameSource blank_source(blank_spec);

    bool saw_coasting_without_visibility = false;
    drawremake::PenObservation last;
    while (const auto frame = blank_source.next()) {
        const auto paper = paper_tracker.update(*frame);
        last = tracker.update(*frame, paper);
        if (last.status == PenTrackingState::Coasting) {
            saw_coasting_without_visibility = saw_coasting_without_visibility || !last.tip_visible;
        }
    }

    EXPECT_TRUE(saw_coasting_without_visibility);
    EXPECT_EQ(last.status, PenTrackingState::Lost);
    EXPECT_FALSE(last.tip_visible);
    EXPECT_FALSE(last.tip_image.has_value());
}

}  // namespace
