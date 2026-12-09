#include <gtest/gtest.h>

#include <cstdint>
#include <optional>

#include <opencv2/imgproc.hpp>

#include "capture/opencv_frame_adapter.hpp"
#include "capture/synthetic_frame_source.hpp"
#include "core/homography.hpp"
#include "paper/paper_tracker.hpp"
#include "tracking/pen_detector.hpp"
#include "tracking/pen_tracker.hpp"

namespace {

using drawremake::FramePacket;
using drawremake::PaperTracker;
using drawremake::PenTracker;
using drawremake::PenTrackerConfig;
using drawremake::PenTrackingState;
using drawremake::Point2f;
using drawremake::Quad;
using drawremake::SyntheticFrameSource;
using drawremake::SyntheticSceneSpec;

Point2f expectedPenPosition(const SyntheticSceneSpec& spec, std::uint64_t sequence) {
    const float denominator = static_cast<float>(spec.frame_count > 1 ? spec.frame_count - 1 : 1);
    const float t = static_cast<float>(sequence) / denominator;
    return {spec.pen_start_normalized.x + t * (spec.pen_end_normalized.x - spec.pen_start_normalized.x),
            spec.pen_start_normalized.y + t * (spec.pen_end_normalized.y - spec.pen_start_normalized.y)};
}

TEST(PenTrackerTest, AssistedAcquisitionProducesVisibleTipInPaperCoordinates) {
    SyntheticSceneSpec spec;
    spec.frame_count = 2;
    spec.pen_enabled = true;
    SyntheticFrameSource source(spec);
    const auto frame = source.next();
    ASSERT_TRUE(frame.has_value());

    PaperTracker paper_tracker;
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

    PaperTracker paper_tracker;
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
    PaperTracker paper_tracker;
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

    PaperTracker paper_tracker;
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

    PaperTracker paper_tracker;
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

    PaperTracker paper_tracker;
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

    PaperTracker paper_tracker;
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
    PaperTracker paper_tracker;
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

FramePacket makeControlledPenFrameAt(std::uint64_t sequence,
                                     const drawremake::TimestampNs timestamp,
                                     const std::optional<Point2f>& tip) {
    constexpr int width = 640;
    constexpr int height = 480;
    cv::Mat image(height, width, CV_8UC3, cv::Scalar(52, 56, 61));
    cv::rectangle(image, cv::Rect(80, 60, 480, 360), cv::Scalar(238, 241, 244), cv::FILLED);
    if (tip.has_value()) {
        const cv::Point2f cv_tip(tip->x, tip->y);
        const cv::Point2f tail(tip->x + 43.0F, tip->y - 64.0F);
        cv::line(image, tail, cv_tip, cv::Scalar(118, 42, 28), 8, cv::LINE_AA);
        cv::line(image, tail, cv_tip, cv::Scalar(170, 75, 45), 3, cv::LINE_AA);
        cv::circle(image, cv_tip, 3, cv::Scalar(18, 18, 18), cv::FILLED, cv::LINE_AA);
    }
    return drawremake::capture_detail::framePacketFromMat(sequence, timestamp, image);
}

FramePacket makePrintedLineFrameAt(std::uint64_t sequence, const drawremake::TimestampNs timestamp) {
    constexpr int width = 640;
    constexpr int height = 480;
    cv::Mat image(height, width, CV_8UC3, cv::Scalar(52, 56, 61));
    cv::rectangle(image, cv::Rect(80, 60, 480, 360), cv::Scalar(238, 241, 244), cv::FILLED);
    // A 49x5 printed rule with a compatible orientation. It passes the shape detector, but it has
    // no tip mark or colored inner stroke from the previously acquired pen.
    cv::line(image, cv::Point2f(418.0F, 199.0F), cv::Point2f(390.0F, 240.0F),
             cv::Scalar(118, 42, 28), 5, cv::LINE_AA);
    return drawremake::capture_detail::framePacketFromMat(sequence, timestamp, image);
}

FramePacket makeControlledPenFrame(std::uint64_t sequence, const std::optional<Point2f>& tip) {
    const auto timestamp = static_cast<drawremake::TimestampNs>((sequence * 1'000'000'000ULL) / 60ULL);
    return makeControlledPenFrameAt(sequence, timestamp, tip);
}

drawremake::PaperState controlledPaperState() {
    const Quad corners{{{80.0F, 60.0F}, {560.0F, 60.0F}, {560.0F, 420.0F}, {80.0F, 420.0F}}};
    const Quad unit{{{0.0F, 0.0F}, {1.0F, 0.0F}, {1.0F, 1.0F}, {0.0F, 1.0F}}};
    drawremake::PaperState paper;
    paper.status = drawremake::PaperStatus::Locked;
    paper.corners_image = corners;
    paper.image_to_normalized = drawremake::Homography::fromPointCorrespondences(corners, unit);
    paper.confidence = 1.0F;
    return paper;
}

TEST(PenTrackerTest, ReacquisitionDoesNotDoubleCountTheOcclusionDuration) {
    // At 60 fps the pen moves 15 px/frame before disappearing for one frame. When it reappears
    // on the second coasting frame, the timestamp delta since the last match is already ~33 ms.
    // Multiplying that interval by the number of coasting frames counts the occlusion twice and
    // inflates the allowed jump from about 80 px to over 100 px. The reappearing candidate below
    // is deliberately between those radii and must stay rejected.
    PenTrackerConfig config;
    config.assisted_tip_normalized.reset();
    config.automatic_acquisition = true;
    config.reacquisition_scan_interval_frames = 1;
    PenTracker tracker(config);
    const auto paper = controlledPaperState();

    const auto update = [&tracker, &paper](std::uint64_t sequence, const std::optional<Point2f>& tip) {
        const auto frame = makeControlledPenFrame(sequence, tip);
        return tracker.update(frame, paper);
    };

    ASSERT_TRUE(update(0, Point2f{240.0F, 240.0F}).tip_visible);
    ASSERT_TRUE(update(1, Point2f{255.0F, 240.0F}).tip_visible);
    ASSERT_TRUE(update(2, Point2f{270.0F, 240.0F}).tip_visible);
    ASSERT_TRUE(update(3, Point2f{285.0F, 240.0F}).tip_visible);

    const auto hidden = update(4, std::nullopt);
    ASSERT_EQ(hidden.status, PenTrackingState::Coasting);
    ASSERT_FALSE(hidden.tip_visible);

    // Same horizontal position as uninterrupted motion, but 90 px lower than predicted. The jump
    // is large enough to reject honestly, while the old double-counted radius wrongly accepted it.
    const auto reappeared = update(5, Point2f{330.0F, 330.0F});
    EXPECT_EQ(reappeared.status, PenTrackingState::Coasting);
    EXPECT_FALSE(reappeared.tip_visible)
        << "a candidate outside the real occlusion radius must not replace the tip template";
}

TEST(PenTrackerTest, ReacquisitionRadiusUsesElapsedTimeAtThirtyFps) {
    PenTrackerConfig config;
    config.assisted_tip_normalized.reset();
    config.automatic_acquisition = true;
    config.max_coast_frames = 16;
    config.reacquisition_scan_interval_frames = 1;
    config.max_reacquisition_jump_px = 300.0F;
    config.velocity_smoothing = 1.0F;
    PenTracker tracker(config);
    const auto paper = controlledPaperState();
    constexpr drawremake::TimestampNs frame_period_ns = 33'333'333;

    for (std::uint64_t sequence = 0; sequence < 4; ++sequence) {
        const auto tip = Point2f{160.0F + 15.0F * static_cast<float>(sequence), 240.0F};
        const auto observation = tracker.update(
            makeControlledPenFrameAt(sequence, static_cast<drawremake::TimestampNs>(sequence) * frame_period_ns, tip),
            paper);
        ASSERT_TRUE(observation.tip_visible) << "visible frame " << sequence;
    }

    for (std::uint64_t sequence = 4; sequence < 12; ++sequence) {
        const auto observation = tracker.update(
            makeControlledPenFrameAt(sequence, static_cast<drawremake::TimestampNs>(sequence) * frame_period_ns,
                                     std::nullopt),
            paper);
        ASSERT_EQ(observation.status, PenTrackingState::Coasting) << "occluded frame " << sequence;
    }

    // The candidate is about 242 px from the capped velocity prediction and farther from the last match.
    // The elapsed 300 ms already accounts for possible motion; adding a per-coast-frame allowance
    // inflates the radius enough to accept it despite no matching evidence along that jump.
    const auto reappeared_frame = makeControlledPenFrameAt(12, 12 * frame_period_ns, Point2f{430.0F, 400.0F});
    drawremake::SimplePenDetector detector;
    ASSERT_TRUE(detector.detect(reappeared_frame, paper).has_value())
        << "the test candidate must be visible to the reacquisition scan";
    const auto reappeared = tracker.update(reappeared_frame, paper);
    EXPECT_EQ(reappeared.status, PenTrackingState::Coasting);
    EXPECT_FALSE(reappeared.tip_visible)
        << "the frame count controls scan cadence, while elapsed media time sets the jump radius";
}

TEST(PenTrackerTest, AutomaticAcquisitionDropsTheOldAnchorAfterCoastExpires) {
    PenTrackerConfig config;
    config.assisted_tip_normalized.reset();
    config.automatic_acquisition = true;
    config.max_coast_frames = 4;
    config.reacquisition_scan_interval_frames = 1;
    config.velocity_smoothing = 1.0F;
    PenTracker tracker(config);
    const auto paper = controlledPaperState();
    constexpr drawremake::TimestampNs frame_period_ns = 33'333'333;

    for (std::uint64_t sequence = 0; sequence < 4; ++sequence) {
        const auto observation = tracker.update(
            makeControlledPenFrameAt(sequence, static_cast<drawremake::TimestampNs>(sequence) * frame_period_ns,
                                     Point2f{160.0F, 240.0F}),
            paper);
        ASSERT_TRUE(observation.tip_visible) << "stationary seed frame " << sequence;
    }

    // The same pen reappears 70 px from the old anchor. It is beyond the short temporal gate and
    // remains visible; once the bounded coast expires, global acquisition must be allowed again.
    drawremake::PenObservation lost;
    for (std::uint64_t sequence = 4; sequence <= 8; ++sequence) {
        const auto observation = tracker.update(
            makeControlledPenFrameAt(sequence, static_cast<drawremake::TimestampNs>(sequence) * frame_period_ns,
                                     Point2f{230.0F, 240.0F}),
            paper);
        if (sequence <= 7) {
            EXPECT_EQ(observation.status, PenTrackingState::Coasting) << "coast frame " << sequence;
            EXPECT_FALSE(observation.tip_visible) << "coast frame " << sequence;
        } else {
            lost = observation;
        }
    }
    ASSERT_EQ(lost.status, PenTrackingState::Lost);
    EXPECT_FALSE(lost.tip_visible);

    const auto reacquired = tracker.update(
        makeControlledPenFrameAt(9, 9 * frame_period_ns, Point2f{230.0F, 240.0F}), paper);
    EXPECT_EQ(reacquired.status, PenTrackingState::Acquiring);
    EXPECT_TRUE(reacquired.tip_visible)
        << "the automatic tracker must reacquire a visible pen without the stale pre-occlusion anchor";
}

TEST(PenTrackerTest, PrintedLineCannotBecomeTheNewPenAfterCoastExpires) {
    PenTrackerConfig config;
    config.assisted_tip_normalized.reset();
    config.automatic_acquisition = true;
    config.max_coast_frames = 4;
    config.reacquisition_scan_interval_frames = 1;
    PenTracker tracker(config);
    const auto paper = controlledPaperState();
    constexpr drawremake::TimestampNs frame_period_ns = 33'333'333;

    for (std::uint64_t sequence = 0; sequence < 3; ++sequence) {
        const auto observation = tracker.update(
            makeControlledPenFrameAt(sequence, static_cast<drawremake::TimestampNs>(sequence) * frame_period_ns,
                                     Point2f{240.0F, 240.0F}),
            paper);
        ASSERT_TRUE(observation.tip_visible) << "initial pen frame " << sequence;
    }

    drawremake::PenObservation lost;
    for (std::uint64_t sequence = 3; sequence < 8; ++sequence) {
        const auto observation = tracker.update(
            makePrintedLineFrameAt(sequence, static_cast<drawremake::TimestampNs>(sequence) * frame_period_ns), paper);
        if (sequence < 7) {
            EXPECT_EQ(observation.status, PenTrackingState::Coasting) << "coast frame " << sequence;
            EXPECT_FALSE(observation.tip_visible) << "coast frame " << sequence;
        } else {
            lost = observation;
        }
    }
    ASSERT_EQ(lost.status, PenTrackingState::Lost);
    EXPECT_FALSE(lost.tip_visible);

    drawremake::SimplePenDetector detector;
    const auto printed_frame = makePrintedLineFrameAt(8, 8 * frame_period_ns);
    ASSERT_TRUE(detector.detect(printed_frame, paper).has_value())
        << "the regression must exercise a line that passes the global shape detector";
    for (std::uint64_t sequence = 8; sequence < 12; ++sequence) {
        const auto observation = tracker.update(
            makePrintedLineFrameAt(sequence, static_cast<drawremake::TimestampNs>(sequence) * frame_period_ns), paper);
        EXPECT_EQ(observation.status, PenTrackingState::Lost) << "printed-line frame " << sequence;
        EXPECT_FALSE(observation.tip_visible) << "a new template must not be learned from the printed line";
    }
}

TEST(PenTrackerTest, ReacquiresAfterTemporaryOcclusion) {
    SyntheticSceneSpec spec;
    spec.frame_count = 12;
    spec.pen_enabled = true;
    spec.pen_hidden_start_frame = 4;
    spec.pen_hidden_end_frame = 8;
    SyntheticFrameSource source(spec);

    PaperTracker paper_tracker;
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

TEST(PenTrackerTest, CoastsWithoutVisibilityThenBecomesLost) {
    SyntheticSceneSpec spec;
    spec.frame_count = 2;
    spec.pen_enabled = true;
    SyntheticFrameSource pen_source(spec);
    const auto initial = pen_source.next();
    ASSERT_TRUE(initial.has_value());

    PaperTracker paper_tracker;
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
