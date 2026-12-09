#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

#include "capture/synthetic_frame_source.hpp"
#include "contact/contact_classifier.hpp"
#include "core/frame.hpp"
#include "ink/ink_engine.hpp"
#include "paper/paper_tracker.hpp"
#include "tracking/pen_tracker.hpp"

namespace {

using drawremake::FramePacket;
using drawremake::InkEngine;
using drawremake::PenObservation;
using drawremake::PenTrackingState;
using drawremake::PaperState;
using drawremake::PaperStatus;
using drawremake::PaperTracker;
using drawremake::PaperTrackerConfig;
using drawremake::PixelFormat;
using drawremake::Point2f;
using drawremake::Quad;
using drawremake::SyntheticFrameSource;
using drawremake::SyntheticSceneSpec;

Quad expectedCornersInPixels(const SyntheticSceneSpec& spec) {
    Quad corners{};
    for (std::size_t i = 0; i < corners.size(); ++i) {
        corners[i].x = spec.paper_corners_normalized[i].x * static_cast<float>(spec.width - 1);
        corners[i].y = spec.paper_corners_normalized[i].y * static_cast<float>(spec.height - 1);
    }
    return corners;
}

void expectCornersNear(const Quad& actual, const Quad& expected, float tolerance) {
    for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i].x, expected[i].x, tolerance) << "corner " << i << " x";
        EXPECT_NEAR(actual[i].y, expected[i].y, tolerance) << "corner " << i << " y";
    }
}

Point2f lineIntersection(const Point2f& a1, const Point2f& a2, const Point2f& b1, const Point2f& b2) {
    const float a_dx = a2.x - a1.x;
    const float a_dy = a2.y - a1.y;
    const float b_dx = b2.x - b1.x;
    const float b_dy = b2.y - b1.y;
    const float denominator = a_dx * b_dy - a_dy * b_dx;
    const float t = ((b1.x - a1.x) * b_dy - (b1.y - a1.y) * b_dx) / denominator;
    return {a1.x + t * a_dx, a1.y + t * a_dy};
}

FramePacket makeUniformDarkFrame(std::uint64_t sequence, int width = 640, int height = 480) {
    const int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height), std::byte{52});
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 16'666'666, width,
                                   height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, DetectsSyntheticPaperCornersAndComputesHomography) {
    SyntheticSceneSpec spec;
    spec.frame_count = 3;
    SyntheticFrameSource source(spec);
    PaperTracker tracker;
    PaperState state;
    while (const auto frame = source.next()) {
        state = tracker.update(*frame);
    }

    EXPECT_EQ(state.status, PaperStatus::Locked);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    EXPECT_GT(state.confidence, 0.5F);
    expectCornersNear(state.corners_image, expectedCornersInPixels(spec), 6.0F);
}

TEST(PaperTrackerTest, DoesNotPublishCandidateHomographyWhileDetecting) {
    SyntheticSceneSpec spec;
    spec.frame_count = 1;
    SyntheticFrameSource source(spec);
    const auto frame = source.next();
    ASSERT_TRUE(frame.has_value());

    PaperTracker tracker;
    const PaperState state = tracker.update(*frame);

    ASSERT_EQ(state.status, PaperStatus::Detecting);
    EXPECT_FALSE(state.image_to_normalized.has_value());
}

TEST(PaperTrackerTest, LocksAfterConsecutiveDetectionsAndMapsCenterToNormalizedCenter) {
    SyntheticSceneSpec spec;
    spec.frame_count = 3;
    SyntheticFrameSource source(spec);
    PaperTracker tracker;

    PaperState state;
    for (int i = 0; i < 3; ++i) {
        const auto frame = source.next();
        ASSERT_TRUE(frame.has_value());
        state = tracker.update(*frame);
    }

    EXPECT_EQ(state.status, PaperStatus::Locked);
    ASSERT_TRUE(state.image_to_normalized.has_value());

    const Quad corners = expectedCornersInPixels(spec);
    const Point2f projective_center = lineIntersection(corners[0], corners[2], corners[1], corners[3]);
    const Point2f normalized_center = state.image_to_normalized->apply(projective_center);
    EXPECT_NEAR(normalized_center.x, 0.5F, 0.02F);
    EXPECT_NEAR(normalized_center.y, 0.5F, 0.02F);
}

TEST(PaperTrackerTest, DegradesBrieflyThenLosesPaperWhenDetectionDisappears) {
    SyntheticSceneSpec spec;
    spec.frame_count = 3;
    SyntheticFrameSource source(spec);
    PaperTracker tracker;

    PaperState state;
    for (int i = 0; i < 3; ++i) {
        const auto frame = source.next();
        ASSERT_TRUE(frame.has_value());
        state = tracker.update(*frame);
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);

    state = tracker.update(makeUniformDarkFrame(3));
    EXPECT_EQ(state.status, PaperStatus::Degraded);
    EXPECT_FALSE(state.image_to_normalized.has_value());

    for (std::uint64_t sequence = 4; sequence < 20; ++sequence) {
        state = tracker.update(makeUniformDarkFrame(sequence));
    }
    EXPECT_EQ(state.status, PaperStatus::Lost);
    EXPECT_FALSE(state.image_to_normalized.has_value());
}

TEST(PaperTrackerTest, FixedCornersOverrideDetection) {
    SyntheticSceneSpec spec;
    spec.frame_count = 2;
    SyntheticFrameSource source(spec);
    const auto frame = source.next();
    ASSERT_TRUE(frame.has_value());

    PaperTrackerConfig config;
    config.fixed_corners_normalized = Quad{{{0.2F, 0.2F}, {0.8F, 0.2F}, {0.8F, 0.8F}, {0.2F, 0.8F}}};
    PaperTracker tracker(config);
    const auto state = tracker.update(*frame);

    EXPECT_EQ(state.status, PaperStatus::Locked);
    EXPECT_NEAR(state.confidence, 1.0F, 1.0e-5F);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    const auto center = state.image_to_normalized->apply({0.5F * (frame->width - 1), 0.5F * (frame->height - 1)});
    EXPECT_NEAR(center.x, 0.5F, 0.02F);
    EXPECT_NEAR(center.y, 0.5F, 0.02F);
}

}  // namespace

namespace {

FramePacket makeSheetFrame(std::uint64_t sequence, int shift_x, int shift_y, int occluder_size = 0) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width * height), std::byte{40});
    const auto fill = [&pixels](int x0, int y0, int x1, int y1, std::byte value) {
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                pixels[static_cast<std::size_t>(y * width + x)] = value;
            }
        }
    };
    fill(150 + shift_x, 100 + shift_y, 450 + shift_x, 380 + shift_y, std::byte{220});
    fill(150 + shift_x - 10, 100 + shift_y - 10, 150 + shift_x - 10 + occluder_size,
         100 + shift_y - 10 + occluder_size, std::byte{120});
    return FramePacket::fromVector(sequence, static_cast<std::int64_t>(sequence) * 1'000'000, width, height,
                                   PixelFormat::Gray8, std::move(pixels));
}

FramePacket makeSheetConnectedToBrightFrameBorder(std::uint64_t sequence) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width * height), std::byte{40});
    for (int y = 100; y < 380; ++y) {
        for (int x = 150; x < 450; ++x) {
            pixels[static_cast<std::size_t>(y * width + x)] = std::byte{220};
        }
    }
    for (int y = 0; y < 101; ++y) {
        for (int x = 298; x < 303; ++x) {
            pixels[static_cast<std::size_t>(y * width + x)] = std::byte{220};
        }
    }
    return FramePacket::fromVector(sequence, static_cast<std::int64_t>(sequence) * 16'666'666, width, height,
                                   PixelFormat::Gray8, std::move(pixels));
}

FramePacket makeThreeEdgeFrame(std::uint64_t sequence) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width * height), std::byte{40});
    for (int y = 40; y < 380; ++y) {
        for (int x = 150; x < 450; ++x) {
            pixels[static_cast<std::size_t>(y * width + x)] = std::byte{220};
        }
    }
    return FramePacket::fromVector(sequence, static_cast<std::int64_t>(sequence) * 1'000'000, width, height,
                                   PixelFormat::Gray8, std::move(pixels));
}

FramePacket makePersistentShadowFrame(std::uint64_t sequence, int shift_y, int shadow_width = 40) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width * height), std::byte{40});
    const auto fill = [&pixels](int x0, int y0, int x1, int y1, std::byte value) {
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                pixels[static_cast<std::size_t>(y * width + x)] = value;
            }
        }
    };
    fill(150, 100 + shift_y, 450, 380 + shift_y, std::byte{230});
    fill(450, 100 + shift_y, 450 + shadow_width, 380 + shift_y, std::byte{155});
    return FramePacket::fromVector(sequence, static_cast<std::int64_t>(sequence) * 16'666'666, width, height,
                                   PixelFormat::Gray8, std::move(pixels));
}

FramePacket makeSheetWithInteriorShadow(std::uint64_t sequence, int left, int top, int right, int bottom,
                                        int shadow_height = 0, int shift_y = 0) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width * height), std::byte{70});
    const auto fill = [&pixels, width, height](int x0, int y0, int x1, int y1, const std::byte value) {
        for (int y = std::max(0, y0); y < std::min(height, y1); ++y) {
            for (int x = std::max(0, x0); x < std::min(width, x1); ++x) {
                pixels[static_cast<std::size_t>(y * width + x)] = value;
            }
        }
    };
    fill(left, top + shift_y, right, bottom + shift_y, std::byte{240});
    if (shadow_height > 0) {
        fill(left, top + shift_y, right, top + shift_y + shadow_height, std::byte{70});
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 16'666'666, width,
                                   height, PixelFormat::Gray8, std::move(pixels));
}

PaperTracker makeCalibratedTracker() {
    PaperTrackerConfig config;
    config.calibrated_corners_normalized = Quad{{{156.0F / 639.0F, 94.0F / 479.0F},
                                                 {444.0F / 639.0F, 106.0F / 479.0F},
                                                 {455.0F / 639.0F, 374.0F / 479.0F},
                                                 {145.0F / 639.0F, 386.0F / 479.0F}}};
    config.max_coast_frames = 3;
    return PaperTracker(config);
}

const Quad kSheet{{{149.5F, 99.5F}, {449.5F, 99.5F}, {449.5F, 379.5F}, {149.5F, 379.5F}}};

Quad shifted(Quad quad, float dx, float dy) {
    for (auto& corner : quad) {
        corner.x += dx;
        corner.y += dy;
    }
    return quad;
}

}  // namespace

TEST(PaperEdgeTrackingTest, RefinesRoughCalibrationAndFollowsMotion) {
    auto tracker = makeCalibratedTracker();
    auto state = tracker.update(makeSheetFrame(0, 0, 0));
    ASSERT_EQ(state.status, PaperStatus::Locked);
    expectCornersNear(state.corners_image, kSheet, 2.0F);
    for (int step = 1; step <= 10; ++step) {
        state = tracker.update(makeSheetFrame(static_cast<std::uint64_t>(step), 5 * step, 3 * step));
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);
    expectCornersNear(state.corners_image, shifted(kSheet, 50.0F, 30.0F), 2.0F);
}

TEST(PaperEdgeTrackingTest, RejectsQuadSupportedByOnlyThreeSides) {
    const auto partial_fit = drawremake::trackQuadEdges(makeThreeEdgeFrame(1), kSheet);
    ASSERT_TRUE(partial_fit.has_value());
    int supported_sides = 0;
    for (const bool supported : partial_fit->supported_sides) {
        supported_sides += supported ? 1 : 0;
    }
    EXPECT_EQ(supported_sides, 3);

    auto tracker = makeCalibratedTracker();
    ASSERT_EQ(tracker.update(makeSheetFrame(0, 0, 0)).status, PaperStatus::Locked);

    const auto state = tracker.update(makeThreeEdgeFrame(1));
    EXPECT_EQ(state.status, PaperStatus::Degraded);
    EXPECT_FALSE(state.image_to_normalized.has_value());
    for (const auto& corner : state.corners_image) {
        EXPECT_EQ(corner.x, 0.0F);
        EXPECT_EQ(corner.y, 0.0F);
    }

    const auto recovered = tracker.update(makeSheetFrame(2, 0, 0));
    EXPECT_EQ(recovered.status, PaperStatus::Locked);
    ASSERT_TRUE(recovered.image_to_normalized.has_value());
    expectCornersNear(recovered.corners_image, kSheet, 2.0F);

    PaperTrackerConfig auto_config;
    auto_config.detection_width = 640;
    PaperTracker automatic_tracker(auto_config);
    PaperState automatic_state;
    for (std::uint64_t sequence = 0; sequence < 3; ++sequence) {
        automatic_state = automatic_tracker.update(makeSheetFrame(sequence, 0, 0));
    }
    ASSERT_EQ(automatic_state.status, PaperStatus::Locked);

    automatic_state = automatic_tracker.update(makeThreeEdgeFrame(3));
    EXPECT_EQ(automatic_state.status, PaperStatus::Degraded);
    EXPECT_FALSE(automatic_state.image_to_normalized.has_value());
    for (const auto& corner : automatic_state.corners_image) {
        EXPECT_EQ(corner.x, 0.0F);
        EXPECT_EQ(corner.y, 0.0F);
    }

    automatic_state = automatic_tracker.update(makeSheetFrame(4, 0, 0));
    EXPECT_EQ(automatic_state.status, PaperStatus::Locked);
    ASSERT_TRUE(automatic_state.image_to_normalized.has_value());

    for (std::uint64_t sequence = 5; sequence < 25; ++sequence) {
        automatic_state = automatic_tracker.update(makeThreeEdgeFrame(sequence));
        if (automatic_state.status == PaperStatus::Lost) {
            break;
        }
    }
    ASSERT_EQ(automatic_state.status, PaperStatus::Lost);
    for (std::uint64_t sequence = 25; sequence < 27; ++sequence) {
        automatic_state = automatic_tracker.update(makeSheetFrame(sequence, 0, 0));
        EXPECT_EQ(automatic_state.status, PaperStatus::Detecting);
        EXPECT_FALSE(automatic_state.image_to_normalized.has_value());
    }
    automatic_state = automatic_tracker.update(makeSheetFrame(27, 0, 0));
    EXPECT_EQ(automatic_state.status, PaperStatus::Locked);
    ASSERT_TRUE(automatic_state.image_to_normalized.has_value());
}

TEST(PaperTrackerTest, PersistentAdjacentShadowDoesNotLockAsPaper) {
    PaperTrackerConfig config;
    config.detection_width = 640;
    PaperTracker tracker(config);

    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 3; ++sequence) {
        state = tracker.update(makeSheetFrame(sequence, 0, 0));
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);

    for (std::uint64_t sequence = 3; sequence < 19; ++sequence) {
        state = tracker.update(makeUniformDarkFrame(sequence));
    }
    ASSERT_EQ(state.status, PaperStatus::Lost);

    for (std::uint64_t sequence = 19; sequence < 25; ++sequence) {
        state = tracker.update(makePersistentShadowFrame(sequence, 12, 80));
        EXPECT_NE(state.status, PaperStatus::Locked) << "sequence " << sequence;
        EXPECT_FALSE(state.image_to_normalized.has_value()) << "sequence " << sequence;
    }
}

TEST(PaperTrackerTest, InteriorShadowCannotBecomeAReacquiredPage) {
    PaperTrackerConfig config;
    config.detection_width = 640;
    PaperTracker tracker(config);
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 3; ++sequence) {
        state = tracker.update(makeSheetWithInteriorShadow(sequence, 100, 60, 540, 420));
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);
    const Quad first_lock = state.corners_image;

    for (std::uint64_t sequence = 3; sequence < 30; ++sequence) {
        state = tracker.update(makeSheetWithInteriorShadow(sequence, 100, 60, 540, 420, 80, 12));
        EXPECT_NE(state.status, PaperStatus::Locked)
            << "sequence " << sequence << " locked top-left=" << state.corners_image[0].x << ","
            << state.corners_image[0].y << " original=" << first_lock[0].x << "," << first_lock[0].y;
        EXPECT_FALSE(state.image_to_normalized.has_value()) << "sequence " << sequence;
    }
}

TEST(PaperTrackerTest, PersistentInteriorShadowCannotBecomePageEdgeAfterLoss) {
    PaperTrackerConfig config;
    config.detection_width = 640;
    PaperTracker tracker(config);
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 3; ++sequence) {
        state = tracker.update(makeSheetWithInteriorShadow(sequence, 100, 60, 540, 420));
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);

    for (std::uint64_t sequence = 3; sequence < 24; ++sequence) {
        state = tracker.update(makeUniformDarkFrame(sequence, 640, 480));
    }
    ASSERT_EQ(state.status, PaperStatus::Lost);

    for (std::uint64_t sequence = 24; sequence < 36; ++sequence) {
        state = tracker.update(makeSheetWithInteriorShadow(sequence, 100, 60, 540, 420, 80, 12));
        EXPECT_NE(state.status, PaperStatus::Locked) << "sequence " << sequence;
        EXPECT_FALSE(state.image_to_normalized.has_value()) << "sequence " << sequence;
    }
}

TEST(PaperTrackerTest, ReacquiresACompleteInsetSheetAfterLoss) {
    PaperTrackerConfig config;
    config.detection_width = 640;
    PaperTracker tracker(config);
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 3; ++sequence) {
        state = tracker.update(makeSheetWithInteriorShadow(sequence, 100, 60, 540, 420));
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);
    for (std::uint64_t sequence = 3; sequence < 24; ++sequence) {
        state = tracker.update(makeUniformDarkFrame(sequence, 640, 480));
    }
    ASSERT_EQ(state.status, PaperStatus::Lost);

    for (std::uint64_t sequence = 24; sequence < 27; ++sequence) {
        state = tracker.update(makeSheetWithInteriorShadow(sequence, 170, 110, 470, 370));
    }
    EXPECT_EQ(state.status, PaperStatus::Locked);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    expectCornersNear(state.corners_image,
                      Quad{{{170.0F, 110.0F}, {469.0F, 110.0F}, {469.0F, 369.0F}, {170.0F, 369.0F}}}, 3.0F);
}

TEST(PaperTrackerTest, SlidingSheetKeepsAlreadyCommittedInkInPaperCoordinates) {
    PaperTrackerConfig config;
    config.detection_width = 640;
    PaperTracker tracker(config);
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 3; ++sequence) {
        state = tracker.update(makeSheetWithInteriorShadow(sequence, 60, 60, 460, 400));
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);

    InkEngine ink;
    constexpr float y_on_sheet = 0.6F;
    for (int step = 1; step <= 10; ++step) {
        const std::uint64_t sequence = static_cast<std::uint64_t>(step + 2);
        const int shift_x = 12 * step;
        const auto frame = makeSheetWithInteriorShadow(sequence, 60 + shift_x, 60, 460 + shift_x, 400);
        const PaperState paper = tracker.update(frame);
        ASSERT_EQ(paper.status, PaperStatus::Locked) << "frame " << sequence;
        ASSERT_TRUE(paper.image_to_normalized.has_value()) << "frame " << sequence;

        const float x_on_sheet = 0.30F + 0.04F * static_cast<float>(step);
        const Point2f tip_image{static_cast<float>(60 + shift_x) + x_on_sheet * 399.0F,
                                60.0F + y_on_sheet * 339.0F};
        PenObservation pen;
        pen.sequence = sequence;
        pen.timestamp_ns = static_cast<drawremake::TimestampNs>(sequence) * 16'666'666;
        pen.status = PenTrackingState::Tracking;
        pen.tip_image = tip_image;
        pen.tip_image_raw = tip_image;
        pen.tip_normalized = paper.image_to_normalized->apply(tip_image);
        pen.tip_visible = true;
        pen.confidence = 0.9F;

        drawremake::ContactAssessment contact;
        contact.sequence = sequence;
        contact.timestamp_ns = pen.timestamp_ns;
        contact.state = drawremake::ContactState::Touch;
        contact.touch_probability = 0.9F;
        contact.confidence = 0.9F;
        contact.touch_committed = true;
        (void)ink.update(pen, contact);
    }

    const auto strokes = ink.strokes();
    ASSERT_EQ(strokes.size(), 1U);
    ASSERT_EQ(strokes[0].points.size(), 10U);
    for (std::size_t index = 0; index < strokes[0].points.size(); ++index) {
        EXPECT_NEAR(strokes[0].points[index].position_normalized.x,
                    0.30F + 0.04F * static_cast<float>(index + 1), 0.01F)
            << "point " << index;
        EXPECT_NEAR(strokes[0].points[index].position_normalized.y, y_on_sheet, 0.01F) << "point " << index;
    }
}

TEST(PaperEdgeTrackingTest, RecoversOccludedCornerFromVisibleEdges) {
    auto tracker = makeCalibratedTracker();
    (void)tracker.update(makeSheetFrame(0, 0, 0));
    const auto state = tracker.update(makeSheetFrame(1, 4, 2, 90));
    ASSERT_EQ(state.status, PaperStatus::Locked);
    expectCornersNear(state.corners_image, shifted(kSheet, 4.0F, 2.0F), 2.0F);
}

TEST(PaperEdgeTrackingTest, DegradesThenLosesWithoutEvidenceAndReacquires) {
    auto tracker = makeCalibratedTracker();
    (void)tracker.update(makeSheetFrame(0, 0, 0));
    for (std::uint64_t i = 1; i <= 3; ++i) {
        const auto degraded = tracker.update(makeUniformDarkFrame(i));
        EXPECT_EQ(degraded.status, PaperStatus::Degraded);
        EXPECT_FALSE(degraded.image_to_normalized.has_value());
    }
    const auto lost = tracker.update(makeUniformDarkFrame(4));
    EXPECT_EQ(lost.status, PaperStatus::Lost);
    EXPECT_FALSE(lost.image_to_normalized.has_value());
    const auto reacquired = tracker.update(makeSheetFrame(5, 0, 0));
    EXPECT_EQ(reacquired.status, PaperStatus::Locked);
    EXPECT_TRUE(reacquired.image_to_normalized.has_value());
}

TEST(PaperEdgeTrackingTest, ReacquiresAfterLossWhenGlobalContourTouchesFrameButAllFourEdgesAreVisible) {
    PaperTrackerConfig config;
    config.detection_width = 640;
    config.max_coast_frames = 2;
    PaperTracker tracker(config);

    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 3; ++sequence) {
        state = tracker.update(makeSheetFrame(sequence, 0, 0));
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);

    for (std::uint64_t sequence = 3; sequence <= 5; ++sequence) {
        state = tracker.update(makeUniformDarkFrame(sequence));
    }
    ASSERT_EQ(state.status, PaperStatus::Lost);
    ASSERT_FALSE(state.image_to_normalized.has_value());

    state = tracker.update(makeSheetConnectedToBrightFrameBorder(6));
    EXPECT_EQ(state.status, PaperStatus::Locked);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    expectCornersNear(state.corners_image, kSheet, 2.0F);
}

TEST(PaperEdgeTrackingTest, ReacquiresAfterLossFollowingPartialEdgeTracking) {
    PaperTrackerConfig config;
    config.detection_width = 640;
    config.max_coast_frames = 2;
    PaperTracker tracker(config);

    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 3; ++sequence) {
        state = tracker.update(makeSheetFrame(sequence, 0, 0));
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);

    for (std::uint64_t sequence = 3; sequence < 6; ++sequence) {
        state = tracker.update(makeSheetWithInteriorShadow(sequence, 150, 100, 450, 380, 80, 12));
    }
    ASSERT_EQ(state.status, PaperStatus::Lost);
    EXPECT_FALSE(state.image_to_normalized.has_value());

    state = tracker.update(makeSheetConnectedToBrightFrameBorder(6));
    EXPECT_EQ(state.status, PaperStatus::Locked);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    expectCornersNear(state.corners_image, kSheet, 2.0F);
}
