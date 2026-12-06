#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

#include "capture/synthetic_frame_source.hpp"
#include "core/frame.hpp"
#include "paper/paper_tracker.hpp"

namespace {

using drawremake::FramePacket;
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
    spec.frame_count = 1;
    SyntheticFrameSource source(spec);
    const auto frame = source.next();
    ASSERT_TRUE(frame.has_value());

    PaperTracker tracker;
    const PaperState state = tracker.update(*frame);

    EXPECT_NE(state.status, PaperStatus::Lost);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    EXPECT_GT(state.confidence, 0.5F);
    expectCornersNear(state.corners_image, expectedCornersInPixels(spec), 6.0F);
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
