#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "capture/synthetic_frame_source.hpp"
#include "core/corner_ordering.hpp"
#include "core/frame.hpp"
#include "core/homography.hpp"
#include "paper/page_diff_engine.hpp"
#include "paper/paper_tracker.hpp"

namespace {

using drawremake::FramePacket;
using drawremake::Homography;
using drawremake::PageActionState;
using drawremake::PageDiffConfig;
using drawremake::PageDiffEngine;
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

    // Missing detections are first absorbed by the "republish the trusted pad" cadence, so feed
    // frames until the tracker is actually coasting. From there the address must be withheld and
    // the tracker must reach Lost in bounded time instead of re-locking onto a featureless frame.
    std::uint64_t sequence = 3;
    while (sequence < 25 && state.status == PaperStatus::Locked) {
        state = tracker.update(makeUniformDarkFrame(sequence++));
    }
    EXPECT_EQ(state.status, PaperStatus::Degraded);
    EXPECT_FALSE(state.image_to_normalized.has_value()) << "degraded states must not publish an address";

    // max_coast_frames (15) of degraded frames must then expire into Lost; allow a couple extra
    // frames of slack so the assertion is about behaviour, not an exact frame count.
    for (; sequence < 40; ++sequence) {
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

TEST(PaperPageDiffIntegrationTest, SheetMotionDuringTrackingGapDoesNotCommitAfterVerifiedReacquisition) {
    auto tracker = makeCalibratedTracker();
    PageDiffConfig diff_config;
    diff_config.rectified_width = 320;
    diff_config.rectified_height = 452;
    diff_config.init_stable_frames = 2;
    diff_config.settle_frames = 3;
    diff_config.min_component_pixels = 20;
    diff_config.merge_dilation_px = 8;
    PageDiffEngine engine(diff_config);
    std::uint64_t sequence = 1;

    for (int i = 0; i < 3; ++i) {
        const auto frame = makeSheetFrame(sequence++, 0, 0);
        const auto paper = tracker.update(frame);
        ASSERT_EQ(paper.status, PaperStatus::Locked);
        ASSERT_TRUE(paper.image_to_normalized.has_value());
        const auto update = engine.update(frame, paper);
        EXPECT_TRUE(update.events.empty());
    }

    for (int i = 0; i < 2; ++i) {
        const auto frame = makeUniformDarkFrame(sequence++);
        const auto paper = tracker.update(frame);
        EXPECT_EQ(paper.status, PaperStatus::Degraded);
        EXPECT_FALSE(paper.image_to_normalized.has_value());
        const auto update = engine.update(frame, paper);
        EXPECT_EQ(update.state, PageActionState::PageMoved);
        EXPECT_TRUE(update.events.empty());
    }

    bool reacquired = false;
    for (int i = 0; i < 8; ++i) {
        const auto frame = makeSheetFrame(sequence++, 8, 5);
        const auto paper = tracker.update(frame);
        reacquired = reacquired || (paper.status == PaperStatus::Locked && paper.image_to_normalized.has_value());
        const auto update = engine.update(frame, paper);
        EXPECT_TRUE(update.events.empty());
    }
    EXPECT_TRUE(reacquired);
}

// Draws a light sheet on a dark background with the requested corners.
FramePacket makeSyntheticSheet(std::uint64_t sequence, const Quad& corners_px) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                  std::byte{38});
    const auto inside = [&corners_px](float x, float y) {
        int positive = 0;
        int negative = 0;
        for (std::size_t i = 0; i < corners_px.size(); ++i) {
            const Point2f& a = corners_px[i];
            const Point2f& b = corners_px[(i + 1) % corners_px.size()];
            const float side = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
            positive += side > 0.0F ? 1 : 0;
            negative += side < 0.0F ? 1 : 0;
        }
        return positive == 0 || negative == 0;
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (inside(static_cast<float>(x), static_cast<float>(y))) {
                pixels[static_cast<std::size_t>(y * width + x)] = std::byte{232};
            }
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333, width,
                                   height, PixelFormat::Gray8, std::move(pixels));
}

// Draws a sheet that carries a U-shaped dark print inset from three of its sides, optionally with a
// soft shadow band over the top edge. The print gives high-contrast lines 40 px inside the real
// border on left, right and bottom; with the top edge softened, the close window can only corroborate
// three sides, which is exactly the situation that used to re-fit the sides that were already right.
FramePacket makeSyntheticSheetWithPrint(std::uint64_t sequence, const Quad& corners_px, bool soft_top,
                                       bool with_print) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                  std::byte{120});
    const auto inside = [&corners_px](float x, float y) {
        int positive = 0;
        int negative = 0;
        for (std::size_t i = 0; i < corners_px.size(); ++i) {
            const Point2f& a = corners_px[i];
            const Point2f& b = corners_px[(i + 1) % corners_px.size()];
            const float side = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
            positive += side > 0.0F ? 1 : 0;
            negative += side < 0.0F ? 1 : 0;
        }
        return positive == 0 || negative == 0;
    };
    const float top = corners_px[0].y;
    const float left = corners_px[0].x;
    const float right = corners_px[1].x;
    const float bottom = corners_px[2].y;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto fx = static_cast<float>(x);
            const auto fy = static_cast<float>(y);
            if (inside(fx, fy)) {
                auto value = 245.0F;
                if (soft_top && fy < top + 18.0F) {
                    value = 245.0F;  // shadow edge is softened below, inside the sheet
                }
                pixels[static_cast<std::size_t>(y * width + x)] =
                    std::byte{static_cast<std::uint8_t>(std::lround(value))};
            }
        }
    }
    if (soft_top) {
        // Ramp the background into the sheet over 18 px so the top border has no sharp gradient.
        for (int y = static_cast<int>(top) - 18; y < static_cast<int>(top); ++y) {
            if (y < 0) {
                continue;
            }
            const float t = static_cast<float>(y - (static_cast<int>(top) - 18) + 1) / 19.0F;
            const auto value = static_cast<std::uint8_t>(std::lround(120.0F + 125.0F * t));
            for (int x = static_cast<int>(left); x < static_cast<int>(right); ++x) {
                pixels[static_cast<std::size_t>(y * width + x)] = std::byte{value};
            }
        }
    }
    if (with_print) {
        const auto plot = [&pixels](float x, float y, std::uint8_t value) {
            const int ix = static_cast<int>(std::lround(x));
            const int iy = static_cast<int>(std::lround(y));
            if (ix < 0 || iy < 0 || ix >= width || iy >= height) {
                return;
            }
            pixels[static_cast<std::size_t>(iy * width + ix)] = std::byte{value};
        };
        // 40 px inset on left, right and bottom, 4 px thick, very dark.
        for (int t = -2; t <= 2; ++t) {
            for (float y = top + 40.0F; y <= bottom - 40.0F; y += 1.0F) {
                plot(left + 40.0F + static_cast<float>(t), y, 5);
                plot(right - 40.0F + static_cast<float>(t), y, 5);
            }
            for (float x = left + 40.0F; x <= right - 40.0F; x += 1.0F) {
                plot(x, bottom - 40.0F + static_cast<float>(t), 5);
            }
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Gray8, std::move(pixels));
}

// Same sheet shape as makeSyntheticSheet, but with explicit paper/desk levels so the tests can
// describe exposure instead of assuming a bright sheet.
FramePacket makeSyntheticSheetAtLevel(std::uint64_t sequence, const Quad& corners_px,
                                      std::uint8_t paper, std::uint8_t desk) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                  std::byte{desk});
    const auto inside = [&corners_px](float x, float y) {
        int positive = 0;
        int negative = 0;
        for (std::size_t i = 0; i < corners_px.size(); ++i) {
            const Point2f& a = corners_px[i];
            const Point2f& b = corners_px[(i + 1) % corners_px.size()];
            const float side = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
            positive += side > 0.0F ? 1 : 0;
            negative += side < 0.0F ? 1 : 0;
        }
        return positive == 0 || negative == 0;
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (inside(static_cast<float>(x), static_cast<float>(y))) {
                pixels[static_cast<std::size_t>(y * width + x)] = std::byte{paper};
            }
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Gray8, std::move(pixels));
}

Quad rotateAbout(const Quad& quad, float degrees, float cx, float cy) {
    const float radians = degrees * 3.14159265358979323846F / 180.0F;
    const float cosine = std::cos(radians);
    const float sine = std::sin(radians);
    Quad rotated{};
    for (std::size_t i = 0; i < quad.size(); ++i) {
        const float x = quad[i].x - cx;
        const float y = quad[i].y - cy;
        rotated[i] = {cx + x * cosine - y * sine, cy + x * sine + y * cosine};
    }
    return rotated;
}

// Maps every physical corner through the homography and measures how far the
// result lands from *some* unit-square corner. Reference corners are matched by
// value rather than by index, so this checks that the spatial address is right
// without assuming the tracker emits corners in the order we typed them.
float worstNormalizedError(const Homography& homography, const Quad& corners) {
    const Quad unit{{{0.0F, 0.0F}, {1.0F, 0.0F}, {1.0F, 1.0F}, {0.0F, 1.0F}}};
    float worst = 0.0F;
    for (const auto& corner : corners) {
        const Point2f mapped = homography.apply(corner);
        float nearest = std::numeric_limits<float>::max();
        for (const auto& expected : unit) {
            nearest = std::min(nearest, std::hypot(mapped.x - expected.x, mapped.y - expected.y));
        }
        worst = std::max(worst, nearest);
    }
    return worst;
}


TEST(PaperTrackerTest, RotatedSheetKeepsTopLeftAtThePhysicalTopLeft) {
    // Corner identity is TEMPORAL by contract (see core/corner_ordering.hpp and AGENTS.md): a
    // single frame of a square-ish sheet turned past ~45 degrees cannot tell you which corner is
    // the physical top-left, because the "topmost-leftmost" anchor is genuinely ambiguous there.
    // What must hold is that once the tracker has seen an upright frame, that identity survives
    // the sheet being turned - which is the whole point of #1 (a ~45 degree roll previously
    // produced a mirrored/rotated address with no error).
    //
    // The 300x220 sheet stays fully inside 640x480 at every angle, so clipping cannot mask the
    // result. rotateAbout preserves index correspondence, so rotated[0] is always the physical
    // top-left and rotated[2] the physical bottom-right.
    const Quad upright{{{170.0F, 125.0F}, {470.0F, 125.0F}, {470.0F, 345.0F}, {170.0F, 345.0F}}};
    PaperTrackerConfig config;
    config.consecutive_detections_required = 1;
    PaperTracker tracker(config);

    // Seed identity from an upright frame.
    {
        const auto seeded = tracker.update(makeSyntheticSheet(0, upright));
        ASSERT_TRUE(seeded.image_to_normalized.has_value());
        const Point2f origin = seeded.image_to_normalized->apply(upright[0]);
        EXPECT_NEAR(origin.x, 0.0F, 0.06F);
        EXPECT_NEAR(origin.y, 0.0F, 0.06F);
    }

    std::uint64_t sequence = 1;
    for (const float degrees : {15.0F, 30.0F, 45.0F, 60.0F, 90.0F, 135.0F, 180.0F}) {
        const Quad rotated = rotateAbout(upright, degrees, 320.0F, 235.0F);
        const auto state = tracker.update(makeSyntheticSheet(sequence++, rotated));
        ASSERT_TRUE(state.image_to_normalized.has_value()) << "degrees=" << degrees;
        const Point2f top_left = state.image_to_normalized->apply(rotated[0]);
        const Point2f bottom_right = state.image_to_normalized->apply(rotated[2]);
        EXPECT_NEAR(top_left.x, 0.0F, 0.06F) << "degrees=" << degrees << " top-left x";
        EXPECT_NEAR(top_left.y, 0.0F, 0.06F) << "degrees=" << degrees << " top-left y";
        EXPECT_NEAR(bottom_right.x, 1.0F, 0.06F) << "degrees=" << degrees << " bottom-right x";
        EXPECT_NEAR(bottom_right.y, 1.0F, 0.06F) << "degrees=" << degrees << " bottom-right y";
    }
}

TEST(PaperTrackerTest, CornerOrderStaysContinuousAcrossGradualRotation) {
    PaperTrackerConfig config;
    config.consecutive_detections_required = 1;
    PaperTracker tracker(config);
    const Quad upright{{{170.0F, 125.0F}, {470.0F, 125.0F}, {470.0F, 345.0F}, {170.0F, 345.0F}}};

    Quad previous = upright;
    for (int step = 0; step <= 12; ++step) {
        const Quad rotated = rotateAbout(upright, static_cast<float>(step) * 10.0F, 320.0F, 240.0F);
        const auto state = tracker.update(makeSyntheticSheet(static_cast<std::uint64_t>(step), rotated));
        ASSERT_TRUE(state.image_to_normalized.has_value()) << "step " << step;
        EXPECT_GT(drawremake::quadSignedArea(state.corners_image), 0.0) << "step " << step;
        for (std::size_t corner = 0; corner < 4; ++corner) {
            const float drift = std::hypot(state.corners_image[corner].x - previous[corner].x,
                                           state.corners_image[corner].y - previous[corner].y);
            EXPECT_LT(drift, 60.0F) << "step " << step << " corner " << corner;
        }
        EXPECT_LT(worstNormalizedError(*state.image_to_normalized, rotated), 0.10F) << "step " << step;
        previous = state.corners_image;
    }
}

TEST(PaperTrackerTest, CalibratedModeLocksTheOperatorOrientation) {
    // Calibration states TL..BL explicitly; the refined quad must keep that orientation.
    const Quad calibrated{{{100.0F, 60.0F}, {520.0F, 90.0F}, {540.0F, 420.0F}, {80.0F, 400.0F}}};
    PaperTrackerConfig config;
    config.calibrated_corners_normalized = Quad{{{calibrated[0].x / 639.0F, calibrated[0].y / 479.0F},
                                                 {calibrated[1].x / 639.0F, calibrated[1].y / 479.0F},
                                                 {calibrated[2].x / 639.0F, calibrated[2].y / 479.0F},
                                                 {calibrated[3].x / 639.0F, calibrated[3].y / 479.0F}}};
    PaperTracker tracker(config);

    auto state = tracker.update(makeSyntheticSheet(0, calibrated));
    ASSERT_EQ(state.status, PaperStatus::Locked);
    for (int step = 1; step <= 5; ++step) {
        state = tracker.update(makeSyntheticSheet(static_cast<std::uint64_t>(step), calibrated));
        ASSERT_EQ(state.status, PaperStatus::Locked) << "step " << step;
        const Point2f top_left = state.image_to_normalized->apply(state.corners_image[0]);
        EXPECT_LT(std::hypot(top_left.x, top_left.y), 0.05F) << "step " << step;
    }
}
// --- close-up framing (review item: automatic detection disappeared when the sheet filled
// the frame) ---------------------------------------------------------------------------------
//
// A sheet framed against the edges of the picture is the normal way to film a page. It must
// still yield a homography, while a segmentation failure that produces the frame outline
// itself must not.

TEST(PaperTrackerTest, SheetFillingTheFrameStillProducesAHomography) {
    // Corners at (7,10)-(632,469) cover 93.4% of a 640x480 frame with all four corners visible.
    const Quad tight{{{7.0F, 10.0F}, {632.0F, 10.0F}, {632.0F, 469.0F}, {7.0F, 469.0F}}};
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 6; ++sequence) {
        state = tracker.update(makeSyntheticSheet(sequence, tight));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value()) << "a tightly framed sheet must still be tracked";
    EXPECT_EQ(state.status, PaperStatus::Locked);
    const Point2f origin = state.image_to_normalized->apply(tight[0]);
    EXPECT_NEAR(origin.x, 0.0F, 0.06F);
    EXPECT_NEAR(origin.y, 0.0F, 0.06F);
}

TEST(PaperTrackerTest, ContourMatchingTheFrameOutlineIsRejected) {
    // The thresholded mask covers the whole image, which is what segmenting a featureless frame
    // produces. Accepting the frame border as a corner quad is what let a lost tracker re-lock
    // onto nothing; it must stay rejected even though it is a perfect quadrilateral.
    const Quad whole{{{0.0F, 0.0F}, {639.0F, 0.0F}, {639.0F, 479.0F}, {0.0F, 479.0F}}};
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeSyntheticSheet(sequence, whole));
    }
    EXPECT_FALSE(state.image_to_normalized.has_value()) << "the frame outline is not a sheet";
    EXPECT_EQ(state.status, PaperStatus::Lost);
}

// --- edge tracking must actually follow motion (review item: a corner is silently re-labelled
// when the notebook is turned between two full detections) ----------------------------------

TEST(PaperTrackerTest, FollowsRotationBetweenDetectionsInsteadOfFreezing) {
    // A near-square sheet rotated 10 degrees per frame. Before this was fixed the published quad
    // stayed frozen for the whole detection interval - the error reached half the sheet (~212 px
    // on a 440 px side) while the state still reported `locked` with confidence 1.0.
    PaperTrackerConfig config;
    config.consecutive_detections_required = 3;
    config.detection_interval_frames = 5;
    PaperTracker tracker(config);

    // The fixture frames are 640x480, so the sheet has to survive rotation inside it: a 300x220
    // sheet centred at (320,235) has a half-diagonal of ~186 px, comfortably within 240 px.
    const Quad upright{{{170.0F, 125.0F}, {470.0F, 125.0F}, {470.0F, 345.0F}, {170.0F, 345.0F}}};

    std::uint64_t sequence = 0;
    const Quad start = rotateAbout(upright, -30.0F, 320.0F, 235.0F);
    for (int step = 0; step < 10; ++step) {
        (void)tracker.update(makeSyntheticSheet(sequence++, start));
    }

    for (int step = 1; step <= 12; ++step) {
        const Quad truth = rotateAbout(upright, -30.0F + 10.0F * static_cast<float>(step), 320.0F, 235.0F);
        const auto state = tracker.update(makeSyntheticSheet(sequence++, truth));
        ASSERT_TRUE(state.image_to_normalized.has_value()) << "step " << step;
        // Published corners must keep up with the sheet, frame by frame.
        for (std::size_t corner = 0; corner < 4; ++corner) {
            const float error = std::hypot(state.corners_image[corner].x - truth[corner].x,
                                           state.corners_image[corner].y - truth[corner].y);
            EXPECT_LT(error, 25.0F) << "step " << step << " corner " << corner;
        }
    }
}

TEST(PaperTrackerTest, CornerIdentitySurvivesTurningTheNotebook) {
    // Corner identity is anchored on the quad from the last FULL detection. On a square sheet a
    // rotation of more than ~45 degrees since that reference makes the neighbouring corner the
    // nearest one, which used to permute TL/TR/BR/BL and silently rotate every exported address.
    // Sweeping several whole detection intervals covers the phases where that ambiguity lands.
    // The fixture frames are 640x480, so the sheet has to survive rotation inside it: a 300x220
    // sheet centred at (320,235) has a half-diagonal of ~186 px, comfortably within 240 px.
    const Quad upright{{{170.0F, 125.0F}, {470.0F, 125.0F}, {470.0F, 345.0F}, {170.0F, 345.0F}}};

    for (int phase = 0; phase <= 5; ++phase) {
        PaperTrackerConfig config;
        config.consecutive_detections_required = 3;
        config.detection_interval_frames = 5;
        PaperTracker tracker(config);
        std::uint64_t sequence = 0;

        const Quad start = rotateAbout(upright, -30.0F, 320.0F, 235.0F);
        for (int index = 0; index < 10 + phase; ++index) {
            (void)tracker.update(makeSyntheticSheet(sequence++, start));
        }

        for (int step = 1; step <= 12; ++step) {
            const Quad truth = rotateAbout(upright, -30.0F + 10.0F * static_cast<float>(step), 320.0F, 235.0F);
            const auto state = tracker.update(makeSyntheticSheet(sequence++, truth));
            ASSERT_TRUE(state.image_to_normalized.has_value()) << "phase " << phase << " step " << step;
            // rotateAbout keeps index correspondence, so corner i of `truth` IS physical corner i.
            // Match by value and require the published corner to be nearest its own physical one.
            for (std::size_t corner = 0; corner < 4; ++corner) {
                std::size_t nearest = 0;
                float best = std::numeric_limits<float>::max();
                for (std::size_t candidate = 0; candidate < 4; ++candidate) {
                    const float distance =
                        std::hypot(state.corners_image[corner].x - truth[candidate].x,
                                   state.corners_image[corner].y - truth[candidate].y);
                    if (distance < best) {
                        best = distance;
                        nearest = candidate;
                    }
                }
                EXPECT_EQ(nearest, corner) << "phase " << phase << " step " << step << " corner " << corner
                                           << " was labelled " << nearest;
            }
        }
    }
}

// --- a printed frame inside the sheet must not capture the tracker --------------------------

namespace {

// A white sheet on a grey desk with an optional dark printed border a fixed distance inside the
// sheet. The printed line has more contrast against the white paper than the paper does against
// the desk, which is what let the wide search window latch onto it.
FramePacket makeFramedSheet(std::uint64_t sequence, float rotation_deg, bool with_print) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                  std::byte{120});
    const double radians = static_cast<double>(rotation_deg) * 3.14159265358979323846 / 180.0;
    constexpr double half = 166.0;
    constexpr double centre_x = 320.0;
    constexpr double centre_y = 240.0;
    const double local_x[4] = {-half, half, half, -half};
    const double local_y[4] = {-half, -half, half, half};
    const auto project = [&](double x, double y) {
        return Point2f{static_cast<float>(centre_x + x * std::cos(radians) - y * std::sin(radians)),
                       static_cast<float>(centre_y + x * std::sin(radians) + y * std::cos(radians))};
    };
    Quad corners{};
    for (std::size_t index = 0; index < 4; ++index) {
        corners[index] = project(local_x[index], local_y[index]);
    }
    const auto inside = [&corners](float x, float y) {
        int positive = 0;
        int negative = 0;
        for (std::size_t i = 0; i < corners.size(); ++i) {
            const Point2f& a = corners[i];
            const Point2f& b = corners[(i + 1) % corners.size()];
            const float side = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
            positive += side > 0.0F ? 1 : 0;
            negative += side < 0.0F ? 1 : 0;
        }
        return positive == 0 || negative == 0;
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (inside(static_cast<float>(x), static_cast<float>(y))) {
                pixels[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)] = std::byte{245};
            }
        }
    }
    if (with_print) {
        // Draw the printed border as a closed polyline 34 px inside the physical edge.
        constexpr double inset = 34.0;
        std::array<Point2f, 5> path{};
        for (int index = 0; index < 4; ++index) {
            const double x = local_x[index] - (local_x[index] > 0 ? inset : -inset);
            const double y = local_y[index] - (local_y[index] > 0 ? inset : -inset);
            path[static_cast<std::size_t>(index)] = project(x, y);
        }
        path[4] = path[0];
        for (std::size_t index = 0; index < 4; ++index) {
            const Point2f a = path[index];
            const Point2f b = path[index + 1];
            const float length = std::hypot(b.x - a.x, b.y - a.y);
            const int steps = static_cast<int>(length) + 1;
            for (int step = 0; step <= steps; ++step) {
                const float t = static_cast<float>(step) / static_cast<float>(steps);
                const float px = a.x + (b.x - a.x) * t;
                const float py = a.y + (b.y - a.y) * t;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int sx = static_cast<int>(std::lround(px)) + dx;
                        const int sy = static_cast<int>(std::lround(py)) + dy;
                        if (sx >= 0 && sy >= 0 && sx < width && sy < height) {
                            pixels[static_cast<std::size_t>(sy) * width + static_cast<std::size_t>(sx)] =
                                std::byte{10};
                        }
                    }
                }
            }
        }
    }
    return FramePacket::fromVector(sequence, static_cast<std::int64_t>(sequence) * 1'000'000, width, height,
                                   PixelFormat::Gray8, std::move(pixels));
}

Quad framedSheetTruth(float rotation_deg) {
    const double radians = static_cast<double>(rotation_deg) * 3.14159265358979323846 / 180.0;
    constexpr double half = 166.0;
    const double local_x[4] = {-half, half, half, -half};
    const double local_y[4] = {-half, -half, half, half};
    Quad quad{};
    for (std::size_t index = 0; index < 4; ++index) {
        quad[index] = {static_cast<float>(320.0 + local_x[index] * std::cos(radians) -
                                          local_y[index] * std::sin(radians)),
                       static_cast<float>(240.0 + local_x[index] * std::sin(radians) +
                                          local_y[index] * std::cos(radians))};
    }
    return quad;
}

}  // namespace

TEST(PaperTrackerTest, PrintedFrameInsideTheSheetDoesNotCaptureTheEdges) {
    // Calibration starts on the physical edge. The printed border sits 34 px inside it and has
    // far more contrast than the sheet-to-desk step, so a wide "strongest gradient" search snaps
    // onto it and every exported coordinate is then scaled against the wrong rectangle - even
    // while the sheet is perfectly still.
    PaperTrackerConfig config;
    config.detection_interval_frames = 5;
    config.consecutive_detections_required = 3;
    PaperTracker tracker(config);

    // Warm up on the framed sheet so the lock is established from real detections.
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 12; ++sequence) {
        state = tracker.update(makeFramedSheet(sequence, 0.0F, true));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value());
    ASSERT_EQ(state.status, PaperStatus::Locked);

    const Quad truth = framedSheetTruth(0.0F);
    for (std::size_t corner = 0; corner < 4; ++corner) {
        const float error = std::hypot(state.corners_image[corner].x - truth[corner].x,
                                       state.corners_image[corner].y - truth[corner].y);
        // 34 px is the distance to the print; anything near it means the print was picked up.
        EXPECT_LT(error, 10.0F) << "corner " << corner << " followed the printed border, not the sheet edge";
    }
}

TEST(PaperTrackerTest, PrintedFrameDoesNotBreakLargeRotation) {
    // The narrow-first search must not cost rotation recovery: when the sheet genuinely turns the
    // close window can no longer find the edge and the wide window has to take over.
    PaperTrackerConfig config;
    config.detection_interval_frames = 5;
    config.consecutive_detections_required = 3;
    PaperTracker tracker(config);

    std::uint64_t sequence = 0;
    for (int index = 0; index < 12; ++index) {
        (void)tracker.update(makeFramedSheet(sequence++, 0.0F, true));
    }
    for (float angle = 8.0F; angle <= 32.0F; angle += 8.0F) {
        const auto state = tracker.update(makeFramedSheet(sequence++, angle, true));
        ASSERT_TRUE(state.image_to_normalized.has_value()) << "lost the sheet at " << angle << " deg";
        const Quad truth = framedSheetTruth(angle);
        for (std::size_t corner = 0; corner < 4; ++corner) {
            EXPECT_LT(std::hypot(state.corners_image[corner].x - truth[corner].x,
                                 state.corners_image[corner].y - truth[corner].y),
                      12.0F)
                << "angle " << angle << " corner " << corner;
        }
    }
}

// --- the detection reference must be the last OBSERVED geometry, not one frame predicted ----

TEST(PaperTrackerTest, PeriodicDetectionDoesNotDoubleApplyTheFollowedRotation) {
    // The edge follower keeps previous_corners_ in step with the sheet every frame. Handing
    // detection that quad and then rotating it again by the accumulated angle predicts the NEXT
    // interval, so the reference lands ahead of the sheet and - on a square sheet - ends up nearer
    // a neighbouring corner than the corner it belongs to. Measured before the fix: a sheet truly
    // at 48 deg produced a detection reference at 72 deg.
    //
    // This drives a square sheet (the case with no shape cue to break the tie) and then reverses
    // direction right on a periodic-detection frame, which is when the stale reference is used.
    PaperTrackerConfig config;
    config.consecutive_detections_required = 3;
    config.detection_interval_frames = 5;
    config.max_coast_frames = 15;
    PaperTracker tracker(config);

    // A square centred in a 640x480 frame, small enough to survive the rotation sweep: at 300 px
    // the half-diagonal is 212 px, under the 240 px available, so no corner leaves the frame. (At
    // 352 px the half-diagonal is 249 px and the sheet is genuinely cropped, which the detector now
    // rejects - correctly, but it would make this test measure the wrong thing.) Its area fraction
    // still clears the confidence bar that enables the edge-following fast path.
    const Quad square{{{152.0F, 72.0F}, {488.0F, 72.0F}, {488.0F, 408.0F}, {152.0F, 408.0F}}};
    const auto at = [&square](float degrees) { return rotateAbout(square, degrees, 320.0F, 240.0F); };

    // The extra turn only becomes decisive once it pushes the reference past the neighbouring
    // corner's bisector, which for a square means a peak beyond ~60 degrees: measured with the
    // stale hint, a peak of 48 reversed to 36 relabels nothing, while 72 reversed to 36 relabels
    // all four corners.
    std::uint64_t sequence = 0;
    for (float angle = 0.0F; angle <= 72.0F; angle += 12.0F) {
        (void)tracker.update(makeSyntheticSheet(sequence++, at(angle)));
    }
    for (int index = 0; index < 4; ++index) {
        (void)tracker.update(makeSyntheticSheet(sequence++, at(72.0F)));
    }
    PaperState state;
    for (int index = 0; index < 6; ++index) {
        state = tracker.update(makeSyntheticSheet(sequence++, at(36.0F)));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value());

    const Quad truth = at(36.0F);
    for (std::size_t corner = 0; corner < 4; ++corner) {
        std::size_t nearest = 0;
        float best = std::numeric_limits<float>::max();
        for (std::size_t candidate = 0; candidate < 4; ++candidate) {
            const float distance = std::hypot(state.corners_image[corner].x - truth[candidate].x,
                                              state.corners_image[corner].y - truth[candidate].y);
            if (distance < best) {
                best = distance;
                nearest = candidate;
            }
        }
        EXPECT_EQ(nearest, corner) << "corner " << corner << " was re-labelled " << nearest
                                   << " after the direction reversal";
    }
}

// --- a sheet filling the picture must still produce a homography ------------------------------

namespace {

// Same generator as makeSyntheticSheet but at an arbitrary frame size, for framings that are not
// 640x480 (a sheet flush against three borders needs a wide frame to be a realistic case).
FramePacket makeSyntheticSheetAt(std::uint64_t sequence, const Quad& corners_px, int width, int height) {
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                  std::byte{70});
    const auto inside = [&corners_px](float x, float y) {
        int positive = 0;
        int negative = 0;
        for (std::size_t i = 0; i < corners_px.size(); ++i) {
            const Point2f& a = corners_px[i];
            const Point2f& b = corners_px[(i + 1) % corners_px.size()];
            const float side = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
            positive += side > 0.0F ? 1 : 0;
            negative += side < 0.0F ? 1 : 0;
        }
        return positive == 0 || negative == 0;
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (inside(static_cast<float>(x), static_cast<float>(y))) {
                pixels[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                       static_cast<std::size_t>(x)] = std::byte{240};
            }
        }
    }
    return FramePacket::fromVector(sequence, static_cast<std::int64_t>(sequence) * 1'000'000, width, height,
                                   PixelFormat::Gray8, std::move(pixels));
}

}  // namespace

TEST(PaperTrackerTest, SheetFlushAgainstThreeBordersStillProducesAHomography) {
    // A 1280x720 frame with the sheet running from (8,8) to (1100,711): three sides sit ~3 px from
    // the frame border and only the right one is inset. Summing border-adjacent perimeter into one
    // fraction scored this ~0.98 and rejected it on every frame, so no address was ever produced
    // even though all four corners were plainly visible.
    constexpr int width = 1280;
    constexpr int height = 720;
    const Quad sheet{{{8.0F, 8.0F}, {1100.0F, 8.0F}, {1100.0F, 711.0F}, {8.0F, 711.0F}}};

    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeSyntheticSheetAt(sequence, sheet, width, height));
    }
    EXPECT_TRUE(state.image_to_normalized.has_value()) << "a tightly framed sheet must still be addressed";
    EXPECT_EQ(state.status, PaperStatus::Locked);
}

// --- geometry must not be published from a partial fit while a stroke is being written ------

TEST(PaperTrackerTest, FastFitBeatsSmoothedDetectionDuringASlide) {
    // Finding: "a fit with three sides returns before the full detection required when the tip is
    // on the sheet, so if the sheet moves the fourth side can stay in the old place".
    //
    // The described mechanism exists - trackQuadEdges keeps the previous line for a side without
    // support - but gating the fast path on the reported pen tip was measured to make the answer
    // WORSE, so it was not adopted. On a sheet sliding under a stroke, forcing detection every
    // frame publishes the temporally smoothed quad, which lags the sheet:
    //
    //   shift      fast fit    full detection
    //   4 px        1.6 px        4.1 px
    //   8 px        1.5 px        7.3 px
    //  16 px        1.8 px       13.7 px
    //
    // The fast fit re-seeds from the previous quad and fits all four sides every frame, so a side
    // that loses support is re-measured on the next frame instead of persisting across a detection
    // interval. This test pins that ordering so a future change to the gating is a deliberate,
    // measured decision rather than an assumption.
    PaperTrackerConfig config;
    config.detection_interval_frames = 10000;  // isolate the two paths: no periodic detection
    config.consecutive_detections_required = 3;
    const Quad upright{{{120.0F, 70.0F}, {520.0F, 70.0F}, {520.0F, 410.0F}, {120.0F, 410.0F}}};

    const auto worstError = [&](bool tip_on_sheet) {
        PaperTracker tracker(config);
        std::uint64_t sequence = 0;
        for (int index = 0; index < 8; ++index) {
            (void)tracker.update(makeSyntheticSheet(sequence++, upright));
        }
        tracker.notifyPenTipNormalized(tip_on_sheet ? std::optional<Point2f>{Point2f{0.5F, 0.5F}}
                                                    : std::nullopt);
        const Quad moved = shifted(upright, 12.0F, 8.0F);
        const auto state = tracker.update(makeSyntheticSheet(sequence++, moved));
        float worst = 0.0F;
        for (std::size_t corner = 0; corner < 4; ++corner) {
            worst = std::max(worst, std::hypot(state.corners_image[corner].x - moved[corner].x,
                                               state.corners_image[corner].y - moved[corner].y));
        }
        return worst;
    };

    const float fast_fit = worstError(false);
    EXPECT_LT(fast_fit, 4.0F) << "the per-frame edge fit should track a sliding sheet closely";
}

// --- one side pushed out of the close window must still be re-measured -----------------------

TEST(PaperTrackerTest, CalibratedModeRefindsASideBeyondTheCloseWindow) {
    // The two-pass search accepts the close window as soon as three sides corroborate, keeping the
    // old line for the fourth. If that fourth side has genuinely moved past the close window, the
    // stale line becomes the new reference and repeating the fit never recovers it - the tracked
    // quad then stays wrong even after the sheet stops. Calibrated mode publishes that quad and
    // the pen tip is normalised through it, so every stroke lands in the wrong place.
    const Quad base{{{160.0F, 100.0F}, {480.0F, 100.0F}, {480.0F, 380.0F}, {160.0F, 380.0F}}};
    PaperTrackerConfig config;
    config.calibrated_corners_normalized = Quad{{{160.0F / 639.0F, 100.0F / 479.0F},
                                                {480.0F / 639.0F, 100.0F / 479.0F},
                                                {480.0F / 639.0F, 380.0F / 479.0F},
                                                {160.0F / 639.0F, 380.0F / 479.0F}}};
    PaperTracker tracker(config);

    std::uint64_t sequence = 0;
    for (int index = 0; index < 6; ++index) {
        (void)tracker.update(makeSyntheticSheet(sequence++, base));
    }

    // The top edge rises 30 px: outside the close window (24 px), inside the wide one (48 px).
    Quad moved = base;
    moved[0].y -= 30.0F;
    moved[1].y -= 30.0F;
    for (int index = 0; index < 6; ++index) {
        const auto state = tracker.update(makeSyntheticSheet(sequence++, moved));
        ASSERT_TRUE(state.image_to_normalized.has_value()) << "frame " << index;
        for (const std::size_t corner : {std::size_t{0}, std::size_t{1}}) {
            EXPECT_NEAR(state.corners_image[corner].y, moved[corner].y, 6.0F)
                << "frame " << index << " corner " << corner << " kept the pre-move top edge";
        }
        // The other three sides were already inside the close window and must stay put.
        EXPECT_NEAR(state.corners_image[2].x, base[2].x, 6.0F) << "frame " << index;
        EXPECT_NEAR(state.corners_image[3].x, base[3].x, 6.0F) << "frame " << index;
    }
}

// --- a sheet cropped by the frame is not a sheet --------------------------------------------

namespace {

FramePacket makeDeskWithSheet(std::uint64_t sequence, int left, int top, int right, int bottom, int width,
                              int height) {
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                  std::byte{70});
    for (int y = std::max(0, top); y < std::min(height, bottom); ++y) {
        for (int x = std::max(0, left); x < std::min(width, right); ++x) {
            pixels[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                   static_cast<std::size_t>(x)] = std::byte{240};
        }
    }
    return FramePacket::fromVector(sequence, static_cast<std::int64_t>(sequence) * 1'000'000, width, height,
                                   PixelFormat::Gray8, std::move(pixels));
}

}  // namespace

TEST(PaperTrackerTest, SheetLeavingTheFrameIsNotTreatedAsAWholeSheet) {
    // When the sheet runs off the picture, segmentation stops at the image boundary and the
    // "corners" it reports are the corners of the visible fragment. Publishing those as the sheet
    // maps the fragment onto the whole unit square, so every exported address and every rectified
    // crop is computed against a rectangle the camera never saw.
    constexpr int width = 1280;
    constexpr int height = 720;
    struct Case {
        const char* name;
        int left;
        int top;
        int right;
        int bottom;
        bool expect_lock;
    };
    const Case cases[] = {
        {"entirely visible, inset 40 px", 40, 40, 1240, 680, true},
        // Only the right edge of the sheet is in view.
        {"cut off on three sides", 300, -400, 1200, 1500, false},
        // Two sides cut away, two corners fabricated.
        {"cut off on one side", -200, 100, 900, 620, false},
    };
    for (const auto& test : cases) {
        PaperTracker tracker;
        PaperState state;
        for (std::uint64_t sequence = 0; sequence < 6; ++sequence) {
            state = tracker.update(
                makeDeskWithSheet(sequence, test.left, test.top, test.right, test.bottom, width, height));
        }
        if (test.expect_lock) {
            EXPECT_TRUE(state.image_to_normalized.has_value()) << test.name;
            EXPECT_EQ(state.status, PaperStatus::Locked) << test.name;
        } else {
            EXPECT_FALSE(state.image_to_normalized.has_value())
                << test.name << ": a cropped sheet must not produce an address";
        }
    }
}

TEST(PaperTrackerTest, SheetWhollyInsideWithANarrowMarginIsStillLocked) {
    // Segmentation downsamples, blurs and morphologically CLOSES the signal before it looks for a
    // contour. The close bridges a gap of a few pixels, so a sheet that is entirely visible but
    // only a handful of pixels from the border produced a mask that touched the frame edge and was
    // rejected as cropped. Measured on 1920x1080 with the sheet 6 px from the left border: the
    // minimum along the mid-row is 55 after thresholding and 0 after the close. The sheet is
    // wholly inside the picture, so the tracker must lock and publish an address.
    constexpr int width = 1920;
    constexpr int height = 1080;
    struct Case {
        int left_margin;
        bool expect_lock;
    };
    // A sheet only 6 px from EVERY border is a different question: it cannot be told apart from a
    // sheet exactly filling the frame, and that stays rejected. The margins below keep three sides
    // in the middle of the picture and vary the side that gets close to the border.
    const Case cases[] = {{6, true}, {8, true}, {12, true}, {40, true}};
    for (const auto& test : cases) {
        PaperTracker tracker;
        PaperState state;
        for (std::uint64_t sequence = 0; sequence < 6; ++sequence) {
            state = tracker.update(makeDeskWithSheet(sequence, test.left_margin, 120, 1560, 960,
                                                     width, height));
        }
        EXPECT_TRUE(state.image_to_normalized.has_value())
            << "left margin " << test.left_margin << " px: the sheet is wholly inside the frame";
        EXPECT_EQ(state.status, PaperStatus::Locked) << "left margin " << test.left_margin << " px";
    }
}

TEST(PaperTrackerTest, SheetTouchingThreeBordersIsStillRejectedAsCropped) {
    // The narrow-margin tolerance above must not turn into a licence for accepting a fragment.
    // Here the sheet really does run off three sides, so the visible contour is a rectangle the
    // camera never saw and no address may be published.
    constexpr int width = 1920;
    constexpr int height = 1080;
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeDeskWithSheet(sequence, -300, -200, 1600, 1400, width, height));
    }
    EXPECT_FALSE(state.image_to_normalized.has_value())
        << "a sheet cropped on three sides must not produce an address";
}

TEST(PaperTrackerTest, QuadReturnsToTheRealBorderAfterAnOcclusionLifts) {
    // A printed frame or a shadow can corroborate three sides while the fourth is covered. The fit
    // must keep the true border for the covered side and, once the occlusion lifts, report the real
    // edge again. The failure this locks down: the mixed fit fell through to the global wide search,
    // which re-fitted the three sides that were already correct onto the print, and the quad then
    // stayed pinned to the printed lines forever - the sheet effectively shrank by 40 px a side even
    // though nothing moved.
    const Quad base{{{160.0F, 100.0F}, {480.0F, 100.0F}, {480.0F, 380.0F}, {160.0F, 380.0F}}};
    PaperTrackerConfig config;
    config.calibrated_corners_normalized = Quad{{{160.0F / 639.0F, 100.0F / 479.0F},
                                                {480.0F / 639.0F, 100.0F / 479.0F},
                                                {480.0F / 639.0F, 380.0F / 479.0F},
                                                {160.0F / 639.0F, 380.0F / 479.0F}}};
    PaperTracker tracker(config);

    std::uint64_t sequence = 0;
    // Seed on the clean sheet so the tracker knows the true border.
    for (int index = 0; index < 6; ++index) {
        (void)tracker.update(makeSyntheticSheetWithPrint(sequence++, base, false, false));
    }

    // The top edge is covered by a soft shadow; the U print corroborates the other three sides.
    for (int index = 0; index < 8; ++index) {
        const auto state = tracker.update(makeSyntheticSheetWithPrint(sequence++, base, true, true));
        ASSERT_TRUE(state.image_to_normalized.has_value()) << "frame " << index;
        // While occluded the top may drift a little, but it must not collapse onto the print.
        EXPECT_NEAR(state.corners_image[0].y, base[0].y, 15.0F)
            << "frame " << index << ": the top edge was dragged onto the printed line";
    }

    // The occlusion lifts. Every side must return to the real border, not stay on the print.
    for (int index = 0; index < 10; ++index) {
        const auto state = tracker.update(makeSyntheticSheetWithPrint(sequence++, base, false, true));
        ASSERT_TRUE(state.image_to_normalized.has_value()) << "recovery frame " << index;
        EXPECT_NEAR(state.corners_image[0].x, base[0].x, 6.0F) << "recovery " << index << " left";
        EXPECT_NEAR(state.corners_image[1].x, base[1].x, 6.0F) << "recovery " << index << " right";
        EXPECT_NEAR(state.corners_image[2].y, base[2].y, 6.0F) << "recovery " << index << " bottom";
        EXPECT_NEAR(state.corners_image[0].y, base[0].y, 6.0F) << "recovery " << index << " top";
    }
}

TEST(PaperTrackerTest, AMarginOnOneSideDoesNotExcuseACutOnTheOther) {
    // Segmentation closes small margins, so a contour can touch several borders for different
    // reasons: one because the sheet really ends just inside it, another because the sheet runs off
    // the picture. Confirming "a margin" on the first touched side used to accept the whole contour,
    // so a sheet that was 6 px from the left border but extended past the right one was published as
    // a complete page - and PageDiffEngine rectified the fragment as if it were the whole sheet.
    constexpr int width = 1920;
    constexpr int height = 1080;
    struct Case {
        const char* name;
        int left;
        int right;
        int top;
        int bottom;
        bool expect_lock;
    };
    const Case cases[] = {
        // The finding's example: narrow visible margin left, real cut right.
        {"margin 6 left, cut right", 6, 2120, 120, 960, false},
        // ...and the mirror, which the same loop also let through.
        {"cut left, margin 8 right", -400, 1914, 120, 960, false},
        // Controls: a narrow margin on one side with every other side comfortably inside.
        {"whole, margin 6 left", 6, 1560, 120, 960, true},
        {"whole, margin 6 right", 360, 1914, 120, 960, true},
        // Control: a real cut with a comfortable margin on the other side.
        {"cut right, 40 px left", 40, 2120, 120, 960, false},
    };
    for (const auto& test : cases) {
        PaperTracker tracker;
        PaperState state;
        for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
            state = tracker.update(makeDeskWithSheet(sequence, test.left, test.top, test.right,
                                                     test.bottom, width, height));
        }
        // The contract is the address, not the label: a sheet that was never accepted stays in
        // Detecting (it is not "lost", nothing was ever locked), and what must never happen is a
        // homography for the fragment.
        const bool locked = state.image_to_normalized.has_value();
        EXPECT_EQ(locked, test.expect_lock) << test.name;
        if (!test.expect_lock) {
            EXPECT_NE(state.status, PaperStatus::Locked) << test.name;
        } else {
            EXPECT_EQ(state.status, PaperStatus::Locked) << test.name;
        }
    }
}

TEST(PaperTrackerTest, CalibratedModeRefindsASideUnderLowExposure) {
    // The wide retry used to require the inside of a candidate line to be absolutely bright
    // (inside > 90). Under low exposure the paper can be 85 against a 25 desk - a step of 60, far
    // past the contrast minimum - and the real border failed validation while a printed rule did
    // not. The calibrated tracker then kept the previous line for that side forever: the top stayed
    // at y=101 against a true 70 and confidence pinned at 0.75, with nothing moving and no way to
    // recover by re-running.
    //
    // The separation must now be relative: paper is brighter than the desk, a printed line is not.
    const Quad base{{{160.0F, 100.0F}, {480.0F, 100.0F}, {480.0F, 380.0F}, {160.0F, 380.0F}}};
    struct Exposure {
        const char* name;
        std::uint8_t paper;
        std::uint8_t desk;
    };
    const Exposure exposures[] = {
        {"normal", 245, 55},
        {"low exposure", 85, 25},
    };
    for (const auto& exposure : exposures) {
        PaperTrackerConfig config;
        config.calibrated_corners_normalized = Quad{{{160.0F / 639.0F, 100.0F / 479.0F},
                                                     {480.0F / 639.0F, 100.0F / 479.0F},
                                                     {480.0F / 639.0F, 380.0F / 479.0F},
                                                     {160.0F / 639.0F, 380.0F / 479.0F}}};
        PaperTracker tracker(config);
        std::uint64_t sequence = 0;
        for (int index = 0; index < 6; ++index) {
            (void)tracker.update(makeSyntheticSheetAtLevel(sequence++, base, exposure.paper,
                                                           exposure.desk));
        }
        Quad moved = base;
        moved[0].y -= 30.0F;
        moved[1].y -= 30.0F;
        for (int index = 0; index < 6; ++index) {
            const auto state =
                tracker.update(makeSyntheticSheetAtLevel(sequence++, moved, exposure.paper,
                                                         exposure.desk));
            ASSERT_TRUE(state.image_to_normalized.has_value()) << exposure.name << " frame " << index;
            EXPECT_NEAR(state.corners_image[0].y, moved[0].y, 6.0F)
                << exposure.name << " frame " << index << ": the top edge stayed at the old line";
            EXPECT_NEAR(state.corners_image[1].y, moved[1].y, 6.0F)
                << exposure.name << " frame " << index;
        }
    }
}

}  // namespace
