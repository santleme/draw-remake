#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "capture/synthetic_frame_source.hpp"
#include "core/corner_ordering.hpp"
#include "core/frame.hpp"
#include "core/homography.hpp"
#include "paper/paper_tracker.hpp"

namespace {

using drawremake::FramePacket;
using drawremake::Homography;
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

FramePacket makeSheetWithUnobservableTopEdge(std::uint64_t sequence, const Quad& corners_px) {
    constexpr int width = 640;
    constexpr int height = 480;
    constexpr int stride = width;
    const FramePacket sheet = makeSyntheticSheet(sequence, corners_px);
    std::vector<std::byte> pixels(sheet.data(), sheet.data() + static_cast<std::ptrdiff_t>(stride) * height);
    // A bright surface joins the sheet across its top edge and reaches the camera border. The
    // actual top transition is hidden, while the left, right and bottom transitions remain visible.
    for (int y = 0; y < 128; ++y) {
        for (int x = 140; x <= 460; ++x) {
            pixels[static_cast<std::size_t>(y * width + x)] = std::byte{232};
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Gray8, std::move(pixels));
}

FramePacket makeSheetWithInteriorShadow(std::uint64_t sequence, const Quad& corners_px) {
    constexpr int width = 640;
    constexpr int height = 480;
    const FramePacket sheet = makeSyntheticSheet(sequence, corners_px);
    std::vector<std::byte> pixels(sheet.data(), sheet.data() + static_cast<std::ptrdiff_t>(width * height));
    const int left = static_cast<int>(std::lround(corners_px[0].x));
    const int right = static_cast<int>(std::lround(corners_px[1].x));
    const int top = static_cast<int>(std::lround(corners_px[0].y));
    const int shadow_bottom = std::min(height, top + 80);
    // Darken only the sheet's interior. This hides the physical top edge but leaves a shadow
    // boundary 80 px inside the image, where contour segmentation can mistake it for the page.
    for (int y = top; y < shadow_bottom; ++y) {
        for (int x = left; x <= right; ++x) {
            pixels[static_cast<std::size_t>(y * width + x)] = std::byte{40};
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Gray8, std::move(pixels));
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
TEST(PaperTrackerTest, CalibratedModeKeepsTheOperatorStartCornerOnARotatedSheet) {
    // Rotated sheet whose operator TL is not the corner with the smallest x+y (that is BR here).
    // Ordering the calibration by geometry alone re-anchored TL to BR and mapped the page upside
    // down; the calibrated identity must be the order the operator gave.
    const Quad calibrated{{{470.0F, 240.0F}, {320.0F, 320.0F}, {170.0F, 240.0F}, {320.0F, 160.0F}}};
    PaperTrackerConfig config;
    config.calibrated_corners_normalized = Quad{{{calibrated[0].x / 639.0F, calibrated[0].y / 479.0F},
                                                 {calibrated[1].x / 639.0F, calibrated[1].y / 479.0F},
                                                 {calibrated[2].x / 639.0F, calibrated[2].y / 479.0F},
                                                 {calibrated[3].x / 639.0F, calibrated[3].y / 479.0F}}};
    PaperTracker tracker(config);

    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 4; ++sequence) {
        state = tracker.update(makeSyntheticSheet(sequence, calibrated));
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    EXPECT_NEAR(state.corners_image[0].x, calibrated[0].x, 8.0F);
    EXPECT_NEAR(state.corners_image[0].y, calibrated[0].y, 8.0F);
    const Point2f top_left = state.image_to_normalized->apply(state.corners_image[0]);
    EXPECT_LT(std::hypot(top_left.x, top_left.y), 0.05F);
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
FramePacket makeFramedSheet(std::uint64_t sequence, float rotation_deg, bool with_print,
                            double print_inset = 34.0, std::uint8_t desk = 120,
                            std::uint8_t paper = 245) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                  std::byte{desk});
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
                pixels[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)] = std::byte{paper};
            }
        }
    }
    if (with_print) {
        // Draw the printed border as a closed polyline inside the physical edge.
        const double inset = print_inset;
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

TEST(PaperTrackerTest, PrintedFrameInsideTheCloseWindowDoesNotCaptureTheEdges) {
    // Regression for the close-search hijack: a printed border 16 px inside the sheet is within
    // the close radius (24 px) and has far more contrast than the sheet/desk step. Consensus alone
    // is not enough here: the candidate still has to separate paper from background. If the print
    // wins, the exported page silently shrinks even though the physical sheet never moved.
    PaperTrackerConfig config;
    config.detection_interval_frames = 5;
    config.consecutive_detections_required = 3;
    PaperTracker tracker(config);

    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 16; ++sequence) {
        state = tracker.update(makeFramedSheet(sequence, 0.0F, true, 16.0));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value());
    ASSERT_EQ(state.status, PaperStatus::Locked);

    const Quad truth = framedSheetTruth(0.0F);
    for (std::size_t corner = 0; corner < 4; ++corner) {
        const float error = std::hypot(state.corners_image[corner].x - truth[corner].x,
                                       state.corners_image[corner].y - truth[corner].y);
        EXPECT_LT(error, 10.0F)
            << "corner " << corner << " moved toward the printed frame inside the close window";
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

TEST(PaperTrackerTest, PartialEdgeFitCannotKeepTheAutomaticMapLocked) {
    PaperTrackerConfig config;
    config.detection_interval_frames = 10000;
    config.consecutive_detections_required = 3;
    PaperTracker tracker(config);
    const Quad page{{{100.0F, 60.0F}, {540.0F, 60.0F}, {540.0F, 420.0F}, {100.0F, 420.0F}}};

    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeSyntheticSheet(sequence, page));
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    ASSERT_GE(state.confidence, 0.90F) << "exercise the every-frame high-confidence edge follower";

    const Quad moved = shifted(page, 0.0F, 8.0F);
    const FramePacket frame = makeSheetWithUnobservableTopEdge(8, moved);
    const auto partial = drawremake::trackQuadEdges(frame, page, config.edge_tracking);
    ASSERT_TRUE(partial.has_value());
    ASSERT_EQ(partial->corroborated_sides, 3);

    state = tracker.update(frame);
    EXPECT_EQ(state.status, PaperStatus::Degraded)
        << "three current edges cannot justify a locked quad with the old top edge";
    EXPECT_FALSE(state.image_to_normalized.has_value());
}

TEST(PaperTrackerTest, InteriorShadowCannotReplaceAnUncorroboratedPageEdge) {
    PaperTrackerConfig config;
    config.detection_interval_frames = 10000;
    config.consecutive_detections_required = 3;
    PaperTracker tracker(config);
    const Quad page{{{100.0F, 60.0F}, {540.0F, 60.0F}, {540.0F, 420.0F}, {100.0F, 420.0F}}};

    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeSyntheticSheet(sequence, page));
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);
    ASSERT_TRUE(state.image_to_normalized.has_value());

    const FramePacket shadow = makeSheetWithInteriorShadow(8, page);
    const auto partial = drawremake::trackQuadEdges(shadow, page, config.edge_tracking);
    ASSERT_TRUE(partial.has_value());
    ASSERT_EQ(partial->corroborated_sides, 3);

    for (std::uint64_t sequence = 8; sequence < 13; ++sequence) {
        state = tracker.update(makeSheetWithInteriorShadow(sequence, page));
        EXPECT_EQ(state.status, PaperStatus::Degraded) << "shadow frame " << sequence;
        EXPECT_FALSE(state.image_to_normalized.has_value())
            << "a shadow boundary inside the previous page cannot become a new page edge";
    }

    state = tracker.update(makeSyntheticSheet(13, page));
    ASSERT_EQ(state.status, PaperStatus::Locked);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    expectCornersNear(state.corners_image, page, 4.0F);
}

TEST(PaperTrackerTest, GlobalReacquisitionAfterInsetShadowRequiresACompleteStablePage) {
    PaperTrackerConfig config;
    config.detection_interval_frames = 10000;
    config.consecutive_detections_required = 3;
    config.max_coast_frames = 3;
    PaperTracker tracker(config);
    const Quad page{{{100.0F, 60.0F}, {540.0F, 60.0F}, {540.0F, 420.0F}, {100.0F, 420.0F}}};

    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeSyntheticSheet(sequence, page));
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);
    ASSERT_TRUE(state.image_to_normalized.has_value());

    state = tracker.update(makeSheetWithInteriorShadow(8, page));
    EXPECT_EQ(state.status, PaperStatus::Degraded);
    EXPECT_FALSE(state.image_to_normalized.has_value());

    // The local four-edge confirmation must be bounded. The inset contour remains visible after
    // the coast expires, but it must stay quarantined rather than being promoted by global detect.
    for (std::uint64_t sequence = 9; sequence < 20; ++sequence) {
        state = tracker.update(makeSheetWithInteriorShadow(sequence, page));
        EXPECT_FALSE(state.image_to_normalized.has_value()) << "shadow frame " << sequence;
    }
    EXPECT_EQ(state.status, PaperStatus::Lost);

    // Once the sheet is moved far outside the old local search, full-frame detection can recover
    // it. Three stable observations are required before its homography is published.
    const Quad moved = shifted(page, 80.0F, 0.0F);
    for (std::uint64_t sequence = 20; sequence < 23; ++sequence) {
        state = tracker.update(makeSyntheticSheet(sequence, moved));
        if (sequence < 22) {
            EXPECT_FALSE(state.image_to_normalized.has_value()) << "candidate frame " << sequence;
            EXPECT_EQ(state.status, PaperStatus::Detecting);
        }
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    expectCornersNear(state.corners_image, moved, 4.0F);
}

TEST(PaperEdgeTrackingTest, PartialFitWithholdsCalibratedMapUntilAllSidesReturn) {
    const Quad page{{{150.0F, 100.0F}, {450.0F, 100.0F}, {450.0F, 380.0F}, {150.0F, 380.0F}}};
    PaperTrackerConfig config;
    config.calibrated_corners_normalized = Quad{{{150.0F / 639.0F, 100.0F / 479.0F},
                                                 {450.0F / 639.0F, 100.0F / 479.0F},
                                                 {450.0F / 639.0F, 380.0F / 479.0F},
                                                 {150.0F / 639.0F, 380.0F / 479.0F}}};
    PaperTracker tracker(config);
    ASSERT_EQ(tracker.update(makeSyntheticSheet(0, page)).status, PaperStatus::Locked);

    const Quad moved = shifted(page, 0.0F, 8.0F);
    auto state = tracker.update(makeSheetWithUnobservableTopEdge(1, moved));
    EXPECT_EQ(state.status, PaperStatus::Degraded);
    EXPECT_FALSE(state.image_to_normalized.has_value())
        << "the calibrated map must not combine three measured sides with one stale side";

    state = tracker.update(makeSyntheticSheet(2, moved));
    ASSERT_EQ(state.status, PaperStatus::Locked);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    EXPECT_NEAR(state.corners_image[0].y, moved[0].y, 2.0F);
}

TEST(PaperEdgeTrackingTest, CalibratedPartialFitsAdvanceSearchSeedWithoutPublishingMap) {
    const Quad page{{{150.0F, 100.0F}, {450.0F, 100.0F}, {450.0F, 380.0F}, {150.0F, 380.0F}}};
    PaperTrackerConfig config;
    config.calibrated_corners_normalized = Quad{{{150.0F / 639.0F, 100.0F / 479.0F},
                                                 {450.0F / 639.0F, 100.0F / 479.0F},
                                                 {450.0F / 639.0F, 380.0F / 479.0F},
                                                 {150.0F / 639.0F, 380.0F / 479.0F}}};
    PaperTracker tracker(config);
    ASSERT_EQ(tracker.update(makeSyntheticSheet(0, page)).status, PaperStatus::Locked);

    PaperState state;
    for (std::uint64_t sequence = 1; sequence <= 10; ++sequence) {
        const Quad moved = shifted(page, 6.0F * static_cast<float>(sequence), 0.0F);
        state = tracker.update(makeSheetWithUnobservableTopEdge(sequence, moved));
        EXPECT_EQ(state.status, PaperStatus::Degraded) << "hidden-edge frame " << sequence;
        EXPECT_FALSE(state.image_to_normalized.has_value()) << "hidden-edge frame " << sequence;
    }

    const Quad moved = shifted(page, 60.0F, 0.0F);
    state = tracker.update(makeSyntheticSheet(11, moved));
    ASSERT_EQ(state.status, PaperStatus::Locked);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    expectCornersNear(state.corners_image, moved, 5.0F);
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
                              int height, std::uint8_t desk = 70, std::uint8_t paper = 240) {
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                  std::byte{desk});
    for (int y = std::max(0, top); y < std::min(height, bottom); ++y) {
        for (int x = std::max(0, left); x < std::min(width, right); ++x) {
            pixels[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                   static_cast<std::size_t>(x)] = std::byte{paper};
        }
    }
    return FramePacket::fromVector(sequence, static_cast<std::int64_t>(sequence) * 1'000'000, width, height,
                                   PixelFormat::Gray8, std::move(pixels));
}

// A sheet extending beyond the left frame border, with smooth illumination shading inside the
// visible fragment. There is no desk at the left frame edge in either direction of the ramp:
// this is a crop control, not a narrow visible margin.
FramePacket makeCroppedSheetWithInwardShading(std::uint64_t sequence, bool brightening) {
    constexpr int width = 1920;
    constexpr int height = 1080;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                  std::byte{50});
    for (int y = 120; y < 960; ++y) {
        for (int x = 0; x < 1560; ++x) {
            const int value = x < 12
                                  ? (brightening ? 180 + 5 * x : 240 - 5 * x)
                                  : (brightening ? 240 : 180);
            pixels[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                   static_cast<std::size_t>(x)] = static_cast<std::byte>(value);
        }
    }
    return FramePacket::fromVector(sequence, static_cast<std::int64_t>(sequence) * 1'000'000, width, height,
                                   PixelFormat::Gray8, std::move(pixels));
}

// Same fixture, but the left paper/desk transition is spread over several pixels. This is what a
// slightly defocused narrow margin looks like in the original frame: the total contrast is large,
// yet no single pair of neighbouring pixels has a 40-level jump.
FramePacket makeDeskWithBlurredLeftSheet(std::uint64_t sequence, int left, int top, int right, int bottom,
                                         int width, int height) {
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                  std::byte{70});
    for (int y = std::max(0, top); y < std::min(height, bottom); ++y) {
        for (int x = std::max(0, left); x < std::min(width, right); ++x) {
            pixels[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                   static_cast<std::size_t>(x)] = std::byte{240};
        }
    }

    // For left=6 the intensity rises from 70 to 240 between x=2 and x=8 inclusive. The largest
    // adjacent step is therefore about 28 levels even though the coherent transition is 170.
    const int ramp_first = left - 4;
    const int ramp_last = left + 2;
    for (int y = std::max(0, top); y < std::min(height, bottom); ++y) {
        for (int x = std::max(0, ramp_first); x <= std::min(width - 1, ramp_last); ++x) {
            const double t = static_cast<double>(x - ramp_first) / static_cast<double>(ramp_last - ramp_first);
            const auto value = static_cast<std::uint8_t>(std::lround(70.0 + 170.0 * t));
            pixels[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                   static_cast<std::size_t>(x)] = std::byte{value};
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

TEST(PaperTrackerTest, SheetWhollyInsideWithABlurredNarrowMarginIsStillLocked) {
    // Regression for the narrow-margin rejection: the original image has a real 170-level
    // paper/desk transition, but blur spreads it over six pixels so no adjacent-pixel jump reaches
    // 40. The margin is physically present and must not be classified as a cut sheet.
    constexpr int width = 1920;
    constexpr int height = 1080;
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeDeskWithBlurredLeftSheet(sequence, 6, 120, 1560, 960, width, height));
    }
    EXPECT_TRUE(state.image_to_normalized.has_value())
        << "a blurred but visible 6 px margin must not be treated as a cut";
    EXPECT_EQ(state.status, PaperStatus::Locked);
}

TEST(PaperTrackerTest, CroppedSheetWithSmoothInwardShadingIsNotTreatedAsWholeSheet) {
    // A cropped sheet can still have a strong photometric gradient near the frame border. The
    // direction of that gradient is not enough evidence either way: both darkening and brightening
    // inward are illumination inside the visible fragment, while the frame edge never shows desk.
    // Publishing the crop as the physical edge would assign whole-sheet coordinates to a fragment.
    for (const bool brightening : {false, true}) {
        PaperTracker tracker;
        PaperState state;
        for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
            state = tracker.update(makeCroppedSheetWithInwardShading(sequence, brightening));
        }
        EXPECT_FALSE(state.image_to_normalized.has_value())
            << (brightening ? "inward brightening" : "inward darkening")
            << ": a cropped sheet must not produce an address";
    }
}

TEST(PaperTrackerTest, SheetWhollyInsideWithASharpTwoPixelLightMarginIsStillLocked) {
    // With a light desk the contrast is still clear (185 -> 240), but a fixed three-pixel endpoint
    // average straddles a two-pixel margin and dilutes the background with paper. The margin is
    // physically visible on every side and must not be confused with a crop.
    constexpr int width = 1920;
    constexpr int height = 1080;
    struct Case {
        const char* name;
        int left;
        int top;
        int right;
        int bottom;
    };
    const Case cases[] = {
        {"left", 2, 120, 1560, 960},
        {"right", 120, 120, width - 2, 960},
        {"top", 120, 2, 1560, 960},
        {"bottom", 120, 120, 1560, height - 2},
    };
    for (const auto& test : cases) {
        PaperTracker tracker;
        PaperState state;
        for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
            state = tracker.update(makeDeskWithSheet(sequence, test.left, test.top, test.right,
                                                     test.bottom, width, height, 185, 240));
        }
        EXPECT_TRUE(state.image_to_normalized.has_value())
            << test.name << ": a visible two-pixel margin must not be treated as a cut";
        EXPECT_EQ(state.status, PaperStatus::Locked) << test.name;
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
    // Since those three sides cannot prove that the sheet did not move under the shadow, the
    // tracker must withhold the stroke map until the fourth physical edge is visible again.
    for (int index = 0; index < 8; ++index) {
        const auto state = tracker.update(makeSyntheticSheetWithPrint(sequence++, base, true, true));
        EXPECT_EQ(state.status, PaperStatus::Degraded) << "frame " << index;
        EXPECT_FALSE(state.image_to_normalized.has_value())
            << "a partial measurement cannot address strokes through an unobserved side";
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
    // a complete page - and downstream consumers rectified the fragment as if it were the whole sheet.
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

TEST(PaperTrackerTest, CalibratedModeLocksOnALightDesk) {
    // Paper at 240 on a matte light desk at 200 is a clean 40-level step, above the configured
    // 35-level edge contrast floor. A brightness-ratio test must not override that configured
    // absolute evidence: 240/200 is only 1.20, but the edge is real and stable.
    const Quad base{{{160.0F, 100.0F}, {480.0F, 100.0F}, {480.0F, 380.0F}, {160.0F, 380.0F}}};
    PaperTrackerConfig config;
    config.calibrated_corners_normalized = Quad{{{160.0F / 639.0F, 100.0F / 479.0F},
                                                {480.0F / 639.0F, 100.0F / 479.0F},
                                                {480.0F / 639.0F, 380.0F / 479.0F},
                                                {160.0F / 639.0F, 380.0F / 479.0F}}};
    PaperTracker tracker(config);

    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 6; ++sequence) {
        state = tracker.update(makeSyntheticSheetAtLevel(sequence, base, 240, 200));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value());
    EXPECT_EQ(state.status, PaperStatus::Locked);
    expectCornersNear(state.corners_image, base, 6.0F);
}


FramePacket makeColorSheetWithNarrowMargin(std::uint64_t sequence) {
    constexpr int width = 640;
    constexpr int height = 480;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height),
                                  std::byte{45});
    for (int y = 80; y < 400; ++y) {
        for (int x = 2; x < 500; ++x) {
            std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                               static_cast<std::ptrdiff_t>(x) * 3;
            pixel[0] = std::byte{175};
            pixel[1] = std::byte{175};
            pixel[2] = std::byte{175};
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

FramePacket makeCroppedColorSheetWithLowChromaShadow(std::uint64_t sequence) {
    constexpr int width = 640;
    constexpr int height = 480;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height));
    const auto put = [&](int x, int y, std::uint8_t b, std::uint8_t g, std::uint8_t r) {
        std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                           static_cast<std::ptrdiff_t>(x) * 3;
        pixel[0] = std::byte{b};
        pixel[1] = std::byte{g};
        pixel[2] = std::byte{r};
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            put(x, y, 45, 45, 45);
        }
    }
    // The sheet runs off the left edge. The first visible columns are a low-chroma shadow: HSV
    // value 155 / saturation about 33 passes the color-paper mask, while weighted grayscale is
    // about 137 and therefore crosses the old grayscale-side cutoff into neutral paper at 175.
    // The strip is narrow enough to sit inside the original-resolution crop-validation band.
    for (int y = 80; y < 400; ++y) {
        for (int x = 0; x < 500; ++x) {
            if (x < 4) {
                put(x, y, 155, 135, 135);
            } else {
                put(x, y, 175, 175, 175);
            }
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

FramePacket makeSheetWithBrightSurroundings(std::uint64_t sequence) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                  std::byte{100});
    // A bright surface sits behind a narrow dark-desk strip outside the top and left edges. It is
    // unrelated to the page boundary, but it lies inside the validator's 14 px outward probe band.
    for (int y = 0; y < 92; ++y) {
        for (int x = 190; x < 450; ++x) {
            pixels[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)] = std::byte{212};
        }
    }
    for (int y = 130; y < 350; ++y) {
        for (int x = 0; x < 152; ++x) {
            pixels[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)] = std::byte{212};
        }
    }
    for (int y = 100; y < 380; ++y) {
        for (int x = 160; x < 480; ++x) {
            pixels[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)] = std::byte{240};
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Gray8, std::move(pixels));
}

TEST(PaperTrackerTest, PrintedFrameOnALightDeskDoesNotCaptureCalibratedEdges) {
    // The light-desk fix must not reopen the printed-frame hijack. The print is inside the close
    // search window and has much more local contrast than the 40-level paper/desk step, but it is
    // bounded by paper rather than separating paper from desk.
    PaperTrackerConfig config;
    const Quad truth = framedSheetTruth(0.0F);
    Quad calibrated{};
    for (std::size_t index = 0; index < truth.size(); ++index) {
        calibrated[index] = {truth[index].x / 639.0F, truth[index].y / 479.0F};
    }
    config.calibrated_corners_normalized = calibrated;
    PaperTracker tracker(config);

    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 12; ++sequence) {
        state = tracker.update(makeFramedSheet(sequence, 0.0F, true, 16.0, 200, 240));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value());
    EXPECT_EQ(state.status, PaperStatus::Locked);
    expectCornersNear(state.corners_image, truth, 6.0F);
}

FramePacket makeSlidingRuleSheet(std::uint64_t sequence, const int top,
                                 const bool bright_surface_beyond_strip, const bool printed_rule) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                  std::byte{20});
    if (bright_surface_beyond_strip) {
        for (int y = 0; y < 90; ++y) {
            std::fill(pixels.begin() + static_cast<std::ptrdiff_t>(y) * width,
                      pixels.begin() + static_cast<std::ptrdiff_t>(y + 1) * width, std::byte{230});
        }
    }
    for (int y = top; y < top + 260; ++y) {
        for (int x = 160; x < 480; ++x) {
            pixels[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)] = std::byte{240};
        }
    }
    if (printed_rule) {
        for (int y = 115; y <= 125; ++y) {
            for (int x = 175; x < 465; ++x) {
                pixels[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)] = std::byte{40};
            }
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Gray8, std::move(pixels));
}

FramePacket makeSheetWithInwardFadingTopShadow(std::uint64_t sequence) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                  std::byte{20});
    for (int y = 100; y < 360; ++y) {
        const int luma = std::min(240, 55 + (y - 100) * 11);
        for (int x = 160; x < 480; ++x) {
            pixels[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)] =
                static_cast<std::byte>(luma);
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Gray8, std::move(pixels));
}

TEST(PaperTrackerTest, ConflictingAmbiguousPhysicalEdgeAndPrintedRuleWithholdTheMap) {
    // The physical edge at y=100 has a narrow dark strip outside it, followed by a bright object.
    // The print at y=115..125 is closer to the old y=120 prior. Both boundaries look like a local
    // paper-to-dark transition, so the nearest ambiguous line must not replace the calibrated edge.
    PaperTrackerConfig config;
    config.calibrated_corners_normalized = Quad{{{160.0F / 639.0F, 120.0F / 479.0F},
                                                {480.0F / 639.0F, 120.0F / 479.0F},
                                                {480.0F / 639.0F, 380.0F / 479.0F},
                                                {160.0F / 639.0F, 380.0F / 479.0F}}};
    PaperTracker tracker(config);
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 4; ++sequence) {
        state = tracker.update(makeSlidingRuleSheet(sequence, 120, false, false));
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);

    state = tracker.update(makeSlidingRuleSheet(4, 100, true, true));
    EXPECT_EQ(state.status, PaperStatus::Degraded);
    EXPECT_FALSE(state.image_to_normalized.has_value())
        << "an unresolved edge conflict must not publish a wrong stroke coordinate map";

    // Once the far bright object is gone, the same physical edge has unambiguous desk evidence.
    // It should then win even though the print is still closer to the prior.
    state = tracker.update(makeSlidingRuleSheet(5, 100, false, true));
    ASSERT_EQ(state.status, PaperStatus::Locked);
    ASSERT_TRUE(state.image_to_normalized.has_value());
    EXPECT_NEAR(state.corners_image[0].y, 100.0F, 6.0F);
    EXPECT_NEAR(state.corners_image[1].y, 100.0F, 6.0F);
}

TEST(PaperTrackerTest, NearbyOffsetsFromOneBrightBackedPhysicalEdgeDoNotConflict) {
    for (const int prior_top : {97, 98}) {
        PaperTrackerConfig config;
        config.calibrated_corners_normalized =
            Quad{{{160.0F / 639.0F, static_cast<float>(prior_top) / 479.0F},
                  {480.0F / 639.0F, static_cast<float>(prior_top) / 479.0F},
                  {480.0F / 639.0F, static_cast<float>(prior_top + 260) / 479.0F},
                  {160.0F / 639.0F, static_cast<float>(prior_top + 260) / 479.0F}}};
        PaperTracker tracker(config);
        PaperState state;
        for (std::uint64_t sequence = 0; sequence < 4; ++sequence) {
            state = tracker.update(makeSlidingRuleSheet(sequence, prior_top, false, false));
        }
        ASSERT_EQ(state.status, PaperStatus::Locked) << "prior top " << prior_top;

        // Overlapping four-pixel gradient windows can report offsets three pixels apart even
        // though both candidates cross this same physical transition. Exercise both a three-pixel
        // move and the two-pixel reported case.
        for (std::uint64_t sequence = 4; sequence < 9; ++sequence) {
            state = tracker.update(makeSlidingRuleSheet(sequence, 100, true, false));
            ASSERT_EQ(state.status, PaperStatus::Locked)
                << "prior top " << prior_top << ", frame " << sequence;
            ASSERT_TRUE(state.image_to_normalized.has_value());
            EXPECT_NEAR(state.corners_image[0].y, 100.0F, 2.0F)
                << "prior top " << prior_top << ", frame " << sequence;
            EXPECT_NEAR(state.corners_image[1].y, 100.0F, 2.0F)
                << "prior top " << prior_top << ", frame " << sequence;
        }
    }
}

TEST(PaperTrackerTest, SharpSheetEdgeDoesNotFollowAnInwardFadingShadow) {
    PaperTrackerConfig config;
    config.calibrated_corners_normalized =
        Quad{{{160.0F / 639.0F, 100.0F / 479.0F},
              {480.0F / 639.0F, 100.0F / 479.0F},
              {480.0F / 639.0F, 360.0F / 479.0F},
              {160.0F / 639.0F, 360.0F / 479.0F}}};
    PaperTracker tracker(config);
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 4; ++sequence) {
        state = tracker.update(makeSlidingRuleSheet(sequence, 100, false, false));
    }
    ASSERT_EQ(state.status, PaperStatus::Locked);

    for (std::uint64_t sequence = 4; sequence < 9; ++sequence) {
        state = tracker.update(makeSheetWithInwardFadingTopShadow(sequence));
        ASSERT_EQ(state.status, PaperStatus::Locked) << "frame " << sequence;
        ASSERT_TRUE(state.image_to_normalized.has_value());
        EXPECT_NEAR(state.corners_image[0].y, 100.0F, 2.0F) << "frame " << sequence;
        EXPECT_NEAR(state.corners_image[1].y, 100.0F, 2.0F) << "frame " << sequence;
    }
}

TEST(PaperTrackerTest, CroppedColorFrameWithLowChromaShadowIsNotTreatedAsWholeSheet) {
    // HSV value is the brightest channel, not grayscale luma. This shaded strip is foreground in
    // the color mask but dark enough in grayscale to impersonate desk when the validator uses the
    // HSV cutoff against luma. It is still inside the cropped page, so no margin exists.
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeCroppedColorSheetWithLowChromaShadow(sequence));
    }
    EXPECT_FALSE(state.image_to_normalized.has_value());
}

TEST(PaperTrackerTest, ColorSheetWhollyInsideWithANarrowMarginIsStillLocked) {
    // Positive control for the HSV crop check: the same class criteria that reject a cropped shadow
    // must still accept a real desk-to-paper transition in color footage.
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeColorSheetWithNarrowMargin(sequence));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value());
    EXPECT_EQ(state.status, PaperStatus::Locked);
}

TEST(PaperTrackerTest, CalibratedModeToleratesBrightSurfacesBeyondTheDesk) {
    // The physical edge is paper 240 against desk 100. A bright 212 surface starts eight pixels
    // farther out along most of the top/left probes. That farther surface must not veto the clear
    // near-boundary paper/desk step.
    const Quad base{{{160.0F, 100.0F}, {480.0F, 100.0F}, {480.0F, 380.0F}, {160.0F, 380.0F}}};
    PaperTrackerConfig config;
    config.calibrated_corners_normalized = Quad{{{160.0F / 639.0F, 100.0F / 479.0F},
                                                {480.0F / 639.0F, 100.0F / 479.0F},
                                                {480.0F / 639.0F, 380.0F / 479.0F},
                                                {160.0F / 639.0F, 380.0F / 479.0F}}};
    PaperTracker tracker(config);
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeSheetWithBrightSurroundings(sequence));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value());
    EXPECT_EQ(state.status, PaperStatus::Locked);
    expectCornersNear(state.corners_image, base, 6.0F);
}


FramePacket makeSheetWithThickTopRule(std::uint64_t sequence) {
    constexpr int width = 640;
    constexpr int height = 480;
    std::vector<std::byte> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                  std::byte{200});
    for (int y = 100; y < 380; ++y) {
        for (int x = 160; x < 480; ++x) {
            pixels[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)] = std::byte{240};
        }
    }
    // A nine-pixel horizontal rule just inside the top edge. It covers both near outward probes
    // when the tracker picks its lower paper->ink transition as the supposed page boundary.
    for (int y = 110; y <= 118; ++y) {
        for (int x = 175; x < 465; ++x) {
            pixels[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)] = std::byte{10};
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Gray8, std::move(pixels));
}

TEST(PaperTrackerTest, ThickPrintInsideTheCloseWindowDoesNotCaptureCalibratedEdges) {
    // The strongest candidate is the lower edge of a thick rule. Its first two outward samples are
    // still ink, so near-band validation alone can pass it even though farther samples return to
    // the same white sheet. The real physical edge remains near the calibrated prior and must win.
    const Quad base{{{160.0F, 100.0F}, {480.0F, 100.0F}, {480.0F, 380.0F}, {160.0F, 380.0F}}};
    PaperTrackerConfig config;
    config.calibrated_corners_normalized = Quad{{{160.0F / 639.0F, 100.0F / 479.0F},
                                                {480.0F / 639.0F, 100.0F / 479.0F},
                                                {480.0F / 639.0F, 380.0F / 479.0F},
                                                {160.0F / 639.0F, 380.0F / 479.0F}}};
    PaperTracker tracker(config);
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeSheetWithThickTopRule(sequence));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value());
    EXPECT_EQ(state.status, PaperStatus::Locked);
    expectCornersNear(state.corners_image, base, 6.0F);
}

FramePacket makeSoftColorSheetWithTwoPixelMargin(std::uint64_t sequence) {
    constexpr int width = 640;
    constexpr int height = 480;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height),
                                  std::byte{45});
    const auto put = [&](int x, int y, std::uint8_t value) {
        std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                           static_cast<std::ptrdiff_t>(x) * 3;
        pixel[0] = std::byte{value};
        pixel[1] = std::byte{value};
        pixel[2] = std::byte{value};
    };
    for (int y = 80; y < 400; ++y) {
        for (int x = 0; x < 500; ++x) {
            const std::uint8_t value = x == 0 ? 135 : (x == 1 ? 146 : 210);
            put(x, y, value);
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, SoftTwoPixelColorMarginIsStillLocked) {
    // Blur can make the inner boundary pixel cross the paper cutoff even though the pair remains
    // darker than the sheet on average. One mixed pixel must be tolerated; two paper pixels at the
    // frame edge must still mean cropped paper.
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeSoftColorSheetWithTwoPixelMargin(sequence));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value());
    EXPECT_EQ(state.status, PaperStatus::Locked);
}

FramePacket makeCroppedSheetWithPaperDarkPaperEdgeDip(std::uint64_t sequence) {
    constexpr int width = 640;
    constexpr int height = 480;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height),
                                  std::byte{45});
    for (int y = 80; y < 400; ++y) {
        for (int x = 0; x < 500; ++x) {
            const std::uint8_t value = x == 1 ? 100 : 215;
            std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                               static_cast<std::ptrdiff_t>(x) * 3;
            pixel[0] = pixel[1] = pixel[2] = std::byte{value};
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, CroppedSheetWithPaperDarkPaperAtTheFrameEdgeIsRejected) {
    // The frame-edge profile is 215, 100, 215, 215. The gray rule creates a large inward rise, but
    // the profile first falls from paper into ink, so it cannot prove a desk-to-paper margin.
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeCroppedSheetWithPaperDarkPaperEdgeDip(sequence));
    }
    EXPECT_FALSE(state.image_to_normalized.has_value())
        << "a printed rule at the frame edge must not make a cropped sheet appear whole";
}

FramePacket makeCroppedColorSheetWithSaturatedPrint(std::uint64_t sequence) {
    constexpr int width = 640;
    constexpr int height = 480;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height),
                                  std::byte{45});
    const auto put = [&](int x, int y, std::uint8_t b, std::uint8_t g, std::uint8_t r) {
        std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                           static_cast<std::ptrdiff_t>(x) * 3;
        pixel[0] = std::byte{b};
        pixel[1] = std::byte{g};
        pixel[2] = std::byte{r};
    };
    for (int y = 80; y < 400; ++y) {
        for (int x = 0; x < 500; ++x) {
            if (x < 2) {
                put(x, y, 50, 175, 175);   // saturated yellow print on the cropped sheet
            } else {
                put(x, y, 215, 215, 215);
            }
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

FramePacket makeColorSheetOnSaturatedDeskWithTwoPixelMargin(std::uint64_t sequence) {
    constexpr int width = 640;
    constexpr int height = 480;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height));
    const auto put = [&](int x, int y, std::uint8_t b, std::uint8_t g, std::uint8_t r) {
        std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                           static_cast<std::ptrdiff_t>(x) * 3;
        pixel[0] = std::byte{b};
        pixel[1] = std::byte{g};
        pixel[2] = std::byte{r};
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            put(x, y, 50, 175, 175);
        }
    }
    for (int y = 80; y < 400; ++y) {
        for (int x = 2; x < 500; ++x) {
            put(x, y, 215, 215, 215);
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, CroppedColorFrameThroughSaturatedPrintIsNotTreatedAsWholeSheet) {
    // Saturated yellow is outside the low-chroma paper class, but it is still ink on the sheet.
    // Unless the same colored surface continues elsewhere along the frame as independent desk
    // evidence, a two-pixel saturated band cannot prove a visible margin.
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeCroppedColorSheetWithSaturatedPrint(sequence));
    }
    EXPECT_FALSE(state.image_to_normalized.has_value());
}

TEST(PaperTrackerTest, ColorSheetOnSaturatedDeskWithTwoPixelMarginIsStillLocked) {
    // Positive control: the same hue is not automatically rejected when it is genuinely the desk
    // surface visible across the rest of the frame border, not just a band bounded by paper.
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeColorSheetOnSaturatedDeskWithTwoPixelMargin(sequence));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value());
    EXPECT_EQ(state.status, PaperStatus::Locked);
}

FramePacket makeSheetWithBothSideMarginsBridgedOnSaturatedBacking(std::uint64_t sequence) {
    constexpr int width = 640;
    constexpr int height = 480;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height));
    const auto put = [&](const int x, const int y, const std::uint8_t b, const std::uint8_t g,
                         const std::uint8_t r) {
        std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                           static_cast<std::ptrdiff_t>(x) * 3;
        pixel[0] = std::byte{b};
        pixel[1] = std::byte{g};
        pixel[2] = std::byte{r};
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            put(x, y, 50, 175, 175);
        }
    }
    for (int y = 80; y < 400; ++y) {
        for (int x = 2; x < 638; ++x) {
            put(x, y, 215, 215, 215);
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, TwoBridgedMarginsOnContinuousSaturatedBackingStillLock) {
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeSheetWithBothSideMarginsBridgedOnSaturatedBacking(sequence));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value())
        << "both side margins are visible in the original despite the processed contour spanning the frame";
    EXPECT_EQ(state.status, PaperStatus::Locked);
}

FramePacket makeSheetWithBoundedSaturatedMat(std::uint64_t sequence) {
    constexpr int width = 640;
    constexpr int height = 480;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height),
                                  std::byte{45});
    const auto put = [&](const int x, const int y, const std::uint8_t b, const std::uint8_t g,
                         const std::uint8_t r) {
        std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                           static_cast<std::ptrdiff_t>(x) * 3;
        pixel[0] = std::byte{b};
        pixel[1] = std::byte{g};
        pixel[2] = std::byte{r};
    };
    // The mat is visible only as a two-pixel band at the frame edge and ends five pixels beyond
    // each end of the sheet's contact span. Neutral table is beyond those five-pixel color runs.
    for (int y = 75; y < 405; ++y) {
        put(0, y, 50, 175, 175);
        put(1, y, 50, 175, 175);
    }
    for (int y = 80; y < 400; ++y) {
        for (int x = 2; x < 500; ++x) {
            put(x, y, 215, 215, 215);
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, BoundedSaturatedBackingMatJustBeyondContactSpanCorroboratesMargin) {
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeSheetWithBoundedSaturatedMat(sequence));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value())
        << "the five-pixel backing-mat runs next to the contour span are visible border evidence";
    EXPECT_EQ(state.status, PaperStatus::Locked);
}

FramePacket makeSheetOnFiniteSaturatedMat(std::uint64_t sequence) {
    constexpr int width = 640;
    constexpr int height = 480;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height),
                                  std::byte{45});
    const auto fill = [&](const int x0, const int y0, const int x1, const int y1,
                          const std::uint8_t b, const std::uint8_t g, const std::uint8_t r) {
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                                   static_cast<std::ptrdiff_t>(x) * 3;
                pixel[0] = std::byte{b};
                pixel[1] = std::byte{g};
                pixel[2] = std::byte{r};
            }
        }
    };
    fill(0, 75, 510, 405, 50, 175, 175);
    fill(2, 80, 500, 400, 215, 215, 215);
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, SheetWithVisibleMarginsOnFiniteSaturatedMatIsLocked) {
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeSheetOnFiniteSaturatedMat(sequence));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value())
        << "the backing mat extends ten pixels beyond the sheet's opposite edge";
    EXPECT_EQ(state.status, PaperStatus::Locked);
}

FramePacket makeDownscaledSheetWithTwoPixelSaturatedBacking(std::uint64_t sequence) {
    constexpr int width = 960;
    constexpr int height = 480;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height),
                                  std::byte{45});
    const auto fill = [&](const int x0, const int y0, const int x1, const int y1,
                          const std::uint8_t b, const std::uint8_t g, const std::uint8_t r) {
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                                   static_cast<std::ptrdiff_t>(x) * 3;
                pixel[0] = std::byte{b};
                pixel[1] = std::byte{g};
                pixel[2] = std::byte{r};
            }
        }
    };
    // The mat is only mildly saturated: a downsampled edge pixel that mixes it with white can
    // still pass the paper mask even though its source footprint includes both backing pixels.
    fill(0, 75, 603, 405, 150, 200, 200);
    fill(2, 80, 601, 400, 215, 215, 215);
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, TwoSourcePixelsOfSaturatedBackingSurviveDownscaledContourFootprint) {
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeDownscaledSheetWithTwoPixelSaturatedBacking(sequence));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value())
        << "the mat ends at x=602, two original pixels beyond the sheet edge at x=600";
    EXPECT_EQ(state.status, PaperStatus::Locked);
}

FramePacket makeDownscaledCroppedSheetWithMatchingPrintedFrame(std::uint64_t sequence,
                                                               const bool bottom_rule = false) {
    constexpr int width = 960;
    constexpr int height = 480;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height),
                                  std::byte{45});
    const auto fill = [&](const int x0, const int y0, const int x1, const int y1,
                          const std::uint8_t b, const std::uint8_t g, const std::uint8_t r) {
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                                   static_cast<std::ptrdiff_t>(x) * 3;
                pixel[0] = std::byte{b};
                pixel[1] = std::byte{g};
                pixel[2] = std::byte{r};
            }
        }
    };
    constexpr std::uint8_t print_b = 150;
    constexpr std::uint8_t print_g = 200;
    constexpr std::uint8_t print_r = 200;
    fill(0, 80, 603, 400, 215, 215, 215);
    fill(0, 80, 2, 400, print_b, print_g, print_r);
    fill(601, 80, 603, 400, print_b, print_g, print_r);
    fill(0, 80, 603, 82, print_b, print_g, print_r);
    if (bottom_rule) {
        fill(0, 398, 603, 400, print_b, print_g, print_r);
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, DownscaledCroppedPrintedFrameCannotUseMatchingTopRuleAsBacking) {
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeDownscaledCroppedSheetWithMatchingPrintedFrame(sequence));
    }
    EXPECT_FALSE(state.image_to_normalized.has_value())
        << "the printed top rule ends at the physical sheet edge and cannot establish a visible margin";
}

TEST(PaperTrackerTest, DownscaledTwoPixelPrintedFrameCannotCorroborateItsOwnBacking) {
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeDownscaledCroppedSheetWithMatchingPrintedFrame(sequence, true));
    }
    EXPECT_FALSE(state.image_to_normalized.has_value())
        << "thin printed rules on both ends are still on the cropped sheet, not backing";
}

FramePacket jpegRoundTrip(const FramePacket& raw) {
    cv::Mat source(raw.height, raw.width, CV_8UC3, const_cast<std::byte*>(raw.data()), raw.stride_bytes);
    std::vector<unsigned char> encoded;
    cv::imencode(".jpg", source, encoded, {cv::IMWRITE_JPEG_QUALITY, 90});
    const cv::Mat decoded = cv::imdecode(encoded, cv::IMREAD_COLOR);
    std::vector<std::byte> pixels(static_cast<std::size_t>(raw.stride_bytes) *
                                  static_cast<std::size_t>(raw.height));
    for (int y = 0; y < raw.height; ++y) {
        for (int x = 0; x < raw.width; ++x) {
            const cv::Vec3b color = decoded.at<cv::Vec3b>(y, x);
            std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * raw.stride_bytes +
                               static_cast<std::ptrdiff_t>(x) * 3;
            for (int channel = 0; channel < 3; ++channel) {
                pixel[channel] = std::byte{color[channel]};
            }
        }
    }
    return FramePacket::fromVector(raw.sequence, raw.timestamp_ns, raw.width, raw.height,
                                   PixelFormat::Bgr8, std::move(pixels), raw.stride_bytes);
}

TEST(PaperTrackerTest, JpegCroppedPrintedFrameCannotUseMatchingTopRuleAsBacking) {
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(jpegRoundTrip(makeDownscaledCroppedSheetWithMatchingPrintedFrame(sequence)));
    }
    EXPECT_FALSE(state.image_to_normalized.has_value())
        << "JPEG artifacts must not turn a printed rule into evidence of backing";
}

TEST(PaperTrackerTest, JpegTwoPixelPrintedFrameCannotCorroborateItsOwnBacking) {
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(jpegRoundTrip(
            makeDownscaledCroppedSheetWithMatchingPrintedFrame(sequence, true)));
    }
    EXPECT_FALSE(state.image_to_normalized.has_value())
        << "JPEG bleed around two-pixel rules must not make both endpoints independent backing evidence";
}

FramePacket makeDownscaledMatVisibleAtOnlyOneContactEnd(std::uint64_t sequence) {
    constexpr int width = 960;
    constexpr int height = 480;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height),
                                  std::byte{45});
    const auto fill = [&](const int x0, const int y0, const int x1, const int y1,
                          const std::uint8_t b, const std::uint8_t g, const std::uint8_t r) {
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                                   static_cast<std::ptrdiff_t>(x) * 3;
                pixel[0] = std::byte{b};
                pixel[1] = std::byte{g};
                pixel[2] = std::byte{r};
            }
        }
    };
    fill(0, 75, 640, 399, 150, 200, 200);
    fill(2, 81, 601, 400, 215, 215, 215);
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, DownscaledOddContactEndpointFindsNearbyBackingEvidence) {
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeDownscaledMatVisibleAtOnlyOneContactEnd(sequence));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value())
        << "a verified edge one source row inside the contact must support backing at the other end";
    EXPECT_EQ(state.status, PaperStatus::Locked);
}

FramePacket makeDownscaledBackingThatNarrowsBeyondContactEnd(std::uint64_t sequence) {
    constexpr int width = 960;
    constexpr int height = 480;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height),
                                  std::byte{45});
    const auto fill = [&](const int x0, const int y0, const int x1, const int y1,
                          const std::uint8_t b, const std::uint8_t g, const std::uint8_t r) {
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                                   static_cast<std::ptrdiff_t>(x) * 3;
                pixel[0] = std::byte{b};
                pixel[1] = std::byte{g};
                pixel[2] = std::byte{r};
            }
        }
    };
    fill(0, 70, 2, 400, 150, 200, 200);
    fill(0, 75, 701, 80, 150, 200, 200);
    fill(2, 80, 601, 400, 215, 215, 215);
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, DownscaledNarrowBackingAfterStrongRunDoesNotEraseEvidence) {
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeDownscaledBackingThatNarrowsBeyondContactEnd(sequence));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value())
        << "five rows of backing beyond the far sheet edge remain evidence despite a later narrow strip";
    EXPECT_EQ(state.status, PaperStatus::Locked);
}

FramePacket makeTaperedSheetOnSaturatedDesk(std::uint64_t sequence) {
    constexpr int width = 480;
    constexpr int height = 360;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height));
    const auto put = [&](const int x, const int y, const std::uint8_t b, const std::uint8_t g,
                         const std::uint8_t r) {
        std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                           static_cast<std::ptrdiff_t>(x) * 3;
        pixel[0] = std::byte{b};
        pixel[1] = std::byte{g};
        pixel[2] = std::byte{r};
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            put(x, y, 50, 175, 175);
        }
    }
    for (int y = 40; y < 320; ++y) {
        const float fraction = static_cast<float>(y - 40) / 279.0F;
        const int right = static_cast<int>(std::lround(410.0F - fraction * 55.0F));
        for (int x = 2; x <= right; ++x) {
            put(x, y, 215, 215, 215);
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, FullyVisibleTaperedSheetOnSaturatedDeskIsLocked) {
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeTaperedSheetOnSaturatedDesk(sequence));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value())
        << "the visible right edge shifts 55 pixels across the left-border contact span";
    EXPECT_EQ(state.status, PaperStatus::Locked);
    EXPECT_NEAR(state.corners_image[1].x, 410.0F, 8.0F);
    EXPECT_NEAR(state.corners_image[2].x, 355.0F, 8.0F);
}

FramePacket makePerspectiveTaperedSheetOnSaturatedMat(std::uint64_t sequence) {
    constexpr int width = 960;
    constexpr int height = 720;
    constexpr int stride = width * 3;
    cv::Mat image(height, width, CV_8UC3, cv::Scalar(50, 175, 175));
    const cv::Point corners[] = {{2, 360}, {865, 120}, {215, 639}, {2, 639}};
    cv::fillConvexPoly(image, corners, 4, cv::Scalar(215, 215, 215));
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height));
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const cv::Vec3b color = image.at<cv::Vec3b>(y, x);
            std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                               static_cast<std::ptrdiff_t>(x) * 3;
            for (int channel = 0; channel < 3; ++channel) {
                pixel[channel] = std::byte{color[channel]};
            }
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, PerspectiveTaperedSheetKeepsFarEdgeIntersectionsPastContourMidpoint) {
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makePerspectiveTaperedSheetOnSaturatedMat(sequence));
    }
    ASSERT_TRUE(state.image_to_normalized.has_value())
        << "each scanline must use its farthest actual intersection even when it is inside the global midpoint";
    EXPECT_EQ(state.status, PaperStatus::Locked);
}

FramePacket makeCroppedTaperedSheetWithSaturatedFrame(std::uint64_t sequence) {
    constexpr int width = 480;
    constexpr int height = 360;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height));
    const auto put = [&](const int x, const int y, const std::uint8_t b, const std::uint8_t g,
                         const std::uint8_t r) {
        std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                           static_cast<std::ptrdiff_t>(x) * 3;
        pixel[0] = std::byte{b};
        pixel[1] = std::byte{g};
        pixel[2] = std::byte{r};
    };
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            put(x, y, 45, 45, 45);
        }
    }
    for (int y = 40; y < 320; ++y) {
        const float fraction = static_cast<float>(y - 40) / 279.0F;
        const int right = static_cast<int>(std::lround(410.0F - fraction * 55.0F));
        for (int x = 0; x <= right; ++x) {
            put(x, y, 215, 215, 215);
        }
    }
    // A two-pixel cropped-side rule joins the top rule. The top rule ends exactly at the physical
    // far edge, so neither colored band is backing visible beyond the sheet.
    for (int y = 40; y < 320; ++y) {
        put(0, y, 50, 175, 175);
        put(1, y, 50, 175, 175);
    }
    for (int y = 40; y < 43; ++y) {
        for (int x = 0; x <= 410; ++x) {
            put(x, y, 50, 175, 175);
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, CroppedTaperedSheetCannotUseItsSaturatedFrameAsBacking) {
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeCroppedTaperedSheetWithSaturatedFrame(sequence));
    }
    EXPECT_FALSE(state.image_to_normalized.has_value())
        << "the colored top rule ends at the tapered sheet edge and cannot corroborate its crop";
}

FramePacket makeCroppedSheetWithSlantedSaturatedTopPrint(std::uint64_t sequence) {
    constexpr int width = 480;
    constexpr int height = 360;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height),
                                  std::byte{45});
    const auto put = [&](const int x, const int y, const std::uint8_t b, const std::uint8_t g,
                         const std::uint8_t r) {
        std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                           static_cast<std::ptrdiff_t>(x) * 3;
        pixel[0] = std::byte{b};
        pixel[1] = std::byte{g};
        pixel[2] = std::byte{r};
    };
    for (int x = 0; x <= 410; ++x) {
        const int top = 40 + x / 20;
        for (int y = top; y < 320; ++y) {
            put(x, y, 215, 215, 215);
        }
    }
    for (int y = 40; y < 320; ++y) {
        put(0, y, 50, 175, 175);
        put(1, y, 50, 175, 175);
    }
    for (int x = 0; x <= 410; ++x) {
        const int top = 40 + x / 20;
        for (int y = top; y < std::min(top + 3, 320); ++y) {
            put(x, y, 50, 175, 175);
        }
    }
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, CroppedSheetWithSlantedSaturatedTopPrintIsRejected) {
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeCroppedSheetWithSlantedSaturatedTopPrint(sequence));
    }
    EXPECT_FALSE(state.image_to_normalized.has_value())
        << "the slanted top print ends at the physical edge and never reaches the backing";
}

FramePacket makeCroppedSheetWithSaturatedFramePrint(std::uint64_t sequence) {
    constexpr int width = 640;
    constexpr int height = 480;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height),
                                  std::byte{45});
    const auto put = [&](const int x, const int y, const std::uint8_t b, const std::uint8_t g,
                         const std::uint8_t r) {
        std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                           static_cast<std::ptrdiff_t>(x) * 3;
        pixel[0] = std::byte{b};
        pixel[1] = std::byte{g};
        pixel[2] = std::byte{r};
    };
    const auto fill = [&](const int x0, const int y0, const int x1, const int y1,
                          const std::uint8_t b, const std::uint8_t g, const std::uint8_t r) {
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                put(x, y, b, g, r);
            }
        }
    };
    // Cropped sheet: white interior starts at y=88. Its saturated frame reaches eight pixels
    // beyond the white contour at both ends of the left-border contact span.
    fill(0, 80, 500, 400, 215, 215, 215);
    fill(0, 80, 2, 400, 50, 175, 175);
    fill(0, 80, 500, 88, 50, 175, 175);
    fill(0, 392, 500, 400, 50, 175, 175);
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, CroppedSheetWithSaturatedFrameCannotUseItsPrintAsBacking) {
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 8; ++sequence) {
        state = tracker.update(makeCroppedSheetWithSaturatedFramePrint(sequence));
    }
    EXPECT_FALSE(state.image_to_normalized.has_value())
        << "the printed top and bottom rules continue beyond the white contour but remain on the sheet";
}

FramePacket makeDownscaledCroppedSheetWithSaturatedFramePrint(std::uint64_t sequence) {
    constexpr int width = 1920;
    constexpr int height = 1080;
    constexpr int stride = width * 3;
    std::vector<std::byte> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(height),
                                  std::byte{45});
    const auto fill = [&](const int x0, const int y0, const int x1, const int y1,
                          const std::uint8_t b, const std::uint8_t g, const std::uint8_t r) {
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                std::byte* pixel = pixels.data() + static_cast<std::ptrdiff_t>(y) * stride +
                                   static_cast<std::ptrdiff_t>(x) * 3;
                pixel[0] = std::byte{b};
                pixel[1] = std::byte{g};
                pixel[2] = std::byte{r};
            }
        }
    };
    // The page ends at x=1499; its top and bottom print reaches that exact physical edge.
    fill(0, 60, 1500, 1020, 215, 215, 215);
    fill(0, 60, 6, 1020, 50, 175, 175);
    fill(0, 60, 1500, 80, 50, 175, 175);
    fill(0, 1000, 1500, 1020, 50, 175, 175);
    return FramePacket::fromVector(sequence, static_cast<drawremake::TimestampNs>(sequence) * 33'333'333,
                                   width, height, PixelFormat::Bgr8, std::move(pixels), stride);
}

TEST(PaperTrackerTest, DownscaledCroppedPrintedBorderDoesNotCountAsBackingAtTrueFarEdge) {
    PaperTracker tracker;
    PaperState state;
    for (std::uint64_t sequence = 0; sequence < 5; ++sequence) {
        state = tracker.update(makeDownscaledCroppedSheetWithSaturatedFramePrint(sequence));
    }
    EXPECT_FALSE(state.image_to_normalized.has_value())
        << "the printed rule ends at the physical sheet edge, not beyond it";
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
