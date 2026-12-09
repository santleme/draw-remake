#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <sstream>

#include "core/corner_ordering.hpp"
#include "core/geometry.hpp"
#include "core/json_value.hpp"
#include "telemetry/process_stats.hpp"

namespace {

using drawremake::finiteOrNull;
using drawremake::orderQuadCorners;
using drawremake::Point2f;
using drawremake::Quad;
using drawremake::quadSignedArea;
using drawremake::writeFiniteOrNull;

const Quad kUpright{{{100.0F, 60.0F}, {500.0F, 70.0F}, {490.0F, 400.0F}, {90.0F, 390.0F}}};

Quad rotated(const Quad& quad, float degrees, float cx = 300.0F, float cy = 230.0F) {
    const float radians = degrees * 3.14159265358979323846F / 180.0F;
    const float cosine = std::cos(radians);
    const float sine = std::sin(radians);
    Quad out{};
    for (std::size_t i = 0; i < quad.size(); ++i) {
        const float x = quad[i].x - cx;
        const float y = quad[i].y - cy;
        out[i] = {cx + x * cosine - y * sine, cy + x * sine + y * cosine};
    }
    return out;
}

float distance(const Point2f& a, const Point2f& b) {
    return std::hypot(a.x - b.x, a.y - b.y);
}

TEST(CornerOrderingTest, ClockwiseWindingIsDetectedFromTheSignedArea) {
    EXPECT_GT(quadSignedArea(kUpright), 0.0);
    const Quad counter_clockwise{{{kUpright[1]}, {kUpright[0]}, {kUpright[3]}, {kUpright[2]}}};
    EXPECT_LT(quadSignedArea(counter_clockwise), 0.0);
}

TEST(CornerOrderingTest, WithoutHintAnchorsAtTheTopLeftMostCorner) {
    const Quad ordered = orderQuadCorners(kUpright, nullptr);
    for (std::size_t i = 0; i < ordered.size(); ++i) {
        EXPECT_LT(distance(ordered[i], kUpright[i]), 1.0e-3F) << "corner " << i;
    }
}

TEST(CornerOrderingTest, MirroredInputIsRewoundToClockwise) {
    const Quad mirrored{{{kUpright[1]}, {kUpright[0]}, {kUpright[3]}, {kUpright[2]}}};
    EXPECT_GT(quadSignedArea(orderQuadCorners(mirrored, nullptr)), 0.0);
    EXPECT_GT(quadSignedArea(orderQuadCorners(mirrored, &kUpright)), 0.0);
}

TEST(CornerOrderingTest, HintPreservesCornerIdentityThroughRotation) {
    Quad hint = orderQuadCorners(kUpright, nullptr);
    for (int step = 1; step <= 36; ++step) {
        const Quad sheet = rotated(kUpright, static_cast<float>(step) * 5.0F);
        const Quad ordered = orderQuadCorners(sheet, &hint);
        EXPECT_GT(quadSignedArea(ordered), 0.0) << "step " << step;
        for (std::size_t i = 0; i < ordered.size(); ++i) {
            EXPECT_LT(distance(ordered[i], sheet[i]), 1.0e-2F) << "step " << step << " corner " << i;
        }
        hint = ordered;
    }
}

TEST(CornerOrderingTest, ShuffledInputRecoversTheHintedOrder) {
    const Quad shuffled{kUpright[2], kUpright[0], kUpright[3], kUpright[1]};
    const Quad ordered = orderQuadCorners(shuffled, &kUpright);
    for (std::size_t i = 0; i < ordered.size(); ++i) {
        EXPECT_LT(distance(ordered[i], kUpright[i]), 1.0e-3F) << "corner " << i;
    }
}

TEST(JsonValueTest, NonFiniteNumbersAreRejected) {
    EXPECT_FALSE(finiteOrNull(std::numeric_limits<double>::quiet_NaN()).has_value());
    EXPECT_FALSE(finiteOrNull(std::numeric_limits<double>::infinity()).has_value());
    EXPECT_FALSE(finiteOrNull(-std::numeric_limits<double>::infinity()).has_value());
    EXPECT_TRUE(finiteOrNull(0.25).has_value());
}

TEST(JsonValueTest, NonFiniteNumbersSerializeAsJsonNull) {
    std::ostringstream output;
    writeFiniteOrNull(output, std::numeric_limits<double>::quiet_NaN());
    writeFiniteOrNull(output, std::numeric_limits<double>::infinity());
    writeFiniteOrNull(output, -0.5);
    EXPECT_EQ(output.str(), "nullnull-0.5");
}

TEST(ProcessStatsTest, ReportsResidentMemoryWhereThePlatformSupportsIt) {
    const auto rss = drawremake::residentSetSizeBytes();
    if (rss.has_value()) {
        EXPECT_GT(*rss, 0U);
    }
}

TEST(ProcessStatsTest, ConvertsResidentPagesUsingTheReportedSystemPageSize) {
    EXPECT_EQ(drawremake::process_stats_detail::residentBytesFromPageCount(7, 16'384), 114'688U);
    EXPECT_FALSE(drawremake::process_stats_detail::residentBytesFromPageCount(7, 0).has_value());
    EXPECT_FALSE(drawremake::process_stats_detail::residentBytesFromPageCount(
                     std::numeric_limits<std::size_t>::max(), 2)
                     .has_value());
}

}  // namespace
