#include <gtest/gtest.h>

#include <sstream>
#include <string>

#include "core/jsonl.hpp"
#include "paper/paper_tracker.hpp"
#include "tracking/pen_tracker.hpp"

namespace {

using drawremake::JsonlWriter;
using drawremake::PaperState;
using drawremake::PaperStatus;
using drawremake::PenObservation;
using drawremake::PenTrackingState;

TEST(JsonlWriterTest, WritesOneDeterministicPaperStateObjectPerLine) {
    PaperState state;
    state.status = PaperStatus::Locked;
    state.sequence = 7;
    state.timestamp_ns = 123'456'789;
    state.confidence = 0.875F;
    state.corners_image = {{{10.0F, 20.0F}, {110.0F, 20.0F}, {110.0F, 90.0F}, {10.0F, 90.0F}}};

    std::ostringstream output;
    JsonlWriter writer(output);
    writer.writePaperState(state);

    EXPECT_EQ(output.str(),
              "{\"type\":\"paper\",\"sequence\":7,\"timestamp_ns\":123456789,\"status\":\"locked\","
              "\"confidence\":0.875000,\"corners_image\":[[10.000000,20.000000],[110.000000,20.000000],"
              "[110.000000,90.000000],[10.000000,90.000000]]}\n");
}

TEST(JsonlWriterTest, WritesPenObservationWithNullableCoordinates) {
    PenObservation observation;
    observation.status = PenTrackingState::Tracking;
    observation.sequence = 3;
    observation.timestamp_ns = 50'000'000;
    observation.tip_image = drawremake::Point2f{123.25F, 234.5F};
    observation.tip_normalized = drawremake::Point2f{0.4F, 0.6F};
    observation.tip_visible = true;
    observation.confidence = 0.8F;
    observation.template_match_score = 0.9F;

    std::ostringstream output;
    JsonlWriter writer(output);
    writer.writePenObservation(observation);

    EXPECT_EQ(output.str(),
              "{\"type\":\"pen\",\"sequence\":3,\"timestamp_ns\":50000000,\"status\":\"tracking\","
              "\"tip_visible\":true,\"confidence\":0.800000,\"template_match_score\":0.900000,\"axis_confidence\":0.000000,"
              "\"tip_image\":[123.250000,234.500000],\"tip_normalized\":[0.400000,0.600000],\"axis_image\":null}\n");

    output.str("");
    output.clear();
    observation.tip_image.reset();
    observation.tip_normalized.reset();
    writer.writePenObservation(observation);
    EXPECT_NE(output.str().find("\"tip_image\":null"), std::string::npos);
    EXPECT_NE(output.str().find("\"tip_normalized\":null"), std::string::npos);
}

TEST(JsonlWriterTest, EscapesStringValues) {
    EXPECT_EQ(JsonlWriter::escape(R"(a"b\c
d)"), "a\\\"b\\\\c\\nd");
}

TEST(JsonlWriterTest, EscapesStrokeCommitCropPath) {
    drawremake::StrokeCommitEvent commit;
    commit.commit_id = 2;
    commit.sequence = 42;
    commit.timestamp_ns = 123'456'789;
    commit.bbox_normalized = {0.1F, 0.2F, 0.3F, 0.4F};
    commit.point_count = 7;

    std::ostringstream output;
    JsonlWriter writer(output);
    writer.writeStrokeCommit(commit, R"(commits/a"b\c.png)");

    EXPECT_NE(output.str().find(R"("crop":"commits/a\"b\\c.png")"), std::string::npos);
}

}  // namespace
