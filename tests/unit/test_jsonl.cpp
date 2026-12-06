#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <sstream>
#include <string>

#include "core/jsonl.hpp"
#include "ink/ink_engine.hpp"
#include "paper/page_diff_engine.hpp"
#include "paper/paper_tracker.hpp"
#include "tracking/pen_tracker.hpp"

namespace {

using drawremake::ContactAssessment;
using drawremake::ContactState;
using drawremake::InkEvent;
using drawremake::InkEventKind;
using drawremake::JsonlWriter;
using drawremake::PageCrop;
using drawremake::PageDiffEvent;
using drawremake::PageDiffEventKind;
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


TEST(JsonlWriterTest, WritesContactAssessmentForTheSystem2Consumer) {
    ContactAssessment assessment;
    assessment.state = ContactState::Touch;
    assessment.sequence = 11;
    assessment.timestamp_ns = 183'333'333;
    assessment.touch_probability = 0.8125F;
    assessment.confidence = 0.9F;
    assessment.touch_committed = true;

    std::ostringstream output;
    JsonlWriter writer(output);
    writer.writeContactAssessment(assessment);

    EXPECT_EQ(output.str(),
              "{\"type\":\"contact\",\"sequence\":11,\"timestamp_ns\":183333333,\"state\":\"touch\","
              "\"touch_probability\":0.812500,\"confidence\":0.900000,\"touch_committed\":true}\n");
}

TEST(JsonlWriterTest, WritesInkStrokeLifecycleAndPointCoordinates) {
    std::ostringstream output;
    JsonlWriter writer(output);

    InkEvent started;
    started.kind = InkEventKind::StrokeStarted;
    started.stroke_id = 4;
    started.sequence = 2;
    started.timestamp_ns = 33'000'000;
    writer.writeInkEvent(started);

    InkEvent point;
    point.kind = InkEventKind::PointCommitted;
    point.stroke_id = 4;
    point.sequence = 3;
    point.timestamp_ns = 50'000'000;
    point.point.position_normalized = {0.25F, 0.75F};
    point.point.confidence = 0.625F;
    writer.writeInkEvent(point);

    InkEvent ended;
    ended.kind = InkEventKind::StrokeEnded;
    ended.stroke_id = 4;
    ended.sequence = 9;
    ended.timestamp_ns = 150'000'000;
    writer.writeInkEvent(ended);

    const auto lines = output.str();
    EXPECT_NE(lines.find("\"event\":\"stroke_started\",\"sequence\":2,\"timestamp_ns\":33000000,\"stroke_id\":4}"),
              std::string::npos);
    EXPECT_NE(lines.find("\"event\":\"point_committed\",\"sequence\":3,\"timestamp_ns\":50000000,"
                         "\"stroke_id\":4,\"position_normalized\":[0.250000,0.750000],\"confidence\":0.625000}"),
              std::string::npos);
    EXPECT_NE(lines.find("\"event\":\"stroke_ended\",\"sequence\":9,\"timestamp_ns\":150000000,\"stroke_id\":4}"),
              std::string::npos);
}

TEST(JsonlWriterTest, WritesPageDiffEventAddressWithOptionalCropPaths) {
    PageDiffEvent event;
    event.event_id = 3;
    event.sequence = 42;
    event.timestamp_ns = 700'000'000;
    event.kind = PageDiffEventKind::NewInk;
    event.bbox_normalized = {0.1F, 0.2F, 0.5F, 0.6F};
    event.changed_area_fraction = 0.0125F;
    event.confidence = 0.9375F;

    std::ostringstream output;
    JsonlWriter writer(output);
    writer.writePageDiffEvent(event);

    EXPECT_EQ(output.str(),
              "{\"type\":\"page_diff\",\"event\":\"new_ink\",\"event_id\":3,\"sequence\":42,"
              "\"timestamp_ns\":700000000,\"bbox_normalized\":[0.100000,0.200000,0.500000,0.600000],"
              "\"changed_area_fraction\":0.012500,\"confidence\":0.937500}\n");

    output.str("");
    output.clear();
    writer.writePageDiffEvent(event, "/tmp/event_3_after.png", "/tmp/event_3_before.png");
    EXPECT_NE(output.str().find("\"after_crop_path\":\"/tmp/event_3_after.png\""), std::string::npos);
    EXPECT_NE(output.str().find("\"before_crop_path\":\"/tmp/event_3_before.png\""), std::string::npos);
}

TEST(JsonlWriterTest, MapsNonFiniteNumbersToJsonNullInsteadOfEmittingNan) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    PaperState paper;
    paper.status = PaperStatus::Locked;
    paper.confidence = nan;
    paper.corners_image = {{{nan, 1.0F}, {2.0F, 3.0F}, {4.0F, 5.0F}, {6.0F, 7.0F}}};

    PenObservation pen;
    pen.status = PenTrackingState::Coasting;
    pen.tip_image = drawremake::Point2f{inf, 10.0F};
    pen.confidence = nan;

    std::ostringstream output;
    JsonlWriter writer(output);
    writer.writePaperState(paper);
    writer.writePenObservation(pen);
    writer.writeInkEvent(InkEvent{InkEventKind::PointCommitted, 1, 1, 1, {{nan, nan}, 1, nan}});

    const std::string lines = output.str();
    EXPECT_EQ(lines.find("nan"), std::string::npos);
    EXPECT_EQ(lines.find("inf"), std::string::npos);
    EXPECT_NE(lines.find("\"confidence\":null"), std::string::npos);
    EXPECT_NE(lines.find("\"tip_image\":[null,10.000000]"), std::string::npos);
    EXPECT_NE(lines.find("\"position_normalized\":[null,null]"), std::string::npos);
}

}  // namespace
