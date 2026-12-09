#include <gtest/gtest.h>

#include <limits>
#include <sstream>
#include <string>

#include "contact/contact_classifier.hpp"
#include "core/jsonl.hpp"
#include "ink/ink_engine.hpp"
#include "ink/ink_persistence_verifier.hpp"
#include "ink/stroke_commit_trigger.hpp"
#include "paper/paper_tracker.hpp"
#include "tracking/pen_tracker.hpp"

namespace {

using drawremake::ContactAssessment;
using drawremake::ContactState;
using drawremake::InkEvent;
using drawremake::InkEventKind;
using drawremake::InkPersistenceResult;
using drawremake::InkPoint;
using drawremake::JsonlWriter;
using drawremake::NormalizedRect;
using drawremake::PaperState;
using drawremake::PaperStatus;
using drawremake::PenObservation;
using drawremake::PenTrackingState;
using drawremake::Point2f;
using drawremake::StrokeCommitEvent;

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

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

TEST(JsonlWriterTest, EscapesControlCharactersAsUnicodeEscapes) {
    EXPECT_EQ(JsonlWriter::escape(std::string("\x01\x1f\b\f", 4)), "\\u0001\\u001f\\u0008\\u000c");
}

TEST(JsonlWriterTest, WritesNonFiniteFloatsAsNullInPaperState) {
    PaperState state;
    state.status = PaperStatus::Locked;
    state.sequence = 1;
    state.timestamp_ns = 2;
    state.confidence = kNaN;
    state.corners_image = {{{1.0F, 2.0F}, {kNaN, 2.0F}, {kInf, 3.0F}, {4.0F, 5.0F}}};

    std::ostringstream output;
    JsonlWriter writer(output);
    writer.writePaperState(state);

    EXPECT_EQ(output.str(),
              "{\"type\":\"paper\",\"sequence\":1,\"timestamp_ns\":2,\"status\":\"locked\",\"confidence\":null,"
              "\"corners_image\":[[1.000000,2.000000],null,null,[4.000000,5.000000]]}\n");
}

TEST(JsonlWriterTest, WritesPointWithAnyNonFiniteCoordinateAsWholeNull) {
    PenObservation observation;
    observation.status = PenTrackingState::Tracking;
    observation.sequence = 3;
    observation.timestamp_ns = 50'000'000;
    observation.tip_visible = true;
    observation.confidence = kNaN;
    observation.template_match_score = 0.9F;
    observation.tip_image = Point2f{kNaN, 234.5F};
    observation.tip_normalized = Point2f{0.4F, kInf};
    observation.axis_image = Point2f{1.0F, 2.0F};

    std::ostringstream output;
    JsonlWriter writer(output);
    writer.writePenObservation(observation);

    EXPECT_EQ(output.str(),
              "{\"type\":\"pen\",\"sequence\":3,\"timestamp_ns\":50000000,\"status\":\"tracking\","
              "\"tip_visible\":true,\"confidence\":null,\"template_match_score\":0.900000,\"axis_confidence\":0.000000,"
              "\"tip_image\":null,\"tip_normalized\":null,\"axis_image\":[1.000000,2.000000]}\n");
}

TEST(JsonlWriterTest, WritesContactAssessmentLine) {
    ContactAssessment assessment;
    assessment.state = ContactState::Touch;
    assessment.sequence = 4;
    assessment.timestamp_ns = 99;
    assessment.touch_probability = 0.75F;
    assessment.confidence = 0.5F;
    assessment.touch_committed = true;

    std::ostringstream output;
    JsonlWriter writer(output);
    writer.writeContactAssessment(assessment);

    EXPECT_EQ(output.str(),
              "{\"type\":\"contact\",\"sequence\":4,\"timestamp_ns\":99,\"state\":\"touch\","
              "\"touch_probability\":0.750000,\"confidence\":0.500000,\"touch_committed\":true}\n");

    output.str("");
    output.clear();
    assessment.state = ContactState::Uncertain;
    assessment.touch_probability = kNaN;
    assessment.confidence = kInf;
    assessment.touch_committed = false;
    writer.writeContactAssessment(assessment);

    EXPECT_EQ(output.str(),
              "{\"type\":\"contact\",\"sequence\":4,\"timestamp_ns\":99,\"state\":\"uncertain\","
              "\"touch_probability\":null,\"confidence\":null,\"touch_committed\":false}\n");
}

TEST(JsonlWriterTest, WritesEveryInkEventKind) {
    std::ostringstream output;
    JsonlWriter writer(output);

    InkEvent started;
    started.kind = InkEventKind::StrokeStarted;
    started.stroke_id = 2;
    started.sequence = 1;
    started.timestamp_ns = 10;
    writer.writeInkEvent(started);

    InkEvent point;
    point.kind = InkEventKind::PointCommitted;
    point.stroke_id = 2;
    point.sequence = 1;
    point.timestamp_ns = 10;
    point.point = InkPoint{Point2f{0.25F, 0.75F}, 10, 0.5F};
    writer.writeInkEvent(point);

    point.point = InkPoint{Point2f{kNaN, 0.75F}, 10, kInf};
    writer.writeInkEvent(point);

    InkEvent ended;
    ended.kind = InkEventKind::StrokeEnded;
    ended.stroke_id = 2;
    ended.sequence = 5;
    ended.timestamp_ns = 20;
    writer.writeInkEvent(ended);

    EXPECT_EQ(output.str(),
              "{\"type\":\"ink\",\"event\":\"stroke_started\",\"sequence\":1,\"timestamp_ns\":10,\"stroke_id\":2}\n"
              "{\"type\":\"ink\",\"event\":\"point_committed\",\"sequence\":1,\"timestamp_ns\":10,\"stroke_id\":2,"
              "\"position_normalized\":[0.250000,0.750000],\"confidence\":0.500000}\n"
              "{\"type\":\"ink\",\"event\":\"point_committed\",\"sequence\":1,\"timestamp_ns\":10,\"stroke_id\":2,"
              "\"position_normalized\":null,\"confidence\":null}\n"
              "{\"type\":\"ink\",\"event\":\"stroke_ended\",\"sequence\":5,\"timestamp_ns\":20,\"stroke_id\":2}\n");
}

TEST(JsonlWriterTest, WritesInkPersistenceLineWithNonFiniteAsNull) {
    InkPersistenceResult result;
    result.first_sequence = 1;
    result.sequence = 5;
    result.timestamp_ns = 100;
    result.bbox_normalized = NormalizedRect{0.1F, 0.2F, 0.3F, 0.4F};
    result.samples = 4;
    result.on_path_darkening = 0.5F;
    result.off_path_darkening = 0.25F;
    result.on_path_dark_fraction = 0.75F;
    result.confirmed = true;

    std::ostringstream output;
    JsonlWriter writer(output);
    writer.writeInkPersistence(result);

    EXPECT_EQ(output.str(),
              "{\"type\":\"ink_persistence\",\"first_sequence\":1,\"sequence\":5,\"timestamp_ns\":100,"
              "\"bbox_normalized\":[0.100000,0.200000,0.300000,0.400000],\"samples\":4,"
              "\"on_path_darkening\":0.500000,\"off_path_darkening\":0.250000,\"on_path_dark_fraction\":0.750000,"
              "\"confirmed\":true}\n");

    output.str("");
    output.clear();
    result.bbox_normalized.x1 = kNaN;
    result.off_path_darkening = kInf;
    writer.writeInkPersistence(result);

    EXPECT_NE(output.str().find("\"bbox_normalized\":[null,0.200000,0.300000,0.400000]"), std::string::npos);
    EXPECT_NE(output.str().find("\"off_path_darkening\":null"), std::string::npos);
}

TEST(JsonlWriterTest, WritesStrokeCommitLineWithOptionalEscapedCrop) {
    StrokeCommitEvent commit;
    commit.commit_id = 1;
    commit.sequence = 9;
    commit.timestamp_ns = 500;
    commit.bbox_normalized = NormalizedRect{0.1F, 0.2F, 0.3F, 0.4F};
    commit.point_count = 5;

    std::ostringstream output;
    JsonlWriter writer(output);
    writer.writeStrokeCommit(commit, R"(a"b\c)");

    EXPECT_EQ(output.str(),
              "{\"type\":\"stroke_commit\",\"commit_id\":1,\"sequence\":9,\"timestamp_ns\":500,"
              "\"bbox_normalized\":[0.100000,0.200000,0.300000,0.400000],\"point_count\":5,\"crop\":\"a\\\"b\\\\c\"}\n");

    output.str("");
    output.clear();
    writer.writeStrokeCommit(commit, "");
    EXPECT_EQ(output.str(),
              "{\"type\":\"stroke_commit\",\"commit_id\":1,\"sequence\":9,\"timestamp_ns\":500,"
              "\"bbox_normalized\":[0.100000,0.200000,0.300000,0.400000],\"point_count\":5}\n");

    output.str("");
    output.clear();
    commit.bbox_normalized.x2 = kNaN;
    writer.writeStrokeCommit(commit, std::string("c\x01" "d"));
    EXPECT_EQ(output.str(),
              "{\"type\":\"stroke_commit\",\"commit_id\":1,\"sequence\":9,\"timestamp_ns\":500,"
              "\"bbox_normalized\":[0.100000,0.200000,null,0.400000],\"point_count\":5,\"crop\":\"c\\u0001d\"}\n");
}

}  // namespace
