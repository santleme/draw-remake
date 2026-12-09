#include <gtest/gtest.h>

#include <filesystem>
#include <limits>
#include <sstream>
#include <string>

#include "app/replay_pipeline.hpp"
#include "capture/synthetic_frame_source.hpp"
#include "core/jsonl.hpp"
#include "paper/paper_tracker.hpp"
#include "telemetry/telemetry.hpp"
#include "tracking/pen_tracker.hpp"
#include "contact/contact_classifier.hpp"
#include "contact/contact_classifier.hpp"
#include "ink/ink_engine.hpp"
#include "render/diagnostic_image_renderer.hpp"

namespace {

using drawremake::JsonlWriter;
using drawremake::PaperTracker;
using drawremake::ReplayOptions;
using drawremake::ReplayModules;
using drawremake::runReplay;
using drawremake::Stage;
using drawremake::SyntheticFrameSource;
using drawremake::SyntheticSceneSpec;
using drawremake::Telemetry;
using drawremake::PenTracker;
using drawremake::PenTrackerConfig;

std::size_t countLines(const std::string& text) {
    std::size_t lines = 0;
    for (const char ch : text) {
        if (ch == '\n') {
            ++lines;
        }
    }
    return lines;
}

TEST(ReplayPipelineTest, ReplaysSyntheticVideoAndEmitsOnePaperRecordPerFrame) {
    SyntheticSceneSpec spec;
    spec.frame_count = 5;
    SyntheticFrameSource source(spec);
    PaperTracker tracker;
    Telemetry telemetry;
    std::ostringstream output;
    JsonlWriter writer(output);

    ReplayOptions options;
    const auto summary = runReplay(source, tracker, telemetry, writer, options);

    EXPECT_EQ(summary.frames_read, 5U);
    EXPECT_EQ(summary.frames_valid, 5U);
    EXPECT_EQ(summary.paper_locked, 3U);
    EXPECT_EQ(summary.paper_detecting, 2U);
    EXPECT_EQ(summary.paper_lost, 0U);
    EXPECT_EQ(countLines(output.str()), 5U);
    EXPECT_NE(output.str().find("\"type\":\"paper\""), std::string::npos);
    EXPECT_EQ(telemetry.stats(Stage::Paper).count, 5U);
    EXPECT_EQ(telemetry.stats(Stage::Total).count, 5U);
}

TEST(ReplayPipelineTest, EmitsPenObservationsWhenTrackerIsProvided) {
    SyntheticSceneSpec spec;
    spec.frame_count = 5;
    spec.pen_enabled = true;
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker;
    PenTrackerConfig pen_config;
    pen_config.assisted_tip_normalized = spec.pen_start_normalized;
    PenTracker pen_tracker(pen_config);
    Telemetry telemetry;
    std::ostringstream output;
    JsonlWriter writer(output);

    ReplayOptions options;
    const auto summary = runReplay(source, paper_tracker, telemetry, writer, options, {.pen = &pen_tracker});

    EXPECT_EQ(summary.frames_read, 5U);
    EXPECT_EQ(summary.pen_tracking, 5U);
    EXPECT_EQ(countLines(output.str()), 10U);
    EXPECT_NE(output.str().find("\"type\":\"pen\""), std::string::npos);
    EXPECT_EQ(telemetry.stats(Stage::Tracking).count, 5U);
}

class StubContactEvidence final : public drawremake::ContactEvidenceExtractor {
public:
    explicit StubContactEvidence(float score) : score_(score) {}
    [[nodiscard]] drawremake::ContactFeatures extract(const drawremake::FramePacket& frame,
                                                      const drawremake::PenObservation& pen) override {
        drawremake::ContactFeatures f;
        f.sequence = frame.sequence;
        f.timestamp_ns = frame.timestamp_ns;
        f.pen_visible = pen.tip_visible;
        f.touch_score = score_;
        f.evidence_confidence = pen.tip_visible ? 0.95F : 0.0F;
        return f;
    }
private:
    float score_;
};

TEST(ReplayPipelineTest, LowContactEvidenceDoesNotCommitInk) {
    SyntheticSceneSpec spec;
    spec.frame_count = 6;
    spec.pen_enabled = true;
    spec.pen_contact_enabled = true;
    spec.ink_enabled = true;
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker;
    PenTrackerConfig pen_config;
    pen_config.assisted_tip_normalized = spec.pen_start_normalized;
    PenTracker pen_tracker(pen_config);
    StubContactEvidence evidence(0.1F);
    drawremake::ContactClassifier contact_classifier;
    drawremake::InkEngine ink;
    Telemetry telemetry;
    std::ostringstream output;
    JsonlWriter writer(output);

    ReplayOptions options;
    ReplayModules modules;
    modules.pen = &pen_tracker;
    modules.contact_evidence = &evidence;
    modules.contact_classifier = &contact_classifier;
    modules.ink = &ink;
    const auto summary = runReplay(source, paper_tracker, telemetry, writer, options, modules);

    EXPECT_EQ(summary.pen_tracking, 6U);
    EXPECT_EQ(summary.contact_touch, 0U);
    EXPECT_EQ(summary.ink_points_committed, 0U);
    EXPECT_NE(output.str().find("\"type\":\"contact\""), std::string::npos);
    EXPECT_TRUE(ink.strokes().empty());
    EXPECT_EQ(telemetry.stats(Stage::Contact).count, 6U);
}

TEST(ReplayPipelineTest, HighContactEvidenceCommitsInk) {
    SyntheticSceneSpec spec;
    spec.frame_count = 8;
    spec.pen_enabled = true;
    spec.pen_contact_enabled = true;
    spec.shadow_enabled = true;
    spec.ink_enabled = true;
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker;
    PenTrackerConfig pen_config;
    pen_config.assisted_tip_normalized = spec.pen_start_normalized;
    PenTracker pen_tracker(pen_config);
    StubContactEvidence evidence(0.9F);
    drawremake::ContactClassifier contact_classifier;
    drawremake::InkEngine ink;
    Telemetry telemetry;
    std::ostringstream output;
    JsonlWriter writer(output);

    ReplayOptions options;
    ReplayModules modules;
    modules.pen = &pen_tracker;
    modules.contact_evidence = &evidence;
    modules.contact_classifier = &contact_classifier;
    modules.ink = &ink;
    const auto summary = runReplay(source, paper_tracker, telemetry, writer, options, modules);

    EXPECT_GT(summary.contact_touch, 0U);
    EXPECT_GT(summary.ink_points_committed, 0U);
    EXPECT_FALSE(ink.strokes().empty());
    EXPECT_NE(output.str().find("\"event\":\"point_committed\""), std::string::npos);
}

TEST(ReplayPipelineTest, DiagnosticRendererWritesInspectableFrames) {
    const auto directory = std::filesystem::temp_directory_path() / "drawremake-diagnostic-test";
    std::filesystem::remove_all(directory);

    SyntheticSceneSpec spec;
    spec.frame_count = 5;
    spec.pen_enabled = true;
    spec.pen_contact_enabled = true;
    spec.shadow_enabled = true;
    spec.ink_enabled = true;
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker;
    PenTracker pen_tracker;
    StubContactEvidence evidence(0.9F);
    drawremake::ContactClassifier contact_classifier;
    drawremake::InkEngine ink;
    Telemetry telemetry;
    std::ostringstream output;
    JsonlWriter writer(output);
    drawremake::DiagnosticImageRenderer renderer(drawremake::DiagnosticImageRendererConfig{directory});

    ReplayModules modules;
    modules.pen = &pen_tracker;
    modules.contact_evidence = &evidence;
    modules.contact_classifier = &contact_classifier;
    modules.ink = &ink;
    modules.frame_observer = [&renderer](const drawremake::ReplayFrameSnapshot& snapshot) { renderer.render(snapshot); };
    const auto summary = runReplay(source, paper_tracker, telemetry, writer, {}, modules);

    EXPECT_EQ(summary.frames_read, 5U);
    EXPECT_EQ(renderer.frames_written(), 5U);
    for (int frame = 0; frame < 5; ++frame) {
        std::ostringstream name;
        name << "frame_00000" << frame << ".png";
        const auto path = directory / name.str();
        EXPECT_TRUE(std::filesystem::exists(path)) << path;
        EXPECT_GT(std::filesystem::file_size(path), 1000U);
    }
    std::filesystem::remove_all(directory);
}

TEST(ReplayPipelineTest, HonorsFrameLimit) {
    SyntheticSceneSpec spec;
    spec.frame_count = 10;
    SyntheticFrameSource source(spec);
    PaperTracker tracker;
    Telemetry telemetry;
    std::ostringstream output;
    JsonlWriter writer(output);

    ReplayOptions options;
    options.max_frames = 4;
    const auto summary = runReplay(source, tracker, telemetry, writer, options);

    EXPECT_EQ(summary.frames_read, 4U);
    EXPECT_EQ(countLines(output.str()), 4U);
}

TEST(ReplayPipelineTest, EmitsStrokeCommitWithCropWhenInkStops) {
    SyntheticSceneSpec spec;
    spec.frame_count = 8;
    spec.pen_enabled = true;
    spec.pen_contact_enabled = true;
    spec.shadow_enabled = true;
    spec.ink_enabled = true;
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker;
    PenTrackerConfig pen_config;
    pen_config.assisted_tip_normalized = spec.pen_start_normalized;
    PenTracker pen_tracker(pen_config);
    StubContactEvidence evidence(0.9F);
    drawremake::ContactClassifier contact_classifier;
    drawremake::InkEngine ink;
    drawremake::StrokeCommitConfig commit_config;
    commit_config.settle_duration_ns = 0;
    commit_config.min_points = 1;
    // Synthetic pen rests inside the stroke bbox, so the pen guard would hold the commit forever. A negative
    // margin makes the guard unsatisfiable: this test checks the commit/JSONL path, not the guard (see test_ink_engine).
    commit_config.pen_guard_margin = -1.0F;
    drawremake::StrokeCommitTrigger commit_trigger(commit_config);
    Telemetry telemetry;
    std::ostringstream output;
    JsonlWriter writer(output);

    ReplayOptions options;
    ReplayModules modules;
    modules.pen = &pen_tracker;
    modules.contact_evidence = &evidence;
    modules.contact_classifier = &contact_classifier;
    modules.ink = &ink;
    modules.commit_trigger = &commit_trigger;
    modules.commit_crop = [](const drawremake::StrokeCommitEvent&, const drawremake::ReplayFrameSnapshot&) {
        return std::string("crop.png");
    };
    const auto summary = runReplay(source, paper_tracker, telemetry, writer, options, modules);

    EXPECT_GT(summary.ink_points_committed, 0U);
    EXPECT_GT(summary.stroke_commits, 0U);
    EXPECT_NE(output.str().find("\"type\":\"stroke_commit\""), std::string::npos);
    EXPECT_NE(output.str().find("\"crop\":\"crop.png\""), std::string::npos);
}

// Pen observer that reports a non-finite tip, as a degenerate estimate would.
class NonFinitePenObserver final : public drawremake::PenObserver {
public:
    [[nodiscard]] drawremake::PenObservation update(const drawremake::FramePacket& frame,
                                                    const drawremake::PaperState&) override {
        drawremake::PenObservation pen;
        pen.sequence = frame.sequence;
        pen.timestamp_ns = frame.timestamp_ns;
        pen.status = drawremake::PenTrackingState::Tracking;
        pen.tip_visible = true;
        const float nan = std::numeric_limits<float>::quiet_NaN();
        pen.tip_image = drawremake::Point2f{nan, nan};
        pen.tip_normalized = drawremake::Point2f{nan, nan};
        pen.confidence = nan;
        return pen;
    }
};

TEST(ReplayPipelineTest, WritesNonFinitePenEstimateAsNullInsteadOfInvalidJson) {
    SyntheticSceneSpec spec;
    spec.frame_count = 3;
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker;
    NonFinitePenObserver pen;
    Telemetry telemetry;
    std::ostringstream output;
    JsonlWriter writer(output);

    ReplayOptions options;
    ReplayModules modules;
    modules.pen = &pen;
    runReplay(source, paper_tracker, telemetry, writer, options, modules);

    const std::string text = output.str();
    EXPECT_EQ(text.find("nan"), std::string::npos);
    EXPECT_NE(text.find("\"tip_image\":null"), std::string::npos);
    EXPECT_NE(text.find("\"tip_normalized\":null"), std::string::npos);
    EXPECT_NE(text.find("\"confidence\":null"), std::string::npos);
}

}  // namespace
