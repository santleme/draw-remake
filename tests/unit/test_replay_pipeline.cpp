#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <sstream>
#include <string>

#include <opencv2/imgproc.hpp>

#include "app/replay_pipeline.hpp"
#include "capture/opencv_frame_adapter.hpp"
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
using drawremake::Point2f;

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

// A replay fixture with a dark printed border 16 px inside the physical sheet. The pen moves over
// the writable area while the printed frame sits inside the edge tracker's close search window.
class PrintedFrameReplaySource final : public drawremake::FrameSource {
public:
    static constexpr int kFrames = 18;
    static constexpr double kPaperLeft = 120.0;
    static constexpr double kPaperTop = 70.0;
    static constexpr double kPaperWidth = 400.0;
    static constexpr double kPaperHeight = 360.0;

    [[nodiscard]] static Point2f penNormalizedAt(const std::uint64_t sequence) {
        const double t = static_cast<double>(sequence) / static_cast<double>(kFrames - 1);
        return {static_cast<float>(0.15 + 0.70 * t), 0.45F};
    }

    [[nodiscard]] std::optional<drawremake::FramePacket> next() override {
        if (sequence_ >= kFrames) {
            return std::nullopt;
        }
        cv::Mat image(480, 640, CV_8UC3, cv::Scalar(120, 120, 120));
        cv::rectangle(image, cv::Point2d(kPaperLeft, kPaperTop),
                      cv::Point2d(kPaperLeft + kPaperWidth, kPaperTop + kPaperHeight),
                      cv::Scalar(245, 245, 245), cv::FILLED, cv::LINE_8);
        constexpr int inset = 16;
        cv::rectangle(image, cv::Point2d(kPaperLeft + inset, kPaperTop + inset),
                      cv::Point2d(kPaperLeft + kPaperWidth - inset, kPaperTop + kPaperHeight - inset),
                      cv::Scalar(10, 10, 10), 3, cv::LINE_8);

        const Point2f normalized = penNormalizedAt(sequence_);
        const cv::Point2f tip(
            static_cast<float>(kPaperLeft + normalized.x * kPaperWidth),
            static_cast<float>(kPaperTop + normalized.y * kPaperHeight));
        const cv::Point2f tail(tip.x + 43.0F, tip.y - 64.0F);
        cv::line(image, tail, tip, cv::Scalar(118, 42, 28), 8, cv::LINE_AA);
        cv::line(image, tail, tip, cv::Scalar(170, 75, 45), 3, cv::LINE_AA);
        cv::circle(image, tip, 3, cv::Scalar(18, 18, 18), cv::FILLED, cv::LINE_AA);

        const auto timestamp = static_cast<drawremake::TimestampNs>((sequence_ * 1'000'000'000ULL) / 60ULL);
        auto packet = drawremake::capture_detail::framePacketFromMat(sequence_, timestamp, image);
        ++sequence_;
        return packet;
    }

private:
    std::uint64_t sequence_ = 0;
};

TEST(ReplayPipelineTest, PrintedFrameInsideTheCloseWindowDoesNotShiftCommittedInk) {
    // End-to-end regression for the review finding: once ink is emitted against a shrunken quad,
    // correcting the sheet later cannot recover those points. The printed frame is close enough to
    // the physical edge to be visible in the close search window throughout the detection interval.
    PrintedFrameReplaySource source;
    drawremake::PaperTrackerConfig paper_config;
    paper_config.detection_interval_frames = 5;
    paper_config.consecutive_detections_required = 3;
    PaperTracker paper_tracker(paper_config);

    PenTrackerConfig pen_config;
    pen_config.assisted_tip_normalized.reset();
    pen_config.automatic_acquisition = true;
    pen_config.smoothing_enabled = false;
    PenTracker pen_tracker(pen_config);
    StubContactEvidence evidence(0.9F);
    drawremake::ContactClassifier contact_classifier;
    drawremake::InkEngine ink;
    Telemetry telemetry;
    std::ostringstream output;
    JsonlWriter writer(output);

    ReplayModules modules;
    modules.pen = &pen_tracker;
    modules.contact_evidence = &evidence;
    modules.contact_classifier = &contact_classifier;
    modules.ink = &ink;
    const auto summary = runReplay(source, paper_tracker, telemetry, writer, {}, modules);

    ASSERT_GT(summary.ink_points_committed, 4U);
    ASSERT_FALSE(ink.strokes().empty());
    std::size_t compared = 0;
    for (const auto& stroke : ink.strokes()) {
        for (const auto& point : stroke.points) {
            const auto sequence = static_cast<std::uint64_t>(
                std::llround(static_cast<double>(point.timestamp_ns) * 60.0 / 1.0e9));
            const Point2f expected = PrintedFrameReplaySource::penNormalizedAt(sequence);
            EXPECT_NEAR(point.position_normalized.x, expected.x, 0.022F)
                << "ink point at sequence " << sequence << " used the printed frame as the page edge";
            EXPECT_NEAR(point.position_normalized.y, expected.y, 0.022F)
                << "ink point at sequence " << sequence;
            ++compared;
        }
    }
    EXPECT_GT(compared, 4U);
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

}  // namespace
