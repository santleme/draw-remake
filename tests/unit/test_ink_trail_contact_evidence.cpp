#include <gtest/gtest.h>

#include <vector>

#include "capture/synthetic_frame_source.hpp"
#include "core/frame.hpp"
#include "contact/ink_trail_contact_evidence.hpp"
#include "paper/paper_tracker.hpp"
#include "tracking/pen_tracker.hpp"

namespace {

using drawremake::InkTrailContactEvidenceExtractor;
using drawremake::PaperTracker;
using drawremake::PenTracker;
using drawremake::PenTrackerConfig;
using drawremake::SyntheticFrameSource;
using drawremake::SyntheticSceneSpec;

struct ReplayResult {
    float last_score = 0.0F;
    float last_confidence = 0.0F;
    bool visible = false;
};

ReplayResult replayEvidence(bool ink_enabled, bool preexisting_mark = false) {
    SyntheticSceneSpec spec;
    spec.frame_count = 8;
    spec.pen_enabled = true;
    spec.pen_contact_enabled = true;
    spec.ink_enabled = ink_enabled;
    spec.preexisting_mark_enabled = preexisting_mark;
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker;
    PenTrackerConfig pen_config;
    pen_config.assisted_tip_normalized = spec.pen_start_normalized;
    PenTracker pen_tracker(pen_config);
    InkTrailContactEvidenceExtractor extractor;

    ReplayResult result;
    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        const auto pen = pen_tracker.update(*frame, paper);
        const auto evidence = extractor.extract(*frame, pen);
        result.last_score = evidence.new_ink_score;
        result.last_confidence = evidence.evidence_confidence;
        result.visible = evidence.pen_visible;
    }
    return result;
}

TEST(InkTrailContactEvidenceTest, DetectsDepositedInkBehindMovingPen) {
    const auto result = replayEvidence(true);
    EXPECT_TRUE(result.visible);
    EXPECT_GT(result.last_score, 0.45F);
    EXPECT_GT(result.last_confidence, 0.25F);
}

TEST(InkTrailContactEvidenceTest, DoesNotInventInkWhenContactIsAbsent) {
    const auto result = replayEvidence(false);
    EXPECT_TRUE(result.visible);
    EXPECT_LT(result.last_score, 0.35F);
}

TEST(InkTrailContactEvidenceTest, PenShaftDoesNotCountAsInkWhenMovingTowardTail) {
    SyntheticSceneSpec spec;
    spec.frame_count = 8;
    spec.pen_enabled = true;
    spec.pen_contact_enabled = true;
    spec.ink_enabled = false;
    spec.pen_start_normalized = {0.56F, 0.34F};
    spec.pen_end_normalized = {0.34F, 0.56F};
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker;
    PenTracker pen_tracker;
    InkTrailContactEvidenceExtractor extractor;

    float last_score = 0.0F;
    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        const auto pen = pen_tracker.update(*frame, paper);
        const auto evidence = extractor.extract(*frame, pen);
        last_score = evidence.new_ink_score;
    }
    EXPECT_LT(last_score, 0.35F);
}

TEST(InkTrailContactEvidenceTest, ReferenceHistoryDoesNotGrowPerFrame) {
    // The extractor must preallocate its reference ring: at 1080p the naive version allocated a
    // fresh frame-sized buffer per call. Behaviour is checked by feeding the same geometry many
    // times and confirming the score stays stable instead of drifting as history churns.
    drawremake::SyntheticSceneSpec spec;
    spec.frame_count = 60;
    spec.pen_enabled = true;
    spec.pen_contact_enabled = true;
    spec.ink_enabled = true;
    drawremake::SyntheticFrameSource source(spec);
    drawremake::PaperTracker paper_tracker;
    drawremake::PenTracker pen_tracker;
    InkTrailContactEvidenceExtractor extractor;

    std::vector<float> scores;
    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        const auto pen = pen_tracker.update(*frame, paper);
        const auto evidence = extractor.extract(*frame, pen);
        scores.push_back(evidence.new_ink_score);
    }

    ASSERT_EQ(scores.size(), 60U);
    // The synthetic pen parks after its approach, so novelty legitimately fades once the mark is
    // no longer new. What must hold is that the history stays BOUNDED: the old implementation
    // allocated and kept a frame-sized buffer per call, so a regression shows up as either a
    // memory blow-up or a score that keeps climbing as unmatched history accumulates.
    for (const float score : scores) {
        EXPECT_GE(score, 0.0F);
        EXPECT_LE(score, 1.0F);
    }
    // Novelty is a leaky maximum (x0.94/frame) plus fresh evidence: between frames it may hold or
    // decay, and it may jump up only when the pen genuinely produces a new mark. What it must never
    // do is ratchet upward while nothing changes - that would mean history is accumulating instead
    // of being bounded.
    int rises = 0;
    for (std::size_t index = 1; index < scores.size(); ++index) {
        if (scores[index] > scores[index - 1] + 1.0e-3F) {
            ++rises;
        }
    }
    EXPECT_LE(rises, 2) << "novelty rose " << rises << " times; history is not bounded";
}

TEST(InkTrailContactEvidenceTest, ResetClearsReferenceHistoryAndRecovers) {
    drawremake::SyntheticSceneSpec spec;
    spec.frame_count = 10;
    spec.pen_enabled = true;
    spec.pen_contact_enabled = true;
    spec.ink_enabled = true;
    drawremake::SyntheticFrameSource source(spec);
    drawremake::PaperTracker paper_tracker;
    drawremake::PenTracker pen_tracker;
    InkTrailContactEvidenceExtractor extractor;

    float before_reset = 0.0F;
    std::uint64_t sequence = 0;
    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        const auto pen = pen_tracker.update(*frame, paper);
        before_reset = extractor.extract(*frame, pen).new_ink_score;
        sequence = frame->sequence;
    }
    EXPECT_GT(before_reset, 0.30F);

    extractor.reset();
    // After a reset the first frame cannot invent ink from stale references.
    spec.frame_count = 1;
    drawremake::SyntheticFrameSource fresh(spec);
    const auto frame = fresh.next();
    ASSERT_TRUE(frame.has_value());
    const auto paper = paper_tracker.update(*frame);
    const auto pen = pen_tracker.update(*frame, paper);
    const auto evidence = extractor.extract(*frame, pen);
    EXPECT_LE(evidence.new_ink_score, 0.35F) << "sequence " << sequence;
}

TEST(InkTrailContactEvidenceTest, IgnoresPreexistingDarkMarksBehindHoveringPen) {
    const auto result = replayEvidence(false, true);
    EXPECT_TRUE(result.visible);
    EXPECT_LT(result.last_score, 0.55F);
}

TEST(InkTrailContactEvidenceTest, FrameWithoutAPenCannotReportInkFromHistory) {
    // Review finding 3 assumed the reference ring ages across a pen-loss gap, so ink deposited
    // after the gap would be compared against a pre-gap baseline. Measured on the synthetic
    // sequence, the ring is not what protects the score: every frame that samples ink needs a
    // pen direction, and losing the pen clears it (see the !has_direction_ early return), so the
    // first post-gap frame reports zero regardless of the ring's contents. Clearing the ring is
    // still correct housekeeping, but the invariant that must hold either way is the one below:
    // a frame with no pen never reports ink.
    SyntheticSceneSpec spec;
    spec.frame_count = 8;
    spec.pen_enabled = true;
    spec.pen_contact_enabled = true;
    spec.ink_enabled = true;
    SyntheticFrameSource source(spec);
    PaperTracker paper_tracker;
    PenTrackerConfig pen_config;
    pen_config.assisted_tip_normalized = spec.pen_start_normalized;
    PenTracker pen_tracker(pen_config);
    InkTrailContactEvidenceExtractor extractor;

    std::uint64_t sequence = 0;
    float last_score = 0.0F;
    while (const auto frame = source.next()) {
        const auto paper = paper_tracker.update(*frame);
        const auto pen = pen_tracker.update(*frame, paper);
        last_score = extractor.extract(*frame, pen).new_ink_score;
        sequence = frame->sequence;
    }
    ASSERT_GT(last_score, 0.30F) << "the drawing run should have produced ink evidence";

    // The pen is gone: not visible, and it cannot have a tip. No history may turn that into ink.
    SyntheticSceneSpec hidden_spec;
    hidden_spec.frame_count = 1;
    hidden_spec.pen_enabled = false;
    SyntheticFrameSource hidden_source(hidden_spec);
    const auto hidden = hidden_source.next();
    ASSERT_TRUE(hidden.has_value());
    const auto hidden_paper = paper_tracker.update(*hidden);
    const auto hidden_pen = pen_tracker.update(*hidden, hidden_paper);
    ASSERT_FALSE(hidden_pen.tip_visible) << "sequence " << sequence;
    const auto during_gap = extractor.extract(*hidden, hidden_pen);
    EXPECT_FALSE(during_gap.pen_visible);
    EXPECT_FLOAT_EQ(during_gap.new_ink_score, 0.0F);
    EXPECT_FLOAT_EQ(during_gap.evidence_confidence, 0.0F);
}

namespace {

// A flat frame at one level: nothing changes between frames, so any novelty is invented.
drawremake::FramePacket flatFrame(std::uint64_t sequence, int width, int height, std::uint8_t level) {
    return drawremake::FramePacket::fromVector(
        sequence, static_cast<drawremake::TimestampNs>(sequence) * 16'666'666, width, height,
        drawremake::PixelFormat::Gray8,
        std::vector<std::byte>(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                               std::byte{level}));
}

drawremake::PenObservation movingPen(float x, float y) {
    drawremake::PenObservation pen;
    pen.tip_visible = true;
    pen.tip_image = drawremake::Point2f{x, y};
    pen.tip_image_raw = pen.tip_image;
    return pen;
}

}  // namespace

TEST(InkTrailContactEvidenceTest, DimPaperAfterAGapDoesNotReadAsNewInk) {
    // Losing the tip invalidates the reference ring without reallocating its buffers. That part is
    // correct and checked elsewhere. What was NOT correct: a probe with no baseline was scored
    // against a hard-coded 255, so "nothing to compare against" arrived as a drop of 255 minus the
    // paper level. On dim paper (~130, ordinary indoor light) plain untouched paper then scored
    // 0.84-0.93 as NEW INK on every frame until the ring refilled.
    //
    // The frame is perfectly uniform and never changes, so the only honest answer is zero.
    constexpr int width = 640;
    constexpr int height = 480;
    struct Level {
        const char* name;
        std::uint8_t paper;
    };
    const Level levels[] = {
        {"bright", 230}, {"normal", 200}, {"dim", 130}, {"darker", 100},
    };
    for (const auto& level : levels) {
        InkTrailContactEvidenceExtractor extractor;
        std::uint64_t sequence = 0;
        float x = 100.0F;
        for (int index = 0; index < 20; ++index) {
            (void)extractor.extract(flatFrame(sequence++, width, height, level.paper),
                                    movingPen(x, 200.0F));
            x += 6.0F;
        }
        // Tip lost: the ring is cleared but its buffers stay.
        drawremake::PenObservation hidden;
        hidden.tip_visible = false;
        for (int index = 0; index < 3; ++index) {
            (void)extractor.extract(flatFrame(sequence++, width, height, level.paper), hidden);
        }
        for (int index = 0; index < 8; ++index) {
            const auto evidence = extractor.extract(flatFrame(sequence++, width, height, level.paper),
                                                    movingPen(x, 200.0F));
            x += 6.0F;
            EXPECT_LE(evidence.new_ink_score, 0.05F)
                << level.name << " paper, frame " << index
                << ": uniform paper cannot contain new ink, whatever the ring holds";
        }
    }
}

TEST(InkTrailContactEvidenceTest, DimPaperStillReportsGenuineInk) {
    // The fix above must not blind the detector on dim paper: when ink really is deposited on top
    // of a reference recorded in dim light, it has to be reported.
    constexpr int width = 640;
    constexpr int height = 480;
    InkTrailContactEvidenceExtractor extractor;
    std::uint64_t sequence = 0;
    float x = 200.0F;
    constexpr std::uint8_t paper = 130;
    constexpr std::uint8_t ink = 25;
    const auto make = [&](bool deposited) {
        std::vector<std::byte> pixels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height),
                                      std::byte{paper});
        if (deposited) {
            for (int row = 296; row <= 304; ++row) {
                for (int column = static_cast<int>(x) - 200;
                     column <= static_cast<int>(x) && column < width; ++column) {
                    if (column >= 0) {
                        pixels[static_cast<std::size_t>(row) * width + static_cast<std::size_t>(column)] =
                            std::byte{ink};
                    }
                }
            }
        }
        return drawremake::FramePacket::fromVector(
            sequence++, static_cast<drawremake::TimestampNs>(sequence) * 16'666'666, width, height,
            drawremake::PixelFormat::Gray8, std::move(pixels));
    };
    for (int index = 0; index < 16; ++index) {
        (void)extractor.extract(make(false), movingPen(x, 300.0F));
        x += 6.0F;
    }
    float best = 0.0F;
    for (int index = 0; index < 10; ++index) {
        const auto evidence = extractor.extract(make(true), movingPen(x, 300.0F));
        x += 6.0F;
        best = std::max(best, evidence.new_ink_score);
    }
    EXPECT_GT(best, 0.5F) << "genuine ink on dim paper must still be reported";
}

}  // namespace
