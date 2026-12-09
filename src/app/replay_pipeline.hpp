#pragma once

#include <cstdint>
#include <functional>
#include <string>

#include "capture/frame_source.hpp"
#include "core/jsonl.hpp"
#include "paper/paper_tracker.hpp"
#include "telemetry/telemetry.hpp"
#include "tracking/pen_tracker.hpp"
#include "contact/contact_classifier.hpp"
#include "ink/ink_engine.hpp"
#include "ink/ink_persistence_verifier.hpp"
#include "ink/stroke_commit_trigger.hpp"

namespace drawremake {

struct ReplayOptions {
    int max_frames = 0;
    bool realtime = false;
};

struct ReplayFrameSnapshot {
    const FramePacket& frame;
    const PaperState& paper;
    const PenObservation* pen = nullptr;
    const ContactAssessment* contact = nullptr;
    const InkEngine* ink = nullptr;
};

struct ReplayModules {
    PenObserver* pen = nullptr;
    ContactEvidenceExtractor* contact_evidence = nullptr;
    ContactClassifier* contact_classifier = nullptr;
    InkEngine* ink = nullptr;
    std::function<void(const ReplayFrameSnapshot&)> frame_observer;
    // Sistema 1 -> Sistema 2: one event per finished block of strokes. The callback returns the path of the
    // rectified crop it saved ("" when none), which is recorded on the JSONL line.
    // Linha C: confirmação atrasada de tinta persistente depois que a ponta/mão sai da região.
    InkPersistenceVerifier* ink_verifier = nullptr;
    StrokeCommitTrigger* commit_trigger = nullptr;
    std::function<std::string(const StrokeCommitEvent&, const ReplayFrameSnapshot&)> commit_crop;
};

struct ReplaySummary {
    std::uint64_t frames_read = 0;
    std::uint64_t frames_valid = 0;
    // Media time covered by the frames actually consumed, so callers can report an honest
    // effective FPS without assuming either 30 or 60 Hz.
    TimestampNs media_duration_ns = 0;
    std::uint64_t paper_lost = 0;
    std::uint64_t paper_detecting = 0;
    std::uint64_t paper_locked = 0;
    std::uint64_t paper_degraded = 0;
    std::uint64_t pen_lost = 0;
    std::uint64_t pen_acquiring = 0;
    std::uint64_t pen_tracking = 0;
    std::uint64_t pen_coasting = 0;
    std::uint64_t pen_occluded = 0;
    std::uint64_t contact_hover = 0;
    std::uint64_t contact_touch = 0;
    std::uint64_t contact_uncertain = 0;
    std::uint64_t ink_points_committed = 0;
    std::uint64_t stroke_commits = 0;
    std::uint64_t ink_persistence_checks = 0;
    std::uint64_t ink_persistence_confirmed = 0;
};

ReplaySummary runReplay(FrameSource& source,
                        PaperTracker& paper_tracker,
                        Telemetry& telemetry,
                        JsonlWriter& output,
                        const ReplayOptions& options,
                        const ReplayModules& modules = {});

}  // namespace drawremake
