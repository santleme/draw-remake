#include "app/replay_pipeline.hpp"

#include <chrono>
#include <thread>

namespace drawremake {
namespace {

void paceRealtimeFrame(const FramePacket& frame,
                       bool& has_first_timestamp,
                       TimestampNs& first_timestamp_ns,
                       std::chrono::steady_clock::time_point& wall_start) {
    if (!has_first_timestamp) {
        first_timestamp_ns = frame.timestamp_ns;
        wall_start = std::chrono::steady_clock::now();
        has_first_timestamp = true;
        return;
    }

    const auto media_offset = std::chrono::nanoseconds(frame.timestamp_ns - first_timestamp_ns);
    if (media_offset.count() <= 0) {
        return;
    }
    const auto target = wall_start + media_offset;
    const auto now = std::chrono::steady_clock::now();
    if (target > now) {
        std::this_thread::sleep_until(target);
    }
}

}  // namespace

ReplaySummary runReplay(FrameSource& source,
                        PaperTracker& paper_tracker,
                        Telemetry& telemetry,
                        JsonlWriter& output,
                        const ReplayOptions& options,
                        const ReplayModules& modules) {
    ReplaySummary summary;
    bool has_first_timestamp = false;
    TimestampNs first_timestamp_ns = 0;
    std::chrono::steady_clock::time_point wall_start;

    while (options.max_frames <= 0 || summary.frames_read < static_cast<std::uint64_t>(options.max_frames)) {
        std::optional<FramePacket> frame;
        {
            const auto capture_measurement = telemetry.measure(Stage::Capture);
            frame = source.next();
        }
        if (!frame.has_value()) {
            break;
        }

        if (options.realtime) {
            paceRealtimeFrame(*frame, has_first_timestamp, first_timestamp_ns, wall_start);
        } else {
            first_timestamp_ns = has_first_timestamp ? first_timestamp_ns : frame->timestamp_ns;
            has_first_timestamp = true;
        }

        ++summary.frames_read;
        if (frame->isValid()) {
            ++summary.frames_valid;
        }
        if (has_first_timestamp) {
            summary.media_duration_ns = frame->timestamp_ns - first_timestamp_ns;
        }

        const auto total_measurement = telemetry.measure(Stage::Total);
        PaperState state;
        {
            const auto paper_measurement = telemetry.measure(Stage::Paper);
            state = paper_tracker.update(*frame);
        }

        switch (state.status) {
            case PaperStatus::Lost:
                ++summary.paper_lost;
                break;
            case PaperStatus::Detecting:
                ++summary.paper_detecting;
                break;
            case PaperStatus::Locked:
                ++summary.paper_locked;
                break;
            case PaperStatus::Degraded:
                ++summary.paper_degraded;
                break;
        }
        output.writePaperState(state);

        std::optional<PenObservation> pen_observation;
        if (modules.pen != nullptr) {
            PenObservation observed;
            {
                const auto tracking_measurement = telemetry.measure(Stage::Tracking);
                observed = modules.pen->update(*frame, state);
            }
            switch (observed.status) {
                case PenTrackingState::Lost:
                    ++summary.pen_lost;
                    break;
                case PenTrackingState::Acquiring:
                    ++summary.pen_acquiring;
                    break;
                case PenTrackingState::Tracking:
                    ++summary.pen_tracking;
                    break;
                case PenTrackingState::Coasting:
                    ++summary.pen_coasting;
                    break;
                case PenTrackingState::Occluded:
                    ++summary.pen_occluded;
                    break;
            }
            output.writePenObservation(observed);
            pen_observation = observed;
            paper_tracker.notifyPenTipNormalized(observed.status == PenTrackingState::Tracking
                                                     ? observed.tip_normalized
                                                     : std::nullopt);
        }

        std::optional<ContactAssessment> contact_assessment;
        if (pen_observation.has_value() && modules.contact_evidence != nullptr && modules.contact_classifier != nullptr) {
            ContactAssessment assessed;
            {
                const auto contact_measurement = telemetry.measure(Stage::Contact);
                const ContactFeatures features = modules.contact_evidence->extract(*frame, *pen_observation);
                assessed = modules.contact_classifier->update(features);
            }
            switch (assessed.state) {
                case ContactState::Hover:
                    ++summary.contact_hover;
                    break;
                case ContactState::Touch:
                    ++summary.contact_touch;
                    break;
                case ContactState::Uncertain:
                    ++summary.contact_uncertain;
                    break;
            }
            output.writeContactAssessment(assessed);
            contact_assessment = assessed;
        }

        std::vector<InkEvent> events;
        if (pen_observation.has_value() && contact_assessment.has_value() && modules.ink != nullptr) {
            {
                const auto ink_measurement = telemetry.measure(Stage::Ink);
                events = modules.ink->update(*pen_observation, *contact_assessment);
            }
            for (const auto& event : events) {
                if (event.kind == InkEventKind::PointCommitted) {
                    ++summary.ink_points_committed;
                }
                output.writeInkEvent(event);
            }
        }

        const ReplayFrameSnapshot snapshot{*frame, state,
                                           pen_observation.has_value() ? &*pen_observation : nullptr,
                                           contact_assessment.has_value() ? &*contact_assessment : nullptr,
                                           modules.ink};
        if (modules.commit_trigger != nullptr) {
            const auto commit = modules.commit_trigger->update(frame->sequence, frame->timestamp_ns, events,
                                                               snapshot.pen);
            if (commit.has_value()) {
                ++summary.stroke_commits;
                output.writeStrokeCommit(*commit, modules.commit_crop ? modules.commit_crop(*commit, snapshot) : "");
            }
        }
        if (modules.ink_verifier != nullptr) {
            for (const auto& persistence : modules.ink_verifier->update(*frame, state, snapshot.pen)) {
                ++summary.ink_persistence_checks;
                summary.ink_persistence_confirmed += persistence.confirmed ? 1U : 0U;
                output.writeInkPersistence(persistence);
            }
        }
        if (modules.frame_observer) {
            const auto render_measurement = telemetry.measure(Stage::Render);
            modules.frame_observer(snapshot);
        }
    }

    return summary;
}

}  // namespace drawremake
