#pragma once

#include <ostream>
#include <string>
#include <string_view>

#include "paper/paper_tracker.hpp"
#include "tracking/pen_tracker.hpp"
#include "contact/contact_classifier.hpp"
#include "ink/stroke_commit_trigger.hpp"
#include "ink/ink_engine.hpp"

namespace drawremake {

class JsonlWriter {
public:
    explicit JsonlWriter(std::ostream& output) : output_(&output) {}

    void writePaperState(const PaperState& state);
    void writePenObservation(const PenObservation& observation);
    void writeContactAssessment(const ContactAssessment& assessment);
    void writeInkEvent(const InkEvent& event);
    void writeStrokeCommit(const StrokeCommitEvent& commit, std::string_view crop_path);
    void writeRawLine(std::string_view line);

    static std::string escape(std::string_view value);

private:
    std::ostream* output_;
};

}  // namespace drawremake
