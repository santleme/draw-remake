#include "core/jsonl.hpp"

#include <iomanip>
#include <sstream>
#include <optional>

namespace drawremake {


namespace {

void writeOptionalPoint(std::ostringstream& line, const char* name, const std::optional<Point2f>& point) {
    line << ",\"" << name << "\":";
    if (!point.has_value()) {
        line << "null";
        return;
    }
    line << '[' << static_cast<double>(point->x) << ',' << static_cast<double>(point->y) << ']';
}

}  // namespace

void JsonlWriter::writePaperState(const PaperState& state) {
    std::ostringstream line;
    line << std::fixed << std::setprecision(6);
    line << "{\"type\":\"paper\",\"sequence\":" << state.sequence
         << ",\"timestamp_ns\":" << state.timestamp_ns
         << ",\"status\":\"" << escape(std::string(toString(state.status))) << "\""
         << ",\"confidence\":" << static_cast<double>(state.confidence)
         << ",\"corners_image\":[";
    for (std::size_t i = 0; i < state.corners_image.size(); ++i) {
        if (i != 0) {
            line << ',';
        }
        line << '[' << static_cast<double>(state.corners_image[i].x) << ','
             << static_cast<double>(state.corners_image[i].y) << ']';
    }
    line << "]}\n";
    writeRawLine(line.str());
}

void JsonlWriter::writePenObservation(const PenObservation& observation) {
    std::ostringstream line;
    line << std::fixed << std::setprecision(6);
    line << "{\"type\":\"pen\",\"sequence\":" << observation.sequence
         << ",\"timestamp_ns\":" << observation.timestamp_ns
         << ",\"status\":\"" << escape(std::string(toString(observation.status))) << "\""
         << ",\"tip_visible\":" << (observation.tip_visible ? "true" : "false")
         << ",\"confidence\":" << static_cast<double>(observation.confidence)
         << ",\"template_match_score\":" << static_cast<double>(observation.template_match_score)
         << ",\"axis_confidence\":" << static_cast<double>(observation.axis_confidence);
    writeOptionalPoint(line, "tip_image", observation.tip_image);
    writeOptionalPoint(line, "tip_normalized", observation.tip_normalized);
    writeOptionalPoint(line, "axis_image", observation.axis_image);
    line << "}\n";
    writeRawLine(line.str());
}

void JsonlWriter::writeContactAssessment(const ContactAssessment& assessment) {
    std::ostringstream line;
    line << std::fixed << std::setprecision(6);
    line << "{\"type\":\"contact\",\"sequence\":" << assessment.sequence
         << ",\"timestamp_ns\":" << assessment.timestamp_ns
         << ",\"state\":\"" << escape(std::string(toString(assessment.state))) << "\""
         << ",\"touch_probability\":" << static_cast<double>(assessment.touch_probability)
         << ",\"confidence\":" << static_cast<double>(assessment.confidence)
         << ",\"touch_committed\":" << (assessment.touch_committed ? "true" : "false") << "}\n";
    writeRawLine(line.str());
}

void JsonlWriter::writeStrokeCommit(const StrokeCommitEvent& commit, std::string_view crop_path) {
    std::ostringstream line;
    line << std::fixed << std::setprecision(6);
    line << "{\"type\":\"stroke_commit\",\"commit_id\":" << commit.commit_id << ",\"sequence\":" << commit.sequence
         << ",\"timestamp_ns\":" << commit.timestamp_ns << ",\"bbox_normalized\":["
         << static_cast<double>(commit.bbox_normalized.x1) << ',' << static_cast<double>(commit.bbox_normalized.y1) << ','
         << static_cast<double>(commit.bbox_normalized.x2) << ',' << static_cast<double>(commit.bbox_normalized.y2)
         << "],\"point_count\":" << commit.point_count;
    if (!crop_path.empty()) {
        line << ",\"crop\":\"" << escape(crop_path) << '"';
    }
    line << "}\n";
    writeRawLine(line.str());
}

void JsonlWriter::writeInkEvent(const InkEvent& event) {
    std::string_view kind = "unknown";
    switch (event.kind) {
        case InkEventKind::StrokeStarted:
            kind = "stroke_started";
            break;
        case InkEventKind::PointCommitted:
            kind = "point_committed";
            break;
        case InkEventKind::StrokeEnded:
            kind = "stroke_ended";
            break;
    }
    std::ostringstream line;
    line << std::fixed << std::setprecision(6);
    line << "{\"type\":\"ink\",\"event\":\"" << kind << "\",\"sequence\":" << event.sequence
         << ",\"timestamp_ns\":" << event.timestamp_ns << ",\"stroke_id\":" << event.stroke_id;
    if (event.kind == InkEventKind::PointCommitted) {
        line << ",\"position_normalized\":[" << static_cast<double>(event.point.position_normalized.x) << ','
             << static_cast<double>(event.point.position_normalized.y) << "]"
             << ",\"confidence\":" << static_cast<double>(event.point.confidence);
    }
    line << "}\n";
    writeRawLine(line.str());
}

void JsonlWriter::writeRawLine(std::string_view line) {
    (*output_) << line;
    if (!line.empty() && line.back() != '\n') {
        (*output_) << '\n';
    }
}

std::string JsonlWriter::escape(std::string_view value) {
    std::string escaped;
    escaped.reserve(value.size());
    for (const char ch : value) {
        switch (ch) {
            case '"':
                escaped += "\\\"";
                break;
            case '\\':
                escaped += "\\\\";
                break;
            case '\n':
                escaped += "\\n";
                break;
            case '\r':
                escaped += "\\r";
                break;
            case '\t':
                escaped += "\\t";
                break;
            default:
                escaped += ch;
                break;
        }
    }
    return escaped;
}

}  // namespace drawremake
