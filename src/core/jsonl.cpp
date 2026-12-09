#include "core/jsonl.hpp"

#include <cmath>
#include <iomanip>
#include <sstream>
#include <optional>

namespace drawremake {


namespace {

// JSON has no NaN/Infinity literals; a non-finite value is written as null so every line stays strict JSON.
void appendNumber(std::ostringstream& line, float value) {
    if (!std::isfinite(value)) {
        line << "null";
        return;
    }
    line << static_cast<double>(value);
}

// A point with any non-finite coordinate becomes null as a whole, never [null,null].
void writePoint(std::ostringstream& line, const Point2f& point) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
        line << "null";
        return;
    }
    line << '[';
    appendNumber(line, point.x);
    line << ',';
    appendNumber(line, point.y);
    line << ']';
}

void writeOptionalPoint(std::ostringstream& line, const char* name, const std::optional<Point2f>& point) {
    line << ",\"" << name << "\":";
    if (!point.has_value()) {
        line << "null";
        return;
    }
    writePoint(line, *point);
}

}  // namespace

void JsonlWriter::writePaperState(const PaperState& state) {
    std::ostringstream line;
    line << std::fixed << std::setprecision(6);
    line << "{\"type\":\"paper\",\"sequence\":" << state.sequence
         << ",\"timestamp_ns\":" << state.timestamp_ns
         << ",\"status\":\"" << escape(std::string(toString(state.status))) << "\""
         << ",\"confidence\":";
    appendNumber(line, state.confidence);
    line << ",\"corners_image\":[";
    for (std::size_t i = 0; i < state.corners_image.size(); ++i) {
        if (i != 0) {
            line << ',';
        }
        writePoint(line, state.corners_image[i]);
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
         << ",\"confidence\":";
    appendNumber(line, observation.confidence);
    line << ",\"template_match_score\":";
    appendNumber(line, observation.template_match_score);
    line << ",\"axis_confidence\":";
    appendNumber(line, observation.axis_confidence);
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
         << ",\"touch_probability\":";
    appendNumber(line, assessment.touch_probability);
    line << ",\"confidence\":";
    appendNumber(line, assessment.confidence);
    line << ",\"touch_committed\":" << (assessment.touch_committed ? "true" : "false") << "}\n";
    writeRawLine(line.str());
}

void JsonlWriter::writeInkPersistence(const InkPersistenceResult& r) {
    std::ostringstream line;
    line << std::fixed << std::setprecision(6);
    line << "{\"type\":\"ink_persistence\",\"first_sequence\":" << r.first_sequence << ",\"sequence\":" << r.sequence << ",\"timestamp_ns\":" << r.timestamp_ns
         << ",\"bbox_normalized\":[";
    appendNumber(line, r.bbox_normalized.x1);
    line << ',';
    appendNumber(line, r.bbox_normalized.y1);
    line << ',';
    appendNumber(line, r.bbox_normalized.x2);
    line << ',';
    appendNumber(line, r.bbox_normalized.y2);
    line << "],\"samples\":" << r.samples << ",\"on_path_darkening\":";
    appendNumber(line, r.on_path_darkening);
    line << ",\"off_path_darkening\":";
    appendNumber(line, r.off_path_darkening);
    line << ",\"on_path_dark_fraction\":";
    appendNumber(line, r.on_path_dark_fraction);
    line << ",\"confirmed\":" << (r.confirmed ? "true" : "false") << "}\n";
    writeRawLine(line.str());
}

void JsonlWriter::writeStrokeCommit(const StrokeCommitEvent& commit, std::string_view crop_path) {
    std::ostringstream line;
    line << std::fixed << std::setprecision(6);
    line << "{\"type\":\"stroke_commit\",\"commit_id\":" << commit.commit_id << ",\"sequence\":" << commit.sequence
         << ",\"timestamp_ns\":" << commit.timestamp_ns << ",\"bbox_normalized\":[";
    appendNumber(line, commit.bbox_normalized.x1);
    line << ',';
    appendNumber(line, commit.bbox_normalized.y1);
    line << ',';
    appendNumber(line, commit.bbox_normalized.x2);
    line << ',';
    appendNumber(line, commit.bbox_normalized.y2);
    line << "],\"point_count\":" << commit.point_count;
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
        line << ",\"position_normalized\":";
        writePoint(line, event.point.position_normalized);
        line << ",\"confidence\":";
        appendNumber(line, event.point.confidence);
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
                if (static_cast<unsigned char>(ch) < 0x20) {
                    constexpr std::string_view kHex = "0123456789abcdef";
                    const auto byte = static_cast<unsigned char>(ch);
                    escaped += "\\u00";
                    escaped += kHex[byte >> 4];
                    escaped += kHex[byte & 0xF];
                } else {
                    escaped += ch;
                }
                break;
        }
    }
    return escaped;
}

}  // namespace drawremake
