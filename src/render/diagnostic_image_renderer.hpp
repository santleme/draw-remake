#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

#include "app/replay_pipeline.hpp"

namespace drawremake {

struct DiagnosticImageRendererConfig {
    std::filesystem::path output_directory;
    int canvas_width = 420;
    int canvas_height = 560;
    int frame_stride = 1;
};

class DiagnosticImageRenderer {
public:
    explicit DiagnosticImageRenderer(DiagnosticImageRendererConfig config);

    void render(const ReplayFrameSnapshot& snapshot);
    [[nodiscard]] std::uint64_t frames_written() const { return frames_written_; }

private:
    DiagnosticImageRendererConfig config_;
    std::uint64_t frames_seen_ = 0;
    std::uint64_t frames_written_ = 0;
};

// Warps the sheet region of a committed block through the paper homography and saves it as PNG;
// returns the file path, or "" when the sheet is not locked or the write fails.
std::string saveRectifiedCrop(const std::string& directory, const StrokeCommitEvent& commit,
                              const ReplayFrameSnapshot& snapshot);

}  // namespace drawremake
