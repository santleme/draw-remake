#pragma once

#include <opencv2/imgproc.hpp>

#include "core/frame.hpp"

namespace drawremake {

// Read-only views over a FramePacket. Callers must not write through these: the packet owns the
// pixels and is shared with other stages. Only the const_cast of the raw buffer lives here.
[[nodiscard]] inline cv::Mat frameView(const FramePacket& frame) {
    const int type = frame.format == PixelFormat::Gray8 ? CV_8UC1 : CV_8UC3;
    return {frame.height, frame.width, type, const_cast<std::byte*>(frame.data()),
            static_cast<std::size_t>(frame.stride_bytes)};
}

// Gray conversion. Gray frames are returned as a view (no copy, no allocation); color frames
// allocate one image. Prefer calling this once per frame and sharing the result: every stage
// that re-converts pays a full-frame conversion and ~124 MB/s of copies at 30 FPS 1080p.
[[nodiscard]] inline cv::Mat grayView(const FramePacket& frame) {
    const cv::Mat view = frameView(frame);
    if (frame.format == PixelFormat::Gray8) {
        return view;
    }
    cv::Mat gray;
    cv::cvtColor(view, gray, frame.format == PixelFormat::Bgr8 ? cv::COLOR_BGR2GRAY : cv::COLOR_RGB2GRAY);
    return gray;
}

// Like grayView, but the returned image is safe to store past the frame's lifetime.
[[nodiscard]] inline cv::Mat grayCopy(const FramePacket& frame) {
    const cv::Mat gray = grayView(frame);
    return gray.clone();
}

}  // namespace drawremake
