#pragma once

#include <array>
#include <cstdint>

namespace drawremake {

struct Point2f {
    float x = 0.0F;
    float y = 0.0F;
};

struct NormalizedRect {
    float x1 = 0.0F;
    float y1 = 0.0F;
    float x2 = 0.0F;
    float y2 = 0.0F;

    [[nodiscard]] bool isValid() const {
        return x2 > x1 && y2 > y1;
    }
};

using Quad = std::array<Point2f, 4>;

struct PaperSize {
    double width_mm = 0.0;
    double height_mm = 0.0;

    static constexpr PaperSize a4() { return {210.0, 297.0}; }
    static constexpr PaperSize letter() { return {215.9, 279.4}; }
};

}  // namespace drawremake
