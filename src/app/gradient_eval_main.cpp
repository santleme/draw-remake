#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "capture/video_file_frame_source.hpp"
#include "paper/paper_tracker.hpp"
#include "tracking/gradient_pen_tracker.hpp"

namespace {

struct Seed {
    std::uint64_t sequence = 0;
    float x = 0.0F;
    float y = 0.0F;
};

struct SeedRun {
    Seed seed;
    std::unique_ptr<drawremake::GradientPenTracker> tracker;
    bool finished = false;
    std::uint64_t frames_tracked = 0;
    std::optional<std::uint64_t> first_loss;
    std::vector<std::uint64_t> update_ns;
};

void printUsage(const char* program) {
    std::cerr << "uso: " << program << " --input VIDEO --seeds TSV --output JSONL --paper-corners X1 Y1 .. X4 Y4 [opções]\n"
              << "  --horizon N             frames acompanhados por seed (padrão: 64)\n"
              << "  --patch N               ROI LK da Linha B (padrão: 64)\n"
              << "  --no-axis               ablação: desliga a porta geométrica do eixo\n"
              << "  --fixed-template        ablação: não atualiza o patch de referência após a seed\n"
              << "  --max-residual R        residual LK máximo (padrão: 0.30)\n"
              << "Formato TSV: sequence tip_x_px tip_y_px, uma seed por linha; # inicia comentário.\n";
}

int parseInt(const char* value, const char* name) {
    try {
        return std::stoi(value);
    } catch (...) {
        throw std::runtime_error(std::string("valor inválido para ") + name + ": " + value);
    }
}

std::vector<Seed> readSeeds(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("não foi possível abrir seeds: " + path);
    }
    std::vector<Seed> seeds;
    std::string line;
    while (std::getline(input, line)) {
        const auto comment = line.find('#');
        if (comment != std::string::npos) {
            line.resize(comment);
        }
        std::istringstream fields(line);
        Seed seed;
        if (!(fields >> seed.sequence >> seed.x >> seed.y)) {
            continue;
        }
        seeds.push_back(seed);
    }
    std::sort(seeds.begin(), seeds.end(), [](const Seed& a, const Seed& b) { return a.sequence < b.sequence; });
    return seeds;
}

std::uint64_t percentileNearestRank(std::vector<std::uint64_t> values, double fraction) {
    if (values.empty()) {
        return 0;
    }
    std::sort(values.begin(), values.end());
    const auto rank = static_cast<std::size_t>(std::max(1.0, std::ceil(fraction * static_cast<double>(values.size()))));
    return values[rank - 1];
}

void writeTrack(std::ostream& output, const SeedRun& run, const drawremake::PenObservation& observation) {
    output << std::fixed << std::setprecision(6);
    output << "{\"type\":\"gradient_pen\",\"seed\":" << run.seed.sequence
           << ",\"sequence\":" << observation.sequence
           << ",\"status\":\"" << toString(observation.status) << "\""
           << ",\"tip_visible\":" << (observation.tip_visible ? "true" : "false")
           << ",\"confidence\":" << static_cast<double>(observation.confidence);
    if (observation.tip_image.has_value()) {
        output << ",\"tip_image\":[" << static_cast<double>(observation.tip_image->x) << ','
               << static_cast<double>(observation.tip_image->y) << ']';
    } else {
        output << ",\"tip_image\":null";
    }
    output << "}\n";
}

void writeSummary(std::ostream& output, const SeedRun& run) {
    std::uint64_t total = 0;
    for (const auto value : run.update_ns) {
        total += value;
    }
    const double mean = run.update_ns.empty() ? 0.0 : static_cast<double>(total) / static_cast<double>(run.update_ns.size());
    output << "{\"type\":\"gradient_seed_summary\",\"seed\":" << run.seed.sequence
           << ",\"frames_tracked\":" << run.frames_tracked;
    if (run.first_loss.has_value()) {
        output << ",\"first_loss\":" << *run.first_loss;
    } else {
        output << ",\"first_loss\":null";
    }
    output << std::fixed << std::setprecision(3)
           << ",\"update_mean_ns\":" << mean
           << ",\"update_p95_ns\":" << static_cast<double>(percentileNearestRank(run.update_ns, 0.95))
           << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string input_path;
    std::string seeds_path;
    std::string output_path;
    int horizon = 64;
    drawremake::GradientPenTrackerConfig tracker_config;
    bool has_paper_corners = false;
    float paper_corners[8]{};

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        try {
            if (arg == "--input" && i + 1 < argc) {
                input_path = argv[++i];
            } else if (arg == "--seeds" && i + 1 < argc) {
                seeds_path = argv[++i];
            } else if (arg == "--output" && i + 1 < argc) {
                output_path = argv[++i];
            } else if (arg == "--horizon" && i + 1 < argc) {
                horizon = parseInt(argv[++i], "--horizon");
            } else if (arg == "--patch" && i + 1 < argc) {
                tracker_config.patch_px = parseInt(argv[++i], "--patch");
            } else if (arg == "--max-residual" && i + 1 < argc) {
                tracker_config.max_lk_residual = std::stof(argv[++i]);
            } else if (arg == "--no-axis") {
                tracker_config.axis_gate_enabled = false;
            } else if (arg == "--fixed-template") {
                tracker_config.update_template = false;
            } else if (arg == "--paper-corners" && i + 8 < argc) {
                has_paper_corners = true;
                for (int corner = 0; corner < 8; ++corner) {
                    paper_corners[corner] = std::stof(argv[++i]);
                }
            } else if (arg == "--help") {
                printUsage(argv[0]);
                return 0;
            } else {
                printUsage(argv[0]);
                return 2;
            }
        } catch (const std::exception& error) {
            std::cerr << "erro: " << error.what() << '\n';
            return 2;
        }
    }

    if (input_path.empty() || seeds_path.empty() || output_path.empty() || !has_paper_corners || horizon <= 0) {
        printUsage(argv[0]);
        return 2;
    }

    try {
        const auto seeds = readSeeds(seeds_path);
        if (seeds.empty()) {
            throw std::runtime_error("arquivo de seeds vazio");
        }
        std::vector<SeedRun> runs;
        runs.reserve(seeds.size());
        for (const auto& seed : seeds) {
            drawremake::GradientPenTrackerConfig config = tracker_config;
            config.seed_sequence = seed.sequence;
            config.seed_tip_image = {seed.x, seed.y};
            runs.push_back(SeedRun{seed, std::make_unique<drawremake::GradientPenTracker>(config)});
        }

        drawremake::PaperTrackerConfig paper_config;
        drawremake::Quad corners{};
        for (int corner = 0; corner < 4; ++corner) {
            corners[corner] = {paper_corners[corner * 2], paper_corners[corner * 2 + 1]};
        }
        paper_config.fixed_corners_normalized = corners;
        drawremake::PaperTracker paper_tracker(paper_config);
        drawremake::VideoFileFrameSource source(input_path);
        std::ofstream output(output_path);
        if (!output) {
            throw std::runtime_error("não foi possível abrir saída: " + output_path);
        }

        const std::uint64_t last_seed = seeds.back().sequence;
        const std::uint64_t last_needed = last_seed + static_cast<std::uint64_t>(horizon);
        std::size_t unfinished = runs.size();
        while (unfinished > 0) {
            const auto frame = source.next();
            if (!frame.has_value() || frame->sequence > last_needed) {
                break;
            }
            const auto paper = paper_tracker.update(*frame);
            for (auto& run : runs) {
                if (run.finished || frame->sequence < run.seed.sequence ||
                    frame->sequence >= run.seed.sequence + static_cast<std::uint64_t>(horizon)) {
                    continue;
                }
                const auto start = std::chrono::steady_clock::now();
                const auto observation = run.tracker->update(*frame, paper);
                const auto end = std::chrono::steady_clock::now();
                run.update_ns.push_back(static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()));
                writeTrack(output, run, observation);
                if (observation.tip_visible && observation.status == drawremake::PenTrackingState::Tracking) {
                    ++run.frames_tracked;
                }
                if (observation.status == drawremake::PenTrackingState::Lost) {
                    run.first_loss = frame->sequence;
                    run.finished = true;
                    --unfinished;
                } else if (frame->sequence + 1 >= run.seed.sequence + static_cast<std::uint64_t>(horizon)) {
                    run.finished = true;
                    --unfinished;
                }
            }
        }
        for (const auto& run : runs) {
            writeSummary(output, run);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "erro: " << error.what() << '\n';
        return 1;
    }
}
