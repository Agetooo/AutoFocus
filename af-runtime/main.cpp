#include "config.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
class SimulatedCamera {
public:
    explicit SimulatedCamera(const af::Config& config) : config_(config), frame_(config.cells()) {}

    void move(int position) {
        position_ = position;
        ++epoch_;
        ++moves_;
        burstIndex_ = 0;
    }

    af::Frame capture(std::uint64_t now) {
        const double normalized = double(position_ - config_.minimum) /
                                  (config_.maximum - config_.minimum);
        const bool outlier = burstIndex_++ == 1;
        for (std::size_t i = 0; i < frame_.size(); ++i) {
            const int col = static_cast<int>(i % config_.columns);
            const int lane = col * 3 / config_.columns;
            const double peak = 0.25 + lane * 0.25;
            const double delta = (normalized - peak) / 0.24;
            const double score = outlier ? 0.1 : 1.0 / (1.0 + delta * delta);
            frame_[i] = {static_cast<float>(score * 100), 100};
        }
        return {frame_.data(), frame_.size(), ++sequence_, now, epoch_};
    }

    std::uint64_t epoch() const { return epoch_; }
    unsigned moves() const { return moves_; }

private:
    const af::Config& config_;
    std::vector<af::Paxel> frame_;
    int position_ = 0;
    unsigned burstIndex_ = 0, moves_ = 0;
    std::uint64_t epoch_ = 0, sequence_ = 0;
};

int run(const af::Config& config, const char* tracePath) {
    std::ofstream trace;
    if (tracePath) {
        trace.open(tracePath);
        if (!trace)
            throw std::runtime_error("cannot open trace");
        trace << "source,position";
        for (std::size_t i = 0; i < config.lanes.size(); ++i)
            trace << ",q" << i + 1;
        trace << ",elapsed_ms\n";
    }
    SimulatedCamera camera(config);
    af::Core core(config);
    std::uint64_t now = 0;
    core.start(now);
    while (true) {
        switch (core.state()) {
        case af::State::move:
            camera.move(core.position());
            core.moved(now, camera.epoch(), true);
            break;
        case af::State::settle:
            now += config.settleMs;
            core.tick(now);
            break;
        case af::State::frame: {
            now += 16;
            const int measuredPosition = core.position();
            core.accept(camera.capture(now), now);
            if (trace.is_open() && core.state() != af::State::frame &&
                core.state() != af::State::timeout) {
                const auto& q = core.scores();
                trace << "simulated," << measuredPosition;
                for (std::size_t i = 0; i < config.lanes.size(); ++i)
                    trace << ',' << q[i];
                trace << ',' << now << '\n';
            }
            break;
        }
        case af::State::locked: {
            const auto& q = core.scores();
            std::cout << std::fixed << std::setprecision(3) << "SIMULATED LOCK position="
                      << core.position() << " Q=(" << q[0];
            for (std::size_t i = 1; i < config.lanes.size(); ++i)
                std::cout << ',' << q[i];
            std::cout << ") moves=" << camera.moves() << '\n';
            return 0;
        }
        default:
            camera.move(config.fallback);
            std::cout << "SIMULATED "
                      << (core.state() == af::State::timeout ? "TIMEOUT" :
                          core.state() == af::State::insufficient ? "INSUFFICIENT_FOCUS" : "ERROR")
                      << " fallback=" << config.fallback << '\n';
            return 1;
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4 || std::string(argv[1]) != "--simulate") {
        std::cerr << "Usage: af_runtime --simulate CONFIG.afcfg [TRACE.csv]\n";
        return 2;
    }
    try {
        return run(loadConfig(argv[2]), argc == 4 ? argv[3] : nullptr);
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 2;
    }
}
