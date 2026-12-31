#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace af {
constexpr std::size_t maxRois = 8;
constexpr std::size_t maxBurst = 9;
constexpr std::size_t maxPositions = 1024;

struct Weight {
    std::uint16_t index, fraction;
};
struct Lane {
    double priority, floor, reference;
    std::vector<Weight> weights;
};
struct Config {
    int width, height, x, y, cellWidth, cellHeight, columns, rows, rowStep;
    int minimum, maximum, step, fallback, coarse, fine;
    unsigned burst, settleMs, timeoutMs;
    bool weighted;
    std::vector<Lane> lanes;
    std::size_t cells() const { return static_cast<std::size_t>(columns * rows); }
};
struct Paxel {
    float fv;
    std::uint32_t samples;
};
using Scores = std::array<double, maxRois>;
struct Frame {
    const Paxel* data;
    std::size_t size;
    std::uint64_t sequence, captureMs, moveEpoch;
};
enum class State { move, settle, frame, locked, insufficient, timeout, error };

class Core {
public:
    explicit Core(const Config& config) : config_(config) {}
    void start(std::uint64_t now);
    void moved(std::uint64_t now, std::uint64_t moveEpoch, bool ok);
    void tick(std::uint64_t now);
    void accept(const Frame& frame, std::uint64_t now);
    State state() const { return state_; }
    int position() const { return position_; }
    const Scores& scores() const { return result_; }
    unsigned staleFrames() const { return staleFrames_; }

private:
    bool meetsFloor(const Scores& scores) const;
    double objective(const Scores& scores) const;
    void completeBurst();
    void request(int position);
    const Config& config_;
    State state_ = State::error;
    std::uint64_t started_ = 0, movedAt_ = 0, moveEpoch_ = 0, sequence_ = 0;
    int position_ = 0, fineEnd_ = 0, best_ = -1;
    bool finePass_ = false, verifying_ = false;
    unsigned received_ = 0, staleFrames_ = 0;
    Scores result_{};
    std::array<Scores, maxBurst> burst_{};
    struct Candidate {
        int position;
        Scores scores;
    };
    std::array<Candidate, maxPositions> candidates_{};
    std::size_t candidateCount_ = 0;
};
}  // namespace af
