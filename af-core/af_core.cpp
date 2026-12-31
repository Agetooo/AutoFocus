#include "af_core.hpp"

#include <algorithm>
#include <cmath>

namespace af {
void Core::request(int position) {
    position_ = position;
    received_ = 0;
    state_ = State::move;
}

void Core::start(std::uint64_t now) {
    started_ = now;
    sequence_ = staleFrames_ = candidateCount_ = 0;
    finePass_ = verifying_ = false;
    best_ = -1;
    result_ = {};
    request(config_.minimum);
}

void Core::moved(std::uint64_t now, std::uint64_t moveEpoch, bool ok) {
    tick(now);
    if (state_ != State::move)
        return;
    movedAt_ = now;
    moveEpoch_ = moveEpoch;
    state_ = ok ? State::settle : State::error;
}

void Core::tick(std::uint64_t now) {
    if (state_ != State::move && state_ != State::settle && state_ != State::frame)
        return;
    if (now - started_ >= config_.timeoutMs)
        state_ = State::timeout;
    else if (state_ == State::settle && now - movedAt_ >= config_.settleMs)
        state_ = State::frame;
}

bool Core::meetsFloor(const Scores& scores) const {
    for (std::size_t lane = 0; lane < config_.lanes.size(); ++lane)
        if (scores[lane] < config_.lanes[lane].floor)
            return false;
    return true;
}

double Core::objective(const Scores& scores) const {
    if (!config_.weighted)
        return *std::min_element(scores.begin(), scores.begin() + config_.lanes.size());
    double total = 0;
    for (std::size_t lane = 0; lane < config_.lanes.size(); ++lane)
        total += scores[lane] * config_.lanes[lane].priority;
    return total;
}

void Core::accept(const Frame& frame, std::uint64_t now) {
    tick(now);
    if (state_ != State::frame)
        return;
    if (frame.moveEpoch != moveEpoch_ || frame.sequence <= sequence_ ||
        frame.captureMs < movedAt_ || frame.captureMs - movedAt_ < config_.settleMs ||
        frame.captureMs > now) {
        ++staleFrames_;
        return;
    }
    if (!frame.data || frame.size != config_.cells()) {
        state_ = State::error;
        return;
    }
    sequence_ = frame.sequence;
    Scores scores{};
    for (std::size_t lane = 0; lane < config_.lanes.size(); ++lane) {
        const auto& roi = config_.lanes[lane];
        double sum = 0, used = 0;
        for (auto weight : roi.weights) {
            auto sample = frame.data[weight.index];
            if (!sample.samples || !std::isfinite(sample.fv) || sample.fv < 0)
                return;
            sum += double(weight.fraction) * sample.fv;
            used += double(weight.fraction) * sample.samples;
        }
        scores[lane] = std::min(1.0, sum / used / roi.reference);
    }
    burst_[received_++] = scores;
    if (received_ == config_.burst)
        completeBurst();
}

void Core::completeBurst() {
    for (std::size_t lane = 0; lane < config_.lanes.size(); ++lane) {
        std::array<double, maxBurst> values{};
        for (unsigned i = 0; i < received_; ++i)
            values[i] = burst_[i][lane];
        std::sort(values.begin(), values.begin() + received_);
        result_[lane] = values[received_ / 2];
    }
    if (verifying_) {
        bool stable = meetsFloor(result_);
        for (std::size_t lane = 0; lane < config_.lanes.size(); ++lane)
            stable = stable && std::abs(result_[lane] - candidates_[best_].scores[lane]) <= 0.08;
        state_ = stable ? State::locked : State::insufficient;
        return;
    }
    if (candidateCount_ == candidates_.size()) {
        state_ = State::error;
        return;
    }
    candidates_[candidateCount_++] = {position_, result_};
    const int end = finePass_ ? fineEnd_ : config_.maximum;
    if (position_ < end) {
        request(std::min(end, position_ + (finePass_ ? config_.fine : config_.coarse)));
        return;
    }

    // Luôn ưu tiên ứng viên đạt tất cả ngưỡng trước khi xếp theo hàm mục tiêu.
    best_ = 0;
    for (std::size_t i = 1; i < candidateCount_; ++i) {
        const auto& a = candidates_[i].scores;
        const auto& b = candidates_[best_].scores;
        if (meetsFloor(a) > meetsFloor(b) ||
            (meetsFloor(a) == meetsFloor(b) && objective(a) > objective(b)))
            best_ = static_cast<int>(i);
    }
    if (!finePass_) {
        finePass_ = true;
        const int center = candidates_[best_].position;
        fineEnd_ = std::min(config_.maximum, center + config_.coarse);
        request(std::max(config_.minimum, center - config_.coarse));
    } else if (meetsFloor(candidates_[best_].scores)) {
        verifying_ = true;
        request(candidates_[best_].position);
    } else {
        state_ = State::insufficient;
    }
}
}  // namespace af
