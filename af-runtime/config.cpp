#include "config.hpp"

#include <fstream>
#include <stdexcept>
#include <vector>

namespace {
constexpr std::streamoff maxFileBytes = 65536;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

class Reader {
public:
    explicit Reader(const std::vector<unsigned char>& bytes) : bytes_(bytes) {}
    std::uint32_t get(unsigned count) {
        require(count <= bytes_.size() - offset_, "truncated configuration");
        std::uint32_t value = 0;
        for (unsigned i = 0; i < count; ++i)
            value |= std::uint32_t(bytes_[offset_++]) << (8 * i);
        return value;
    }
    bool done() const { return offset_ == bytes_.size(); }

private:
    const std::vector<unsigned char>& bytes_;
    std::size_t offset_ = 0;
};

std::uint32_t checksum(const std::vector<unsigned char>& bytes) {
    std::uint32_t crc = 0xffffffff;
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        crc ^= (i >= 16 && i < 20) ? 0 : bytes[i];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0);
    }
    return ~crc;
}
}  // namespace

af::Config loadConfig(const char* path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    require(bool(input), "cannot open configuration");
    auto length = input.tellg();
    require(length >= 24 && length <= maxFileBytes, "invalid configuration size");
    std::vector<unsigned char> bytes(static_cast<std::size_t>(length));
    input.seekg(0);
    require(bool(input.read(reinterpret_cast<char*>(bytes.data()), length)), "cannot read configuration");
    Reader reader(bytes);
    require(reader.get(4) == 0x46434641u, "invalid magic");
    const auto major = reader.get(2);
    const auto minor = reader.get(2);
    const auto headerBytes = reader.get(2);
    require(major == 1 && minor <= 1 && headerBytes == 24, "unsupported version");
    const auto flags = reader.get(2);
    require(flags <= 1, "unknown flags");
    require(reader.get(4) == bytes.size(), "file length mismatch");
    require(reader.get(4) == checksum(bytes), "CRC mismatch");
    reader.get(4); // revision

    af::Config c{};
    const auto roiCount = minor == 0 ? 3u : reader.get(2);
    require(roiCount >= 1 && roiCount <= af::maxRois, "invalid ROI count");
    c.lanes.resize(roiCount);
    c.weighted = flags == 1;
    c.width = reader.get(2);
    c.height = reader.get(2);
    c.x = reader.get(2);
    c.y = reader.get(2);
    c.cellWidth = reader.get(2);
    c.cellHeight = reader.get(2);
    c.columns = reader.get(2);
    c.rows = reader.get(2);
    c.rowStep = reader.get(2);
    require(c.width <= 4096 && c.height <= 4096 && c.x >= 2 && c.x % 2 == 0 &&
                c.y >= 2 && c.y % 2 == 0 && c.cellWidth >= 32 && c.cellWidth <= 512 &&
                c.cellWidth % 2 == 0 && c.cellHeight >= 2 && c.cellHeight <= 256 &&
                c.cellHeight % 2 == 0 && c.columns >= 2 && c.columns <= 36 &&
                c.rows >= 1 && c.rows <= 128 && c.rowStep >= 2 && c.rowStep <= 32 &&
                c.rowStep % 2 == 0 && c.x + c.columns * c.cellWidth <= c.width - 2 &&
                c.y + c.rows * c.cellHeight <= c.height - 2,
            "invalid HFV grid");
    // Conservative demo profile. The hardware-only packet stride requires validation.
    require(c.cells() <= 768, "grid exceeds demo buffer budget");
    c.minimum = reader.get(2);
    c.maximum = reader.get(2);
    c.step = reader.get(2);
    c.fallback = reader.get(2);
    c.coarse = reader.get(2);
    c.fine = reader.get(2);
    c.burst = reader.get(2);
    c.settleMs = reader.get(2);
    c.timeoutMs = reader.get(2);
    require(c.minimum < c.maximum && c.step > 0 && c.fine >= c.step &&
                c.coarse > c.fine && c.fallback >= c.minimum && c.fallback <= c.maximum &&
                (c.maximum - c.minimum) % c.step == 0 && (c.fallback - c.minimum) % c.step == 0 &&
                c.coarse % c.step == 0 && c.fine % c.step == 0 &&
                4 + (c.maximum - c.minimum) / c.coarse + 2 * c.coarse / c.fine <=
                    static_cast<int>(af::maxPositions) &&
                c.burst >= 3 && c.burst <= af::maxBurst && c.burst % 2 == 1 &&
                c.timeoutMs > c.settleMs,
            "invalid lens or search profile");

    for (auto& lane : c.lanes) {
        lane.priority = reader.get(2) / 65535.0;
        lane.floor = reader.get(2) / 65535.0;
        lane.reference = reader.get(4) / 1000.0;
        const auto count = reader.get(2);
        require(lane.priority > 0 && lane.reference > 0 && count > 0 && count <= c.cells(),
                "invalid ROI profile");
        lane.weights.reserve(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto index = reader.get(2);
            const auto fraction = reader.get(2);
            require(index < c.cells() && fraction > 0 &&
                        (lane.weights.empty() || index > lane.weights.back().index),
                    "invalid paxel weight");
            lane.weights.push_back({static_cast<std::uint16_t>(index),
                                    static_cast<std::uint16_t>(fraction)});
        }
    }
    require(reader.done(), "trailing configuration bytes");
    return c;
}
