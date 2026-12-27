#include "assets.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace nr {
namespace {
constexpr double pi = 3.141592653589793;
constexpr double cell_size = 60;

class Reader {
    const uint8_t *data;
    size_t remaining;
public:
    Reader(const uint8_t *bytes, size_t size) : data(bytes), remaining(size) {
        if (!data) throw std::invalid_argument("Missing asset");
    }
    uint8_t byte() {
        if (!remaining) throw std::invalid_argument("Truncated asset");
        --remaining;
        return *data++;
    }
    uint32_t word() {
        uint32_t value = 0;
        for (int i = 0; i < 4; ++i) value = (value << 8) | byte();
        return value;
    }
    double coordinate() {
        auto bits = word();
        int32_t value;
        std::memcpy(&value, &bits, sizeof value);
        return value / 1e7;
    }
    std::vector<float> floats(size_t count) {
        std::vector<float> values(count);
        for (auto &value : values) {
            uint32_t bits = word();
            std::memcpy(&value, &bits, sizeof value);
            if (!std::isfinite(value)) throw std::invalid_argument("Non-finite model weight");
        }
        return values;
    }
    void finish() const {
        if (remaining) throw std::invalid_argument("Trailing asset data");
    }
    bool has_more() const { return remaining != 0; }
};

int cell(double metres) { return static_cast<int>(std::floor(metres / cell_size)); }
uint64_t key(int x, int y) { return (uint64_t(uint32_t(x)) << 32) | uint32_t(y); }
double wrap(double a) { return std::remainder(a, 2 * pi); }
}

void Model::Conv::apply(const Buffer &input, Buffer &output, bool relu) const {
    for (int o = 0; o < width; ++o) {
        auto &row = output[o];
        row.fill(biases[o]);
        for (int i = 0; i < channels; ++i) {
            const float *weights_for_input = &weights[(o * channels + i) * kernel];
            for (int k = 0; k < kernel; ++k) {
                const int shift = (k - kernel / 2) * dilation;
                const float weight = weights_for_input[k];
                for (int t = std::max(0, -shift); t < std::min(window, window - shift); ++t)
                    row[t] += weight * input[i][t + shift];
            }
        }
        if (relu) for (auto &value : row) value = std::max(0.0f, value);
    }
}

double Model::Head::apply(const std::array<float, width> &input) const {
    float result = final_bias;
    for (int i = 0; i < 16; ++i) {
        float value = biases[i];
        for (int j = 0; j < width; ++j) value += weights[i * width + j] * input[j];
        result += std::max(0.0f, value) * final_weights[i];
    }
    return result;
}

void Model::load(const uint8_t *bytes, size_t size) {
    Reader in(bytes, size);
    uint32_t format = in.word();
    if (format != 0x4e565431 && format != 0x4e565432) throw std::invalid_argument("Expected NVT1 or NVT2 model");
    const std::array<int, 7> channels{6, 32, 6, 32, 32, 32, 32};
    const std::array<int, 7> dilations{1, 1, 1, 2, 2, 4, 4};
    for (size_t i = 0; i < conv.size(); ++i) {
        auto &layer = conv[i];
        layer.channels = channels[i];
        layer.dilation = dilations[i];
        layer.kernel = i == 2 ? 1 : 3;
        int stride = layer.channels * layer.kernel;
        layer.weights = in.floats(width * stride);
        layer.biases = in.floats(width);
        if (i == 2) continue;
        auto scale = in.floats(width), shift = in.floats(width);
        auto mean = in.floats(width), var = in.floats(width);
        for (int o = 0; o < width; ++o) {
            if (var[o] < 0) throw std::invalid_argument("Invalid normalization variance");
            float gain = scale[o] / std::sqrt(var[o] + 1e-5);
            layer.biases[o] = (layer.biases[o] - mean[o]) * gain + shift[o];
            for (int j = o * stride; j < (o + 1) * stride; ++j) layer.weights[j] *= gain;
        }
    }
    auto read_head = [&in](Head *head) {
        head->weights = in.floats(width * 16);
        head->biases = in.floats(16);
        head->final_weights = in.floats(16);
        head->final_bias = in.floats(1)[0];
    };
    read_head(&speed);
    read_head(&variance);
    if (format == 0x4e565432) {
        read_head(&acceleration);
        if (in.has_more()) read_head(&stationary);
    }
    in.finish();
}

std::array<double, 4> Model::predict(const Sequence &input, size_t oldest) {
    for (size_t t = 0; t < window; ++t)
        for (size_t channel = 0; channel < 6; ++channel) c[channel][t] = input[(oldest + t) % window][channel];
    conv[0].apply(c, a, true);
    conv[1].apply(a, b, true);
    conv[2].apply(c, a, false);
    for (int i = 0; i < width; ++i) for (int t = 0; t < window; ++t) b[i][t] += a[i][t];
    conv[3].apply(b, a, true);
    conv[4].apply(a, c, true);
    for (int i = 0; i < width; ++i) for (int t = 0; t < window; ++t) c[i][t] += b[i][t];
    conv[5].apply(c, a, true);
    conv[6].apply(a, b, true);
    std::array<float, width> pooled{};
    for (int i = 0; i < width; ++i) {
        for (int t = 0; t < window; ++t) pooled[i] += c[i][t] + b[i][t];
        pooled[i] /= window;
    }
    double raw = speed.apply(pooled);
    double unavailable = std::numeric_limits<double>::quiet_NaN();
    return {std::max(0.0, raw) + std::log1p(std::exp(-std::abs(raw))),
            std::max(-4.6, std::min(3.2, variance.apply(pooled))),
            acceleration.weights.empty() ? unavailable : acceleration.apply(pooled),
            stationary.weights.empty() ? unavailable : 1/(1+std::exp(-stationary.apply(pooled)))};
}

void Roads::load(const uint8_t *bytes, size_t size) {
    Reader in(bytes, size);
    if (in.word() != 0x4e565231) throw std::invalid_argument("Expected NVR1 map");
    auto count = in.word();
    if (!count || count > 60000) throw std::invalid_argument("Invalid segment count");
    edges.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        double lat1 = in.coordinate(), lon1 = in.coordinate(), lat2 = in.coordinate(), lon2 = in.coordinate();
        auto direction = in.byte();
        if (std::abs(lat1) >= 90 || std::abs(lat2) >= 90 || std::abs(lon1) > 180 || std::abs(lon2) > 180 || direction > 1)
            throw std::invalid_argument("Invalid road segment");
        if (!i) {
            latitude = lat1;
            longitude = lon1;
            east_scale = metres_per_degree * std::cos(latitude * pi / 180);
        }
        Edge edge{std::remainder(lon1 - longitude, 360.0) * east_scale, (lat1 - latitude) * metres_per_degree,
                  std::remainder(lon2 - longitude, 360.0) * east_scale, (lat2 - latitude) * metres_per_degree,
                  direction != 0};
        edges.push_back(edge);
        int x1 = cell(std::min(edge.ax, edge.bx)), x2 = cell(std::max(edge.ax, edge.bx));
        int y1 = cell(std::min(edge.ay, edge.by)), y2 = cell(std::max(edge.ay, edge.by));
        if (int64_t(x2 - x1 + 1) * (y2 - y1 + 1) > 24) {
            if (long_edges.size() == 1024) throw std::invalid_argument("Too many long segments for local map");
            long_edges.push_back(i);
        } else {
            for (int x = x1; x <= x2; ++x) for (int y = y1; y <= y2; ++y) cells[key(x, y)].push_back(i);
        }
    }
    in.finish();
}

bool Roads::match(double lat, double lon, double heading, double speed_mps, Match &out) {
    if (edges.empty()) return false;
    constexpr double radius = 30;
    double x = std::remainder(lon - longitude, 360.0) * east_scale, y = (lat - latitude) * metres_per_degree;
    double travel = std::hypot(x - prev_x, y - prev_y);
    std::array<Candidate, 8> current{};
    size_t count = 0;
    auto consider = [&](size_t index) {
        for (size_t i = 0; i < count; ++i) if (current[i].index == index) return;
        const auto &e = edges[index];
        double dx = e.bx - e.ax, dy = e.by - e.ay, span = dx * dx + dy * dy;
        if (span < .01) return;
        double s = std::max(0.0, std::min(1.0, ((x - e.ax) * dx + (y - e.ay) * dy) / span));
        double ex = e.ax + s * dx, ey = e.ay + s * dy;
        double dist = std::hypot(ex - x, ey - y);
        if (dist > radius) return;
        double road_heading = std::atan2(dx,dy);
        double angle = std::abs(wrap(road_heading - heading));
        if (!e.one_way && angle > pi/2) {
            angle = pi-angle;
            road_heading = wrap(road_heading+pi);
        }
        if (speed_mps > 2 && angle > 1.05) return;
        double transition = 0;
        if (previous_size) {
            transition = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < previous_size; ++i) {
                const auto &p = previous[i];
                const auto &old = edges[p.index];
                auto near = [](double a, double b, double c, double d) { return std::hypot(a - c, b - d) < .5; };
                bool connected = p.index == index || near(old.bx, old.by, e.ax, e.ay)
                    || (!old.one_way && near(old.ax, old.ay, e.ax, e.ay))
                    || (!e.one_way && near(old.bx, old.by, e.bx, e.by))
                    || (!old.one_way && !e.one_way && near(old.ax, old.ay, e.bx, e.by));
                double cost = .8 * p.score + std::abs(std::hypot(ex - p.x, ey - p.y) - travel) / 5;
                transition = std::min(transition, cost + (connected ? 0 : 4));
            }
        }
        double score = dist * dist / 128 + (speed_mps > 2 ? angle * angle * 4 : 0) + transition;
        size_t i = 0;
        while (i < count && current[i].score <= score) ++i;
        if (i == current.size()) return;
        if (count < current.size()) ++count;
        for (size_t j = count - 1; j > i; --j) current[j] = current[j - 1];
        current[i] = {index, ex, ey, dist, score, road_heading};
    };
    for (int i = cell(x - radius); i <= cell(x + radius); ++i)
        for (int j = cell(y - radius); j <= cell(y + radius); ++j) {
            auto bucket = cells.find(key(i, j));
            if (bucket != cells.end()) for (auto index : bucket->second) consider(index);
        }
    for (auto index : long_edges) consider(index);
    previous_size = count;
    if (!count) return false;
    prev_x = x;
    prev_y = y;
    double second = 6;
    for (size_t i = 1; i < count; ++i) {
        if (std::hypot(current[i].x - current[0].x, current[i].y - current[0].y) > 3) {
            second = current[i].score - current[0].score;
            break;
        }
    }
    out = {(current[0].x - x) * std::cos(lat * pi / 180) / std::cos(latitude * pi / 180),
           current[0].y - y, current[0].distance, (1 - std::exp(-second)) * (1 - current[0].distance / radius),
           current[0].heading};
    for (size_t i = count; i-- > 0;) current[i].score -= current[0].score;
    previous = current;
    return out.confidence > .40;
}
}
