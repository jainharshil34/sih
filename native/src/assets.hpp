#pragma once
#include <array>
#include <cstdint>
#include <cstddef>
#include <unordered_map>
#include <vector>

namespace nr {
constexpr int window = 20, width = 32;
constexpr double metres_per_degree = 111319.49079327358;
using Frame = std::array<float, 6>;
using Sequence = std::array<Frame, window>;

class Model {
    using Buffer = std::array<std::array<float, window>, width>;
    struct Conv {
        int channels{}, kernel{}, dilation{};
        std::vector<float> weights, biases;
        void apply(const Buffer &input, Buffer &output, bool relu) const;
    };
    struct Head {
        std::vector<float> weights, biases, final_weights;
        float final_bias{};
        double apply(const std::array<float, width> &input) const;
    };
    std::array<Conv, 7> conv;
    Head speed, variance, acceleration, stationary;
    Buffer a{}, b{}, c{};

public:
    void load(const uint8_t *bytes, size_t size);
    bool loaded() const { return !speed.weights.empty(); }
    std::array<double, 4> predict(const Sequence &input, size_t oldest);
};

struct Match {
    double east{}, north{}, distance{}, confidence{}, heading{};
};

class Roads {
    struct Edge { double ax, ay, bx, by; bool one_way; };
    struct Candidate { size_t index; double x, y, distance, score, heading; };
    std::vector<Edge> edges;
    std::unordered_map<uint64_t, std::vector<size_t>> cells;
    std::vector<size_t> long_edges;
    std::array<Candidate, 8> previous{};
    size_t previous_size{};
    double latitude{}, longitude{}, east_scale{}, prev_x{}, prev_y{};

public:
    void load(const uint8_t *bytes, size_t size);
    bool match(double lat, double lon, double heading, double speed, Match &out);
    void reset() { previous_size = 0; }
};
}
