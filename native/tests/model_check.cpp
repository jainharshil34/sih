#include "assets.hpp"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

namespace {
uint32_t word(std::istream &input) {
    uint32_t result = 0;
    for (int i = 0; i < 4; ++i) {
        int byte = input.get();
        if (byte < 0) throw std::runtime_error("Incomplete parity file");
        result = (result << 8) | uint32_t(byte);
    }
    return result;
}
float value(std::istream &input) {
    uint32_t bits = word(input);
    float result;
    std::memcpy(&result,&bits,sizeof bits);
    return result;
}
}

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "Usage: navresilient_model_check velocity.bin parity.bin\n";
        return 2;
    }
    try {
        std::ifstream model_file(argv[1], std::ios::binary), vectors(argv[2], std::ios::binary);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(model_file)), std::istreambuf_iterator<char>());
        nr::Model model;
        model.load(bytes.data(),bytes.size());
        uint32_t count = word(vectors);
        if (!count || count > 10000) throw std::runtime_error("Invalid number of parity vectors");
        for (uint32_t i = 0; i < count; ++i) {
            nr::Sequence frames{};
            for (int c = 0; c < 6; ++c) for (auto &frame : frames) frame[c] = value(vectors);
            auto estimated = model.predict(frames,0);
            for (int j = 0; j < 2; ++j)
                if (!(std::abs(estimated[j]-value(vectors)) < 2e-4)) throw std::runtime_error("Native TCN differs from PyTorch");
        }
        std::cout << "Native TCN matched " << count << " PyTorch parity vectors\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
