#pragma once
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace silence_arc::infrastructure {

struct WavData {
    uint32_t sample_rate = 0;
    uint16_t num_channels = 0;
    uint16_t bits_per_sample = 0;
    std::vector<float> samples;
};

class WavLoader {
public:
    static bool Load(const std::string& path, WavData& out) {
        std::ifstream f(path, std::ios::binary);
        char h[12];
        if (!f || !f.read(h, 12) || std::string(h, 4) != "RIFF" || std::string(h + 8, 4) != "WAVE") return false;
        out.num_channels = 0;
        out.sample_rate = 0;
        out.bits_per_sample = 0;
        out.samples.clear();
        char ch[8];
        while (f.read(ch, 8)) {
            uint32_t sz = *reinterpret_cast<uint32_t*>(ch + 4);
            std::string id(ch, 4);
            if (id == "fmt " && sz >= 16) {
                char fmt[16];
                if (!f.read(fmt, 16)) return false;
                out.num_channels = *reinterpret_cast<uint16_t*>(fmt + 2);
                out.sample_rate = *reinterpret_cast<uint32_t*>(fmt + 4);
                out.bits_per_sample = *reinterpret_cast<uint16_t*>(fmt + 14);
                if (sz > 16) f.seekg(static_cast<std::streamoff>((sz - 16) + (sz & 1)), std::ios::cur);
            } else if (id == "data") {
                if (out.bits_per_sample != 16 || out.num_channels == 0) return false;
                std::vector<int16_t> raw(sz / 2);
                if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) return false;
                size_t frames = raw.size() / out.num_channels;
                out.samples.resize(frames);
                for (size_t i = 0; i < frames; ++i) {
                    float sum = 0.0f;
                    for (size_t c = 0; c < out.num_channels; ++c) sum += raw[i * out.num_channels + c] / 32768.0f;
                    out.samples[i] = sum / out.num_channels;
                }
                out.num_channels = 1;
                break;
            } else {
                f.seekg(static_cast<std::streamoff>(sz + (sz & 1)), std::ios::cur);
            }
        }
        return out.bits_per_sample == 16 && out.num_channels > 0 && !out.samples.empty();
    }
};

class WavWriter {
public:
    static bool Save(const std::string& path, const WavData& d) {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t dsz = static_cast<uint32_t>(d.samples.size() * 2), fsz = 36 + dsz, fmtsz = 16;
        uint16_t fmt = 1, ba = d.num_channels * 2, bps = 16;
        uint32_t br = d.sample_rate * ba;
        f.write("RIFF", 4); f.write(reinterpret_cast<char*>(&fsz), 4); f.write("WAVEfmt ", 8);
        f.write(reinterpret_cast<char*>(&fmtsz), 4); f.write(reinterpret_cast<char*>(&fmt), 2);
        f.write(reinterpret_cast<const char*>(&d.num_channels), 2); f.write(reinterpret_cast<const char*>(&d.sample_rate), 4);
        f.write(reinterpret_cast<char*>(&br), 4); f.write(reinterpret_cast<char*>(&ba), 2);
        f.write(reinterpret_cast<char*>(&bps), 2); f.write("data", 4); f.write(reinterpret_cast<char*>(&dsz), 4);
        for (float s : d.samples) {
            int16_t v = static_cast<int16_t>(std::clamp(s, -1.0f, 1.0f) * 32767.0f);
            f.write(reinterpret_cast<char*>(&v), 2);
        }
        return true;
    }
};
} // namespace silence_arc::infrastructure
