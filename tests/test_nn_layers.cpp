#include "silence_arc/df3_net.h"
#include "silence_arc/sycl_engine.h"
#include <cmath>
#include <iostream>
#include <vector>

using silence_arc::infra::SyclEngine;

int main() {
    SyclEngine eng;
    if (!eng.Init()) { std::cerr << "Init failed" << std::endl; return 1; }
    std::vector<float> erb(32, 0.5f), df(96 * 2, 0.1f), mask(32, 0.0f), coefs(960, 0.0f);
    eng.net()->infer_host(erb.data(), df.data(), mask.data(), coefs.data());
    for (float v : mask) if (!std::isfinite(v) || v < 0.0f || v > 1.0f) return 1;
    for (float v : coefs) if (!std::isfinite(v)) return 1;
    std::cout << "[PASS] Df3Net inference verified (fp16=" << eng.is_fp16_active() << ")." << std::endl;
    return 0;
}
