#include "silence_arc/app_ui.h"
#include <cassert>
#include <cmath>
#include <iostream>

int main() {
    silence_arc::infra::AppUI ui;
    assert(ui.GetState().noise_suppression_enabled);
    assert(!ui.GetState().speaker_denoise_enabled);
    assert(!ui.GetState().monitor_self_enabled);
    ui.UpdateSignalLevels(0.2f, 0.1f, 6.0f);
    assert(std::fabs(ui.GetState().input_level - 0.6f) < 1e-5f);
    assert(std::fabs(ui.GetState().output_level - 0.3f) < 1e-5f);
    assert(std::fabs(ui.GetState().db_reduction - 6.0f) < 1e-5f);
    std::cout << "[PASS] AppUI state tests passed." << std::endl;
    return 0;
}
