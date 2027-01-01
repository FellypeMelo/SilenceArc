#pragma once

#include <cstdlib>
#include <iostream>

namespace silence_arc::infra {

inline bool verbose_logging_enabled() {
    static const bool enabled = [] {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
        const char* v = std::getenv("SILENCEARC_VERBOSE");
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return enabled;
}

} // namespace silence_arc::infra

#define SA_LOG_INFO(msg)                                                   \
    do {                                                                   \
        if (::silence_arc::infra::verbose_logging_enabled())               \
            std::cout << msg << std::endl;                                 \
    } while (0)

#define SA_LOG_DEBUG(msg)                                                  \
    do {                                                                   \
        if (::silence_arc::infra::verbose_logging_enabled())               \
            std::cout << "[DEBUG] " << msg << std::endl;                   \
    } while (0)
