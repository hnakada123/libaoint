// SPDX-License-Identifier: Apache-2.0

#include "libaoint/configuration.h"

#include "libaoint/config.h"

#include <cctype>
#include <sstream>

namespace libaoint {

namespace {

std::string build_configuration()
{
    static const char symbols[] = "spdfghiklmnoqrtuvwxyz";
    std::string list = "ss";
    auto add = [&list](const std::string& component) { list += ";" + component; };
    auto lower = [](int l) { return symbols[l]; };
    auto upper = [](int l) {
        return static_cast<char>(std::toupper(static_cast<unsigned char>(symbols[l])));
    };
    for (int deriv = 0; deriv <= LIBAOINT_MAX_DERIV_ORDER; ++deriv) {
        const std::string suffix = "_d" + std::to_string(deriv);
        const int lmax = max_am(deriv);
        const int fitmax = max_am_fitting(deriv);
        for (int l = lmax; l >= 0; --l) add("onebody_" + std::string(2, lower(l)) + suffix);
        for (int l = lmax; l >= 0; --l) add("eri_" + std::string(4, lower(l)) + suffix);
        // 3-centre: every orbital / fitting combination within the limits
        for (const bool general : {true, false}) {
            for (int fit = fitmax; fit >= 0; --fit) {
                for (int l = lmax; l >= 0; --l) {
                    add("eri_" + std::string(2, lower(l)) +
                        std::string(1, general ? upper(fit) : lower(fit)) + suffix);
                }
            }
        }
        for (int fit = fitmax; fit >= 0; --fit) add("eri_" + std::string(2, upper(fit)) + suffix);
        for (int fit = fitmax; fit >= 0; --fit) add("eri_" + std::string(2, lower(fit)) + suffix);
    }
    return list;
}

}  // namespace

std::string configuration_accessor()
{
    static const std::string configuration = build_configuration();
    return configuration;
}

bool supports(std::string component)
{
    std::istringstream components(configuration_accessor());
    for (std::string c; std::getline(components, c, ';');) {
        if (c == component) return true;
    }
    return false;
}

}  // namespace libaoint
