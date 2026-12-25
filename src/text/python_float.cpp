#include "text/python_float.h"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string_view>

namespace infernix::text {

std::string python_float(double value) {
    if (std::isnan(value)) { return "NaN"; }
    if (std::isinf(value)) { return value > 0 ? "Infinity" : "-Infinity"; }
    // The shortest round-trip digits d1.d2d3...e±E (to_chars' shortest scientific form, as repr's).
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value, std::chars_format::scientific);
    const std::string_view sci(buffer, static_cast<std::size_t>(result.ptr - buffer));
    const bool negative     = sci.front() == '-';
    const std::size_t e_pos = sci.find('e');
    std::string digits;
    for (std::size_t k = negative ? 1 : 0; k < e_pos; ++k) {
        if (sci[k] != '.') { digits.push_back(sci[k]); }
    }
    int exponent = 0;
    std::from_chars(sci.data() + e_pos + (sci[e_pos + 1] == '+' ? 2 : 1), sci.data() + sci.size(), exponent);
    // Python's repr: decpt is the decimal point's place after the first digit's (value = 0.d1d2... x 10^decpt).
    const int decpt = exponent + 1;
    const int n     = static_cast<int>(digits.size());
    std::string out = negative ? "-" : "";
    if (decpt <= -4 || decpt > 16) {
        out += digits.substr(0, 1);
        if (n > 1) {
            out.push_back('.');
            out += digits.substr(1);
        }
        char e[16];
        std::snprintf(e, sizeof e, "e%c%02d", exponent < 0 ? '-' : '+', exponent < 0 ? -exponent : exponent);
        out += e;
    } else if (decpt <= 0) {
        out += "0.";
        out.append(static_cast<std::size_t>(-decpt), '0');
        out += digits;
    } else if (decpt >= n) {
        out += digits;
        out.append(static_cast<std::size_t>(decpt - n), '0');
        out += ".0";
    } else {
        out += digits.substr(0, static_cast<std::size_t>(decpt));
        out.push_back('.');
        out += digits.substr(static_cast<std::size_t>(decpt));
    }
    return out;
}

} // namespace infernix::text
