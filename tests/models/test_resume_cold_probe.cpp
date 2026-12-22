// mean_abs_error (models/resume_cold_probe.h), which the resume gates compare with a bound: a NaN or an infinity in any
// input, a missing value or no value at all is an error naming the measurement, never a mean that passes (RX-1447).

#include "models/resume_cold_probe.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

bool refused(const std::vector<float>& values, const std::vector<float>& exact, std::size_t stride) {
    try {
        (void)infernix::test::mean_abs_error(values, exact, stride, "theme, resumed");
    } catch (const std::runtime_error& error) { return std::string(error.what()).starts_with("theme, resumed: "); }
    return false;
}

} // namespace

int main() {
    const std::vector<float> exact{-1.0F, -2.0F, -3.0F, -4.0F};
    check(infernix::test::mean_abs_error({-1.5F, -2.0F}, exact, 2, "x") == 0.75, "the mean over every second position");
    check(infernix::test::mean_abs_error(exact, exact, 1, "x") == 0.0, "equal values");
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        check(refused({-1.0F, bad}, exact, 1), "a value that is not finite");
        check(refused({-9.0F, bad}, exact, 1), "one beside a value far off");
        check(refused({-1.0F, -2.0F}, {-1.0F, bad}, 1), "an exact value that is not finite");
    }
    check(refused({}, exact, 1), "nothing measured");
    check(refused({-1.0F, -2.0F, -3.0F}, exact, 2), "more values than exact ones");
    if (failures == 0) { std::cout << "PASS resume probe errors\n"; }
    return failures == 0 ? 0 : 1;
}
