// The switch table (core/temporary_switches.h) as Engine starts see it through describe():
// - INFERNIX_TMP_CONTINUING_PROMPT: a malformed value fails a Qwen-family start instead of the first offloaded
//   prompt pass, and a fraction in (0, 1] is read as given (unset: 0).
// - Mistral 5 Nano's list names the offload switches its Program reads, and a malformed offload value fails its
//   start and a Qwen family's.
// - Inkling 2's list leaves all of these out, whatever their values.
// The CTest entries set the variables; the argument is "malformed", "offload-malformed" or the fraction expected.

#include "core/temporary_switches.h"

#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    namespace switches = infernix::temporary_switches;
    if (argc != 2) {
        std::cerr << "usage: infernix_temporary_switches_test malformed|offload-malformed|<expected fraction>\n";
        return 2;
    }
    const std::string expected = argv[1];
    // Inkling 2's startup line lists the switches that act on it (the decode graphs' edge census), not the
    // offloaded-expert ones, and an offload switch's value, malformed or not, does not fail its start.
    try {
        const std::string inkling = switches::describe(switches::Scope::Inkling2);
        if (inkling.find("INFERNIX_TMP_GRAPH_EDGES=") == std::string::npos ||
            inkling.find("INFERNIX_TMP_CONTINUING_PROMPT") != std::string::npos ||
            inkling.find("INFERNIX_TMP_LINK_SHARE") != std::string::npos ||
            inkling.find("INFERNIX_TMP_GW_SHAPE") != std::string::npos) {
            std::cerr << "Inkling 2's switches listed wrongly: " << inkling << '\n';
            return 1;
        }
    } catch (const std::invalid_argument& error) {
        std::cerr << "describe(Inkling2) refused an offload switch's value: " << error.what() << '\n';
        return 1;
    }
    if (expected == "offload-malformed") {
        for (const auto scope : {switches::Scope::Mistral5, switches::Scope::All}) {
            try {
                const std::string listed = switches::describe(scope);
                std::cerr << "describe() accepted a malformed offload switch: " << listed << '\n';
                return 1;
            } catch (const std::invalid_argument&) {}
        }
        std::cout << "PASS temporary switches\n";
        return 0;
    }
    // Nano's start reads no continuing-turn fraction and no staging slot count.
    const std::string nano = switches::describe(switches::Scope::Mistral5);
    for (const char* name : {"INFERNIX_TMP_LINK_SHARE=", "INFERNIX_TMP_CPU_PLACEMENT=", "INFERNIX_TMP_ROUTE_PROTECT=",
                             "INFERNIX_TMP_REPLAY_BENCH=", "INFERNIX_TMP_SSD_MBPS="}) {
        if (nano.find(name) == std::string::npos) {
            std::cerr << "Mistral 5 Nano's switches lack " << name << ": " << nano << '\n';
            return 1;
        }
    }
    if (nano.find("INFERNIX_TMP_STAGING_SLOTS") != std::string::npos ||
        nano.find("INFERNIX_TMP_CONTINUING_PROMPT") != std::string::npos) {
        std::cerr << "Mistral 5 Nano lists a switch it does not read: " << nano << '\n';
        return 1;
    }
    try {
        (void)switches::describe(switches::Scope::All);
    } catch (const std::invalid_argument& error) {
        if (expected == "malformed") { return 0; }
        std::cerr << "describe() refused a valid INFERNIX_TMP_CONTINUING_PROMPT: " << error.what() << '\n';
        return 1;
    }
    if (expected == "malformed") {
        std::cerr << "describe() accepted a malformed INFERNIX_TMP_CONTINUING_PROMPT\n";
        return 1;
    }
    if (switches::continuing_prompt() != std::stod(expected)) {
        std::cerr << "INFERNIX_TMP_CONTINUING_PROMPT read as " << switches::continuing_prompt() << ", expected "
                  << expected << '\n';
        return 1;
    }
    std::cout << "PASS temporary switches\n";
    return 0;
}
