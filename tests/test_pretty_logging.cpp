#include "core/cuda_diagnostics.h"
#include "core/device.h"
#include "media/decode/decode.h"
#include "product/logging/engine_diagnostics.h"
#include "product/logging/logging.h"
#include "product/logging/startup_log.h"
#include "runtime/engine/diagnostics.h"

#include <spdlog/logger.h>

#ifdef _WIN32
#    include <fcntl.h>
#    include <io.h>
#    include <process.h>
#else
#    include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

#ifdef _WIN32
constexpr int STDERR_FILENO = 2;
// Text-mode pipe: the stdio layer emits \r\n for the stderr writes, and _read normalizes it
// back to \n so the captured bytes match the POSIX expectation.
inline int port_pipe(int fds[2])   { return _pipe(fds, 0, _O_TEXT); }
inline int port_dup(int fd)        { return _dup(fd); }
inline int port_dup2(int a, int b) { return _dup2(a, b); }
inline int port_close(int fd)      { return _close(fd); }
inline int port_read(int fd, void* buffer, unsigned long count) {
    return _read(fd, buffer, static_cast<unsigned int>(count));
}
inline int port_pid() { return _getpid(); }
#else
inline int port_pipe(int fds[2])   { return ::pipe(fds); }
inline int port_dup(int fd)        { return ::dup(fd); }
inline int port_dup2(int a, int b) { return ::dup2(a, b); }
inline int port_close(int fd)      { return ::close(fd); }
inline int port_read(int fd, void* buffer, std::size_t count) {
    return static_cast<int>(::read(fd, buffer, count));
}
inline int port_pid() { return static_cast<int>(::getpid()); }
#endif

class StderrCapture {
public:
    StderrCapture() {
        if (port_pipe(pipe_) != 0) { throw std::runtime_error(std::strerror(errno)); }
        saved_ = port_dup(STDERR_FILENO);
        if (saved_ < 0 || port_dup2(pipe_[1], STDERR_FILENO) < 0) {
            throw std::runtime_error(std::strerror(errno));
        }
        port_close(pipe_[1]);
        pipe_[1] = -1;
    }

    ~StderrCapture() {
        if (saved_ >= 0) {
            (void)port_dup2(saved_, STDERR_FILENO);
            port_close(saved_);
        }
        if (pipe_[0] >= 0) { port_close(pipe_[0]); }
    }

    std::string finish() {
        std::fflush(stderr);
        if (port_dup2(saved_, STDERR_FILENO) < 0) {
            throw std::runtime_error(std::strerror(errno));
        }
        port_close(saved_);
        saved_ = -1;

        std::string output;
        std::array<char, 4096> buffer{};
        for (;;) {
            const int count = port_read(pipe_[0], buffer.data(), buffer.size());
            if (count == 0) { break; }
            if (count < 0) {
                if (errno == EINTR) { continue; }
                throw std::runtime_error(std::strerror(errno));
            }
            output.append(buffer.data(), static_cast<std::size_t>(count));
        }
        port_close(pipe_[0]);
        pipe_[0] = -1;
        return output;
    }

private:
    int pipe_[2]{-1, -1};
    int saved_ = -1;
};

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

std::size_t line_count(std::string_view value) {
    return static_cast<std::size_t>(std::count(value.begin(), value.end(), '\n'));
}

std::size_t count_of(std::string_view text, std::string_view needle) {
    std::size_t count = 0;
    for (std::size_t at = text.find(needle); at != std::string_view::npos;
         at = text.find(needle, at + needle.size())) {
        ++count;
    }
    return count;
}

// Serve's console queue while stderr takes no output (a pipe nobody reads): every thread that logs
// keeps returning, an error record waits a bounded time once and not again while the console is
// stalled, --log-file still gets every record, and once stderr takes output again the console
// shows the rest with one warning counting the lines it did not show, debug lines dropped before
// info and no warning or error dropped.
int check_blocked_console() {
    using Clock                     = std::chrono::steady_clock;
    constexpr int kThreads          = 4;
    constexpr int kLinesPerThread   = 3000; // half debug, half info: about 1.4 MB with the prefix
    const std::string padding(64, 'x');
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("infernix-blocked-console-test-" + std::to_string(port_pid()) + ".log");
    std::filesystem::remove(path);

    int pipe_fds[2]{-1, -1};
    if (port_pipe(pipe_fds) != 0) { throw std::runtime_error(std::strerror(errno)); }
    const int saved = port_dup(STDERR_FILENO);
    if (saved < 0 || port_dup2(pipe_fds[1], STDERR_FILENO) < 0) {
        throw std::runtime_error(std::strerror(errno));
    }
    port_close(pipe_fds[1]);

    std::array<Clock::duration, kThreads> slowest{};
    Clock::duration first_error{};
    Clock::duration second_error{};
    std::string file_text;
    std::string console;
    std::thread reader;
    {
        auto logging = std::make_unique<infernix::product::LoggingRuntime>(
            infernix::product::LoggingOptions{
                .logger_name         = "infernix-serve",
                .level               = infernix::product::LogLevel::Debug,
                .color               = infernix::product::LogColorMode::Never,
                .presentation        = infernix::product::LogPresentation::Service,
                .log_file            = path.string(),
                .console_queue_bytes = infernix::product::kServeConsoleQueueBytes});
        {
            const std::shared_ptr<spdlog::logger> logger = logging->logger();
            std::atomic<int> finished{0};
            std::vector<std::thread> threads;
            for (int thread = 0; thread < kThreads; ++thread) {
                threads.emplace_back([&, thread] {
                    for (int line = 0; line < kLinesPerThread; ++line) {
                        const Clock::time_point start = Clock::now();
                        if (line % 2 == 0) {
                            logger->debug("blocked console | thread {} line {} {}", thread, line,
                                          padding);
                        } else {
                            logger->info("blocked console | thread {} line {} {}", thread, line,
                                         padding);
                        }
                        slowest[thread] = std::max(slowest[thread], Clock::now() - start);
                    }
                    ++finished;
                });
            }
            // Nothing reads the pipe: a thread blocked behind it never finishes, so give up loudly
            // rather than hang (its blocked write cannot be joined).
            const Clock::time_point deadline = Clock::now() + std::chrono::seconds(60);
            while (finished.load() < kThreads && Clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            if (finished.load() < kThreads) {
                (void)port_dup2(saved, STDERR_FILENO);
                std::cerr << "a thread that logs stalled behind a stderr that takes no output\n";
                std::_Exit(1);
            }
            for (std::thread& thread : threads) { thread.join(); }
            Clock::time_point start = Clock::now();
            logger->error("blocked console | first error");
            first_error = Clock::now() - start;
            start       = Clock::now();
            logger->error("blocked console | second error");
            second_error = Clock::now() - start;
            logger->warn("blocked console | last warning");
            std::ifstream in(path, std::ios::binary);
            file_text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        // stderr takes output again.
        reader = std::thread([&console, read_fd = pipe_fds[0]] {
            std::array<char, 4096> buffer{};
            for (;;) {
                const int count = port_read(read_fd, buffer.data(), buffer.size());
                if (count <= 0) { break; }
                console.append(buffer.data(), static_cast<std::size_t>(count));
            }
        });
        logging->flush();
        logging.reset();
    }
    (void)port_dup2(saved, STDERR_FILENO);
    port_close(saved);
    reader.join();
    port_close(pipe_fds[0]);
    std::filesystem::remove(path);

    const std::size_t logged = kThreads * kLinesPerThread + 3;
    const std::string notice = "  WARN  console | ";
    std::size_t dropped      = 0;
    for (std::size_t at = console.find(notice); at != std::string::npos;
         at = console.find(notice, at + notice.size())) {
        std::string digits;
        for (std::size_t index = at + notice.size();
             index < console.size() && (std::isdigit(static_cast<unsigned char>(console[index])) ||
                                        console[index] == ',');
             ++index) {
            if (console[index] != ',') { digits.push_back(console[index]); }
        }
        dropped += digits.empty() ? 0 : std::stoull(digits);
    }
    const std::size_t shown       = count_of(console, "blocked console |");
    const std::size_t debug_shown = count_of(console, "DEBUG blocked console |");
    const std::size_t info_shown  = count_of(console, "INFO  blocked console |");
    const auto slowest_call       = *std::max_element(slowest.begin(), slowest.end());

    int failures = 0;
    failures += check(slowest_call < std::chrono::seconds(1),
                      "a record took a second or more to log while stderr took no output");
    failures += check(first_error < std::chrono::seconds(5),
                      "an error record waited unboundedly for a stderr that takes no output");
    failures += check(second_error < std::chrono::milliseconds(300),
                      "an error record waited again for a console already known stalled");
    failures += check(count_of(file_text, "blocked console |") == logged,
                      "--log-file lost records while stderr took no output");
    failures += check(dropped > 0 && console.find("lines not shown: stderr was not taking output") !=
                                         std::string::npos,
                      "the console did not report the lines it dropped");
    failures += check(shown + dropped == logged,
                      "the console's lines and its dropped count do not add up to every record");
    failures += check(debug_shown < info_shown, "the console dropped info lines before debug ones");
    failures += check(console.find("ERROR blocked console | first error\n") != std::string::npos &&
                          console.find("ERROR blocked console | second error\n") !=
                              std::string::npos &&
                          console.find("WARN  blocked console | last warning\n") !=
                              std::string::npos,
                      "the console dropped a warning or an error");
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    // The end-to-end test spawns this mode: a CUDA_CHECK failure must be in the file, and its record
    // on the console behind serve's console queue, before abort.
    if (argc == 3 && std::string(argv[1]) == "--abort-with-log-file") {
        infernix::product::LoggingRuntime logging(
            {.logger_name         = "infernix-serve",
             .color               = infernix::product::LogColorMode::Never,
             .presentation        = infernix::product::LogPresentation::Service,
             .log_file            = argv[2],
             .console_queue_bytes = infernix::product::kServeConsoleQueueBytes});
        infernix::cuda_check(cudaErrorInvalidValue, "cudaInvalid()", "src/x.cu", 42);
        return 0;
    }
    int failures = 0;
    // The direct console (the CLI) and serve's console queue write the same bytes.
    for (const std::size_t queue_bytes :
         {std::size_t{0}, infernix::product::kServeConsoleQueueBytes}) {
        std::string service_output;
        {
            StderrCapture capture;
            {
                infernix::product::LoggingRuntime logging(
                    {.logger_name         = "infernix-serve",
                     .color               = infernix::product::LogColorMode::Auto,
                     .presentation        = infernix::product::LogPresentation::Service,
                     .console_queue_bytes = queue_bytes});
                logging.logger()->info("throughput | sample");
                logging.flush();
            }
            service_output = capture.finish();
        }
        failures += check(
            std::regex_match(
                service_output,
                std::regex(
                    R"(^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}  INFO  throughput \| sample\n$)")),
            "service pretty prefix mismatch");
        failures += check(service_output.find("infernix-serve") == std::string::npos,
                          "service pretty output repeated the executable name");
        failures += check(service_output.find("\x1b[") == std::string::npos,
                          "redirected service output contains ANSI escapes");

        // Always mode on a redirected stderr must still deliver the line (plain),
        // not drop it: the colour sink's WriteConsoleA path silently fails on a
        // non-console handle.
        std::string always_redirect_output;
        {
            StderrCapture capture;
            {
                infernix::product::LoggingRuntime logging(
                    {.logger_name         = "infernix-serve",
                     .color               = infernix::product::LogColorMode::Always,
                     .presentation        = infernix::product::LogPresentation::Service,
                     .console_queue_bytes = queue_bytes});
                logging.logger()->info("throughput | sample");
                logging.flush();
            }
            always_redirect_output = capture.finish();
        }
        failures += check(
            std::regex_match(
                always_redirect_output,
                std::regex(
                    R"(^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}  INFO  throughput \| sample\n$)")),
            "Always mode dropped redirected service output");
        failures += check(always_redirect_output.find("\x1b[") == std::string::npos,
                          "redirected Always output contains ANSI escapes");
    }

    failures += check_blocked_console();

    std::string startup_output;
    {
        StderrCapture capture;
        {
            infernix::product::LoggingRuntime logging(
                {.logger_name  = "infernix-serve",
                 .color        = infernix::product::LogColorMode::Never,
                 .presentation = infernix::product::LogPresentation::Service});
            infernix::product::StartupLogRenderer startup(logging);
            infernix::StartupObserver observer = startup.observer();
            observer.callback({.phase  = infernix::StartupPhase::EngineStartup,
                               .status = infernix::StartupStatus::Begin});
            observer.callback({.phase  = infernix::StartupPhase::CudaInitialize,
                               .status = infernix::StartupStatus::Begin});
            observer.callback({.phase      = infernix::StartupPhase::CudaInitialize,
                               .status     = infernix::StartupStatus::Complete,
                               .elapsed_ns = 1'000'000'000});
            observer.callback({.phase         = infernix::StartupPhase::WeightsMaterialize,
                               .status        = infernix::StartupStatus::Begin,
                               .progress_unit = infernix::StartupProgressUnit::Bytes,
                               .total         = 16ULL << 30});
            observer.callback({.phase         = infernix::StartupPhase::WeightsMaterialize,
                               .status        = infernix::StartupStatus::Complete,
                               .progress_unit = infernix::StartupProgressUnit::Bytes,
                               .current       = 16ULL << 30,
                               .total         = 16ULL << 30,
                               .elapsed_ns    = 2'000'000'000});
            observer.callback({.phase         = infernix::StartupPhase::PrefixCacheLoad,
                               .status        = infernix::StartupStatus::Begin,
                               .progress_unit = infernix::StartupProgressUnit::Bytes,
                               .total         = 24ULL << 30});
            observer.callback({.phase         = infernix::StartupPhase::PrefixCacheLoad,
                               .status        = infernix::StartupStatus::Complete,
                               .progress_unit = infernix::StartupProgressUnit::Bytes,
                               .current       = 24ULL << 30,
                               .total         = 24ULL << 30,
                               .elapsed_ns    = 4'000'000'000});
            for (const std::uint64_t elapsed : {1'000'000'000ULL, 12'300'000'000ULL}) { // the short one ends without a line
                observer.callback({.phase = infernix::StartupPhase::ProgramInitialize, .status = infernix::StartupStatus::Begin});
                observer.callback({.phase      = infernix::StartupPhase::ProgramInitialize,
                                   .status     = infernix::StartupStatus::Complete,
                                   .elapsed_ns = elapsed});
            }
            observer.callback({.phase      = infernix::StartupPhase::EngineStartup,
                               .status     = infernix::StartupStatus::Complete,
                               .elapsed_ns = 3'000'000'000});
            startup.engine_ready({.model_name           = "qwen3.6-27b",
                                  .cuda_sync_mode       = "blocking",
                                  .weight_formats       = {"q4_g64_fp16", "q8_g32_fp16"},
                                  .host_to_device_bytes = 16ULL << 30});
            logging.flush();
        }
        startup_output = capture.finish();
    }
    failures += check(
        line_count(startup_output) == 9 &&
            startup_output.find("starting engine") != std::string::npos &&
            startup_output.find("preparing the model for requests\n") != std::string::npos &&
            startup_output.find("model prepared | 12.3s\n") != std::string::npos &&
            startup_output.find("loading weights | 16.0 GiB") != std::string::npos &&
            startup_output.find("weights ready | 16.0 GiB | 2.0s | 8.00 GiB/s") !=
                std::string::npos &&
            startup_output.find("loading prefix cache | 24.0 GiB") != std::string::npos &&
            startup_output.find("prefix cache read | 24.0 GiB | 4.0s | 6.00 GiB/s") !=
                std::string::npos &&
            startup_output.find("engine ready | qwen3.6-27b | total 3.0s | GPU upload 16.0 GiB\n") !=
                std::string::npos &&
            startup_output.find("CUDA sync") == std::string::npos &&
            startup_output.find("CUDA initialized") == std::string::npos,
        "normal startup pretty output is noisy or incomplete");

    // Engine detail at startup is debug: the CUDA graphs and the pinned host context (a terminal's
    // transient line while they run), the fast paths' names, every temporary switch's value and
    // the CUDA sync mode. Info says whether fast paths run and names the switches that are set; a
    // drafter's weights read as their own phase.
    for (const infernix::product::LogLevel level :
         {infernix::product::LogLevel::Info, infernix::product::LogLevel::Debug}) {
        std::string output;
        {
            StderrCapture capture;
            {
                infernix::product::LoggingRuntime logging(
                    {.logger_name  = "infernix-serve",
                     .level        = level,
                     .color        = infernix::product::LogColorMode::Never,
                     .presentation = infernix::product::LogPresentation::Service});
                infernix::product::StartupLogRenderer startup(logging);
                infernix::StartupObserver observer = startup.observer();
                for (const infernix::StartupPhase phase :
                     {infernix::StartupPhase::HostContextPin,
                      infernix::StartupPhase::CudaGraphPrepare}) {
                    observer.callback({.phase = phase, .status = infernix::StartupStatus::Begin});
                    observer.callback({.phase      = phase,
                                       .status     = infernix::StartupStatus::Complete,
                                       .elapsed_ns = 1'000'000'000});
                }
                observer.callback({.phase         = infernix::StartupPhase::DraftWeightsMaterialize,
                                   .status        = infernix::StartupStatus::Begin,
                                   .progress_unit = infernix::StartupProgressUnit::Bytes,
                                   .total         = 1ULL << 30});
                observer.callback({.phase         = infernix::StartupPhase::DraftWeightsMaterialize,
                                   .status        = infernix::StartupStatus::Complete,
                                   .progress_unit = infernix::StartupProgressUnit::Bytes,
                                   .current       = 1ULL << 30,
                                   .total         = 1ULL << 30,
                                   .elapsed_ns    = 500'000'000});
                infernix::LoadSummary load;
                load.model_name              = "qwen3.8-flash-next";
                load.cuda_sync_mode          = "spin";
                load.fast_path_configuration = "Q8 dense, int8 KV";
                load.fast_paths              = {"q8-sliced-k", "preemption"};
                load.temporary_switches =
                    "INFERNIX_TMP_A=unset | INFERNIX_TMP_B=64 | INFERNIX_TMP_C=unset";
                startup.engine_ready(load);
                // The reproducible route: no fast path and no switch set.
                load.fast_paths          = {};
                load.fast_paths_disabled = true;
                load.request_invariant   = true;
                load.temporary_switches  = "INFERNIX_TMP_A=unset";
                startup.engine_ready(load);
                logging.flush();
            }
            output = capture.finish();
        }
        const bool debug = level == infernix::product::LogLevel::Debug;
        const auto has   = [&output](const char* text) {
            return output.find(text) != std::string::npos;
        };
        failures += check(
            has("loading drafter weights | 1.00 GiB\n") &&
                has("drafter weights ready | 1.00 GiB | 500 ms | 2.00 GiB/s\n") &&
                has("fast paths | on (2) | a request's output can depend on the requests running "
                    "beside it\n") &&
                has("fast paths | off | request-invariant: a request's output never depends on "
                    "other requests\n") &&
                has("temporary switches | INFERNIX_TMP_B=64\n") &&
                has("CUDA graphs ready | 1.0s") == debug &&
                has("host context pinned | 1.0s") == debug &&
                has("fast paths | q8-sliced-k, preemption | qualified for Q8 dense, int8 KV\n") ==
                    debug &&
                has("temporary switches | INFERNIX_TMP_A=unset | INFERNIX_TMP_B=64 | "
                    "INFERNIX_TMP_C=unset\n") == debug &&
                has("CUDA sync spin") == debug,
            debug ? "debug startup output lacks the engine detail"
                  : "info startup output shows engine detail or lacks a milestone");
        // At info the unset switches never show, and the reproducible route sets none.
        if (!debug) {
            failures += check(!has("=unset") && line_count(output) == 7,
                              "info startup output lists unset temporary switches");
        }
    }

    // A template that cannot render an instruction role where it arrives is stated once at debug,
    // with the role each such message is sent under; at info startup says nothing (the serve says it
    // when a request first has such a turn).
    for (const infernix::product::LogLevel level :
         {infernix::product::LogLevel::Info, infernix::product::LogLevel::Debug}) {
        std::string output;
        {
            StderrCapture capture;
            {
                infernix::product::LoggingRuntime logging(
                    {.logger_name  = "infernix-serve",
                     .level        = level,
                     .color        = infernix::product::LogColorMode::Never,
                     .presentation = infernix::product::LogPresentation::Service});
                infernix::product::StartupLogRenderer startup(logging);
                startup.chat_template_roles({.late_system       = false,
                                             .late_developer    = false,
                                             .leading_developer = false},
                                            {});
                startup.chat_template_roles({}, {});
                logging.flush();
            }
            output = capture.finish();
        }
        const bool debug = level == infernix::product::LogLevel::Debug;
        failures += check(
            debug ? line_count(output) == 1 &&
                        output.find("chat template | the active template cannot render a system "
                                    "message after the first (sent as a user message), a developer message "
                                    "after the first (sent as a user message) or a leading developer "
                                    "message (sent as a system message); each such message keeps its text "
                                    "and position | to keep every role, pass --chat-template ") !=
                            std::string::npos
                  : output.empty(),
            debug ? "the chat template role notice is unclear or repeated at debug"
                  : "the chat template role notice shows at info");
    }

    // A Host tier smaller than the saved file warns with what was kept and what the file needs.
    std::string partial_output;
    {
        StderrCapture capture;
        {
            infernix::product::LoggingRuntime logging(
                {.logger_name  = "infernix-serve",
                 .color        = infernix::product::LogColorMode::Never,
                 .presentation = infernix::product::LogPresentation::Service});
            infernix::product::StartupLogRenderer startup(logging);
            infernix::LoadSummary load;
            load.model_name     = "qwen3.6-27b";
            load.cuda_sync_mode = "blocking";
            load.prefix_cache   = {.attempted           = true,
                                   .restored            = true,
                                   .blocks              = 9000,
                                   .snapshots           = 60,
                                   .bytes               = 30ULL << 30,
                                   .seconds             = 7.0,
                                   .saved_blocks        = 15807,
                                   .saved_snapshots     = 98,
                                   .required_host_bytes = 50ULL << 30,
                                   .host_bytes          = 31ULL << 30};
            startup.engine_ready(load);
            logging.flush();
        }
        partial_output = capture.finish();
    }
    failures += check(
        partial_output.find("  WARN  prefix cache partly restored | 60 of 98 snapshots | 9,000 of "
                            "15,807 blocks | 30.0 GiB | 7.0s | the file needs 50.0 GiB of Host "
                            "tier; --host-context-mib gives 31.0 GiB") != std::string::npos &&
            partial_output.find("prefix cache restored") == std::string::npos,
        "a partial prefix cache restore is not reported as a warning");

    // A Host tier that keeps no snapshot restores nothing resumable: the warning says so rather
    // than claiming the most valuable snapshots were kept.
    std::string none_kept_output;
    {
        StderrCapture capture;
        {
            infernix::product::LoggingRuntime logging(
                {.logger_name  = "infernix-serve",
                 .color        = infernix::product::LogColorMode::Never,
                 .presentation = infernix::product::LogPresentation::Service});
            infernix::product::StartupLogRenderer startup(logging);
            infernix::LoadSummary load;
            load.model_name     = "qwen3.6-27b";
            load.cuda_sync_mode = "blocking";
            load.prefix_cache   = {.attempted           = true,
                                   .restored            = true,
                                   .blocks              = 0,
                                   .snapshots           = 0,
                                   .bytes               = 0,
                                   .seconds             = 0.1,
                                   .saved_blocks        = 15807,
                                   .saved_snapshots     = 98,
                                   .required_host_bytes = 50ULL << 30,
                                   .host_bytes          = 1ULL << 30};
            startup.engine_ready(load);
            logging.flush();
        }
        none_kept_output = capture.finish();
    }
    failures +=
        check(none_kept_output.find(
                  "  WARN  prefix cache not restored | none of the file's 98 snapshots "
                  "could be kept | the file needs 50.0 GiB of Host tier; --host-context-mib gives "
                  "1.00 GiB | the save at shutdown replaces the file") != std::string::npos &&
                  none_kept_output.find("partly restored") == std::string::npos &&
                  none_kept_output.find("most valuable") == std::string::npos,
              "a restore that kept no snapshot claims its most valuable snapshots were kept");

    // Coverage comes from restored versus saved counts; the Host budget and a salvage's damage
    // reason are reported separately.
    const auto render_restore = [](const infernix::LoadSummary::PrefixCacheRestore& cache) {
        StderrCapture capture;
        {
            infernix::product::LoggingRuntime logging(
                {.logger_name  = "infernix-serve",
                 .color        = infernix::product::LogColorMode::Never,
                 .presentation = infernix::product::LogPresentation::Service});
            infernix::product::StartupLogRenderer startup(logging);
            infernix::LoadSummary load;
            load.model_name     = "qwen3.6-27b";
            load.cuda_sync_mode = "blocking";
            load.prefix_cache   = cache;
            startup.engine_ready(load);
            logging.flush();
        }
        return capture.finish();
    };
    const std::string ssd_full = render_restore({.attempted           = true,
                                                 .restored            = true,
                                                 .blocks              = 2,
                                                 .snapshots           = 2,
                                                 .bytes               = 1ULL << 20,
                                                 .seconds             = 0.5,
                                                 .saved_blocks        = 2,
                                                 .saved_snapshots     = 2,
                                                 .required_host_bytes = 8ULL << 30,
                                                 .host_bytes          = 1ULL << 30,
                                                 .ssd_blocks          = 2,
                                                 .ssd_snapshots       = 2});
    failures += check(ssd_full.find("prefix cache restored | 2 blocks | 2 snapshots") !=
                              std::string::npos &&
                          ssd_full.find("partly restored") == std::string::npos &&
                          ssd_full.find("WARN  prefix cache") == std::string::npos &&
                          ssd_full.find("prefix cache SSD tier kept | 2 snapshots | 2 blocks") !=
                              std::string::npos,
                      "a full SSD-backed restore under a smaller Host tier is reported as partial");
    const std::string true_partial = render_restore({.attempted           = true,
                                                     .restored            = true,
                                                     .blocks              = 1,
                                                     .snapshots           = 1,
                                                     .bytes               = 1ULL << 20,
                                                     .seconds             = 0.5,
                                                     .saved_blocks        = 2,
                                                     .saved_snapshots     = 2,
                                                     .required_host_bytes = 8ULL << 30,
                                                     .host_bytes          = 4ULL << 30});
    failures += check(true_partial.find("WARN  prefix cache partly restored | 1 of 2 snapshots | "
                                        "1 of 2 blocks") != std::string::npos,
                      "a restore of fewer entries than the file held is not reported as partial");
    const std::string no_fit = render_restore({.attempted           = true,
                                               .restored            = true,
                                               .saved_blocks        = 2,
                                               .saved_snapshots     = 2,
                                               .required_host_bytes = 8ULL << 30,
                                               .host_bytes          = 1ULL << 30});
    failures += check(no_fit.find("WARN  prefix cache not restored | none of the file's 2 "
                                  "snapshots could be kept") != std::string::npos,
                      "a restore that kept nothing is not reported as not restored");
    const std::string salvaged =
        render_restore({.attempted           = true,
                        .restored            = true,
                        .message             = "1 entry's Host bytes did not match their saved hash",
                        .blocks              = 3,
                        .snapshots           = 1,
                        .bytes               = 1ULL << 20,
                        .seconds             = 0.5,
                        .saved_blocks        = 4,
                        .saved_snapshots     = 2,
                        .required_host_bytes = 1ULL << 30,
                        .host_bytes          = 1ULL << 30});
    failures += check(salvaged.find("WARN  prefix cache data dropped | 1 entry's Host bytes did "
                                    "not match their saved hash") != std::string::npos &&
                          salvaged.find("WARN  prefix cache partly restored | 1 of 2 snapshots") !=
                              std::string::npos,
                      "a salvaged restore does not report the damage reason");
    const std::string clean = render_restore({.attempted           = true,
                                              .restored            = true,
                                              .blocks              = 4,
                                              .snapshots           = 2,
                                              .bytes               = 1ULL << 20,
                                              .seconds             = 0.5,
                                              .saved_blocks        = 4,
                                              .saved_snapshots     = 2,
                                              .required_host_bytes = 1ULL << 30,
                                              .host_bytes          = 1ULL << 30});
    failures += check(clean.find("prefix cache restored | 4 blocks | 2 snapshots") !=
                              std::string::npos &&
                          clean.find("WARN") == std::string::npos &&
                          clean.find("dropped") == std::string::npos,
                      "a clean restore reports a warning");

    std::string tool_output;
    {
        StderrCapture capture;
        {
            infernix::product::LoggingRuntime logging(
                {.logger_name  = "infernix",
                 .color        = infernix::product::LogColorMode::Never,
                 .presentation = infernix::product::LogPresentation::Tool});
            logging.logger()->info("engine ready");
            logging.logger()->error("failed");
            logging.flush();
        }
        tool_output = capture.finish();
    }
    failures +=
        check(tool_output == "engine ready\nerror: failed\n", "tool pretty prefix mismatch");

    // Engine diagnostics are ordinary records at the level the Engine assigned: a lease extension
    // is debug, shown only when the verbosity is raised, and a truncating lease is a warning.
    for (const infernix::product::LogLevel level :
         {infernix::product::LogLevel::Info, infernix::product::LogLevel::Debug}) {
        std::string output;
        {
            StderrCapture capture;
            {
                infernix::product::LoggingRuntime logging(
                    {.logger_name  = "infernix",
                     .level        = level,
                     .color        = infernix::product::LogColorMode::Never,
                     .presentation = infernix::product::LogPresentation::Tool});
                const infernix::DiagnosticObserver observer =
                    infernix::product::engine_diagnostic_observer(logging.logger());
                // The Engine asks before it builds a Debug text: the hook follows the log level.
                failures += check(observer.enabled &&
                                      observer.enabled(infernix::DiagnosticLevel::Debug) ==
                                          (level == infernix::product::LogLevel::Debug) &&
                                      observer.enabled(infernix::DiagnosticLevel::Warning),
                                  "the Engine diagnostic level hook must follow the log level");
                infernix::runtime::publish_diagnostic(observer, infernix::DiagnosticLevel::Debug,
                                                    "Device KV lease of lane %u extended", 0U);
                infernix::runtime::publish_diagnostic(observer, infernix::DiagnosticLevel::Warning,
                                                    "Device KV lease of lane %u cannot grow", 1U);
                logging.flush();
            }
            output = capture.finish();
        }
        const bool debug_shown =
            output.find("engine | Device KV lease of lane 0 extended") != std::string::npos;
        failures += check(debug_shown == (level == infernix::product::LogLevel::Debug),
                          "a debug Engine diagnostic must follow the log level");
        failures += check(output.find("engine | Device KV lease of lane 1 cannot grow") !=
                              std::string::npos,
                          "a warning Engine diagnostic must show at the default level");
    }

    // FFmpeg's media-decoding lines are records of the runtime's logger rather than direct stderr
    // writes that would land inside a terminal footer: an FFmpeg error is a warning and its
    // warnings are debug detail. The runtime restores FFmpeg's previous route when it ends.
    namespace decode = infernix::media::decode;
    for (const infernix::product::LogLevel level :
         {infernix::product::LogLevel::Info, infernix::product::LogLevel::Debug}) {
        std::string output;
        bool routed = false;
        {
            StderrCapture capture;
            {
                infernix::product::LoggingRuntime logging(
                    {.logger_name  = "infernix",
                     .level        = level,
                     .color        = infernix::product::LogColorMode::Never,
                     .presentation = infernix::product::LogPresentation::Tool});
                const decode::LibraryLogHandler route = decode::set_library_log_handler({});
                (void)decode::set_library_log_handler(route);
                routed = static_cast<bool>(route);
                if (routed) {
                    route({.severity = decode::LibraryLogSeverity::Error,
                           .source   = "mjpeg",
                           .message  = "overread 8\x1b[2J"});
                    route({.severity = decode::LibraryLogSeverity::Warning,
                           .source   = "swscaler",
                           .message  = "deprecated pixel format used"});
                }
                logging.flush();
            }
            output = capture.finish();
        }
        failures += check(routed, "the logging runtime did not route FFmpeg's log");
        failures +=
            check(output.find("warning: media | mjpeg: overread 8?[2J\n") != std::string::npos,
                  "an FFmpeg error must be a sanitized warning record");
        const bool debug_shown =
            output.find("debug: media | swscaler: deprecated pixel format used\n") !=
            std::string::npos;
        failures += check(debug_shown == (level == infernix::product::LogLevel::Debug),
                          "an FFmpeg warning must be a debug record");
    }
    failures += check(!decode::set_library_log_handler({}),
                      "the logging runtime left its FFmpeg route installed after it ended");

    // --log-file: each record reaches the file in its plain pattern as it is logged, read here while
    // the logger is open and unflushed (as an abort would leave it), beside the console's record.
    {
        const std::filesystem::path path =
            std::filesystem::temp_directory_path() /
            ("infernix-log-file-test-" + std::to_string(port_pid()) + ".log");
        std::filesystem::remove(path);
        std::string file_text;
        std::string console;
        {
            StderrCapture capture;
            {
                infernix::product::LoggingRuntime logging(
                    {.logger_name         = "infernix-serve",
                     .level               = infernix::product::LogLevel::Debug,
                     .color               = infernix::product::LogColorMode::Never,
                     .presentation        = infernix::product::LogPresentation::Service,
                     .log_file            = path.string(),
                     .console_queue_bytes = infernix::product::kServeConsoleQueueBytes});
                logging.logger()->info("engine ready | sample");
                logging.logger()->debug("engine | detail");
                std::ifstream in(path, std::ios::binary);
                file_text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
            }
            console = capture.finish();
        }
        std::filesystem::remove(path);
        const std::string stamp = R"(\[[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}\] )";
        failures += check(std::regex_match(file_text, std::regex(stamp + R"(\[info\] engine ready \| sample\r?\n)" +
                                                                  stamp + R"(\[debug\] engine \| detail\r?\n)")),
                          "--log-file must hold every record in its plain pattern before any flush");
        failures += check(console.find("engine ready | sample") != std::string::npos &&
                              console.find("engine | detail") != std::string::npos,
                          "--log-file must keep the console's records");
    }
    // A CUDA failure reaches --log-file through the same rail as Engine diagnostics, read here
    // before any flush (as the abort leaves it); the bare stderr line is written first.
    {
        const std::filesystem::path path =
            std::filesystem::temp_directory_path() /
            ("infernix-cuda-log-test-" + std::to_string(port_pid()) + ".log");
        std::filesystem::remove(path);
        std::string file_text;
        std::string console;
        {
            StderrCapture capture;
            {
                infernix::product::LoggingRuntime logging(
                    {.logger_name         = "infernix-serve",
                     .level               = infernix::product::LogLevel::Debug,
                     .color               = infernix::product::LogColorMode::Never,
                     .presentation        = infernix::product::LogPresentation::Service,
                     .log_file            = path.string(),
                     .console_queue_bytes = infernix::product::kServeConsoleQueueBytes});
                infernix::report_cuda_check_failure("cudaInvalid()", "src/x.cu", 42,
                                                    cudaErrorInvalidValue);
                infernix::report_cuda_cleanup_failure("cudaStreamDestroy", cudaErrorInvalidValue);
                std::ifstream in(path, std::ios::binary);
                file_text.assign(std::istreambuf_iterator<char>(in),
                                 std::istreambuf_iterator<char>());
            }
            console = capture.finish();
        }
        std::filesystem::remove(path);
        failures += check(
            file_text.find(" [error] engine | src/x.cu:42: CUDA_CHECK(cudaInvalid()) failed: "
                           "cudaErrorInvalidValue:") != std::string::npos,
            "a CUDA_CHECK failure must reach --log-file as an error record");
        failures += check(file_text.find(" [warning] engine | CUDA cleanup failed during "
                                         "cudaStreamDestroy:") != std::string::npos,
                          "a CUDA cleanup failure must reach --log-file as a warning record");
        // Once each, as the logger's records: no bare stderr line beside a record the runtime shows, so a stderr
        // that stops taking output cannot hold a fatal record's abort (RX-1239).
        const auto count = [&console](std::string_view needle) {
            std::size_t n = 0;
            for (std::size_t at = console.find(needle); at != std::string::npos; at = console.find(needle, at + 1)) { ++n; }
            return n;
        };
        failures += check(count("src/x.cu:42: CUDA_CHECK(cudaInvalid()) failed:") == 1 &&
                              count("CUDA cleanup failed during cudaStreamDestroy:") == 1 &&
                              console.find("ERROR engine | src/x.cu:42") != std::string::npos,
                          "a CUDA failure must reach the console once, as the runtime's record");
    }
    // The bare line is level-independent: Critical filters the record, never the line.
    {
        const std::filesystem::path path =
            std::filesystem::temp_directory_path() /
            ("infernix-cuda-critical-test-" + std::to_string(port_pid()) + ".log");
        std::filesystem::remove(path);
        std::string file_text;
        std::string console;
        {
            StderrCapture capture;
            {
                infernix::product::LoggingRuntime logging(
                    {.logger_name  = "infernix-serve",
                     .level        = infernix::product::LogLevel::Critical,
                     .color        = infernix::product::LogColorMode::Never,
                     .presentation = infernix::product::LogPresentation::Service,
                     .log_file     = path.string()});
                infernix::report_cuda_check_failure("cudaInvalid()", "src/x.cu", 42,
                                                    cudaErrorInvalidValue);
                std::ifstream in(path, std::ios::binary);
                file_text.assign(std::istreambuf_iterator<char>(in),
                                 std::istreambuf_iterator<char>());
            }
            console = capture.finish();
        }
        std::filesystem::remove(path);
        failures += check(console.find("CUDA_CHECK(cudaInvalid()) failed:") != std::string::npos,
                          "--log-level critical dropped the bare CUDA_CHECK line");
        failures += check(file_text.find("engine |") == std::string::npos,
                          "--log-level critical wrote a CUDA_CHECK record");
    }
    // Without a runtime the reporter writes only the current bare line.
    {
        std::string console;
        {
            StderrCapture capture;
            infernix::report_cuda_check_failure("cudaInvalid()", "src/x.cu", 42,
                                                cudaErrorInvalidValue);
            console = capture.finish();
        }
        const std::string expected =
            std::string("src/x.cu:42: CUDA_CHECK(cudaInvalid()) failed: cudaErrorInvalidValue: ") +
            cudaGetErrorString(cudaErrorInvalidValue) + "\n";
        failures += check(console == expected,
                          "without a logging runtime a CUDA_CHECK failure must be the bare line");
    }
    failures += check(!infernix::set_cuda_diagnostic_observer({}).callback,
                      "the logging runtime left its CUDA diagnostic observer installed");
    // A log file that cannot be opened (its folder is a file) leaves the console logging, with a warning.
    {
        const std::filesystem::path blocker =
            std::filesystem::temp_directory_path() /
            ("infernix-log-file-blocker-" + std::to_string(port_pid()));
        { std::ofstream(blocker) << "not a folder"; }
        std::string console;
        {
            StderrCapture capture;
            {
                infernix::product::LoggingRuntime logging(
                    {.logger_name  = "infernix-serve",
                     .color        = infernix::product::LogColorMode::Never,
                     .presentation = infernix::product::LogPresentation::Service,
                     .log_file     = (blocker / "serve.log").string()});
                logging.logger()->info("engine ready | sample");
                logging.flush();
            }
            console = capture.finish();
        }
        std::filesystem::remove(blocker);
        failures += check(console.find("  WARN  log file | ") != std::string::npos &&
                              console.find("(logging to the console only)") != std::string::npos &&
                              console.find("engine ready | sample") != std::string::npos,
                          "a log file that cannot be opened must warn and keep the console logging");
    }
    return failures == 0 ? 0 : 1;
}
