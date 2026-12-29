// models/encoded_runs.h over a stand-in tower: one buffer of output rows, which every step of an encode but the last leaves
// overwritten. Whatever the order in which prompts prepare and read their images, each call must read its own rows, and an
// image must be encoded once.
#include "core/device.h"
#include "core/page_lock_limit.h"
#include "models/encoded_runs.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix;

struct Image {
    std::uint32_t id = 0, first = 0, rows = 0; // its rows lie at the prompt's tokens [first, first + rows)
};
using Runs   = models::EncodedRuns<Image>;
using Prompt = Runs::Prompt;

void check(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

constexpr std::uint32_t kMostRows = 64;
constexpr int kSteps              = 3;

std::uint32_t word(std::uint32_t image, std::uint32_t row) { return image * 1000 + row; }

struct Tower {
    DeviceBuffer buffer{kMostRows * 4};
    Image image;
    int step = 0, begun = 0;
    bool failing = false;
};

struct Encoder {
    Tower& tower;
    const std::vector<Image>& images;

    void begin(const Runs::Slice& slice, cudaStream_t) const {
        tower.image = images[slice.item];
        tower.step  = 0;
        ++tower.begun;
    }
    [[nodiscard]] bool advance(bool whole, cudaStream_t stream) const {
        if (tower.failing) { throw std::runtime_error("a failed step"); }
        tower.step = whole ? kSteps : tower.step + 1;
        CUDA_CHECK(cudaMemsetAsync(tower.buffer.p, 0xff, kMostRows * 4, stream));
        if (tower.step < kSteps) { return false; }
        std::vector<std::uint32_t> rows(tower.image.rows);
        for (std::uint32_t r = 0; r < tower.image.rows; ++r) { rows[r] = word(tower.image.id, r); }
        CUDA_CHECK(cudaMemcpyAsync(tower.buffer.p, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice, stream)); // pageable: copied at the call
        return true;
    }
    [[nodiscard]] std::byte* rows() const { return static_cast<std::byte*>(tower.buffer.p); }
    [[nodiscard]] static std::size_t row_bytes() { return 4; }
};

struct Request {
    Prompt images;
    std::uint32_t tokens = 0, call = 0, at = 0;

    [[nodiscard]] std::vector<Runs::Slice> slices(std::uint32_t first, std::uint32_t count) const {
        std::vector<Runs::Slice> out;
        for (std::size_t i = 0; i < images->size(); ++i) {
            const Image& image = (*images)[i];
            const std::uint32_t from = std::max(first, image.first), until = std::min(first + count, image.first + image.rows);
            if (from < until) { out.push_back({.item = i, .rows = image.rows, .row = from - image.first, .until = until - image.first}); }
        }
        return out;
    }
};

class Bench {
public:
    Tower tower;
    Runs runs;

    explicit Bench(cudaStream_t stream) : stream_(stream) {}

    [[nodiscard]] bool has(const Request& r) const { return runs.has(r.images, r.slices(r.at, r.call)); }
    [[nodiscard]] bool prepare(const Request& r) {
        return runs.prepare(Encoder{tower, *r.images}, r.images, r.slices(r.at, r.call), stream_);
    }
    // The call [at, at + count): every image row it reads must be the prompt's own.
    void read(const Request& r, std::uint32_t at, std::uint32_t count) {
        std::size_t read = 0;
        const auto copy = [&](const Runs::Slice& s) {
            std::vector<std::uint32_t> got(s.until - s.row);
            CUDA_CHECK(cudaMemcpyAsync(got.data(), static_cast<std::uint32_t*>(tower.buffer.p) + s.row, got.size() * 4, cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            for (std::size_t k = 0; k < got.size(); ++k) {
                check(got[k] == word((*r.images)[s.item].id, static_cast<std::uint32_t>(s.row + k)), "a call read another image's rows");
            }
            ++read;
        };
        const auto slices = r.slices(at, count);
        runs.read(Encoder{tower, *r.images}, r.images, slices, copy, stream_);
        check(read == slices.size(), "a call read too few images");
    }

private:
    cudaStream_t stream_;
};

Request request(std::vector<Image> images, std::uint32_t tokens, std::uint32_t call) {
    return {std::make_shared<const std::vector<Image>>(std::move(images)), tokens, call};
}

void run() {
    DeviceContext device(0);
    const auto turns = [&](std::vector<Request> requests, int images, bool steps) {
        // The requests take turns, a unit each: a step of an encode, or a call.
        Bench bench(device.stream);
        int units = 0;
        for (bool left = true; left;) {
            left = false;
            for (Request& r : requests) {
                if (r.at >= r.tokens) { continue; }
                left = true;
                check(++units < 1000, "prompts with images never finish: each undoes the others' work");
                if (steps && !bench.prepare(r)) { continue; }
                bench.read(r, r.at, r.call);
                r.at += r.call;
            }
        }
        check(bench.tower.begun == images, "an image was encoded " + std::to_string(bench.tower.begun) + " times for " + std::to_string(images));
    };
    for (const bool steps : {true, false}) {
        // One image over several calls; several images in one call; both.
        turns({request({{1, 3, 40}}, 50, 8)}, 1, steps);
        turns({request({{1, 0, 10}, {2, 12, 20}, {3, 40, 5}}, 48, 48)}, 3, steps);
        // Two and three prompts at once, whose calls end inside images.
        turns({request({{1, 0, 40}, {2, 41, 30}}, 80, 9), request({{3, 5, 64}}, 70, 16)}, 3, steps);
        turns({request({{1, 0, 20}, {2, 21, 20}}, 44, 44), request({{3, 0, 33}, {4, 33, 7}}, 40, 13), request({{5, 2, 8}}, 11, 11)}, 5, steps);
    }

    // A prompt computed again from further back than the rows it had parked encodes again; from the held image it does not.
    {
        Bench bench(device.stream);
        const Request a = request({{1, 0, 40}}, 40, 10), b = request({{2, 0, 8}}, 8, 8);
        bench.read(a, 0, 10);
        bench.read(a, 0, 10);
        check(bench.tower.begun == 1, "the held image was encoded again");
        bench.read(b, 0, 8);
        bench.read(a, 10, 10);
        check(bench.tower.begun == 2, "parked rows were encoded again");
        bench.read(a, 0, 40);
        check(bench.tower.begun == 3, "rows that were not kept were read");
    }
    // The same with another image in the call: the rows parked first must not hide those of the second encode.
    {
        Bench bench(device.stream);
        Request a = request({{1, 0, 40}, {2, 40, 8}}, 48, 48);
        bench.read(a, 0, 10);
        bench.read(request({{3, 0, 8}}, 8, 8), 0, 8);
        int units = 0;
        while (!bench.prepare(a)) {
            // Both images are encoded once the last step of the second is enqueued, though that prepare() still says false.
            check(bench.has(a) == (units + 1 == 2 * kSteps), "has() does not follow the pictures' last step");
            check(++units < 100, "a prompt computed again never has all of its images");
        }
        check(bench.has(a), "an encoded picture does not count as encoded");
        bench.read(a, 0, 48);
        check(bench.tower.begun == 4, "a prompt computed again encoded an image twice");
    }
    // Two prompts whose rows are parked, both computed again from further back: neither may keep the other from its rows,
    // whether they take turns or stand in one call.
    for (const bool group : {false, true}) {
        Bench bench(device.stream);
        std::array<Request, 2> again = {request({{1, 0, 40}}, 40, 40), request({{2, 0, 40}}, 40, 40)};
        for (const Request& r : again) { bench.read(r, 0, 10); }
        bench.read(request({{3, 0, 8}}, 8, 8), 0, 8);
        int units = 0;
        const auto next = [&] { check(++units < 100, "two prompts computed again never finish"); };
        if (group) {
            while (std::ranges::any_of(again, [&](const Request& r) { return !bench.prepare(r); })) { next(); }
            for (const Request& r : again) { bench.read(r, 0, 40); }
        } else {
            for (std::size_t left = again.size(), at = 0; left != 0; at ^= 1) {
                if (again[at].at != 0) { continue; }
                next();
                if (!bench.prepare(again[at])) { continue; }
                bench.read(again[at], 0, 40);
                again[at].at = 40;
                --left;
            }
        }
        check(bench.tower.begun == 5, "prompts computed again encoded an image twice");
    }
    // A cancelled prompt's open image is dropped, not finished; a failed step begins its image again.
    {
        Bench bench(device.stream);
        Request gone = request({{1, 0, 40}}, 40, 40), next = request({{2, 0, 40}}, 40, 40);
        check(!bench.prepare(gone), "a step finished an image of several");
        gone.images = nullptr;
        for (int i = 0; i < kSteps; ++i) { check(!bench.prepare(next), "an image was ready early"); }
        check(bench.prepare(next) && bench.tower.begun == 2, "a cancelled prompt's image held up another's");
        bench.read(next, 0, 40);

        const Request failed = request({{3, 0, 40}}, 40, 40);
        check(!bench.prepare(failed), "a step finished an image of several");
        bench.tower.failing = true;
        bool threw = false;
        try { (void)bench.prepare(failed); } catch (const std::runtime_error&) { threw = true; }
        bench.tower.failing = false;
        check(threw, "the step did not fail");
        bench.read(failed, 0, 40);
        check(bench.tower.begun == 4, "a failed image was not begun again");
    }
}

} // namespace

int main() {
    try {
        if (infernix::test::cuda_unavailable()) { return 77; }
        run();
        // Nor does it matter where the rows wait: nothing more may be page-locked here (IC-D342).
        infernix::testing::set_page_lock_view([] { return std::pair<std::uint64_t, std::uint64_t>{12ULL << 30, 11ULL << 30}; });
        run();
        infernix::testing::set_page_lock_view({});
        std::puts("encoded runs: ok");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "encoded runs: %s\n", error.what());
        return 1;
    }
}
