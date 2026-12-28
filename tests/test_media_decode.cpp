#include "media/decode/decode.h"
#include "media/decode/png_chunks.h"
#include "media/decode/resize.h"
#include "fixtures/media/jpeg.h"
#include "fixtures/media/tiled_heic.h"
#include "fixtures/media/video_extra.h"
#include "fixtures/media/video_fix.h"
#include "fixtures/media/video_png.h"
#include "fixtures/media/video_sparse.h"
#include "fixtures/media/webp_gif.h"

#include "fixtures/media/png_exif.h"
#ifdef INFERNIX_MEDIA_NATIVE_PNG
#include "media/decode/png_decode.h"
#include "png_fixtures_generated.h"
#endif

#include <random>
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <mutex>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

// Neroued/ninfer#20: this 300x200 yuvj420p JPEG selected an swscale SIMD path that overwrote a
// width-tight RGB24 destination. Keep the exact public reproducer so the test does not depend on
// an encoder or external files.
constexpr std::string_view issue_20_jpeg_base64 = R"jpeg(
/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAx
NDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy
MjIyMjIyMjL/wAARCADIASwDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUF
BAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVW
V1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi
4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAEC
AxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVm
Z2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq
8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDFooor7E+RCiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAK
KKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKA
CiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiii
gAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA7TQtC0290W3uLi23yvu3NvYZwxHY+1aP/AAjGj/8APn/5
Ff8Axo8Mf8i7a/8AA/8A0Nq16/D82zbMKeYV4QrzSU5JJSlZLmfmfoOCwWGlhqcpU4tuK6LsZH/CMaP/AM+f/kV/8aP+EY0f/nz/
APIr/wCNa9Fef/bOZf8AQRP/AMDl/mdP1DC/8+o/+Ar/ACMj/hGNH/58/wDyK/8AjR/wjGj/APPn/wCRX/xrXoo/tnMv+gif/gcv
8w+oYX/n1H/wFf5GR/wjGj/8+f8A5Ff/ABo/4RjR/wDnz/8AIr/41r0Uf2zmX/QRP/wOX+YfUML/AM+o/wDgK/yMj/hGNH/58/8A
yK/+NH/CMaP/AM+f/kV/8a16KP7ZzL/oIn/4HL/MPqGF/wCfUf8AwFf5GR/wjGj/APPn/wCRX/xo/wCEY0f/AJ8//Ir/AONa9FH9
s5l/0ET/APA5f5h9Qwv/AD6j/wCAr/IyP+EY0f8A58//ACK/+NH/AAjGj/8APn/5Ff8AxrXoo/tnMv8AoIn/AOBy/wAw+oYX/n1H
/wABX+Rkf8Ixo/8Az5/+RX/xo/4RjR/+fP8A8iv/AI1r0Uf2zmX/AEET/wDA5f5h9Qwv/PqP/gK/yMj/AIRjR/8Anz/8iv8A40f8
Ixo//Pn/AORX/wAa16KP7ZzL/oIn/wCBy/zD6hhf+fUf/AV/kZH/AAjGj/8APn/5Ff8Axo/4RjR/+fP/AMiv/jWvRR/bOZf9BE//
AAOX+YfUML/z6j/4Cv8AIyP+EY0f/nz/APIr/wCNH/CMaP8A8+f/AJFf/Gteij+2cy/6CJ/+By/zD6hhf+fUf/AV/kZH/CMaP/z5
/wDkV/8AGj/hGNH/AOfP/wAiv/jWvRR/bOZf9BE//A5f5h9Qwv8Az6j/AOAr/IyP+EY0f/nz/wDIr/41yniewttP1KOG1j8tDCGI
3E85I7/QV6FXDeM/+QxD/wBe6/8AoTV9RwhmOMxGZqFatKUbPRybX3NnkZ5haFPCOVOCTutkkc5RRRX6wfGBRRRQAUUUUAFFFFAB
RRRQAUUUUAei+GP+Rdtf+B/+htWvWR4Y/wCRdtf+B/8AobVr1/P+c/8AIyxH+Of/AKUz9KwH+60v8MfyQUUUV5p1hRRRQAUUUUAF
FFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABRRRQAVw3jP/AJDEP/Xuv/oTV3NcN4z/AOQxD/17r/6E1fXcE/8AI2X+GR4nEH+5
P1RzlFFFfsh8KFFFFABRRRQAUUUUAFFFFABRRRQB6L4Y/wCRdtf+B/8AobVr1keGP+Rdtf8Agf8A6G1a9fz/AJz/AMjLEf45/wDp
TP0rAf7rS/wx/JBRRRXmnWFFZH9t/wDEr+2/Z/8Al/8AsWzf/wBPPkbs4/4Fj8M96rtr94mlalqZ0+D7LZi6xi6O9/JZ16bMDJT1
OM963WHqPp1tut+xHPE36KqXl99kutPh8vf9ruDDndjZiJ5M+/3MfjVS41W7N1dQ2FglytpgTFp/LJYqG2oNpydpU8kD5hz1xEaU
5bev42/Mbkka1FQ2lzFe2cF3A26GeNZEPqrDI/Q1NUNNOzKCiiikAUUUUAFFFFABRRRQAUUUUAFFFFABRRRQAVw3jP8A5DEP/Xuv
/oTV3NcN4z/5DEP/AF7r/wChNX13BP8AyNl/hkeJxB/uT9Uc5RRRX7IfChRRRQAUUUUAFFFFABRRRQAUUUUAei+GP+Rdtf8Agf8A
6G1a9ZHhj/kXbX/gf/obVr1/P+c/8jLEf45/+lM/SsB/utL/AAx/JBRRRXmnWc//AMIlY+T/AKu3+1/b/tv2r7Ovmf8AHx523PXp
8mc9OcdqgPhJvs2qQCaxUX4ugZxY4nXzix5ff8wG70GQB0rp6K6Vi6y+15keyh2Ma50zVLprSV9QsxPa3HnRstm205jdCCPNz/Hn
OR0pDpOorJcSQanDC92Abgi1J+cKF3pl/lO0KOdw+UHHXO1RUfWJ+X3L17D5EQ2ltFZWcFrAu2GCNY0HoqjA/QVNRRWTbbuygooo
pAFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFcN4z/AOQxD/17r/6E1dzXDeM/+QxD/wBe6/8AoTV9dwT/AMjZf4ZHicQf7k/VHOUU
UV+yHwoUUUUAFFFFABRRRQAUUUUAFFFFAHovhj/kXbX/AIH/AOhtWvWR4Y/5F21/4H/6G1a9fz/nP/IyxH+Of/pTP0rAf7rS/wAM
fyQUUUV5p1hRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABRRRQAVw3jP/kMQ/8AXuv/AKE1dzXDeM/+QxD/ANe6
/wDoTV9dwT/yNl/hkeJxB/uT9Uc5RRRX7IfChRRRQAUUUUAFFFFABRRRQAUUUUAei+GP+Rdtf+B/+htWvWR4Y/5F21/4H/6G1a9f
z/nP/IyxH+Of/pTP0rAf7rS/wx/JBRRRXmnWFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABXDeM/+QxD/
ANe6/wDoTV3NcN4z/wCQxD/17r/6E1fXcE/8jZf4ZHicQf7k/VHOUUUV+yHwoUUUUAFFFFABRRRQAUUUUAFFFFAHeeHdQsoNBto5
ry3jcbsq8oBHzHsTWr/aunf8/wDa/wDf5f8AGvLqK+HxfA+HxOIqV3Vac23surufQUeIatKlGmoLRJfceo/2rp3/AD/2v/f5f8aP
7V07/n/tf+/y/wCNeXUVz/8AEP8ADf8AP6X3I1/1lq/8+197PUf7V07/AJ/7X/v8v+NH9q6d/wA/9r/3+X/GvLqKP+If4b/n9L7k
H+stX/n2vvZ6j/aunf8AP/a/9/l/xo/tXTv+f+1/7/L/AI15dRR/xD/Df8/pfcg/1lq/8+197PUf7V07/n/tf+/y/wCNH9q6d/z/
ANr/AN/l/wAa8uoo/wCIf4b/AJ/S+5B/rLV/59r72eo/2rp3/P8A2v8A3+X/ABo/tXTv+f8Atf8Av8v+NeXUUf8AEP8ADf8AP6X3
IP8AWWr/AM+197PUf7V07/n/ALX/AL/L/jR/aunf8/8Aa/8Af5f8a8uoo/4h/hv+f0vuQf6y1f8An2vvZ6j/AGrp3/P/AGv/AH+X
/Gj+1dO/5/7X/v8AL/jXl1FH/EP8N/z+l9yD/WWr/wA+197PUf7V07/n/tf+/wAv+NH9q6d/z/2v/f5f8a8uoo/4h/hv+f0vuQf6
y1f+fa+9nqP9q6d/z/2v/f5f8aP7V07/AJ/7X/v8v+NeXUUf8Q/w3/P6X3IP9Zav/Ptfez1H+1dO/wCf+1/7/L/jR/aunf8AP/a/
9/l/xry6ij/iH+G/5/S+5B/rLV/59r72eo/2rp3/AD/2v/f5f8aP7V07/n/tf+/y/wCNeXUUf8Q/w3/P6X3IP9Zav/Ptfez1H+1d
O/5/7X/v8v8AjXGeLbiG51WJ4Jo5VEABaNgwzubjisGivUyfhOjlmJWJhUcnZqzS6nHjs6qYuj7KUUgooor6w8YKKKKACiiigAoo
ooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAK
KKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKA
CiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiii
gD//2Q==
)jpeg";

std::vector<std::uint8_t> decode_base64(std::string_view encoded) {
    std::array<int, 256> values;
    values.fill(-1);
    constexpr std::string_view alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (std::size_t i = 0; i < alphabet.size(); ++i) {
        values[static_cast<unsigned char>(alphabet[i])] = static_cast<int>(i);
    }

    std::vector<std::uint8_t> out;
    out.reserve(encoded.size() * 3 / 4);
    unsigned accumulator = 0;
    int bits             = 0;
    for (const unsigned char byte : encoded) {
        if (std::isspace(byte)) { continue; }
        if (byte == '=') { break; }
        const int value = values[byte];
        if (value < 0) { throw std::runtime_error("invalid base64 fixture"); }
        accumulator = (accumulator << 6U) | static_cast<unsigned>(value);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<std::uint8_t>(accumulator >> bits));
            accumulator &= (1U << bits) - 1U;
        }
    }
    return out;
}

void expect_pixel(const infernix::media::decode::Image& image, int x, int y,
                  std::array<int, 3> expected, int tolerance) {
    const std::size_t offset = (static_cast<std::size_t>(y) * image.width + x) * 3;
    for (int channel = 0; channel < 3; ++channel) {
        const int actual = image.rgb[offset + static_cast<std::size_t>(channel)];
        if (actual < expected[static_cast<std::size_t>(channel)] - tolerance ||
            actual > expected[static_cast<std::size_t>(channel)] + tolerance) {
            throw std::runtime_error("decoded pixel mismatch at (" + std::to_string(x) + ", " + std::to_string(y) +
                                     ") channel " + std::to_string(channel) + ": " + std::to_string(actual) +
                                     ", expected " + std::to_string(expected[static_cast<std::size_t>(channel)]) +
                                     " +- " + std::to_string(tolerance));
        }
    }
}

void test_issue_20_unaligned_jpeg() {
    const std::vector<std::uint8_t> encoded     = decode_base64(issue_20_jpeg_base64);
    const infernix::media::decode::ImageInfo info = infernix::media::decode::inspect_image(encoded, {});
    const infernix::media::decode::Image image    = infernix::media::decode::decode_image(encoded, {});
    if (info.width != image.width || info.height != image.height || image.width != 300 ||
        image.height != 200 || image.rgb.size() != 300U * 200U * 3U) {
        throw std::runtime_error("decoded JPEG dimensions mismatch");
    }

    constexpr std::array<int, 3> blue   = {29, 120, 199};
    constexpr std::array<int, 3> yellow = {255, 200, 1};
    expect_pixel(image, 0, 0, blue, 3);
    expect_pixel(image, 299, 0, blue, 3);
    expect_pixel(image, 0, 199, blue, 3);
    expect_pixel(image, 299, 199, blue, 3);
    expect_pixel(image, 150, 100, yellow, 4);

    const infernix::media::decode::VideoInfo video_info =
        infernix::media::decode::inspect_video(encoded, {}, 2.0, 4, 16);
    const infernix::media::decode::Video video =
        infernix::media::decode::decode_video(encoded, {}, 2.0, 4, 16);
    if (video_info.width != video.width || video_info.height != video.height ||
        video_info.sampled_frames != static_cast<int>(video.frames.size()) ||
        video_info.indices != video.indices) {
        throw std::runtime_error("inspected video geometry differs from decoded video");
    }
}

// Candidates RX-81: 32x32 FFV1 Matroska, five pictures at 2 fps with a 3.5 s PCM track (ffmpeg testsrc and
// anullsrc, bitexact), so the container outlasts its video: a 2 fps plan of seven indices (0-6) whose last two the
// decoder never reaches. The scan keeps five, and both paths return those five indices, not the seven planned.
constexpr std::string_view short_video_long_audio_base64 = R"mkv(
GkXfo6NChoEBQveBAULygQRC84EIQoKIbWF0cm9za2FCh4EEQoWBAhhTgGcBAAAAAAAb5RFNm3TAv4SqYZRETbuLU6uEFUmpZlOs
gaFNu4tTq4QWVK5rU6yBzE27jFOrhBJUw2dTrIIBrk27jFOrhBxTu2tTrIIbyewBAAAAAAAAUwAAAAAAAAAAAAAAAAAAAAAAAAAA
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAFUmpZqa/hCMXE+Eq
17GDD0JATYCETGF2ZldBhExhdmZEiYhAq1gAAAAAABZUrmtA3L+EzKtz2q4BAAAAAAAAgNeBAXPFiAAAAAAAAAABnIEAIrWcg3Vu
ZIiBAIaGVl9GRlYxg4EBI+ODhB3NZQDglLCBILqBIJqBAlWwiFWxgQBVuYECVe6BAOwBAAAAAAAAAgAAY6KqVhnoM+w9/PJqwG9D
uU1uAmZ0y1KluUIFAQ6oKQpHtr6iP+JyOgy4sgOJrgEAAAAAAABE14ECc8WIAAAAAAAAAAKcgQAitZyDdW5kiIEAho1BX1BDTS9J
TlQvTElUg4EC4ZGfgQG1iECPQAAAAAAAYmSBCFXugQASVMNnQIu/hKGWvElzc7JjwItjxYgAAAAAAAAAAWfIoUWjiERVUkFUSU9O
RIeTMDA6MDA6MDIuNTAwMDAwMDAwAHNzzWPAi2PFiAAAAAAAAAACZ8iYRaOHRU5DT0RFUkSHi0xhdmMgcGNtX3U4Z8ihRaOIRFVS
QVRJT05Eh5MwMDowMDowMy41MDAwMDAwMDAAH0O2dVmEv4TiUe3+54EAo0KYgQAAgPwVgPAADjKAAOsYxAenOYAD6ev3K8fqv5x4
AHz/QADznKW4LK74AHy+MEkxglJcAB6AAHXD1/7Z+yB9rpV9QYeD1tVAAHpD6XmP0AA6f4QAHxkH8F+pEweBzwO8FeB8AABfAIWt
M+493oAAAcZQAB1jGID05zAJylleAB8/wAD6Uf8MMMsMMAAHywAHpCEAAOv0lYycKMnB8VQAD5W5cAAHnAAB6yB8IHGsh8AAekH1
RWMAB5gEPX37yAPwAHz9oAHyAfPzn7H189+P/8AAAGYAcqUYh5wck4AD4yAAOsoAA6xjEAjGMQAH0+v9K8f/H648AD58n/19f/4A
HyAA+Mn4F6AAEoAEUAAEoAAlAB4DgADVVJwAEayuqGtAAFU+Y2ABYAB8pAABUCTCvMYH8Pl8AAqgAZJjPQACoAA919jAAGcjjjkr
J5PSVk5/6316++t///9f/////////4ABzAAEp5YAAQgABLACIAAuSQABG5YLQACqAAVT4AAqgAFUBpgAfOZJDjgAHykUIAHx3AAC
mAAWag8fDgAHxllliYAB6APYNHxukbp0GXDIUsAAANkAbOzGVBC/PQAFxlAAHWMYgEYxiA50leAB8/gAH0o+oYYZYYYAAPlz8///
PH18GZgACUAHAAEh6bQT0bIAAW1gcACuAf4RgAFU+Y2ABZIIPwJMK8xgfY+XwACoABdGM9AAKoADyYF4AAZAAfKOOOSsvJ6SsnP/
W++vn1v///r7/////////wABKAAJQABKCIAAlkAAOqwADcgc7aAQAD5gAFUAAqnwABVAAKoDQAD5xySHHAH+RQgAfHcAAKYABVAl
Cyjg/I440AAPOwyB3H0kgXNBYAD5WgkDh4AAANYAwBW7X6NEBIIAAICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAo0JPgQH0AHyVgPHqUpAPTnMBytan49fSGMYxjEfSvtGMaxjAAD5foB7WtNwv91+/jCrjCtXe4+wu/uz0
oft6q8o4+H160fsfp8x6vv+EPqj/BHxSMXhfhfhPhPAAAFUADU7oiT3egD1DDCEMMMI+jjjCOFhYRAxxxxxxxAAfD8H/R/yyy0yy
SAAe7fsEEMg/z41xxng+XvxbeD4gAIKH8IGjsnsPsT1VY34EHrr7ZB8D59r7D2/OfQenz3y//wAAWgCFCXdKnByTh8QcN9nOYDla
1AKyjE+31+JZZJJJJB8se6SOOeOOMAD3+H/+H+L4vi8AD4APFfgfY8AAlAJ2+4JgBDmgIAAjVmhEHuX2N1LLLP2fL64ysRwJwQ9g
XjwAC5MbAAAVEjjtK6ZLn33H4qqzP//jfjVVbP//jfEqq2f//E+JVVwAHiW4A4CUGCPwABdAABvXAVcw4ARbS46mmmmAA+UjnDw0
MAexYvwAGYBw6X3HHGAB8JKAz9Afx+T2up8NLRhpNwAAwQAXWiN4EL89H3OUgCUIQAfnOYDXQiOKKKKKIAD4fB8V9JZZaZZZQAPd
w////Pfj4GFFRRdhVQCAAHVRMCgAFtMUVoPsxr7qBgYGgzhjYGFeOBOD4Li0dgAZdnZAACrDH3S2ZIsVZ9wn5/n//4P4P+///B+D
/v//wfg/8AA67tgOOp5oAAdJQHWQYA8mBAPBA6gwYMEAD50ssOG+AAKo9Q4XgAGYOzhdAAK4YjAAfahi4+TDQeHi8qgvNFR92iYc
eAAAuwA82Wuwo0I6gQPoAHyVgPHilKAN3vcBjOcny9e6OOOc5zHur4TnO8pSAA+H6Ad5zjcR/dfj4xDxiGru8e4W+uzsovtrV1Sy
8vXrR9S+lzHa9f4Q96X8EelMyeJ+J+I+I8AAAFUAe3baUj3egDxDDCEMMMI+jjjCOLi4pAx55555pgAPZ+D/o/5Mmm2migAD1b6g
gikH9Vx3GjPB9e+lt4PKAAgo3wgafJ4j3H9Vcb6CD118sg8x6e18B5fnPcPD572f/4AAAFsAOrbkdJwck4eUPDvMIQAIRjEAjGMT
3/XwmmlllllHqx5pZZaZaUAA93i//i/i/E+TwAPcA6V+AuAObVu2btv2GYpx88dA8k88887gAAqgAZJhXltlY2BhDRGE++2G3DJG
AAFgACowrzHfJ8/uNV8/r5/jVfP6+f41fl/8vx/wALrfdaMoQBq+bKRFhQYB5qKJ56gQAPfHjxwZMmjAAKiuqAaFricEbjoB+m20
Zn0PM/Pe2fw4psOLeAAAtADnpsVSEL89LzWtQCkoxAenOYDXRtVVVVNNIAHp+Dzo7q66766qgAPRx////Pfb4CDpItrOkB/zTEAA
UYsIAAKQEbDhwoUL6AAVAACourS2ys7Iuh72U9FIu26IAAJgAXJlYl+fJ8/4v/P18/i/5+vv4v+//fxP4AD2onnHMIBANwAD1gpn
nkCQixYkSSBAA9MWL0wqikD0QAAqqCcBnPuJKA6AfKdKOJx6mFC+i5hOaJj4tERzwAAAsgDcj4Jto0QEggQAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICjQjqBBdwAfJWA8dsYwAvrWgFt72ez16JZZZZZaj0V6q1rilKA
Ae79AOd71uL/vfb4xfxi3u5x3hb67OTP7a1cU8/P160fE/pcxyvH+EPTP+CPLQzeL+L+K+K8AABUAGcAA3s93oA7QwwhDBBAP4oo
gij4+OQMuXLrrqqAA9H4P+j/mzZtG2ywADzb4ggjkH8qo/Cm8H174W/B2QAEGT8IGnydY8yvVXG+Ag9e92Qdo8Pa9Q7vznoHZ895
v/8AAFoAdD+bbZwck57ouL9ZzmAThCAD85yPD9eKeeeeeecdzHYnntq1rAAezx//x/x/jfG8B3Hh/gJYaNV8lVAIPjhsCQABqIwA
ANA61NOzIvrgABVE0arSw0s9uDrLbM6nPVsQ7rMss///B9/B//g4/wf/4OL8P/8OL4AEzqkZ7rQGYAB0gwQCAAIkgEAdiqoGyuIA
/VdUWPPAIlpZFwAPZLLTJVVAO0SOAAFWcz4HOfozdR05KMOPGAAAsQARsie8EL89LvWtQCspSAdpSgDPRltttttlgAHm+Dzo7r77
877rgAPJz////PfT4HJRRw2yszEEnOAACUAOmIZQRscfjIxMAABUroZy8uMrHbxAkWBecAAfKSTDPYxEO15ZZ5//j9H8f/8fE+P/
+eJ8//54ngALOaQu30zAAL4AAkA1lCWYAADQJSOoOjQhAPgABUUE5cPNsQCRMWmgAHljjjgoABTTq4DxDuD6Jx4mPH8Pdg+aNj2t
GxzwAAC3ADiBJQOjQkmBB9AAfJWA8dNa0ArzewFO94eb14p555555x4q8k881U1rAAez9AN+c5uO/ufT4x3xjnu3xzhb67NzT7a1
bVNPT160e1Ppcxuu3+EPHT+CO7U0eP+P+O+O8AAAVQBMvXQ+Pd6AOkMMIQwQQBBDDCEMnJySBnz58+fOuAA8n4P+j/o0aNWjQoAN
u9oIJJB/KqfhTeD697Lfg5oAH+Z8IGnyco7zfVXG9gg9c9WQc47Pa8g6vzniHR894P/8AABaAEQp536cHJOeqPj/GtKAFJSkA7Sl
DpfXUtttttttHOxyrbLMLLLAAPN5P/5P5PyPkeA6js/wPRoyGblgIBNQKKJs6sLOAcgwW1loZlk+fDIxdoONhhI3cAAqgAPdgXmE
esbCwf//f///w//+D///8P//g///+H//wf//+A/n2bAn2ggEJwAAJFmj9lgkAB86mmJkut4ADOSJNMBzcMMAAPPUc9kR5wHo2NAA
CrWZ7DXOz7VP0458OPGAAAC1AM8UqQgQvz0uV73AL1rUBq1rAL9I06dPPPLIADwfB30dVWrVs1amgAHe4////PfD4GNIPrCH0RN8
F2xwi9ABjECRPGNhYF5ZPR6Y17tXr164B3V60fuV0AAVAAHoxrzHxMbCwVVqrViSSSS/nVaq1YSSSSS+dVqrVgpJJJL51WqtWCl/
/+ATyxwGG8UIAB1UgcQgAEbjidLK9aPHpgwAO6srDKtWrVQBza66gAeGw7assUAPaQjA5Bx2uXJ8/sHzSt9LSs1UAADBABVRyPWj
RASCCACAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgKNBsIIMAICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgBxTu2uXv4TUOXjXu4+zgQC3iveBAfGCAj/wgQk=)mkv";

void test_short_video_tail() {
    const std::vector<std::uint8_t> encoded = decode_base64(short_video_long_audio_base64);
    const auto info  = infernix::media::decode::inspect_video(encoded, {}, 2.0, 4, 16);
    const auto video = infernix::media::decode::decode_video(encoded, {}, 2.0, 4, 16);
    const std::vector<int> kept = {0, 1, 2, 3, 4};
    if (info.sampled_frames != 5 || video.frames.size() != 5U) {
        throw std::runtime_error("short video: expected five sampled frames, got " +
                                 std::to_string(info.sampled_frames) + " and " + std::to_string(video.frames.size()));
    }
    if (info.indices != kept || video.indices != kept) {
        throw std::runtime_error("short video: the returned indices are not the five frames kept (" +
                                 std::to_string(info.indices.size()) + " and " + std::to_string(video.indices.size()) +
                                 " indices)");
    }
}

// Pillow's pixels (libjpeg islow IDCT, fancy upsampling): every fixture byte-exact, through both
// the probe and the decoder.
void expect_image(std::span<const std::uint8_t> encoded, int width, int height,
                  std::span<const std::uint8_t> expected, std::string_view name) {
    const auto info  = infernix::media::decode::inspect_image(encoded, {});
    const auto image = infernix::media::decode::decode_image(encoded, {});
    if (info.width != width || info.height != height || image.width != width ||
        image.height != height || image.rgb.size() != expected.size()) {
        throw std::runtime_error(std::string(name) + ": JPEG geometry mismatch");
    }
    const auto header = infernix::media::decode::read_image_size(encoded);
    if (!header || header->width != width || header->height != height) {
        throw std::runtime_error(std::string(name) + ": the size read from the JPEG's headers differs");
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (image.rgb[i] != expected[i]) {
            throw std::runtime_error(std::string(name) + ": JPEG RGB mismatch at byte " +
                                     std::to_string(i));
        }
    }
}

void test_jpeg_references() {
    for (const auto& fixture : jpeg_fixtures::cases) {
        const auto encoded  = decode_base64(fixture.encoded);
        const auto expected = decode_base64(fixture.rgb);
        expect_image(encoded, fixture.width, fixture.height, expected, fixture.name);
    }
}

// WebP (lossless, lossy at both parities of width and height, animated, with alpha), GIF (static, animated) and
// transparent PNG (RGBA, gray + alpha, palette + tRNS) against Pillow's RGB8 of the first frame, as transformers'
// load_image returns it (candidates MJ-01: the Launcher accepts them and no test decoded WebP or GIF). Every case
// equals Pillow's pixels, alpha dropped as most engines drop it (llama.cpp, Ollama, LMDeploy, mlx-vlm, TGI; vLLM,
// SGLang and TensorRT-LLM composite instead): lossy WebP through libwebp's upsampling and conversion, PNG through
// the native decoder where the build has it, the rest through FFmpeg.
void expect_error(std::span<const std::uint8_t> encoded, const infernix::media::decode::Policy& policy,
                  infernix::media::decode::ErrorKind kind);

void test_webp_gif_references() {
    std::string failures;
    for (const auto& fixture : webp_gif_fixtures::cases) {
        const auto encoded  = decode_base64(fixture.encoded);
        const auto expected = decode_base64(fixture.rgb);
        const std::string name(fixture.name);
        if (name.starts_with("webp animated") && !infernix::media::decode::animated_webp_supported()) {
            // FFmpeg before 8 (Ubuntu 24.04's 6.1) cannot decode it: both calls refuse it, naming what it needs.
            for (const bool inspect : {true, false}) {
                try {
                    if (inspect) {
                        (void)infernix::media::decode::inspect_image(encoded, {});
                    } else {
                        (void)infernix::media::decode::decode_image(encoded, {});
                    }
                    failures += " " + name + " (decoded without an animated WebP decoder)";
                } catch (const infernix::media::decode::Error& error) {
                    if (error.kind() != infernix::media::decode::ErrorKind::InvalidInput ||
                        std::string_view(error.what()).find("FFmpeg 8") == std::string_view::npos) {
                        failures += " " + name + " (refused as: " + error.what() + ")";
                    }
                }
            }
            continue;
        }
        const auto info     = infernix::media::decode::inspect_image(encoded, {});
        const auto image    = infernix::media::decode::decode_image(encoded, {});
        if (info.width != fixture.width || info.height != fixture.height || image.width != fixture.width ||
            image.height != fixture.height || image.rgb.size() != expected.size()) {
            throw std::runtime_error(name + ": geometry mismatch");
        }
        int worst = 0;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            worst = std::max(worst, std::abs(static_cast<int>(image.rgb[i]) - static_cast<int>(expected[i])));
        }
        if (worst != 0) { failures += " " + name + " (largest channel difference " + std::to_string(worst) + ")"; }
        // keep_alpha: the same colour samples, an alpha plane of the image's size or none.
        infernix::media::decode::Policy keep;
        keep.keep_alpha  = true;
        const auto kept = infernix::media::decode::decode_image(encoded, keep);
        const bool transparent = name.find("alpha") != std::string::npos || name.find("rgba") != std::string::npos ||
                                 name.find("trns") != std::string::npos;
        if (kept.rgb != image.rgb || (transparent && kept.alpha.empty()) ||
            (!kept.alpha.empty() && kept.alpha.size() != static_cast<std::size_t>(fixture.width) * fixture.height)) {
            failures += " " + name + " (keep_alpha changed the colours or sized its alpha plane wrong)";
        }
        // One pixel under the image's own count is refused as over the budget (audit 2026-11-17 SV-05: the FFmpeg
        // decoders now meet the budget before they allocate a frame, from the declared size and the codec's limit).
        expect_error(encoded,
                     {.max_decoded_pixels = static_cast<std::uint64_t>(fixture.width) * fixture.height - 1},
                     infernix::media::decode::ErrorKind::BudgetExceeded);
    }
    if (!failures.empty()) { throw std::runtime_error("RGB differs from Pillow's:" + failures); }
}

// EXIF orientations 1..8 against ImageOps.exif_transpose().
void test_jpeg_orientation() {
    const auto& fixture = jpeg_fixtures::cases[2];
    const auto encoded  = decode_base64(fixture.encoded);
    for (int orientation = 1; orientation <= 8; ++orientation) {
        // EXIF IFD0 with one SHORT Orientation entry, little endian.
        std::array<std::uint8_t, 36> exif = {
            0xff, 0xe1, 0x00, 0x22, 'E', 'x', 'i', 'f', 0, 0, 'I', 'I', 42, 0, 8, 0, 0, 0,
            1,    0,    0x12, 0x01, 3,   0,   1,   0,   0, 0, 1,   0,   0,  0, 0, 0, 0, 0};
        exif[28]      = static_cast<std::uint8_t>(orientation);
        auto oriented = encoded;
        oriented.insert(oriented.begin() + 2, exif.begin(), exif.end());
        const auto expected = decode_base64(jpeg_fixtures::orientation_rgb[orientation - 1]);
        const bool swap     = orientation >= 5;
        expect_image(oriented, swap ? fixture.height : fixture.width,
                     swap ? fixture.width : fixture.height, expected,
                     "EXIF orientation " + std::to_string(orientation));
    }
}

// RX-371: 0xff fill bytes may precede any marker (JPEG B.1.1.2); the Exif APP1 behind them still orients the image,
// in the probe and the decode. A non-length marker (RSTn is not valid here, TEM 0x01 is) before it is skipped too.
void test_jpeg_marker_fill_bytes() {
    const auto& fixture = jpeg_fixtures::cases[2];
    const auto encoded  = decode_base64(fixture.encoded);
    constexpr int orientation         = 6;
    std::array<std::uint8_t, 36> exif = {
        0xff, 0xe1, 0x00, 0x22, 'E', 'x', 'i', 'f', 0, 0, 'I', 'I', 42, 0, 8, 0, 0, 0,
        1,    0,    0x12, 0x01, 3,   0,   1,   0,   0, 0, orientation, 0, 0, 0, 0, 0, 0, 0};
    for (const std::size_t fill : {1U, 3U}) {
        for (const bool tem : {false, true}) {
            auto filled = encoded;
            std::vector<std::uint8_t> insert;
            if (tem) { insert.insert(insert.end(), {0xff, 0x01}); }
            insert.insert(insert.end(), fill, 0xff);
            insert.insert(insert.end(), exif.begin(), exif.end());
            filled.insert(filled.begin() + 2, insert.begin(), insert.end());
            expect_image(filled, fixture.height, fixture.width, decode_base64(jpeg_fixtures::orientation_rgb[orientation - 1]),
                         "EXIF behind " + std::to_string(fill) + " fill byte(s)");
        }
    }
}

void expect_throws_invalid_argument(std::function<void()> fn, const char* what) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(std::string("expected invalid_argument, got success: ") + what);
}

// DR-976: the Exif APP1 behind more than 1 MiB of other APP segments still orients the image (segments are skipped by
// their lengths), in the probe and the decode.
void test_jpeg_orientation_after_large_app_segments() {
    const auto& fixture = jpeg_fixtures::cases[2];
    const auto encoded  = decode_base64(fixture.encoded);
    constexpr int orientation         = 6;
    std::array<std::uint8_t, 36> exif = {
        0xff, 0xe1, 0x00, 0x22, 'E', 'x', 'i', 'f', 0, 0, 'I', 'I', 42, 0, 8, 0, 0, 0,
        1,    0,    0x12, 0x01, 3,   0,   1,   0,   0, 0, orientation, 0, 0, 0, 0, 0, 0, 0};
    std::vector<std::uint8_t> insert;
    for (int segment = 0; segment < 17; ++segment) { // 17 x 65,535 bytes of APP2 payload: past 1 MiB
        insert.insert(insert.end(), {0xff, 0xe2, 0xff, 0xff});
        insert.insert(insert.end(), 65'533U, std::uint8_t{0});
    }
    insert.insert(insert.end(), exif.begin(), exif.end());
    auto padded = encoded;
    padded.insert(padded.begin() + 2, insert.begin(), insert.end());
    expect_image(padded, fixture.height, fixture.width, decode_base64(jpeg_fixtures::orientation_rgb[orientation - 1]),
                 "EXIF behind 17 large APP segments");
}

// RX-624: the raw RGB writer refuses what the reader refuses (a side above 65,536), and round-trips the limit.
void test_raw_rgb_side_limit() {
    namespace md = infernix::media::decode;
    const std::vector<std::uint8_t> row(65'536U * 3U, 7);
    const auto encoded = md::encode_raw_rgb(65'536, 1, row);
    if (md::inspect_image(encoded, {}).width != 65'536) { throw std::runtime_error("raw RGB at the side limit did not round-trip"); }
    expect_throws_invalid_argument([&] { (void)md::encode_raw_rgb(65'537, 1, std::vector<std::uint8_t>(65'537U * 3U)); },
                                   "raw RGB wider than the reader's limit");
    expect_throws_invalid_argument([&] { (void)md::encode_raw_rgb(1, 65'537, std::vector<std::uint8_t>(65'537U * 3U)); },
                                   "raw RGB taller than the reader's limit");
}

// RX-566: the resize result does not depend on the caller's floating-point rounding mode.
void test_resize_rounding_mode() {
    namespace md = infernix::media::decode;
    md::Image input;
    input.width  = 2;
    input.height = 1;
    input.rgb    = {0, 0, 0, 1, 1, 1}; // the two pixels average to exactly 0.5: a tie
    const int saved = std::fegetround();
    std::vector<std::vector<std::uint8_t>> results;
    for (const int mode : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
        std::fesetround(mode);
        results.push_back(md::resize_bicubic(input, 1, 1).rgb);
        const int after = std::fegetround();
        std::fesetround(saved);
        if (after != mode) { throw std::runtime_error("resize_bicubic changed the caller's rounding mode"); }
    }
    for (const auto& result : results) {
        if (result != results.front() || result != std::vector<std::uint8_t>{0, 0, 0}) {
            throw std::runtime_error("a resize tie rounded differently under another floating-point mode");
        }
    }
}

// The two passes by their definition, every row of the first kept (resize.h states the arithmetic).
std::vector<std::uint8_t> resized_by_definition(const infernix::media::decode::Image& input, int width, int height) {
    const auto pass = [](const std::vector<std::uint8_t>& from, int lines, int length, int out) { // `length` samples a line become `out`
        std::vector<std::uint8_t> to(static_cast<std::size_t>(lines) * out * 3);
        const double scale = static_cast<double>(length) / out, wide = std::max(scale, 1.0);
        for (int d = 0; d < out; ++d) {
            const double center = scale * (d + 0.5);
            const int begin = std::max(static_cast<int>(center - 2.0 * wide + 0.5), 0), end = std::min(static_cast<int>(center + 2.0 * wide + 0.5), length);
            std::vector<float> weights;
            double sum = 0.0;
            for (int s = begin; s < end; ++s) {
                const double x = std::abs((s - center + 0.5) * (1.0 / wide));
                const double w = x < 1.0 ? (1.5 * x - 2.5) * x * x + 1.0 : x < 2.0 ? ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0 : 0.0;
                weights.push_back(static_cast<float>(w));
                sum += w;
            }
            for (float& w : weights) { w = static_cast<float>(w / sum); }
            for (int line = 0; line < lines; ++line) {
                for (int c = 0; c < 3; ++c) {
                    float value = 0.0F;
                    for (int s = begin; s < end; ++s) {
                        value += weights[static_cast<std::size_t>(s - begin)] * from[(static_cast<std::size_t>(line) * length + s) * 3 + c];
                    }
                    to[(static_cast<std::size_t>(line) * out + d) * 3 + c] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::nearbyint(value)), 0, 255));
                }
            }
        }
        return to;
    };
    const auto turned = [](const std::vector<std::uint8_t>& from, int rows, int cols) {
        std::vector<std::uint8_t> to(from.size());
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                for (int c = 0; c < 3; ++c) { to[(static_cast<std::size_t>(x) * rows + y) * 3 + c] = from[(static_cast<std::size_t>(y) * cols + x) * 3 + c]; }
            }
        }
        return to;
    };
    const auto across = pass(input.rgb, input.height, input.width, width);
    return turned(pass(turned(across, input.height, width), width, input.height, height), width, height);
}

// IC-D276: the resize keeps only the rows it still needs, with the result of one that keeps all; a side beyond the limit is refused.
void test_resize_rows() {
    namespace md = infernix::media::decode;
    std::mt19937 random(276);
    struct Shape {
        int width, height, out_width, out_height;
    };
    for (const Shape s : {Shape{37, 91, 28, 56}, Shape{91, 37, 224, 28}, Shape{5, 7, 28, 28}, Shape{64, 3, 28, 1}, Shape{1, 400, 1, 3}, Shape{120, 90, 121, 89}}) {
        md::Image input;
        input.width  = s.width;
        input.height = s.height;
        for (int i = 0; i < s.width * s.height * 3; ++i) { input.rgb.push_back(static_cast<std::uint8_t>(random())); }
        const md::Image out = md::resize_bicubic(input, s.out_width, s.out_height);
        if (out.rgb != resized_by_definition(input, s.out_width, s.out_height)) {
            throw std::runtime_error("resize_bicubic of " + std::to_string(s.width) + " x " + std::to_string(s.height) + " differs from its definition");
        }
    }
    md::Image tall;
    tall.width  = 1;
    tall.height = md::kMaxResizeSide + 1;
    tall.rgb.resize(static_cast<std::size_t>(tall.height) * 3);
    try {
        (void)md::resize_bicubic(tall, 28, 28);
    } catch (const md::Error& error) {
        if (error.kind() == md::ErrorKind::BudgetExceeded) { return; }
    }
    throw std::runtime_error("a picture side beyond the limit was resized");
}

// DR-393: eight frames sampled to four pick the same indices under any floating-point rounding mode ([0, 2, 5, 7]:
// 7 i / 3 is 2.33 and 4.67 and an upward mode used to give 3 for the first).
void test_frame_sampling_rounding_mode() {
    namespace md = infernix::media::decode;
    const auto clip = decode_base64(video_extra_fixtures::eight_frame_mkv);
    const int saved = std::fegetround();
    for (const int mode : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
        std::fesetround(mode);
        std::vector<int> indices;
        try {
            indices = md::inspect_video(clip, {}, 4.0, 4, 768).indices;
        } catch (...) {
            std::fesetround(saved);
            throw;
        }
        std::fesetround(saved);
        if (indices != std::vector<int>{0, 2, 5, 7}) {
            throw std::runtime_error("frame sampling changed with the rounding mode " + std::to_string(mode));
        }
    }
}

// RX-588: an estimated frame count below the real one (the container says 0.2 s, the stream holds ten frames at
// 25 fps) is replanned too, so the sampled frames span the whole clip.
void test_underestimated_frame_count() {
    namespace md = infernix::media::decode;
    const auto clip = decode_base64(video_extra_fixtures::underestimated_mkv);
    const md::VideoInfo info = md::inspect_video(clip, {}, 10.0, 4, 768);
    if (info.total_frames != 10 || info.indices != std::vector<int>{0, 3, 6, 9}) {
        throw std::runtime_error("an underestimated frame count was kept: " + std::to_string(info.total_frames) +
                                 " frames, last sampled " + std::to_string(info.indices.empty() ? -1 : info.indices.back()));
    }
    if (md::decode_video(clip, {}, 10.0, 4, 768).indices != info.indices) {
        throw std::runtime_error("decode and inspect disagree on an underestimated clip");
    }
}

// A transport stream that begins between two key frames is read from the first one on, as players do; it was refused whole.
void test_cut_transport_stream() {
    namespace md    = infernix::media::decode;
    const auto clip = decode_base64(video_extra_fixtures::cut_ts);
    const auto got  = md::decode_video(clip, {}, 4.0, 1, 768);
    if (got.indices != std::vector<int>{0, 1, 2, 3}) {
        throw std::runtime_error("a cut transport stream shows " + std::to_string(got.indices.size()) + " frames, not its last four");
    }
}

// FD-39: an MP4 trimmed by a stream copy states twelve frames and shows six. It is sampled on the six, by a picker that
// wants the last one too.
void test_trimmed_frame_count() {
    namespace md = infernix::media::decode;
    const auto clip          = decode_base64(video_extra_fixtures::trimmed_mp4);
    const md::VideoInfo info = md::inspect_video(clip, {}, 10.0, 4, 768);
    if (info.total_frames != 6 || info.indices.empty() || info.indices.back() != 5) {
        throw std::runtime_error("a trimmed clip was sampled on the frames it hides: " + std::to_string(info.total_frames) +
                                 " frames, last sampled " + std::to_string(info.indices.empty() ? -1 : info.indices.back()));
    }
    if (md::decode_video(clip, {}, 10.0, 4, 768).indices != info.indices) {
        throw std::runtime_error("decode and inspect disagree on a trimmed clip");
    }
    const auto ends = md::decode_selected_video(clip, {}, [](int total, double) { return std::vector<int>{0, total - 1}; }, 2);
    if (ends.indices != std::vector<int>{0, 5} || ends.frames.size() != 2) {
        throw std::runtime_error("a picker's last frame of a trimmed clip");
    }
}

// Frames far apart are decoded without what lies between them, and are the frames of a whole decode: closed and open groups of pictures,
// MP4 and Matroska, H.264 and HEVC.
void test_sparse_video() {
    namespace md = infernix::media::decode;
    const std::vector<std::vector<int>> picks{{0, 100, 200}, {39, 40, 41, 159, 239}, {118}, {36, 78, 122, 200, 201, 202, 238}, {0, 239}};
    struct Clip {
        const char* name;
        std::string_view data;
        bool closed; // decoding can begin at each of its key frames
    };
    for (const Clip& c : {Clip{"H.264 with closed groups", video_sparse_fixtures::h264_closed_mp4, true}, Clip{"H.264 with open groups", video_sparse_fixtures::h264_open_mkv, false},
                          Clip{"HEVC with open groups", video_sparse_fixtures::hevc_open_mp4, true}}) {
        const auto clip = decode_base64(c.data);
        const auto pick = [&](const std::vector<int>& wanted) {
            return md::decode_selected_video(clip, {}, [&](int total, double) {
                if (total != 240) { throw std::runtime_error(std::string(c.name) + ": " + std::to_string(total) + " frames"); }
                return wanted;
            }, 240);
        };
        std::vector<int> every(240);
        std::iota(every.begin(), every.end(), 0);
        const std::uint64_t before = md::testing::video_packets_decoded();
        const md::Video whole      = pick(every);
        if (md::testing::video_packets_decoded() - before != 240) { throw std::runtime_error(std::string(c.name) + ": every frame is decoded once"); }
        for (const std::vector<int>& wanted : picks) {
            const std::uint64_t start = md::testing::video_packets_decoded();
            const md::Video some      = pick(wanted);
            const std::uint64_t used  = md::testing::video_packets_decoded() - start;
            if (some.indices != wanted || some.frames.size() != wanted.size() || some.width != whole.width) { throw std::runtime_error(std::string(c.name) + ": other frames"); }
            for (std::size_t i = 0; i < wanted.size(); ++i) {
                const auto at = static_cast<std::size_t>(wanted[i]);
                if (some.frames[i].rgb != whole.frames[at].rgb || some.timestamps[i] != whole.timestamps[at]) {
                    throw std::runtime_error(std::string(c.name) + ": frame " + std::to_string(at) + " is not the whole decode's");
                }
            }
            if (c.closed && used > 160) { throw std::runtime_error(std::string(c.name) + ": " + std::to_string(used) + " of 240 packets decoded for " + std::to_string(wanted.size()) + " frames"); }
        }
    }
}

// DR-473: five seconds of audio beside one second of video do not exceed a two-second video limit.
void test_audio_does_not_extend_video_duration() {
    namespace md = infernix::media::decode;
    const auto clip = decode_base64(video_extra_fixtures::audio_long_mkv);
    md::Policy policy;
    policy.max_video_duration_seconds = 2.0;
    const md::VideoInfo info = md::inspect_video(clip, policy, 4.0, 4, 768);
    if (info.total_frames != 4 || !(info.duration > 0.9 && info.duration < 1.6)) {
        throw std::runtime_error("the audio track's duration was used for the video: " + std::to_string(info.duration) +
                                 " s");
    }
}

// DR-598: one 64x64 and one 16x16 picture retain 4,352 pixels: a 5,000-pixel allowance admits them.
void test_changing_resolution_budget() {
    namespace md = infernix::media::decode;
    const auto clip = decode_base64(video_extra_fixtures::mixed_resolution_mp4);
    md::Policy policy;
    policy.max_decoded_video_pixels = 5000;
    const md::Video video = md::decode_video(clip, policy, 1.0, 2, 2);
    if (video.frames.size() != 2 || video.frames[0].width != 64 || video.frames[1].width != 16) {
        throw std::runtime_error("the mixed-resolution clip did not give its two pictures");
    }
    policy.max_decoded_video_pixels = 4351;
    try {
        (void)md::decode_video(clip, policy, 1.0, 2, 2);
        throw std::runtime_error("4,352 retained pixels passed a 4,351-pixel limit");
    } catch (const md::Error& error) {
        if (error.kind() != md::ErrorKind::BudgetExceeded) { throw; }
    }
}

// A video's kept frames are resized beside each other and beside the decoder: one of them can wait for another. They come in the clip's
// order all the same, the size rule never runs while one is resized, and what a resize throws reaches the caller.
void test_frames_on_several_threads() {
    namespace md = infernix::media::decode;
    const auto fail = [](const std::string& what) { throw std::runtime_error("frames on several threads: " + what); };
    const auto clip = decode_base64(video_extra_fixtures::eight_frame_mkv);
    const md::Video plain = md::decode_video(clip, {}, 100.0, 8, 768);
    std::mutex mutex;
    std::condition_variable changed;
    int inside = 0, most = 0, calls = 0;
    bool size_beside = false;
    md::VideoFit fit{.size =
                         [&](int, const md::ImageInfo& first) {
                             const std::lock_guard lock(mutex);
                             size_beside = size_beside || inside != 0;
                             return first;
                         },
                     .resize = [&](md::Image& frame, const md::ImageInfo&) {
                         std::unique_lock lock(mutex);
                         most = std::max(most, ++inside);
                         changed.notify_all();
                         if (++calls == 1 && std::thread::hardware_concurrency() >= 8) {
                             changed.wait_for(lock, std::chrono::seconds(5), [&] { return most > 1; });
                         }
                         --inside;
                         frame.rgb[0] ^= 0xFF;
                     }};
    const md::Video resized = md::decode_video(clip, {}, 100.0, 8, 768, &fit);
    if (resized.frames.size() != plain.frames.size() || plain.frames.size() != 8U || calls != 8) { fail("frames were lost"); }
    for (std::size_t i = 0; i < plain.frames.size(); ++i) {
        std::vector<std::uint8_t> want = plain.frames[i].rgb;
        want[0] ^= 0xFF;
        if (resized.frames[i].rgb != want) { fail("frame " + std::to_string(i) + " is another one"); }
    }
    if (std::thread::hardware_concurrency() >= 8 && most < 2) { fail("the frames were resized one after another"); }
    if (size_beside) { fail("the size rule ran beside a resize"); }

    std::atomic<int> seen{0};
    fit.resize = [&](md::Image&, const md::ImageInfo&) {
        if (seen.fetch_add(1) >= 2) { throw std::out_of_range("the third resize"); }
    };
    try {
        (void)md::decode_video(clip, {}, 100.0, 8, 768, &fit);
        fail("a resize's error was lost");
    } catch (const std::out_of_range&) {}
}

// A processor's size for the frames (VideoFit): they come resized, as resizing them afterwards gives them, and the pixel limit
// counts them so. A clip that ends before its planned frames, or whose count was an estimate, has the size of the frames kept.
void test_video_fit() {
    namespace md    = infernix::media::decode;
    const auto fail = [](const std::string& what) { throw std::runtime_error("video fit: " + what); };
    const auto same = [&](const std::string& what, const std::vector<std::uint8_t>& clip, double fps, int least, int most, auto&& size) {
        const md::Video plain = md::decode_video(clip, {}, fps, least, most);
        int asked             = 0;
        const md::VideoFit fit{.size   = [&](int frames, const md::ImageInfo& first) { asked = frames; return size(frames, first); },
                               .resize = [](md::Image& frame, const md::ImageInfo& to) {
                                   if (frame.width != to.width || frame.height != to.height) { frame = md::resize_bicubic(frame, to.width, to.height, {}); }
                               }};
        const int kept            = static_cast<int>(plain.frames.size());
        const md::ImageInfo wants = size(kept, {plain.width, plain.height});
        const md::Video fitted    = md::decode_video(clip, {}, fps, least, most, &fit);
        if (asked != kept) { fail(what + ": the size was taken for " + std::to_string(asked) + " frames, not " + std::to_string(kept)); }
        if (fitted.frames.size() != plain.frames.size() || fitted.indices != plain.indices || fitted.timestamps != plain.timestamps ||
            fitted.width != plain.width || fitted.height != plain.height) {
            fail(what + ": other frames than without it");
        }
        for (std::size_t i = 0; i < fitted.frames.size(); ++i) {
            const md::Image after = md::resize_bicubic(plain.frames[i], wants.width, wants.height, {});
            if (fitted.frames[i].width != wants.width || fitted.frames[i].height != wants.height || fitted.frames[i].rgb != after.rgb) {
                fail(what + ": frame " + std::to_string(i) + " is not the resized one");
            }
        }
        // The limit holds the kept pixels, or the source's where a fit made a frame larger, for the decode and the probe.
        std::uint64_t pixels = 0;
        for (const md::Image& frame : plain.frames) {
            pixels += static_cast<std::uint64_t>(std::min(frame.width * frame.height, wants.width * wants.height));
        }
        const md::VideoFit probe{.size = size, .resize = {}};
        for (const bool enough : {true, false}) {
            md::Policy policy;
            policy.max_decoded_video_pixels = enough ? pixels : pixels - 1;
            for (const bool decode : {true, false}) {
                bool taken = true;
                try {
                    if (decode) {
                        (void)md::decode_video(clip, policy, fps, least, most, &fit);
                    } else if (md::inspect_video(clip, policy, fps, least, most, &probe).sampled_frames != kept) {
                        fail(what + ": the probe counts other frames");
                    }
                } catch (const md::Error& error) {
                    if (error.kind() != md::ErrorKind::BudgetExceeded) { throw; }
                    taken = false;
                }
                if (taken != enough) { fail(what + (enough ? ": refused at its own size" : ": one pixel too many was taken")); }
            }
        }
    };
    const auto fixed     = [](int, const md::ImageInfo&) { return md::ImageInfo{8, 8}; };
    const auto by_number = [](int frames, const md::ImageInfo& first) { return md::ImageInfo{first.width / 2, 4 * frames}; };
    const auto larger    = [](int, const md::ImageInfo& first) { return md::ImageInfo{first.width + 8, first.height + 6}; };
    same("mixed resolutions", decode_base64(video_extra_fixtures::mixed_resolution_mp4), 1.0, 2, 2, fixed);
    same("a size above the source's", decode_base64(short_video_long_audio_base64), 2.0, 2, 768, larger);
    same("five of seven planned frames", decode_base64(short_video_long_audio_base64), 2.0, 2, 768, by_number);
    same("an estimated count", decode_base64(video_png_fixtures::vfr_mkv), 2.0, 4, 768, by_number);
    // A size the estimate's many frames cannot have and the real ones can: only the real count is judged.
    same("a size refused for the estimate", decode_base64(video_png_fixtures::vfr_mkv), 2.0, 4, 768, [](int frames, const md::ImageInfo&) {
        if (frames > 5) { throw std::invalid_argument("too many frames for any size"); }
        return md::ImageInfo{8, 8};
    });
}

// DR-193: a WebP's EXIF orientation is read from its RIFF container, for the probe and the decode.
void test_webp_exif_orientation() {
    namespace md = infernix::media::decode;
    const auto plain = decode_base64(webp_gif_fixtures::cases[0].encoded); // lossless, 21 x 14
    const auto put32 = [](std::vector<std::uint8_t>& out, std::uint32_t value) {
        for (int i = 0; i < 4; ++i) { out.push_back(static_cast<std::uint8_t>(value >> (8 * i))); }
    };
    const auto put24 = [](std::vector<std::uint8_t>& out, std::uint32_t value) {
        for (int i = 0; i < 3; ++i) { out.push_back(static_cast<std::uint8_t>(value >> (8 * i))); }
    };
    // VP8X (EXIF flag, canvas 21 x 14), the original image chunk, then an EXIF chunk with Orientation 6.
    std::vector<std::uint8_t> body{'W', 'E', 'B', 'P', 'V', 'P', '8', 'X'};
    put32(body, 10);
    body.push_back(0x08);
    body.insert(body.end(), {0, 0, 0});
    put24(body, 20);
    put24(body, 13);
    body.insert(body.end(), plain.begin() + 12, plain.end());
    const std::array<std::uint8_t, 26> tiff = {'I', 'I', 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0,
                                               6,   0,   0,  0, 0, 0, 0, 0};
    body.insert(body.end(), {'E', 'X', 'I', 'F'});
    put32(body, static_cast<std::uint32_t>(tiff.size()));
    body.insert(body.end(), tiff.begin(), tiff.end());
    std::vector<std::uint8_t> wrapped{'R', 'I', 'F', 'F'};
    put32(wrapped, static_cast<std::uint32_t>(body.size()));
    wrapped.insert(wrapped.end(), body.begin(), body.end());

    const md::Image upright = md::decode_image(plain, {});
    const md::ImageInfo info = md::inspect_image(wrapped, {});
    const md::Image turned   = md::decode_image(wrapped, {});
    if (info.width != 14 || info.height != 21 || turned.width != 14 || turned.height != 21) {
        throw std::runtime_error("a WebP's EXIF orientation 6 did not turn the geometry");
    }
    for (int y = 0; y < upright.height; ++y) {
        for (int x = 0; x < upright.width; ++x) { // orientation 6: (x, y) lands at (height - 1 - y, x)
            const std::size_t from = (static_cast<std::size_t>(y) * upright.width + x) * 3;
            const std::size_t to   = (static_cast<std::size_t>(x) * turned.width + (upright.height - 1 - y)) * 3;
            if (!std::equal(upright.rgb.begin() + from, upright.rgb.begin() + from + 3, turned.rgb.begin() + to)) {
                throw std::runtime_error("a WebP's EXIF orientation 6 did not turn the pixels");
            }
        }
    }
}

// FFmpeg (the video path) interpolates chroma to every column, so the last column of an odd-width
// 4:2:0 frame keeps its colour.
void test_ffmpeg_odd_width() {
    const auto& fixture = jpeg_fixtures::cases[0];
    const auto encoded  = decode_base64(fixture.encoded);
    const auto video    = infernix::media::decode::decode_video(encoded, {}, 2.0, 1, 1);
    if (video.frames.size() != 1 || video.width != fixture.width ||
        video.height != fixture.height) {
        throw std::runtime_error("odd-width JPEG video geometry mismatch");
    }
    for (int y = 0; y < fixture.height; ++y) {
        expect_pixel(video.frames[0], fixture.width - 1, y, {29, 120, 199}, 3);
    }
}

void expect_error(std::span<const std::uint8_t> encoded,
                  const infernix::media::decode::Policy& policy,
                  infernix::media::decode::ErrorKind kind) {
    for (const bool inspect : {false, true}) {
        try {
            if (inspect) {
                (void)infernix::media::decode::inspect_image(encoded, policy);
            } else {
                (void)infernix::media::decode::decode_image(encoded, policy);
            }
        } catch (const infernix::media::decode::Error& error) {
            if (error.kind() == kind) { continue; }
            throw std::runtime_error("incorrect media error category");
        }
        throw std::runtime_error("invalid or over-budget JPEG was accepted");
    }
}

// Truncation (Pillow rejects it; libjpeg alone would pad the image), budgets, and cancellation
// through the checkpoint, after which the decoder is still usable.
void test_jpeg_errors() {
    using namespace infernix::media::decode;
    const auto& fixture = jpeg_fixtures::cases[0];
    const auto encoded  = decode_base64(fixture.encoded);
    expect_error(std::span(encoded).first(encoded.size() - 2), {}, ErrorKind::InvalidInput);
    expect_error(std::span(encoded).first(encoded.size() - 16), {}, ErrorKind::InvalidInput);
    expect_error(std::span(encoded).first(8), {}, ErrorKind::InvalidInput);
    expect_error(encoded, {.max_bytes = encoded.size() - 1}, ErrorKind::BudgetExceeded);
    expect_error(
        encoded,
        {.max_decoded_pixels = static_cast<std::uint64_t>(fixture.width) * fixture.height - 1},
        ErrorKind::BudgetExceeded);

    struct Cancelled {};

    for (const bool inspect : {false, true}) {
        int checkpoints = 0;
        Policy policy{.checkpoint = [&] {
            if (++checkpoints == 3) { throw Cancelled{}; }
        }};
        try {
            if (inspect) {
                (void)inspect_image(encoded, policy);
            } else {
                (void)decode_image(encoded, policy);
            }
            throw std::runtime_error("JPEG cancellation was ignored");
        } catch (const Cancelled&) {}
    }
    expect_image(encoded, fixture.width, fixture.height, decode_base64(fixture.rgb), fixture.name);
}

// FFmpeg's swscaler reports the yuvj420p input of every JPEG-coded video frame. With a handler
// installed the line reaches it whole, without FFmpeg's "[name @ address]" prefix or line break,
// instead of stderr; clearing the handler hands back the one installed.
// IC-D300: some formats FFmpeg reads are texts that name other files or addresses, and a request's bytes are a stranger's. A
// playlist in place of a picture opened the picture it named in the working folder. Only formats that hold their own pixels
// are read.
void test_media_names_no_other_file() {
    using infernix::media::decode::ErrorKind;
    const std::string beside = "infernix_media_decode_beside.jpg";
    const std::vector<std::uint8_t> jpeg = decode_base64(issue_20_jpeg_base64);
    {
        std::ofstream file(beside, std::ios::binary);
        file.write(reinterpret_cast<const char*>(jpeg.data()), static_cast<std::streamsize>(jpeg.size()));
    }
    struct Remove {
        const std::string& name;
        ~Remove() { std::remove(name.c_str()); }
    } remove{beside};
    if (infernix::media::decode::decode_image(jpeg, {}).width != 300) { throw std::runtime_error("the picture itself does not decode"); }
    for (const std::string& text :
         {"ffconcat version 1.0\nfile " + beside + "\n", "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\n" + beside + "\n#EXT-X-ENDLIST\n",
          std::string("v=0\no=- 0 0 IN IP4 127.0.0.1\ns=x\nc=IN IP4 127.0.0.1\nt=0 0\nm=video 5004 RTP/AVP 96\na=rtpmap:96 H264/90000\n")}) {
        const std::vector<std::uint8_t> bytes(text.begin(), text.end());
        expect_error(bytes, {}, ErrorKind::InvalidInput);
    }
}

void test_library_log_routing() {
    namespace decode = infernix::media::decode;

    struct CapturedLine {
        decode::LibraryLogSeverity severity;
        std::string source;
        std::string message;
    };

    std::vector<CapturedLine> lines;
    const decode::LibraryLogHandler previous =
        decode::set_library_log_handler([&](const decode::LibraryLogLine& line) {
            lines.push_back({line.severity, std::string(line.source), std::string(line.message)});
        });
    if (previous) {
        throw std::runtime_error("an FFmpeg log handler was installed before the test");
    }
    try {
        // JPEG images decode through libjpeg; the same bytes as a video go through FFmpeg.
        (void)decode::decode_video(decode_base64(issue_20_jpeg_base64), {}, 2.0, 1, 1);
    } catch (...) {
        (void)decode::set_library_log_handler({});
        throw;
    }
    if (!decode::set_library_log_handler({})) {
        throw std::runtime_error(
            "clearing the FFmpeg log handler did not return the installed one");
    }

    bool deprecated_format = false;
    for (const CapturedLine& line : lines) {
        if (line.message.empty() || line.message.find_first_of("\r\n") != std::string::npos ||
            line.message.front() == '[') {
            throw std::runtime_error("FFmpeg log line is not one bare line: " + line.message);
        }
        deprecated_format =
            deprecated_format ||
            (line.severity == decode::LibraryLogSeverity::Warning && line.source == "swscaler" &&
             line.message == "deprecated pixel format used, make sure you did set range "
                             "correctly");
    }
    if (!deprecated_format) {
        throw std::runtime_error(
            "the swscaler deprecated-format warning did not reach the handler");
    }
}

extern "C" void av_log(void* avcl, int level, const char* fmt, ...);

// RX-611: a warning fragment completed by the start of a later info callback keeps the warning's level for that one
// line; the independent lines that follow in the same callback take the callback's own level.
void test_library_log_fragment_metadata() {
    namespace decode = infernix::media::decode;
    constexpr int kWarning = 24, kInfo = 32;
    std::vector<std::pair<decode::LibraryLogSeverity, std::string>> lines;
    (void)decode::set_library_log_handler([&](const decode::LibraryLogLine& line) {
        lines.emplace_back(line.severity, std::string(line.message));
    });
    av_log(nullptr, kWarning, "partial ");
    av_log(nullptr, kInfo, "done\nsecond\nthird\n");
    (void)decode::set_library_log_handler({});
    if (lines.size() != 3 || lines[0].second != "partial done" ||
        lines[0].first != decode::LibraryLogSeverity::Warning || lines[1].second != "second" ||
        lines[1].first != decode::LibraryLogSeverity::Info || lines[2].second != "third" ||
        lines[2].first != decode::LibraryLogSeverity::Info) {
        throw std::runtime_error("an FFmpeg log fragment's severity leaked into the independent lines after it");
    }
}

// ---- video timing, geometry and colour (candidates RX-266..269, RX-287, RX-288; fixtures/media/make_video_png.py) ----

void expect_near(double actual, double expected, const std::string& what) {
    if (!(std::abs(actual - expected) < 1e-6)) {
        throw std::runtime_error(what + ": " + std::to_string(actual) + ", expected " + std::to_string(expected));
    }
}

// Five 16x16 pictures presented at 0, 0.2, 3.2, 3.4 and 3.6 s (the MP4 stores five frames; the Matroska copy no count).
constexpr std::array<double, 5> kVfrTimes = {0.0, 0.2, 3.2, 3.4, 3.6};

// RX-266: the sampled frames' times are the container's presentation times, not index / one average frame rate
// (which put the third frame at 2.576 s).
void test_vfr_presentation_times() {
    namespace md = infernix::media::decode;
    const auto mp4        = decode_base64(video_png_fixtures::vfr_mp4);
    const md::Video video = md::decode_video(mp4, {}, 100.0, 2, 16);
    const md::VideoInfo info = md::inspect_video(mp4, {}, 100.0, 2, 16);
    if (video.indices != std::vector<int>{0, 1, 2, 3, 4} || info.indices != video.indices ||
        video.timestamps.size() != 5 || info.timestamps.size() != 5) {
        throw std::runtime_error("vfr mp4: the five frames were not all sampled");
    }
    for (std::size_t i = 0; i < kVfrTimes.size(); ++i) {
        expect_near(video.timestamps[i], kVfrTimes[i], "vfr mp4 decode timestamp " + std::to_string(i));
        expect_near(info.timestamps[i], kVfrTimes[i], "vfr mp4 inspect timestamp " + std::to_string(i));
    }
    // A subset keeps its own frames' times.
    const md::VideoInfo two = md::inspect_video(mp4, {}, 0.1, 2, 2);
    if (two.indices != std::vector<int>{0, 4}) { throw std::runtime_error("vfr mp4: two samples are not the ends"); }
    expect_near(two.timestamps[0], 0.0, "vfr mp4 first of two");
    expect_near(two.timestamps[1], 3.6, "vfr mp4 last of two");
}

// RX-267: the same five frames in Matroska, which stores no frame count. Duration x frame rate estimates more frames
// than there are (default Qwen sampling 2 fps, 4-768 frames); the clip is sampled on the frames the decoder delivers,
// as the MP4 is, and the frame limit applies to those, not to the estimate.
void test_estimated_frame_count() {
    namespace md = infernix::media::decode;
    const auto mkv = decode_base64(video_png_fixtures::vfr_mkv);
    const md::Video video = md::decode_video(mkv, {}, 2.0, 4, 768);
    const md::VideoInfo info = md::inspect_video(mkv, {}, 2.0, 4, 768);
    if (video.total_frames != 5 || video.frames.size() < 4 || video.indices != info.indices ||
        video.timestamps != info.timestamps || video.indices.empty() || video.indices.back() != 4 ||
        video.timestamps.size() != video.indices.size()) {
        throw std::runtime_error("vfr mkv: sampled " + std::to_string(video.frames.size()) + " of " +
                                 std::to_string(video.total_frames) + " frames");
    }
    for (std::size_t i = 0; i < video.indices.size(); ++i) {
        expect_near(video.timestamps[i], kVfrTimes[static_cast<std::size_t>(video.indices[i])],
                    "vfr mkv timestamp " + std::to_string(i));
    }
    // The estimate (91 frames at a nominal 25 fps, or whatever the container implies) is not held to the source-frame
    // limit; the five real frames are.
    md::Policy small;
    small.max_video_source_frames = 10;
    if (md::decode_video(mkv, small, 2.0, 4, 768).frames.size() < 4) { throw std::runtime_error("vfr mkv: small limit"); }
    small.max_video_source_frames = 4;
    try {
        (void)md::decode_video(mkv, small, 2.0, 4, 768);
        throw std::runtime_error("vfr mkv: five frames passed a four-frame limit");
    } catch (const md::Error& error) {
        if (error.kind() != md::ErrorKind::BudgetExceeded) { throw; }
    }
}

// RX-422: the decoded-video pixel limit judges the pictures retained, not a provisional count. The Matroska clip has five
// 16x16 pictures (ffprobe 8.1.1: nb_read_frames 5) and an estimated 91; with 2 fps sampling (4-768 frames) it keeps
// four, 1,024 pixels, so a 1,024 or 1,280 limit admits it and 1,023 does not. The anamorphic MP4 (two stored pictures,
// 16x16 coded, 32x16 displayed) is judged on its displayed area.
void expect_video_budget(const std::vector<std::uint8_t>& bytes, std::uint64_t limit, double fps, int min_frames,
                         int max_frames, std::size_t expected_frames, const std::string& what) {
    namespace md = infernix::media::decode;
    md::Policy policy;
    policy.max_decoded_video_pixels = limit;
    for (const bool decode : {false, true}) {
        const std::string label = what + (decode ? " decode" : " inspect");
        try {
            const std::size_t kept = decode ? md::decode_video(bytes, policy, fps, min_frames, max_frames).frames.size()
                                            : md::inspect_video(bytes, policy, fps, min_frames, max_frames).indices.size();
            if (expected_frames == 0) { throw std::runtime_error(label + ": over-budget clip was accepted"); }
            if (kept != expected_frames) {
                throw std::runtime_error(label + ": kept " + std::to_string(kept) + " frames, expected " +
                                         std::to_string(expected_frames));
            }
        } catch (const md::Error& error) {
            if (expected_frames != 0 || error.kind() != md::ErrorKind::BudgetExceeded) {
                throw std::runtime_error(label + ": " + error.what());
            }
        }
    }
}

void test_estimated_video_pixel_budget() {
    const auto mkv = decode_base64(video_png_fixtures::vfr_mkv);
    const auto mp4 = decode_base64(video_png_fixtures::vfr_mp4);
    expect_video_budget(mkv, 1280, 2.0, 4, 768, 4, "vfr mkv 1280");
    expect_video_budget(mkv, 1024, 2.0, 4, 768, 4, "vfr mkv 1024");
    expect_video_budget(mkv, 1023, 2.0, 4, 768, 0, "vfr mkv 1023");
    // All five pictures wanted: 1,280 pixels fit, 1,279 do not, estimated (mkv) or stored (mp4) alike.
    expect_video_budget(mkv, 1280, 100.0, 5, 16, 5, "vfr mkv all 1280");
    expect_video_budget(mkv, 1279, 100.0, 5, 16, 0, "vfr mkv all 1279");
    expect_video_budget(mp4, 1280, 100.0, 5, 16, 5, "vfr mp4 all 1280");
    expect_video_budget(mp4, 1279, 100.0, 5, 16, 0, "vfr mp4 all 1279");
    const auto anamorphic = decode_base64(video_png_fixtures::anamorphic_mp4);
    expect_video_budget(anamorphic, 1024, 2.0, 2, 4, 2, "anamorphic 1024");
    expect_video_budget(anamorphic, 1023, 2.0, 2, 4, 0, "anamorphic 1023");
}

// RX-269: 16x16 coded pictures with a 2:1 sample aspect ratio display 32x16, in inspect and decode alike.
void test_anamorphic_geometry() {
    namespace md = infernix::media::decode;
    const auto mp4 = decode_base64(video_png_fixtures::anamorphic_mp4);
    const md::VideoInfo info = md::inspect_video(mp4, {}, 2.0, 2, 4);
    const md::Video video    = md::decode_video(mp4, {}, 2.0, 2, 4);
    if (info.width != 32 || info.height != 16 || video.width != 32 || video.height != 16 || video.frames.empty()) {
        throw std::runtime_error("anamorphic: displayed " + std::to_string(video.width) + "x" +
                                 std::to_string(video.height) + ", inspected " + std::to_string(info.width) + "x" +
                                 std::to_string(info.height) + ", expected 32x16");
    }
    for (const md::Image& frame : video.frames) {
        if (frame.width != 32 || frame.height != 16 || frame.rgb.size() != 32U * 16U * 3U) {
            throw std::runtime_error("anamorphic: a decoded frame is not 32x16");
        }
    }
}

// RX-287: the same encoded samples tagged BT.709 and SMPTE 170M convert with their tag's matrix. The expected RGB is
// FFmpeg 8.1's scale filter (plain bilinear) for each tag; the decoder's interpolated chroma and accurate rounding,
// and swscale's own versions (6.1 on Ubuntu 24.04), move a channel by a few levels, while the two matrices differ by
// up to 23. Each clip must lie within 4 of its own tag's RGB and nearer it than the other tag's.
void test_yuv_matrix_tags() {
    namespace md = infernix::media::decode;
    using Expected = std::array<std::array<int, 3>, 4>;
    const std::array<std::pair<std::string_view, const Expected*>, 2> clips = {{
        {video_png_fixtures::colour_709_mkv, &video_png_fixtures::colour_709_expected},
        {video_png_fixtures::colour_601_mkv, &video_png_fixtures::colour_601_expected}}};
    const std::array<std::array<int, 2>, 4> points = {{{4, 4}, {12, 4}, {4, 12}, {12, 12}}};
    for (std::size_t clip = 0; clip < clips.size(); ++clip) {
        const Expected& own   = *clips[clip].second;
        const Expected& other = *clips[1 - clip].second;
        const md::Video video = md::decode_video(decode_base64(clips[clip].first), {}, 2.0, 1, 4);
        if (video.frames.size() != 1) { throw std::runtime_error("colour clip: not one frame"); }
        int own_distance = 0, other_distance = 0;
        std::string seen;
        for (std::size_t i = 0; i < points.size(); ++i) {
            const md::Image& image    = video.frames[0];
            const std::size_t offset = (static_cast<std::size_t>(points[i][1]) * image.width + points[i][0]) * 3;
            for (std::size_t c = 0; c < 3; ++c) {
                const int actual = image.rgb[offset + c];
                own_distance += std::abs(actual - own[i][c]);
                other_distance += std::abs(actual - other[i][c]);
                seen += std::to_string(actual) + (c < 2 ? "," : " ");
            }
            expect_pixel(video.frames[0], points[i][0], points[i][1], own[i], 4);
        }
        if (own_distance >= other_distance) {
            throw std::runtime_error(std::string(clip == 0 ? "BT.709" : "SMPTE 170M") + " clip decoded as " + seen +
                                     "is not nearer its own matrix (" + std::to_string(own_distance) + " vs " +
                                     std::to_string(other_distance) + ")");
        }
    }
}

// Orientation pictures: the 16x8 asymmetric picture of make_video_png.py with each of the eight display matrices
// patched into its tkhd box. The oracle applies the matrix to pixel coordinates (x' = a x + c y, y' = b x + d y,
// shifted to the origin), which is what ffmpeg's display transform produced for all eight.
std::array<int, 3> orient_pixel(int x, int y) { return {x * 16 + 5, y * 30 + 7, (x * 7 + y * 13) * 3 % 256}; }

void test_display_matrix_orientations() {
    namespace md = infernix::media::decode;
    constexpr int kW = 16, kH = 8;
    const auto base = decode_base64(video_png_fixtures::orient_mp4);
    const std::string_view tag = "tkhd";
    const auto at = std::search(base.begin(), base.end(), tag.begin(), tag.end(),
                                [](std::uint8_t byte, char c) { return byte == static_cast<std::uint8_t>(c); });
    if (at == base.end() || base[static_cast<std::size_t>(at - base.begin()) + 4] != 0) {
        throw std::runtime_error("orientation fixture: no version-0 tkhd box");
    }
    const std::size_t matrix_at = static_cast<std::size_t>(at - base.begin()) + 4 + 40;
    struct Case { const char* name; int a, b, c, d; };
    const Case cases[] = {{"identity", 1, 0, 0, 1},   {"horizontal flip", -1, 0, 0, 1}, {"rotate 180", -1, 0, 0, -1},
                          {"vertical flip", 1, 0, 0, -1}, {"transpose", 0, 1, 1, 0},      {"rotate 90 cw", 0, 1, -1, 0},
                          {"transverse", 0, -1, -1, 0}, {"rotate 90 ccw", 0, -1, 1, 0}};
    const auto put = [](std::vector<std::uint8_t>& bytes, std::size_t offset, std::int32_t value) {
        for (int i = 0; i < 4; ++i) {
            bytes[offset + static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(static_cast<std::uint32_t>(value) >> (24 - 8 * i));
        }
    };
    for (const Case& c : cases) {
        std::vector<std::uint8_t> bytes = base;
        // [a b u; c d v; x y w] in 16.16 (w 2.30), row-major.
        const std::int32_t values[9] = {c.a << 16, c.b << 16, 0, c.c << 16, c.d << 16, 0, 0, 0, 0x40000000};
        for (int i = 0; i < 9; ++i) { put(bytes, matrix_at + 4U * static_cast<std::size_t>(i), values[i]); }
        int min_x = 1 << 30, min_y = 1 << 30, max_x = -(1 << 30), max_y = -(1 << 30);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                min_x = std::min(min_x, c.a * x + c.c * y);
                max_x = std::max(max_x, c.a * x + c.c * y);
                min_y = std::min(min_y, c.b * x + c.d * y);
                max_y = std::max(max_y, c.b * x + c.d * y);
            }
        }
        const int out_w = max_x - min_x + 1, out_h = max_y - min_y + 1;
        const md::Video video    = md::decode_video(bytes, {}, 2.0, 1, 1);
        const md::VideoInfo info = md::inspect_video(bytes, {}, 2.0, 1, 1);
        if (video.frames.size() != 1 || video.width != out_w || video.height != out_h || info.width != out_w ||
            info.height != out_h) {
            throw std::runtime_error(std::string("orientation ") + c.name + ": wrong displayed size");
        }
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                expect_pixel(video.frames[0], c.a * x + c.c * y - min_x, c.b * x + c.d * y - min_y, orient_pixel(x, y), 0);
            }
        }
    }
}

#ifdef INFERNIX_MEDIA_NATIVE_PNG

// span over a generated C array fixture.
std::span<const std::uint8_t> sp(const std::uint8_t* arr, std::size_t n) {
    return std::span<const std::uint8_t>(arr, n);
}

// Exact RGB check (tolerance 0) against a decoded image.
void expect_exact(const infernix::media::decode::Image& image, int x, int y,
                  std::array<int, 3> expected) {
    expect_pixel(image, x, y, expected, 0);
}

void expect_throws_invalid(std::function<void()> fn, const char* what) {
    try {
        fn();
        throw std::runtime_error(std::string("expected InvalidInput Error, got success: ") + what);
    } catch (const infernix::media::decode::Error& e) {
        if (e.kind() != infernix::media::decode::ErrorKind::InvalidInput) {
            throw std::runtime_error(std::string("expected InvalidInput Error, got another kind: ") + e.what());
        }
        // expected
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("expected InvalidInput Error, got: ") + e.what());
    }
}

// A 16-bit grayscale PNG of one row, its IDAT a stored (uncompressed) deflate block.
std::vector<std::uint8_t> gray16_png(const std::vector<std::uint16_t>& samples) {
    const auto crc32 = [](const std::uint8_t* data, std::size_t size) {
        std::uint32_t crc = 0xFFFFFFFFU;
        for (std::size_t i = 0; i < size; ++i) {
            crc ^= data[i];
            for (int k = 0; k < 8; ++k) { crc = (crc >> 1) ^ (0xEDB88320U & (0U - (crc & 1U))); }
        }
        return crc ^ 0xFFFFFFFFU;
    };
    const auto be32 = [](std::vector<std::uint8_t>& out, std::uint32_t v) {
        for (int s = 24; s >= 0; s -= 8) { out.push_back(static_cast<std::uint8_t>(v >> s)); }
    };
    std::vector<std::uint8_t> out = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    const auto chunk = [&](const char* type, const std::vector<std::uint8_t>& body) {
        be32(out, static_cast<std::uint32_t>(body.size()));
        std::vector<std::uint8_t> typed(type, type + 4);
        typed.insert(typed.end(), body.begin(), body.end());
        out.insert(out.end(), typed.begin(), typed.end());
        be32(out, crc32(typed.data(), typed.size()));
    };
    std::vector<std::uint8_t> header;
    be32(header, static_cast<std::uint32_t>(samples.size()));
    be32(header, 1);
    header.insert(header.end(), {16, 0, 0, 0, 0});
    chunk("IHDR", header);
    std::vector<std::uint8_t> raw = {0}; // filter type None
    for (const std::uint16_t v : samples) { raw.insert(raw.end(), {static_cast<std::uint8_t>(v >> 8), static_cast<std::uint8_t>(v)}); }
    std::vector<std::uint8_t> zlib = {0x78, 0x01, 0x01};
    const auto len = static_cast<std::uint16_t>(raw.size());
    zlib.insert(zlib.end(), {static_cast<std::uint8_t>(len), static_cast<std::uint8_t>(len >> 8),
                             static_cast<std::uint8_t>(~len), static_cast<std::uint8_t>(~len >> 8)});
    zlib.insert(zlib.end(), raw.begin(), raw.end());
    std::uint32_t a = 1, b = 0;
    for (const std::uint8_t byte : raw) {
        a = (a + byte) % 65521U;
        b = (b + a) % 65521U;
    }
    be32(zlib, (b << 16) | a);
    chunk("IDAT", zlib);
    chunk("IEND", {});
    return out;
}

void test_png_decoders() {
    using namespace infernix::media::decode;
    // RX-1321: 16-bit grayscale saturates at 255 as Pillow's I;16 -> RGB conversion does (the high byte gave 0, 16).
    {
        const auto png   = gray16_png({0, 128, 255, 4096, 65535});
        const Image image = decode_image(std::span<const std::uint8_t>(png), {});
        expect_exact(image, 0, 0, {0, 0, 0});
        expect_exact(image, 1, 0, {128, 128, 128});
        expect_exact(image, 2, 0, {255, 255, 255});
        expect_exact(image, 3, 0, {255, 255, 255});
        expect_exact(image, 4, 0, {255, 255, 255});
    }

    // 8-bit RGB, 4x2.
    {
        auto s = sp(png_rgb8, std::size(png_rgb8));
        const ImageInfo info = inspect_image(s, {});
        if (info.width != 4 || info.height != 2) { throw std::runtime_error("png rgb8 dims"); }
        const Image image = decode_image(s, {});
        expect_exact(image, 0, 0, {255, 0, 0});
        expect_exact(image, 1, 0, {0, 255, 0});
        expect_exact(image, 2, 0, {0, 0, 255});
        expect_exact(image, 3, 0, {128, 128, 128});
        expect_exact(image, 0, 1, {1, 2, 3});
        expect_exact(image, 2, 1, {7, 8, 9});
        expect_exact(image, 3, 1, {200, 150, 100});
    }

    // 8-bit gray, 3x2 (triples share the value).
    {
        auto s = sp(png_gray8, std::size(png_gray8));
        const Image image = decode_image(s, {});
        expect_exact(image, 0, 0, {0, 0, 0});
        expect_exact(image, 1, 0, {120, 120, 120});
        expect_exact(image, 2, 0, {255, 255, 255});
        expect_exact(image, 1, 1, {64, 64, 64});
    }

    // 8-bit palette, 3x1 (indices 0,2,1 into PLTE).
    {
        auto s = sp(png_palette, std::size(png_palette));
        const Image image = decode_image(s, {});
        expect_exact(image, 0, 0, {10, 20, 30});
        expect_exact(image, 1, 0, {70, 80, 90});
        expect_exact(image, 2, 0, {40, 50, 60});
    }

    // 16-bit gray, 2x1 (0 and 65535 -> 0 and 255).
    {
        auto s = sp(png_gray16, std::size(png_gray16));
        const Image image = decode_image(s, {});
        expect_exact(image, 0, 0, {0, 0, 0});
        expect_exact(image, 1, 0, {255, 255, 255});
    }

    // 1-bit gray, 2x2 (1,1 / 0,0 -> 255,255 / 0,0).
    {
        auto s = sp(png_gray1, std::size(png_gray1));
        const Image image = decode_image(s, {});
        expect_exact(image, 0, 0, {255, 255, 255});
        expect_exact(image, 1, 0, {255, 255, 255});
        expect_exact(image, 0, 1, {0, 0, 0});
        expect_exact(image, 1, 1, {0, 0, 0});
    }

    // 8-bit RGB, 4x4, one of each filter (1,2,3,4) per row.
    {
        auto s = sp(png_filters, std::size(png_filters));
        const Image image = decode_image(s, {});
        const std::array<std::array<int, 3>, 16> rows = {{
            {10, 20, 30}, {40, 50, 60}, {70, 80, 90}, {1, 2, 3},
            {100, 110, 120}, {130, 140, 150}, {160, 170, 180}, {200, 210, 220},
            {200, 210, 220}, {230, 240, 250}, {0, 1, 2}, {100, 101, 102},
            {5, 6, 7}, {8, 9, 10}, {11, 12, 13}, {14, 15, 16},
        }};
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) { expect_exact(image, x, y, rows[y * 4 + x]); }
        }
    }

    // 8-bit RGBA, 2x1. Pixel 0 has alpha 128: alpha is dropped, so its stored color; pixel 1 opaque.
    {
        auto s = sp(png_rgba8, std::size(png_rgba8));
        const Image image = decode_image(s, {});
        expect_exact(image, 0, 0, {255, 0, 0});
        expect_exact(image, 1, 0, {0, 255, 0});
    }

    // palette + tRNS, 3x1. The middle entry's alpha 128 is dropped: its palette color.
    {
        auto s = sp(png_palette_trns, std::size(png_palette_trns));
        const Image image = decode_image(s, {});
        expect_exact(image, 0, 0, {10, 20, 30});
        expect_exact(image, 1, 0, {40, 50, 60});
        expect_exact(image, 2, 0, {70, 80, 90});
    }

    // keep_alpha (a processor that composites itself, Inkling 2's): the same colour samples, and the alpha plane of a
    // transparent image (RGBA's samples; a palette's tRNS entries, the rest opaque); none for an opaque image.
    {
        Policy keep;
        keep.keep_alpha = true;
        const auto alpha_of = [&](const std::uint8_t* bytes, std::size_t size) { return decode_image(sp(bytes, size), keep); };
        const Image rgba = alpha_of(png_rgba8, std::size(png_rgba8));
        expect_exact(rgba, 0, 0, {255, 0, 0});
        expect_exact(rgba, 1, 0, {0, 255, 0});
        if (rgba.alpha != std::vector<std::uint8_t>{128, 255}) { throw std::runtime_error("RGBA png: alpha plane"); }
        const Image palette = alpha_of(png_palette_trns, std::size(png_palette_trns));
        expect_exact(palette, 1, 0, {40, 50, 60});
        if (palette.alpha.size() != 3 || palette.alpha[1] != 128 || palette.alpha[2] != 255) {
            throw std::runtime_error("palette + tRNS png: alpha plane");
        }
        if (!alpha_of(png_rgb8, std::size(png_rgb8)).alpha.empty()) {
            throw std::runtime_error("an opaque png returned an alpha plane");
        }
    }

    // Pixel budget is enforced before decode (throws Error, a runtime_error).
    {
        auto s = sp(png_rgb8, std::size(png_rgb8));
        Policy small;
        small.max_decoded_pixels = 7; // < 4*2
        try {
            inspect_image(s, small);
            throw std::runtime_error("expected budget error for png rgb8, got success");
        } catch (const Error&) {
            // expected
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("expected budget error, got: ") + e.what());
        }
    }

    // Non-PNG bytes are rejected by the PNG path (and routed to FFmpeg normally).
    {
        std::vector<std::uint8_t> jpeg{0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10};
        expect_throws_invalid([&] { decode_png(jpeg, 64); }, "non-png png_decode");
        if (is_png(jpeg)) { throw std::runtime_error("is_png misdetected jpeg"); }
    }

    // Truncated PNG (cut into IDAT) is rejected.
    {
        const std::size_t keep = 30; // < full; cuts the IDAT stream short
        if (keep >= std::size(png_rgb8)) {
            throw std::runtime_error("png truncation fixture unexpectedly too short");
        }
        const auto it = std::span<const std::uint8_t>(png_rgb8, std::size(png_rgb8)).first(keep);
        expect_throws_invalid([&] { decode_png(it, 64); }, "truncated png");
    }

    // Filtered low-bit-depth scanlines decode correctly (byte-aligned predictors).
    // 4-bit gray, 2x1, samples [1, 15] (Sub-filtered): 1 -> 17, 15 -> 255 in 8-bit.
    {
        auto s = sp(png_lowbit_filtered, std::size(png_lowbit_filtered));
        const Image image = decode_png(s, 64);
        expect_exact(image, 0, 0, {17, 17, 17});
        expect_exact(image, 1, 0, {255, 255, 255});
    }

    // Overlong IDAT (stream decompresses past the image size) is rejected.
    {
        auto s = sp(png_overlong, std::size(png_overlong));
        expect_throws_invalid([&] { decode_png(s, 64); }, "overlong idat png");
    }
}

// Row-width guard regression: a crafted image whose pixel count is within budget
// but whose per-row bit width overflows the 32-bit `row_bytes` arithmetic must be
// rejected with a BudgetExceeded Error, not a wrapped-negative allocation. A
// 33,554,432 x 2 RGBA-16 image has pixels = 67,108,864 (within a generous pixel
// budget) but row_bits = 2^31, which would wrap `row_bytes` negative before the
// 64-bit guard. The guard fires before inflate, so the IDAT payload is irrelevant.
std::uint32_t png_crc32(const std::vector<std::uint8_t>& bytes) {
    std::uint32_t crc = 0xffffffffU;
    for (const std::uint8_t byte : bytes) {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit) { crc = (crc >> 1U) ^ ((crc & 1U) != 0 ? 0xedb88320U : 0U); }
    }
    return ~crc;
}

// One PNG chunk with a correct CRC, appended to `png`.
void append_png_chunk(std::vector<std::uint8_t>& png, std::string_view type, const std::vector<std::uint8_t>& data) {
    const auto put32 = [&](std::uint32_t value) {
        for (int shift = 24; shift >= 0; shift -= 8) { png.push_back(static_cast<std::uint8_t>(value >> shift)); }
    };
    put32(static_cast<std::uint32_t>(data.size()));
    std::vector<std::uint8_t> covered(type.begin(), type.end());
    covered.insert(covered.end(), data.begin(), data.end());
    png.insert(png.end(), covered.begin(), covered.end());
    put32(png_crc32(covered));
}

// signature, IHDR (13 bytes), one IDAT, IEND, every CRC correct.
std::vector<std::uint8_t> build_png(const std::vector<std::uint8_t>& ihdr, const std::vector<std::uint8_t>& idat) {
    std::vector<std::uint8_t> png{0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a};
    append_png_chunk(png, "IHDR", ihdr);
    append_png_chunk(png, "IDAT", idat);
    append_png_chunk(png, "IEND", {});
    return png;
}

void test_png_row_width_guard() {
    using namespace infernix::media::decode;
    const std::vector<std::uint8_t> png = build_png(
        {0x02, 0x00, 0x00, 0x00,  // width  = 33,554,432 (2^25)
         0x00, 0x00, 0x00, 0x02,  // height = 2
         0x10,                    // bit depth = 16
         0x06,                    // color type = 6 (RGBA)
         0x00, 0x00, 0x00},       // compression, filter, interlace
        {0x00});
    const std::uint64_t generous_pixel_budget = 128ULL * 1024ULL * 1024ULL;
    try {
        decode_png(png, generous_pixel_budget);
        throw std::runtime_error("expected BudgetExceeded for oversized png row, got success");
    } catch (const Error& e) {
        if (e.kind() != ErrorKind::BudgetExceeded) {
            throw std::runtime_error(std::string("expected BudgetExceeded, got: ") + e.what());
        }
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("expected BudgetExceeded Error, got: ") + e.what());
    }
}

// IHDR (colour type, bit depth) pairs outside the PNG specification's five legal sets are refused at the header,
// before any sample is read: bit depth 32 used to reach to8's (1 << 32) - 1 divisor (zero: the process died), and
// depths 3, 5, 6 and 7 the sample reader's negative shifts. A 1x1 image with a valid one-byte IDAT for each.
void test_png_illegal_bit_depth() {
    using namespace infernix::media::decode;
    const auto image = [](std::uint8_t depth, std::uint8_t colour) {
        // zlib stream of the two raw bytes {filter 0, sample 0} (stored block), enough for a 1x1 8-bit gray image.
        return build_png({0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, // 1 x 1
                          depth, colour, 0x00, 0x00, 0x00},               // depth, colour type, methods
                         {0x78, 0x01, 0x01, 0x02, 0x00, 0xfd, 0xff, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01});
    };
    struct Pair {
        std::uint8_t depth, colour;
    };
    for (const Pair p : {Pair{32, 0}, Pair{3, 0}, Pair{5, 0}, Pair{6, 0}, Pair{7, 0}, Pair{0, 0}, Pair{16, 3},
                         Pair{4, 2}, Pair{1, 6}, Pair{2, 4}, Pair{8, 5}}) {
        const auto png = image(p.depth, p.colour);
        const std::string label =
            "png colour type " + std::to_string(p.colour) + " depth " + std::to_string(p.depth);
        expect_throws_invalid([&] { decode_png(png, 64); }, (label + " decode").c_str());
        expect_throws_invalid([&] { (void)png_image_info(png, 64); }, (label + " info").c_str());
    }
    // The same bytes at a legal pair decode.
    const Image gray = decode_png(image(8, 0), 64);
    if (gray.width != 1 || gray.height != 1 || gray.rgb.size() != 3) {
        throw std::runtime_error("png legal 1x1 gray8 did not decode");
    }
}

// RX-597, RX-610, DR-009, DR-010, RX-648: chunk-stream integrity of the native decoder. Every refusal is a typed
// InvalidInput Error, for the probe and for the decode.
void test_png_integrity() {
    using namespace infernix::media::decode;
    const std::vector<std::uint8_t> ihdr_palette = {0, 0, 0, 1, 0, 0, 0, 1, 8, 3, 0, 0, 0}; // 1x1, 8-bit palette
    const std::vector<std::uint8_t> idat = {0x78, 0x01, 0x01, 0x02, 0x00, 0xfd, 0xff, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01};
    const std::vector<std::uint8_t> signature{0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a};
    const auto assemble = [&](const std::vector<std::pair<std::string, std::vector<std::uint8_t>>>& chunks) {
        std::vector<std::uint8_t> png = signature;
        for (const auto& [type, data] : chunks) { append_png_chunk(png, type, data); }
        return png;
    };
    const std::vector<std::uint8_t> plte = {10, 20, 30};
    const auto good = assemble({{"IHDR", ihdr_palette}, {"PLTE", plte}, {"IDAT", idat}, {"IEND", {}}});
    Policy keep;
    keep.keep_alpha = true;
    expect_exact(decode_image(good, {}), 0, 0, {10, 20, 30});
    const auto refuses = [&](const std::vector<std::uint8_t>& png, const char* what) {
        expect_throws_invalid([&] { (void)decode_image(png, {}); }, (std::string(what) + " decode").c_str());
    };
    // RX-597: a stream that ends after a complete IDAT without IEND decodes as Pillow decodes it; one cut inside
    // its image data is still refused.
    {
        auto cut = good;
        cut.resize(cut.size() - 12);
        (void)inspect_image(cut, {});
        (void)decode_image(cut, {});
        auto short_data = good;
        short_data.resize(short_data.size() - 12 - 4 - 3);  // IEND, the IDAT CRC and three bytes of its data
        refuses(short_data, "png cut inside its image data");
    }
    // RX-610: IHDR and IEND but no image data.
    {
        const auto empty = assemble({{"IHDR", ihdr_palette}, {"PLTE", plte}, {"IEND", {}}});
        refuses(empty, "png without IDAT");
        expect_throws_invalid([&] { (void)inspect_image(empty, {}); }, "png without IDAT inspect");
    }
    // DR-009: a flipped palette byte (the zlib checksum does not cover it) fails the chunk CRC; a failing ancillary
    // chunk is ignored, not applied.
    {
        auto corrupt = good;
        corrupt[8 + 12 + 13 + 8] ^= 0x01U; // the first PLTE data byte
        refuses(corrupt, "png with a corrupt PLTE");
        const auto trns_ok  = assemble({{"IHDR", ihdr_palette}, {"PLTE", plte}, {"tRNS", {0}}, {"IDAT", idat}, {"IEND", {}}});
        if (decode_image(trns_ok, keep).alpha.empty() || decode_image(trns_ok, keep).alpha[0] != 0) {
            throw std::runtime_error("a valid tRNS chunk was not applied");
        }
        auto trns_bad = trns_ok;
        trns_bad[8 + 12 + 13 + 12 + 3 + 8] ^= 0x01U; // the tRNS data byte
        if (!decode_image(trns_bad, keep).alpha.empty()) { throw std::runtime_error("a corrupt tRNS chunk was applied"); }
    }
    // DR-010: an unknown critical chunk is refused, an unknown ancillary one skipped.
    {
        refuses(assemble({{"IHDR", ihdr_palette}, {"PLTE", plte}, {"XYZW", {1, 2}}, {"IDAT", idat}, {"IEND", {}}}),
                "png with an unknown critical chunk");
        expect_exact(decode_image(assemble({{"IHDR", ihdr_palette}, {"PLTE", plte}, {"xyZw", {1, 2}}, {"IDAT", idat},
                                            {"IEND", {}}}),
                                  {}),
                     0, 0, {10, 20, 30});
    }
}

// RX-268: Adam7 PNGs (every pass, including the passes a small image leaves empty) decode to the pixels of their
// non-interlaced twins, which FFmpeg's decoder also reads identically (make_video_png.py checks that).
void test_png_adam7() {
    using namespace infernix::media::decode;
    for (const auto& fixture : video_png_fixtures::png_cases) {
        const auto adam7 = decode_base64(fixture.adam7);
        const auto plain = decode_base64(fixture.plain);
        const ImageInfo info = inspect_image(adam7, {});
        if (info.width != fixture.width || info.height != fixture.height) {
            throw std::runtime_error(std::string("adam7 ") + std::string(fixture.name) + ": wrong dimensions");
        }
        for (const bool keep_alpha : {false, true}) {
            Policy policy;
            policy.keep_alpha = keep_alpha;
            const Image a = decode_image(adam7, policy);
            const Image b = decode_image(plain, policy);
            if (a.width != b.width || a.height != b.height || a.rgb != b.rgb || a.alpha != b.alpha ||
                a.rgb.size() != static_cast<std::size_t>(fixture.width) * fixture.height * 3U) {
                throw std::runtime_error(std::string("adam7 ") + std::string(fixture.name) +
                                         " differs from its non-interlaced twin");
            }
        }
    }
}

#endif // INFERNIX_MEDIA_NATIVE_PNG

// RX-371: PNG's eXIf orientation 1..8 against Pillow's ImageOps.exif_transpose() (tests/fixtures/media/
// make_png_exif.py): probed size, RGB, and, for RGBA, the alpha plane kept with its pixels, on the native decoder
// (Windows) and on FFmpeg's (other builds).
void test_png_exif_orientation() {
    using namespace infernix::media::decode;
    namespace fx = png_exif_fixtures;
    const std::array<std::span<const std::uint8_t>, 8> encoded = {
        std::span(fx::rgb_1), std::span(fx::rgb_2), std::span(fx::rgb_3), std::span(fx::rgb_4),
        std::span(fx::rgb_5), std::span(fx::rgb_6), std::span(fx::rgb_7), std::span(fx::rgb_8)};
    const std::array<std::span<const std::uint8_t>, 8> expected = {
        std::span(fx::rgb_1_pixels), std::span(fx::rgb_2_pixels), std::span(fx::rgb_3_pixels),
        std::span(fx::rgb_4_pixels), std::span(fx::rgb_5_pixels), std::span(fx::rgb_6_pixels),
        std::span(fx::rgb_7_pixels), std::span(fx::rgb_8_pixels)};
    for (int orientation = 1; orientation <= 8; ++orientation) {
        const bool swap   = orientation >= 5;
        const int width   = swap ? 3 : 5;
        const int height  = swap ? 5 : 3;
        const auto label  = "png eXIf orientation " + std::to_string(orientation);
        const auto& bytes = encoded[static_cast<std::size_t>(orientation - 1)];
        const ImageInfo info = inspect_image(bytes, {});
        const Image image    = decode_image(bytes, {});
        if (info.width != width || info.height != height || image.width != width || image.height != height) {
            throw std::runtime_error(label + ": wrong geometry");
        }
        const auto header = read_image_size(bytes);
        if (!header || header->width != width || header->height != height) {
            throw std::runtime_error(label + ": the size read from the headers differs");
        }
        if (read_image_size(bytes.first(20))) {
            throw std::runtime_error(label + ": a PNG cut inside its header gave a size");
        }
        const auto& pixels = expected[static_cast<std::size_t>(orientation - 1)];
        if (image.rgb.size() != pixels.size() || !std::equal(pixels.begin(), pixels.end(), image.rgb.begin())) {
            throw std::runtime_error(label + ": pixels differ from Pillow's exif_transpose");
        }
    }
    Policy policy;
    policy.keep_alpha = true;
    const Image rgba  = decode_image(fx::rgba_6, policy);
    if (rgba.width != 3 || rgba.height != 5 ||
        !std::equal(std::begin(fx::rgba_6_pixels), std::end(fx::rgba_6_pixels), rgba.rgb.begin(), rgba.rgb.end()) ||
        !std::equal(std::begin(fx::rgba_6_alpha), std::end(fx::rgba_6_alpha), rgba.alpha.begin(), rgba.alpha.end())) {
        throw std::runtime_error("png eXIf orientation 6 RGBA: pixels or alpha differ from Pillow's exif_transpose");
    }
}

#ifdef INFERNIX_MEDIA_NATIVE_PNG
// RX-372: the policy's checkpoint is observed while the native decoder walks chunks and scanlines (non-interlaced and
// Adam7), whatever it throws propagates unchanged, and a policy that never throws gives the unchanged pixels.
void test_png_cancellation() {
    using namespace infernix::media::decode;
    struct Cancelled {};
    const auto adam7 = decode_base64(video_png_fixtures::png_cases[0].adam7);
    // rgb_6 is rotated after decoding (RX-587): the cancellation checkpoint after the last decode step is observed.
    const std::array<std::vector<std::uint8_t>, 3> inputs = {
        std::vector<std::uint8_t>(std::begin(png_exif_fixtures::rgb_1), std::end(png_exif_fixtures::rgb_1)), adam7,
        std::vector<std::uint8_t>(std::begin(png_exif_fixtures::rgb_6), std::end(png_exif_fixtures::rgb_6))};
    {
        // RX-587: the orientation pass observes the checkpoint (orientation 6 polls more often than orientation 1).
        int upright = 0, rotated = 0;
        (void)decode_image(inputs[0], {.checkpoint = [&] { ++upright; }});
        (void)decode_image(inputs[2], {.checkpoint = [&] { ++rotated; }});
        if (rotated <= upright) { throw std::runtime_error("png orientation did not observe the checkpoint"); }
    }
    for (const auto& input : inputs) {
        int total = 0;
        const Image reference = decode_image(input, {});
        const Image counted   = decode_image(input, {.checkpoint = [&] { ++total; }});
        if (counted.rgb != reference.rgb || counted.width != reference.width) {
            throw std::runtime_error("a checkpoint changed the decoded png");
        }
        if (total < 3) { throw std::runtime_error("png decode observed fewer than 3 checkpoints"); }
        for (int fail_at = 1; fail_at <= total; ++fail_at) {
            int seen = 0;
            Policy policy{.checkpoint = [&] {
                if (++seen == fail_at) { throw Cancelled{}; }
            }};
            try {
                (void)decode_image(input, policy);
            } catch (const Cancelled&) { continue; }
            throw std::runtime_error("png decode ignored cancellation at checkpoint " + std::to_string(fail_at));
        }
    }
}

#endif // INFERNIX_MEDIA_NATIVE_PNG

} // namespace

// DR-700, DR-285, DR-834: a display rotation that is no quarter turn and a color matrix the converter cannot apply are
// refused, not shown unrotated or in the wrong colors; a frame-side H.264 orientation turns the frames as a stream-side
// matrix does.
void test_unrepresentable_media_and_frame_orientation() {
    namespace md = infernix::media::decode;
    const auto refused = [](std::string_view clip, const char* what) {
        const auto bytes = decode_base64(clip);
        try {
            (void)md::decode_video(bytes, {}, 1.0, 1, 1);
        } catch (const md::Error& error) {
            if (error.kind() == md::ErrorKind::InvalidInput) { return; }
            throw;
        }
        throw std::runtime_error(std::string(what) + " was decoded instead of refused");
    };
    refused(video_extra_fixtures::rotated_30_mp4, "a 30-degree display rotation");
    refused(video_extra_fixtures::bt2020_cl_mkv, "a BT.2020 constant-luminance picture");
    const auto turned = decode_base64(video_extra_fixtures::h264_frame_rotation_mp4);
    const md::Video video = md::decode_video(turned, {}, 2.0, 1, 1);
    const md::VideoInfo info = md::inspect_video(turned, {}, 2.0, 1, 1);
    if (video.frames.empty() || video.frames[0].width != 32 || video.frames[0].height != 64 || video.width != 32 ||
        video.height != 64 || info.width != 32 || info.height != 64) {
        throw std::runtime_error("the frame-side 90-degree orientation of a 64x32 H.264 clip was not applied");
    }
}

// RX-827, RX-882, RX-883, RX-921, RX-1371, RX-1410, RX-1416, RX-1426 (tests/fixtures/media/make_video_fix.py).
void test_media_rx827() {
    namespace md = infernix::media::decode;
    // RX-827: the container's 8 s (a longer alternate track) is not the 1 s default track's duration.
    {
        const auto clip = decode_base64(video_fix_fixtures::two_track_mkv);
        md::Policy policy;
        policy.max_video_duration_seconds = 3.0;
        const md::VideoInfo info = md::inspect_video(clip, policy, 4.0, 1, 768);
        if (info.width != 32) { throw std::runtime_error("RX-827: the default track was not selected"); }
    }
}

void test_media_rx882() {
    namespace md = infernix::media::decode;
    // RX-882: a usable display matrix decides; the stale 45-degree rotate tag beside it is not read.
    {
        const auto clip = decode_base64(video_fix_fixtures::rotate_tag_mkv);
        const md::VideoInfo info = md::inspect_video(clip, {}, 1.0, 1, 1);
        if (info.width != 32 || info.height != 64) { throw std::runtime_error("RX-882: the display matrix was not used"); }
    }
}

void test_media_rx883() {
    namespace md = infernix::media::decode;
    // RX-883: a shear is no rotation, so it is refused instead of shown as an unrotated picture.
    {
        auto bytes                 = decode_base64(video_png_fixtures::orient_mp4);
        const std::string_view tag = "tkhd";
        const auto at              = std::search(bytes.begin(), bytes.end(), tag.begin(), tag.end(),
                                                 [](std::uint8_t byte, char c) { return byte == static_cast<std::uint8_t>(c); });
        if (at == bytes.end()) { throw std::runtime_error("RX-883: no tkhd box"); }
        const std::size_t matrix_at = static_cast<std::size_t>(at - bytes.begin()) + 4 + 40;
        const std::int32_t values[9] = {1 << 16, 0, 0, 1 << 15, 1 << 16, 0, 0, 0, 0x40000000}; // x' = x + y / 2
        for (int i = 0; i < 9; ++i) {
            for (int b = 0; b < 4; ++b) {
                bytes[matrix_at + 4U * static_cast<std::size_t>(i) + static_cast<std::size_t>(b)] =
                    static_cast<std::uint8_t>(static_cast<std::uint32_t>(values[i]) >> (24 - 8 * b));
            }
        }
        try {
            (void)md::inspect_video(bytes, {}, 2.0, 1, 1);
            throw std::runtime_error("RX-883: a sheared display matrix was accepted");
        } catch (const md::Error& error) {
            if (error.kind() != md::ErrorKind::InvalidInput) { throw; }
        }
    }
}

void test_media_rx1371() {
    namespace md = infernix::media::decode;
    // RX-1371: the probe refuses the color matrix that conversion refuses.
    {
        const auto clip = decode_base64(video_extra_fixtures::bt2020_cl_mkv);
        try {
            (void)md::inspect_video(clip, {}, 1.0, 1, 1);
            throw std::runtime_error("RX-1371: a BT.2020 constant-luminance clip was counted");
        } catch (const md::Error& error) {
            if (error.kind() != md::ErrorKind::InvalidInput) { throw; }
        }
    }
}

void test_media_rx1426() {
    namespace md = infernix::media::decode;
    // RX-1426: a still keeps its coded geometry where a video of the same stream shows its sample aspect ratio.
    {
        const auto clip = decode_base64(video_png_fixtures::anamorphic_mp4);
        const md::ImageInfo still = md::inspect_image(clip, {});
        const md::Image image     = md::decode_image(clip, {});
        const md::VideoInfo video = md::inspect_video(clip, {}, 1.0, 1, 1);
        if (!(video.width > video.height) || still.width != video.height || still.height != video.height ||
            image.width != still.width || image.height != still.height) {
            throw std::runtime_error("RX-1426: a still image took the sample aspect ratio");
        }
    }
}

void test_media_rx1416() {
    namespace md = infernix::media::decode;
    // RX-1416: 16-bit samples 0x00ff, 0x017f, 0x7fff keep their high byte (0, 1, 127), as the native PNG path does.
    {
        const auto clip = decode_base64(video_fix_fixtures::rgb48_nut);
        const md::Image image = md::decode_image(clip, {});
        expect_pixel(image, 0, 0, {0, 1, 127}, 0);
    }
}

void test_media_rx1414() {
    namespace md = infernix::media::decode;
    // RX-1414: a GIF still keeps the palette colour stored for its transparent index (as Pillow and the PNG path do);
    // FFmpeg's decoder hands over white there. A 2 x 1 image: pixel 0 has palette index 0, pixel 1 index 1.
    using Bytes = std::vector<std::uint8_t>;
    const auto gif = [](const Bytes& global, const Bytes& local, bool transparent_index_0) {
        Bytes out = {'G', 'I', 'F', '8', '9', 'a', 2, 0, 1, 0, static_cast<std::uint8_t>(0x80), 0, 0};
        out.insert(out.end(), global.begin(), global.end());
        if (transparent_index_0) { out.insert(out.end(), {0x21, 0xF9, 4, 1, 0, 0, 0, 0}); }
        out.insert(out.end(), {0x2C, 0, 0, 0, 0, 2, 0, 1, 0, static_cast<std::uint8_t>(local.empty() ? 0x00 : 0x80)});
        out.insert(out.end(), local.begin(), local.end());
        out.insert(out.end(), {2, 2, 0x44, 0x0A, 0, 0x3B}); // LZW: clear, 0, 1, end of information
        return out;
    };
    const Bytes red_blue = {255, 0, 0, 0, 0, 255};
    const Bytes green_white = {0, 255, 0, 255, 255, 255};
    md::Policy keep;
    keep.keep_alpha = true;
    // A global palette: the stored red, not white; the opaque pixel as before; the alpha plane only when kept.
    {
        const Bytes bytes = gif(red_blue, {}, true);
        const md::Image image = md::decode_image(bytes, {});
        expect_pixel(image, 0, 0, {255, 0, 0}, 0);
        expect_pixel(image, 1, 0, {0, 0, 255}, 0);
        const md::Image kept = md::decode_image(bytes, keep);
        expect_pixel(kept, 0, 0, {255, 0, 0}, 0);
        if (kept.alpha.size() != 2 || kept.alpha[0] != 0 || kept.alpha[1] != 255 || !image.alpha.empty()) {
            throw std::runtime_error("RX-1414: the GIF alpha plane is wrong");
        }
    }
    // A local palette overrides the global one.
    {
        const md::Image image = md::decode_image(gif(green_white, red_blue, true), {});
        expect_pixel(image, 0, 0, {255, 0, 0}, 0);
        expect_pixel(image, 1, 0, {0, 0, 255}, 0);
    }
    // Without a transparent index nothing changes.
    {
        const md::Image image = md::decode_image(gif(red_blue, {}, false), {});
        expect_pixel(image, 0, 0, {255, 0, 0}, 0);
        expect_pixel(image, 1, 0, {0, 0, 255}, 0);
    }
}

void test_media_rx921() {
    namespace md = infernix::media::decode;
    // RX-921: a reported duration reaches every selected frame's timestamp.
    for (const std::string_view clip : {video_png_fixtures::vfr_mp4, video_png_fixtures::vfr_mkv}) {
        const auto bytes         = decode_base64(clip);
        const md::VideoInfo info = md::inspect_video(bytes, {}, 24.0, 1, 768);
        if (info.timestamps.empty() || info.duration < info.timestamps.back()) {
            throw std::runtime_error("RX-921: the duration is shorter than a selected timestamp");
        }
    }
}

void test_media_rx1171() {
    namespace md = infernix::media::decode;
    // RX-1171: the checkpoint is polled to the end of a conversion, so a cancellation at the last poll is honoured.
    {
        const auto clip = decode_base64(video_extra_fixtures::eight_frame_mkv);
        const auto webp = decode_base64(webp_gif_fixtures::cases[0].encoded);
        for (const bool video : {true, false}) {
            int polls = 0;
            md::Policy policy;
            policy.checkpoint = [&] { ++polls; };
            if (video) {
                (void)md::decode_video(clip, policy, 4.0, 4, 768);
            } else {
                (void)md::decode_image(webp, policy);
            }
            const int last = polls;
            // Polls before the conversion alone gave 18 (a video of four sampled frames) and 3 (the image); each conversion now polls on entry and exit and along its rows.
            if (last < (video ? 30 : 6)) { throw std::runtime_error("RX-1171: a conversion did not poll the checkpoint: " + std::to_string(last)); }
            polls          = 0;
            policy.checkpoint = [&] {
                if (++polls == last) { throw std::runtime_error("cancelled"); }
            };
            bool stopped = false;
            try {
                if (video) {
                    (void)md::decode_video(clip, policy, 4.0, 4, 768);
                } else {
                    (void)md::decode_image(webp, policy);
                }
            } catch (const std::runtime_error&) { stopped = true; }
            if (!stopped) { throw std::runtime_error("RX-1171: a cancellation at the last poll was ignored"); }
        }
    }
}

void test_media_rx1410() {
    namespace md = infernix::media::decode;
    // RX-1410: an APNG's poster is the same bytes without its animation chunks; a plain PNG has none to strip.
    {
        const auto chunk = [](std::string_view type, std::size_t length) {
            std::vector<std::uint8_t> out(4 + 4 + length + 4, 0);
            for (int i = 0; i < 4; ++i) { out[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(length >> (24 - 8 * i)); }
            std::copy(type.begin(), type.end(), out.begin() + 4);
            return out;
        };
        std::vector<std::uint8_t> apng(md::kPngSignature.begin(), md::kPngSignature.end());
        for (const auto& c : {chunk("IHDR", 13), chunk("acTL", 8), chunk("IDAT", 3), chunk("fcTL", 26), chunk("fdAT", 4),
                              chunk("IEND", 0)}) {
            apng.insert(apng.end(), c.begin(), c.end());
        }
        const auto poster = md::png_poster_without_animation(apng);
        std::vector<std::uint8_t> expected(md::kPngSignature.begin(), md::kPngSignature.end());
        for (const auto& c : {chunk("IHDR", 13), chunk("IDAT", 3), chunk("IEND", 0)}) {
            expected.insert(expected.end(), c.begin(), c.end());
        }
        if (poster != expected) { throw std::runtime_error("RX-1410: the poster kept an animation chunk"); }
        if (!md::png_poster_without_animation(expected).empty()) { throw std::runtime_error("RX-1410: a plain PNG was rewritten"); }
    }
}

// IC-D344, IC-274: a photo stored as HEIC tiles is read whole where FFmpeg gives the grid, else refused; never one tile.
void test_tiled_heic() {
    namespace md     = infernix::media::decode;
    const auto bytes = decode_base64(tiled_heic_fixtures::tiled_heic);
    if (!md::tiled_pictures_supported()) {
        try {
            (void)md::decode_image(bytes, {});
        } catch (const md::Error& error) {
            if (error.kind() != md::ErrorKind::InvalidInput) { throw; }
            std::cout << "tiled HEIC: " << error.what() << '\n';
            return;
        }
        throw std::runtime_error("a tiled HEIC was read by a build that cannot join it");
    }
    const md::ImageInfo info = md::inspect_image(bytes, {});
    const md::Image image    = md::decode_image(bytes, {});
    if (info.width != 128 || info.height != 128 || image.width != 128 || image.height != 128) {
        throw std::runtime_error("the tiled HEIC has the wrong size: " + std::to_string(image.width) + " x " +
                                 std::to_string(image.height));
    }
    expect_pixel(image, 32, 32, {220, 30, 30}, 16);
    expect_pixel(image, 96, 32, {30, 200, 30}, 16);
    expect_pixel(image, 32, 96, {30, 30, 220}, 16);
    expect_pixel(image, 96, 96, {230, 220, 30}, 16);
    // The limit holds for the joined picture, though every tile is under it.
    md::Policy small;
    small.max_decoded_pixels = 128 * 128 - 1;
    try {
        (void)md::decode_image(bytes, small);
    } catch (const md::Error& error) {
        if (error.kind() == md::ErrorKind::BudgetExceeded) { return; }
        throw;
    }
    throw std::runtime_error("a tiled HEIC over the pixel limit was decoded");
}

// IC-274: the joining of tiles, on made-up tiles whose every pixel is its own number.
void test_tile_join() {
    namespace md    = infernix::media::decode;
    const auto tile = [](std::initializer_list<int> values) {
        md::Image image;
        image.width  = 2;
        image.height = 2;
        for (const int value : values) { image.rgb.insert(image.rgb.end(), 3, static_cast<std::uint8_t>(value)); }
        return image;
    };
    const std::vector<md::Image> tiles = {tile({1, 2, 3, 4}), tile({5, 6, 7, 8})};
    md::TileGrid grid;
    grid.canvas_width  = 5;
    grid.canvas_height = 3;
    grid.width         = 5;
    grid.height        = 3;
    grid.background    = {9, 9, 9};
    // The first tile is named three times; the last column and row cut the tiles; (4, 2) has none.
    grid.places = {{0, 0, 0}, {1, 2, 0}, {0, 4, 0}, {1, 0, 2}, {0, 2, 2}};
    const auto expect = [&](const md::TileGrid& g, int width, int height, const std::vector<int>& values) {
        const md::Image out = md::join_tiles(g, tiles, {});
        if (out.width != width || out.height != height || out.rgb.size() != values.size() * 3) {
            throw std::runtime_error("tile join: wrong size");
        }
        for (std::size_t i = 0; i < out.rgb.size(); ++i) {
            if (out.rgb[i] != values[i / 3]) { throw std::runtime_error("tile join: wrong pixel " + std::to_string(i / 3)); }
        }
    };
    expect(grid, 5, 3, {1, 2, 5, 6, 1, 3, 4, 7, 8, 3, 5, 6, 1, 2, 9});
    md::TileGrid cropped = grid;
    cropped.left         = 1;
    cropped.top          = 1;
    cropped.width        = 4;
    cropped.height       = 2;
    expect(cropped, 4, 2, {4, 7, 8, 3, 6, 1, 2, 9});
    cropped.orientation = 6; // a quarter turn clockwise, after the crop
    expect(cropped, 2, 4, {6, 4, 1, 7, 2, 8, 9, 3});
    cropped.orientation = 2; // mirrored
    expect(cropped, 4, 2, {3, 8, 7, 4, 9, 2, 1, 6});

    const auto refused = [&](const char* what, const md::TileGrid& g, std::span<const md::Image> from, md::ErrorKind kind,
                             const md::Policy& policy = {}) {
        try {
            (void)md::join_tiles(g, from, policy);
        } catch (const md::Error& error) {
            if (error.kind() != kind) { throw; }
            return;
        }
        throw std::runtime_error(std::string("tile join accepted ") + what);
    };
    md::TileGrid bad = grid;
    bad.places.push_back({0, 5, 0});
    refused("a tile right of the canvas", bad, tiles, md::ErrorKind::InvalidInput);
    bad.places.back() = {0, 0, -1};
    refused("a tile above the canvas", bad, tiles, md::ErrorKind::InvalidInput);
    bad.places.back() = {2, 0, 0};
    refused("a tile it was not given", bad, tiles, md::ErrorKind::InvalidInput);
    refused("an undecoded tile", grid, std::vector<md::Image>{tiles[0], md::Image{}}, md::ErrorKind::InvalidInput);
    bad      = grid;
    bad.left = 1;
    refused("a shown area past the canvas", bad, tiles, md::ErrorKind::InvalidInput);
    md::Policy policy;
    policy.max_decoded_pixels = 19; // five placements of four pixels
    refused("more placed pixels than the limit", grid, tiles, md::ErrorKind::BudgetExceeded, policy);
    policy.max_decoded_pixels = 20;
    (void)md::join_tiles(grid, tiles, policy);
}

// IC-D364: an AV1 clip is read, or refused by its codec's name.
void test_av1() {
    namespace md     = infernix::media::decode;
    const auto bytes = decode_base64(tiled_heic_fixtures::av1_clip);
    try {
        const md::VideoInfo info = md::inspect_video(bytes, {}, 2.0, 1, 2);
        if (info.width != 64 || info.height != 64) { throw std::runtime_error("the AV1 clip has another size"); }
    } catch (const md::Error& error) {
        if (std::string(error.what()).find("AV1") == std::string::npos) {
            throw std::runtime_error(std::string("an AV1 clip was refused without a word of why: ") + error.what());
        }
        std::cout << "AV1: " << error.what() << '\n';
    }
}

int main() {
    try {
        test_issue_20_unaligned_jpeg();
        test_short_video_tail();
        test_jpeg_references();
        test_webp_gif_references();
        test_jpeg_orientation();
        test_sparse_video();
        test_ffmpeg_odd_width();
        test_jpeg_errors();
        test_library_log_routing();
        test_tiled_heic();
        test_av1();
        // Independent defects: each runs and reports on its own.
        int failures = 0;
        const auto attempt = [&](const char* name, void (*test)()) {
            try {
                test();
            } catch (const std::exception& error) {
                std::cerr << "FAIL " << name << ": " << error.what() << '\n';
                ++failures;
            }
        };
        attempt("tile_join", test_tile_join);
        attempt("library_log_fragment_metadata", test_library_log_fragment_metadata);
        attempt("media_names_no_other_file", test_media_names_no_other_file);
        attempt("vfr_presentation_times", test_vfr_presentation_times);
        attempt("resize_rows", test_resize_rows);
        attempt("estimated_frame_count", test_estimated_frame_count);
        attempt("estimated_video_pixel_budget", test_estimated_video_pixel_budget);
        attempt("anamorphic_geometry", test_anamorphic_geometry);
        attempt("yuv_matrix_tags", test_yuv_matrix_tags);
        attempt("display_matrix_orientations", test_display_matrix_orientations);
#ifdef INFERNIX_MEDIA_NATIVE_PNG
        attempt("png_decoders", test_png_decoders);
        attempt("png_row_width_guard", test_png_row_width_guard);
        attempt("png_illegal_bit_depth", test_png_illegal_bit_depth);
        attempt("png_adam7", test_png_adam7);
        attempt("png_integrity", test_png_integrity);
        attempt("png_cancellation", test_png_cancellation);
#endif
        attempt("png_exif_orientation", test_png_exif_orientation);
        attempt("jpeg_marker_fill_bytes", test_jpeg_marker_fill_bytes);
        attempt("jpeg_orientation_after_large_app_segments", test_jpeg_orientation_after_large_app_segments);
        attempt("raw_rgb_side_limit", test_raw_rgb_side_limit);
        attempt("resize_rounding_mode", test_resize_rounding_mode);
        attempt("webp_exif_orientation", test_webp_exif_orientation);
        attempt("frame_sampling_rounding_mode", test_frame_sampling_rounding_mode);
        attempt("underestimated_frame_count", test_underestimated_frame_count);
        attempt("trimmed_frame_count", test_trimmed_frame_count);
        attempt("cut_transport_stream", test_cut_transport_stream);
        attempt("audio_does_not_extend_video_duration", test_audio_does_not_extend_video_duration);
        attempt("changing_resolution_budget", test_changing_resolution_budget);
        attempt("video_fit", test_video_fit);
        attempt("frames_on_several_threads", test_frames_on_several_threads);
        attempt("unrepresentable_media_and_frame_orientation", test_unrepresentable_media_and_frame_orientation);
        for (const auto& [name, test] : std::initializer_list<std::pair<const char*, void (*)()>>{{"rx827", test_media_rx827}, {"rx882", test_media_rx882}, {"rx883", test_media_rx883}, {"rx1371", test_media_rx1371}, {"rx1426", test_media_rx1426}, {"rx1416", test_media_rx1416}, {"rx1414", test_media_rx1414}, {"rx921", test_media_rx921}, {"rx1171", test_media_rx1171}, {"rx1410", test_media_rx1410}}) { attempt(name, test); }
        if (failures != 0) { return 1; }
        std::cout << "ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
