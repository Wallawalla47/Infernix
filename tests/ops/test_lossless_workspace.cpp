// The exact attention's workspace is planned for the longest history a program can hold and used by every shorter one, so its size
// must never fall as the keys grow. It did: the fallback's rows come in blocks of eight, and 99,072 keys needed 4 MB more than
// 100,000 (IC-D278, IC-D284), which stopped the Engine. CPU only.
#include "infernix/ops/lossless_ops.h"

#include <algorithm>
#include <cstddef>
#include <iostream>

int main() {
    int failures = 0;
    struct Shape {
        int query_heads, kv_heads, columns;
    };
    for (const Shape s : {Shape{32, 2, 1}, Shape{32, 2, 512}, Shape{48, 1, 64}, Shape{16, 4, 128}}) {
        std::size_t largest = 0;
        int at              = 0;
        for (int keys = s.columns; keys <= 300'000; keys += keys < 4096 ? 1 : 61) {
            const std::size_t bytes = infernix::ops::lossless_gathered_attention_workspace_bytes(s.query_heads, s.kv_heads, s.columns, keys);
            if (bytes < largest) {
                std::cerr << "FAIL: " << s.columns << " columns over " << keys << " keys are planned " << bytes << " bytes, over " << at
                          << " keys they need " << largest << '\n';
                ++failures;
                break;
            }
            largest = bytes;
            at      = keys;
        }
    }
    if (failures == 0) { std::cout << "every shorter call fits a longer call's workspace\n"; }
    return failures == 0 ? 0 : 1;
}
