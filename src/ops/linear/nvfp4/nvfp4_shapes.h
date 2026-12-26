#pragma once
#include "infernix/ops/linear.h"
#include "ops/linear/nvfp4/nvfp4_launch.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"
#include "ops/linear/nvfp4/nvfp4_column_terms.h"

namespace infernix::ops::detail {
struct Nvfp4LinearShape {
    std::int32_t n, k;
    Nvfp4Launch a16;
    void (*a4)(const Tensor&, const Weight&, Tensor&, Nvfp4A4Workspace, cudaStream_t);
    bool (*uses_a4)(std::int32_t min_tokens, std::int32_t max_tokens);
    // A16ColumnInvariant: a column's arithmetic independent of the call's other columns (null: none).
    Nvfp4Launch invariant = nullptr;
    // Writes FP32 as well as BF16 outputs (a vocabulary head's logits).
    bool fp32_output = false;
    // AllowA4Residual (nvfp4_column_terms.h): the tiles over the row-major planes of up to `terms_row_major` columns. Wider calls
    // take the tensor-map tile; below 0 the policy runs A16.
    void (*terms)(const Weight&, const Nvfp4ColumnTerms&, Tensor&, cudaStream_t) = nullptr;
    std::int32_t terms_row_major                                                 = -1;
    std::int32_t terms_from = 1; // narrower calls run A16
    int term_count          = kNvfp4ColumnTerms;
    bool fine_terms         = false; // linear_nvfp4_column_terms also takes kNvfp4FineTerms

    [[nodiscard]] bool takes_terms(LinearPolicy policy, std::int32_t tokens) const noexcept {
        return allows_a4_residual(policy) && terms_row_major >= 0 && tokens >= terms_from;
    }
};

// Nano MTP including the two history-only projections.
extern const Nvfp4LinearShape kNvfp4N3072K6144;
extern const Nvfp4LinearShape kNvfp4N4608K3072;
extern const Nvfp4LinearShape kNvfp4N512K3072;
extern const Nvfp4LinearShape kNvfp4N128K3072;
extern const Nvfp4LinearShape kNvfp4N4096K3072;
extern const Nvfp4LinearShape kNvfp4N768K3072;
extern const Nvfp4LinearShape kNvfp4N3072K768;
extern const Nvfp4LinearShape kNvfp4N3072K3072;
extern const Nvfp4LinearShape kNvfp4N24576K3072;
extern const Nvfp4LinearShape kNvfp4N3072K12288;
extern const Nvfp4LinearShape kNvfp4N3072K15360;

extern const Nvfp4LinearShape kNvfp4N14336K5120;
extern const Nvfp4LinearShape kNvfp4N16384K5120;
extern const Nvfp4LinearShape kNvfp4N34816K5120;
extern const Nvfp4LinearShape kNvfp4N5120K6144;
extern const Nvfp4LinearShape kNvfp4N5120K17408;
// The 27B output head (NVIDIA's NVFP4-QAD artifact): FP32 or BF16 logits, 16-bit activations or three terms.
extern const Nvfp4LinearShape kNvfp4N248320K5120;
// A DSpine drafter's NVFP4 projections beyond the target's shapes (the 27B's: attention output, feature
// projection), A16 only.
extern const Nvfp4LinearShape kNvfp4N5120K4096;
extern const Nvfp4LinearShape kNvfp4N5120K25600;
// Inkling 2 Mini's DFlash2 drafter's NVFP4 MLP (gate/up, down), A16 only.
extern const Nvfp4LinearShape kNvfp4N13824K2304;
extern const Nvfp4LinearShape kNvfp4N2304K6912;
// Qwen4-35B-A3B's DFlash2 drafter's NVFP4 MLP (gate/up, down), A16 only.
extern const Nvfp4LinearShape kNvfp4N12288K2048;
extern const Nvfp4LinearShape kNvfp4N2048K6144;
// Muse Glimmer 1.5 30B: attention input parent and output (A16, or two or three terms), and the statically calibrated MLP gate/up and
// down (A4 at every width, or two or three terms; never A16).
extern const Nvfp4LinearShape kNvfp4N8704K6656;
extern const Nvfp4LinearShape kNvfp4N6656K4096;
extern const Nvfp4LinearShape kNvfp4N39936K6656;
extern const Nvfp4LinearShape kNvfp4N6656K19968;
// Its DFlash2 drafter's feature projection, A16 only.
extern const Nvfp4LinearShape kNvfp4N6656K33280;
// Its vision tower's MLP up projection: 16-bit activations or three terms.
extern const Nvfp4LinearShape kNvfp4N8960K1536;
// Qwen4-35B-A3B's DSpine2 drafter's NVFP4 projections (recipe qwen4_35b_a3b_dspine2_nvfp4), A16 only.
extern const Nvfp4LinearShape kNvfp4N8192K2048;
extern const Nvfp4LinearShape kNvfp4N10240K2048;
extern const Nvfp4LinearShape kNvfp4N4224K2048;
extern const Nvfp4LinearShape kNvfp4N10496K2048;
extern const Nvfp4LinearShape kNvfp4N2048K4096;
extern const Nvfp4LinearShape kNvfp4N2048K12288;
extern const Nvfp4LinearShape kNvfp4N3072K4096;
extern const Nvfp4LinearShape kNvfp4N2048K2048;
extern const Nvfp4LinearShape kNvfp4N4096K6144;
extern const Nvfp4LinearShape kNvfp4N6144K2048;
extern const Nvfp4LinearShape kNvfp4N2560K2048;
extern const Nvfp4LinearShape kNvfp4N1536K2048;
} // namespace infernix::ops::detail
