# The lossless route (`--lossless`)

Status: every model family runs it, for text with `--kv-dtype bf16` and no speculation ([option](../cli.md)).
Dated notes below record its development. The owner's decisions behind it are
recorded in [model quality §6.1](model-quality.md#61-the-reproducible-route-and-the-fast-paths); this document
is the authority for what the route computes and how it is qualified.

## 1. Definition

`--lossless` computes the arithmetic the model was trained in, exactly:

- **The model's operations, in its training framework's order.** For Qwen3.5/3.6/3.8 the authority is
  Hugging Face Transformers' `modeling_qwen3_5.py` and `modeling_qwen3_5_moe.py` (version 5.5): every
  PyTorch operation of the forward pass, with the dtype that operation produces there (BF16 for the
  model's activations, FP32 where the code upcasts). A fused kernel that the model was trained with
  counts as one operation: FLA's gated delta rule (with its in-kernel L2 norm) and flash attention.
- **Each operation correctly rounded.** Its result is the exact value of the operation on its inputs
  as given, rounded once to the operation's dtype (round to nearest, ties to even; IEEE infinities and
  NaN). Elementwise IEEE operations are already correctly rounded; reductions (matrix products, sums,
  means) are exact and then rounded; transcendental functions (exp, sigmoid, SiLU, softplus, rsqrt,
  cos, sin) are correctly rounded binary32 functions. Zeros carry IEEE's signs: a product's zero the
  exclusive or of its operands' signs, a negative value rounding to zero -0, the sum of two zeros as
  IEEE adds them, and a reduction whose exact value is zero +0 (its accumulator starts at +0).
- **Weights decoded exactly.** A quantized weight is its format's value as a real number (a row-split
  code times its FP16 group scale; NVFP4 an E2M1 code times its E4M3 block scale and the global scale;
  row FP8 an E4M3 code times its BF16 row scale). No weight is rounded to BF16 first.
- **BF16 KV with V stored losslessly**, the only KV format of the route: `--kv-dtype bf16`, whose
  pages on this route hold K and V as BF16 bit for bit (elsewhere `bf16` stores V as FP16, which holds
  every BF16 value with 2^-17 <= |v| < 2^16 exactly but rounds the rest).

So the output is a function of the request and the artifact alone: no batch, chunk, prefill/decode,
speculative, placement or build dependence, and anyone can check any value with exact arithmetic.
It is not Hugging Face's bits (theirs depend on GPU, kernels and batch); it is what Hugging Face
would compute if every operation returned its correctly rounded result.

## 2. Qwen3.5 operations

Notation: `bf16(v)` and `fp32(v)` are the correctly rounded value of the exact real v.

**Embedding.** The token's row, decoded exactly and rounded to BF16 (an exact copy for BF16 tables).

**RMSNorm** (`Qwen3_5RMSNorm`, weight w): with x the BF16 input upcast exactly,
`m = fp32(mean(x^2))`, `r = fp32(rsqrt(fp32(m + eps)))`, `y = fp32(x r)`,
`out = bf16(fp32(y fp32(1 + w)))`.

**Gated full attention** (`Qwen3_5Attention`):
- `[q | gate] = bf16(h W_q)`, `k = bf16(h W_k)`, `v = bf16(h W_v)` (each projection one exact sum per
  output, rounded once);
- `q = q_norm(q)`, `k = k_norm(k)` (RMSNorm per head);
- RoPE: `cos, sin = bf16(fp32(cos(fp32(position fp32(inv_freq)))))` and likewise sin, per HF's FP32
  frequency computation (inv_freq = fp32(1 / theta^(2i / d))); `q_rot = bf16(bf16(q cos) + bf16(rotate(q) sin))`
  (the BF16 tensor operations of `apply_rotary_pos_emb`), the rest of the head unrotated;
- attention as one operation: `o = bf16( sum_j p_j v_j / sum_j p_j )` over the causal keys, with
  `s_j = (q . k_j) d^-1/2` exact (d^-1/2 = 2^-4 for d = 256), `m = max_j s_j`,
  `p_j = fp32(exp(fp32(s_j - m)))` (flash attention's binary32 exponentials of a binary32 argument),
  and the two sums exact;
- `o = bf16(o bf16(sigmoid(gate)))`; `out = bf16(o W_o)`.

**Gated DeltaNet** (`Qwen3_5GatedDeltaNet`):
- `mixed = bf16(h W_qkv)`, `z = bf16(h W_z)`, `b = bf16(h W_b)`, `a = bf16(h W_a)`;
- causal conv (`causal_conv1d_fn`, one operation): `c = bf16(silu(fp32(sum_tap w x)))`, the sum exact before
  its one rounding to binary32 (the kernel accumulates in binary32 and applies SiLU to that: SiLU of the exact
  sum rounded once to BF16 differs where the SiLU lands within a binary32 step of a BF16 midpoint, which the
  layer-by-layer comparison with the publisher's code found at one value of the 27B's layer 28);
- `beta = bf16(sigmoid(b))`; `g = fp32(-fp32(exp(A_log)) fp32(softplus(fp32(a + dt_bias))))`;
- the gated delta rule (FLA's kernels, whose L2 norm runs in FP32; the recurrence is
  `torch_recurrent_gated_delta_rule`'s, each operation correctly rounded, since a recurrence has no
  single exact output): `q̂ = fp32(q fp32(rsqrt(fp32(fp32(sum q^2) + eps))))` and `k̂` likewise,
  `q̂ = fp32(q̂ fp32(d_k^-1/2))`; then per head with state S (FP32 [d_k, d_v]), operation by operation as
  in that function: `S = fp32(S fp32(exp(g)))`, `u_j = fp32(sum_i fp32(S_ij k̂_i))` (the products rounded,
  their sum exact and rounded), `δ = fp32(fp32(v - u) beta)`, `S_ij = fp32(S_ij + fp32(k̂_i δ_j))`,
  `o_j = bf16(fp32(sum_i fp32(S_ij q̂_i)))`; prefill runs the same recurrence token by token, so a token's
  bits do not depend on how the prompt was split;
- gated norm (`Qwen3_5RMSNormGated`), o upcast exactly: `n = bf16(fp32(o fp32(rsqrt(fp32(fp32(mean(o^2)) + eps)))))`,
  `y = bf16(w n)`, `out = bf16(fp32(y fp32(silu(z))))`;
- `out = bf16(out W_out)`.

**MLP** (`Qwen3_5MLP`): `g = bf16(x W_gate)`, `u = bf16(x W_up)`, `a = bf16(silu(g))`,
`hm = bf16(a u)`, `out = bf16(hm W_down)`.

**Sparse MoE** (`Qwen3_5MoeSparseMoeBlock`):
- router: `l = bf16(x W_router)`, `p = fp32(softmax(l))` per element (one operation), top-k by value
  (ties: the lower expert id first), `w_i = fp32(p_i / fp32(sum_topk p))`;
- each selected expert e (ascending id): its MLP as above, `y_e = fp32(out_e w_e)`; the block's sum
  starts at BF16 zero and adds `bf16(y_e)` in ascending expert id, each sum rounded to BF16;
- shared expert: its MLP, `s = bf16(bf16(sigmoid(bf16(x w_gate))) out_shared)`;
- `out = bf16(experts + s)`.

**LoRA adapter** (`--lora`; PEFT's `lora.Linear` at v0.17.1 as `PeftModel.from_pretrained` loads it, the
default `autocast_adapter_dtype=True`): the adapter's factors are upcast to FP32 (BF16 and F16 factors exactly;
F32 ones as stored), and an adapted projection's input x (BF16) is cast to FP32 (exact). With y = the base
projection's BF16 output above, A [r, K], B [N, r] and the module's scale s (`lora_alpha / r`, or
`/ sqrt(r)` with rsLoRA, a Python float): `u = fp32(A x)` and `d = fp32(B u)` (each an exact sum rounded once to
binary32), `t = fp32(d fp32(s))` (PyTorch multiplies a binary32 tensor by a Python scalar in binary32), and the
adapted output is `bf16(fp32(y + t))` (the BF16 output promoted exactly, the binary32 sum rounded once, cast back
to BF16 by PEFT's `result.to(torch_result_dtype)`). It applies to the full-attention q_proj (its query and gate
rows), k_proj, v_proj and o_proj and to the dense MLP's gate, up and down projections, each before the next
operation that reads the projection's output (the norms and RoPE, the sigmoid gate, SiLU, the residual add).
Owner's veto point: this follows PEFT's default load; an adapter loaded with `autocast_adapter_dtype=False`
would compute in BF16 instead.

**Decoder layer.** `h = bf16(residual + mixer(norm(residual)))`, then the same for the MLP or MoE.

**Head.** `norm(h)`, then logits `fp32(h W_head)` (each an exact sum rounded to binary32: the scoring
and sampling inputs). Transformers returns the head's output in BF16, and training's loss upcasts
those values; the route keeps the exact sum rounded once to FP32 instead (owner's decision,
2026-10-21). `--logits-dtype bf16` (every route, 2026-10-25) gives Transformers' own dtype: each exact
sum correctly rounded to BF16 (once, not through FP32), for comparisons with references and engines
that round the logits. The logits feed nothing inside the model, so no layer is calibrated to their rounding,
and a BF16 rounding of logits of magnitude 8-32 (rms error 0.02-0.04) would add a KL of roughly
1.5e-4 to 6.5e-4 per position (an estimate) to every gate measured against the route. llama.cpp's
KL baselines also use FP32 logits.

## 2a. Qwen3.8-Flash-Next operations (`Qwen4ExpForCausalLM`)

The authority is Transformers' `modeling_qwen4_exp.py` (main at 3bb8b727, 2026-10-20; downloaded to
`.local/hf-src-qwen4exp`), read with the same rules as §1. Two rules settle what the code leaves to the
implementation: a Python scalar meets a BF16 or FP32 tensor as a binary32 value (PyTorch's opmath), and an
operation on BF16 tensors returns the BF16 rounding of its exact value (a `.mean` or `.sum` included).
H is hidden_size, C = hc_count (4) streams, R the C·H-wide residual stream (BF16).

Qwen4-35B-A3B (`Qwen4MoeForCausalLM`, stored model type `qwen4_moe_text`) runs these operations unchanged. Its
authority is Transformers' `modeling_qwen4_moe.py` at main e5f7ee3 (PR #51678, 2026-12-03, installed as
5.26.0.dev0), the file generated from `modular_qwen4_moe.py`, which inherits every text module and the text
configuration from `qwen4_exp` as it stood at that commit (only indexer defaults differ, and the artifact stores those
fields). Its n-gram rows are FP8 E4M3FN with a per-tensor BF16 scale, decoded as below. `tools/quality/shadow` runs
each model on its own commit and module. On 2026-12-14 the NVFP4 Dense8 artifact's route (its FP8 volume; certify
key `q4m`, the IQS-1 main set, windows 0/8/16/24 of 512 tokens, every 16th position) matched it on all four windows:
all 30,791,680 logits at the 124 kept positions bit for bit, top-1 equal at each (62 minutes on the CPU).

**Embedding and streams.** The token's row decoded exactly and rounded to BF16; R = C copies of it.
Rotary cos and sin as in §2 (the text positions, interleaved MRoPE).

**Hyper-connection** (`Qwen4ExpTextGatedResidual`, one before the mixer and one before the MoE of every
layer, and the final mixer without the inject): n = the grouped RMSNorm of R (each stream of H its own
RMSNorm with 1 + w, §2's arithmetic); d = bf16(n W_down) (C·H to hc_lowrank); d = bf16(d / C);
m = bf16(silu(d)); u = bf16(m W_up); u = bf16(sigmoid(u)); x = bf16(mean over the C streams of
bf16(u n)) (the input of the block); with the inject, j = bf16(n W_inject) (C outputs), j = bf16(j / C),
j = 2 bf16(sigmoid(j)) (exact). After the block's output y: R = bf16(R + bf16(y j_c)) per stream c.

**PLE layer** (the layers listed in ple_layer_ids, before the attention hyper-connection): the n-gram
ids (integer hashing, exact); e = the n-gram rows decoded exactly and rounded to BF16; k = the grouped
RMSNorm of bf16(e W_key) (C·H); v = bf16(e W_value) (H); q = the grouped RMSNorm of R;
g_c = bf16(bf16(sum_i bf16(k_ci q_ci)) / fp32(sqrt(H))) per stream (the sum exact, rounded once);
g_c = bf16(sqrt(bf16(max(|g_c|, fp32(1e-6))))) sign(g_c) (the clamp and the square root each a BF16
operation, sqrt correctly rounded); gated =
bf16(bf16(sigmoid(g_c)) v); c = the grouped RMSNorm of gated; the dilated depthwise causal convolution
of c (dilation ngram_size, kernel ple_conv_kernel_size, zeros before the sequence) rounded to BF16, then
bf16(silu(.)) (F.conv1d and F.silu, two operations: no fused kernel serves a dilated convolution);
out = bf16(gated + conv); R = bf16(R + out).

**Gated DeltaNet** (`Qwen4ExpTextGatedDeltaNet`): as Qwen3.5's (§2), the gated norm's gate being
output_gate_type's function (sigmoid or SiLU) of z, in binary32. The query scale is FLA's
multiplication by fp32(d_k^-1/2) (the kernel the model was trained with; the torch fallback divides).

**QSA attention** (`Qwen4ExpTextAttention` with its indexer):
- indexer: [q_i | k_raw] = bf16(x W_index); q_i = RoPE(RMSNorm(q_i)) per index head; the visible keys
  0..t of query t form b = floor((t + 1) / r) blocks of r (r = indexer_compress_ratio) and a tail;
  each block's key bf16(fp32(mean of its r raw keys)) (the mean rounded to binary32, then to BF16), its
  RMSNorm, RoPE at the block's first position; score_b = fp32(fp32(sum over index heads of
  relu(fp32(q_h . key_b))) / fp32(sqrt(d_index))) (each dot product and the sum exact, rounded once);
  the min(budget / r, b) highest scores (ties: the lower block), their tokens and the tail selected;
- attention: as Qwen3.5's (§2: q, gate, k, v projections, q_norm, k_norm, RoPE, the exact scores and
  correctly rounded exponentials, bf16(sum p v / sum p)) over the selected keys only (SDPA's fused
  operation; eager attention is not the trained kernel); o = bf16(o bf16(sigmoid(gate))); bf16(o W_o).

**Sparse MoE** (`Qwen4ExpTextSparseMoeBlock`): l = bf16(x W_router); p = fp32(softmax(l)); the top k by p
(ties: the lower expert); w = bf16(fp32(p / fp32(sum of the top k))) (**BF16**, unlike Qwen3.5: the code
casts to the logits' dtype); each selected expert in ascending id: its MLP (§2), y_e = bf16(out_e w_e)
(a BF16 product), the block's sum from BF16 zero adding y_e, each sum rounded to BF16; the shared expert
and its gate as in Qwen3.5; out = bf16(experts + shared).

**Head.** x = the final mixer's output (BF16, H); logits fp32(x W_head) as for Qwen3.5.

## 2b. Inkling 2 operations (`Inkling2LoopForCausalLM`; draft, 2026-11-22)

The authority is Transformers PR #51050's `modeling_inkling2_loop.py` (copied to `.local/inkling2/ref/tfloop`), read
with §2a's rules (a Python scalar meets a tensor as binary32; an operation on BF16 tensors returns the BF16 rounding of
its exact value; matmuls, `F.conv1d`, `mean`, `vector_norm` and `F.softmax` are each one exact operation rounded once;
the code's scalar expressions dispatch, traced on torch 2.14: `t / x` as `reciprocal` then `mul`, `x / math.sqrt(k)` as
`div`, `1 - f` as `rsub`, a BF16 tensor times a Python float as one `mul`),
except for the routed experts, whose authority is the checkpoint's declared quantized arithmetic ([Inkling design
§2.4, §16.1](inkling2_mini-design.md#24-numerics-the-checkpoint-declares)) rather than the code's dequantized BF16
path. H = 2304; 48 layer visits (prelude 0-5, the core 6-17 three times, coda 18-23). The scored-window route
implements this section (§3a); the shadow evaluation does not cover Inkling 2 yet. Points marked **(decision)** wait
for the owner and run as recommended meanwhile.

**Weights.** Every tensor is BF16 but the attention-residual and message queries and the router bias (FP32);
`_keep_in_fp32_modules_strict` upcasts the router weight, the static and post-sublayer conv taps and the message gates'
F and G exactly. The experts: NVFP4 `c s (amax / den)` (layers 0-19) and MXFP8 `e4m3 2^(e-127)` (20-23), exactly.

**Norms.** Unweighted rms of x (upcast exactly): `m = fp32(mean(fp32(x^2)))`, `r = fp32(rsqrt(fp32(m + eps)))`,
`y = fp32(x r)` (x · rsqrt, not x / sqrt; the square exact for BF16 inputs, rounded for FP32 ones). RMSNorm (weight w,
no 1 + w): `out = bf16(fp32(w y))`. Embedding: `e = RMSNorm(E[t])`.

**Mix** (block attention residuals): sources `[blocks (BF16); partial]` upcast (the partial BF16 for attention-input
mixes and the final mix, FP32 for MLP-input mixes); `n_j = rms(s_j)`; `l_j = fp32(w · n_j)`, then
`l_j = fp32(l_j fp32(2304^-0.5))`; `p = fp32(softmax(l))` over at most 5 sources; `out = fp32(Σ p_j n_j)`, FP32 into
the gate or the norm. Full layers' attention input has three queries (x_q, x_k, x_v).

**Message gate** (core passes 2-3): messages `m = mix_u([h12^(p-1), h18^(p-1)])` (four FP32 queries: q, k, v, mlp);
`z = bf16([rms(x); rms(m)])`, `z = bf16(z W_down)` (4608 to 64), `f = fp32(tanh(fp32(z F)))`, `g = fp32(tanh(fp32(z G)))`,
`out = fp32(fp32(fp32(1 - f) x) + fp32(g m))`, then the layer's RMSNorm.

**Attention** (x_q, x_k, x_v the normed BF16 rows):
- `q = bf16(x_q W_q)` [24 x 128], `k = bf16(x_k W_k)`, `v = bf16(x_v W_v)` [8 x 128], `r = bf16(x_q W_r)` [24 x 16],
  `gate = bf16(x_q W_gate)`, `sink = bf16(x_q W_sink)`.
- Scaled L2 clip (q with s_q, r with s_r): `y = fp32(q s)` (exact), `ν = fp32(norm2(y))` per head,
  `c = min(fp32(fp32(1 / fp32(ν + 1e-6)) t), 1)` (`t / tensor` is the reciprocal times t), `out = bf16(fp32(y c))`;
  t = 22.6274166 for q, 8 for r. Full layers then `out = bf16(fp32(out τ))`,
  `τ = fp32(1 + fp32(0.1 fp32(ln(max(fp32((pos + 1) / 8192), 1)))))`.
- Static conv (sliding K and V; every post-sublayer conv; taps w[0..3], w[3] the current token):
  `c_t = fp32(Σ_k w[k] x_{t-3+k})` (zeros before the sequence), `out = bf16(fp32(fp32(c_t + x_t) / fp32(√5)))`. Dynamic conv
  (full layers' K and V): `tap_t = bf16(x_t W_tap)` (32), `w_{c,d} = fp32(static[d,c] + tap_t[(c / 128) 4 + d])`,
  `c_t = fp32(Σ_d fp32(x_{t-d,c} w_{c,d}))`, `out = bf16(fp32(fp32(c_t + x_t) / 3))`.
- `k = clip_22.6(conv_k)`, `v = rms(conv_v)` per head (BF16).
- Relative bias `T_h(i, d) = bf16(Σ_c r_{h,c} P[c, d])` for 0 <= d < 1024, else +0.
- **(decision; implemented as recommended: the code has no other attention, `_supports_sdpa` and
  `_supports_flash_attn` are False)** Scores, as the code's eager path computes them: `a = bf16(q_h · k_j)`, `a = bf16(a fp32(128^-0.5))`,
  `a = bf16(a + T)`, `a = bf16(a + mask)` (finfo(bf16).min off the window: sliding i - 1024 < j <= i, full j <= i);
  `p = fp32(softmax([a; sink_h]))` over the visible keys and the sink; the sink's column dropped; `p = bf16(p)`;
  `o = bf16(Σ_j p_j v_j)`. (The reproducible route's FP32 scores, NUMERICS.md, are its own pin.)
- `σ = fp32(sigmoid(gate))`, `a' = bf16(fp32(o σ))`, `y = bf16(a' W_o)`, then the post-attention conv.

**Residuals.** At a block boundary (layer index a multiple of 6) ρ = c, else `ρ = fp32(h + c)` (FP32, not rounded);
the MLP input mix over `[blocks; ρ]`, the gate, RMSNorm, the MoE, the post-MLP conv d; `h' = bf16(fp32(ρ + d))`.

**MoE.** `l = fp32(x W_router)`, `s = fp32(sigmoid(l))`, the top 8 of `fp32(s + bias)` (ties: the lower expert),
`γ = fp32(fp32(s / fp32(fp32(Σ_8 s) + 1e-20)) 8)`, the slots in descending key order. **(decision, D4; implemented
as recommended: the trained arithmetic of the reference kernels, each operation correctly rounded)** Each expert: x
quantized by its layer's rule (four-over-six on layers 0-19, MXFP8 on 20-23, `canonical_math.h`'s binary32 steps),
whose value is `c s outer` (`outer = fp32(amax fp32(1/1536))`) or `e4m3 2^(e-127)`;
`[g | u] = bf16(Σ (c s)_w (c s)_x · outer · amax_e / den)` with every factor exact (MXFP8: the exact sum);
`sc(v, k) = fp32(fp32(tanh(fp32(v / k))) k)`, `h = bf16(fp32(fp32(fp32(sc(g, 4) fp32(σ(g))) sc(u, 25)) γ))` (γ
inside the activation, before h's quantizer); h quantized the same way; `y_e = bf16(the exact down sum, its factors
exact)`; the block's output `bf16(v)` with v folded in binary32 from +0 over the 8 slots in order. Transformers'
dequantized order (γ on y_e, `fp32(amax / den)`, FP32 index_add) is the alternative.

**Head.** `x = RMSNorm(mix_out([e, h6, h12^3, h18; h]))`; `ℓ = fp32(x W_head)` (each an exact sum rounded once to
binary32, as for the Qwen families: owner 2026-10-21) over the 200,058 real rows; `L = fp32(fp32(tanh(fp32(ℓ / 30))) 30)`.
`--logits-dtype bf16` (2026-11-29): `ℓ = bf16(x W_head)`, each exact sum correctly rounded once to BF16, and the same
FP32 softcap of it, as Transformers' BF16 model computes `lm_head(x).float()` and its softcap; `L` stays binary32.

Scoring's log-probabilities (and the prompt readout's) come from `L` on the host in FP64: `(L_t - max) - log1p(rest)`,
`rest` the sum of `exp(L_j - max)` beside one occurrence of the maximum (`models::log_normalizer`). **A scoring fix,
2026-12-17 (DR-613, under the owner's rule of 2026-12-08 that a fix may change bits):** the log of `1 + rest` rounded a
near-certain token's `-rest` (below 1.1e-16) to 0; every reported log-probability may change in its last bits, the
logits themselves do not. `SCORING` in `tools/quality/certify.py` is 3 since this fix.

## 2c. Muse Glimmer 1.5 operations

The text model of `MuseGlimmerForConditionalGeneration`.

The authority is Transformers' `modeling_muse_glimmer.py`, read with §2a's rules. H = 6656, 32 query and 2 KV heads of 128.
The MLP's calibrated 4-bit inputs are the quantized release's own approximation and not the model's arithmetic: every
projection takes its BF16 input whole, against the weight's exact value (E2M1 code times E4M3 scale times the FP32 multiplier).

- **Norms.** With x upcast exactly, `y = fp32(x r)`, `r = fp32(rsqrt(fp32(fp32(mean(x^2)) + eps)))`. The blocks' four norms give
  `bf16(fp32(y fp32(1 + w)))`, the final norm `bf16(fp32(y w))`, the embedding's and the query and key norms `bf16(y)`.
- **Embedding.** The row's exact value rounded to BF16, then its norm.
- **Attention.** `q`, `k`, `v` and `g`, each `bf16(x W)`; `q = bf16(norm(q) fp32(qk_scale_factor))`, `k = norm(k)`; on the 39
  sliding layers §2's RoPE over the whole head, on the 13 global ones none. Attention is one operation as in §2, with
  `s_j = (q . k_j) 128^-1/2` and the irrational factor exact, over the keys up to the query's own (a sliding layer: the last
  2,048). Then `o = bf16(o bf16(sigmoid(g)))` and `bf16(o W_o)`. **(decision, as recommended:** the code also offers an eager
  form that rounds the scores and probabilities to BF16; the fused operation is what the model was trained with on other
  families, and the checkpoint does not say.**)**
- **Residuals and MLP.** `x = bf16(x + norm(branch))`; the MLP as in §2.
- **Head.** `l = fp32(x W_head)`, `l = fp32(l fp32(output_multiplier))`, `L = fp32(fp32(tanh(fp32(l / T))) T)`.

The route covers causal scoring and text generation with `--kv-dtype bf16`, without drafting, adapters or vision. Its attention
pads the 128-wide heads to the shared kernel's 256 and rounds each score difference D as D times the square root of two
(`lossless_gathered_attention`).

## 2d. Mistral 5 Nano operations (`MistralLarge5ForCausalLM`; draft, 2026-12-18)

The authority is Mistral's vLLM fork (`vllm/models/mistral/mistral_large5`), read with §2a's rules.
The experimental text route uses stored BF16 weights and the checkpoint's MXFP4 expert codes and scales.
Qualification is in progress. See [the operation evidence](mistral5_nano-design.md#911-lossless-and-reproducible-counterparts-every-op)
and [the R1 comparisons](mistral5_nano-design.md#144-model-level-quality). The full-model quality gate remains open.
No vision, drafting or activation override on the lossless route.
The seeded scoring diagnostic in §5 is available for both text references.

For Nano's IQS-2 G1 check use the pinned Mistral vLLM checkout
(`16916ca8d880553d3fa46e40715654c1b6d2f2c3`) with the capture from
`tools.quality.certify`. From a Python 3.11 environment run

```bash
python -m tools.quality.shadow RUN/conformance/mistral5 --artifact ART --mistral-fork CHECKOUT --out RUN/checks/shadow-mistral5.json
```

The CPU shadow verifies the source digests, extracts the publisher's
trunk, layer, dense and latent forward methods, input reads and
Householder expansion, and supplies the exact operations below.
It uses the single-rank branches with separate reads and writes,
no communication or expert overlap, and reads the stored RG16
bytes by expert. Capture lengths through 2,048 require no index
pruning. The check rejects longer sequences. Test the selector
separately on either side of that boundary. Every captured FP32
logit must match. A prefix-only run cannot qualify G1.

With equal-length histories the shadow groups independent rows across
sequences for matrix reads. Convolutions, GDP and attention keep their
sequence dimension. For a bounded run add `--mistral-checkpoint FILE.npz`
and repeat the same command after interruption. The fork's pipeline
boundary passes the three BF16 residual streams. Each complete block
atomically replaces the previous checkpoint. A restart checks content,
next layer, token order, artifact parts, fork, Torch and shadow code.
Only the final comparison writes a result.

The separate text design reference uses the same correctly rounded operations
with explicit weight and activation choices. Its Nano KV step defaults
to `fp8-blocked` in the CLI and offline evaluator. Split each 256-element
BF16 key and value into consecutive 128-element groups. For each group
use the least normal power of two covering its absolute peak at 448,
zero for an all-zero group. Encode unrotated E4M3FN with ties to even.
Store the four FP32 scales after the 512 codes. The reference decodes
these rows to BF16 with one rounding before exact attention, one sequence
at a time. This adds at most one context of BF16 pages to transient
scratch. `--kv-dtype bf16` skips the codec and retains BF16 K and V.
Plain `--lossless` always requires BF16 KV.
Use `--reference --weights mixed8 --reference-experts bf16` for the SM120
comparison. The default expert input precision on `--reference` is MXFP8.
For the scaled dense matrices loaded as MXFP8, the activation has 32 values
per group, E4M3FN codes, and the least power of two that covers the peak at
448. Scale byte zero yields signed zeros in the pinned SM120 quantizer.
This convention is separate from treating byte zero as the minimum UE8M0
power. Expert MXFP8 applies to the latent input and the post-activation
values. Products keep the codes and their group scales through the exact
sum. The SM100 expert path still requires hardware comparison.

- **Matrices.** Decode weights exactly, sum products exactly and round to BF16. The router returns FP32.
  The vocabulary head defaults to FP32. With `--logits-dtype bf16` round the exact logit sum directly
  to BF16 and widen it exactly for scoring or sampling. In an MXFP4 expert unit each signed E2M1 code has the group's
  power-of-two UE8M0 scale. The lossless path uses all BF16 input bits.
- **Sparse attention.** Affine query and key LayerNorm use an exact mean rounded to FP32, FP32 centering
  and squaring, exact mean square rounded to FP32, then FP32 epsilon addition, reciprocal square root,
  normalization, gain and bias. Round the output to BF16. Keep the per-token E4M3 indexer on every route.
  Each head's complete FP8 dot rounds to FP32 before ReLU. Multiply by the signed query factor in FP32,
  round the exact sum of four products to FP32 and multiply by the key scale in FP32. Select up to
  2,048 visible keys with lower logical position winning ties. Use §2 attention with scale 1/16,
  BF16 K and V, and only the selected positions.
- **Feed-forward.** Compute `c = fp32(16 fp32(tanh(fp32(x / 16))))`. Shared and dense layers
  square the positive part of c in FP32, then cast to BF16. The routed experts cast c to BF16
  before squaring. Routing uses correctly rounded FP32 sigmoid and adds bias only for selection.
  Take ten experts, ties to lower ID. Divide each unbiased probability by their exact sum rounded
  to FP32, then apply the scale, both in FP32.
- **Latent output.** Round each weighted product to FP32, sum exactly, round to FP32 then BF16.
  RMS normalization rounds the exact mean square to FP32, adds FP32 epsilon and takes FP32 reciprocal
  square root. Multiply in FP32, round to BF16, then apply the BF16 gain in BF16.
- **Wide residual.** Retain three BF16 streams. The routed and shared branches meet in BF16.
  Round retention in BF16 before the scaled update. Round each exact three-stream read to BF16,
  then use the same normalization boundary as the latent output.

**Gated DeltaProduct** (24 heads, d_k 128, d_v 64, three Householder steps a token; the reference runs FLA's gated delta
rule over the expanded steps, q zero but on a token's last step and g zero but on its first):
- gates from the [96, T] gating rows (decay rows, then the β logits h 3 + j): `g = fp32(-fp32(exp(A_log))
  fp32(softplus(fp32(decay + dt_bias))))`, as §2's g; `beta_j = fp32(sigmoid(logit_j))`, binary32 (the reference's
  `beta_logits.float().sigmoid()`), not §2's BF16;
- per token, §2's gated delta rule over the three steps: `S = fp32(S fp32(exp(g)))` once (the other steps' factor
  exp(0) = 1 is exact), then for j = 0, 1, 2 the update with `k̂_j`, `v_j` and `beta_j`, each key normalized as §2's;
  `o = bf16(fp32(sum_i fp32(S_vi q̂_i)))` after step 2 only (the reference discards the zero-q steps' outputs);
- gate-first norm (`RMSNormGated`, `norm_before_gate=False`, groups of 64, the native `forward_static` in binary32):
  `u = fp32(o fp32(silu(z)))`, `m = fp32(sum fp32(u^2) / 64)` (the sum exact), `r = fp32(rsqrt(fp32(m + eps)))`,
  `out = bf16(fp32(fp32(u r) w))`.

## 3. Kernels

**Linear** (`lossless_linear`, `include/infernix/ops/lossless_linear.h`): each 64-element block of an
activation column on a 29-bit integer grid relative to its largest exponent (elements 22-43 binades
below it on a second grid 22 binades lower, multiplied only for the tiles that hold them: SiLU outputs
of strongly negative gates are such elements), four byte limbs against
the weights' integer codes on int8 tensor cores, each scale group's sum exact in int64 and accumulated
exactly in int128, one rounding; an output that lost any bit (a block spanning more than 43 binades, a
term more than 64 binades under the largest possible, a non-finite input) is recomputed with a wide
fixed-point accumulator (352 to 608 bits by format). Formats (each weight its format's exact value, tensor-formats.md): row-split
Q2/Q4/Q5/Q6 (per 64) and Q8 (per 32); `nvfp4` (twice the E2M1 code against 16-element groups on
m16n8k16, the E4M3 scale applied per group, the finished sum divided exactly by the matrix divisor:
the quotient keeps a sticky bit); `fp8_e4m3fn_row_bf16` (the E4M3 value times 2^9 as three balanced
7-bit digit planes, the finished sum multiplied exactly by the row's BF16 scale); BF16 (each 64-element
block of a weight row on a 29-bit grid below its largest exponent as five balanced 7-bit digit planes,
groups of 32, weights 22-43 binades below on a lo grid multiplied only for the 64-row tiles holding them;
a row with a weight further below, or a non-finite one, takes the fallback with a 576-bit accumulator;
a scan of the call's rows finds each block's exponent first); `fp8_e4m3fn_g32_e8m0` (MXFP8: the E4M3
value times 2^9 as three digit planes, the 32-element group's power of two its scale); the GGUF blocks of
`ggml_rows_v1` and `ggml_tiles16_v1` (Q2_0, Q4_K, Q5_K, Q6_K, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL: the
integer code of `ggml::chunk` against its group's scale mant(d) sub 2^(e(d) - 25) kappa per 16, 32 or 64
elements, and for Q4_K/Q5_K the min term -mant(dmin) min_sub times the group's activation sum, exact per
column and grid from the encoding). The grouped form
(`lossless_linear_grouped`) runs a routed-expert bank: each 64-column tile with its own expert's rows. The
tile mode (`lossless_linear_tiles`) runs offloaded experts: each 64-column tile reads its own expert
record (NVFP4 `nvfp4_expert_rg16_v1` units, the finished sum times the matrix's FP32 multiplier;
`fp8_expert_b128_v1` rows with their BF16 128 x 128 tile scales per 64-element group; GGUF expert rows),
its columns through an input map and written through an output map. The planes form (`lossless_linear_planes`) runs a
few columns a plane against consecutive planes of one BF16 weight in one launch (Inkling 2's KV heads). A narrow call
(at most 64 columns, the planes form, or expert tiles that are mostly padding; BF16 and the expert-record formats) runs
its own instantiation of the product kernel, whose warps with no live column skip their products; the wide kernel
carries none of that logic. A narrow BF16 call also splits K over the CTAs it leaves idle (up to 256 in all, a part at
least one K block): each CTA stores its range's exact int128 partial sums (or a mark that a term was dropped), and a
finish kernel adds the parts, then flags the element for the exact fallback or rounds it. The sums are exact, so the
split is invisible in the output.

**Offloaded experts** (`offloaded_moe::WideA16::kLossless`, `ops/offloaded_sparse_moe/cuda/lossless_expert.cuh`):
the call reads each job's column count back once (the route is eager), and each staging pass of jobs is
cut into 64-column tiles of one job; column chunks of 2,048 run the gate/up projection (the tokens'
x through the input map), h = bf16(bf16(silu(g)) u) and the down projection (written to each column's
entry). Every bank serves, an A4 bank's experts too (their weights' multipliers, not the A4 alphas), on
the GPU only.

**Sparse MoE** (`lossless_router`, `lossless_moe_route`, `lossless_moe_gather`, `lossless_moe_combine`,
`include/infernix/ops/lossless_ops.h`): the softmax correctly rounded per element (certified in double,
otherwise double-double); each (slot, column) placed in its expert's run of whole tiles (placement is
free: no column's result depends on it; N pairs take at most 64 floor((N + 63 min(E, N)) / 64) gathered
columns, 512 for one decoded column), the grouped projections, then per column the experts in
ascending id summed in BF16 as `index_add_` does, the shared expert and the residual.

**RoPE** (`lossless_rope_frequencies`, `lossless_rope_table`, `lossless_rope_apply`): inv_freq and the
angles correctly rounded per operation, cos and sin correctly rounded binary32 (double `sincos`
certified, otherwise a double-double reduction with pi/2 in four pieces and Taylor sums), one table per
window shared by every attention layer.

**Gated delta rule** (`lossless_gated_delta_rule`): four CTAs per value head (32 state columns each, two
CTAs per SM, so the 27B's 192 CTAs are one wave) run the recurrence token by token, a column's 128 state
rows on 8 threads (16 each, in registers); each
binary32 sum is exact in a 320-bit accumulator, the 8 partial sums added exactly, and rounded once.

**Gated DeltaProduct** (`lossless_gated_delta_product`, `lossless_gdp_gates`, `lossless_rmsnorm_gate_first`): the gated
delta rule's kernel at 64 state columns (two CTAs per head) looping a token's three steps, 16 tokens staged a pass (their
q, three keys normalized, decay, betas and value slices); q, k and v read as row ranges of the convolution's output.

**Flash-Next operations** (`lossless_flash.cu`): the grouped RMSNorm (`lossless_rmsnorm_grouped`), the
hyper-connection gates, mix and injection (`lossless_hc_gates`, `lossless_hc_mix`, `lossless_hc_inject`:
sums of BF16 values exact at 2^-134), the PLE gate and its dilated convolution (`lossless_ple_gate`,
`lossless_ple_conv_inject`: products of BF16 values exact at 2^-268), the QSA indexer's pooled keys
(`lossless_qsa_pool`) and block selection (`lossless_qsa_select`: each query's relu-summed head scores
exact, divided correctly rounded, the budget's largest by a radix search on the binary32 bits with
ties to the lower block); a sum with an Inf or NaN term takes IEEE binary32 arithmetic.

**Attention** (`lossless_attention`): each 64-element block of a q or k row on a 29-bit integer grid
below its largest exponent, so a score is exact int64 block sums placed in an int128 (a pair whose row
has an element off its grid is scored product by product instead); the exact maximum (pass A, its own
kernel with only the q and k tiles in shared memory), then (pass B, scores recomputed) fp32(s - m)
exact, p correctly rounded; sum p exact, and sum p v from p on a 2^-48 grid and v on its channel's
grid, the dropped bits bounded; the quotient rounded to BF16 when its error interval allows, else the
query is recomputed exactly (every score and sum exact, the rounding decided by exact comparisons). With
a selection (QSA), a query's keys are its tail and its selected blocks.

## 3a. The route

`EngineOptions::lossless` (`--lossless` of `infernix-perplexity`; `infernix-certify reference`)
selects it on Qwen3.5/3.6/3.8 (`Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM`;
`src/models/qwen3_5/execution/lossless.cpp`): a CausalScoring Engine that scores each window in one pass
(its prefill chunk covers max_context), no fast path, FP32 logits. Its attention reads the window's own
keys, so the KV cache plays no part; GDN and the convolution start from zero state. MLP and MoE passes
split the columns 4,096 at a time (column-independent, so the split changes nothing). The log-probabilities it reports
come from those logits through `ops::target_logprobs` and `ops::top_logprobs`, an FP32 log-sum that is not correctly
rounded. **A scoring fix, 2026-12-14 (RX-109, under the owner's rule of 2026-12-08 that a fix may change bits):** the
sum kept the winner's own unit beside terms below half its ulp, so a near-certain token reported 0 for -2.3e-8; it is
now log1p of the sum without one occurrence of the maximum. Every reported log-probability may change in its last
bits, and the change is systematic (the old sum dropped tail mass): on the 35B Dense8's default route over a 5K-word
text at context 2,048, the mean NLL moved 1.96573096 -> 1.96573338 (+1.2e-6 relative). A change like this one raises
`SCORING` in `tools/quality/certify.py` (2 since this fix), so a certification run makes its stored references, noise
twins and design references again instead of reading ones scored the old way.

Generation (`infernix --lossless`, `infernix-serve --lossless`; text requests, `--kv-dtype bf16`, no
speculation; decode rounds as CUDA Graphs) runs the same layers in their cache form
(`execution::LosslessCache`): a prefill chunk or a decode round's columns continue their sequences.
Attention stores each column's K and V bit for bit in the paged cache (`lossless_kv_append`; the
Program allocates the bf16 pages with BF16 V, `paged_kv_lossless_storage_layout`) and reads the
sequence's keys 0..position through its block table (`lossless_paged_attention`); the convolution and
the gated delta rule continue from the lane's source state slot and leave their state in its
destination slot (`lossless_causal_conv_slots`, `lossless_gated_delta_rule_slots`, the state pool's own
layouts). Every operation is the window form's operation on the same values, so a token's logits do not
depend on the prefill chunk, on prefill or decode, on the other requests, on the prefix cache (a resumed
state is an exact copy; the Host tier must keep FP32 state) or on preemption and replay. Sampling and
the grammar constraints read the FP32 logits; sampled requests draw by Gumbel-max. **One bit change, the
owner's call of 2026-11-24:** the Gumbel noise's uniform u (24 bits, plus 2^-25) rounded to exactly 1.0f at
the top draw, which made that support entry's noise infinite, so it won whatever its probability (2^-24 an
entry: about one draw in 800,000 over a 20-entry support); u is now held at the float below 1, so that one
draw changes and every other keeps its bits. **A framing fix, the owner's call of 2026-12-08:** on
Qwen4-35B-A3B the frontend required Qwen3.5's framing (`\n\n` after `</think>`, `\n` between tool calls)
where its chat template writes a bare `</think>` and joins calls directly; the framing is now read from the
template ([constrained decoding](constrained-decoding.md), `ReasoningFormat`, `calls_joined`). Its kernels
and logits keep their bits, but on that model the tokens of a request with a constraint (a tool grammar or
an output constraint after thinking) and of a request whose thinking budget closes its thinking (the
control now ends with the bare `</think>`) change; Qwen3.5, Qwen3.6, Qwen3.8 and Qwen3.8-Flash-Next
artifacts, whose templates keep Qwen3.5's framing, keep theirs. **A sampling fix, 2026-12-13 (RX-09, under
the owner's rule of 2026-12-08 that a fix may change bits):** at a positive temperature so low that the top
candidate's logit over it overflows (1.2e-38 and below for a logit of 16), the capped support's weights were NaN and
every draw went to the first support entry (the last under the default route's CDF draw); they now come from the differences, so tied best tokens share the draws
again. Only such temperatures changed then. **A second sampling fix, 2026-12-14 (RX-113, same rule):** a finite
quotient can be coarse too: tied logits of 19 at T 1e-9 left the rounding of their quotient (-512) in every weight, all
of them 0, and the draws again went to one end of the support. The weights now come from the differences wherever the
best candidate's |logit| / T reaches 2^16, so such rows' draws change; below 2^16 (every temperature of 0.001 or more
with logits within +-65, for instance) the arithmetic and the bits are unchanged. The whole-vocabulary draw (`full_vocabulary`) is not on this route: Inkling 2's lossless requests
keep the 20-candidate cap (`samples_full_vocabulary`), so its own tiny-temperature fix (RX-09, 2026-12-13: keys centred
on the row's largest value once the winning key reaches 2^16) changes no lossless bits. **A third sampling fix, 2026-12-14 (RX-176, same rule):** a capped support whose last weights underflow to 0 (tied candidates with one far below them) normalised to a sum just under 1, and a draw above that sum fell through the inverse CDF to the zero-weight entry; the support now ends at its last entry with mass, so those rare draws take that entry instead, and every other row keeps its support and bits. **A drafting fix, 2026-12-14 (RX-191, same rule):** the DFlash2 selector's parallel scan could draw an interior rank whose q is 0 (its prefix rounded past the uniform); it now draws only ranks with mass, so a sampled request that met that draw drafts another token there and its output can change (the verifier had rejected the zero-q draft). **One penalty rule, the owner's call of 2026-12-13 (CU-03):** the Qwen
families counted forced tokens (a thinking budget's close, inserted control) toward the presence and frequency
penalties; like Inkling 2 they now count only the tokens the sampler chose, live and in a resumed request's
rebuilt counts. A request whose penalties are non-zero (the registered presets' presence penalty 1.5 included:
every Qwen model's non-thinking mode, and Qwen3.6-35B-A3B's thinking mode) and whose output holds forced tokens
changes its tokens after the first forced one, on every route; every other request keeps its bits. **The same rule on
Mistral 5 Nano and Muse Glimmer, 2026-12-22:** both had counted forced tokens; they now follow it, live and after a
resume, with the same change to penalised output that holds forced tokens. On Nano, a penalised request resumed exactly
where it was paused had also lost its counts, and drew its later tokens without them; it now gives the tokens it gives
unpaused.
**Frontend fixes,
2026-12-22 (FD-04, FD-06, FD-15, FD-18, FD-40, same rule):** no kernel changed, only what a request may write or where it ends.
Where the client keeps tools of its own undeclared, the default constraints admit their names, on every model. On Mistral 5
Nano, Muse Glimmer 1.5 and Inkling 2, `tool_constraints:"auto"` with a JSON answer leaves the calls open, as on Qwen. On
Muse, `ignore_eos` is honoured, and a thinking budget that a control closed once closes later reasoning at the same token
with or without a drafter. The reasoning-loop guard acts at its own check, no longer up to a round later with drafts. Every
other request keeps its bits. **Dynamic LoRA fixes, 2026-12-22 (FD-07, FD-09, FD-32, reproducible route of the Qwen3.5
family and Qwen4):** a selected request's forced tokens run with the adapter, a restarted prompt keeps its images, and an
adapter whose projections run other kernels than the unadapted model's is refused. The prefix cache's
file records the route, so a lossless Engine never resumes another route's state. **Frontend fixes, 2026-12-24 (same rule):**
again no kernel changed, only what a reply with tools may write. On the Qwen models a `<tool_call>` quoted in the value of a
call that prose with a stray backtick precedes is text, and no longer opens a call of its own. On Muse Glimmer 1.5 a call cannot name a parameter twice. On Inkling 2 a strict
tool's arguments come in the order in which the next prompt shows them, and a strict tool that refers to its own parameters
gets their grammar. On the Qwen4 family a thinking-budget message longer than the prefill chunk runs in several calls. Every
other request keeps its bits. **Request invariance on the Qwen4 family's reproducible route, the same day:** a prompt no
longer leaves the blocks of its shorter last call in the prefix cache, whose bits could reach another request's reply, and
a round copies at most seven tokens, as a longer one's bits depend on its length, which follows from timing. **Dynamic LoRA
fixes, 2026-12-25 (reproducible route; IC-D165):** on the Qwen4 family a request that the gate leaves alone no longer
decodes with the adapter's terms on the shared expert's `gate_proj` and `up_proj` (an adapter of the router or of the
shared expert's score as well was right). On Mistral 5 Nano (IC-D166) `--lora`'s token embedding term stays in the decode
rounds of a request that `--ablate`'s gate leaves alone. On Qwen3.8-27B with a loop adapter (IC-D168) the gate no longer takes
a turn's score from a request that ran another `loop_passes`: a request's decision is that of its own depth. **Muse Glimmer 1.5 over
INT8 KV, 2026-12-29 (reproducible route):** the global layers' attention multiplies the codes on integer tensor cores, with two bytes of the query and
of the probabilities, instead of values rounded to BF16 and FP16. Its bits change and still depend on the request alone. The lossless
kernels are others and keep theirs.

Attention's key ranges: a call with few CTAs (decode) splits each query's keys into ranges over more
CTAs, a pass of partial maxima, a pass of partial int128 sums from the overall maximum, and a combine
kernel adding them; exact sums make the split invisible in the output.

On Qwen3.8-Flash-Next (`Qwen4ExpForCausalLM`; `src/models/qwen4/execution/forward_lossless.cpp`,
TextConfig::lossless) causal scoring takes the same Engine conditions (one call per window, no fast path,
drafter or vision): Forward's layers run the lossless steps of §2a over the call's own columns. The
projections take each weight's exact value whatever its format (BF16, Q8 and Q4 row-split, row FP8,
MXFP8, GGUF segments with the GDN output's block permutation), the QSA attention reads the window's own
keys (each query's blocks selected from the pooled-key scores once the window holds more complete blocks
than the budget), GDN and the PLE convolution start from zero, the routed experts take the offloaded
lossless pass through serial staging passes (the Program turns off the prefill stream, layer walks and
the CPU split), and nothing is written to the KV cache or the recurrent states. Text RoPE without YaRN
only (the interleaved pairs over the three axes). Generation (text, `--kv-dtype bf16`, no drafter, n-gram
drafts or `--expert-tail-skip`, eager rounds) runs the cache form (ForwardBatch::lossless_keys, the call's
largest position + 1): K/V into the pages (BF16 V), each block the call completes pooled from its raw index
keys (those before the call from the lane's tail), normed, rotated at its first token and stored in the
pooled plane (`lossless_qsa_pool_cache`, `lossless_qsa_pooled_store`), the open block's raw keys into the
tail (`lossless_qsa_tails_store`); each query's selection from its scores against its sequence's gathered
pooled keys (`lossless_qsa_pooled_gather`; `lossless_qsa_select` by position, scored 64 query columns at a
time) once it may have more complete blocks than the budget; attention over the cache with that
selection; the PLE history and the GDN state through the lanes' slots (`lossless_ple_conv_inject_slots`,
the Qwen3.5 slot forms). The sampler reads an FP32 copy of the logits. The certification's references are this route
or the design reference (3b), one scoring pass per window (`infernix-certify reference`; model quality
§6).

On Inkling 2 (`Inkling2LoopForCausalLM`; `src/models/inkling2/execution/lossless.cpp`, ProgramOptions::lossless)
causal scoring takes `--lossless` for text windows with `--kv-dtype bf16` and no fast path: each window runs once
through LosslessForward, §2b's operations over the window's own columns (`include/infernix/ops/lossless_inkling2.h`),
from zero conv state, writing nothing to the KV pool or the lanes' images. Attention runs passes of up to 256 query
columns (fewer once every head's scores would pass 256 MiB): the three query heads of a KV head are one product's
columns, their scores lossless_linear's exact products against the KV head's keys as BF16 weight rows (when a KV
head's columns fit a 64-column tile, one `lossless_linear_planes` launch over all eight);
`lossless_inkling2_attention_probs` applies the eager form's roundings, bias, mask and sink in place, every head in one
launch and a block per (head, query column) (each probability its quotient's correct rounding, decided in binary64 or
else double-double), and the values are their exact product with the KV head's transposed value plane. The routed experts group each layer's entries by expert into 64-column
tiles of their records (`lossless_linear_tiles`; NVFP4 with `den` as the activation divisor and each column's `outer`
as its scale, MXFP8 through the `mxfp8_expert_rg16_v1` bank route). `--reference` with `--kv-dtype bf16` rounds each
visit's V to FP16, as the bf16 profile stores it (`lossless_round_fp16`); the design reference of the coded KV formats
is not built for Inkling 2 yet.

On Muse Glimmer 1.5 (`src/models/muse_glimmer/execution/lossless.cpp`) scoring and generation run §2c's operations eagerly, in
prompt calls of 256 tokens, through the same lanes, prefix cache and recomputation as the other routes. Its kernels are checked
against the exact oracle (`infernix_lossless_ops_test`), and its whole passes for equal bits in calls of 1 to 2,300 tokens, beside
other requests, from the prefix cache and after a pause (`infernix_muse_glimmer_lossless_real_test`). The shadow evaluation does not
cover it, so it has no conformance certificate: against the publisher's code it has been compared in ordinary floating point only.
A `--lora` term is `u = fp32(A x)`, `d = fp32(B u)`, `y = bf16(fp32(y + fp32(d s)))`, each sum exact and rounded once; a zero `B`
leaves every bit. `--reference` (scoring) rounds the MLP's inputs to the release's 4-bit format and V to FP16.

Generation (`infernix --lossless`, `infernix-serve --lossless`; text requests, `--kv-dtype bf16`, no speculation)
runs LosslessForward's cache form (`LosslessLaneState`): each prefill chunk and each decode call of a lane is one eager
call (the router's selections go to the host), a lane at a time, continuing the lane's state in the reproducible
route's layouts with the lossless values. Each convolution's input takes the lane's last three inputs before the call
from its conv ring (`lossless_inkling2_ring_load`; zeros before position 0) and leaves the call's in it
(`lossless_inkling2_ring_store`); attention's key planes hold the keys before the call that its queries see (a sliding
visit's last 1,023 from its window ring, a full visit's every one through the block table:
`lossless_inkling2_keys_load`), then the call's own, its queries' positions offset by those keys, and the call's K and
V are stored bit for bit (`lossless_inkling2_keys_store`; V as its BF16 value, so the pool's V planes are BF16 on this
route). Every operation is the window form's on the same values, so a position's logits do not depend on the prefill
chunk, prefill or decode, the other requests or the prefix cache (whose snapshots are the lane's image and pages, exact
copies; the file records the route); `infernix_inkling2_lossless_real_test` checks the cache form against the window
form byte for byte. Sampling reads the FP32 logits; sampled requests draw by Gumbel-max.

**Decode speed** (RTX 5090, `infernix-serve --lossless` from release `windows-2026.12.02`, one request, two runs of
three short prompts with 128 greedy tokens each, the same replies in both, other CPU load on the machine at times,
2026-12-03): Qwen3.5-122B-A10B NVFP4 (Ornith, every expert in RAM) 5.5-5.9 tok/s, Qwen3.8-27B NVFP4 4.8-4.9,
Qwen3.8-Flash-Next Dense8 7.0-7.4, IQ3_S 8.9-9.0 and FP8 6.3-7.2 (the expert cache's hit rate 78 %, 93 % and 49 %).
These include the shared narrow and split-K products (`6e3e3cf5e`, `38e1c1583`); no build before them was timed on
these artifacts, so their share is not measured (the 122B's 4.7 tok/s is the only earlier figure).

**Transcendental functions** (`src/ops/lossless/cr_math.cuh`): every one takes a binary32 argument, so
its correct rounding is decidable: the double evaluation is accepted when both ends of its error
interval round to the same binary32 (or BF16) value; otherwise the function is evaluated in
double-double arithmetic (relative error below 2^-94), far closer than any binary32 input's exact
value lies to a rounding midpoint (binary32 worst cases are within about 2^-60), and rounded from it.
rsqrt decides a near-midpoint case exactly instead (y > m exactly when 1 > m^2 v).

## 3b. The design reference (`--reference`)

`--lossless` computes the model at its trained precision. A configuration can also declare lossy steps
of its own: activation quantization that its artifact permits, and the KV-cache format the user
selects. `--reference` (`EngineOptions::reference`) is `--lossless` with each declared lossy step
applied exactly where the configuration declares it, and nothing else changed: the exact computation of
the configuration as designed: the certification's reference wherever the artifact declares activation
quantization or the KV format is coded (model quality §6), so a path's engine error is its distance from
this route and the declared steps' own cost (its distance from `--lossless`) is disclosed, never charged.

**Activation quantization.** Every input whose artifact Use permits a lower precision takes it, at every
width and phase (the reproducible route chooses by call width and runs Qwen3.5 decode at 16 bits; the
design does not depend on either):

| Weight, Use | Activation step | Value of the quantized activation |
|---|---|---|
| NVFP4 dense (Qwen3.5), `AllowA4`, activation divisor D | each 16 consecutive K elements of a token: `amax` = max abs value; `sf = fp32(fp32(D amax) / 6)`; `w = e4m3_rn_satfinite(sf)` (0 makes the block's codes 0); `d = e4m3(w)`; each code `c = e2m1_rn_satfinite(fp32(fp32(v D) / d))` (the reproducible route's divisor rule, `quantize_nvfp4_k16`) | `c d / D`, exactly |
| NVFP4 routed experts (Qwen3.8-Flash-Next W4A4: recipe A, Dense8; FP4-Local with `--expert-a4-activations`), the expert's FP32 `input_scale` g per gate, up and down | `s = e4m3_rn_satfinite(fp32(amax / fp32(6 g)))`, `d = fp32(e4m3(s) g)`, `c = e2m1_rn_satfinite(fp32(v / d))` (NVIDIA ModelOpt's rule, `quantize_a4_block`) | `c e4m3(s) g`, exactly |
| FP8 dense (Qwen3.5), `AllowA8` or `AllowA4` | per token over the projection's whole K: `s = fp32(amax / 448)` (0 for a zero column), `c = e4m3_rn_satfinite(fp32(v fp32(1 / s)))` (`fp8_a8.cu`) | `c s`, exactly |

An NVFP4 weight under `AllowA8`, the paired Q4/Q5 projections, the Qwen3.5 sparse MoE banks and the output
head stay 16-bit, as their only arithmetic (no route quantizes the head's input). The quantizer reads the exact route's BF16 input and the product is the
exact sum of the quantized values times the weights' exact values: the scale factors (`1 / D`, `g`, `s`)
are applied exactly, not as the FP32 products the fast kernels multiply by, and the result is rounded once
to the operation's dtype. Where the gate and up inputs of an expert carry different scales they are
quantized separately; the down projection quantizes its input h with its own scale.

**KV cache.** The route stores K and V through the selected `--kv-dtype`'s own encoder (the production
`kv_cache_append` codecs: each row's codes depend on that row alone), applied to the exactly computed
BF16 K and V, and attention reads the stored codes exactly: each row's decoded values (code times scale,
exact) are taken back from the codec's rotated basis exactly (`k = R^T y`, `R = H_256 / 16`), and the
scores, the softmax and the value sums are the lossless route's (`bf16` stores V as FP16, as the format
defines). `k4v2`, `nvfp4` and `k8v4` keep their exact-window rule (a query reads a key's exact INT8 row inside the
window and its stored codes outside it, by position alone). **`nvfp4`'s and `k8v4`'s windows, the owner's calls of
2026-12-21 and 2026-12-22:** each has the window since then, which changed the outputs of that KV format on this route
and the reproducible one; the other formats, `bf16` (the route's default) included, keep their bits. Flash-Next's QSA
selection reads its BF16 pooled keys, which no KV format changes.

**Scope.** Every artifact and KV format of the reproducible route, in CausalScoring and in the forced
certification tool's references (`infernix-certify reference --design`, one scoring pass per window);
generation is not a use of the route. `bf16` KV rounds V to FP16 (`lossless_round_fp16`); every
other format stores the window's K and V through the production `kv_cache_append` (`lossless_kv_encode`: an
identity block table, so the planes hold production's bytes; `k4v2`'s, `nvfp4`'s and `k8v4`'s window rows for every key by the
append's own window-copy steps) and `lossless_codec_attention` reads them: a pack kernel decodes each row
exactly (codes times scales; for a rotated plane the exact H_256 / 16 in 128-bit integers) onto
`lossless_attention`'s grid integers (int32, one exponent per row), and the attention's scores, exponentials,
sums and rounding are `lossless_attention`'s own; a key row whose exact value needs more than 29 bits (a rotated FP8 row: an 18-bit
E4M3 code times an 11-bit scale, then the exact H_256 / 16) keeps the bits the shift to the grid would drop as a
second 29-bit limb, scored exactly beside the first, so such rows stay on the main path; a query against a row
needing more than the two limbs, and every query the error interval leaves undecided, takes an exact fallback
that decodes each key row once. On a 16-bit artifact with `bf16` KV the
design reference differs from `--lossless` only by V's FP16 storage. Its bits are a function of the request,
the artifact and the declared steps, so a reference survives rebuilds like `--lossless`'s.

## 4. Qualification

- Every operation bit-equal to an exact oracle (host big-integer or rational arithmetic, independent of
  the kernel), at the models' shapes, through every route the kernel has (the tensor-core path and the
  exact fallback alike).
- Whole blocks against an FP64 evaluation at the same rounding points, to within those points'
  roundings.
- Reference conformance: the route's whole FP32 logits at chosen positions
  (`infernix-certify capture`) equal, bit for bit, the publisher's model code evaluated in exact
  arithmetic with each operation rounded to its dtype (`tools/quality/shadow`). Only a comparison of every
  captured sequence stands for it: the certificate requires the result's `"complete": true`, so a partial
  `--sequences` run, or a result written before the shadow recorded its coverage, fails G1. A mismatch is localized
  by `python -m tools.quality.shadow.bisect`: with `INFERNIX_LOSSLESS_DUMP_DIR` set the engine writes the
  BF16 residual stream after the embedding, each layer's mixer and each layer, and the tool compares every
  checkpoint with the publisher's code on the first tokens of the same sequence; the first checkpoint
  that differs names the operation to examine.
- Its bits depend on the request and the artifact alone, so the certification stores its references across builds
  and releases (`tools/quality/certify.py`'s reference store) and a release run re-scores one window of
  each to confirm that no bit changed; any change to what this document defines needs the owner's
  approval and a full certification.

## 5. The noise twin

**Attribution.** `EngineOptions::lossless_noise_units` (`ops::LosslessNoiseUnit`: elementwise, attention,
Flash-Next's own operations, the delta rule, MoE, RoPE, linear, GGUF, Inkling 2's own operations) confines the noise to chosen groups of
operations, and `lossless_noise_scale` thins it: every rounding moves from its nearest neighbour to the other
with that share of the twin's probability (`infernix-certify prefill --lossless --noise-seed N --noise-units
LIST --noise-scale S`). With the noise in one group at a time, the twin's KL splits by group; with all groups
at falling strength, the strength at which it equals a shipped route's KL says how noisy that route is.

`EngineOptions::lossless_noise_seed` (`infernix-certify prefill --lossless --noise-seed N`, CausalScoring
only) makes every correctly rounded result of the route a stochastic rounding of the same exact value:
up with probability equal to the discarded fraction of the result's unit in the last place
(`src/ops/lossless/noise.cuh`; the draw is keyed by the seed and the value being rounded, so a run is
deterministic and equal exact values round alike). It is an ideal implementation of the model at its
dtypes, off by at most one unit in the last place at every rounding and by nothing else. Its distance
from the route is the model's own sensitivity to rounding, the noise floor of every route measured against it.
`infernix_lossless_linear_test` checks it against the exact oracle: every output one of its exact
value's two neighbours, as often away from zero as the discarded fractions predict, the same bits for
one seed. The setting is device state shared by the process's lossless Engines on that device: while one holds it,
an Engine of another setting is refused before it changes anything (certify runs each capture in its own process).
Inkling 2's operations (2026-11-29, `LosslessNoiseUnit::Inkling2`) take it at every rounding of
`lossless_inkling2.cu` (its binary32 and BF16 roundings through `noise_scalar.cuh`): a product's, a sum's and a
BF16 rounding's residual exact in binary64, a quotient's the exact remainder over the divisor, a root's and a
function's from their binary64 or double-double values (`cr_tanh`'s two short cuts, below 2^-13 and beyond 9.1,
from binary64 `tanh`); its activation quantizers keep their codes, as the Qwen families' do. Its projections,
attention products and adapters are the linear group's. `cr_rsqrt`'s near-midpoint branch, which the Qwen
families share, takes the noise from that change on (it had kept its nearest value); a Qwen twin's bits change
there only: a root whose binary64 value lies within 2^-51 of a midpoint, about one root in 2^27. `infernix_lossless_inkling2_test`
checks the scalar forms on 2^20 operand pairs against their exact values (each result the nearest value or its
neighbour on the exact value's side, as many moved as the discarded fractions predict), then replays every
exact-oracle case with a seed: each output within 16 units in the last place of the exact result, an attention
probability within the bound its logits' units give (one BF16 unit of a logit moves its probability by up to
e^unit, tens of units at the logits' magnitudes), outputs that move in every rounding operation, none in the
quantizers and copies, none with the noise confined to other groups, and the oracle's bits again without it.

Nano scoring uses the same seeded rounding on its reference and lossless
paths. `Elementwise` covers the index and latent normalizations (including
the weighted reduction), wide residual, convolution, gates, gate-first
norm and dense ReLU². `DeltaRule` covers all three GDP steps and their
normalization and readout. `Moe` covers the sigmoid router and routed
ReLU². `Attention` includes the four-head sparse index selection.
Projections, expert matrices and head use `Linear`. Quantizers, page
transfers and index masks keep their specified exact transforms.
The quality tool checks the full prefill twin against its unperturbed
reference, including the artifact parts, effective weights, expert
arithmetic, logits and KV format. Use the same arguments as for
`infernix-certify reference` with `prefill --lossless --noise-seed 20261022`
and supply the saved reference with `--reference`.
