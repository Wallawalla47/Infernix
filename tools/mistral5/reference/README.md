# Mistral 5 Nano reference (R1)

R1 runs Mistral's own vLLM fork on cut-down checkpoints on the RTX 5090 (WSL Ubuntu), and captures block outputs and
full-vocabulary logits for Infernix's per-block and logit checks. The rows it serves are listed in the
[design's R1 coverage matrix](../../../docs/maintainer/mistral5_nano-design.md#144-model-level-quality).

| File | Runs where | What it does |
|---|---|---|
| `build_slices.py` | Windows or WSL, Python 3.11 | Cuts the checkpoint to the blocks at chosen pattern positions (default 4,5: the first GDP block and the first sparse-MQA block with its MoE) and a vocabulary prefix; writes `served/` (with the `qscale_weight` tensors) and `exact/` (without), each with a `slice.json` manifest holding the file's SHA-256. Reads a local checkpoint (`--source`) or Hugging Face range reads |
| `install_r1.sh` | WSL | Installs the fork at commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3` from its precompiled base wheel (`5443de9e…`) with torch 2.14.0+cu130 |
| `run_r1.sh` | WSL | Copies a slice layout to the WSL disk and runs `r1_capture.py`, saving the command line, log, `report.json`, `ids.json` and `captures.pt` |
| `r1_capture.py` | WSL, the fork's venv | Applies the two SM120 patches (sparse-MQA capability; MXFP4 experts on the fork's Hopper path, MXFP4 × BF16), runs prefill + greedy decode, the extended prefill, and with `--repeat` the extended prefill again |
| `r1_prompt_ids.json` | – | The spike's 3,000 prompt ids (tekken v15, BOS first; text from the fork's Markdown docs), so later rows score the same tokens |

The spike's slices (positions 4,5, vocabulary 32,768), built on 2026-12-17 by range reads, hash to:

| Layout | SHA-256 of `consolidated.safetensors` |
|---|---|
| `served` | `8eb0a3f25dd23d5401adc63ef51e240968cf94e030e84b100e8ce504245be430` |
| `exact` | `18d8e576bcff906a3ae5ff349e35bbd9145fcd396ac773b81d69680bc6567956` |

`build_slices.py --source CHECKPOINT --positions 4,5` reproduces these bytes from the downloaded checkpoint.

Example (WSL):

```bash
tools/mistral5/reference/install_r1.sh /mnt/e/path/to/fork-clone
tools/mistral5/reference/run_r1.sh /mnt/e/slices/served /mnt/e/r1/R1-SB \
    --ids tools/mistral5/reference/r1_prompt_ids.json --kv-cache-dtype bfloat16
```
