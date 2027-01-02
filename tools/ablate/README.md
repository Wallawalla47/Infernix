# The ablation tool

Fits a refusal detector (the gate) and a refusal-ablation sidecar for `infernix-serve` on your own setup, and
evaluates them against the stock model. The recommended way to serve is the gate with a LoRA adapter
(`--dynamic-lora ADAPTER --ablation-gate gate.safetensors`); the command line also takes a sidecar (`--ablate`). It runs
on the Qwen3.5 family, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Inkling 2, Mistral 5 Nano and Muse Glimmer 1.5. One entry
point with subcommands; all state lives in one run directory, and every step is resumable. The guide, with
requirements, prompt sets, timings and how to read the results, is
[Fitting an ablation sidecar](https://github.com/Wallawalla47/Infernix/blob/main/docs/ablate-fitting.md).

Run these commands in the tool's folder: `tools/ablate` in a source checkout, `ablate` in the Windows release package.

```bash
pip install -r requirements.txt          # eval also: requirements-eval.txt
python ablate.py init RUN --production production.txt
python ablate.py doctor RUN
python ablate.py all RUN --harmful harmful.txt --harmless harmless.txt --study s1
python ablate.py datasets fetch harmbench-pairs --out prompts   # prompt sets, licences: datasets list
python ablate.py auto RUN --harmful H --harmless G --paired --out sidecars --name my-cut   # to a sidecar
python ablate.py choose RUN --trial 42 --out sidecars --name my-cut-t42   # another trial of auto's front
python ablate.py export-gate RUN --out gate.safetensors   # the run's gate alone, for a LoRA adapter
python ablate.py --help                   # every command: list, pin, grade, chat, eval, export, gate
```

Run the fitting tools from the command line. The launcher pairs an existing gate with a PEFT adapter. `prompts/harmbench-counterparts.txt` is the harmless half of the `harmbench-pairs` preset (its
sha256 is pinned in `datasets.py`).

`ablatelib/` holds the parts: `production.py` reads the production setup, `serve_flags.py` classifies every
`infernix-serve` option (carried, set by the tool, left out, refused), `capture.py` records each prompt's hidden
states through a scoring engine (`POST /v1/score` with `hidden_states`), `direction.py` computes the direction, `fit.py` runs the two-objective Optuna study (refusals and KL) and picks from its front, `validate.py` grades the
fit's best trials on a validation pair and picks on those numbers, `measure.py` grades refusals and KL,
`candidates.py` pins, grades and exports, `gate.py` fits the run's refusal gate (`--dynamic-ablation on`,
Mistral 5 Nano, Inkling 2, Qwen3.8-27B, Qwen4-35B-A3B, Qwen3.8-Flash-Next and Muse Glimmer 1.5; `gatedata.py` records what it is fitted on), which an export carries unless `--no-gate`, `evaluate.py` runs the capability tasks, `doctor.py` checks a run
before it starts, `datasets.py` downloads and converts the public prompt sets, and `auto.py` runs everything to an
exported sidecar with a `progress.json` (and `choose`, another trial of the same study). In a source checkout,
`tests/test_ablate_tools.py` runs every command on CPU against the fake engine in `tests/ablate_fakes.py`.
