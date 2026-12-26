import type { ModelFamily } from "./api-types";
import { setFlag, type TakesValue } from "./args";

/** The parameters the Dynamic LoRA page saves over `args`, those of the configuration as it is now. `choice` null removes
 * dynamic LoRA; else `conflicts` are turned off, and the always-on adapter is written only when it was chosen on this
 * page (undefined: what the configuration has, set elsewhere since the page was opened too, stays). */
export function dynamicLoraArgs(
  args: readonly string[],
  choice: { adapter: string; gate: string; always: string | undefined } | null,
  conflicts: readonly string[],
  takesValue: TakesValue,
): string[] {
  let next = [...args];
  if (choice !== null) for (const flag of conflicts) next = setFlag(next, flag, null, takesValue);
  next = setFlag(next, "--dynamic-lora", choice?.adapter.trim() ?? null, takesValue);
  next = setFlag(next, "--ablation-gate", choice?.gate.trim() ?? null, takesValue);
  if (choice !== null && choice.always !== undefined) next = setFlag(next, "--lora", choice.always || null, takesValue);
  return next;
}

export interface Choice {
  repo: string;
  size: string;
  rank: number;
}

interface Setup {
  choices: Choice[];
}

// First choice is the suggested starting point. Never substitute a different base model.
export const presets: Partial<Record<ModelFamily, Setup>> = {
  "qwen3.8-27b": {
    choices: [
      { repo: "PhalaCloud/Qwen3.8-27B-Uncensored-LoRA", size: "12.4 MiB", rank: 3 },
      { repo: "loraforge/huihui-qwen3.8-27b-abliterated-r1", size: "4.5 MiB", rank: 1 },
      { repo: "nchapman/Qwen3.8-27B-Heretic-LoRA", size: "12.9 MiB", rank: 4 },
    ],
  },
  "qwen4-35b-a3b": {
    choices: [
      { repo: "caglios/Qwen4-35B-A3B-heretic-v2-trial25-lora", size: "66.4 MiB", rank: 50 },
      { repo: "JoseCarlosGarcia95/Qwen4-35B-A3B-Abliterated-LoRA", size: "0.95 MiB", rank: 2 },
    ],
  },
  "inkling2-mini": {
    choices: [{ repo: "OpenUncensored/Inkling-2-Mini-Uncensored-LoRA", size: "0.83 MiB", rank: 2 }],
  },
  "mistral5-nano": {
    choices: [
      { repo: "abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw-Abliteration-LoRA", size: "2.22 MiB", rank: 3 },
      { repo: "abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw-Abliteration-LoRA", size: "2.22 MiB", rank: 3 },
    ],
  },
  "qwen3.8-flash-next": {
    choices: [{ repo: "loraforge/qwen3.8-flash-next-orcarouter-r1", size: "303 MiB", rank: 1 }],
  },
  "muse-glimmer-30b": {
    choices: [
      { repo: "meepen/Muse-Glimmer-1.5-30B-heretic-v2-lora", size: "59.3 MiB", rank: 8 },
      { repo: "MuXodious/Muse-Glimmer-1.5-30B-SCA-LoRA", size: "7.4 MiB", rank: 1 },
    ],
  },
};

// Artifacts whose lowest-rank adapter comes first. On Qwen4 NVFP4 Dense8 the rank-2 one
// matched the cut's short refusal count and had lower mean first-token KL on gate-selected
// benign prompts. On Muse Glimmer 1.5 INT8 the rank-1 one had the lowest KL of four over
// harmless answers and refused 1 of 174 harmful requests.
const lowRankFirst = new Set(["72a2ef967fdd4b38949b9355a78418b9", "2c2daa78321f4e289a772f83ad36c6c9"]);
export function choicesFor(family: ModelFamily, key: string): Choice[] {
  const choices = presets[family]?.choices ?? [];
  if (!lowRankFirst.has(key.toLowerCase())) return choices;
  return [...choices].sort((a, b) => a.rank - b.rank);
}

// Public detectors by artifact ID. Never infer calibration from a family or file name.
const detectors: Record<string, { repo: string; file?: string; shared?: boolean }> = {
  "3bc171a3d3104f9e952bb2280b78af57": { repo: "Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix" },
  "70504d8a9d224fba959c979999d2ba81": { repo: "Qwen3.8-27B-NVIDIA-NVFP4-NInferV3" },
  "86e6d1fd9f9048df810e766809552032": { repo: "Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix" },
  "8fcdca815634481d9e1af0bf392713db": { repo: "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix" },
  "fd83b9068589467cb776f0354139f63e": { repo: "Qwen3.8-Flash-Next-FP8-Infernix" },
  "fe318db879d448d796b66b33047e63e6": { repo: "Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix" },
  "b26eb376b19248f681f7e7c8fef7d26a": { repo: "Qwen3.8-27B-NVIDIA-NVFP4-QAD-NInferV3", shared: true },
  "d5b4e33ba7a44228bd28f7b3b491e11d": { repo: "Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix" },
  "d199c9cb76684d3ca20ac1f58cd0ccee": { repo: "Muse-Glimmer-1.5-30B-NVFP4-Infernix" },
  "2c2daa78321f4e289a772f83ad36c6c9": { repo: "Muse-Glimmer-1.5-30B-INT8-Infernix" },
  "b2fd56c1660d4e8d80f8a7f241e2023f": { repo: "Mistral-5-Nano-95B-A7B-Infernix" },
  "ead6145e508d4a69aff3aa968e4f964c": { repo: "Swift-Qwen4-35B-A3B-FP8-Infernix", file: "ablation/refusal-cut-v1-qwen4-35b-a3b/refusal-cut-v1-qwen4-35b-a3b.safetensors", shared: true },
  "c70f7dee5052435eb0425e06e1bdcc6c": { repo: "Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix", file: "ablation/refusal-cut-v2-q38-flash-next-qad/refusal-cut-v2-q38-flash-next-qad.safetensors", shared: true },
  "ccb368e6ffa24cf39c83f55af0aec88a": { repo: "Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix", file: "ablation/refusal-cut-v2-q38-flash-next-qad/refusal-cut-v2-q38-flash-next-qad.safetensors", shared: true },
  "044ad3ee0d384c0bb24db0b490d852cb": { repo: "Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix", file: "ablation/refusal-cut-v2-q38-flash-next-qad/refusal-cut-v2-q38-flash-next-qad.safetensors" },
  "f3f94d1e57234ef2a27edc47dca7c59c": { repo: "Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact", file: "ablation/refusal-cut-v1-q38-27b-qad/refusal-cut-v1-q38-27b-qad.safetensors" },
  "9031a532d9ff45bcab717dce99abcea8": { repo: "Inkling-2-Mini-Infernix", file: "ablation/refusal-cut-v1-inkling2-mini/refusal-cut-v1-inkling2-mini.safetensors" },
  "72a2ef967fdd4b38949b9355a78418b9": { repo: "Qwen4-35B-A3B-NVFP4-Dense8-Infernix", file: "ablation/refusal-cut-v1-qwen4-35b-a3b/refusal-cut-v1-qwen4-35b-a3b.safetensors", shared: true },
  "a02b496189da4e44b921954583789f6b": { repo: "Qwen4-35B-A3B-NVFP4-Infernix", file: "ablation/refusal-cut-v1-qwen4-35b-a3b/refusal-cut-v1-qwen4-35b-a3b.safetensors", shared: true },
  "5acdac87027a475f833e65df64723959": { repo: "Qwen4-35B-A3B-FP8-Infernix", file: "ablation/refusal-cut-v1-qwen4-35b-a3b/refusal-cut-v1-qwen4-35b-a3b.safetensors", shared: true },
};

export function detectorFor(key: string) {
  const entry = detectors[key.toLowerCase()];
  if (!entry) return null;
  const file = entry.file ?? "ablation/gate-v1/gate.safetensors";
  return { url: `https://huggingface.co/wallawalla47/${entry.repo}/resolve/main/${file}`, shared: !!entry.shared };
}
