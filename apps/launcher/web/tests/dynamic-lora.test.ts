// What the Dynamic LoRA page saves (lib/dynamic-lora.ts): an always-on adapter set elsewhere since the page was opened
// is not removed by it (IC-D257). Run by `npm test` (scripts/test.mjs).
import { makeTakesValue } from "@/lib/args";
import { dynamicLoraArgs } from "@/lib/dynamic-lora";

export function run(): string[] {
  const failures: string[] = [];
  const check = (args: string[], expected: string, what: string) => {
    if (args.join(" ") !== expected) failures.push(`${what}: ${args.join(" ")} instead of ${expected}`);
  };
  const takesValue = makeTakesValue(null);
  // Another tab has set --lora since this page was opened, which chose nothing for it.
  const now = ["--lora", "coder", "--lossless"];
  const choice = { adapter: " dyn ", gate: "gate.safetensors", always: undefined };
  check(
    dynamicLoraArgs(now, choice, ["--lossless"], takesValue),
    "--lora coder --dynamic-lora dyn --ablation-gate gate.safetensors",
    "an adapter set elsewhere stays",
  );
  check(
    dynamicLoraArgs(["--lora", "coder"], { ...choice, always: "" }, [], takesValue),
    "--dynamic-lora dyn --ablation-gate gate.safetensors",
    "None chosen here removes it",
  );
  check(
    dynamicLoraArgs([], { ...choice, always: "other" }, [], takesValue),
    "--dynamic-lora dyn --ablation-gate gate.safetensors --lora other",
    "one chosen here is written",
  );
  check(dynamicLoraArgs(["--lora", "coder", "--dynamic-lora", "d", "--ablation-gate", "g"], null, ["--lossless"], takesValue), "--lora coder", "removing");
  return failures;
}
