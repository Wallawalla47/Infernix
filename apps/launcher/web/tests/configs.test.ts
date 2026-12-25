// The Configure page's copies of a configuration (lib/configs.ts): the newest one is shown (IC-D249), and the Launch
// parameters box is an edit only once something was typed into it (IC-D256). Run by `npm test` (scripts/test.mjs).
import type { ModelConfig } from "@/lib/api-types";
import { makeTakesValue } from "@/lib/args";
import { freshestConfig, parameterBox } from "@/lib/configs";

export function run(): string[] {
  const failures: string[] = [];
  const check = (ok: boolean, what: string) => {
    if (!ok) failures.push(what);
  };
  const takesValue = makeTakesValue(null);

  const copy = (args: string[], updated_at: number | null) => ({ args, updated_at }) as ModelConfig;
  const read = copy(["--spec", "auto"], null);
  const arrived = copy(["--spec", "auto", "--draft-model", "d.infernix"], null);
  check(freshestConfig(read, arrived) === arrived, "a default never saved takes the library's copy, which follows what arrives");
  check(freshestConfig(copy([], 5), copy(["x"], 4))?.updated_at === 5, "the later save wins");
  check(freshestConfig(undefined, arrived) === arrived && freshestConfig(read, undefined) === read, "one copy is that copy");

  // Focused but not typed into: the box shows the draft's parameters, those saved elsewhere since too, and writes none.
  const before = parameterBox(null, ["--spec", "auto"], takesValue);
  const after = parameterBox(null, ["--spec", "off"], takesValue);
  check(before.text === "--spec auto" && after.text === "--spec off", `an untouched box follows the parameters: ${after.text}`);
  check(after.parsed === null, "and is no edit");
  const typed = parameterBox("--spec off\n--vision", ["--spec", "auto"], takesValue);
  check(typed.text === "--spec off\n--vision" && typed.parsed?.args.join(" ") === "--spec off --vision", "typed text is shown and read");
  check(parameterBox("--alias 'x", [], takesValue).parsed?.error !== null, "with its error");
  return failures;
}
