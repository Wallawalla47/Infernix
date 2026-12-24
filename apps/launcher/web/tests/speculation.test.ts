// The Speculative decoding, Draft tokens and drafter controls (lib/speculation.ts): what each choice makes of a model's
// default configuration is what tests/fixtures/launcher_spec_choices.json says, whose argument lists
// tests/test_option_matrix.cpp gives to infernix-serve's own parser; and a change of drafter drops only what the new one
// does not take. Run by `npm test` (scripts/test.mjs).
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { getFlagString, hasFlag, makeTakesValue, setFlag } from "@/lib/args";
import { chooseSpec, draftTokensRule, lacksDrafter, setDrafter, typedValue, type SpecContext, type SpecDrafter } from "@/lib/speculation";

interface Step {
  spec?: string;
  draft_tokens?: string;
  drafter?: string | null;
}
interface Entry {
  name: string;
  model: { model_type: string; has_dflash2: boolean };
  drafters: { path: string; kind: string; modified: number }[];
  defaults: string[];
  choices: { steps: Step[]; args: string[] }[];
}

const KEY = "model";

export function run(): string[] {
  const failures: string[] = [];
  const check = (ok: boolean, what: string) => {
    if (!ok) failures.push(what);
  };
  const takesValue = makeTakesValue(null);
  const drafter = (path: string, kind: string, modified = 1): SpecDrafter => ({ path, kind, compatible_models: [KEY], modified });
  const contextOf = (modelType: string, hasDflash2: boolean, drafters: SpecDrafter[], defaultArgs: string[] = []): SpecContext => ({
    model: { key: KEY, model_type: modelType, has_dflash2: hasDflash2 },
    drafters,
    defaultArgs,
    takesValue,
  });

  const file = fileURLToPath(new URL("../../../../tests/fixtures/launcher_spec_choices.json", import.meta.url));
  const { models } = JSON.parse(readFileSync(file, "utf8")) as { models: Entry[] };
  check(models.length >= 8, "the fixture holds the model families");
  const apply = (args: string[], step: Step, context: SpecContext): string[] => {
    if (step.spec !== undefined) return chooseSpec(args, step.spec, context);
    if (step.drafter !== undefined) {
      const kind = context.drafters.find((one) => one.path === step.drafter)?.kind ?? "";
      return setDrafter(args, step.drafter, kind.startsWith("dspine"), context);
    }
    // As ControlField commits the box: a text the rule refuses changes nothing.
    const value = typedValue(draftTokensRule(args, takesValue), step.draft_tokens ?? "", getFlagString(args, "--draft-tokens", takesValue) === "auto");
    return value === undefined ? args : setFlag(args, "--draft-tokens", value, takesValue);
  };
  for (const entry of models) {
    const drafters = entry.drafters.map((one) => drafter(one.path, one.kind, one.modified));
    const context = contextOf(entry.model.model_type, entry.model.has_dflash2, drafters, entry.defaults);
    for (const choice of entry.choices) {
      const got = choice.steps.reduce((args, step) => apply(args, step, context), entry.defaults);
      check(
        JSON.stringify(got) === JSON.stringify(choice.args),
        `${entry.name}, ${JSON.stringify(choice.steps)}: ${got.join(" ")} instead of ${choice.args.join(" ")}`,
      );
    }
  }

  // What was tuned for one drafter goes only where the next does not take it.
  const qwen35 = contextOf("qwen3_5_text", true, []);
  const tuned = ["--spec", "mtp", "--draft-tokens", "4", "--spec-min-p", "0.3", "--draft-tree-nodes", "8,8,0", "--lm-head-draft"];
  const block = chooseSpec(tuned, "dflash2", qwen35);
  check(
    getFlagString(block, "--draft-tokens", takesValue) === "4" && getFlagString(block, "--draft-tree-nodes", takesValue) === "8,8,0" &&
      hasFlag(block, "--lm-head-draft", takesValue) && !hasFlag(block, "--spec-min-p", takesValue),
    `the 27B's DFlash2 keeps a length, trees and a head it takes, not MTP's cut: ${block.join(" ")}`,
  );
  const flash = contextOf("qwen4_exp_text", false, [drafter("d.infernix", "dflash2")]);
  const cut = chooseSpec(["--spec", "mtp", "--draft-tokens", "3", "--spec-min-p", "0.3"], "dflash2", flash);
  check(getFlagString(cut, "--spec-min-p", takesValue) === "0.3", "Flash-Next's DFlash2 takes a cut");
  const automatic = chooseSpec(["--spec", "dflash2", "--draft-model", "d.infernix", "--draft-tokens", "auto", "--spec-min-p", "0.3", "--draft-tree-nodes", "9"], "mtp", flash);
  check(automatic.join(" ") === "--spec mtp --draft-tokens auto", `its MTP takes no cut beside auto, no tree and no companion: ${automatic.join(" ")}`);

  // N-gram copies without a drafter: the Qwen3.5 family has none, the others keep a window that was named.
  const copies = ["--spec", "auto", "--ngram-draft-tokens", "7", "--ngram-min-match", "24"];
  check(chooseSpec(copies, "off", qwen35).join(" ") === "--spec off", "the 27B copies only beside a drafter");
  check(
    chooseSpec(copies, "off", contextOf("mistral_large5", false, [])).join(" ") === "--spec off --ngram-draft-tokens 7 --ngram-min-match 24",
    "Nano copies alone",
  );
  // Auto copies by itself; a named drafter does not, and Nano, Muse and Inkling 2 refuse the copies' settings then.
  check(
    chooseSpec(["--spec", "auto", "--ngram-min-match", "24"], "mtp", contextOf("mistral_large5", false, [])).join(" ") === "--spec mtp --draft-tokens auto",
    "a minimum match goes with Auto's copies",
  );
  check(chooseSpec(["--ngram-draft-tokens", "0"], "off", qwen35).join(" ") === "--ngram-draft-tokens 0 --spec off", "copies turned off stay off");

  // Another kind of drafter artifact takes another --spec.
  const text = (args: string[]) => args.join(" ");
  const spine = setDrafter(["--lm-head-draft", "--draft-model", "d.infernix"], "s.infernix", true, flash);
  check(text(spine) === "--draft-model s.infernix --spec dspine --draft-tokens auto", `a DSpine2 drafter runs under --spec dspine: ${text(spine)}`);
  const ended = setDrafter(spine, "d.infernix", false, flash);
  check(text(ended) === "--draft-model d.infernix --spec auto --draft-tokens auto", `a DFlash2 companion ends --spec dspine: ${text(ended)}`);
  check(text(setDrafter(ended, "s.infernix", true, flash)) === text(spine), "and back");
  check(text(setDrafter(spine, null, false, flash)) === "--spec auto --draft-tokens auto", "clearing it returns to Auto");
  check(text(setDrafter(["--spec", "mtp"], null, false, flash)) === "--spec mtp", "another --spec stays");
  check(text(setDrafter(["--spec", "off"], "d.infernix", false, flash)) === "--spec auto --draft-model d.infernix", "naming a companion drafts with it");

  // Drafter artifacts.
  const inkling = contextOf("inkling2_loop_text", false, []);
  check(lacksDrafter([], "dflash2", inkling) && !lacksDrafter([], "dspark", inkling), "DFlash2 is not offered without its companion");
  check(!lacksDrafter(["--draft-model", "elsewhere.infernix"], "dflash2", inkling), "...unless one is named");
  check(!lacksDrafter([], "dflash2", qwen35) && lacksDrafter([], "dspine", qwen35), "a bundled DFlash2 needs none, DSpine always does");
  const mine = chooseSpec(["--spec", "dflash2", "--draft-tokens", "auto", "--draft-model", "mine.infernix"], "auto", flash);
  check(getFlagString(mine, "--draft-model", takesValue) === "mine.infernix", "a companion the user named stays under Auto");
  check(chooseSpec(["--spec", "auto"], "off", qwen35, false).join(" ") === "", "a server without `off` decodes plainly without the option");

  // Draft tokens beside the drafter.
  const rule = (args: string[]) => draftTokensRule(args, takesValue);
  check(!rule(["--spec", "off"]).numbers && !rule(["--spec", "off"]).auto, "nothing to set while nothing drafts");
  for (const args of [[], ["--spec", "auto"]]) {
    check(typedValue(rule(args), "4", false) === undefined && typedValue(rule(args), "auto", false) === "auto", "Auto takes no number");
    check(typedValue(rule(args), "", false) === null, "...and a number saved earlier can be cleared");
  }
  check(typedValue(rule(["--spec", "mtp"]), "", false) === "auto" && typedValue(rule(["--spec", "mtp"]), "3", true) === "3", "a named drafter keeps a length");
  check(typedValue(undefined, "", false) === null && typedValue(undefined, "512", true) === "512", "a control without a rule takes both");
  return failures;
}
