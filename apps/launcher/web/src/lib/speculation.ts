// The launch parameters that belong together with --spec. infernix-serve refuses a drafter's settings beside another
// drafter or none (validate_speculative_cli_options in src/product/speculative_options.h, then the family's own start),
// so a control that changes the drafter also drops or replaces what the new one does not take, and keeps the rest.
// tests/fixtures/launcher_spec_choices.json holds what each choice gives on each family's defaults:
// tests/speculation.test.ts checks it against this file, tests/test_option_matrix.cpp against the server's parser.

import type { DrafterArtifact, ModelArtifact } from "./api-types";
import { getFlagString, setFlag, type TakesValue } from "./args";

/** What the choices read of a model and of the library's drafter artifacts. */
export type SpecModel = Pick<ModelArtifact, "key" | "model_type" | "has_dflash2"> & Partial<Pick<ModelArtifact, "has_dspark">>;
export type SpecDrafter = Pick<DrafterArtifact, "path" | "kind" | "compatible_models" | "modified">;

export interface SpecContext {
  model: SpecModel;
  drafters: readonly SpecDrafter[];
  /** The model's default configuration (default_args). */
  defaultArgs: readonly string[];
  takesValue: TakesValue;
}

interface DrafterRules {
  /** The longest fixed --draft-tokens. */
  most: number;
  /** Takes --spec-min-p; "fixed": only beside a fixed --draft-tokens. */
  minP?: boolean | "fixed";
  /** Takes --draft-tree-nodes. */
  trees?: boolean;
}

interface FamilyRules {
  drafters: Record<string, DrafterRules>;
  /** N-gram copies run only beside a drafter. */
  copiesNeedDrafter?: boolean;
  /** Each round chooses between a copy and the drafter: copies and draft trees take no fixed --draft-tokens. */
  copiesNeedAuto?: boolean;
  /** Which DFlash2 drafter Auto drafts with, when it is not every drafter that verifies trees: none without one. */
  autoTrees?: (model: SpecModel) => boolean;
  /** --draft-tree-paths is refused where no tree option is left. */
  pathsNeedTrees?: boolean;
}

const QWEN35: FamilyRules = {
  drafters: {
    mtp: { most: 5, minP: true, trees: true },
    dflash: { most: 15, trees: true },
    dflash2: { most: 15, trees: true },
    dspine: { most: 15 },
  },
  copiesNeedDrafter: true,
};
const QWEN4: FamilyRules = {
  // Without a DFlash2 drafter Auto takes MTP, which verifies no trees.
  autoTrees: (model) => model.has_dflash2,
  drafters: {
    mtp: { most: 7, minP: "fixed" },
    dflash2: { most: 7, minP: true, trees: true },
    dspine: { most: 7, trees: true },
  },
};
const FAMILIES: Record<string, FamilyRules> = {
  qwen3_5_text: QWEN35,
  qwen3_5_moe_text: QWEN35,
  qwen4_exp_text: QWEN4,
  qwen4_moe_text: QWEN4,
  inkling2_loop_text: {
    drafters: { dspark: { most: 7 }, dflash2: { most: 7, trees: true } },
    // Auto takes the bundled DSpark drafter, which verifies chains, before a DFlash2 one.
    autoTrees: (model) => !model.has_dspark && model.has_dflash2,
    pathsNeedTrees: true,
  },
  mistral_large5: { drafters: { mtp: { most: 7, minP: true, trees: true } } },
  muse_glimmer_text: { drafters: { dflash2: { most: 15, trees: true } }, copiesNeedAuto: true },
};
/** A model this page does not know: the server says what it refuses. */
const UNKNOWN_DRAFTER: DrafterRules = { most: 15, minP: true, trees: true };

/** The --spec in force: without the option infernix-serve speculates as with auto. */
export function specOf(args: readonly string[], takesValue: TakesValue): string {
  return getFlagString(args, "--spec", takesValue) || "auto";
}

/** The newest drafter artifact of the library for this model: a DSpine or DSpine2 one (`spine`), or a DFlash2 companion. */
export function libraryDrafter(context: Pick<SpecContext, "model" | "drafters">, spine: boolean): string | null {
  const fits = context.drafters.filter(
    (drafter) => drafter.compatible_models.includes(context.model.key) && drafter.kind.startsWith("dspine") === spine,
  );
  return fits.reduce<SpecDrafter | null>((best, drafter) => (best === null || drafter.modified > best.modified ? drafter : best), null)?.path ?? null;
}

/** The --draft-model beside `spec`: the one named, while the new drafter reads it, else the one that drafter needs. */
function drafterArtifact(args: readonly string[], before: string, spec: string, context: SpecContext): string | null {
  const { drafters, defaultArgs, model, takesValue } = context;
  const spine = spec === "dspine";
  if (!spine && spec !== "dflash2" && spec !== "auto") return null;
  const named = getFlagString(args, "--draft-model", takesValue);
  const kind = drafters.find((drafter) => drafter.path === named)?.kind ?? (before === "dspine" ? "dspine" : "dflash2");
  const kept = named !== "" && kind.startsWith("dspine") === spine ? named : null;
  if (spine) return kept ?? libraryDrafter(context, true);
  if (spec === "auto" && before === "auto") return kept;
  // The default configuration names a companion where Auto should draft with it.
  const usual = getFlagString(defaultArgs, "--draft-model", takesValue) || null;
  const needed = usual ?? (model.has_dflash2 ? null : libraryDrafter(context, false));
  if (spec === "dflash2") return kept ?? needed;
  // Back on Auto, a companion --spec dflash2 needed goes again (Inkling 2's Auto prefers its bundled DSpark); any other
  // was the user's choice.
  return kept !== null && kept !== needed ? kept : usual;
}

/** `args` with the settings `spec` does not take dropped, or replaced where it needs one. */
function settle(args: readonly string[], spec: string, model: SpecModel, takesValue: TakesValue): string[] {
  let next = [...args];
  const drop = (...flags: string[]) => {
    for (const flag of flags) next = setFlag(next, flag, null, takesValue);
  };
  const family = FAMILIES[model.model_type];
  const length = getFlagString(next, "--draft-tokens", takesValue);
  if (spec === "off") {
    drop("--draft-tokens", "--spec-min-p", "--draft-tree-nodes", "--lm-head-draft");
    const copies = getFlagString(next, "--ngram-draft-tokens", takesValue);
    if (copies === "auto" || (copies !== "0" && family?.copiesNeedDrafter)) drop("--ngram-draft-tokens");
  } else if (spec === "auto") {
    // Auto chooses the length with the drafter, and takes no cut tuned for one.
    if (length !== "" && length !== "auto") next = setFlag(next, "--draft-tokens", "auto", takesValue);
    drop("--spec-min-p");
  } else {
    const drafter = family?.drafters[spec] ?? UNKNOWN_DRAFTER;
    const fixed = /^\d+$/.test(length) && Number(length) >= 1 && Number(length) <= drafter.most;
    // A named drafter has no default length: the server refuses it without one.
    if (!fixed) next = setFlag(next, "--draft-tokens", "auto", takesValue);
    if (!drafter.minP || (drafter.minP === "fixed" && !fixed)) drop("--spec-min-p");
    if (!drafter.trees) drop("--draft-tree-nodes");
    // The 27B's DSpine refuses the proposal head, and the 35B's DSpine2 decoded faster from the full head.
    if (spec === "dspine") drop("--lm-head-draft");
  }
  return prune(next, spec, model, takesValue, "length");
}

/** `args` without the settings that depend on one that is not there. `keep`: which of the two stays where they cannot
 * both (copies beside a fixed --draft-tokens on a family whose copies need auto): the one the user has just set. */
function prune(args: readonly string[], spec: string, model: SpecModel, takesValue: TakesValue, keep: "length" | "copies"): string[] {
  let next = [...args];
  const value = (flag: string) => getFlagString(next, flag, takesValue);
  const drop = (...flags: string[]) => {
    for (const flag of flags) next = setFlag(next, flag, null, takesValue);
  };
  const family = FAMILIES[model.model_type];
  const drafter = family?.drafters[spec] ?? UNKNOWN_DRAFTER;
  const fixed = () => /^[1-9]\d*$/.test(value("--draft-tokens"));
  if (family?.copiesNeedAuto && spec !== "off" && fixed() && value("--ngram-draft-tokens") !== "" && value("--ngram-draft-tokens") !== "0") {
    if (keep === "copies") next = setFlag(next, "--draft-tokens", "auto", takesValue);
    else drop("--ngram-draft-tokens");
  }
  if (spec !== "off" && spec !== "auto" && drafter.minP === "fixed" && !fixed()) drop("--spec-min-p");
  // A tree table: sizes, each 0 or at least the fixed length + 2.
  const table = () => value("--draft-tree-nodes").split(",").map(Number).filter((size) => size > 0);
  const tooSmall = fixed() && table().some((size) => size < Number(value("--draft-tokens")) + 2);
  const autoChains = spec === "auto" && family?.autoTrees !== undefined && value("--draft-model") === "" && !family.autoTrees(model);
  if (tooSmall || (table().length > 0 && (autoChains || (family?.copiesNeedAuto && fixed())))) drop("--draft-tree-nodes");
  // The copies' own settings, where the choice leaves no copies (without the option only Auto copies).
  const copies = value("--ngram-draft-tokens");
  if (copies === "0" || (copies === "" && spec !== "auto")) {
    drop("--ngram-min-match", "--ngram-tree-nodes", "--ngram-archive-mib", "--ngram-session-mib", "--ngram-native-sessions");
  }
  // N-gram trees need the option itself, under Auto too.
  if (copies === "") drop("--ngram-tree-nodes");
  if (family?.pathsNeedTrees && value("--draft-tree-nodes") === "" && value("--ngram-tree-nodes") === "") drop("--draft-tree-paths");
  return next;
}

/** `after` (`before` with one control changed) with what depends on --draft-tokens or --ngram-draft-tokens settled when
 * one of them is what changed; what the user has just set stays. */
export function settleChange(
  before: readonly string[],
  after: readonly string[],
  { model, takesValue }: Pick<SpecContext, "model" | "takesValue">,
): string[] {
  const changed = (flag: string) => getFlagString(before, flag, takesValue) !== getFlagString(after, flag, takesValue);
  const length = changed("--draft-tokens");
  const copies = changed("--ngram-draft-tokens");
  if (!length && !copies) return [...after];
  return prune(after, specOf(after, takesValue), model, takesValue, copies && !length ? "copies" : "length");
}

/** Chooses a drafter (`spec`: off, auto or a drafter's name). `offIsExplicit`: the server lists `off`, so it is
 * written; an older one decodes plainly without the option. */
export function chooseSpec(args: readonly string[], spec: string, context: SpecContext, offIsExplicit = true): string[] {
  const { model, takesValue } = context;
  const artifact = drafterArtifact(args, specOf(args, takesValue), spec, context);
  const chosen = setFlag(args, "--spec", spec === "off" && !offIsExplicit ? null : spec, takesValue);
  return settle(setFlag(chosen, "--draft-model", artifact, takesValue), spec, model, takesValue);
}

/** Whether choosing `spec` needs a drafter artifact that is neither named nor in the library: the server refuses it. */
export function lacksDrafter(args: readonly string[], spec: string, context: SpecContext): boolean {
  if (spec !== "dspine" && (spec !== "dflash2" || context.model.has_dflash2)) return false;
  return drafterArtifact(args, specOf(args, context.takesValue), spec, context) === null;
}

/** Names a drafter artifact (`path` null: none) and the --spec that reads it. `spine`: the named one is a DSpine or DSpine2
 * drafter, which only --spec dspine reads. A DFlash2 companion is read by Auto and by --spec dflash2; without one,
 * --spec dflash2 needs a drafter inside the artifact. */
export function setDrafter(
  args: readonly string[],
  path: string | null,
  spine: boolean,
  { model, takesValue }: Pick<SpecContext, "model" | "takesValue">,
): string[] {
  const before = specOf(args, takesValue);
  const named = setFlag(args, "--draft-model", path, takesValue);
  const reads = path === null ? before !== "dspine" && (before !== "dflash2" || model.has_dflash2) : before === "auto" || before === "dflash2";
  const spec = path !== null && spine ? "dspine" : reads ? before : "auto";
  const chosen = spec === before && spec !== "dspine" ? named : setFlag(named, "--spec", spec, takesValue);
  return settle(chosen, spec, model, takesValue);
}

/** What a control for "auto" or a number may hold beside the other parameters. */
export interface AutoRule {
  /** Whether a number may be set now, and whether auto may. */
  numbers: boolean;
  auto: boolean;
  /** What an emptied box leaves: "auto" where the option may not be left out. */
  cleared: "auto" | null;
  /** Why something is unavailable, shown under the control. */
  note: string | null;
}

/** The value a text typed into such a control's box sets (null: none), or undefined when the box may not hold it. */
export function typedValue(rule: AutoRule | undefined, text: string, isAuto: boolean): string | null | undefined {
  if (text.length === 0) return isAuto ? "auto" : (rule?.cleared ?? null);
  if (rule && !(text === "auto" ? rule.auto : rule.numbers)) return undefined;
  return text;
}

/** --draft-tokens beside the --spec in force. */
export function draftTokensRule(args: readonly string[], takesValue: TakesValue): AutoRule {
  const spec = specOf(args, takesValue);
  if (spec === "off") return { numbers: false, auto: false, cleared: null, note: "Nothing drafts while Speculative decoding is off." };
  if (spec === "auto") {
    return { numbers: false, auto: true, cleared: null, note: "Auto also chooses the draft length: name a drafter above to set one." };
  }
  return { numbers: true, auto: true, cleared: "auto", note: null };
}
