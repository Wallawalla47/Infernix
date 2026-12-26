// Launch parameters are kept as the argv array the launcher passes to infernix-serve. The form
// controls read and write single flags in that array; the text view tokenizes and quotes it.

/** Whether a flag takes a value: true/false when known, undefined when unknown. */
export type TakesValue = (flag: string) => boolean | undefined;

export interface ArgEntry {
  /** null for a stray token that follows no flag. */
  flag: string | null;
  /** null for a switch. */
  value: string | null;
}

export type TokenizeResult = { args: string[]; error: null } | { args: null; error: string };

/** Splits text into arguments. Double or single quotes group; inside double quotes `\"` is a
 * literal quote. Backslashes are otherwise literal, so Windows paths need no escaping. A quote left
 * open at the end of the text is an error (the rest of the text would silently become part of one
 * argument). */
export function tokenize(text: string): TokenizeResult {
  const out: string[] = [];
  let current = "";
  let inToken = false;
  let quote: '"' | "'" | null = null;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quote !== null) {
      if (ch === quote) {
        quote = null;
      } else if (ch === "\\" && quote === '"' && text[i + 1] === '"') {
        current += '"';
        i += 1;
      } else {
        current += ch;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      inToken = true;
      continue;
    }
    if (/\s/.test(ch)) {
      if (inToken) {
        out.push(current);
        current = "";
        inToken = false;
      }
      continue;
    }
    current += ch;
    inToken = true;
  }
  if (quote !== null) {
    return { args: null, error: `Unterminated ${quote === '"' ? "double" : "single"} quote: close it or remove it.` };
  }
  if (inToken) out.push(current);
  return { args: out, error: null };
}

/** The inverse of `tokenize` for one argument. A trailing backslash would escape the closing double
 * quote, so such an argument is written in single quotes (a quote inside it is spliced in as `"'"`). */
export function quoteArg(arg: string): string {
  if (arg.length === 0) return '""';
  if (!/[\s"']/.test(arg)) return arg;
  if (arg.endsWith("\\")) return arg.split("'").map((part) => `'${part}'`).join(`"'"`);
  return `"${arg.replace(/"/g, '\\"')}"`;
}

export function parseEntries(args: readonly string[], takesValue: TakesValue): ArgEntry[] {
  const out: ArgEntry[] = [];
  for (let i = 0; i < args.length; i += 1) {
    const token = args[i];
    if (token.startsWith("--")) {
      const eq = token.indexOf("=");
      if (eq > 2) {
        out.push({ flag: token.slice(0, eq), value: token.slice(eq + 1) });
        continue;
      }
      const known = takesValue(token);
      const next = args[i + 1];
      // A flag known to take a value consumes the next argument whatever it looks like (serve reads
      // `--chat-template --vision` as a template file named "--vision"); an unknown flag only a plain word.
      if (known === true ? next !== undefined : known !== false && next !== undefined && !next.startsWith("--")) {
        out.push({ flag: token, value: next });
        i += 1;
        continue;
      }
      out.push({ flag: token, value: null });
      continue;
    }
    out.push({ flag: null, value: token });
  }
  return out;
}

export function entriesToArgs(entries: readonly ArgEntry[]): string[] {
  const out: string[] = [];
  for (const entry of entries) {
    if (entry.flag !== null) out.push(entry.flag);
    if (entry.value !== null) out.push(entry.value);
  }
  return out;
}

/** One option per line, values quoted where needed. */
export function argsToText(args: readonly string[], takesValue: TakesValue): string {
  return parseEntries(args, takesValue)
    .map((entry) => {
      if (entry.flag === null) return quoteArg(entry.value ?? "");
      if (entry.value === null) return entry.flag;
      return `${entry.flag} ${quoteArg(entry.value)}`;
    })
    .join("\n");
}

/** A command line on one line (for copying). */
export function argsToCommandLine(args: readonly string[]): string {
  return args.map(quoteArg).join(" ");
}

/** The flag's last value; `true` for a switch; undefined when absent. */
export function getFlag(args: readonly string[], flag: string, takesValue: TakesValue): string | true | undefined {
  let found: string | true | undefined;
  for (const entry of parseEntries(args, takesValue)) {
    if (entry.flag === flag) found = entry.value ?? true;
  }
  return found;
}

/** The two conditional inputs form one setting. A partial edit must not launch a sizing run. */
export function dynamicLoraPair(args: readonly string[], takesValue: TakesValue) {
  const adapter = getFlagString(args, "--dynamic-lora", takesValue);
  const gate = getFlagString(args, "--ablation-gate", takesValue);
  const missing = adapter && !gate ? "Choose a gate for the dynamic LoRA adapter." : gate && !adapter ? "Choose a dynamic LoRA adapter for the gate." : null;
  return { adapter, gate, missing };
}

/** Auto-fill only an unambiguous detector fitted to this artifact. Preserve explicit paths. */
export function setConditionalAdapter(
  args: readonly string[], adapter: string | null, takesValue: TakesValue, model: string,
  detectors: readonly { path: string; gated: boolean; fitted_models: readonly string[] }[],
): string[] {
  const next = setFlag(args, "--dynamic-lora", adapter, takesValue);
  if (!adapter || hasFlag(next, "--ablation-gate", takesValue) || hasFlag(next, "--chat-template", takesValue)) return next;
  const matches = detectors.filter((entry) => entry.gated && entry.fitted_models.includes(model));
  return matches.length === 1 ? setFlag(next, "--ablation-gate", matches[0].path, takesValue) : next;
}

export function getFlagString(args: readonly string[], flag: string, takesValue: TakesValue): string {
  const value = getFlag(args, flag, takesValue);
  return typeof value === "string" ? value : "";
}

export function hasFlag(args: readonly string[], flag: string, takesValue: TakesValue): boolean {
  return getFlag(args, flag, takesValue) !== undefined;
}

/** Sets (or with false/""/null/undefined removes) a flag, keeping its position when present. */
export function setFlag(
  args: readonly string[],
  flag: string,
  value: string | boolean | null | undefined,
  takesValue: TakesValue,
): string[] {
  const entries = parseEntries(args, takesValue);
  const first = entries.findIndex((entry) => entry.flag === flag);
  const rest = entries.filter((entry) => entry.flag !== flag);
  if (value === undefined || value === null || value === false || value === "") {
    return entriesToArgs(rest);
  }
  const entry: ArgEntry = { flag, value: value === true ? null : value };
  if (first >= 0) {
    rest.splice(Math.min(first, rest.length), 0, entry);
  } else {
    rest.push(entry);
  }
  return entriesToArgs(rest);
}

/** setFlag for an option the server refuses beside `excludes`: setting it removes them. */
export function setExcluding(
  args: readonly string[],
  flag: string,
  value: string | boolean | null,
  excludes: readonly string[],
  takesValue: TakesValue,
): string[] {
  const next = setFlag(args, flag, value, takesValue);
  if (value === null || value === false || value === "") return next;
  return excludes.reduce<string[]>((current, other) => setFlag(current, other, null, takesValue), next);
}

/** What the server would refuse in a number's `value` (null: nothing), by the limits its option has. */
export function rangeProblem(value: string, min: number | undefined, max: number | undefined): string | null {
  if (value === "" || value === "auto") return null;
  const number = Number(value);
  if (Number.isNaN(number)) return "The server takes a number here.";
  if ((min === undefined || number >= min) && (max === undefined || number <= max)) return null;
  const text = (limit: number) => limit.toLocaleString("en-US");
  if (max === undefined) return `The server takes ${text(min ?? 0)} or more.`;
  return min === undefined ? `The server takes at most ${text(max)}.` : `The server takes ${text(min)} to ${text(max)}.`;
}

/** The parameters with each change made (a LoadSuggestion's). */
export function applyChanges(
  args: readonly string[],
  changes: readonly { flag: string; value: string }[],
  takesValue: TakesValue,
): string[] {
  return changes.reduce<string[]>((current, { flag, value }) => setFlag(current, flag, value, takesValue), [...args]);
}

/** Every value of a repeatable flag (`--no-fast-path A --no-fast-path B`), in order. */
export function getFlagValues(args: readonly string[], flag: string, takesValue: TakesValue): string[] {
  const values: string[] = [];
  for (const entry of parseEntries(args, takesValue)) {
    if (entry.flag === flag && entry.value !== null) values.push(entry.value);
  }
  return values;
}

/** Writes a repeatable flag once per value, at the place of its first occurrence (else at the
 * end); no values removes it. */
export function setFlagValues(
  args: readonly string[],
  flag: string,
  values: readonly string[],
  takesValue: TakesValue,
): string[] {
  const entries = parseEntries(args, takesValue);
  const first = entries.findIndex((entry) => entry.flag === flag);
  const rest = entries.filter((entry) => entry.flag !== flag);
  const added: ArgEntry[] = values.map((value) => ({ flag, value }));
  rest.splice(first >= 0 ? Math.min(first, rest.length) : rest.length, 0, ...added);
  return entriesToArgs(rest);
}

export function sameArgs(a: readonly string[], b: readonly string[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

/** Built-in knowledge of the flags the form edits, used until serve/options arrives and for
 * flags an older infernix-serve does not list. */
export const KNOWN_SWITCHES: ReadonlySet<string> = new Set([
  "--any-model-name",
  "--vram-past-budget",
  "--gpu-step-trace",
  "--expert-csf",
  "--reproducible",
  "--lossless",
  "--expert-a4-activations",
  "--a16-activations",
  "--a8-activations",
  "--q8-weights",
  "--embedding-host",
  "--lm-head-draft",
  "--no-lm-head-draft",
  "--no-head-screens",
  "--no-thinking-answer-room",
  "--vision",
  "--no-cuda-graph",
  "--no-prefix-reuse",
  "--no-queue-holds",
  "--no-thinking",
  "--preserve-thinking",
  "--restore-reasoning",
  "--cors",
  "--usage-chunk-choice",
  "--claude-code-usage-compat",
  "--causal-scoring",
  "--greedy",
  "--ngram-native-sessions",
  "--loop-prompt-split",
  "--use-original-int8-prefill-kernel",
  "--use-original-nvfp4-prefill-kernel",
]);

export function makeTakesValue(optionArgs: ReadonlyMap<string, string | null> | null): TakesValue {
  return (flag: string) => {
    if (optionArgs !== null && optionArgs.has(flag)) return optionArgs.get(flag) !== null;
    if (KNOWN_SWITCHES.has(flag)) return false;
    return undefined;
  };
}
