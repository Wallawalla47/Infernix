// The launch parameters' text form (lib/args.ts): the text view and the argv array must be inverse operations, an open
// quote is an error and not a silent swallow of the lines after it (RX-569, RX-570), and a flag the server knows to take
// a value takes the next argument whatever it looks like (DR-386). Run by `npm test` (scripts/test.mjs).
import {
  applyChanges, argsToText, dynamicLoraPair, getFlagString, makeTakesValue, quoteArg, rangeProblem, setConditionalAdapter, setExcluding, setFlag,
  tokenize,
} from "@/lib/args";

export function run(): string[] {
  const failures: string[] = [];
  const check = (ok: boolean, what: string) => {
    if (!ok) failures.push(what);
  };
  const same = (a: readonly string[], b: readonly string[]) => a.length === b.length && a.every((value, index) => value === b[index]);
  const parse = (text: string): string[] => {
    const result = tokenize(text);
    return result.args ?? [`ERROR:${result.error}`];
  };
  const optionArgs = new Map<string, string | null>([
    ["--chat-template", "FILE"],
    ["--threads", "N"],
    ["--dynamic-lora", "PATH"],
    ["--ablation-gate", "FILE"],
    ["--vision", null],
  ]);
  const takesValue = makeTakesValue(optionArgs);
  {
    const exact = { path: "exact", gated: true, fitted_models: ["id"] };
    const other = { path: "other", gated: true, fitted_models: ["other-id"] };
    const choose = (args: string[], matches: typeof exact[]) =>
      dynamicLoraPair(setConditionalAdapter(args, "adapter", takesValue, "id", matches), takesValue).gate;
    check(choose([], [other, exact]) === "exact", "unique fitted gate selected");
    check(choose([], [other, { ...exact, gated: false }]) === "", "no geometry fallback or ungated file");
    check(choose([], [exact, { ...exact, path: "second" }]) === "", "ambiguous match needs selection");
    check(choose(["--ablation-gate", "manual"], [exact]) === "manual", "preserve explicit gate");
    check(choose(["--chat-template", "custom"], [exact]) === "", "custom template needs explicit gate");
    const pair = (...args: string[]) => dynamicLoraPair(args, takesValue);
    check(pair().missing === null, "ordinary configurations can be sized");
    check(!!pair("--dynamic-lora", "a").missing && !!pair("--ablation-gate", "g").missing,
      "a partial conditional adapter cannot be sized in either order");
    const ready = pair("--ablation-gate", "my gate", "--dynamic-lora", "my adapter");
    check(!ready.missing && ready.adapter === "my adapter" && ready.gate === "my gate", "a complete pair can be sized");
    check(!pair("--chat-template", "--dynamic-lora").missing, "a flag-like filename is not a conditional adapter");
  }

  // Two options the server refuses together: setting one clears the other, unsetting it leaves the other alone.
  {
    const effort = setExcluding(["--no-thinking", "--vision"], "--reasoning-effort", "low", ["--no-thinking"], takesValue);
    check(same(effort, ["--vision", "--reasoning-effort", "low"]), `an effort turns "thinking off" off: ${effort.join(" ")}`);
    const off = setExcluding(effort, "--no-thinking", true, ["--reasoning-effort"], takesValue);
    check(same(off, ["--vision", "--no-thinking"]), `and the other way round: ${off.join(" ")}`);
    check(same(setExcluding(effort, "--no-thinking", false, ["--reasoning-effort"], takesValue), effort), "turning a switch off clears nothing");
    check(same(setExcluding(off, "--reasoning-effort", null, ["--no-thinking"], takesValue), off), "nor does unsetting a value");
  }

  // A number outside its option's limits is said to be, whether typed or saved.
  check(
    rangeProblem("0", 1, 1024) === "The server takes 1 to 1,024." && rangeProblem("2.5", 0, 2) !== null && rangeProblem("63", 64, undefined) === "The server takes 64 or more." &&
      rangeProblem("x", undefined, undefined) !== null,
    "a value the server refuses is named",
  );
  check(
    [rangeProblem("1", 1, 1024), rangeProblem("1024", 1, 1024), rangeProblem("", 1, 2), rangeProblem("auto", 1, 2), rangeProblem("7", undefined, undefined)].every((one) => one === null),
    "a value within the limits, none and auto are not",
  );

  // IC-D20: a suggestion is its changes: applied one after the other they all hold, and what was edited since stays.
  {
    const failed = ["--max-context", "262144", "--kv-dtype", "bf16", "--vision"];
    const lower = [{ flag: "--max-context", value: "131072" }];
    const ram = [{ flag: "--ram-free-mib", value: "12288" }, { flag: "--expert-ram-mib", value: "auto" }];
    const first = applyChanges(failed, lower, takesValue);
    const both = applyChanges(setFlag(first, "--threads", "4", takesValue), ram, takesValue);
    check(
      same(both, ["--max-context", "131072", "--kv-dtype", "bf16", "--vision", "--threads", "4", "--ram-free-mib", "12288", "--expert-ram-mib", "auto"]),
      `two suggestions and an edit between them all hold: ${both.join(" ")}`,
    );
    check(same(failed, ["--max-context", "262144", "--kv-dtype", "bf16", "--vision"]), "the given parameters are not changed in place");
  }

  // RX-569: a directory with a space that ends in a backslash, followed by another option, round-trips.
  {
    const args = ["--data-dir", "C:\\My Models\\", "--threads", "4"];
    const text = argsToText(args, takesValue);
    check(same(parse(text), args), `a quoted directory ending in a backslash round-trips (${JSON.stringify(parse(text))} from ${JSON.stringify(text)})`);
    // The same through the focus/blur cycle of the text box: format, parse, format again.
    check(argsToText(parse(text), takesValue) === text, "formatting what was parsed gives the same text");
  }
  const odd = [
    "C:\\a b\\",
    "C:\\a b\\\\",
    'say "hi" there\\',
    "it's a\\",
    "x\\\"y z", // a backslash before a quote inside
    "plain",
    "",
    'q"uote',
    "it's",
  ];
  for (const arg of odd) {
    const text = quoteArg(arg);
    check(same(parse(text), [arg]), `quoteArg/tokenize invert for ${JSON.stringify(arg)} (quoted as ${text}, parsed ${JSON.stringify(parse(text))})`);
  }

  // RX-570: an unmatched quote is an error, the following lines are not swallowed into one argument.
  {
    const open = tokenize('--template "C:\\My Dir\\t.jinja\n--threads 4');
    check(open.args === null && open.error !== null, "an unterminated double quote is refused");
    const single = tokenize("--name 'abc\n--threads 4");
    check(single.args === null, "an unterminated single quote is refused");
    check(same(parse("--threads 4\n--name 'a b'"), ["--threads", "4", "--name", "a b"]), "terminated quotes still group");
  }

  // DR-386: `--chat-template --vision --threads 4`: the template file is named "--vision"; turning --vision off
  // (which the form does through setFlag) must not remove it.
  {
    const args = ["--chat-template", "--vision", "--threads", "4"];
    check(getFlagString(args, "--chat-template", takesValue) === "--vision", "a known value flag takes the next argument even when it starts with --");
    const off = setFlag(args, "--vision", false, takesValue);
    check(same(off, args), `removing an absent --vision leaves the argv alone (${JSON.stringify(off)})`);
    // An unknown flag still stops at the next flag.
    check(same(setFlag(["--mystery", "--threads", "4"], "--threads", false, takesValue), ["--mystery"]), "an unknown flag does not take a flag as its value");
  }
  return failures;
}
