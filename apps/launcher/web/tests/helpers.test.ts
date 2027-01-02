// The UI's pure helpers whose rules the launcher's server shares or whose output users read: elapsed-time
// formatting (U-3), the wildcard rule of the model routes (U-6, the server's routing.cpp wildcard_match), what
// counts as a model repository (U-7) and a path box's text (U-8). Run by `npm test` (scripts/test.mjs).
import { readFileSync } from "node:fs";
import { choicesFor, detectorFor, presets } from "@/lib/dynamic-lora";
import { canonRoutes, findRoute, matchesPattern, sameRoutes, updateHeld } from "@/lib/admin";
import type { CatalogEntry, DownloadState, Library } from "@/lib/api-types";
import { envNamesCaseless, envRowProblem, idleMinutes, rebaseDraft, sameEnv } from "@/lib/configs";
import { FAMILY_ORDER, formatSeconds } from "@/lib/format";
import { routeOfHref } from "@/lib/leave-guard";
import { adapterFolderName, fitOnPc, hasDrafterFor, hasNgramVolumeFor, inLibrary, preselectsDrafter } from "@/lib/library";
import { cleanPath, copyText, parseRepo, pathCrumbs, radioStep } from "@/lib/utils";
import { controlFor, FORM_SECTIONS } from "@/pages/configure/options";

export async function run(): Promise<string[]> {
  const failures: string[] = [];
  const check = (ok: boolean, what: string) => {
    if (!ok) failures.push(what);
  };

  // A number's limits are the model's (src/product/launch_model_limits.h, RX-1446).
  const limits = (flag: string, modelType: string) => {
    const control = FORM_SECTIONS.flatMap((section) => section.controls).find((entry) => entry.flag === flag);
    const own = control ? controlFor(control, modelType) : undefined;
    return own?.kind === "number" ? [own.min, own.max, own.step].join() : "none";
  };
  check(limits("--top-k", "muse_glimmer_text") === "0,64,", `Muse's top-k: ${limits("--top-k", "muse_glimmer_text")}`);
  check(limits("--prefill-chunk", "muse_glimmer_text") === "1,2048,1", `Muse's prefill chunk: ${limits("--prefill-chunk", "muse_glimmer_text")}`);
  check(limits("--top-k", "qwen3_5_text") === "0,20," && limits("--prefill-chunk", "qwen3_5_text") === "128,,128", "the other models' limits");

  // --weights: Mistral 5's three sets, and on Qwen4-35B-A3B the released weights or a Dense8 version of them.
  const sets = (modelType: string) => {
    const control = FORM_SECTIONS.flatMap((section) => section.controls).find((entry) => entry.flag === "--weights");
    const own = control ? controlFor(control, modelType) : undefined;
    return own?.kind === "select" ? `${own.label}: ${own.options.map((option) => option.value).join()}` : "none";
  };
  check(sets("mistral_large5") === "Mistral 5 weights: dense8,mixed8,exact", `Nano's weight sets: ${sets("mistral_large5")}`);
  check(sets("qwen4_moe_text") === "Dense layers: exact,dense8", `Qwen4-35B-A3B's weight sets: ${sets("qwen4_moe_text")}`);
  const weights = FORM_SECTIONS.flatMap((section) => section.controls).find((entry) => entry.flag === "--weights")!;
  for (const mode of ["dense8", "exact"]) {
    const own = controlFor(weights, "qwen4_moe_text", mode);
    check(own.kind === "select" && own.unsetLabel?.toLowerCase().startsWith("automatic · " + mode) === true,
      `Qwen4-35B-A3B automatic weights ${mode}`);
  }

  // IC-121: the sizes on the box against what the driver and Windows report (a 24 GB card 24,564 MiB, 96 GB of RAM 95.8 GiB).
  const pc = (vramMib: number, ramGib: number, runs_models: boolean | null = true) => ({
    ram_total: ramGib * 2 ** 30,
    gpus: vramMib > 0 ? [{ vram_total: vramMib * 2 ** 20, runs_models }] : [],
  });
  const needs = { vram_gb: 24, ram_gb: 32 };
  check(fitOnPc(needs, pc(24564, 31.8)) === "runs" && fitOnPc(needs, pc(32607, 95.8)) === "runs", "a card and RAM of the size asked for");
  check(fitOnPc(needs, pc(16376, 95.8)) === "vram" && fitOnPc(needs, pc(24564, 15.8)) === "ram", "a card or RAM that is too small");
  check(fitOnPc(needs, pc(24564, 95.8, false)) === "gpu" && fitOnPc(needs, pc(24564, 95.8, null)) === "unconfirmed", "a large card of another kind, or of one that cannot be read");
  check(fitOnPc(needs, pc(16376, 95.8, null)) === "vram", "a shortfall is said whatever the card");
  check(
    fitOnPc(null, pc(24564, 95.8)) === null && fitOnPc(needs, null) === null && fitOnPc(needs, pc(0, 95.8)) === null,
    "nothing is claimed without the entry's figures or the PC's",
  );

  // U-3: rounded to whole seconds before minutes and hours are split, so 59.96 s is never "60.0 s" or "0m 60s".
  const seconds: [number, string][] = [
    [0.25, "250 ms"],
    [9.5, "9.50 s"],
    [59.9, "59.9 s"],
    [59.96, "1m 00s"],
    [60, "1m 00s"],
    [119.4, "1m 59s"],
    [119.6, "2m 00s"],
    [3599.4, "59m 59s"],
    [3599.6, "1h 00m"],
    [3600, "1h 00m"],
    [7170, "2h 00m"],
    [5399.9, "1h 30m"],
  ];
  for (const [value, expected] of seconds) {
    const got = formatSeconds(value);
    check(got === expected, `formatSeconds(${value}) = ${got}, expected ${expected}`);
  }

  // U-6: the server's wildcard rule (ASCII case folding, '*' only), linear on a pathological pattern.
  const patterns: [string, string, boolean][] = [
    ["qwen*", "Qwen3.8-27B", true],
    ["*27b*", "qwen3.8-27B-nvfp4", true],
    ["*", "", true],
    ["", "", true],
    ["", "a", false],
    ["a*b", "ab", true],
    ["a*b", "acb", true],
    ["a*b", "acbd", false],
    ["a.b", "axb", false],
    ["a(b)", "A(B)", true],
    ["*a*a*a*a*a*b", "a".repeat(40), false],
    ["*a*a*a*a*a*b", "a".repeat(40) + "b", true],
  ];
  for (const [pattern, name, expected] of patterns) {
    check(matchesPattern(pattern, name) === expected, `matchesPattern(${pattern}, ${name}) is not ${expected}`);
  }
  const start = performance.now();
  matchesPattern("*a".repeat(30) + "b", "a".repeat(4000));
  const elapsed = performance.now() - start;
  check(elapsed < 200, `a 61-character wildcard pattern over 4,000 characters took ${elapsed.toFixed(1)} ms`);

  // U-7: datasets, Spaces and models/ listing pages are no model repository.
  const repos: [string, string | null][] = [
    ["owner/name", "owner/name"],
    ["https://huggingface.co/owner/name/tree/main", "owner/name"],
    ["hf.co/owner/name", "owner/name"],
    ["https://huggingface.co/datasets/owner/name", null],
    ["https://huggingface.co/spaces/owner/name", null],
    ["https://huggingface.co/models/owner", null],
  ];
  for (const [input, expected] of repos) {
    check(parseRepo(input) === expected, `parseRepo(${input}) = ${parseRepo(input)}, expected ${expected}`);
  }

  // U-8: a path box's text: Windows Explorer's "Copy as path" wraps the path in double quotes, which the server
  // would take as part of the name ("gate not found: \"E:\...\""); only one surrounding pair goes.
  const paths: [string, string][] = [
    ['"E:\\Infernix-deploy\\ablation\\gate.safetensors"', "E:\\Infernix-deploy\\ablation\\gate.safetensors"],
    ['  "D:\\My Models\\adapter_model.safetensors"  ', "D:\\My Models\\adapter_model.safetensors"],
    ['" E:\\models "', "E:\\models"],
    ["E:\\models", "E:\\models"],
    ["  /home/me/models  ", "/home/me/models"],
    ['"', '"'],
    ['""', ""],
    ['"E:\\models', '"E:\\models'],
    ["'E:\\models'", "'E:\\models'"],
    ['""E:\\models""', '"E:\\models"'],
    ["", ""],
  ];
  for (const [input, expected] of paths) {
    check(cleanPath(input) === expected, `cleanPath(${input}) = ${cleanPath(input)}, expected ${expected}`);
  }

  // RX-560: a UNC share is one rooted crumb, so a crumb below it is never a relative path.
  {
    const unc = pathCrumbs("\\\\nas\\models\\qwen\\27b");
    check(
      JSON.stringify(unc.map((crumb) => crumb.path)) ===
        JSON.stringify(["\\\\nas\\models\\", "\\\\nas\\models\\qwen", "\\\\nas\\models\\qwen\\27b"]),
      `UNC crumbs: ${JSON.stringify(unc.map((crumb) => crumb.path))}`,
    );
    check(unc[0].name === "\\\\nas\\models", "the share crumb is named \\\\server\\share");
    const drive = pathCrumbs("E:\\Infernix\\out");
    check(drive.map((crumb) => crumb.path).join("|") === "E:\\|E:\\Infernix|E:\\Infernix\\out", `drive crumbs: ${drive.map((crumb) => crumb.path).join("|")}`);
    check(pathCrumbs("/home/me").map((crumb) => crumb.path).join("|") === "/|/home|/home/me", "POSIX crumbs");
  }

  // RX-594: the preview skips a rule whose target the server skips (a deleted configuration, or "loaded" with
  // nothing to load); DR-035: the stored form of a route list has trimmed patterns.
  {
    const routes = [
      { pattern: "qwen*", target: "deleted@00000000" },
      { pattern: "*", target: "kept@11111111" },
    ];
    const live = (route: { target: string }) => route.target !== "deleted@00000000";
    check(findRoute(routes, "qwen3")?.index === 0, "without eligibility the first match wins");
    check(findRoute(routes, "qwen3", live)?.index === 1, "a rule to a deleted configuration is skipped, the fallback rule is the match");
    check(
      JSON.stringify(canonRoutes([{ pattern: "  qwen*  ", target: "loaded" }])) === JSON.stringify([{ pattern: "qwen*", target: "loaded" }]),
      "routes are compared and saved with trimmed patterns",
    );
    check(sameRoutes(canonRoutes([{ pattern: " a ", target: "loaded" }]), [{ pattern: "a", target: "loaded" }]), "a draft with padded patterns equals the stored routes");
  }

  // DR-179: only an in-app hash link is a route the leave guard may ask about.
  check(routeOfHref("#/models/abc") === "/models/abc" && routeOfHref("https://huggingface.co/x") === null && routeOfHref(null) === null, "routeOfHref");

  // DR-287: names that differ in case are one variable on a Windows launcher host, two on Linux.
  {
    const env = [
      { name: "Path", value: "1" },
      { name: "PATH", value: "2" },
    ];
    check(envRowProblem(env, 1, envNamesCaseless("Windows 11 Enterprise")) !== null, "Windows: Path and PATH clash");
    check(envRowProblem(env, 1, envNamesCaseless("Ubuntu 24.04")) === null, "Linux: Path and PATH are distinct");
    check(envRowProblem([{ name: "A", value: "" }, { name: "A", value: "" }], 1, false) !== null, "an exact duplicate clashes everywhere");
  }

  // DR-398: After takes a whole number of minutes from 1; 0.4 or 0 would silently mean Never.
  for (const [text, expected] of [["5", 5], [" 30 ", 30], ["0", null], ["0.4", null], ["1.5", null], ["-2", null], ["", null], ["abc", null]] as const) {
    check(idleMinutes(text) === expected, `idleMinutes(${JSON.stringify(text)}) = ${idleMinutes(text)}, expected ${expected}`);
  }

  // RX-641: an adapter downloaded from owner/name sits in owner--name.
  check(adapterFolderName("harness-hub/qwen-agent") === "harness-hub--qwen-agent", "adapterFolderName");

  // A suggested detector and recommendation belong to a single base, with no cross-family fallback.
  check(presets["qwen3.8-27b"]?.choices[0].repo.startsWith("PhalaCloud/") === true, "Qwen 27B recommendation");
  check(detectorFor("b2fd56c1660d4e8d80f8a7f241e2023f")?.url.endsWith("/Mistral-5-Nano-95B-A7B-Infernix/resolve/main/ablation/gate-v1/gate.safetensors"), "Nano has a calibrated gate");
  check(detectorFor("b26eb376b19248f681f7e7c8fef7d26a")?.shared, "QAD transfer is marked as shared");
  // Every suggested gate is the repository's standalone gate file.
  for (const key of ["ead6145e508d4a69aff3aa968e4f964c", "c70f7dee5052435eb0425e06e1bdcc6c", "ccb368e6ffa24cf39c83f55af0aec88a",
    "044ad3ee0d384c0bb24db0b490d852cb", "f3f94d1e57234ef2a27edc47dca7c59c", "9031a532d9ff45bcab717dce99abcea8",
    "72a2ef967fdd4b38949b9355a78418b9", "a02b496189da4e44b921954583789f6b", "5acdac87027a475f833e65df64723959"]) {
    check(detectorFor(key)?.url.endsWith("/resolve/main/ablation/gate-v1/gate.safetensors") === true, `${key}: ${detectorFor(key)?.url}`);
  }

  // IC-D526: Update waits only while an unfinished download holds the update's folder; a cancelled one does not.
  {
    const update = { repo: "owner/name", target_dir: "D:/models/name" };
    const job = (state: DownloadState, target_dir = update.target_dir) => ({ repo: update.repo, target_dir, state });
    for (const state of ["queued", "running", "verifying", "paused", "failed"] as const) {
      check(updateHeld([job(state)], update), `a ${state} download holds the update`);
    }
    check(!updateHeld([job("cancelled"), job("done")], update), "a cancelled or finished download does not hold it");
    check(!updateHeld([job("running", "D:/models/other")], update) && !updateHeld(undefined, update), "nor another folder's");
  }
  check(choicesFor("qwen4-35b-a3b", "72a2ef967fdd4b38949b9355a78418b9")[0].rank === 2 &&
    choicesFor("qwen4-35b-a3b", "another-conversion")[0].rank === 50, "Dense8 preference does not change other conversions");
  check(!detectorFor("1f92771e2edb417e875750ecf0dfad1f"), "no detector suggested for the uncensored model");
  check(presets["qwen3.8-flash-next"]?.choices[0].repo.includes("/qwen3.8-flash-next-") === true, "Flash-Next recommendation");

  // RX-625 / RX-626: a companion counts as present only when the launcher finds it compatible with the installed
  // model (or, while the model is not installed, when it is the entry's own file).
  {
    const model = { key: "m1", name: "Qwen4-Flash", file_name: "Qwen4-Flash.infernix" };
    const entry = {
      repo: "owner/Qwen4-Flash",
      family: "qwen3.8-flash-next",
      drafter: { repo: "owner/Qwen4-Flash-drafter", name: "DFlash2", note: "", optional: false },
      ngram_options: [{ repo: "owner/ngram", file: "flash.ngram", format: "fp8", bytes: 1, recommended: true }],
    } as unknown as CatalogEntry;
    const lib = (drafterFor: string[], volumeFor: string[]) =>
      ({
        models: [model],
        drafters: [{ file_name: "other-drafter.infernix", target_architecture: "Qwen4ExpForCausalLM", compatible_models: drafterFor }],
        ngram_volumes: [{ file_name: "unrelated.ngram", compatible_models: volumeFor }],
      }) as unknown as Library;
    check(!hasDrafterFor(entry, lib([], [])), "a same-family drafter the launcher does not find compatible is not the companion");
    check(hasDrafterFor(entry, lib(["m1"], [])), "a drafter compatible with the installed model is");
    check(!hasNgramVolumeFor(entry, lib([], [])), "an unrelated n-gram volume does not stand in for the companion");
    check(hasNgramVolumeFor(entry, lib([], ["m1"])), "a volume compatible with the installed model does");
    const absent = { models: [], drafters: [{ file_name: "other.infernix", compatible_models: [] }], ngram_volumes: [{ file_name: "flash.ngram", compatible_models: [] }] } as unknown as Library;
    check(hasNgramVolumeFor(entry, absent), "while the model is not installed, the entry's own volume file counts");
    check(!hasDrafterFor(entry, absent), "...and an unrelated drafter does not");
    // A drafter the model is meant to run with is ticked until the library has one; an optional one never is.
    const optional = { ...entry, drafter: { ...entry.drafter, optional: true } } as CatalogEntry;
    check(preselectsDrafter(entry, absent) && !preselectsDrafter(entry, lib(["m1"], [])), "a missing drafter is preselected, one in the library is not");
    check(!preselectsDrafter(optional, absent), "an optional drafter is offered, not preselected");
    check(!preselectsDrafter({ ...entry, drafter: null } as CatalogEntry, absent), "an entry without a drafter preselects none");
  }

  // The download catalog: every entry names its published artifact's id, by which an installed copy is recognised
  // whatever its file is called (NInfer-form repositories name their files differently), and the gates the Dynamic LoRA
  // page links go by the same ids.
  {
    const { entries } = JSON.parse(readFileSync(new URL("../../catalog.json", import.meta.url), "utf8")) as { entries: CatalogEntry[] };
    const ids = entries.map((entry) => entry.artifact_id);
    check(ids.every((id) => /^[0-9a-f]{32}$/.test(id)) && new Set(ids).size === ids.length, "every catalog entry has an artifact id of its own");
    check(entries.every((entry) => entry.family !== "unknown" && FAMILY_ORDER.includes(entry.family)), "every catalog entry is of a known family");
    const missing = FAMILY_ORDER.filter((family) => family !== "unknown" && family !== "qwen3.5" && !entries.some((entry) => entry.family === family));
    check(missing.length === 0, `every family has an entry to download, missing ${missing.join(", ")}`);
    for (const entry of entries) {
      const url = detectorFor(entry.artifact_id)?.url;
      check(url === undefined || url.includes(`/${entry.repo.split("/")[1]}/`), `the gate suggested for ${entry.repo} is in its repository, got ${url}`);
    }
    const official = entries.find((entry) => entry.repo === "neroued/Qwen3.8-27B-nvfp4-NInfer") as CatalogEntry;
    const holding = (item: object) => ({ models: [item], drafters: [], ngram_volumes: [] }) as unknown as Library;
    check(inLibrary(official, holding({ key: official.artifact_id, name: "qwen3_8_27b", file_name: "qwen3_8_27b_nvfp4.ninfer" })), "an installed copy is recognised by its artifact id");
    check(!inLibrary(official, holding({ key: "0".repeat(32), name: "qwen3_8_27b", file_name: "qwen3_8_27b_nvfp4.ninfer" })), "...and another artifact is not");
    check(inLibrary(official, holding({ key: "0".repeat(32), name: "x", file_name: "Qwen3.8-27B-nvfp4-NInfer.ninfer" })), "a version with an id of its own is recognised by its name");
  }

  // The arrow keys walk a radio group and wrap around; other keys are left to the page.
  check(radioStep("ArrowDown", 2, 3) === 0 && radioStep("ArrowUp", 0, 3) === 2 && radioStep("ArrowRight", 0, 3) === 1, "the arrows move the choice and wrap");
  check(radioStep("Home", 2, 3) === 0 && radioStep("End", 0, 3) === 2 && radioStep("Tab", 0, 3) === null, "Home, End, and no other key");

  // Without the clipboard API (http on a LAN address) the text is copied from a field inside the open dialog: a dialog takes
  // the focus back from anything outside it, and the copy with it.
  {
    const before = { document: globalThis.document, navigator: Object.getOwnPropertyDescriptor(globalThis, "navigator"), window: globalThis.window, element: globalThis.HTMLElement };
    class Element {
      children: Element[] = [];
      style = {};
      value = "";
      constructor(readonly role: string, readonly parent: Element | null = null) {}
      setAttribute() {}
      appendChild(child: Element) {
        this.children.push(child);
      }
      removeChild(child: Element) {
        this.children = this.children.filter((other) => other !== child);
      }
      select() {
        page.selected = this;
      }
      focus() {
        page.activeElement = this;
      }
      closest(): Element | null {
        return ["dialog", "alertdialog", "menu"].includes(this.role) ? this : (this.parent?.closest() ?? null);
      }
    }
    const body = new Element("body");
    const dialog = new Element("dialog", body);
    const button = new Element("button", dialog);
    const page = {
      body,
      activeElement: button,
      selected: null as Element | null,
      copied: "",
      createElement: () => new Element("textarea"),
      execCommand() {
        const inside = dialog.children.includes(this.selected as Element); // what a focus trap lets keep its selection
        this.copied = inside ? (this.selected as Element).value : "";
        return inside;
      },
    };
    Object.assign(globalThis, { document: page, window: { isSecureContext: false }, HTMLElement: Element });
    Object.defineProperty(globalThis, "navigator", { value: {}, configurable: true });
    const ok = await copyText("sk-new-key");
    check(ok && page.copied === "sk-new-key", "a text is copied from inside an open dialog");
    check(page.activeElement === button && dialog.children.length === 0 && body.children.length === 0, "...and leaves the focus and the page as they were");
    Object.assign(globalThis, { document: before.document, window: before.window, HTMLElement: before.element });
    if (before.navigator) Object.defineProperty(globalThis, "navigator", before.navigator);
  }

  // RX-913: after a save, a field not touched since it was sent takes the saved copy (another tab's change to it
  // included); a field edited meanwhile keeps the edit.
  {
    const row = (name: string, value: string) => ({ name, value });
    const submitted = { listed: true, args: ["--ctx", "1"], env: [row("A", "1")], idle: null };
    // The draft kept editing `args` during the save; another tab changed A to 2 and idle to 5 before it answered.
    const current = { ...submitted, args: ["--ctx", "2"] };
    const saved = { listed: true, args: ["--ctx", "1"], env: [row("A", "2")], idle: 5 };
    const next = rebaseDraft(current, submitted, saved);
    check(next.env.length === 1 && next.env[0].value === "2" && next.idle === 5, "an untouched field takes the other tab's saved value");
    check(next.args.join(" ") === "--ctx 2", "a field edited during the save keeps the edit");
    const nothing = rebaseDraft(submitted, submitted, saved);
    check(sameEnv(nothing.env, saved.env) && nothing.args.join(" ") === "--ctx 1", "an untouched draft equals the saved copy");
  }
  return failures;
}
