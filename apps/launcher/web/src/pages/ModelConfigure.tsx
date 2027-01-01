// The Configure page of one configuration (the route's `:key` is a configuration id: an artifact
// key for its default configuration, or `<artifact key>@<8 hex>`). The launch parameters,
// environment variables, listing and idle unload are a draft saved together; the model id and the
// configuration's name are edited inline and saved at once.

import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { keepPreviousData, useMutation, useQuery } from "@tanstack/react-query";
import {
  ArrowLeft,
  BookOpen,
  ChevronDown,
  Copy,
  CopyPlus,
  EllipsisVertical,
  FileCode,
  FileDown,
  FileInput,
  Play,
  Plug,
  Plus,
  RotateCw,
  Save,
  Search,
  Trash2,
  TriangleAlert,
  Undo2,
  Variable,
  type LucideIcon,
} from "lucide-react";
import { toast } from "sonner";

import { ConfirmDialog, EmptyState, Fact } from "@/components/common";
import { CopyButton } from "@/components/CopyButton";
import { ConfigNameEditor, ModelIdEditor } from "@/components/models/ConfigEditors";
import { ImportScriptDialog } from "@/components/models/ImportScriptDialog";
import { NewConfigDialog } from "@/components/models/NewConfigDialog";
import { BrowseButton } from "@/components/PathPicker";
import { StateBadge, StateDot } from "@/components/StateBadge";
import { useLeaveGuard } from "@/components/useLeaveGuard";
import { useLoadModel, useRestartModel } from "@/components/useModelActions";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Skeleton } from "@/components/ui/skeleton";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { api } from "@/lib/api";
import type {
  AblationSidecar,
  EnvVar,
  Library,
  LoraAdapter,
  ModelArtifact,
  ModelConfig,
  ModelConfigPatch,
  ServeOption,
} from "@/lib/api-types";
import { argsToCommandLine, argsToText, getFlagString, hasFlag, sameArgs, setConditionalAdapter, setFlag } from "@/lib/args";
import {
  cleanEnv,
  configPath,
  envNamesCaseless,
  envProblem,
  envRowProblem,
  freshestConfig,
  liveInstance,
  parameterBox,
  rebaseDraft,
  sameEnv,
  samePath,
  useDeleteConfig,
  useDownloadScript,
  useResetConfig,
  useSaveConfig,
} from "@/lib/configs";
import { getLive, useLive } from "@/lib/events";
import { NGRAM_FORMAT_LABELS, formatBytes, formatContext, formatInt, quantizationLabel } from "@/lib/format";
import { useDebounced, useLibrary, useOptionMap, useServeOptions, useSettings, useTakesValue } from "@/lib/hooks";
import { findConfig, findModel } from "@/lib/library";
import { chooseSpec, lacksDrafter, setDrafter, settleChange, type SpecContext } from "@/lib/speculation";
import { baseName, cn, copyText, readStorage, writeStorage } from "@/lib/utils";
import { EnvEditor } from "@/pages/configure/EnvEditor";
import { FitCard } from "@/pages/configure/FitPanel";
import { IdleUnloadField } from "@/pages/configure/IdleUnloadField";
import {
  CommitInput,
  ConfigDefaultNote,
  ControlField,
  UNSET,
  configDefault,
  type Control,
  type FormContext,
} from "@/pages/configure/controls";
import { controlFor, FORM_FLAGS, FORM_SECTIONS } from "@/pages/configure/options";

/** The unsaved edits; the model id and name are saved on their own. */
interface Draft {
  listed: boolean;
  args: string[];
  env: EnvVar[];
  /** idle_unload_min: null follows the global setting, 0 never unloads. */
  idle: number | null;
}

const CONTEXT_PRESETS = [32_768, 65_536, 131_072, 200_000, 240_000, 262_144, 524_288, 1_048_576];

function fromConfig(config: ModelConfig): Draft {
  return {
    listed: config.listed,
    args: [...config.args],
    env: config.env.map((row) => ({ ...row })),
    idle: config.idle_unload_min,
  };
}

function draftDiffers(draft: Draft, config: ModelConfig): boolean {
  return (
    draft.listed !== config.listed ||
    draft.idle !== config.idle_unload_min ||
    !sameArgs(draft.args, config.args) ||
    !sameEnv(cleanEnv(draft.env), config.env)
  );
}

const SECTIONS_KEY = "infernix.configure.sections";

/** Which sections of the form are open, remembered by this browser: a section is open when the
 * user opened it, closed when they closed it, and otherwise as it starts. */
function useOpenSections(): {
  isOpen: (id: string, startsOpen: boolean) => boolean;
  setOpen: (id: string, open: boolean) => void;
  setAll: (ids: readonly string[], open: boolean) => void;
} {
  const [choices, setChoices] = useState<Record<string, boolean>>(() => {
    try {
      const parsed: unknown = JSON.parse(readStorage(SECTIONS_KEY) ?? "{}");
      return parsed !== null && typeof parsed === "object" ? (parsed as Record<string, boolean>) : {};
    } catch {
      return {};
    }
  });
  const store = (next: Record<string, boolean>) => {
    setChoices(next);
    writeStorage(SECTIONS_KEY, JSON.stringify(next));
  };
  return {
    isOpen: (id, startsOpen) => choices[id] ?? startsOpen,
    setOpen: (id, open) => store({ ...choices, [id]: open }),
    setAll: (ids, open) => store(Object.fromEntries(ids.map((id) => [id, open]))),
  };
}

/** One section of the form: a header that opens and closes it (with how many of its options are
 * set, so a closed section still says it holds settings) and its rows. */
function Section({
  icon: Icon,
  title,
  description,
  open,
  onOpenChange,
  setCount = 0,
  children,
}: {
  icon: LucideIcon;
  title: string;
  description?: string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** Options of the section the configuration sets. */
  setCount?: number;
  children: ReactNode;
}) {
  return (
    <Card className={cn("gap-1", !open && "py-0")}>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => onOpenChange(!open)}
        className={cn(
          "flex w-full items-center gap-3 rounded-xl px-4 text-left outline-none focus-visible:ring-2 focus-visible:ring-ring/60",
          open ? "pb-1" : "py-3.5",
        )}
      >
        <Icon className="size-4 shrink-0 text-muted-foreground" />
        <span className="min-w-0 flex-1">
          <span className="block text-sm leading-tight font-semibold">{title}</span>
          {description ? <span className="mt-0.5 block text-xs text-muted-foreground">{description}</span> : null}
        </span>
        {setCount > 0 ? (
          <Badge variant="accent" className="tabular-nums">
            {setCount} set
          </Badge>
        ) : null}
        <ChevronDown className={cn("size-4 shrink-0 text-muted-foreground transition-transform", open && "rotate-180")} />
      </button>
      {open ? <CardContent className="divide-y">{children}</CardContent> : null}
    </Card>
  );
}

/** A section's controls: the common ones, then the rest behind "More options", which is open
 * while the configuration sets one of them. */
function Controls({ controls, form }: { controls: Control[]; form: FormContext }) {
  const common = controls.filter((control) => !control.more);
  const more = controls.filter((control) => control.more);
  const moreSet = more.filter((control) => hasFlag(form.args, control.flag, form.takesValue)).length;
  const [showMore, setShowMore] = useState(false);
  const expanded = showMore || moreSet > 0;
  return (
    <>
      {common.map((control) => (
        <ControlField key={control.flag} control={control} form={form} />
      ))}
      {more.length > 0 ? (
        <div className="py-1.5">
          <Button
            variant="ghost"
            size="xs"
            className="-ml-2 text-muted-foreground"
            aria-expanded={expanded}
            disabled={moreSet > 0}
            onClick={() => setShowMore(!showMore)}
          >
            <ChevronDown className={cn("transition-transform", expanded && "rotate-180")} />
            {expanded ? "More options" : `More options (${more.length})`}
            {moreSet > 0 ? <span className="font-normal">· {moreSet} set</span> : null}
          </Button>
        </div>
      ) : null}
      {expanded ? more.map((control) => <ControlField key={control.flag} control={control} form={form} />) : null}
    </>
  );
}

/** A field the page draws itself: the option's name and `help` (what it does) under the label, then `usage` (how and
 * when to use it) when it has any, as the controls' tooltips do. */
function FieldShell({
  label,
  flag,
  help,
  usage,
  form,
  children,
}: {
  label: string;
  flag: string;
  help: string;
  usage?: string;
  form: FormContext;
  children: ReactNode;
}) {
  return (
    <div className="flex flex-col gap-2 py-2.5">
      <div>
        <div className="text-sm font-medium">{label}</div>
        <div className="mt-0.5 text-xs text-muted-foreground">
          <code className="font-mono text-[11px]">{flag}</code> · {help}
          <ConfigDefaultNote value={configDefault(form, flag)} />
          {usage ? (
            <span className="mt-1 block">
              <span className="font-medium text-foreground/80">When to use: </span>
              {usage}
            </span>
          ) : null}
        </div>
      </div>
      {children}
    </div>
  );
}

function ContextField({ model, form }: { model: ModelArtifact; form: FormContext }) {
  const raw = getFlagString(form.args, "--max-context", form.takesValue);
  // auto: the server sizes the context at startup to the largest the KV cache holds (models whose
  // experts stay in VRAM; offloaded experts share the VRAM with their cache, which it would starve).
  const auto = raw === "auto";
  const value = auto ? Number.NaN : raw.length > 0 ? Number(raw) : 8192;
  // A model whose native length is already the server's ceiling (Qwen4-35B-A3B, Inkling 2) takes no YaRN factor.
  const takesYarn = !model.option_support.unsupported.includes("--rope-yarn-factor");
  const yarn = takesYarn ? getFlagString(form.args, "--rope-yarn-factor", form.takesValue) : "";
  const factor = yarn.length > 0 ? Number(yarn) : 1;
  const ceiling = model.native_context * (Number.isFinite(factor) ? factor : 1);
  const set = (next: number | "auto" | null) =>
    form.setArgs(setFlag(form.args, "--max-context", next === null ? null : String(next), form.takesValue));
  return (
    <FieldShell
      form={form}
      label="Context length"
      flag="--max-context"
      help={`The most tokens one request may hold, prompt and output together. The model's native length is ${formatInt(model.native_context)}; without the flag the server uses 8,192.${
        model.option_support.context_auto ? " Auto sizes it at startup to the largest the KV cache holds beside the weights, so one request may fill the KV cache." : ""
      }`}
      usage={`Set the longest conversation you need. With offloaded experts the KV cache is this length times the concurrency, so a longer context leaves less VRAM for the expert cache.${
        model.option_support.context_auto ? " Auto suits models whose experts stay in VRAM." : ""
      }${takesYarn ? " Longer than the native length needs a YaRN factor." : " The native length is the most the server serves."} Will it fit? checks a size before you load.`}
    >
      <div className="flex flex-wrap items-center gap-1.5">
        {!model.option_support.context_auto ? null : (
          <button
            type="button"
            aria-pressed={auto}
            onClick={() => set("auto")}
            className={cn(
              "rounded-md border px-2 py-1 text-xs font-medium transition-colors",
              auto ? "border-primary/50 bg-primary/10 text-foreground" : "text-muted-foreground hover:text-foreground",
            )}
          >
            Auto
          </button>
        )}
        {CONTEXT_PRESETS.map((preset) => (
          <button
            key={preset}
            type="button"
            aria-pressed={value === preset}
            onClick={() => set(preset)}
            className={cn(
              "rounded-md border px-2 py-1 text-xs font-medium tabular-nums transition-colors",
              value === preset ? "border-primary/50 bg-primary/10 text-foreground" : "text-muted-foreground hover:text-foreground",
              preset > model.native_context && "border-dashed",
            )}
          >
            {formatContext(preset)}
          </button>
        ))}
        <CommitInput
          type="number"
          className="h-8 w-32"
          value={auto ? "" : raw}
          placeholder={auto ? "auto" : "8192"}
          min={1024}
          ariaLabel="Context length"
          onCommit={(text) => set(text.length > 0 ? Number(text) : auto ? "auto" : null)}
        />
      </div>
      {auto && model.offloaded_experts ? (
        <div className="flex items-center gap-1.5 text-xs text-warning">
          <TriangleAlert className="size-3.5" />
          Offloaded experts share the VRAM with their expert cache: the server refuses auto here; set a length.
        </div>
      ) : null}
      {value > ceiling ? (
        <div className="flex items-center gap-1.5 text-xs text-warning">
          <TriangleAlert className="size-3.5" />
          {takesYarn ? (
            <>
              Longer than the model's native {formatContext(model.native_context)}: add --rope-yarn-factor{" "}
              {Math.min(4, Math.ceil((value / model.native_context) * 4) / 4)} (YaRN) or the server refuses it.
            </>
          ) : (
            <>Longer than the model's native {formatContext(model.native_context)}, the most the server serves: it refuses it.</>
          )}
        </div>
      ) : null}
    </FieldShell>
  );
}

function ConcurrencyField({ form }: { form: FormContext }) {
  const raw = getFlagString(form.args, "--max-concurrency", form.takesValue);
  const value = raw.length > 0 ? Math.max(1, Math.min(8, Number(raw) || 1)) : 1;
  return (
    <FieldShell
      form={form}
      label="Concurrent requests"
      flag="--max-concurrency"
      help="How many requests run at the same time (1-8; the server's default is 1), fixed at startup. Each has a lane of its own, which holds its context, and the lanes generate together in one batch. Further requests wait in the queue."
      usage="Two suit a coding agent with subagents. Raise it for several clients at once. Each lane takes GPU memory from the KV cache, so more lanes leave less room for context."
    >
      <div className="flex items-center gap-4">
        <Slider
          min={1}
          max={8}
          step={1}
          value={[value]}
          onValueChange={(next) =>
            form.setArgs(setFlag(form.args, "--max-concurrency", next[0] === 1 ? null : String(next[0]), form.takesValue))
          }
          aria-label="Concurrent requests"
          className="max-w-sm"
        />
        <span className="w-6 text-right text-sm font-semibold tabular-nums">{value}</span>
      </div>
    </FieldShell>
  );
}

/** `specArg` is the server's --spec placeholder ("off|mtp|...|auto"). A server that offers `off`
 * speculates when --spec is absent, so Off must be written out; an older one decodes plainly without
 * the flag, and refuses `off`. */
function SpecField({
  model,
  form,
  library,
  specArg,
}: {
  model: ModelArtifact;
  form: FormContext;
  library: Library;
  specArg: string | null | undefined;
}) {
  const current = getFlagString(form.args, "--spec", form.takesValue);
  const context: SpecContext = { model, drafters: library.drafters, defaultArgs: form.defaultArgs, takesValue: form.takesValue };
  const offIsExplicit = (specArg ?? "").split("|").includes("off");
  const labels: Record<string, string> = {
    auto: "Auto (fastest measured drafter)",
    mtp: "MTP",
    dflash: "DFlash",
    dflash2: "DFlash2",
    dspark: "DSpark",
    dspine: model.family === "qwen4-35b-a3b" ? "DSpine2 (needs its drafter artifact)" : "DSpine (long agent and coding sessions)",
  };
  // The drafters this model takes (option_support); `off` is the Off item below.
  const options = model.option_support.spec_values
    .filter((value) => value !== "off")
    .map((value) => ({ value, label: labels[value] ?? value, missing: lacksDrafter(form.args, value, context) }));
  // UNSET is the Off item; without the flag the server's own default applies.
  const value = current === "off" ? UNSET : current.length > 0 ? current : offIsExplicit ? "auto" : UNSET;
  // The settings that go with the drafter change with it: the server refuses the last one's beside another.
  const choose = (next: string) => form.setArgs(chooseSpec(form.args, next === UNSET ? "off" : next, context, offIsExplicit));
  return (
    <div className="flex flex-col gap-3 py-2.5 sm:flex-row sm:items-center sm:justify-between">
      <div>
        <div className="text-sm font-medium">Speculative decoding</div>
        <div className="mt-0.5 text-xs text-muted-foreground">
          <code className="font-mono text-[11px]">--spec</code> · Which drafter proposes tokens for the model to verify. Auto
          picks the one measured fastest for this artifact and reports it at startup; Off decodes plainly. Auto is the server's
          default.
          <ConfigDefaultNote value={configDefault(form, "--spec")} />
          <span className="mt-1 block">
            <span className="font-medium text-foreground/80">When to use: </span>
            Leave on Auto. Name a drafter only to compare them; DSpine (the 27B's, for long agent and coding sessions)
            and DSpine2 (the 35B's) run only with their drafter artifact named below. The lossless route decodes plainly
            whatever is chosen here.
          </span>
        </div>
      </div>
      <div className="sm:w-60">
        <Select value={value} onValueChange={choose}>
          <SelectTrigger aria-label="Speculative decoding">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={UNSET}>Off (plain decode)</SelectItem>
            {options.map((option) => (
              <SelectItem key={option.value} value={option.value} disabled={option.missing && option.value !== value}>
                {option.label}
                {option.missing ? " · no drafter artifact found" : ""}
              </SelectItem>
            ))}
            {value !== UNSET && !options.some((option) => option.value === value) ? (
              <SelectItem value={value}>{value}</SelectItem>
            ) : null}
          </SelectContent>
        </Select>
      </div>
    </div>
  );
}

function DrafterField({ model, form, library }: { model: ModelArtifact; form: FormContext; library: Library }) {
  const current = getFlagString(form.args, "--draft-model", form.takesValue);
  const compatible = library.drafters.filter((drafter) => drafter.compatible_models.includes(model.key));
  const known = compatible.some((drafter) => drafter.path === current);
  const value = current.length > 0 ? current : UNSET;
  const dspine = model.family === "qwen3.8-27b";
  const dspine2 = model.family === "qwen4-35b-a3b";
  // Only the 35B's bare conversions and Flash-Next want Flash-Next's kind of companion; Inkling 2 and Muse have their own.
  const inkling = model.family === "inkling2-mini";
  const muse = model.family === "muse-glimmer-30b";
  const label = dspine ? "DSpine drafter" : dspine2 ? "DSpine2 drafter" : "DFlash2 drafter";
  const kindOf = (path: string) => compatible.find((drafter) => drafter.path === path)?.kind ?? "";
  // On the 27B naming a DSpine drafter selects --spec dspine, on the 35B naming a DSpine2 drafter does; a DFlash2
  // companion or none returns to --spec auto where the --spec chosen does not read it.
  const choose = (next: string) =>
    form.setArgs(
      setDrafter(form.args, next === UNSET ? null : next, dspine || (dspine2 && kindOf(next) === "dspine2"), {
        model,
        takesValue: form.takesValue,
      }),
    );
  return (
    <FieldShell
      form={form}
      label={label}
      flag="--draft-model"
      help={
        dspine
          ? "Tencent's DSpine drafter artifact, verified as DFlash2's drafts. Measured at one request: 12-17 % faster on code, 0-4 % on sampled prose, 5-6 % slower on short chats. Naming it selects --spec dspine (Auto never picks it). None by default."
          : dspine2
            ? "Tencent's DSpine2 drafter artifact, verified as DFlash2's drafts: it reads the model's own attention and recurrent state, so it accepts more drafts on long contexts, but its proposal takes longer. Measured on NVFP4 Dense8 against the bundled DFlash2: 9 % faster one request at a time in an agentic replay (prompts of 25K-125K tokens), 12-23 % slower on short prompts at one to four requests, level at eight. On FP8: 7-14 % faster after long prompts, 6-14 % slower on short ones. Naming it selects --spec dspine. None by default."
            : inkling
              ? "Inco AI's DFlash2 drafter for Inkling 2 Mini, a companion file (515 MB). With Speculative decoding on Auto, naming it selects it in place of the artifact's own DSpark drafter. None by default."
              : muse
                ? "Meta's DFlash2 drafter as a companion file, for an artifact converted without it. With Speculative decoding on Auto, naming it selects it. None by default: the model then generates without a drafter."
                : "Inco AI's DFlash2 drafter, a companion file to the model. It is 8-11 % faster than the model's own MTP drafter; with Speculative decoding on Auto, naming it selects it. None by default: Auto then uses a companion it finds alone beside the model, else the model's own drafter."
      }
      usage={
        dspine
          ? "Choose it for long agent and coding sessions; leave None for short chats. It takes no tree verification or proposal head."
          : dspine2
            ? "Choose it for agent sessions with long contexts that mostly send one request at a time. Leave None for short prompts or several requests at once."
            : inkling
              ? "Leave None for long contexts and agent work, where the bundled DSpark was faster. Choose it for short prompts."
              : muse
                ? "Choose it when you have it: this artifact has no drafter of its own. The published artifacts hold it already."
                : "Choose it: it is the recommended drafter for this model. With None the model's own MTP drafter runs."
      }
    >
      <Select value={value} onValueChange={choose}>
        <SelectTrigger aria-label={label}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={UNSET}>
            {dspine || dspine2
              ? "None (the artifact's own drafters)"
              : inkling
                ? model.has_dspark
                  ? "None (the artifact's DSpark drafter)"
                  : "None"
                : muse
                  ? "None"
                  : "None (the model's MTP drafter)"}
          </SelectItem>
          {compatible.map((drafter) => (
            <SelectItem key={drafter.path} value={drafter.path}>
              {drafter.name} · {formatBytes(drafter.bytes)} · {drafter.dir}
            </SelectItem>
          ))}
          {!known && current.length > 0 ? <SelectItem value={current}>Other file: {current}</SelectItem> : null}
        </SelectContent>
      </Select>
      {compatible.length === 0 && dspine ? (
        <div className="text-xs text-muted-foreground">
          No DSpine drafter in your folders: it is the optional{" "}
          <code className="font-mono text-[11px]">drafter/Qwen3.8-27B-DSpine-b16-Infernix.infernix</code> (1.53 GiB) of
          the Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact repository.
        </div>
      ) : compatible.length === 0 && dspine2 ? (
        <div className="text-xs text-muted-foreground">
          No DSpine2 drafter in your folders.{" "}
          <Link to="/discover" className="font-medium text-foreground underline-offset-4 hover:underline">
            Download Qwen4-35B-A3B-DSpine2-NVFP4-Infernix
          </Link>{" "}
          (389 MB).
        </div>
      ) : compatible.length === 0 && inkling ? (
        <div className="text-xs text-muted-foreground">
          No DFlash2 drafter for this model in your folders: it is the optional{" "}
          <code className="font-mono text-[11px]">drafter/Inkling-2-Mini-DFlash2-NVFP4-MLP-Infernix.infernix</code> of the{" "}
          <Link to="/discover" className="font-medium text-foreground underline-offset-4 hover:underline">
            Inkling-2-Mini-Infernix
          </Link>{" "}
          repository.
        </div>
      ) : compatible.length === 0 && muse ? (
        <div className="text-xs text-muted-foreground">
          No DFlash2 drafter for this model in your folders. The published Muse Glimmer 1.5 artifacts hold theirs.
        </div>
      ) : compatible.length === 0 ? (
        <div className="text-xs text-muted-foreground">
          No compatible drafter in your folders.{" "}
          <Link to="/discover" className="font-medium text-foreground underline-offset-4 hover:underline">
            Download Qwen3.8-Flash-Next-DFlash2-Infernix
          </Link>{" "}
          (776 MB).
        </div>
      ) : null}
    </FieldShell>
  );
}

function NgramVolumeField({ model, form, library }: { model: ModelArtifact; form: FormContext; library: Library }) {
  const current = getFlagString(form.args, "--ngram-volume", form.takesValue);
  const volumes = library.ngram_volumes
    .filter((volume) => volume.compatible_models.includes(model.key))
    .sort((a, b) => Number(b.own_for.includes(model.key)) - Number(a.own_for.includes(model.key)));
  const known = volumes.some((volume) => volume.path === current);
  const value = current.length > 0 ? current : UNSET;
  const missing = current.length === 0 && model.own_ngram_volume === null;
  return (
    <FieldShell
      form={form}
      label="N-gram volume"
      flag="--ngram-volume"
      help={`The model's per-layer (PLE) n-gram embedding table, read from the drive on demand or held in RAM (see N-gram table residency). Any table published for ${model.family_label} works with any ${model.family_label} artifact. Default: the artifact's own table beside it (its path + .ngram).`}
      usage="The model cannot start without one. Use the artifact's own when it has one beside it, else the FP8 table (recommended)."
    >
      <Select
        value={value}
        onValueChange={(next) => form.setArgs(setFlag(form.args, "--ngram-volume", next === UNSET ? null : next, form.takesValue))}
      >
        <SelectTrigger aria-label="N-gram volume">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={UNSET}>
            {model.own_ngram_volume
              ? `The artifact's own (${baseName(model.own_ngram_volume)})`
              : "The artifact's own <entry>.ngram (not found)"}
          </SelectItem>
          {volumes.map((volume) => (
            <SelectItem key={volume.path} value={volume.path}>
              {volume.file_name} · {NGRAM_FORMAT_LABELS[volume.format]} · {formatBytes(volume.bytes)}
              {volume.own_for.includes(model.key) ? " · own table" : ""}
            </SelectItem>
          ))}
          {!known && current.length > 0 ? <SelectItem value={current}>Other file: {current}</SelectItem> : null}
        </SelectContent>
      </Select>
      {missing ? (
        <div className="flex items-center gap-1.5 text-xs text-warning">
          <TriangleAlert className="size-3.5 shrink-0" />
          <span>
            This model cannot start without an n-gram volume: pick one above or{" "}
            <Link to="/discover" className="font-medium text-foreground underline-offset-4 hover:underline">
              download one
            </Link>{" "}
            (the FP8 table is recommended).
          </span>
        </div>
      ) : null}
    </FieldShell>
  );
}

/** The Select item that shows the path box for an adapter outside the library. */
const OTHER_ADAPTER = "__other__";

function AdapterField({ model, form, library, conditional = false }: { model: ModelArtifact; form: FormContext; library: Library; conditional?: boolean }) {
  const flag = conditional ? "--dynamic-lora" : "--lora";
  const current = getFlagString(form.args, flag, form.takesValue);
  const fits = library.adapters.filter((adapter) => adapter.compatible_models.includes(model.key));
  const others = library.adapters.filter((adapter) => !adapter.compatible_models.includes(model.key));
  const known = library.adapters.some((adapter) => samePath(adapter.path, current));
  const [typing, setTyping] = useState(false);
  const other = typing || (current.length > 0 && !known);
  const value = other ? OTHER_ADAPTER : current.length > 0 ? (library.adapters.find((adapter) => samePath(adapter.path, current))?.path ?? current) : UNSET;
  const set = (next: string | null) => form.setArgs(conditional
    ? setConditionalAdapter(form.args, next, form.takesValue, model.key, library.sidecars)
    : setFlag(form.args, flag, next, form.takesValue));
  const label = (adapter: LoraAdapter) =>
    [
      adapter.name,
      adapter.config.max_rank !== null ? `rank ${adapter.config.max_rank}` : null,
      formatBytes(adapter.bytes),
      adapter.compatible_models.includes(model.key) ? null : `base ${adapter.config.base_model ?? "not named"}`,
    ]
      .filter(Boolean)
      .join(" · ");
  return (
    <FieldShell
      form={form}
      label={conditional ? "Dynamic LoRA adapter" : "LoRA adapter"}
      flag={flag}
      help={conditional ? "A Hugging Face PEFT LoRA adapter that only some conversations use: the gate below decides which. When exactly one gate in your folders was fitted on this artifact, choosing an adapter selects it too. None by default." : "A Hugging Face PEFT LoRA adapter (its folder, or its adapter_model.safetensors with adapter_config.json beside it), applied at load on top of the model's weights: plain LoRA on the attention and MLP projections, the routed experts, the router, the output head and the token embedding, up to rank 128. The artifact is unchanged; GGUF adapters are not read. The lossless route computes it as PEFT does, for the attention and dense MLP projections only. None by default."}
      usage={conditional ? "Use it for an adapter most requests should not have. It needs a gate. A LoRA adapter (above) may stay: every request runs with that one, and selected conversations with both. A loop adapter may stay too. Not together with an ablation sidecar, dynamic ablation or the lossless route." : "Use it to add a fine-tune, such as a coding-agent adapter, without converting a new artifact. Pick one made for this base model; another base's gives output it was not trained for. Its factors take VRAM (304 MiB for a rank-32 adapter on every projection of a 27B, 87 MiB for a rank-16 one on every module of Qwen4-35B-A3B): Will it fit? checks as soon as you pick one."}
    >
      <div className="flex gap-2">
        <Select
          value={value}
          onValueChange={(next) => {
            setTyping(next === OTHER_ADAPTER);
            if (next !== OTHER_ADAPTER) set(next === UNSET ? null : next);
          }}
        >
          <SelectTrigger aria-label={conditional ? "Dynamic LoRA adapter" : "LoRA adapter"}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={UNSET}>None</SelectItem>
            {fits.map((adapter) => (
              <SelectItem key={adapter.key} value={adapter.path}>
                {label(adapter)}
              </SelectItem>
            ))}
            {others.map((adapter) => (
              <SelectItem key={adapter.key} value={adapter.path}>
                {label(adapter)}
              </SelectItem>
            ))}
            <SelectItem value={OTHER_ADAPTER}>A folder or file elsewhere…</SelectItem>
          </SelectContent>
        </Select>
        <BrowseButton
          value={current}
          title="LoRA adapter"
          description="The adapter's adapter_model.safetensors (its adapter_config.json beside it), on the computer running the launcher."
          files={{ extensions: [".safetensors"] }}
          onSelect={(path) => {
            setTyping(false);
            set(path);
          }}
        />
      </div>
      {other ? (
        <CommitInput
          value={known ? "" : current}
          onCommit={(text) => set(text.length > 0 ? text : null)}
          placeholder="The adapter's folder, or its adapter_model.safetensors"
          mono
          path
          ariaLabel={conditional ? "Dynamic LoRA adapter path" : "LoRA adapter path"}
        />
      ) : null}
      {current.length > 0 && known && !fits.some((adapter) => samePath(adapter.path, current)) ? (
        <div className="flex items-center gap-1.5 text-xs text-warning">
          <TriangleAlert className="size-3.5 shrink-0" />
          <span>This adapter names another base model: its output on this model is not what it was trained for.</span>
        </div>
      ) : null}
      {library.adapters.length === 0 ? (
        <div className="text-xs text-muted-foreground">
          No adapter in your folders.{" "}
          <Link to="/discover?tab=adapters" className="font-medium text-foreground underline-offset-4 hover:underline">
            Find one on Hugging Face
          </Link>{" "}
          (Harness Hub's for Pi, OpenCode and Hermes, and its super-adapter for all three, among them).
        </div>
      ) : null}
    </FieldShell>
  );
}

/** The Select item that shows the path box for a sidecar outside the library. */
const OTHER_SIDECAR = "__other_sidecar__";

function SidecarField({ model, configId, form, library, conditional = false }: { model: ModelArtifact; configId: string; form: FormContext; library: Library; conditional?: boolean }) {
  const flag = conditional ? "--ablation-gate" : "--ablate";
  const current = getFlagString(form.args, flag, form.takesValue);
  // Fitted on this artifact first, then those that fit its geometry; the others cannot load on it.
  const fits = library.sidecars
    .filter((sidecar) => sidecar.compatible_models.includes(model.key) && (conditional ? sidecar.gated : !sidecar.gate_only))
    .sort((a, b) => Number(b.fitted_models.includes(model.key)) - Number(a.fitted_models.includes(model.key)));
  const listed = fits.find((sidecar) => samePath(sidecar.path, current));
  const [typing, setTyping] = useState(false);
  const other = typing || (current.length > 0 && !listed);
  const value = other ? OTHER_SIDECAR : listed ? listed.path : UNSET;
  const set = (next: string | null) => form.setArgs(setFlag(form.args, flag, next, form.takesValue));
  const label = (sidecar: AblationSidecar) =>
    [
      sidecar.name,
      sidecar.fitted_models.includes(model.key) ? "fitted on this artifact" : `fitted on ${sidecar.fitted_artifact ?? "another artifact"}`,
      conditional ? (sidecar.gate_only ? "gate" : "an ablation sidecar's gate") : `cuts ${sidecar.attn_layers} attention + ${sidecar.mlp_layers} MLP layers`,
      ...(!conditional && sidecar.gated ? ["gated"] : []),
    ].join(" · ");
  return (
    <FieldShell
      form={form}
      label={conditional ? "Gate" : "Ablation sidecar"}
      flag={flag}
      help={conditional ? "The small file that decides which conversations use the adapter above: it reads each user message and gives a score. A gate file, or an ablation sidecar that holds a gate (its cut is not used). None by default." : "An ablation sidecar's .safetensors file: a direction (such as refusal) removed from the attention and MLP outputs of the layers it lists, at the strength it gives each. The artifact is unchanged. None by default. docs/ablate.md"}
      usage={conditional ? "Prefer a gate fitted on this artifact. When it selects a conversation, the prompt is processed again with the adapter before any reply is sent, so that first answer takes longer to start." : "A sidecar is fitted to one artifact's activations: one fitted on another conversion of the same model may load (the geometry matches) but was not measured there, so prefer one fitted on this artifact. The start refuses a malformed sidecar, and the lossless route."}
    >
      <div className="flex gap-2">
        <Select
          value={value}
          onValueChange={(next) => {
            setTyping(next === OTHER_SIDECAR);
            if (next !== OTHER_SIDECAR) set(next === UNSET ? null : next);
          }}
        >
          <SelectTrigger aria-label={conditional ? "Gate" : "Ablation sidecar"}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={UNSET}>None</SelectItem>
            {fits.map((sidecar) => (
              <SelectItem key={sidecar.key} value={sidecar.path}>
                {label(sidecar)}
              </SelectItem>
            ))}
            <SelectItem value={OTHER_SIDECAR}>{conditional ? "A gate file elsewhere…" : "A sidecar file elsewhere…"}</SelectItem>
          </SelectContent>
        </Select>
        <BrowseButton
          value={current}
          title={conditional ? "Gate" : "Ablation sidecar"}
          description={`The ${conditional ? "gate" : "sidecar"}'s .safetensors file, on the computer running the launcher.`}
          files={{ extensions: [".safetensors"] }}
          onSelect={(path) => {
            setTyping(false);
            set(path);
          }}
        />
      </div>
      {other ? (
        <CommitInput
          value={listed ? "" : current}
          onCommit={(text) => set(text.length > 0 ? text : null)}
          placeholder={`The ${conditional ? "gate" : "sidecar"}'s .safetensors file`}
          mono
          path
          ariaLabel={conditional ? "Gate path" : "Ablation sidecar path"}
        />
      ) : null}
      {listed && !listed.fitted_models.includes(model.key) ? (
        <div className="flex items-center gap-1.5 text-xs text-warning">
          <TriangleAlert className="size-3.5 shrink-0" />
          <span>
            This {conditional ? "gate" : "sidecar"} was fitted on {listed.fitted_artifact ?? "another artifact"}: its {conditional ? "gate" : "cut"} has not been measured on this artifact.
          </span>
        </div>
      ) : null}
      {fits.length === 0 ? (
        <div className="text-xs text-muted-foreground">
          {conditional ? "No gate for this model in your folders." : "No sidecar for this model in your folders."}{" "}
          {conditional ? (
            <Link to={`/ablation?model=${encodeURIComponent(configId)}`} className="font-medium text-foreground underline-offset-4 hover:underline">
              Set up dynamic LoRA step by step
            </Link>
          ) : null}
        </div>
      ) : null}
    </FieldShell>
  );
}

function HelpDrawer({
  open,
  onOpenChange,
  options,
  form,
  onInsert,
  error,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  options: ServeOption[];
  form: FormContext;
  onInsert: (option: ServeOption) => void;
  error: string | null;
}) {
  const [query, setQuery] = useState("");
  const groups = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const map = new Map<string, ServeOption[]>();
    for (const option of options) {
      if (
        needle.length > 0 &&
        !option.flag.toLowerCase().includes(needle) &&
        !option.description.toLowerCase().includes(needle)
      ) {
        continue;
      }
      const list = map.get(option.section) ?? [];
      list.push(option);
      map.set(option.section, list);
    }
    return [...map.entries()];
  }, [options, query]);

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent side="right" className="w-[min(40rem,calc(100vw-1rem))] gap-0 p-0">
        <SheetHeader className="border-b">
          <SheetTitle>infernix-serve options</SheetTitle>
          <SheetDescription>From the server's own --help. Add inserts an option into the launch parameters.</SheetDescription>
          <div className="relative mt-2">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
            <Input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search options" className="pl-8" />
          </div>
        </SheetHeader>
        <div className="min-h-0 flex-1 overflow-y-auto p-4">
          {error ? <div className="text-sm text-critical">{error}</div> : null}
          {groups.length === 0 && !error ? <div className="text-sm text-muted-foreground">No option matches.</div> : null}
          {groups.map(([section, list]) => (
            <div key={section} className="mb-5">
              <div className="mb-2 text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">{section}</div>
              <ul className="flex flex-col divide-y rounded-lg border">
                {list.map((option) => {
                  const used = hasFlag(form.args, option.flag, form.takesValue);
                  return (
                    <li key={option.flag} className="flex gap-3 px-3 py-2.5">
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <code className="font-mono text-xs font-semibold">{option.flag}</code>
                          {option.arg ? <code className="font-mono text-xs text-muted-foreground">{option.arg}</code> : null}
                          {used ? <Badge variant="accent">in use</Badge> : null}
                          {FORM_FLAGS.has(option.flag) ? <Badge variant="muted">in the form</Badge> : null}
                        </div>
                        <p className="mt-1 text-xs leading-relaxed whitespace-pre-line text-muted-foreground">{option.description}</p>
                      </div>
                      <div className="shrink-0">
                        {used ? (
                          <Button
                            size="xs"
                            variant="ghost"
                            onClick={() => form.setArgs(setFlag(form.args, option.flag, null, form.takesValue))}
                          >
                            Remove
                          </Button>
                        ) : (
                          <Button size="xs" variant="outline" onClick={() => onInsert(option)}>
                            Add
                          </Button>
                        )}
                      </div>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </div>
      </SheetContent>
    </Sheet>
  );
}

/** The artifact's configurations as tabs; switching opens that configuration's page. */
function ConfigTabs({
  model,
  current,
  onSelect,
  onNew,
}: {
  model: ModelArtifact;
  current: string;
  onSelect: (configId: string) => void;
  onNew: () => void;
}) {
  const instance = useLive((live) => live.instance);
  const live = liveInstance(instance);
  return (
    <div className="flex min-w-0 flex-wrap items-center gap-2 border-t px-5 pt-4">
      <span className="text-[11px] font-medium tracking-wide text-muted-foreground uppercase">Configurations</span>
      <Tabs value={current} onValueChange={onSelect} className="min-w-0">
        <TabsList className="h-8">
          {model.configs.map((item) => (
            <TabsTrigger key={item.id} value={item.id} title={`Model id ${item.alias}`} className="max-w-56 text-xs">
              {live && live.model_key === item.id ? <StateDot state={live.state} /> : null}
              <span className="truncate">{item.name}</span>
            </TabsTrigger>
          ))}
        </TabsList>
      </Tabs>
      <Button size="xs" variant="ghost" onClick={onNew}>
        <Plus />
        New configuration
      </Button>
    </div>
  );
}

export function ModelConfigurePage() {
  // The route parameter is a configuration id.
  const { key: id = "" } = useParams();
  const navigate = useNavigate();
  const { data: library, isLoading: libraryLoading } = useLibrary();
  const { data: settings } = useSettings();
  const serveOptions = useServeOptions();
  const optionMap = useOptionMap();
  const takesValue = useTakesValue();
  const instance = useLive((live) => live.instance);
  const { load, dialog, pending: loading } = useLoadModel();
  const sections = useOpenSections();

  const model = findModel(library, id);
  const configQuery = useQuery({
    queryKey: ["config", id],
    queryFn: () => api.modelConfig(id),
    enabled: id.length > 0,
  });
  // The query's and the library's copies of this configuration; the newest wins.
  const config = freshestConfig(configQuery.data, findConfig(library, id)?.config);

  const [draft, setDraft] = useState<Draft | null>(null);
  const dirtyRef = useRef(false);
  // The saved copy the draft was taken from: what a save compares with, so it sends only what this page changed.
  const baselineRef = useRef<ModelConfig | null>(null);
  // What was typed into the parameters box since it was last read, or null (parameterBox).
  const [text, setText] = useState<string | null>(null);
  const textEditingRef = useRef(false);
  textEditingRef.current = text !== null;
  const [helpOpen, setHelpOpen] = useState(false);
  const [confirmReset, setConfirmReset] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [creating, setCreating] = useState<"duplicate" | "new" | null>(null);
  const [importing, setImporting] = useState(false);
  const textRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    setDraft(null);
    baselineRef.current = null;
    setText(null);
    setTextError(null);
  }, [id]);

  // A copy saved elsewhere (another tab, a phone) replaces a draft that holds no edits of this page.
  useEffect(() => {
    if (!config) return;
    if (draftRef.current === null || !dirtyRef.current) baselineRef.current = config;
    setDraft((old) => (old === null || !dirtyRef.current ? fromConfig(config) : old));
  }, [config]);

  // Edits are what differs from the copy the draft was taken from, not from one that has just arrived. Text still being
  // typed in the parameters box is an edit before the box is left.
  const box = parameterBox(text, draft?.args ?? [], takesValue);
  const typed = box.parsed;
  const textDirty = typed !== null && (typed.error !== null || !sameArgs(typed.args, draft?.args ?? []));
  const dirty = draft !== null && config !== null && (textDirty || draftDiffers(draft, baselineRef.current ?? config));
  dirtyRef.current = dirty;
  // The latest draft, for a save that finishes after more edits.
  const draftRef = useRef<Draft | null>(null);
  draftRef.current = draft;
  const [textError, setTextError] = useState<string | null>(null);
  const envCaseless = envNamesCaseless(useLive((live) => live.launcher?.system.os));

  const args = draft?.args ?? [];
  const setArgs = (next: string[]) => setDraft((old) => (old ? { ...old, args: next } : old));
  // A control's change takes what depends on the drafting fields with it (the menus settle their own).
  const setControlArgs = (next: string[]) => setArgs(model ? settleChange(args, next, { model, takesValue }) : next);
  const form: FormContext = { args, setArgs: setControlArgs, takesValue, defaultArgs: config?.default_args ?? [] };
  const available = (flag: string) => optionMap === null || optionMap.has(flag);

  const { goTo, dialog: leaveDialog } = useLeaveGuard(
    dirtyRef,
    `Your edits to ${config?.name ?? "this configuration"} are not saved. Save them first to keep them.`,
  );

  const debouncedArgs = useDebounced(args, 300);
  // The environment goes into the preview too (the launcher renders it), keyed by its text: an array would be a new
  // value on every render.
  // Only rows the launcher accepts (it refuses a row without a name, or with a space in it, while one is being typed).
  const draftEnv = draft?.env ?? [];
  const envKey = JSON.stringify(cleanEnv(draftEnv.filter((row, index) => row.name.trim().length > 0 && envRowProblem(draftEnv, index, envCaseless) === null)));
  const debouncedEnvKey = useDebounced(envKey, 300);
  const preview = useQuery({
    queryKey: ["preview", id, debouncedArgs, debouncedEnvKey],
    queryFn: () => api.preview(id, debouncedArgs, JSON.parse(debouncedEnvKey) as EnvVar[]),
    enabled: draft !== null && config !== null,
    placeholderData: keepPreviousData,
    staleTime: 10_000,
  });
  // The preview shown is the command of this configuration with the parameters and variables on screen now (not one
  // kept from the previous configuration or from before the latest edit).
  const previewCurrent = !preview.isPlaceholderData && debouncedArgs === args && debouncedEnvKey === envKey;

  const save = useSaveConfig();
  const reset = useResetConfig();
  const remove = useDeleteConfig();
  const downloadScript = useDownloadScript();
  const setDefault = useMutation({
    mutationFn: (value: string | null) => api.saveSettings({ default_model: value }),
  });
  const restart = useRestartModel();

  /** Takes a configuration the launcher answered as the new starting point of the draft. */
  const adopt = (saved: ModelConfig) => {
    dirtyRef.current = false;
    baselineRef.current = saved;
    setDraft(fromConfig(saved));
    setText(null);
  };

  if (!library && libraryLoading) {
    return (
      <div className="flex flex-col gap-4">
        <Skeleton className="h-28 rounded-xl" />
        <Skeleton className="h-96 rounded-xl" />
      </div>
    );
  }
  if (!model) {
    return (
      <EmptyState
        icon={TriangleAlert}
        title="Model not found"
        description="It is not in the library any more (moved, deleted, or its folder was removed)."
        actions={<Button onClick={() => navigate("/models")}>Back to models</Button>}
      />
    );
  }
  if (!config) {
    return (
      <EmptyState
        icon={TriangleAlert}
        title="Configuration not found"
        description={`${model.name} has no configuration with this id any more (it was deleted).`}
        actions={
          <>
            <Button onClick={() => navigate(configPath(model.key))}>Open its default configuration</Button>
            <Button variant="outline" onClick={() => navigate("/models")}>
              Back to models
            </Button>
          </>
        }
      />
    );
  }

  const live = liveInstance(instance);
  const loadedHere = live !== null && live.model_key === config.id && (live.state === "ready" || live.state === "starting");
  const sibling =
    live !== null && live.model_key !== config.id
      ? (model.configs.find((item) => item.id === live.model_key) ?? null)
      : null;
  const isDefault = settings?.default_model === config.id;
  // The line shown: the latest preview (marked as updating while it is not the current one), else the arguments alone.
  const commandLine = preview.data ? preview.data.command_line : argsToCommandLine(args);

  // The sections this model and this infernix-serve have options for, with how many each sets.
  // What this model takes is the launcher's table (option_support), the same one its launches apply.
  const shown = (flag: string) => available(flag) && !model.option_support.unsupported.includes(flag);
  const formSections = FORM_SECTIONS.map((section) => {
      const controls = section.controls.filter((control) => shown(control.flag)).map((control) => {
        const own = controlFor(control, model.model_type, model.option_support.weight_sets[0]);
        if (own.kind !== "select") return own;
        if (own.flag === "--weights") {
          return { ...own, options: own.options.filter((option) => model.option_support.weight_sets.includes(option.value)) };
        }
        if (own.flag === "--kv-dtype" && !model.option_support.fp8_blocked) {
          return { ...own, options: own.options.filter((option) => option.value !== "fp8-blocked") };
        }
        return own;
      });
      const fields = (section.fields ?? []).filter(shown);
      const flags = [...fields, ...controls.map((control) => control.flag)];
      return { section, controls, fields, setCount: flags.filter((flag) => hasFlag(args, flag, takesValue)).length };
    })
    .filter((entry) => entry.controls.length + entry.fields.length > 0);
  const sectionIds = ["serving", ...formSections.map((entry) => entry.section.id), "environment"];
  const envCount = (draft?.env ?? []).filter((row) => row.name.trim().length > 0).length;
  const textValue = box.text;
  // The box holds text that cannot be read: the draft behind it still has the earlier parameters, so checks wait.
  const textProblem = typed?.error ?? null;

  const onSave = (then?: "load" | "restart") => {
    if (!draft) return;
    // What the box shows is what is saved and started: text still being edited is read now, and one that cannot be
    // read stops the action (the draft behind it holds the earlier parameters).
    let submitted = draft;
    if (typed !== null) {
      const parsed = typed;
      if (parsed.error !== null) {
        setTextError(parsed.error);
        toast.error(`Launch parameters: ${parsed.error}`);
        return;
      }
      if (!sameArgs(parsed.args, submitted.args)) submitted = { ...submitted, args: parsed.args };
      setDraft(submitted);
      setText(null);
    }
    const problem = envProblem(submitted.env, envCaseless);
    if (problem) {
      toast.error(`Environment variables: ${problem}`);
      return;
    }
    // Only what this page changed is sent: a field another tab saved meanwhile is not written back from an old copy.
    // (Compared with the copy the draft was taken from, not the latest one: a field another tab changed since is not
    // written back from this page's older copy.)
    const base = baselineRef.current ?? config;
    const patch: ModelConfigPatch = {};
    if (submitted.listed !== base.listed) patch.listed = submitted.listed;
    if (!sameArgs(submitted.args, base.args)) patch.args = submitted.args;
    if (!sameEnv(cleanEnv(submitted.env), base.env)) patch.env = cleanEnv(submitted.env);
    if (submitted.idle !== base.idle_unload_min) patch.idle_unload_min = submitted.idle;
    save.mutate(
      { id: config.id, patch },
      {
        onSuccess: (saved) => {
          // Edits typed while the save ran stay in the draft (they are compared with the saved copy, so they still
          // count as unsaved); an untouched draft takes the saved copy.
          // (Text typed in the parameters box is not in the draft until the box is left: it is not replaced either.)
          if (draftRef.current === submitted && !textEditingRef.current) adopt(saved);
          else {
            baselineRef.current = saved;
            // A field not touched since the save was sent takes the saved copy, which may carry another tab's change
            // to it: kept as it was, the next save would send the old value as an edit and undo that change.
            const rebased = draftRef.current;
            if (rebased !== null) setDraft(rebaseDraft(rebased, submitted, fromConfig(saved)));
          }
          if (then === "load") load(saved.id, saved.alias);
          else if (then === "restart") {
            // The model loaded may have changed (another browser) since this page asked: restart only this one.
            const now = liveInstance(getLive().instance);
            if (now !== null && now.model_key === saved.id) restart.restart(saved.id);
            else toast.warning("Saved. Another model is loaded now, so nothing was restarted.");
          } else toast.success("Saved");
        },
      },
    );
  };

  const onDownload = (shell: "cmd" | "sh") => {
    if (dirty) toast.info("The script holds the saved parameters; save first to include your changes.");
    downloadScript.mutate({ id: config.id, shell });
  };

  const copyCommand = async () => {
    if (!previewCurrent) {
      toast.info("The command is updating: copy it again in a moment");
      return;
    }
    if (await copyText(commandLine)) toast.success("Command copied");
    else toast.error("Copy failed: select the command below and copy it by hand");
  };

  const insertOption = (option: ServeOption) => {
    if (option.arg === null) {
      setArgs(setFlag(args, option.flag, true, takesValue));
      toast.success(`Added ${option.flag}`);
      return;
    }
    const base = argsToText(args, takesValue);
    const next = `${base}${base.length > 0 ? "\n" : ""}${option.flag} `;
    setText(next);
    setHelpOpen(false);
    window.setTimeout(() => {
      const area = textRef.current;
      if (area) {
        area.focus();
        area.setSelectionRange(next.length, next.length);
      }
    }, 50);
  };

  return (
    <div className="flex flex-col gap-5 pb-36 sm:pb-24">
      <div className="flex flex-col gap-4">
        <Button variant="ghost" size="sm" className="w-fit" onClick={() => goTo("/models")}>
          <ArrowLeft />
          Models
        </Button>
        <Card className="hero-glow gap-4 py-5">
          <div className="flex flex-col gap-4 px-5 lg:flex-row lg:items-start lg:justify-between">
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-1.5">
                <Badge variant="outline">{model.family_label}</Badge>
                {model.quantization ? <Badge variant="secondary">{quantizationLabel(model.quantization)}</Badge> : null}
                {!config.is_default ? (
                  <Badge variant="accent">named configuration</Badge>
                ) : config.customized ? (
                  <Badge variant="muted">custom settings</Badge>
                ) : (
                  <Badge variant="muted">defaults</Badge>
                )}
                {config.vision ? <Badge variant="muted">vision on</Badge> : null}
                {loadedHere && live ? <StateBadge state={live.state} /> : null}
              </div>
              <div className="mt-3 text-[11px] font-medium tracking-wide text-muted-foreground uppercase">Model id</div>
              <ModelIdEditor config={config} size="lg" className="mt-0.5" />
              <div className="mt-1 flex min-w-0 flex-wrap items-center gap-x-1.5 text-sm text-muted-foreground">
                <span className="truncate">{model.name}</span>
                <span aria-hidden="true">·</span>
                <span>configuration</span>
                <ConfigNameEditor model={model} config={config} textClassName="font-medium text-foreground" />
              </div>
            </div>
            <div className="flex flex-col gap-2 lg:items-end">
              <div className="flex flex-wrap items-center gap-2 lg:justify-end">
                <Button variant="outline" size="sm" onClick={() => setHelpOpen(true)}>
                  <BookOpen />
                  All options
                </Button>
                <Button variant="outline" size="sm" onClick={() => setCreating("duplicate")}>
                  <CopyPlus />
                  Duplicate
                </Button>
                <DropdownMenu>
                  <DropdownMenuTrigger asChild>
                    <Button variant="outline" size="icon-sm" aria-label="More actions">
                      <EllipsisVertical />
                    </Button>
                  </DropdownMenuTrigger>
                  <DropdownMenuContent align="end" className="w-64">
                    <DropdownMenuItem onSelect={() => setCreating("new")}>
                      <Plus />
                      New configuration…
                    </DropdownMenuItem>
                    <DropdownMenuItem onSelect={() => setImporting(true)}>
                      <FileInput />
                      Import launch script…
                    </DropdownMenuItem>
                    <DropdownMenuSeparator />
                    <DropdownMenuItem onSelect={() => void copyCommand()}>
                      <Copy />
                      Copy the command line
                    </DropdownMenuItem>
                    <DropdownMenuItem disabled={downloadScript.isPending} onSelect={() => onDownload("cmd")}>
                      <FileDown />
                      Download as .bat (Windows)
                    </DropdownMenuItem>
                    <DropdownMenuItem disabled={downloadScript.isPending} onSelect={() => onDownload("sh")}>
                      <FileDown />
                      Download as .sh
                    </DropdownMenuItem>
                    <DropdownMenuSeparator />
                    <DropdownMenuItem disabled={reset.isPending} onSelect={() => setConfirmReset(true)}>
                      <Undo2 />
                      Restore defaults…
                    </DropdownMenuItem>
                    {!config.is_default ? (
                      <DropdownMenuItem variant="destructive" onSelect={() => setConfirmDelete(true)}>
                        <Trash2 />
                        Delete this configuration…
                      </DropdownMenuItem>
                    ) : null}
                  </DropdownMenuContent>
                </DropdownMenu>
              </div>
            </div>
          </div>
          <ConfigTabs
            model={model}
            current={config.id}
            onSelect={(next) => {
              if (next !== config.id) goTo(configPath(next));
            }}
            onNew={() => setCreating("new")}
          />
          <div className="grid grid-cols-2 gap-x-6 gap-y-3 border-t px-5 pt-4 sm:grid-cols-3 xl:grid-cols-6">
            <Fact label="Size">{formatBytes(model.bytes)}</Fact>
            <Fact label="Native context">{formatContext(model.native_context)}</Fact>
            <Fact label="Layers · hidden">
              {model.num_layers} · {formatInt(model.hidden_size)}
            </Fact>
            <Fact label="Experts">{model.num_experts ? formatInt(model.num_experts) : "dense"}</Fact>
            <Fact label="Components">{model.components.join(", ")}</Fact>
            <Fact label="Recipe">{model.recipe ?? "—"}</Fact>
          </div>
          <div className="flex min-w-0 items-center gap-1.5 px-5 text-xs text-muted-foreground">
            <FileCode className="size-3.5 shrink-0" />
            <span className="truncate font-mono">{model.path}</span>
            <CopyButton text={model.path} size="icon-xs" toastMessage="Path copied" />
          </div>
        </Card>
      </div>

      {draft === null ? (
        <Skeleton className="h-96 rounded-xl" />
      ) : (
        <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,26rem)]">
          <div className="flex min-w-0 flex-col gap-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs text-muted-foreground">
                A section's badge counts the options this configuration sets in it.
              </span>
              <div className="flex shrink-0 items-center">
                <Button variant="ghost" size="xs" onClick={() => sections.setAll(sectionIds, true)}>
                  Expand all
                </Button>
                <Button variant="ghost" size="xs" onClick={() => sections.setAll(sectionIds, false)}>
                  Collapse all
                </Button>
              </div>
            </div>

            <Section
              icon={Plug}
              title="Serving"
              description="How coding tools see this configuration (its model id is the headline above) and when it unloads"
              open={sections.isOpen("serving", true)}
              onOpenChange={(open) => sections.setOpen("serving", open)}
            >
              <div className="flex items-center justify-between gap-3 py-2.5">
                <div>
                  <div className="text-sm font-medium">Listed for coding tools</div>
                  <div className="mt-0.5 text-xs text-muted-foreground">
                    Shows this configuration in /v1/models, the list coding tools read to offer models; a hidden model
                    still answers its id. Hide a configuration to keep the list short.
                  </div>
                </div>
                <Switch checked={draft.listed} onCheckedChange={(checked) => setDraft({ ...draft, listed: checked })} aria-label="Listed" />
              </div>
              <div className="flex items-center justify-between gap-3 py-2.5">
                <div>
                  <div className="text-sm font-medium">Default model</div>
                  <div className="mt-0.5 text-xs text-muted-foreground">
                    The model loaded for requests that name no known model while nothing is loaded, and at startup with
                    autoload. Set it on the configuration you use most. Applies at once.
                  </div>
                </div>
                <Switch
                  checked={isDefault}
                  disabled={setDefault.isPending}
                  onCheckedChange={(checked) => setDefault.mutate(checked ? config.id : null)}
                  aria-label="Default model"
                />
              </div>
              <IdleUnloadField
                key={config.id}
                value={draft.idle}
                globalMinutes={settings?.idle_unload_min ?? null}
                onChange={(idle) => setDraft({ ...draft, idle })}
              />
            </Section>

            {formSections.map(({ section, controls, fields, setCount }) => (
              <Section
                key={section.id}
                icon={section.icon}
                title={section.title}
                description={section.description}
                setCount={setCount}
                open={sections.isOpen(section.id, section.startsOpen ?? false)}
                onOpenChange={(open) => sections.setOpen(section.id, open)}
              >
                {fields.includes("--max-context") ? <ContextField model={model} form={form} /> : null}
                {fields.includes("--max-concurrency") ? <ConcurrencyField form={form} /> : null}
                {fields.includes("--spec") && library ? (
                  <SpecField model={model} form={form} library={library} specArg={optionMap?.get("--spec")} />
                ) : null}
                {fields.includes("--draft-model") && model.accepts_draft_model && library ? (
                  <DrafterField model={model} form={form} library={library} />
                ) : null}
                {fields.includes("--ngram-volume") && library ? <NgramVolumeField model={model} form={form} library={library} /> : null}
                {fields.includes("--lora") && library ? <AdapterField model={model} form={form} library={library} /> : null}
                {fields.includes("--dynamic-lora") && library ? <AdapterField conditional model={model} form={form} library={library} /> : null}
                {fields.includes("--ablation-gate") && library ? <SidecarField conditional model={model} configId={config.id} form={form} library={library} /> : null}
                {fields.includes("--ablate") && library ? <SidecarField model={model} configId={config.id} form={form} library={library} /> : null}
                <Controls controls={controls} form={form} />
              </Section>
            ))}

            <Section
              icon={Variable}
              title="Environment variables"
              description="Set for infernix-serve when this configuration starts, besides the launcher's own: switches the form has no option for"
              setCount={envCount}
              open={sections.isOpen("environment", false)}
              onOpenChange={(open) => sections.setOpen("environment", open)}
            >
              <EnvEditor env={draft.env} onChange={(env) => setDraft({ ...draft, env })} />
            </Section>
          </div>

          <div className="min-w-0">
            <div className="flex flex-col gap-4 xl:sticky xl:top-20">
              <Card className="gap-3">
                <CardHeader>
                  <CardTitle>Launch parameters</CardTitle>
                  <CardDescription>
                    One option per line. Edit freely: the form follows when you leave the box. The artifact path and the
                    launcher's own flags are added at launch.
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  <Textarea
                    ref={textRef}
                    value={textValue}
                    spellCheck={false}
                    rows={Math.min(22, Math.max(8, textValue.split("\n").length + 1))}
                    className="font-mono text-xs leading-5"
                    onChange={(event) => {
                      setText(event.target.value);
                      setTextError(null);
                    }}
                    onBlur={() => {
                      if (typed === null) return; // nothing was typed: nothing to write
                      // A quote left open would swallow the lines after it: the text stays for the user to fix.
                      const parsed = typed;
                      if (parsed.error !== null) {
                        setTextError(parsed.error);
                        return;
                      }
                      setArgs(parsed.args);
                      setText(null);
                    }}
                    aria-invalid={textError !== null}
                    aria-label="Launch parameters"
                  />
                  {textError !== null ? <div className="mt-2 text-xs text-critical">{textError}</div> : null}
                </CardContent>
              </Card>

              <FitCard
                key={config.id}
                configId={config.id}
                args={args}
                env={draft.env}
                takesValue={takesValue}
                blocked={textProblem}
                onSetArgs={(next) => {
                  setArgs(next);
                  setText(null);
                }}
              />

              <Card className="gap-3">
                <CardHeader>
                  <CardTitle>Command</CardTitle>
                  <CardDescription>What the launcher runs{preview.isFetching || !previewCurrent ? " (updating…)" : ""}</CardDescription>
                  <CardAction>
                    {previewCurrent ? <CopyButton text={commandLine} size="icon-sm" toastMessage="Command copied" /> : null}
                  </CardAction>
                </CardHeader>
                <CardContent className="flex flex-col gap-3">
                  <pre className={cn("max-h-56 overflow-auto rounded-lg border bg-muted/40 p-3 font-mono text-[11px] leading-5 break-all whitespace-pre-wrap", !previewCurrent && "opacity-60")}>
                    {commandLine}
                  </pre>
                  {preview.data && preview.data.managed.length > 0 ? (
                    <div className="text-xs text-muted-foreground">
                      Set by the launcher:{" "}
                      {preview.data.managed.map((flag) => (
                        <code key={flag} className="mr-1.5 font-mono">
                          {flag}
                        </code>
                      ))}
                    </div>
                  ) : null}
                  {draft.env.some((row) => row.name.trim().length > 0) ? (
                    <div className="text-xs text-muted-foreground">
                      With{" "}
                      {cleanEnv(draft.env)
                        .filter((row) => row.name.length > 0)
                        .map((row) => (
                          <code key={row.name} className="mr-1.5 font-mono">
                            {row.name}
                          </code>
                        ))}
                      in its environment.
                    </div>
                  ) : null}
                  {preview.data && preview.data.warnings.length > 0 ? (
                    <Alert variant="warning">
                      <TriangleAlert />
                      <AlertTitle>Check before launching</AlertTitle>
                      <AlertDescription>
                        <ul className="flex flex-col gap-1 text-xs">
                          {preview.data.warnings.map((warning) => (
                            <li key={warning}>{warning}</li>
                          ))}
                        </ul>
                      </AlertDescription>
                    </Alert>
                  ) : null}
                  {preview.isError ? <div className="text-xs text-critical">Preview unavailable.</div> : null}
                </CardContent>
              </Card>
            </div>
          </div>
        </div>
      )}

      {/* Save bar: always reachable, highlighted when there are unsaved changes. */}
      {/* Starts after the sidebar: the icon rail below lg, the full sidebar from lg (AppShell). */}
      <div className="fixed inset-x-0 bottom-0 z-20 border-t bg-background/90 backdrop-blur-md md:left-16 lg:left-60">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center gap-2 px-3 py-3 md:px-6">
          <span className={cn("text-sm", dirty ? "font-medium text-foreground" : "text-muted-foreground")}>
            {dirty ? "Unsaved changes" : "All changes saved"}
          </span>
          <Separator orientation="vertical" className="mx-1 hidden h-5 sm:block" />
          <span className={cn("hidden min-w-0 truncate text-xs text-muted-foreground sm:inline", model.missing_files.length > 0 && "text-critical")}>
            {model.missing_files.length > 0
              ? `It cannot load: ${model.missing_files.length} file${model.missing_files.length === 1 ? " is" : "s are"} missing or incomplete (${model.missing_files.slice(0, 2).join(", ")}${model.missing_files.length > 2 ? ", …" : ""})`
              : loadedHere
              ? "This configuration is loaded: restart it to apply changes."
              : sibling
                ? `${sibling.name} of this model is loaded: Save and load switches to ${config.name}.`
                : "Saved settings apply at the next load."}
          </span>
          <div className="ml-auto flex flex-wrap items-center gap-2 max-sm:[&>button]:px-2 max-sm:[&>button]:text-xs">
            <Button
              variant="ghost"
              size="sm"
              disabled={!dirty}
              onClick={() => {
                dirtyRef.current = false;
                baselineRef.current = config;
                setDraft(fromConfig(config));
                setText(null);
              }}
            >
              Discard
            </Button>
            <Button variant="outline" size="sm" disabled={!dirty || save.isPending} onClick={() => onSave()}>
              <Save />
              Save
            </Button>
            {loadedHere ? (
              <Button size="sm" disabled={save.isPending || restart.pending} onClick={() => onSave("restart")}>
                <RotateCw />
                Save and restart
              </Button>
            ) : (
              <Button
                size="sm"
                disabled={save.isPending || loading || model.missing_files.length > 0}
                onClick={() => onSave("load")}
              >
                <Play />
                Save and load
              </Button>
            )}
          </div>
        </div>
      </div>

      <HelpDrawer
        open={helpOpen}
        onOpenChange={setHelpOpen}
        options={serveOptions.data?.options ?? []}
        form={form}
        onInsert={insertOption}
        error={
          serveOptions.data && !serveOptions.data.found
            ? serveOptions.data.error ?? "infernix-serve was not found; set its path under Settings."
            : serveOptions.isError
              ? "The option list is unavailable."
              : null
        }
      />
      <ConfirmDialog
        open={confirmReset}
        onOpenChange={setConfirmReset}
        title="Restore the default configuration?"
        description={
          config.is_default
            ? "The launch parameters, environment variables, idle unload, model id and listing return to the defaults the launcher computes for this artifact (with the drafter and n-gram volume found now). Your changes are lost."
            : `The launch parameters, environment variables, idle unload and listing of ${config.name} return to the defaults the launcher computes for this artifact (with the drafter and n-gram volume found now); it keeps its name and model id. Your changes are lost.`
        }
        confirmLabel="Restore defaults"
        destructive
        onConfirm={() =>
          reset.mutate(config.id, {
            onSuccess: (saved) => {
              adopt(saved);
              toast.success("Restored the defaults");
            },
          })
        }
      />
      <ConfirmDialog
        open={confirmDelete}
        onOpenChange={setConfirmDelete}
        title={`Delete the configuration ${config.name}?`}
        description={
          <span>
            Its model id <span className="font-mono text-foreground">{config.alias}</span> goes: requests naming it no
            longer find it. {model.name} and its other configurations stay.
            {loadedHere ? " It is loaded now." : ""}
          </span>
        }
        confirmLabel="Delete configuration"
        destructive
        onConfirm={() => {
          const name = config.name;
          remove.mutate(config.id, {
            onSuccess: () => {
              toast.success(`Deleted the configuration ${name}`);
              dirtyRef.current = false;
              navigate(configPath(model.key), { replace: true });
            },
          });
        }}
      />
      {leaveDialog}
      {restart.dialog}
      <NewConfigDialog
        open={creating !== null}
        onOpenChange={(open) => {
          if (!open) setCreating(null);
        }}
        model={model}
        from={creating === "duplicate" ? config.id : null}
        unsaved={creating === "duplicate" && dirty ? { args: draft?.args ?? [], env: cleanEnv(draft?.env ?? []), idle: draft?.idle ?? null, listed: draft?.listed ?? config.listed } : null}
        onCreated={(created, carriedUnsaved) => {
          toast.success(`Created ${created.name} (model id ${created.alias})`);
          if (carriedUnsaved || !dirty) {
            dirtyRef.current = false;
            navigate(configPath(created.id));
          } else {
            goTo(configPath(created.id));
          }
        }}
      />
      <ImportScriptDialog
        open={importing}
        onOpenChange={setImporting}
        preferConfigId={config.id}
        onApplied={(saved, created) => {
          if (created || saved.id !== config.id) return;
          if (!dirtyRef.current) {
            adopt(saved);
            return;
          }
          // The script's parameters and environment replace the page's; its other unsaved edits stay.
          const fresh = fromConfig(saved);
          baselineRef.current = saved;
          setText(null);
          setDraft((old) => (old ? { ...old, args: fresh.args, env: fresh.env } : fresh));
        }}
      />
      {dialog}
    </div>
  );
}
