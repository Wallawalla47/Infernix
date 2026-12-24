// The controls of the structured launch-parameter form. Each reads and writes one flag of the args
// array, which stays the single source of truth (unknown flags pass through untouched). The
// options themselves, grouped into the form's sections, are in options.ts.

import { useEffect, useRef, useState, type ReactNode } from "react";
import { CircleHelp } from "lucide-react";

import { BrowseButton } from "@/components/PathPicker";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Hint } from "@/components/ui/tooltip";
import { getFlag, getFlagValues, rangeProblem, setExcluding, setFlagValues, type TakesValue } from "@/lib/args";
import { typedValue, type AutoRule } from "@/lib/speculation";
import { baseName, cleanPath, cn } from "@/lib/utils";

export const UNSET = "__unset__";

interface Base {
  flag: string;
  label: string;
  /** What the option does and what it changes (its default included): 1-3 short sentences. */
  help: string;
  /** How and when to use it: when to turn it on or change it, the trade-off, the recommended value, or that it is
   * for debugging or qualification and should stay unset. Shown under `help` in the tooltip. */
  usage?: string;
  /** A less common option: listed under the section's "More options" (open while one is set). */
  more?: boolean;
  /** Options the server refuses beside this one, or a switch's opposites: setting it clears them. */
  excludes?: string[];
}

export type Control =
  | (Base & { kind: "switch" })
  | (Base & { kind: "number"; placeholder?: string; min?: number; max?: number; step?: number })
  /** `path`: the value is a file the server reads ("file"), a file it writes ("new-file") or a folder: committed
   * through cleanPath (a pasted "Copy as path" loses its quotes), with Browse beside the box. */
  | (Base & { kind: "text"; placeholder?: string; mono?: boolean; wide?: boolean; path?: "file" | "new-file" | "folder" })
  | (Base & { kind: "select"; options: { value: string; label: string }[]; unsetLabel: string })
  /** "auto" or a number. `rule`: which of them the other parameters allow now. */
  | (Base & {
      kind: "auto";
      placeholder?: string;
      min?: number;
      max?: number;
      autoDefault?: boolean;
      rule?: (args: readonly string[], takesValue: TakesValue) => AutoRule;
    })
  /** A repeatable option: names separated by spaces or commas, written once per name. */
  | (Base & { kind: "list"; placeholder?: string });

export interface FormContext {
  args: string[];
  setArgs: (args: string[]) => void;
  takesValue: TakesValue;
  /** The model's default configuration (its default_args): what a flag's tooltip names beside the server's default. */
  defaultArgs: string[];
}

/** What the model's default configuration sets `flag` to ("on" for a switch, a file's name for a path), or null when
 * it leaves the flag unset, so the server's default (each control's `help` states it) applies. */
export function configDefault(form: FormContext, flag: string): string | null {
  const value = getFlag(form.defaultArgs, flag, form.takesValue);
  if (value === undefined) return null;
  if (value === true) return "on";
  return /[\\/]/.test(value) ? baseName(value) : value;
}

/** The tooltip's line for configDefault: shown only where the model's default configuration sets the flag. */
export function ConfigDefaultNote({ value }: { value: string | null }) {
  if (value === null) return null;
  return (
    <span className="mt-1.5 block">
      <span className="font-medium text-foreground">This model's default configuration: </span>
      <span className="font-mono text-[11px]">{value}</span>
    </span>
  );
}

function Row({
  label,
  help,
  usage,
  flag,
  form,
  children,
  wide = false,
}: {
  label: string;
  help: string;
  usage?: string;
  flag: string;
  form: FormContext;
  children: ReactNode;
  wide?: boolean;
}) {
  const configured = configDefault(form, flag);
  const spoken = [help, configured !== null ? `This model's default configuration: ${configured}.` : "", usage ? `When to use: ${usage}` : ""]
    .filter((part) => part.length > 0)
    .join(" ");
  return (
    <div className={cn("flex gap-3 py-2.5", wide ? "flex-col" : "flex-col sm:flex-row sm:items-center sm:justify-between")}>
      <div className="min-w-0 sm:max-w-[58%]">
        <div className="flex items-center gap-1.5 text-sm font-medium">
          {label}
          <Hint
            label={
              <span className="block max-w-sm leading-relaxed">
                {help}
                <ConfigDefaultNote value={configured} />
                {usage ? (
                  <span className="mt-1.5 block text-muted-foreground">
                    <span className="font-medium text-foreground">When to use: </span>
                    {usage}
                  </span>
                ) : null}
              </span>
            }
          >
            <CircleHelp
              className="size-3.5 cursor-help text-muted-foreground/70"
              aria-label={spoken}
            />
          </Hint>
        </div>
        <code className="mt-0.5 block font-mono text-[11px] text-muted-foreground">{flag}</code>
      </div>
      <div className={cn("min-w-0", wide ? "w-full" : "sm:w-60 sm:shrink-0")}>{children}</div>
    </div>
  );
}

/** A text box that commits its value on blur or Enter, so typing does not rewrite args per key. `onCommit`
 * returns false when it ignores the text, or a promise that rejects when the save is refused: the box then shows
 * the saved value again (an unchanged value prop would not reset it). Text equal to the value, or already being
 * committed (Enter, then blur), is not committed again. A `path` box commits its text through cleanPath. */
export function CommitInput({
  value,
  onCommit,
  placeholder,
  mono = false,
  path = false,
  type = "text",
  min,
  max,
  step,
  className,
  ariaLabel,
  disabled = false,
}: {
  value: string;
  onCommit: (value: string) => unknown;
  placeholder?: string;
  mono?: boolean;
  path?: boolean;
  type?: "text" | "number";
  min?: number;
  max?: number;
  step?: number;
  className?: string;
  ariaLabel?: string;
  disabled?: boolean;
}) {
  const [local, setLocal] = useState(value);
  useEffect(() => setLocal(value), [value]);
  const latest = useRef(value);
  latest.current = value;
  // What the box holds now: a refused commit puts the saved value back only if nothing was typed since it began.
  const typed = useRef(local);
  typed.current = local;
  const committing = useRef<string | null>(null);
  const commit = () => {
    const text = path ? cleanPath(local) : local.trim();
    if (text === value) {
      if (local !== value) setLocal(value);
      return;
    }
    if (text === committing.current) return;
    committing.current = text;
    const sent = local;
    const settle = (accepted: boolean) => {
      committing.current = null;
      if (!accepted && typed.current === sent) setLocal(latest.current);
    };
    let result: unknown;
    try {
      result = onCommit(text);
    } catch {
      settle(false);
      return;
    }
    if (result === false) {
      settle(false);
    } else if (result instanceof Promise) {
      result.then(
        () => settle(true),
        () => settle(false),
      );
    } else {
      settle(true);
    }
  };
  return (
    <Input
      value={local}
      type={type}
      min={min}
      max={max}
      step={step}
      disabled={disabled}
      placeholder={placeholder}
      aria-label={ariaLabel}
      spellCheck={false}
      className={cn(mono && "font-mono text-xs", className)}
      onChange={(event) => setLocal(event.target.value)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          commit();
        }
      }}
    />
  );
}

/** A number outside its option's limits, typed or saved: said here, before a load fails on it. */
function RangeNote({ value, min, max }: { value: string; min?: number; max?: number }) {
  const problem = rangeProblem(value, min, max);
  return problem === null ? null : <div className="mt-1 text-xs text-warning">{problem}</div>;
}

export function ControlField({ control, form }: { control: Control; form: FormContext }) {
  const { args, setArgs, takesValue } = form;
  const current = getFlag(args, control.flag, takesValue);
  const set = (value: string | boolean | null) => setArgs(setExcluding(args, control.flag, value, control.excludes ?? [], takesValue));

  switch (control.kind) {
    case "switch":
      return (
        <Row label={control.label} help={control.help} usage={control.usage} flag={control.flag} form={form}>
          <div className="flex sm:justify-end">
            <Switch
              checked={current !== undefined}
              onCheckedChange={set}
              aria-label={control.label}
            />
          </div>
        </Row>
      );
    case "number":
      return (
        <Row label={control.label} help={control.help} usage={control.usage} flag={control.flag} form={form}>
          <CommitInput
            type="number"
            value={typeof current === "string" ? current : ""}
            placeholder={control.placeholder ?? "default"}
            min={control.min}
            max={control.max}
            step={control.step}
            ariaLabel={control.label}
            onCommit={(value) => set(value.length > 0 ? value : null)}
          />
          <RangeNote value={typeof current === "string" ? current : ""} min={control.min} max={control.max} />
        </Row>
      );
    case "text": {
      const text = typeof current === "string" ? current : "";
      const box = (
        <CommitInput
          value={text}
          placeholder={control.placeholder ?? "unset"}
          mono={control.mono}
          path={control.path !== undefined}
          ariaLabel={control.label}
          onCommit={(value) => set(value.length > 0 ? value : null)}
        />
      );
      return (
        <Row label={control.label} help={control.help} usage={control.usage} flag={control.flag} form={form} wide={control.wide}>
          {control.path ? (
            <div className="flex gap-2">
              {box}
              <BrowseButton
                value={text}
                title={control.label}
                files={control.path === "folder" ? undefined : { newFile: control.path === "new-file" }}
                onSelect={(path) => set(path)}
              />
            </div>
          ) : (
            box
          )}
        </Row>
      );
    }
    case "select": {
      const value = typeof current === "string" ? current : UNSET;
      const known = control.options.some((option) => option.value === value);
      return (
        <Row label={control.label} help={control.help} usage={control.usage} flag={control.flag} form={form}>
          <Select value={value} onValueChange={(next) => set(next === UNSET ? null : next)}>
            <SelectTrigger aria-label={control.label}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={UNSET}>{control.unsetLabel}</SelectItem>
              {control.options.map((option) => (
                <SelectItem key={option.value} value={option.value}>
                  {option.label}
                </SelectItem>
              ))}
              {!known && value !== UNSET ? <SelectItem value={value}>{value}</SelectItem> : null}
            </SelectContent>
          </Select>
        </Row>
      );
    }
    case "list": {
      const values = getFlagValues(args, control.flag, takesValue);
      return (
        <Row label={control.label} help={control.help} usage={control.usage} flag={control.flag} form={form} wide>
          <CommitInput
            value={values.join(" ")}
            placeholder={control.placeholder ?? "none"}
            mono
            ariaLabel={control.label}
            onCommit={(value) =>
              setArgs(setFlagValues(args, control.flag, value.split(/[\s,]+/).filter((name) => name.length > 0), takesValue))
            }
          />
        </Row>
      );
    }
    case "auto": {
      const text = typeof current === "string" ? current : "";
      const isAuto = text === "auto";
      const rule = control.rule?.(args, takesValue);
      const cleared = rule?.cleared ?? null;
      return (
        <Row label={control.label} help={control.help} usage={control.usage} flag={control.flag} form={form}>
          <div className="flex items-center gap-2">
            <CommitInput
              value={isAuto ? "" : text}
              placeholder={isAuto ? "auto" : (control.placeholder ?? "default")}
              ariaLabel={control.label}
              className={cn(isAuto && "opacity-60")}
              // A number already there can still be cleared.
              disabled={rule !== undefined && !rule.numbers && (isAuto || text.length === 0)}
              onCommit={(value) => {
                const next = typedValue(rule, value, isAuto);
                return next === undefined ? false : set(next);
              }}
            />
            <label className="flex shrink-0 items-center gap-1.5 text-xs text-muted-foreground">
              <Switch
                checked={isAuto}
                // Off would leave nothing the server takes: a number in the box replaces auto.
                disabled={rule !== undefined && (isAuto ? cleared === "auto" : !rule.auto)}
                onCheckedChange={(checked) => set(checked ? "auto" : cleared)}
                aria-label={`${control.label}: auto`}
              />
              auto
            </label>
          </div>
          <RangeNote value={text} min={control.min} max={control.max} />
          {rule?.note ? <div className="mt-1 text-xs text-muted-foreground">{rule.note}</div> : null}
        </Row>
      );
    }
  }
}
