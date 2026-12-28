import { StateDot } from "@/components/StateBadge";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectSeparator,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Hint } from "@/components/ui/tooltip";
import { chatModelStatus } from "@/lib/chat";
import { useLive } from "@/lib/events";
import { useLibrary } from "@/lib/hooks";
import { findConfig, presentConfigId } from "@/lib/library";

/** The Select value of "Loaded model" (Radix items cannot have an empty value). */
const LOADED = "@loaded";

/** Every configuration of the library by model id, grouped by artifact, and "Loaded model"
 * (null: whatever the launcher has loaded). */
export function ModelPicker({ value: chosen, onChange }: { value: string | null; onChange: (configId: string | null) => void }) {
  const { data: library } = useLibrary();
  const value = chosen === null ? null : presentConfigId(library, chosen);
  const instance = useLive((live) => live.instance);
  const loadedAlias = instance && instance.state !== "idle" ? instance.alias : null;
  const missing = value !== null && findConfig(library, value) === null;
  return (
    <Select value={value ?? LOADED} onValueChange={(next) => onChange(next === LOADED ? null : next)}>
      <SelectTrigger size="sm" className="max-w-full max-sm:flex-1 sm:w-64" aria-label="Model">
        <SelectValue />
      </SelectTrigger>
      <SelectContent className="max-h-96 min-w-64">
        <SelectItem value={LOADED}>{loadedAlias ? `Loaded model (${loadedAlias})` : "Loaded model"}</SelectItem>
        {missing && value !== null ? <SelectItem value={value}>{library ? "Unavailable model" : value}</SelectItem> : null}
        {library?.models.map((model) => (
          <SelectGroup key={model.key}>
            <SelectSeparator />
            <SelectLabel className="truncate">{model.name}</SelectLabel>
            {model.configs.map((config) => (
              <SelectItem key={config.id} value={config.id}>
                {config.alias}
              </SelectItem>
            ))}
          </SelectGroup>
        ))}
      </SelectContent>
    </Select>
  );
}

/** Whether the chat's model is loaded (ready or loading), from the launcher's instance. */
export function ModelStatus({ configId }: { configId: string | null }) {
  const { data: library } = useLibrary();
  const instance = useLive((live) => live.instance);
  const { state, label, hint } = chatModelStatus(library, configId, instance);
  return (
    <Hint label={hint}>
      <span className="inline-flex min-w-0 cursor-default items-center gap-1.5 text-xs text-muted-foreground">
        <StateDot state={state} />
        <span className="truncate">{label}</span>
      </span>
    </Hint>
  );
}
