import { useState } from "react";
import { Popover } from "radix-ui";
import { SlidersHorizontal } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { Hint } from "@/components/ui/tooltip";
import type { Chat, ChatOptions } from "@/lib/api-types";

export type ChatSettingsPatch = { system_prompt?: string; options?: ChatOptions };

/** A number field's value: null when empty, undefined when it is not a valid value. */
function parseField(text: string, { integer, min, max }: { integer: boolean; min: number; max: number }): number | null | undefined {
  const trimmed = text.trim();
  if (trimmed.length === 0) return null;
  const value = Number(trimmed);
  if (!Number.isFinite(value) || value < min || value > max || (integer && !Number.isInteger(value))) return undefined;
  return value;
}

const TEMPERATURE = { integer: false, min: 0, max: 2 };
const MAX_TOKENS = { integer: true, min: 1, max: 16_777_216 };

/** Under a field whose text is no valid value: the accepted range and the value requests still use. */
function InvalidHint({ id, range, used }: { id: string; range: string; used: number | null }) {
  return (
    <div id={id} className="text-xs text-critical">
      {range}; requests use {used === null ? "the default" : used} until then
    </div>
  );
}

function OptionsForm({ chat, onChange }: { chat: Chat; onChange: (patch: ChatSettingsPatch) => void }) {
  const [system, setSystem] = useState(chat.system_prompt);
  const [temperature, setTemperature] = useState(chat.options.temperature === null ? "" : String(chat.options.temperature));
  const [maxTokens, setMaxTokens] = useState(chat.options.max_tokens === null ? "" : String(chat.options.max_tokens));
  const temperatureValue = parseField(temperature, TEMPERATURE);
  const maxTokensValue = parseField(maxTokens, MAX_TOKENS);

  return (
    <div className="grid gap-4">
      <div className="grid gap-1.5">
        <Label htmlFor="chat-system-prompt">System prompt</Label>
        <Textarea
          id="chat-system-prompt"
          rows={5}
          value={system}
          placeholder="None"
          className="max-h-64 min-h-24 resize-y"
          onChange={(event) => {
            setSystem(event.target.value);
            onChange({ system_prompt: event.target.value });
          }}
        />
      </div>
      <div className="grid grid-cols-2 gap-3">
        <div className="grid gap-1.5">
          <Label htmlFor="chat-temperature">Temperature</Label>
          <Input
            id="chat-temperature"
            type="number"
            inputMode="decimal"
            min={TEMPERATURE.min}
            max={TEMPERATURE.max}
            step={0.05}
            placeholder="Default"
            value={temperature}
            aria-invalid={temperatureValue === undefined}
            aria-describedby={temperatureValue === undefined ? "chat-temperature-hint" : undefined}
            onChange={(event) => {
              setTemperature(event.target.value);
              const value = parseField(event.target.value, TEMPERATURE);
              if (value !== undefined) onChange({ options: { ...chat.options, temperature: value } });
            }}
          />
          {temperatureValue === undefined ? (
            <InvalidHint id="chat-temperature-hint" range="0 to 2" used={chat.options.temperature} />
          ) : null}
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="chat-max-tokens">Max tokens</Label>
          <Input
            id="chat-max-tokens"
            type="number"
            inputMode="numeric"
            min={MAX_TOKENS.min}
            step={1}
            placeholder="Default"
            value={maxTokens}
            aria-invalid={maxTokensValue === undefined}
            aria-describedby={maxTokensValue === undefined ? "chat-max-tokens-hint" : undefined}
            onChange={(event) => {
              setMaxTokens(event.target.value);
              const value = parseField(event.target.value, MAX_TOKENS);
              if (value !== undefined) onChange({ options: { ...chat.options, max_tokens: value } });
            }}
          />
          {maxTokensValue === undefined ? (
            <InvalidHint id="chat-max-tokens-hint" range="A whole number of at least 1" used={chat.options.max_tokens} />
          ) : null}
        </div>
      </div>
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <div className="text-sm font-medium">Thinking</div>
          <div className="mt-1 text-xs leading-relaxed text-muted-foreground">
            Whether the model reasons before it answers. Default leaves it to the server. Mistral 5 Nano cannot turn it
            off: Off asks it for low effort.
          </div>
        </div>
        <ToggleGroup
          type="single"
          value={chat.options.thinking ?? "default"}
          onValueChange={(value) => {
            // Empty: the pressed item was pressed again.
            if (value !== "") onChange({ options: { ...chat.options, thinking: value === "on" || value === "off" ? value : null } });
          }}
          aria-label="Thinking"
          className="shrink-0"
        >
          <ToggleGroupItem value="default">Default</ToggleGroupItem>
          <ToggleGroupItem value="on">On</ToggleGroupItem>
          <ToggleGroupItem value="off">Off</ToggleGroupItem>
        </ToggleGroup>
      </div>
      <p className="text-xs text-muted-foreground">Empty fields use the server's defaults. Changes apply to the next message.</p>
    </div>
  );
}

/** The chat's options in a popover: system prompt, temperature, max tokens, thinking. */
export function ChatOptionsButton({ chat, onChange }: { chat: Chat; onChange: (patch: ChatSettingsPatch) => void }) {
  const customized =
    chat.system_prompt.trim().length > 0 ||
    chat.options.temperature !== null ||
    chat.options.max_tokens !== null ||
    chat.options.thinking !== null;
  return (
    <Popover.Root>
      <Hint label="Chat options">
        <Popover.Trigger asChild>
          <Button variant="outline" size="icon-sm" aria-label="Chat options" className="relative">
            <SlidersHorizontal />
            {customized ? <span className="absolute top-1 right-1 size-1.5 rounded-full bg-primary" aria-hidden="true" /> : null}
          </Button>
        </Popover.Trigger>
      </Hint>
      <Popover.Portal>
        <Popover.Content
          data-slot="chat-popover"
          align="end"
          sideOffset={6}
          collisionPadding={12}
          className="z-50 max-h-(--radix-popover-content-available-height) w-[min(24rem,calc(100vw-2rem))] overflow-y-auto rounded-lg border bg-popover p-4 text-popover-foreground shadow-lg outline-none"
        >
          <OptionsForm chat={chat} onChange={onChange} />
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}
