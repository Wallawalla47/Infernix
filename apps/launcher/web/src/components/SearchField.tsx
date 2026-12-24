import { useRef } from "react";
import { Search, X } from "lucide-react";

import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";

export function SearchField({
  label,
  value,
  onChange,
  maxLength,
  compact = false,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  maxLength?: number;
  compact?: boolean;
}) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <div className={cn("relative min-w-0", compact ? "ml-auto flex-[1_1_10rem] sm:flex-[0_1_14rem]" : "w-full sm:max-w-xs")}>
      <Search className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
      <Input
        ref={input}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Escape" && value && !event.nativeEvent.isComposing) {
            event.preventDefault();
            onChange("");
          }
        }}
        maxLength={maxLength}
        placeholder={label}
        aria-label={label}
        className={cn("bg-card pl-8", value && "pr-10", compact && "h-8 text-xs")}
      />
      {value ? (
        <button
          type="button"
          className="absolute inset-y-0 right-0 grid w-10 place-items-center rounded-md text-muted-foreground hover:text-foreground focus-visible:outline-2 focus-visible:outline-ring"
          onClick={() => {
            onChange("");
            input.current?.focus();
          }}
          aria-label="Clear search"
        >
          <X className="size-4" />
        </button>
      ) : null}
    </div>
  );
}
