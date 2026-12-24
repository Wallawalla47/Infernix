// The question mark beside a label and the explanation it opens: on hover and keyboard focus where there is a pointer,
// on a tap on a touch screen (where tooltips never open).

import type { ReactNode } from "react";
import { CircleHelp } from "lucide-react";
import { Popover } from "radix-ui";

import { Hint } from "@/components/ui/tooltip";
import { useMediaQuery } from "@/lib/hooks";

export function HelpTip({ title, children }: { title: string; children: ReactNode }) {
  const touch = useMediaQuery("(hover: none)");
  const trigger = (
    <button
      type="button"
      aria-label={`About ${title}`}
      className="-my-1 flex size-6 shrink-0 items-center justify-center rounded-full text-muted-foreground hover:bg-accent hover:text-foreground focus-visible:outline-2 focus-visible:outline-ring pointer-coarse:size-8"
    >
      <CircleHelp className="size-3.5" />
    </button>
  );
  if (!touch) return <Hint label={<span className="block max-w-sm leading-relaxed">{children}</span>}>{trigger}</Hint>;
  return (
    <Popover.Root>
      <Popover.Trigger asChild>{trigger}</Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          collisionPadding={12}
          sideOffset={4}
          aria-label={title}
          className="z-50 max-h-[70dvh] w-80 max-w-[calc(100vw-1.5rem)] overflow-y-auto rounded-lg border bg-popover p-3 text-sm leading-relaxed text-popover-foreground shadow-md"
        >
          {children}
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}
