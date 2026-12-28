import { FileText, X } from "lucide-react";

import type { ChatFile } from "@/lib/api-types";
import { formatBytes } from "@/lib/format";

/** An attached PDF or text file: its name and size, and a remove button while it is not sent. */
export function FileChip({ file, onRemove }: { file: ChatFile; onRemove?: () => void }) {
  return (
    <li className="flex max-w-64 items-center gap-2 rounded-lg border bg-muted px-2.5 py-1.5 text-xs">
      <FileText aria-hidden className="size-4 shrink-0 text-muted-foreground" />
      <span className="min-w-0 truncate font-medium" title={file.name}>
        {file.name}
      </span>
      <span className="shrink-0 text-muted-foreground tabular-nums">{formatBytes(file.size)}</span>
      {onRemove ? (
        <button
          type="button"
          aria-label={`Remove ${file.name}`}
          className="flex size-5 shrink-0 items-center justify-center rounded-full outline-none hover:bg-background focus-visible:ring-2 focus-visible:ring-ring/50"
          onClick={onRemove}
        >
          <X className="size-3" />
        </button>
      ) : null}
    </li>
  );
}
