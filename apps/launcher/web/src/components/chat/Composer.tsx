import { useCallback, useEffect, useImperativeHandle, useLayoutEffect, useRef, useState, type Ref } from "react";
import { ArrowUp, Paperclip, Square, X } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Hint } from "@/components/ui/tooltip";
import type { ChatFile } from "@/lib/api-types";
import { IMAGE_TYPES, readAttachments, type Attachments } from "@/lib/attachments";
import type { ImageSupport } from "@/lib/chat";
import { attachmentReads, composerDrafts } from "@/lib/composer-drafts";
import { cn } from "@/lib/utils";
import { FileChip } from "./FileChip";

export interface ComposerHandle {
  /** Attaches dropped files: PDFs and text files, and images when the model takes them. */
  addFiles: (files: File[]) => void;
}

/** The composer showing a chat (while mounted). */
interface Showing {
  add: (read: Attachments) => void;
  reading: (count: number) => void;
}
const showing = new Map<string, Showing>();

function changeReads(chatId: string, delta: number): void {
  const count = Math.max(0, (attachmentReads.get(chatId) ?? 0) + delta);
  if (count === 0) attachmentReads.delete(chatId);
  else attachmentReads.set(chatId, count);
  showing.get(chatId)?.reading(count);
}

/** Adds read files to a chat's draft: to the composer when it shows the chat, else to the stored draft. */
function attach(chatId: string, read: Attachments): void {
  const open = showing.get(chatId);
  if (open) {
    open.add(read);
    return;
  }
  const draft = composerDrafts.get(chatId);
  composerDrafts.set(chatId, {
    text: draft?.text ?? "",
    images: [...(draft?.images ?? []), ...read.images],
    files: [...(draft?.files ?? []), ...read.files],
  });
}

/** The highest the prompt box grows before it scrolls. */
const MAX_HEIGHT_PX = 240;

export function Composer({
  chatId,
  busy,
  images: support,
  autoFocus,
  onSend,
  onStop,
  ref,
}: {
  chatId: string;
  /** A reply is streaming: the button stops it, Enter does not send. */
  busy: boolean;
  images: ImageSupport;
  autoFocus: boolean;
  /** Returns false when the turn was not sent: the draft stays. */
  onSend: (text: string, images: string[], files: ChatFile[]) => boolean;
  onStop: () => void;
  ref?: Ref<ComposerHandle>;
}) {
  const [text, setText] = useState(() => composerDrafts.get(chatId)?.text ?? "");
  const [images, setImages] = useState<string[]>(() => composerDrafts.get(chatId)?.images ?? []);
  const [files, setFiles] = useState<ChatFile[]>(() => composerDrafts.get(chatId)?.files ?? []);
  // Files of this chat still being read: a turn is sent after them, not before (they would join the next one).
  const [reading, setReading] = useState(() => attachmentReads.get(chatId) ?? 0);
  const areaRef = useRef<HTMLTextAreaElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useLayoutEffect(() => {
    showing.set(chatId, {
      add: (read) => {
        setImages((current) => [...current, ...read.images]);
        setFiles((current) => [...current, ...read.files]);
      },
      reading: setReading,
    });
    // Files that arrived while another chat was shown are in the stored draft, which the state started from.
    return () => {
      showing.delete(chatId);
    };
  }, [chatId]);

  useEffect(() => {
    if (text.length > 0 || images.length > 0 || files.length > 0) composerDrafts.set(chatId, { text, images, files });
    else composerDrafts.delete(chatId);
  }, [chatId, text, images, files]);

  useLayoutEffect(() => {
    const area = areaRef.current;
    if (!area) return;
    area.style.height = "auto";
    area.style.height = `${Math.min(area.scrollHeight, MAX_HEIGHT_PX)}px`;
    area.style.overflowY = area.scrollHeight > MAX_HEIGHT_PX ? "auto" : "hidden";
  }, [text]);

  const addFiles = useCallback(
    (added: File[]) => {
      // Only images need the model's vision: the server reads a PDF's text without it.
      const taken = support.allowed ? added : added.filter((file) => !IMAGE_TYPES.has(file.type));
      if (taken.length < added.length) toast.warning(support.note ?? "This model takes no images");
      if (taken.length === 0) return;
      changeReads(chatId, 1);
      void readAttachments(taken)
        .then(({ rejected, ...read }) => {
          for (const reason of rejected) toast.error(reason);
          if (read.images.length > 0 || read.files.length > 0) attach(chatId, read);
        })
        .finally(() => changeReads(chatId, -1));
    },
    [support, chatId],
  );

  useImperativeHandle(ref, () => ({ addFiles }), [addFiles]);

  const canSend = !busy && reading === 0 && (text.trim().length > 0 || images.length > 0 || files.length > 0);
  const send = () => {
    if (!canSend) return;
    // The model chosen since the images were attached may take none: the draft stays for the user to change.
    if (images.length > 0 && !support.allowed) {
      toast.warning(`${support.note ?? "This model takes no images"}. Remove the attached images or choose another model.`);
      return;
    }
    if (!onSend(text.trim(), images, files)) return;
    setText("");
    setImages([]);
    setFiles([]);
    areaRef.current?.focus();
  };

  return (
    <div className="rounded-xl border bg-background shadow-xs transition-[border-color,box-shadow] focus-within:border-ring focus-within:ring-[3px] focus-within:ring-ring/50 dark:bg-input/20">
      {images.length > 0 ? (
        <div className="flex flex-wrap gap-2 px-3 pt-3">
          {images.map((src, index) => (
            <div key={index} className="relative size-16 overflow-hidden rounded-lg border bg-muted">
              <img src={src} alt={`Attachment ${index + 1}`} className="size-full object-cover" />
              <button
                type="button"
                aria-label={`Remove attachment ${index + 1}`}
                className="absolute top-1 right-1 flex size-5 items-center justify-center rounded-full bg-background/90 text-foreground shadow-sm outline-none hover:bg-background focus-visible:ring-2 focus-visible:ring-ring/50"
                onClick={() => setImages((current) => current.filter((_, at) => at !== index))}
              >
                <X className="size-3" />
              </button>
            </div>
          ))}
        </div>
      ) : null}
      {files.length > 0 ? (
        <ul aria-label="Attached files" className="flex flex-wrap gap-2 px-3 pt-3">
          {files.map((file, index) => (
            <FileChip key={index} file={file} onRemove={() => setFiles((current) => current.filter((_, at) => at !== index))} />
          ))}
        </ul>
      ) : null}
      <textarea
        ref={areaRef}
        rows={1}
        value={text}
        autoFocus={autoFocus}
        placeholder="Message the model…"
        aria-label="Message"
        className="block min-h-11 w-full resize-none bg-transparent px-3.5 py-3 text-sm outline-none placeholder:text-muted-foreground"
        onChange={(event) => setText(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            send();
          }
        }}
        onPaste={(event) => {
          const pasted = Array.from(event.clipboardData.files);
          if (pasted.length === 0) return;
          // A file copied alone pastes as the file; with text beside it, the text pastes too.
          if (!event.clipboardData.types.includes("text/plain")) event.preventDefault();
          addFiles(pasted);
        }}
      />
      <div className="flex items-center gap-2 px-2 pb-2">
        <Hint label={`Attach ${support.allowed ? "images, PDFs" : "PDFs (their text only)"} or text files (or paste or drop them)`}>
          <Button variant="ghost" size="icon-sm" aria-label="Attach files" onClick={() => fileRef.current?.click()}>
            <Paperclip />
          </Button>
        </Hint>
        {!support.allowed && support.note ? (
          <span className="min-w-0 text-[11px] text-muted-foreground sm:truncate">{support.note}</span>
        ) : null}
        <div className="ml-auto flex shrink-0 items-center gap-2">
          <span className={cn("hidden text-[11px] text-muted-foreground xl:inline", busy && "xl:hidden")}>
            Enter to send, Shift+Enter for a new line
          </span>
          {busy ? (
            <Button size="sm" variant="secondary" onClick={onStop}>
              <Square className="fill-current" />
              Stop
            </Button>
          ) : (
            <Button size="sm" disabled={!canSend} onClick={send}>
              <ArrowUp />
              Send
            </Button>
          )}
        </div>
      </div>
      <input
        ref={fileRef}
        type="file"
        multiple
        hidden
        onChange={(event) => {
          addFiles(Array.from(event.target.files ?? []));
          event.target.value = "";
        }}
      />
    </div>
  );
}
