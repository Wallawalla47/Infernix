import { useCallback, useEffect, useImperativeHandle, useLayoutEffect, useRef, useState, type Ref } from "react";
import { ArrowUp, ImagePlus, Square, X } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Hint } from "@/components/ui/tooltip";
import { IMAGE_ACCEPT, readImages, type ImageSupport } from "@/lib/chat";
import { cn } from "@/lib/utils";

export interface ComposerHandle {
  /** Attaches dropped files (images only; refused when the model takes none). */
  addFiles: (files: File[]) => void;
}

/** Unsent text and images per chat, kept while the page shows another chat. */
const drafts = new Map<string, { text: string; images: string[] }>();

/** The composer showing a chat (while mounted), and the image reads still running for a chat: a read belongs to the
 * chat it was started in, whichever chat the page shows when it ends. */
interface Showing {
  add: (images: string[]) => void;
  reading: (count: number) => void;
}
const showing = new Map<string, Showing>();
const reads = new Map<string, number>();

function changeReads(chatId: string, delta: number): void {
  const count = Math.max(0, (reads.get(chatId) ?? 0) + delta);
  if (count === 0) reads.delete(chatId);
  else reads.set(chatId, count);
  showing.get(chatId)?.reading(count);
}

/** Adds read images to a chat's draft: to the composer when it shows the chat, else to the stored draft. */
function attach(chatId: string, images: string[]): void {
  const open = showing.get(chatId);
  if (open) {
    open.add(images);
    return;
  }
  const draft = drafts.get(chatId);
  drafts.set(chatId, { text: draft?.text ?? "", images: [...(draft?.images ?? []), ...images] });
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
  onSend: (text: string, images: string[]) => boolean;
  onStop: () => void;
  ref?: Ref<ComposerHandle>;
}) {
  const [text, setText] = useState(() => drafts.get(chatId)?.text ?? "");
  const [images, setImages] = useState<string[]>(() => drafts.get(chatId)?.images ?? []);
  // Images of this chat still being read: a turn is sent after them, not before (they would join the next one).
  const [reading, setReading] = useState(() => reads.get(chatId) ?? 0);
  const areaRef = useRef<HTMLTextAreaElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useLayoutEffect(() => {
    showing.set(chatId, { add: (read) => setImages((current) => [...current, ...read]), reading: setReading });
    // Images that arrived while another chat was shown are in the stored draft, which the state started from.
    return () => {
      showing.delete(chatId);
    };
  }, [chatId]);

  useEffect(() => {
    if (text.length > 0 || images.length > 0) drafts.set(chatId, { text, images });
    else drafts.delete(chatId);
  }, [chatId, text, images]);

  useLayoutEffect(() => {
    const area = areaRef.current;
    if (!area) return;
    area.style.height = "auto";
    area.style.height = `${Math.min(area.scrollHeight, MAX_HEIGHT_PX)}px`;
    area.style.overflowY = area.scrollHeight > MAX_HEIGHT_PX ? "auto" : "hidden";
  }, [text]);

  const addFiles = useCallback(
    (files: File[]) => {
      if (files.length === 0) return;
      if (!support.allowed) {
        toast.warning(support.note ?? "This model takes no images");
        return;
      }
      changeReads(chatId, 1);
      void readImages(files)
        .then(({ images: read, rejected }) => {
          for (const reason of rejected) toast.error(reason);
          if (read.length > 0) attach(chatId, read);
        })
        .finally(() => changeReads(chatId, -1));
    },
    [support, chatId],
  );

  useImperativeHandle(ref, () => ({ addFiles }), [addFiles]);

  const canSend = !busy && reading === 0 && (text.trim().length > 0 || images.length > 0);
  const send = () => {
    if (!canSend) return;
    // The model chosen since the images were attached may take none: the draft stays for the user to change.
    if (images.length > 0 && !support.allowed) {
      toast.warning(`${support.note ?? "This model takes no images"}. Remove the attached images or choose another model.`);
      return;
    }
    if (!onSend(text.trim(), images)) return;
    setText("");
    setImages([]);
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
          const files = Array.from(event.clipboardData.files).filter((file) => file.type.startsWith("image/"));
          if (files.length === 0) return;
          // An image copied alone pastes as the image; with text beside it, the text pastes too.
          if (!event.clipboardData.types.includes("text/plain")) event.preventDefault();
          addFiles(files);
        }}
      />
      <div className="flex items-center gap-2 px-2 pb-2">
        <Hint label={support.allowed ? "Attach images (or paste or drop them)" : (support.note ?? "Images are not available")}>
          <span>
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label="Attach images"
              disabled={!support.allowed}
              onClick={() => fileRef.current?.click()}
            >
              <ImagePlus />
            </Button>
          </span>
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
        accept={IMAGE_ACCEPT}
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
