// What the chat can attach (images, PDFs and text files): telling them apart, their limits, and the request parts they
// become on POST /v1/chat/completions (docs/serving.md). A PDF goes as a `file` part, which the server reads; the route
// has no document part for text, so a text file goes as a text part that names it and holds it in a fenced block.

import { errorMessage } from "./api";
import type { ChatFile } from "./api-types";

export const IMAGE_TYPES: ReadonlySet<string> = new Set(["image/png", "image/jpeg", "image/webp", "image/gif"]);
export const MAX_IMAGE_BYTES = 20 * 1024 * 1024;
/** A chat is saved whole after every change, so a PDF is bounded well below what the chat store holds (256 MB); the
 * largest manuals are about 20 MB. */
export const MAX_PDF_BYTES = 32 * 1024 * 1024;
/** Text is read into the context whole: 4 MB is about a million tokens, past the context of most configurations. */
export const MAX_TEXT_BYTES = 4 * 1024 * 1024;

const PDF_URL_PREFIX = "data:application/pdf;base64,";
/** A PDF's header may follow other bytes, within this many. */
const PDF_HEAD_BYTES = 1024;
/** Enough of an over-long file to say whether it is text at all. */
const SAMPLE_BYTES = 64 * 1024;

export interface Attachments {
  images: string[];
  files: ChatFile[];
}

/** The text of a file's bytes; null when they are no UTF-8 text (invalid, or holding NUL bytes). A leading byte order
 * mark is dropped. `cut`: the bytes are the start of a longer file, which may end inside a character. */
export function decodeText(bytes: Uint8Array, cut = false): string | null {
  let text: string;
  try {
    text = new TextDecoder("utf-8", { fatal: true }).decode(bytes, { stream: cut });
  } catch {
    return null;
  }
  return text.includes("\0") ? null : text;
}

/** A PDF by its type or name, or by starting with the header (a PDF saved under another name). */
export function looksLikePdf(name: string, type: string, head: Uint8Array): boolean {
  return type === "application/pdf" || /\.pdf$/i.test(name) || String.fromCharCode(...head.subarray(0, 5)) === "%PDF-";
}

function hasPdfHeader(head: Uint8Array): boolean {
  return String.fromCharCode(...head).includes("%PDF-");
}

/** A fence that no run of backticks inside the text closes. */
export function fenceFor(text: string): string {
  let longest = 2;
  for (const [run] of text.matchAll(/`+/g)) longest = Math.max(longest, run.length);
  return "`".repeat(longest + 1);
}

/** A text file as the model reads it. It ends with a blank line, so that what follows it in the turn does not join it. */
export function textFilePrompt(name: string, text: string): string {
  const fence = fenceFor(text);
  const end = text.length === 0 || text.endsWith("\n") ? "" : "\n";
  return `${name.replace(/[\r\n]+/g, " ")}:\n${fence}\n${text}${end}${fence}\n\n`;
}

export type RequestPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string } }
  | { type: "file"; file: { file_data: string; filename: string } };

/** A user turn's content: the text alone, else its parts, the files before the question about them. */
export function userContent(text: string, images: readonly string[], files: readonly ChatFile[]): string | RequestPart[] {
  if (images.length === 0 && files.length === 0) return text;
  const parts: RequestPart[] = files.map((file) =>
    file.kind === "pdf"
      ? { type: "file", file: { file_data: file.data, filename: file.name } }
      : { type: "text", text: textFilePrompt(file.name, file.text) },
  );
  if (text.length > 0) parts.push({ type: "text", text });
  for (const url of images) parts.push({ type: "image_url", image_url: { url } });
  return parts;
}

/** The attached files of a stored message; entries of another shape are dropped. */
export function storedFiles(raw: unknown): ChatFile[] {
  if (!Array.isArray(raw)) return [];
  const files: ChatFile[] = [];
  for (const item of raw as unknown[]) {
    if (typeof item !== "object" || item === null) continue;
    const { kind, name, size, data, text } = item as Record<string, unknown>;
    if (typeof name !== "string" || typeof size !== "number") continue;
    if (kind === "pdf" && typeof data === "string" && data.startsWith(PDF_URL_PREFIX)) files.push({ kind, name, size, data });
    else if (kind === "text" && typeof text === "string") files.push({ kind, name, size, text });
  }
  return files;
}

function readDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error ?? new Error("The file could not be read"));
    reader.readAsDataURL(file);
  });
}

const bytesOf = async (blob: Blob): Promise<Uint8Array> => new Uint8Array(await blob.arrayBuffer());

/** Adds one file to `into`; returns why it was refused, or null. The bytes decide what a file is where its type does not:
 * browsers name source files as they please (`.ts` as video, `.md` as nothing). */
async function readAttachment(file: File, into: Attachments): Promise<string | null> {
  const name = file.name || "The file";
  if (IMAGE_TYPES.has(file.type)) {
    if (file.size > MAX_IMAGE_BYTES) return `${name} is larger than 20 MB, the limit for an image`;
    into.images.push(await readDataUrl(file));
    return null;
  }
  const head = await bytesOf(file.slice(0, PDF_HEAD_BYTES));
  if (looksLikePdf(file.name, file.type, head)) {
    // Refused here: in a chat's history the server would refuse every later turn with it.
    if (!hasPdfHeader(head)) return `${name} is not a PDF: it has no PDF header`;
    if (file.size > MAX_PDF_BYTES) return `${name} is larger than 32 MB, the limit for a PDF`;
    const url = await readDataUrl(file);
    into.files.push({ kind: "pdf", name, size: file.size, data: PDF_URL_PREFIX + url.slice(url.indexOf(",") + 1) });
    return null;
  }
  const long = file.size > MAX_TEXT_BYTES;
  const text = decodeText(await bytesOf(long ? file.slice(0, SAMPLE_BYTES) : file), long);
  if (text === null) {
    return `${name} cannot be attached: it is not a PNG, JPEG, WebP or GIF image, a PDF or UTF-8 text`;
  }
  if (long) return `${name} is larger than 4 MB, the limit for a text file`;
  into.files.push({ kind: "text", name, size: file.size, text });
  return null;
}

/** Reads files to attach, in their order; `rejected` says why each of the others cannot be. */
export async function readAttachments(files: readonly File[]): Promise<Attachments & { rejected: string[] }> {
  const read: Attachments = { images: [], files: [] };
  const rejected: string[] = [];
  for (const file of files) {
    try {
      const reason = await readAttachment(file, read);
      if (reason !== null) rejected.push(reason);
    } catch (error) {
      rejected.push(`${file.name || "The file"}: ${errorMessage(error)}`);
    }
  }
  return { ...read, rejected };
}
