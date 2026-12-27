// The chat playground: the open chats, the replies streaming into them, and their storage in the
// launcher's folder (`/launcher/api/chats`, see the Chat section of api-types.ts). A reply goes to
// the public POST /v1/chat/completions like any client's request and streams as server-sent
// events; it keeps streaming while the page shows another chat or route. A chat is saved when the
// user's turn is added, when the reply ends, and after every other change.

import { useQuery, type QueryClient } from "@tanstack/react-query";
import { useSyncExternalStore } from "react";
import { toast } from "sonner";

import { ApiFailure, api, errorMessage } from "./api";
import type { Chat, ChatMessage, ChatOptions, ChatStats, ChatSummary, InstanceInfo, InstanceState, Library, Settings } from "./api-types";
import { composerDrafts, imageReads } from "./composer-drafts";
import { getLive } from "./events";
import { STATE_LABELS } from "./format";
import { allConfigs, findConfig, presentConfigId } from "./library";
import { readStorage, writeStorage } from "./utils";

export const CHATS_KEY = ["chats"] as const;
/** Chat ids the launcher stores. */
export const CHAT_ID_PATTERN = /^[A-Za-z0-9_-]{1,64}$/;

export const IMAGE_TYPES: ReadonlySet<string> = new Set(["image/png", "image/jpeg", "image/webp", "image/gif"]);
export const IMAGE_ACCEPT = "image/png,image/jpeg,image/webp,image/gif";
export const MAX_IMAGE_BYTES = 20 * 1024 * 1024;

const TITLE_CHARS = 60;
/** Streamed text reaches the page at most this often (each update re-renders the reply). */
const FLUSH_MS = 50;
/** Typing in the chat options is saved this long after the last change. */
const SAVE_DELAY_MS = 800;
/** The model and options a new chat starts with: those of the last chat used. */
const DEFAULTS_KEY = "infernix.chat.defaults";

const DEFAULT_OPTIONS: ChatOptions = { temperature: null, max_tokens: null, thinking: null };

function num(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function positive(value: unknown): number | null {
  const n = num(value);
  return n !== null && n > 0 ? n : null;
}

// ---------------------------------------------------------------------------------------------
// Live statistics of a streaming reply

export type ReplyPhase = "waiting" | "prefill" | "decode";

/** A `prompt_progress` chunk: prompt tokens processed (cached included) of the total. */
export interface PromptProgress {
  total: number;
  cache: number;
  processed: number;
  time_ms: number;
}

/** What the page knows of a reply while it streams. */
export interface LiveStats {
  /** waiting: nothing back yet (queued, or a model loading); prefill: reading the prompt;
   * decode: tokens arriving. */
  phase: ReplyPhase;
  /** Date.now() when the request was sent. */
  sent_at: number;
  progress: PromptProgress | null;
  ttft_ms: number | null;
  prompt_tokens: number | null;
  cached_tokens: number | null;
  prefill_tok_s: number | null;
  decode_tok_s: number | null;
  output_tokens: number;
  drafted: number | null;
  accepted: number | null;
}

/** llama-server's `timings` (sent with every chunk under `timings_per_token`). */
interface Timings {
  cache_n?: number;
  prompt_n?: number;
  prompt_ms?: number;
  prompt_per_second?: number;
  predicted_n?: number;
  predicted_ms?: number;
  predicted_per_second?: number;
  draft_n?: number;
  draft_n_accepted?: number;
}

interface Usage {
  prompt_tokens?: number;
  completion_tokens?: number;
  prompt_tokens_details?: { cached_tokens?: number } | null;
}

interface StreamChunk {
  id?: unknown;
  model?: unknown;
  choices?: { delta?: { content?: unknown; reasoning_content?: unknown; reasoning?: unknown } | null; finish_reason?: unknown }[] | null;
  prompt_progress?: Partial<PromptProgress> | null;
  timings?: Timings | null;
  usage?: Usage | null;
  error?: unknown;
}

function progressOf(raw: Partial<PromptProgress>): PromptProgress | null {
  const total = num(raw.total);
  const processed = num(raw.processed);
  if (total === null || processed === null) return null;
  return { total, processed, cache: num(raw.cache) ?? 0, time_ms: num(raw.time_ms) ?? 0 };
}

/** The text of an `error` member: `{message}` or a string. */
function errorText(error: unknown): string {
  if (typeof error === "string" && error.length > 0) return error;
  if (typeof error === "object" && error !== null && "message" in error && typeof error.message === "string") {
    return error.message;
  }
  return "The server reported an error";
}

/** Collects one reply's chunks: its text, thinking and statistics. Times are milliseconds after
 * the request was sent. */
class ReplyTracker {
  content = "";
  reasoning = "";
  /** The model id the server answered as. */
  model: string | null = null;
  /** The finish_reason the stream ended with ("length" when the token cap cut the reply). */
  finishReason: string | null = null;
  /** The completion id of the first chunk that had one. */
  completionId: string | null = null;
  progress: PromptProgress | null = null;
  timings: Timings | null = null;
  usage: Usage | null = null;
  firstAt: number | null = null;
  lastAt: number | null = null;
  /** Chunks that carried text (one token each, without speculative decoding). */
  deltas = 0;
  readonly sentAt: number;

  constructor(sentAt: number) {
    this.sentAt = sentAt;
  }

  /** Takes one chunk; returns the error it carries, if any. */
  add(chunk: StreamChunk, at: number): string | null {
    if (chunk.error !== undefined && chunk.error !== null) return errorText(chunk.error);
    // One reply is one completion: chunks of another completion are not spliced into it.
    if (typeof chunk.id === "string" && chunk.id.length > 0) {
      if (this.completionId === null) this.completionId = chunk.id;
      else if (chunk.id !== this.completionId) return "The stream mixed chunks of different completions";
    }
    if (typeof chunk.model === "string" && chunk.model.length > 0 && this.model === null) this.model = chunk.model;
    if (chunk.prompt_progress) this.progress = progressOf(chunk.prompt_progress) ?? this.progress;
    if (chunk.timings) this.timings = chunk.timings;
    if (chunk.usage) this.usage = chunk.usage;
    const finish = chunk.choices?.[0]?.finish_reason;
    if (typeof finish === "string" && finish.length > 0) this.finishReason = finish;
    const delta = chunk.choices?.[0]?.delta;
    if (delta) {
      const thinking = delta.reasoning_content ?? delta.reasoning;
      let text = false;
      if (typeof thinking === "string" && thinking.length > 0) {
        this.reasoning += thinking;
        text = true;
      }
      if (typeof delta.content === "string" && delta.content.length > 0) {
        this.content += delta.content;
        text = true;
      }
      if (text) {
        if (this.firstAt === null) this.firstAt = at;
        this.lastAt = at;
        this.deltas += 1;
      }
    }
    return null;
  }

  get empty(): boolean {
    return this.content.length === 0 && this.reasoning.length === 0;
  }

  private promptTokens(): number | null {
    const promptN = num(this.timings?.prompt_n);
    if (promptN !== null) return (num(this.timings?.cache_n) ?? 0) + promptN;
    return num(this.usage?.prompt_tokens) ?? num(this.progress?.total);
  }

  private cachedTokens(): number | null {
    return (
      num(this.timings?.cache_n) ??
      num(this.usage?.prompt_tokens_details?.cached_tokens) ??
      num(this.progress?.cache)
    );
  }

  /** Over the uncached prompt tokens. */
  private prefillRate(): number | null {
    const rate = positive(this.timings?.prompt_per_second);
    if (rate !== null) return rate;
    const n = positive(this.timings?.prompt_n);
    const ms = positive(this.timings?.prompt_ms);
    if (n !== null && ms !== null) return n / (ms / 1000);
    const progress = this.progress;
    if (progress && progress.time_ms > 0 && progress.processed > progress.cache) {
      return (progress.processed - progress.cache) / (progress.time_ms / 1000);
    }
    return null;
  }

  private outputTokens(): number {
    return num(this.timings?.predicted_n) ?? num(this.usage?.completion_tokens) ?? this.deltas;
  }

  private decodeRate(): number | null {
    const rate = positive(this.timings?.predicted_per_second);
    if (rate !== null) return rate;
    const n = positive(this.timings?.predicted_n);
    const ms = positive(this.timings?.predicted_ms);
    if (n !== null && ms !== null) return n / (ms / 1000);
    // Without timings: the tokens after the first over the time since it.
    const tokens = this.outputTokens();
    if (this.firstAt !== null && this.lastAt !== null && tokens > 1 && this.lastAt > this.firstAt) {
      return (tokens - 1) / ((this.lastAt - this.firstAt) / 1000);
    }
    return null;
  }

  private drafts(): { drafted: number | null; accepted: number | null } {
    const drafted = num(this.timings?.draft_n);
    if (drafted === null || drafted <= 0) return { drafted: null, accepted: null };
    return { drafted, accepted: num(this.timings?.draft_n_accepted) ?? 0 };
  }

  live(): LiveStats {
    return {
      phase: this.firstAt !== null ? "decode" : this.progress ? "prefill" : "waiting",
      sent_at: this.sentAt,
      progress: this.progress,
      ttft_ms: this.firstAt,
      prompt_tokens: this.promptTokens(),
      cached_tokens: this.cachedTokens(),
      prefill_tok_s: this.prefillRate(),
      decode_tok_s: this.firstAt !== null ? this.decodeRate() : null,
      output_tokens: this.outputTokens(),
      ...this.drafts(),
    };
  }

  /** The reply's statistics once it ended; null when nothing came back. */
  stats(totalMs: number): ChatStats | null {
    if (this.firstAt === null && this.timings === null && this.usage === null) return null;
    return {
      ttft_ms: this.firstAt ?? totalMs,
      prompt_tokens: this.promptTokens() ?? 0,
      cached_tokens: this.cachedTokens() ?? 0,
      prefill_tok_s: this.prefillRate(),
      decode_tok_s: this.decodeRate(),
      output_tokens: this.outputTokens(),
      total_ms: totalMs,
      ...this.drafts(),
    };
  }
}

/** The share of the prompt the prefix cache supplied (0..1), when known. */
export function cacheHitRatio(stats: { prompt_tokens: number | null; cached_tokens: number | null }): number | null {
  if (stats.prompt_tokens === null || stats.cached_tokens === null || stats.prompt_tokens <= 0) return null;
  return Math.min(1, stats.cached_tokens / stats.prompt_tokens);
}

/** The statistics of the chat's latest finished reply. */
export function latestStats(messages: readonly ChatMessage[]): ChatStats | null {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message.role === "assistant" && message.stats) return message.stats;
  }
  return null;
}

// ---------------------------------------------------------------------------------------------
// Server-sent events

/** The `data` of each complete server-sent event of a response body. Comment lines (the launcher's
 * keep-alives while it loads a model) and the other fields carry nothing this page uses. */
export async function* sseData(body: ReadableStream<Uint8Array>): AsyncGenerator<string> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let data: string[] = [];
  try {
    for (;;) {
      const { value, done } = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      let start = 0;
      // A line ends at LF, CR or CRLF; a CR that ends the buffer may be half a CRLF, so it waits for the next read.
      for (;;) {
        let end = start;
        while (end < buffer.length && buffer.charCodeAt(end) !== 10 && buffer.charCodeAt(end) !== 13) end += 1;
        if (end === buffer.length || (!done && buffer.charCodeAt(end) === 13 && end + 1 === buffer.length)) break;
        const line = buffer.slice(start, end);
        start = end + (buffer.charCodeAt(end) === 13 && buffer.charCodeAt(end + 1) === 10 ? 2 : 1);
        if (line.length === 0) {
          if (data.length > 0) {
            yield data.join("\n");
            data = [];
          }
        } else if (line.startsWith("data:")) {
          data.push(line.charCodeAt(5) === 32 ? line.slice(6) : line.slice(5));
        }
      }
      buffer = buffer.slice(start);
      if (done) break;
    }
    // An event the stream ended in the middle of (no blank line after it) is dropped, as the SSE format has it: it
    // may be a cut-off frame, and a cut-off [DONE] must not read as a finished reply.
  } finally {
    reader.cancel().catch(() => undefined);
  }
}

/** The message of a failed (non-2xx) answer: `{error: {message}}`, else its text or status. */
async function responseError(response: Response): Promise<string> {
  const text = await response.text().catch(() => "");
  try {
    const data: unknown = JSON.parse(text);
    if (typeof data === "object" && data !== null && "error" in data) return errorText(data.error);
  } catch {
    // not JSON
  }
  const plain = text.trim();
  return plain.length > 0 && !plain.startsWith("<") ? plain.slice(0, 400) : `HTTP ${response.status} ${response.statusText}`.trim();
}

// ---------------------------------------------------------------------------------------------
// The store

/** A reply streaming into a chat. */
export interface ChatReply {
  message_id: string;
  live: LiveStats;
  /** The replies this one regenerates: stored until the new reply completes, and restored if it fails with nothing. */
  previous: readonly ChatMessage[];
  /** An edited message's earlier text, or null (the turn is a new one). Stored and restored with `previous`, so an edit
   * that gets no reply leaves the chat as it was. */
  superseded: { message: ChatMessage; title: string } | null;
}

export interface ChatEntry {
  chat: Chat;
  /** The launcher stores it (false: a new chat nothing has been sent in yet). */
  saved: boolean;
  reply: ChatReply | null;
}

interface Store {
  entries: Readonly<Record<string, ChatEntry>>;
  /** Why a chat could not be opened, by id. */
  failures: Readonly<Record<string, string>>;
  /** Ids of the chats a reply is streaming into. */
  streaming: readonly string[];
}

let store: Store = { entries: {}, failures: {}, streaming: [] };
const listeners = new Set<() => void>();

function commit(patch: Partial<Store>): void {
  store = { ...store, ...patch };
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function streamingIds(entries: Readonly<Record<string, ChatEntry>>): readonly string[] {
  const ids = Object.values(entries)
    .filter((entry) => entry.reply !== null)
    .map((entry) => entry.chat.id);
  const same = ids.length === store.streaming.length && ids.every((id, index) => id === store.streaming[index]);
  return same ? store.streaming : ids;
}

function putEntry(entry: ChatEntry): void {
  const entries = { ...store.entries, [entry.chat.id]: entry };
  commit({ entries, streaming: streamingIds(entries) });
}

function dropEntry(id: string): void {
  if (!(id in store.entries)) return;
  failedSaves.delete(id);
  const entries = { ...store.entries };
  delete entries[id];
  commit({ entries, streaming: streamingIds(entries) });
}

function patchEntry(id: string, change: (entry: ChatEntry) => ChatEntry): void {
  const entry = store.entries[id];
  if (!entry) return;
  const next = change(entry);
  if (next !== entry) putEntry(next);
}

function setFailure(id: string, message: string): void {
  commit({ failures: { ...store.failures, [id]: message } });
}

function clearFailure(id: string): void {
  if (!(id in store.failures)) return;
  const failures = { ...store.failures };
  delete failures[id];
  commit({ failures });
}

function withMessage(chat: Chat, messageId: string, patch: Partial<ChatMessage>): Chat {
  return { ...chat, messages: chat.messages.map((message) => (message.id === messageId ? { ...message, ...patch } : message)) };
}

/** The open chat with this id, if any (outside React; `useChatEntry` for a component). */
export function chatEntry(id: string): ChatEntry | null {
  return store.entries[id] ?? null;
}

export function useChatEntry(id: string | null): ChatEntry | null {
  return useSyncExternalStore(subscribe, () => (id === null ? null : chatEntry(id)));
}

export function useChatFailure(id: string | null): string | null {
  return useSyncExternalStore(subscribe, () => (id === null ? null : (store.failures[id] ?? null)));
}

/** Ids of the chats a reply is streaming into. */
export function useStreamingChats(): readonly string[] {
  return useSyncExternalStore(subscribe, () => store.streaming);
}

/** Every stored chat, newest first. */
export function useChatSummaries() {
  return useQuery<ChatSummary[]>({ queryKey: CHATS_KEY, queryFn: api.chats, staleTime: 15_000 });
}

// ---------------------------------------------------------------------------------------------
// Chats

/** A random UUID; crypto.randomUUID exists only in secure contexts (not plain http on a LAN). */
export function newId(): string {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

export function chatTitle(chat: { title: string }): string {
  return chat.title.length > 0 ? chat.title : "New chat";
}

/** A chat's title from its first message: the first ~60 characters, cut at a word. */
export function autoTitle(text: string, images: number): string {
  const flat = text.replace(/\s+/g, " ").trim();
  if (flat.length === 0) return images > 0 ? "Image" : "New chat";
  if (flat.length <= TITLE_CHARS) return flat;
  const cut = flat.slice(0, TITLE_CHARS);
  const space = cut.lastIndexOf(" ");
  return `${(space > TITLE_CHARS / 2 ? cut.slice(0, space) : cut).trimEnd()}…`;
}

/** How the page names a configuration: its model id. Where no configuration has this id (an attached server's model,
 * one deleted since), the model id the server answered as, when known; else "Loaded model" for no configuration. */
export function modelName(library: Library | null | undefined, configId: string | null, answeredAs?: string | null): string {
  if (configId !== null) {
    const found = findConfig(library, presentConfigId(library, configId));
    if (found) return found.config.alias;
  }
  if (answeredAs) return answeredAs;
  if (configId === null) return "Loaded model";
  return library ? "Unavailable model" : configId;
}

/** The model id a request names for a configuration (null: whatever is loaded). */
function requestModel(library: Library | undefined, configId: string | null): string | null {
  if (configId === null) return null;
  return findConfig(library, presentConfigId(library, configId))?.config.alias ?? configId;
}

/** The configuration that answered: the one the server answered as (a route can send a request to another model than
 * the chosen one), else the chosen one, else the loaded one. */
export function answeringConfig(library: Library | undefined, chosen: string | null, answeredAs: string | null): string | null {
  if (answeredAs !== null) {
    const matches = allConfigs(library).filter(({ config }) => config.alias === answeredAs);
    // Aliases are unique among configurations; the chosen one is taken if (oddly) several share it.
    const match = matches.find(({ config }) => config.id === chosen) ?? matches[0];
    if (match) return match.config.id;
  }
  if (chosen !== null) return chosen;
  const instance = getLive().instance;
  return instance && instance.state === "ready" ? instance.model_key : null;
}

export interface ImageSupport {
  allowed: boolean;
  /** Why images cannot be sent (null while the library loads). */
  note: string | null;
}

/** The configuration the launcher sends this chat to: the pinned model whatever the chat names, else the chat's own. */
export function pinnedConfig(configId: string | null, instance: InstanceInfo | null): string | null {
  const answers = instance !== null && instance.pinned && (instance.state === "ready" || instance.state === "starting");
  return answers && instance.model_key !== null ? instance.model_key : configId;
}

/** Whether the chat's model is loaded (ready or loading), as the chat page's status line says it. */
export function chatModelStatus(
  library: Library | null | undefined,
  chosen: string | null,
  instance: InstanceInfo | null,
): { state: InstanceState; label: string; hint: string } {
  const configId = chosen === null ? null : presentConfigId(library, chosen);
  const loaded = instance && instance.state !== "idle" ? instance : null;
  if (configId !== null && loaded && loaded.model_key !== configId && pinnedConfig(configId, instance) !== configId) {
    return {
      state: loaded.state,
      label: `Pinned: ${loaded.alias ?? "the loaded model"} answers`,
      hint: "Every request goes to the loaded model while it is pinned (Settings, Model routing), this chat's too",
    };
  }
  if (configId === null) {
    if (!loaded) {
      return { state: "idle", label: "Nothing loaded", hint: "The launcher loads its default model with the first message, if one is set" };
    }
    return {
      state: loaded.state,
      label: STATE_LABELS[loaded.state],
      hint: `${loaded.alias ?? "The model"}: ${loaded.phase || STATE_LABELS[loaded.state]}`,
    };
  }
  if (loaded && loaded.model_key === configId) {
    return { state: loaded.state, label: STATE_LABELS[loaded.state], hint: loaded.phase || "Loaded" };
  }
  if (instance?.pending_model === configId) {
    return { state: "starting", label: "Switching", hint: "Loads once the current model's requests finish" };
  }
  return { state: "idle", label: "Not loaded", hint: "The launcher loads it with the first message (the reply waits for the load)" };
}

/** Whether the chat's model takes images: its configuration was started with --vision. A chat that names no model
 * goes to the loaded one, else (the launcher loads it for the request) to the default model; every chat goes to a pinned
 * model. */
export function imageSupport(
  library: Library | null | undefined,
  configId: string | null,
  instance: InstanceInfo | null,
  defaultModel: string | null = null,
): ImageSupport {
  if (!library) return { allowed: false, note: null };
  let found: ReturnType<typeof findConfig>;
  const pinned = instance?.pinned === true && pinnedConfig(configId, instance) === instance.model_key;
  if (configId !== null && !pinned) {
    found = findConfig(library, presentConfigId(library, configId));
    if (!found) return { allowed: false, note: "This chat's model is no longer in the library" };
  } else {
    const loaded = instance && (instance.state === "ready" || instance.state === "starting") ? instance.model_key : null;
    // A server the launcher only attached to is not in the library (its key is attached:<port>): whether it takes
    // images is unknown, so they are allowed and the server refuses them if it cannot.
    if (instance?.attached && loaded !== null && !findConfig(library, loaded)) return { allowed: true, note: null };
    found = findConfig(library, loaded ?? defaultModel);
    if (!found) return { allowed: false, note: "To send images, load a model with Vision turned on (Models, Configure)" };
  }
  return found.config.vision
    ? { allowed: true, note: null }
    : { allowed: false, note: `${found.config.alias} has Vision turned off, so it takes no images: turn it on under Configure` };
}

function normalizeOptions(raw: unknown): ChatOptions {
  const value = (typeof raw === "object" && raw !== null ? raw : {}) as Partial<Record<keyof ChatOptions, unknown>>;
  return {
    temperature: num(value.temperature),
    max_tokens: num(value.max_tokens),
    // A chat stored by an earlier launcher held true or false: true was every chat's start, chosen or not.
    thinking: value.thinking === "on" || value.thinking === "off" ? value.thinking : value.thinking === false ? "off" : null,
  };
}

function normalizeMessage(raw: unknown): ChatMessage | null {
  if (typeof raw !== "object" || raw === null) return null;
  const value = raw as Partial<Record<keyof ChatMessage, unknown>>;
  const role = value.role === "user" ? "user" : value.role === "assistant" ? "assistant" : null;
  if (role === null) return null;
  return {
    id: typeof value.id === "string" && value.id.length > 0 ? value.id : newId(),
    role,
    content: typeof value.content === "string" ? value.content : "",
    images: Array.isArray(value.images) ? value.images.filter((image): image is string => typeof image === "string") : [],
    reasoning: typeof value.reasoning === "string" && value.reasoning.length > 0 ? value.reasoning : null,
    stats: typeof value.stats === "object" && value.stats !== null ? (value.stats as ChatStats) : null,
    model: typeof value.model === "string" && value.model.length > 0 ? value.model : null,
    ...(typeof value.answered_as === "string" && value.answered_as.length > 0 ? { answered_as: value.answered_as } : {}),
    error: typeof value.error === "string" && value.error.length > 0 ? value.error : null,
    finish_reason: typeof value.finish_reason === "string" && value.finish_reason.length > 0 ? value.finish_reason : null,
    t: num(value.t) ?? 0,
  };
}

/** A stored chat as this page uses it (files written by hand or an older launcher may lack
 * fields). */
function normalizeChat(raw: Chat, id: string): Chat {
  if (typeof raw !== "object" || raw === null) throw new Error("it is not a chat object");
  const now = Date.now();
  return {
    id,
    title: typeof raw.title === "string" ? raw.title : "",
    model: typeof raw.model === "string" && raw.model.length > 0 ? raw.model : null,
    created_at: num(raw.created_at) ?? now,
    updated_at: num(raw.updated_at) ?? now,
    revision: num(raw.revision) ?? 0,
    system_prompt: typeof raw.system_prompt === "string" ? raw.system_prompt : "",
    options: normalizeOptions(raw.options),
    messages: Array.isArray(raw.messages)
      ? raw.messages.map(normalizeMessage).filter((message): message is ChatMessage => message !== null)
      : [],
  };
}

type ChatDefaults = Pick<Chat, "model" | "options">;

function readDefaults(): ChatDefaults {
  const text = readStorage(DEFAULTS_KEY);
  if (text) {
    try {
      const value = JSON.parse(text) as { model?: unknown; options?: unknown };
      return { model: typeof value.model === "string" ? value.model : null, options: normalizeOptions(value.options) };
    } catch {
      // ignore a damaged entry
    }
  }
  return { model: null, options: { ...DEFAULT_OPTIONS } };
}

function rememberDefaults(chat: ChatDefaults): void {
  writeStorage(DEFAULTS_KEY, JSON.stringify({ model: chat.model, options: chat.options }));
}

function blankChat(id: string, defaults: ChatDefaults): Chat {
  const now = Date.now();
  return {
    id,
    title: "",
    model: defaults.model,
    created_at: now,
    updated_at: now,
    revision: 0,
    system_prompt: "",
    options: { ...defaults.options },
    messages: [],
  };
}

export function summaryOf(chat: Chat): ChatSummary {
  return {
    id: chat.id,
    title: chat.title,
    model: chat.model,
    messages: chat.messages.length,
    created_at: chat.created_at,
    updated_at: chat.updated_at,
    revision: chat.revision,
  };
}

function isSummary(value: unknown): value is ChatSummary {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as { id?: unknown }).id === "string" &&
    typeof (value as { revision?: unknown }).revision === "number"
  );
}

/** A new chat, kept in the page until something is sent in it. Starts with the model and options
 * of `from` (else those of the last chat used). Returns its id. */
export function createDraft(from?: ChatDefaults | null): string {
  const chat = blankChat(newId(), from ?? readDefaults());
  putEntry({ chat, saved: false, reply: null });
  return chat.id;
}

const unsent = (entry: ChatEntry): boolean => !entry.saved && entry.chat.messages.length === 0 && entry.reply === null;

/** Whether a new chat holds something of the user's: typed or attached and not sent, or a setting they changed. */
function holdsInput(id: string): boolean {
  return composerDrafts.has(id) || imageReads.has(id) || editGeneration.has(id);
}

/** Drops a new chat nothing was sent in or typed into (the page moved to another). */
export function discardDraft(id: string): void {
  const entry = store.entries[id];
  if (entry && unsent(entry) && !holdsInput(id)) dropEntry(id);
}

/** A new chat left with something in it, for New chat and the chat list to return to; null when there is none. */
export function keptDraft(): string | null {
  return Object.values(store.entries).find((entry) => unsent(entry) && holdsInput(entry.chat.id))?.chat.id ?? null;
}

/** The chat the page showed last (this visit). */
let lastOpen: string | null = null;

export function lastOpenChat(): string | null {
  return lastOpen;
}

const opening = new Map<string, Promise<void>>();

function hasLocalChanges(id: string, entry: ChatEntry): boolean {
  return !entry.saved || entry.reply !== null || saveTimers.has(id) || saving.has(id) || failedSaves.has(id);
}

/** Reads a stored chat into the page (again when it is open already and nothing local is
 * pending, since another browser may have changed it). An id the launcher does not know becomes a
 * new chat (a page reloaded on a chat nothing was sent in yet). */
export function openChat(id: string): Promise<void> {
  lastOpen = id;
  const pending = opening.get(id);
  if (pending) return pending;
  const known = store.entries[id];
  if (known && hasLocalChanges(id, known)) return Promise.resolve();
  const promise = api
    .chat(id)
    .then(
      (raw) => {
        const current = store.entries[id];
        const chat = normalizeChat(raw, id);
        // The server's revision orders the copies; the browser's clock (updated_at) may be behind or ahead.
        if (current && (hasLocalChanges(id, current) || current.chat.revision >= chat.revision)) return;
        putEntry({ chat, saved: true, reply: null });
        clearFailure(id);
      },
      (error: unknown) => {
        if (store.entries[id]) return;
        if (error instanceof ApiFailure && error.status === 404) {
          putEntry({ chat: blankChat(id, readDefaults()), saved: false, reply: null });
          clearFailure(id);
        } else {
          setFailure(id, errorMessage(error));
        }
      },
    )
    .catch((error: unknown) => {
      // The stored chat could not be read as a chat (a null or a wrong shape): say so instead of staying on Opening.
      if (!store.entries[id]) setFailure(id, `The stored chat cannot be read: ${errorMessage(error)}`);
    })
    .finally(() => opening.delete(id));
  opening.set(id, promise);
  return promise;
}

export function retryOpen(id: string): Promise<void> {
  clearFailure(id);
  return openChat(id);
}

// ---------------------------------------------------------------------------------------------
// Saving

const saveTimers = new Map<string, number>();
/** Counts the edits the user made to a chat on this page (a changed setting, a turn sent), so that a reload of the
 * stored chat can tell whether it would drop one made after it was asked for. */
const editGeneration = new Map<string, number>();
function noteEdit(id: string): void {
  editGeneration.set(id, (editGeneration.get(id) ?? 0) + 1);
}
const saving = new Map<string, { again: boolean; done: Promise<void> }>();
/** The page's copy of a chat being deleted, kept up to date with a save that finishes meanwhile (removeChat). */
const pendingDeletes = new Map<string, ChatEntry>();
/** Chats whose stored copy changed elsewhere (another tab or browser saved since this page read it): this page's
 * copy is not saved until it is reloaded, since a whole-chat save would replace the newer one. */
const stale = new Set<string>();
/** Chats whose last save failed (not a conflict), with the number of failures in a row: their turns are not stored.
 * A save that failed for want of the launcher (offline, a server error) is retried, with growing waits. */
const failedSaves = new Map<string, number>();
/** The first retry of a failed save comes this long after the failure; each later one waits twice as long, up to 16 times this. */
const RETRY_SAVE_MS = 10_000;

function warnStale(qc: QueryClient, id: string): void {
  toast.error("This chat was changed in another tab or browser, so this copy is not saved.", {
    id: `chat-stale-${id}`,
    duration: 15_000,
    action: { label: "Load the saved chat", onClick: () => void reloadChat(qc, id) },
    cancel: { label: "Keep this copy", onClick: () => undefined },
  });
}

/** Replaces the page's copy of a chat with the stored one (what this page held and had not saved is dropped). The
 * stored chat is read first: if that fails the page's copy is kept, since it may be the only one of its turns. */
export async function reloadChat(qc: QueryClient, id: string): Promise<void> {
  // An edit made while the saves finish or the stored chat is read is newer than what was asked to be dropped.
  const generation = editGeneration.get(id) ?? 0;
  stopReply(id);
  await saving.get(id)?.done;
  let raw: Chat;
  try {
    raw = await api.chat(id);
  } catch (error) {
    toast.error(`The saved chat could not be loaded, so this copy is kept: ${errorMessage(error)}`);
    return;
  }
  // Without an edit since, a save still due is of what the reload drops. An edit made since has its own save due (or
  // running), which must stay: this copy is kept, and nothing else would store it.
  const edited = () => (editGeneration.get(id) ?? 0) !== generation;
  if (!edited()) cancelSaveTimer(id);
  while (saving.has(id)) await saving.get(id)?.done;
  if (edited()) {
    toast.error("The chat was edited while the saved one was loaded, so this copy is kept.");
    return;
  }
  cancelSaveTimer(id); // the retry of a save that failed meanwhile
  stale.delete(id);
  failedSaves.delete(id);
  putEntry({ chat: normalizeChat(raw, id), saved: true, reply: null });
  clearFailure(id);
  void qc.invalidateQueries({ queryKey: CHATS_KEY });
}

function cancelSaveTimer(id: string): void {
  const timer = saveTimers.get(id);
  if (timer !== undefined) {
    window.clearTimeout(timer);
    saveTimers.delete(id);
  }
}

/** The chat as stored: a streaming reply is saved once it ends. */
function storedChat(entry: ChatEntry): Chat {
  if (entry.reply === null) return entry.chat;
  const streamingId = entry.reply.message_id;
  const { superseded } = entry.reply;
  const kept = entry.chat.messages
    .filter((message) => message.id !== streamingId)
    .map((message) => (superseded !== null && message.id === superseded.message.id ? superseded.message : message));
  // A regenerated reply (or an edited turn) replaces the old one only once it is complete: the old one stays stored meanwhile.
  return { ...entry.chat, title: superseded?.title ?? entry.chat.title, messages: [...kept, ...entry.reply.previous] };
}

function upsertSummary(qc: QueryClient, summary: ChatSummary): void {
  const list = qc.getQueryData<ChatSummary[]>(CHATS_KEY);
  if (!list) {
    void qc.invalidateQueries({ queryKey: CHATS_KEY });
    return;
  }
  const next = [summary, ...list.filter((item) => item.id !== summary.id)].sort((a, b) => b.updated_at - a.updated_at);
  qc.setQueryData<ChatSummary[]>(CHATS_KEY, next);
}

/** Saves the chat now. Saves never overlap: a change during one is saved right after it. */
function persist(qc: QueryClient, id: string): Promise<void> {
  cancelSaveTimer(id);
  const running = saving.get(id);
  if (running) {
    running.again = true;
    return running.done;
  }
  if (stale.has(id)) {
    warnStale(qc, id);
    return Promise.resolve();
  }
  const slot = { again: false, done: Promise.resolve() };
  slot.done = (async () => {
    try {
      do {
        slot.again = false;
        const entry = store.entries[id];
        if (!entry || (!entry.saved && entry.chat.messages.length === 0)) break;
        const chat = { ...storedChat(entry), updated_at: Date.now() };
        const answer = await api.saveChat(chat);
        // Deleted meanwhile: removeChat deletes it once this save is done. If that delete fails the page's copy comes
        // back, and it must be the one this save made (its revision), or its next save would be refused as stale.
        if (!store.entries[id]) {
          const removing = pendingDeletes.get(id);
          if (removing) {
            const stored = isSummary(answer) ? answer.revision : chat.revision;
            pendingDeletes.set(id, { ...removing, saved: true, chat: { ...removing.chat, updated_at: chat.updated_at, revision: stored } });
          }
          break;
        }
        failedSaves.delete(id);
        // The save made the stored chat one revision on: the next save is made from that one.
        const revision = isSummary(answer) ? answer.revision : chat.revision;
        patchEntry(id, (current) => ({
          ...current,
          saved: true,
          chat: { ...current.chat, updated_at: chat.updated_at, revision },
        }));
        upsertSummary(qc, isSummary(answer) ? answer : summaryOf(chat));
      } while (slot.again);
    } catch (error) {
      if (error instanceof ApiFailure && error.status === 409) {
        stale.add(id);
        warnStale(qc, id);
      } else {
        // A refusal (a 4xx: too large, invalid, sign-in) would be refused again: only the launcher not answering or
        // failing (offline, 5xx) is worth trying again; nothing else would save the chat before an edit that may never come.
        const again = !(error instanceof ApiFailure) || error.status === 0 || error.status >= 500;
        toast.error(`The chat was not saved${again ? " (it is tried again)" : ""}: ${errorMessage(error)}`, { id: `chat-save-${id}` });
        if (store.entries[id]) {
          const failures = (failedSaves.get(id) ?? 0) + 1;
          failedSaves.set(id, failures);
          if (again) persistLater(qc, id, RETRY_SAVE_MS * 2 ** Math.min(failures - 1, 4));
        }
      }
    }
  })().finally(() => saving.delete(id));
  saving.set(id, slot);
  return slot.done;
}

function persistLater(qc: QueryClient, id: string, delay = SAVE_DELAY_MS): void {
  cancelSaveTimer(id);
  saveTimers.set(
    id,
    window.setTimeout(() => {
      saveTimers.delete(id);
      void persist(qc, id);
    }, delay),
  );
}

function updateChat(qc: QueryClient, id: string, change: (chat: Chat) => Chat, when: "now" | "later"): void {
  const entry = store.entries[id];
  if (!entry) return;
  const chat = change(entry.chat);
  if (chat === entry.chat) return;
  noteEdit(id);
  putEntry({ ...entry, chat });
  if (chat.model !== entry.chat.model || chat.options !== entry.chat.options) rememberDefaults(chat);
  if (entry.saved) upsertSummary(qc, summaryOf({ ...storedChat({ ...entry, chat }), updated_at: Date.now() }));
  if (when === "now") void persist(qc, id);
  else persistLater(qc, id);
}

export function setChatModel(qc: QueryClient, id: string, model: string | null): void {
  updateChat(qc, id, (chat) => (chat.model === model ? chat : { ...chat, model }), "now");
}

export function setChatSettings(
  qc: QueryClient,
  id: string,
  patch: { system_prompt?: string; options?: ChatOptions },
): void {
  updateChat(qc, id, (chat) => ({ ...chat, ...patch }), "later");
}

const renames = new Map<string, Promise<void>>();

/** Renames run one after another per chat, so each response is applied in the order the titles were asked for: a
 * slow earlier response cannot overwrite a later title, and each rename follows the revision the one before made. */
export function renameChat(qc: QueryClient, id: string, title: string): Promise<void> {
  const run = (renames.get(id) ?? Promise.resolve()).then(() => renameNow(qc, id, title));
  renames.set(id, run);
  void run.finally(() => {
    if (renames.get(id) === run) renames.delete(id);
  });
  return run;
}

/** A renamed chat keeps its name when an edited message gets no reply and the chat goes back to what it was. */
function retitleSuperseded(id: string, title: string): void {
  patchEntry(id, (entry) =>
    entry.reply?.superseded ? { ...entry, reply: { ...entry.reply, superseded: { ...entry.reply.superseded, title } } } : entry,
  );
}

async function renameNow(qc: QueryClient, id: string, title: string): Promise<void> {
  const text = title.replace(/\s+/g, " ").trim();
  if (text.length === 0) return;
  if (!store.entries[id]) await openChat(id);
  const entry = store.entries[id];
  if (!entry) {
    toast.error(store.failures[id] ?? "The chat could not be opened");
    return;
  }
  if (entry.chat.title === text) return;
  if (!entry.saved) {
    // Nothing of it is stored yet: an ordinary save carries the title.
    retitleSuperseded(id, text);
    updateChat(qc, id, (chat) => ({ ...chat, title: text }), "now");
    return;
  }
  // A stored chat: only its title changes, on the server, whatever turns another tab has saved since this page read
  // it. (A whole-chat save of this page's copy would replace them.) What this page has to save goes first, so the
  // save that follows is not made from a revision the rename passed.
  if (hasLocalChanges(id, entry)) await persist(qc, id); // also ends the timer of a save that is due
  const before = store.entries[id];
  if (!before) return;
  try {
    const summary = await api.renameChat(id, text);
    const current = store.entries[id];
    if (!current) return;
    const inStep = summary.revision === current.chat.revision + 1;
    retitleSuperseded(id, text);
    patchEntry(id, (held) => ({
      ...held,
      chat: {
        ...held.chat,
        title: text,
        updated_at: summary.updated_at,
        // This page's copy is the one the rename followed: the revision moves on with it. Otherwise another tab saved
        // in between, and this copy keeps its older revision so that its next save is refused, not applied over it.
        revision: inStep ? summary.revision : held.chat.revision,
      },
    }));
    upsertSummary(qc, summary);
    if (!inStep) {
      if (current.reply === null && !hasLocalChanges(id, current)) {
        await reloadChat(qc, id);
      } else {
        stale.add(id);
        warnStale(qc, id);
      }
    }
  } catch (error) {
    toast.error(`The chat was not renamed: ${errorMessage(error)}`);
  }
}

export async function removeChat(qc: QueryClient, id: string): Promise<void> {
  stopReply(id);
  const hadPendingSave = saveTimers.has(id) || failedSaves.has(id);
  cancelSaveTimer(id);
  const original = store.entries[id];
  if (original) pendingDeletes.set(id, original);
  dropEntry(id);
  clearFailure(id);
  qc.setQueryData<ChatSummary[]>(CHATS_KEY, (list) => list?.filter((item) => item.id !== id));
  // A save still running would store it again after the delete.
  await saving.get(id)?.done;
  const entry = pendingDeletes.get(id);
  pendingDeletes.delete(id);
  if (entry && !entry.saved && entry.chat.messages.length === 0) return;
  try {
    await api.deleteChat(id);
  } catch (error) {
    if (error instanceof ApiFailure && error.status === 404) return;
    toast.error(`The chat was not deleted: ${errorMessage(error)}`);
    // The chat is still stored: the page's copy (with what it had not saved yet) comes back.
    if (entry && !store.entries[id]) {
      const interrupted = entry.reply;
      putEntry({
        ...entry,
        reply: null,
        chat: interrupted ? withMessage(entry.chat, interrupted.message_id, { error: "Stopped before the reply ended." }) : entry.chat,
      });
      if (hadPendingSave || interrupted) persistLater(qc, id);
    }
    void qc.invalidateQueries({ queryKey: CHATS_KEY });
  }
}

/** Deletes a message and returns what puts it back where it was; null when nothing was deleted (a reply is running). The
 * undo, too, does nothing while a reply runs, and returns whether the message is back. */
export function deleteMessage(qc: QueryClient, id: string, messageId: string): (() => boolean) | null {
  const entry = store.entries[id];
  const at = entry?.chat.messages.findIndex((message) => message.id === messageId) ?? -1;
  if (!entry || entry.reply || at < 0) return null;
  const removed = entry.chat.messages[at];
  updateChat(qc, id, (chat) => ({ ...chat, messages: chat.messages.filter((message) => message.id !== messageId) }), "now");
  return () => {
    const now = store.entries[id];
    if (!now || now.reply) return false;
    updateChat(
      qc,
      id,
      (chat) =>
        chat.messages.some((message) => message.id === messageId)
          ? chat
          : { ...chat, messages: [...chat.messages.slice(0, at), removed, ...chat.messages.slice(at)] },
      "now",
    );
    return true;
  };
}

// ---------------------------------------------------------------------------------------------
// Sending

const controllers = new Map<string, AbortController>();

/** Stops the reply streaming into a chat; what arrived is kept. */
export function stopReply(id: string): void {
  controllers.get(id)?.abort();
}

/** The bytes a text takes in the store's JSON (UTF-8, with the escapes of quotes, backslashes and control characters). */
export function jsonTextBytes(text: string): number {
  let bytes = 0;
  for (let i = 0; i < text.length; i += 1) {
    const unit = text.charCodeAt(i);
    if (unit < 0x20) bytes += unit === 8 || unit === 9 || unit === 10 || unit === 12 || unit === 13 ? 2 : 6;
    else if (unit === 0x22 || unit === 0x5c) bytes += 2;
    else if (unit < 0x80) bytes += 1;
    else if (unit < 0x800) bytes += 2;
    else if (unit >= 0xd800 && unit <= 0xdbff && i + 1 < text.length && (text.charCodeAt(i + 1) & 0xfc00) === 0xdc00) {
      bytes += 4; // a surrogate pair is one 4-byte character
      i += 1;
    } else bytes += 3;
  }
  return bytes;
}

/** The size the launcher's chat store counts for a chat (its JSON; the data: URLs of the images dominate it). */
export function chatBytes(messages: readonly ChatMessage[]): number {
  let total = 0;
  for (const message of messages) {
    total += 1024 + jsonTextBytes(message.content) + (message.reasoning === null ? 0 : jsonTextBytes(message.reasoning));
    for (const image of message.images) total += image.length;
  }
  return total;
}

/** The launcher refuses to store a chat larger than this (256 MB, images included). */
export const MAX_CHAT_BYTES = 256 * 1024 * 1024;

/** Sends the user's turn; false when it was not sent (the caller keeps the draft). */
export function sendMessage(qc: QueryClient, id: string, text: string, images: string[]): boolean {
  const entry = store.entries[id];
  if (!entry || entry.reply) return false;
  const user: ChatMessage = {
    id: newId(),
    role: "user",
    content: text,
    images,
    reasoning: null,
    stats: null,
    model: null,
    error: null,
    t: Date.now(),
  };
  // A chat the launcher would always refuse to store is not grown past its limit (the reply would be lost with it).
  if (chatBytes([...entry.chat.messages, user]) > MAX_CHAT_BYTES) {
    toast.error("This chat would be larger than the launcher stores (256 MB, images included). Remove images or start a new chat.");
    return false;
  }
  const title = entry.chat.title.length > 0 ? entry.chat.title : autoTitle(text, images.length);
  startReply(qc, { ...entry.chat, title, messages: [...entry.chat.messages, user] });
  return true;
}

/** Answers the last user message again (replacing the reply after it). */
export function regenerate(qc: QueryClient, id: string): void {
  const entry = store.entries[id];
  if (!entry || entry.reply) return;
  const messages = [...entry.chat.messages];
  const previous: ChatMessage[] = [];
  while (messages.length > 0 && messages[messages.length - 1].role === "assistant") previous.unshift(messages.pop()!);
  if (messages.length === 0) return;
  startReply(qc, { ...entry.chat, messages }, previous);
}

/** Replaces a user message's text, drops everything after it and asks again; false when it was not taken (a reply is
 * running): the caller keeps the text. */
export function editAndResend(qc: QueryClient, id: string, messageId: string, text: string): boolean {
  const entry = store.entries[id];
  if (!entry || entry.reply) return false;
  const { chat } = entry;
  const index = chat.messages.findIndex((message) => message.id === messageId && message.role === "user");
  if (index < 0) return false;
  const old = chat.messages[index];
  const firstUser = chat.messages.find((message) => message.role === "user");
  const title =
    firstUser?.id === messageId && chat.title === autoTitle(old.content, old.images.length)
      ? autoTitle(text, old.images.length)
      : chat.title;
  // The turns after it stay stored (and come back) until the edited turn has a reply: a refusal or an empty answer
  // must not cost the conversation that followed.
  startReply(
    qc,
    { ...chat, title, messages: [...chat.messages.slice(0, index), { ...old, content: text, t: Date.now() }] },
    chat.messages.slice(index + 1),
    { message: old, title: chat.title },
  );
  return true;
}

type RequestContent = string | ({ type: "text"; text: string } | { type: "image_url"; image_url: { url: string } })[];

interface RequestMessage {
  role: string;
  content: RequestContent;
  reasoning_content?: string;
}

/** `keepsThinking`: the model that answers keeps earlier thinking in its prompt (--preserve-thinking). It gets the thinking back
 * with each reply: without it the history is another text than the one the model wrote, and every turn reads the last reply again. */
function requestMessages(systemPrompt: string, history: readonly ChatMessage[], keepsThinking: boolean): RequestMessage[] {
  const messages: RequestMessage[] = [];
  if (systemPrompt.trim().length > 0) messages.push({ role: "system", content: systemPrompt });
  for (const message of history) {
    if (message.role === "user") {
      if (message.images.length === 0) {
        messages.push({ role: "user", content: message.content });
      } else {
        const parts: Exclude<RequestContent, string> = [];
        if (message.content.length > 0) parts.push({ type: "text", text: message.content });
        for (const url of message.images) parts.push({ type: "image_url", image_url: { url } });
        messages.push({ role: "user", content: parts });
      }
    } else if (message.content.length > 0 && message.error === null) {
      // Failed (an error, or a stream that ended early) and empty replies are left out. A reply the user stopped has no
      // error: what arrived is a reply like any other.
      const reply: RequestMessage = { role: "assistant", content: message.content };
      if (keepsThinking && message.reasoning !== null) reply.reasoning_content = message.reasoning;
      messages.push(reply);
    }
  }
  return messages;
}

/** The thinking choice as the request carries it: nothing for the default. `alwaysThinks`: Mistral 5, which has no
 * reasoning-off mode and refuses enable_thinking false; low effort is its way to think less. */
function thinkingFields(choice: ChatOptions["thinking"], alwaysThinks: boolean): Record<string, unknown> {
  if (choice === null) return {};
  if (choice === "off" && alwaysThinks) return { reasoning_effort: "low" };
  return { chat_template_kwargs: { enable_thinking: choice === "on" } };
}

function requestBody(
  chat: Chat,
  history: readonly ChatMessage[],
  model: string | null,
  alwaysThinks: boolean,
  keepsThinking: boolean,
): Record<string, unknown> {
  const body: Record<string, unknown> = {
    messages: requestMessages(chat.system_prompt, history, keepsThinking),
    stream: true,
    stream_options: { include_usage: true },
    return_progress: true,
    timings_per_token: true,
    ...thinkingFields(chat.options.thinking, alwaysThinks),
  };
  if (model !== null) body.model = model;
  if (chat.options.temperature !== null) body.temperature = chat.options.temperature;
  if (chat.options.max_tokens !== null) body.max_tokens = chat.options.max_tokens;
  return body;
}

/** Adds an empty assistant message to `chat` (the entry's new content), saves the user's turn and
 * streams the reply into it. */
function startReply(
  qc: QueryClient,
  chat: Chat,
  previous: readonly ChatMessage[] = [],
  superseded: ChatReply["superseded"] = null,
): void {
  const entry = store.entries[chat.id];
  if (!entry || entry.reply) return;
  noteEdit(chat.id);
  const library = qc.getQueryData<Library>(["library"]);
  const history = chat.messages;
  const assistant: ChatMessage = {
    id: newId(),
    role: "assistant",
    content: "",
    images: [],
    reasoning: null,
    stats: null,
    model: chat.model,
    error: null,
    t: Date.now(),
  };
  const tracker = new ReplyTracker(Date.now());
  // The model that will answer, as far as the page knows it: a pinned one, the chat's, the loaded one, the default.
  const instance = getLive().instance;
  const loaded = instance && (instance.state === "ready" || instance.state === "starting") ? instance.model_key : null;
  const answering = pinnedConfig(chat.model, instance) ?? loaded ?? qc.getQueryData<Settings>(["settings"])?.default_model ?? null;
  const found = answering === null ? null : findConfig(library, presentConfigId(library, answering));
  const alwaysThinks = found?.model.model_type === "mistral_large5";
  const keepsThinking = found?.config.args.includes("--preserve-thinking") ?? false;
  putEntry({
    ...entry,
    chat: { ...chat, messages: [...history, assistant] },
    reply: { message_id: assistant.id, live: tracker.live(), previous, superseded },
  });
  rememberDefaults(chat);
  // A regeneration or an edit changes nothing stored until its reply ends (the old turns stay stored meanwhile).
  if (previous.length === 0 && superseded === null) void persist(qc, chat.id);
  const body = requestBody(chat, history, requestModel(library, chat.model), alwaysThinks, keepsThinking);
  void streamReply(qc, chat.id, assistant.id, tracker, body);
}

async function streamReply(
  qc: QueryClient,
  chatId: string,
  messageId: string,
  tracker: ReplyTracker,
  body: Record<string, unknown>,
): Promise<void> {
  const controller = new AbortController();
  controllers.set(chatId, controller);
  const started = performance.now();
  let flushTimer: number | undefined;
  const flush = (): void => {
    flushTimer = undefined;
    patchEntry(chatId, (entry) =>
      entry.reply?.message_id !== messageId
        ? entry
        : {
            ...entry,
            chat: withMessage(entry.chat, messageId, {
              content: tracker.content,
              reasoning: tracker.reasoning.length > 0 ? tracker.reasoning : null,
            }),
            reply: { ...entry.reply, live: tracker.live() },
          },
    );
  };

  let error: string | null = null;
  let received = false;
  // The stream's own end ([DONE]) was seen: without it a body that closes is a stream that was cut.
  let completed = false;
  // A data frame that was not JSON was skipped: the text kept may lack a piece of the answer.
  let malformed = false;
  try {
    const response = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    if (!response.ok) {
      error = await responseError(response);
    } else if (!response.body) {
      error = "The server answered without a stream";
    } else {
      for await (const data of sseData(response.body)) {
        if (data === "[DONE]") {
          completed = true;
          break;
        }
        let chunk: StreamChunk;
        try {
          chunk = JSON.parse(data) as StreamChunk;
        } catch {
          malformed = true;
          continue;
        }
        if (typeof chunk !== "object" || chunk === null) continue;
        received = true;
        error = tracker.add(chunk, performance.now() - started);
        if (error !== null) break;
        if (flushTimer === undefined) flushTimer = window.setTimeout(flush, FLUSH_MS);
      }
    }
  } catch (caught) {
    if (!controller.signal.aborted) {
      error = caught instanceof TypeError
        ? received
          ? "The connection to the launcher was lost"
          : "The launcher is not reachable"
        : errorMessage(caught);
    }
  } finally {
    controllers.delete(chatId);
    if (flushTimer !== undefined) window.clearTimeout(flushTimer);
  }
  if (error === null && controller.signal.aborted && tracker.empty) error = "Stopped before the reply began.";
  // What arrived is kept, marked as interrupted: it is not the model's whole answer.
  if (error === null && !controller.signal.aborted && !completed) {
    error = tracker.empty ? "The connection closed before the reply began." : "The reply was cut short: the connection closed before it ended.";
  }
  if (error === null && !controller.signal.aborted && tracker.empty) error = "The model sent an empty reply.";
  if (error === null && malformed && !controller.signal.aborted) {
    error = "The reply is incomplete: a part of the stream could not be read.";
  }

  const totalMs = performance.now() - started;
  const library = qc.getQueryData<Library>(["library"]);
  patchEntry(chatId, (entry) => {
    if (entry.reply?.message_id !== messageId) return entry;
    // A regeneration or an edit that got nothing back leaves the earlier reply (or turns) in place (and says why).
    const { superseded } = entry.reply;
    if (error !== null && tracker.empty && (entry.reply.previous.length > 0 || superseded !== null)) {
      if (!controller.signal.aborted) toast.error(`${superseded !== null ? "The edited message was not answered" : "The reply was not regenerated"}: ${error}`);
      return { ...entry, reply: null, chat: storedChat(entry) };
    }
    const chosen = entry.chat.messages.find((message) => message.id === messageId)?.model ?? null;
    return {
      ...entry,
      reply: null,
      chat: withMessage(entry.chat, messageId, {
        content: tracker.content,
        reasoning: tracker.reasoning.length > 0 ? tracker.reasoning : null,
        stats: tracker.stats(totalMs),
        model: answeringConfig(library, chosen, tracker.model),
        ...(tracker.model !== null ? { answered_as: tracker.model } : {}),
        error,
        // Kept with the stored reply; a stream that was cut or failed has no reliable finish reason.
        finish_reason: error === null ? tracker.finishReason : null,
      }),
    };
  });
  await persist(qc, chatId);
}

// ---------------------------------------------------------------------------------------------
// Images

function readDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error ?? new Error("The file could not be read"));
    reader.readAsDataURL(file);
  });
}

/** Reads image files as data: URLs; PNG, JPEG, WebP and GIF up to 20 MB each. */
export async function readImages(files: readonly File[]): Promise<{ images: string[]; rejected: string[] }> {
  const images: string[] = [];
  const rejected: string[] = [];
  for (const file of files) {
    const name = file.name || "The image";
    if (!IMAGE_TYPES.has(file.type)) {
      rejected.push(`${name} is not a PNG, JPEG, WebP or GIF image`);
    } else if (file.size > MAX_IMAGE_BYTES) {
      rejected.push(`${name} is larger than 20 MB`);
    } else {
      try {
        images.push(await readDataUrl(file));
      } catch (error) {
        rejected.push(`${name}: ${errorMessage(error)}`);
      }
    }
  }
  return { images, rejected };
}
