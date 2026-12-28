// What the chat page must not lose or send unasked, through lib/chat.ts with a mocked fetch: the Thinking choice
// (IC-D251), a new chat that holds something (IC-D252), who answered (IC-D255), an edit pressed while a reply runs
// (IC-D258) and a rename while an edited message waits (IC-D259). Run by `npm test` (scripts/test.mjs).
import { QueryClient } from "@tanstack/react-query";

import type { Library } from "@/lib/api-types";
import {
  chatEntry,
  createDraft,
  discardDraft,
  editAndResend,
  imageSupport,
  keptDraft,
  modelName,
  renameChat,
  sendMessage,
  setChatModel,
  setChatSettings,
  stopReply,
} from "@/lib/chat";
import { composerDrafts } from "@/lib/composer-drafts";

/** IC-D375: a chat keeps the id its model had; the library says which one it has now. */
function followsAnUpdatedModel(check: (ok: boolean, what: string) => void): void {
  const config = (id: string, alias: string) => ({ id, alias, vision: true });
  const library = {
    models: [{ key: "new", name: "M", configs: [config("new", "m-alias"), config("new@1", "m-second")] }],
    former_ids: { old: "new" },
  } as unknown as Library;
  check(modelName(library, "old") === "m-alias" && modelName(library, "old@1") === "m-second", "a chat of an updated model has lost its name");
  check(modelName(library, "old@2") === "Unavailable model" && modelName(library, "other") === "Unavailable model", "an id that leads nowhere has a name");
  check(imageSupport(library, "old", null).allowed, "a chat of an updated model takes no images");
}

interface Stored {
  id: string;
  title: string;
  revision: number;
  messages: { content: string; answered_as?: string | null }[];
}

export async function run(): Promise<string[]> {
  const failures: string[] = [];
  const check = (ok: boolean, what: string) => {
    if (!ok) failures.push(what);
  };
  const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
  followsAnUpdatedModel(check);
  const until = async (done: () => boolean, ms = 5000): Promise<void> => {
    const limit = Date.now() + ms;
    while (!done() && Date.now() < limit) await sleep(5);
  };

  const g = globalThis as unknown as Record<string, unknown>;
  const memory = new Map<string, string>();
  g.window = {
    setTimeout: (fn: () => void, ms: number) => setTimeout(fn, ms),
    clearTimeout: (id: number) => clearTimeout(id),
    localStorage: {
      getItem: (key: string) => memory.get(key) ?? null,
      setItem: (key: string, value: string) => void memory.set(key, value),
      removeItem: (key: string) => void memory.delete(key),
    },
  };
  const json = (value: unknown, status = 200) =>
    new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } });
  const db = new Map<string, Stored>();
  const requests: Record<string, unknown>[] = [];
  // "answer": a whole reply; "hold": nothing until the reply is stopped.
  let script: "answer" | "hold" = "answer";
  g.fetch = async (input: string, init?: { method?: string; body?: string; signal?: AbortSignal }) => {
    const url = String(input);
    if (url === "/v1/chat/completions") {
      requests.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
      const events = [
        `data: ${JSON.stringify({ model: "served-model", choices: [{ delta: { content: "yes" } }] })}\n\n`,
        "data: [DONE]\n\n",
      ];
      const held = script === "hold";
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          if (held) {
            init?.signal?.addEventListener("abort", () => controller.error(new DOMException("Aborted", "AbortError")));
            return;
          }
          for (const event of events) controller.enqueue(new TextEncoder().encode(event));
          controller.close();
        },
      });
      return new Response(body, { status: 200 });
    }
    const match = /\/launcher\/api\/chats\/([^/]+)(\/rename)?$/.exec(url);
    if (!match) return json({ error: { message: "unexpected" } }, 404);
    const id = match[1];
    const stored = db.get(id);
    if (match[2] !== undefined && stored) {
      stored.title = (JSON.parse(String(init?.body)) as { title: string }).title;
      stored.revision += 1;
      return json({ id, title: stored.title, revision: stored.revision, updated_at: 2, created_at: 1, messages: 0, model: null });
    }
    if (init?.method === "PUT") {
      const next = { ...(JSON.parse(String(init.body)) as Stored), revision: (stored?.revision ?? 0) + 1 };
      db.set(id, next);
      return json({ id, title: next.title, revision: next.revision, updated_at: 2, created_at: 1, messages: 0, model: null });
    }
    return stored ? json(stored) : json({ error: { message: "no chat" } }, 404);
  };

  const qc = new QueryClient();
  const config = (id: string, alias: string) => ({ id, alias, args: [] as string[] });
  const nano = { key: "nano", model_type: "mistral_large5", config: config("nano", "nano-model"), configs: [config("nano", "nano-model")] };
  const other = { key: "qwen", model_type: "qwen3_5_text", config: config("qwen", "qwen-model"), configs: [config("qwen", "qwen-model")] };
  const library = { models: [nano, other] } as unknown as Library;
  qc.setQueryData(["library"], library);
  const converse = async (id: string, text: string) => {
    sendMessage(qc, id, text, []);
    await until(() => chatEntry(id)?.reply === null);
    await sleep(40);
  };
  const asked = () => {
    const request = requests.at(-1) ?? {};
    return JSON.stringify([request.chat_template_kwargs ?? null, request.reasoning_effort ?? null]);
  };

  // IC-D251: nothing is sent unless the user chose; a chat stored before held true whether or not anyone had.
  {
    const id = createDraft({ model: "qwen", options: { temperature: null, max_tokens: null, thinking: null } });
    await converse(id, "a");
    check(asked() === "[null,null]", `Default sends nothing about thinking: ${asked()}`);
    const options = chatEntry(id)!.chat.options;
    setChatSettings(qc, id, { options: { ...options, thinking: "on" } });
    await converse(id, "b");
    check(asked() === '[{"enable_thinking":true},null]', `On asks for thinking: ${asked()}`);
    setChatSettings(qc, id, { options: { ...options, thinking: "off" } });
    await converse(id, "c");
    check(asked() === '[{"enable_thinking":false},null]', `Off turns it off: ${asked()}`);
    setChatModel(qc, id, "nano");
    await converse(id, "d");
    check(asked() === '[null,"low"]', `Mistral 5 Nano cannot turn it off and is asked for low effort: ${asked()}`);

    for (const [old, now] of [
      [true, null],
      [false, "off"],
    ] as const) {
      const storedId = `old-${old}`;
      db.set(storedId, { id: storedId, title: "t", revision: 1, messages: [], options: { thinking: old } } as unknown as Stored);
      const { openChat } = await import("@/lib/chat");
      await openChat(storedId);
      check(chatEntry(storedId)?.chat.options.thinking === now, `a stored thinking ${old} reads as ${now}`);
    }
  }

  // IC-D252: a new chat that holds typed text or a changed setting stays; an untouched one goes.
  {
    const empty = createDraft();
    discardDraft(empty);
    check(chatEntry(empty) === null && keptDraft() === null, "an untouched new chat is dropped");
    const typed = createDraft();
    composerDrafts.set(typed, { text: "a long prompt", images: [], files: [] });
    discardDraft(typed);
    check(chatEntry(typed) !== null && keptDraft() === typed, "one with typed text stays and New chat can return to it");
    composerDrafts.delete(typed);
    discardDraft(typed);
    check(chatEntry(typed) === null, "until the text is gone");
    const prompted = createDraft();
    setChatSettings(qc, prompted, { system_prompt: "Be brief." });
    discardDraft(prompted);
    check(keptDraft() === prompted, "one with a system prompt stays");
    await converse(prompted, "sent");
    check(keptDraft() === null, "and is a chat like any other once something is sent");
  }

  // IC-D255: the reply keeps the model id the server answered as, shown where no configuration has its name.
  {
    const id = createDraft({ model: null, options: { temperature: null, max_tokens: null, thinking: null } });
    await converse(id, "who");
    const reply = chatEntry(id)?.chat.messages.at(-1);
    check(reply?.answered_as === "served-model" && db.get(id)?.messages.at(-1)?.answered_as === "served-model", "the answered id is stored");
    check(modelName(library, "attached:8080", "served-model") === "served-model", "an attached server's reply shows the id it answered as");
    check(modelName(library, "nano", "served-model") === "nano-model", "a configuration's reply shows the configuration's id");
    check(modelName(library, "gone", null) === "Unavailable model" && modelName(library, null) === "Loaded model", "the other names stay");
  }

  // IC-D258, IC-D259: while an edited message waits for its reply.
  {
    const id = createDraft({ model: "qwen", options: { temperature: null, max_tokens: null, thinking: null } });
    await converse(id, "the first question");
    const first = chatEntry(id)!.chat.messages[0].id;
    script = "hold";
    check(editAndResend(qc, id, first, "asked again") === true, "an edit is taken");
    check(editAndResend(qc, id, first, "and again") === false, "another is refused while its reply runs, and says so");
    await renameChat(qc, id, "A new name");
    stopReply(id);
    await until(() => chatEntry(id)?.reply === null);
    await sleep(60);
    check(chatEntry(id)?.chat.title === "A new name", `the rename stays when the edit is stopped: ${chatEntry(id)?.chat.title}`);
    check(db.get(id)?.title === "A new name", `and is stored: ${db.get(id)?.title}`);
    check(chatEntry(id)?.chat.messages[0].content === "the first question", "the unanswered edit leaves the chat as it was");
    script = "answer";
  }
  return failures;
}
