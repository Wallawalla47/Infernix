// The chat playground's streaming and saving rules, run through the production module with a mocked fetch (the
// launcher's chat API and /v1/chat/completions) and no browser: a stream that closes without [DONE] is a cut reply and
// not a success (RX-157); a failed reply is not sent back as history, a stopped one is (RX-158); a rename changes only
// the title on the server, and a save made from an older copy of a chat is refused (RX-159). Run by `npm test`
// (scripts/test.mjs).
import { QueryClient } from "@tanstack/react-query";

import { chatEntry, createDraft, renameChat, sendMessage, stopReply } from "@/lib/chat";

type Stored = { id: string; title: string; messages: { role: string; content: string; error: string | null }[]; revision: number };

export async function run(): Promise<string[]> {
  const failures: string[] = [];
  const check = (ok: boolean, what: string) => {
    if (!ok) failures.push(what);
  };
  const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
  const until = async (done: () => boolean, ms = 5000): Promise<boolean> => {
    const limit = Date.now() + ms;
    while (!done() && Date.now() < limit) await sleep(5);
    return done();
  };

  // The page's globals.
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

  // The launcher's chat storage, as its server behaves (revision, conflicts, title-only rename).
  const db = new Map<string, Stored>();
  let puts = 0;
  let renames = 0;
  const completions: Record<string, unknown>[] = [];
  let script: (signal: AbortSignal | undefined) => Response = () => new Response("", { status: 500 });
  const json = (value: unknown, status = 200) =>
    new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } });
  const summary = (chat: Stored) => ({ ...chat, messages: chat.messages.length, model: null, created_at: 1, updated_at: Date.now() });
  g.fetch = async (input: string, init?: { method?: string; body?: string; signal?: AbortSignal }) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    if (url === "/v1/chat/completions") {
      completions.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
      return script(init?.signal);
    }
    const match = /\/launcher\/api\/chats\/([^/]+)(\/rename)?$/.exec(url);
    if (!match) return json({ error: { message: `unexpected ${method} ${url}` } }, 404);
    const id = decodeURIComponent(match[1]);
    const stored = db.get(id);
    if (match[2] !== undefined) {
      renames += 1;
      if (!stored) return json({ error: { message: "no chat", code: "not_found" } }, 404);
      stored.title = (JSON.parse(String(init?.body)) as { title: string }).title;
      stored.revision += 1;
      return json(summary(stored));
    }
    if (method === "GET") return stored ? json(stored) : json({ error: { message: "no chat", code: "not_found" } }, 404);
    if (method === "PUT") {
      puts += 1;
      const body = JSON.parse(String(init?.body)) as Stored;
      if (stored && (body.revision ?? 0) !== stored.revision) {
        return json({ error: { message: "the chat was changed elsewhere", code: "chat_changed" } }, 409);
      }
      const next = { ...body, id, revision: (stored?.revision ?? 0) + 1 };
      db.set(id, next);
      return json(summary(next));
    }
    db.delete(id);
    return json({ ok: true });
  };

  const sse = (events: string[], options: { hold?: boolean; signal?: AbortSignal } = {}): Response => {
    const encoder = new TextEncoder();
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const event of events) controller.enqueue(encoder.encode(event));
        if (!options.hold) {
          controller.close();
        } else {
          options.signal?.addEventListener("abort", () => controller.error(new DOMException("Aborted", "AbortError")));
        }
      },
    });
    return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
  };
  const delta = (text: string) => `data: ${JSON.stringify({ choices: [{ delta: { content: text } }] })}\n\n`;
  const finish = `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }] })}\n\n`;
  const done = "data: [DONE]\n\n";

  const qc = new QueryClient();
  // Sends a message and waits until its reply ended and the saves that follow it are over.
  const converse = async (id: string, text: string): Promise<void> => {
    const before = puts;
    sendMessage(qc, id, text, []);
    await until(() => chatEntry(id)?.reply === null && puts >= before + 2);
    await sleep(40);
  };
  const lastMessage = (id: string) => chatEntry(id)?.chat.messages.at(-1);
  const roles = (request: Record<string, unknown>) =>
    (request.messages as { role: string; content: string }[]).map((message) => `${message.role}:${message.content}`);

  // RX-157: [DONE] is the end of a reply; a body that closes after content without it was cut.
  {
    const id = createDraft();
    script = () => sse([delta("Hello"), finish, done]);
    await converse(id, "hi");
    check(lastMessage(id)?.content === "Hello" && lastMessage(id)?.error === null, "a stream that ends with [DONE] is a normal reply");

    script = () => sse([delta("Hel")]); // closes cleanly after content, no finish, no [DONE]
    await converse(id, "again");
    const cut = lastMessage(id);
    check(cut?.content === "Hel" && cut?.error !== null && cut?.error !== undefined, "a stream that closes without [DONE] is saved as interrupted, with what arrived");
    check(db.get(id)?.messages.at(-1)?.error !== null, "...and stored so");
  }

  // RX-158: a failed reply stays visible but is not history for the next request; a stopped one is.
  {
    const id = createDraft();
    script = () => sse([delta("partial"), `data: ${JSON.stringify({ error: { message: "boom" } })}\n\n`, done]);
    await converse(id, "first");
    check(lastMessage(id)?.content === "partial" && lastMessage(id)?.error === "boom", "a delta followed by an error keeps its text and the error");
    script = () => sse([delta("fine"), finish, done]);
    await converse(id, "second");
    const request = completions.at(-1) ?? {};
    check(
      JSON.stringify(roles(request)) === JSON.stringify(["user:first", "user:second"]),
      `the failed reply is not sent back (the request was ${JSON.stringify(roles(request))})`,
    );

    // A reply the user stopped is a reply: it goes back as history.
    script = (signal) => sse([delta("half an answer")], { hold: true, signal });
    sendMessage(qc, id, "third", []);
    await until(() => chatEntry(id)?.chat.messages.at(-1)?.role === "assistant" && chatEntry(id)?.reply !== null);
    await until(() => (chatEntry(id)?.reply?.live.output_tokens ?? 0) >= 1 || (chatEntry(id)?.chat.messages.at(-1)?.content ?? "") === "half an answer");
    stopReply(id);
    await until(() => chatEntry(id)?.reply === null);
    await sleep(40);
    check(lastMessage(id)?.content === "half an answer" && lastMessage(id)?.error === null, "a stopped reply keeps what arrived, without an error");
    script = () => sse([delta("next"), finish, done]);
    await converse(id, "fourth");
    check(roles(completions.at(-1) ?? {}).includes("assistant:half an answer"), "a stopped reply is sent back as history");
  }

  // RX-159: a rename changes only the title on the server: turns another tab saved meanwhile stay, and this page then
  // shows them. A save of an older copy is refused, not applied over them.
  {
    const id = createDraft();
    script = () => sse([delta("one"), finish, done]);
    await converse(id, "q1");
    const putsBefore = puts;
    // Another tab saves a third turn.
    const stored = db.get(id) as Stored;
    stored.messages.push({ role: "user", content: "q2 from the other tab", error: null });
    stored.revision += 1;
    await renameChat(qc, id, "A new name");
    check(puts === putsBefore && renames === 1, "a rename is a title change, not a save of the whole chat");
    check(
      db.get(id)?.title === "A new name" && db.get(id)?.messages.length === 3,
      "the rename keeps the turns another tab saved",
    );
    check(
      chatEntry(id)?.chat.title === "A new name" && chatEntry(id)?.chat.messages.length === 3,
      "...and the page then shows the stored chat",
    );

    // A page whose copy is older than the stored chat cannot save over it.
    const other = db.get(id) as Stored;
    other.messages.push({ role: "user", content: "q3 from the other tab", error: null });
    other.revision += 1;
    const count = other.messages.length;
    script = () => sse([delta("two"), finish, done]);
    sendMessage(qc, id, "q4 from this tab", []);
    await until(() => chatEntry(id)?.reply === null);
    await sleep(60);
    check(db.get(id)?.messages.length === count, "a save made from an older copy does not replace the stored chat");
  }

  return failures;
}
