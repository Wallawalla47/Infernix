// The chat playground's streaming and saving rules, run through the production module with a mocked fetch (the
// launcher's chat API and /v1/chat/completions) and no browser: a stream that closes without [DONE] is a cut reply and
// not a success (RX-157); a failed reply is not sent back as history, a stopped one is (RX-158); a rename changes only
// the title on the server, and a save made from an older copy of a chat is refused (RX-159). Run by `npm test`
// (scripts/test.mjs).
import { QueryClient } from "@tanstack/react-query";

import type { InstanceInfo, Library } from "@/lib/api-types";
import {
  answeringConfig,
  chatBytes,
  chatEntry,
  chatModelStatus,
  createDraft,
  deleteMessage,
  editAndResend,
  imageSupport,
  jsonTextBytes,
  openChat,
  pinnedConfig,
  regenerate,
  reloadChat,
  removeChat,
  renameChat,
  saveAsNewChat,
  setChatModel,
  setChatSettings,
  sendMessage,
  sseData,
  stopReply,
} from "@/lib/chat";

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
    // The 10 s retry of a failed save runs after 30 ms here.
    setTimeout: (fn: () => void, ms: number) => setTimeout(fn, ms >= 10_000 ? 30 : ms),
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
  // Failures and delays a test switches on: GET/DELETE/PUT answering 500, and the delay of each rename's answer.
  const failing = { get: false, delete: false, put: 0 };
  // Milliseconds a GET or a PUT of a chat takes to answer (a read or a save still in flight while the page acts).
  const slow = { get: 0, put: 0 };
  const renameDelays: number[] = [];
  let renamesInFlight = 0;
  let maxRenamesInFlight = 0;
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
      const answer = json(summary(stored));
      const delay = renameDelays.shift();
      renamesInFlight += 1;
      maxRenamesInFlight = Math.max(maxRenamesInFlight, renamesInFlight);
      if (delay !== undefined) await sleep(delay);
      renamesInFlight -= 1;
      return answer;
    }
    if (method === "GET") {
      const snapshot = stored ? JSON.stringify(stored) : null; // what was stored when the read began
      if (slow.get > 0) await sleep(slow.get);
      if (snapshot !== null && !failing.get) return json(JSON.parse(snapshot));
      if (failing.get) return json({ error: { message: "unavailable" } }, 503);
      return stored ? json(stored) : json({ error: { message: "no chat", code: "not_found" } }, 404);
    }
    if (method === "PUT") {
      puts += 1;
      if (slow.put > 0) await sleep(slow.put);
      if (failing.put > 0) {
        failing.put -= 1;
        return json({ error: { message: "disk full" } }, 500);
      }
      const body = JSON.parse(String(init?.body)) as Stored;
      if (stored && (body.revision ?? 0) !== stored.revision) {
        return json({ error: { message: "the chat was changed elsewhere", code: "chat_changed" } }, 409);
      }
      const next = { ...body, id, revision: (stored?.revision ?? 0) + 1 };
      db.set(id, next);
      return json(summary(next));
    }
    if (failing.delete) return json({ error: { message: "locked" } }, 500);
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

  // IC-126: a model that keeps earlier thinking gets a reply's thinking back; another gets the reply alone.
  {
    const thought = `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: "let me think" } }] })}\n\n`;
    const model = (key: string, args: string[]) => ({ key, model_type: "qwen3_5", configs: [{ id: key, key, alias: key, args }] });
    qc.setQueryData(["library"], { models: [model("keeps", ["--preserve-thinking"]), model("drops", [])] } as unknown as Library);
    for (const key of ["keeps", "drops"]) {
      qc.setQueryData(["settings"], { default_model: key });
      const id = createDraft();
      script = () => sse([thought, delta("Hello"), finish, done]);
      await converse(id, "hi");
      await converse(id, "again");
      const request = (completions.at(-1) ?? {}) as { messages?: { role: string; content: string; reasoning_content?: string }[] };
      const reply = request.messages?.find((message) => message.role === "assistant");
      check(
        reply?.content === "Hello" && reply.reasoning_content === (key === "keeps" ? "let me think" : undefined),
        `the thinking sent back to a model that ${key} it (${JSON.stringify(reply)})`,
      );
    }
    qc.removeQueries({ queryKey: ["library"] });
    qc.removeQueries({ queryKey: ["settings"] });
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

  // RX-595 / RX-596: events are framed by a blank line in any of LF, CRLF or CR; what the stream ends in the middle
  // of (a cut-off [DONE]) is not an event.
  {
    const encoder = new TextEncoder();
    const read = async (chunks: string[]): Promise<string[]> => {
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
          controller.close();
        },
      });
      const out: string[] = [];
      for await (const data of sseData(body)) out.push(data);
      return out;
    };
    const same = (a: string[], b: string[]) => JSON.stringify(a) === JSON.stringify(b);
    check(same(await read(["data: a\r\rdata: [DONE]\r\r"]), ["a", "[DONE]"]), "CR-only framing decodes, [DONE] without CR bytes");
    check(same(await read(["data: a\r", "\n\r", "\ndata: b\r\n\r\n"]), ["a", "b"]), "CRLF split between reads decodes");
    check(same(await read(["data: a\n\ndata: [DONE]"]), ["a"]), "a [DONE] line the stream ended in the middle of is not an event");
    check(same(await read(["data: a\n\ndata: [DO"]), ["a"]), "a cut-off data line is not an event");
    check(same(await read(["data: a\ndata: b\n\n"]), ["a\nb"]), "data lines of one event are joined");
  }
  const idChunk = (completion: string, text: string) =>
    `data: ${JSON.stringify({ id: completion, model: "m", choices: [{ delta: { content: text } }] })}\n\n`;
  {
    // A [DONE] cut off before its blank line: the reply is interrupted, not complete.
    const id = createDraft();
    script = () => sse([delta("Hi"), "data: [DONE]"]);
    await converse(id, "cut");
    check(lastMessage(id)?.content === "Hi" && Boolean(lastMessage(id)?.error), "a [DONE] without its blank line leaves the reply marked interrupted");

    // DR-747: a data frame that is not JSON means a piece of the answer may be missing.
    script = () => sse([delta("a"), "data: {broken\n\n", delta("c"), finish, done]);
    await converse(id, "broken");
    check(lastMessage(id)?.content === "ac" && Boolean(lastMessage(id)?.error), "an unreadable frame marks the reply incomplete, keeping the text");

    // DR-748: chunks of another completion are not spliced into the reply.
    script = () => sse([idChunk("cmpl-1", "one "), idChunk("cmpl-2", "two"), done]);
    await converse(id, "mixed");
    check(lastMessage(id)?.content === "one " && Boolean(lastMessage(id)?.error), "a chunk of a different completion interrupts the reply");
  }

  // DR-109: regenerating keeps the earlier reply stored until the new one has something, and brings it back if the new
  // attempt fails with nothing.
  {
    const id = createDraft();
    script = () => sse([delta("answer one"), finish, done]);
    await converse(id, "question");
    script = (signal) => sse([], { hold: true, signal });
    regenerate(qc, id);
    await sleep(80);
    check(db.get(id)?.messages.at(-1)?.content === "answer one", "the earlier reply is still stored while a regeneration is pending");
    stopReply(id);
    await until(() => chatEntry(id)?.reply === null);
    await sleep(60);
    check(lastMessage(id)?.content === "answer one" && lastMessage(id)?.error === null, "a regeneration stopped before any text leaves the earlier reply");
    script = () => json({ error: { message: "model unavailable" } }, 503);
    regenerate(qc, id);
    await until(() => chatEntry(id)?.reply === null);
    await sleep(60);
    check(lastMessage(id)?.content === "answer one" && db.get(id)?.messages.at(-1)?.content === "answer one", "a 503 on regeneration does not erase the earlier reply (page or store)");
    script = () => sse([delta("answer two"), finish, done]);
    regenerate(qc, id);
    await until(() => chatEntry(id)?.reply === null);
    await sleep(60);
    check(lastMessage(id)?.content === "answer two" && db.get(id)?.messages.at(-1)?.content === "answer two", "a regeneration that completes replaces the earlier reply");
  }

  // RX-725: an edit that gets no reply keeps the turns after it (page and store); one that gets a reply replaces them.
  {
    const id = createDraft();
    script = () => sse([delta("a1"), finish, done]);
    await converse(id, "q1");
    script = () => sse([delta("a2"), finish, done]);
    await converse(id, "q2");
    const first = chatEntry(id)?.chat.messages[0].id ?? "";
    script = () => json({ error: { message: "unavailable" } }, 503);
    editAndResend(qc, id, first, "q1 edited");
    await until(() => chatEntry(id)?.reply === null);
    await sleep(80);
    const page = chatEntry(id)?.chat.messages.map((message) => message.content).join("|");
    const kept = db.get(id)?.messages.map((message) => message.content).join("|");
    check(page === "q1|a1|q2|a2", `an edit refused with a 503 leaves the chat as it was (page ${page})`);
    check(kept === "q1|a1|q2|a2", `...and the stored chat too (store ${kept})`);
    script = () => sse([delta("new"), finish, done]);
    editAndResend(qc, id, first, "q1 edited");
    await until(() => chatEntry(id)?.reply === null);
    await sleep(80);
    const after = db.get(id)?.messages.map((message) => message.content).join("|");
    check(after === "q1 edited|new", `an edit that is answered replaces the turns after it (store ${after})`);
  }

  // RX-726: the size is counted in the bytes of the stored JSON, not in characters.
  {
    const cjk = "字".repeat(1000);
    const message = { content: cjk, reasoning: null, images: [] } as unknown as Parameters<typeof chatBytes>[0][number];
    check(chatBytes([message]) >= 1024 + 3000, "CJK text counts 3 bytes a character");
    check(jsonTextBytes("a\n\"\\") === 1 + 2 + 2 + 2 && jsonTextBytes("\u{1F600}") === 4 && jsonTextBytes("é") === 2, "escapes and astral characters are counted as the store writes them");
  }

  // RX-728: an edit made while the stored chat is being read is not replaced by it.
  {
    const id = createDraft();
    script = () => sse([delta("x"), finish, done]);
    await converse(id, "to reload");
    slow.get = 100;
    const reloading = reloadChat(qc, id);
    await sleep(30);
    setChatSettings(qc, id, { system_prompt: "typed during the reload" });
    await reloading;
    slow.get = 0;
    check(
      (chatEntry(id)?.chat as { system_prompt?: string } | undefined)?.system_prompt === "typed during the reload",
      "a reload does not replace an edit made while it read the stored chat",
    );
    await sleep(900); // the edit's own save
    check(
      (db.get(id) as { system_prompt?: string } | undefined)?.system_prompt === "typed during the reload",
      "RX-1429: ...and the edit is still saved, without another one",
    );
  }

  // RX-1429: the same when the edit comes while the reload waits for a save in flight, and when that edit's own save
  // is due before the reload ends.
  {
    const id = createDraft();
    script = () => sse([delta("x"), finish, done]);
    await converse(id, "to reload while it is saved");
    slow.put = 200;
    setChatModel(qc, id, "m1"); // a save in flight
    slow.get = 20;
    const reloading = reloadChat(qc, id);
    await sleep(60);
    setChatSettings(qc, id, { system_prompt: "typed during the save" });
    await reloading;
    slow.get = 0;
    slow.put = 0;
    await sleep(900);
    check(
      (db.get(id) as { system_prompt?: string } | undefined)?.system_prompt === "typed during the save",
      "RX-1429: an edit made while a reload waits for a save is saved",
    );
  }

  // RX-1429: a stale copy (another tab saved since) that is edited while the stored chat is read is kept, and is still
  // not saved over the other tab's.
  {
    const id = createDraft();
    script = () => sse([delta("x"), finish, done]);
    await converse(id, "to go stale");
    const other = db.get(id) as Stored;
    other.messages.push({ role: "user", content: "from the other tab", error: null });
    other.revision += 1;
    setChatModel(qc, id, "m1"); // refused (409): this copy is stale
    await sleep(40);
    slow.get = 60;
    const reloading = reloadChat(qc, id);
    await sleep(20);
    setChatSettings(qc, id, { system_prompt: "typed on the stale copy" });
    await reloading;
    slow.get = 0;
    await sleep(900);
    check(
      (chatEntry(id)?.chat as { system_prompt?: string } | undefined)?.system_prompt === "typed on the stale copy" &&
        db.get(id)?.messages.at(-1)?.content === "from the other tab",
      "RX-1429: an edit of a stale copy stays on the page and does not replace the stored chat",
    );
    await reloadChat(qc, id);
    check(
      chatEntry(id)?.chat.messages.at(-1)?.content === "from the other tab" &&
        (chatEntry(id)?.chat as { system_prompt?: string } | undefined)?.system_prompt !== "typed on the stale copy",
      "...and a reload without an edit loads the stored chat",
    );
    await sleep(900);
    check(db.get(id)?.messages.at(-1)?.content === "from the other tab", "...with nothing of the dropped copy saved after it");
  }

  // IC-131: a stale copy is saved as a chat of its own, with the reply that was still streaming into it; the stored chat stays.
  {
    const id = createDraft();
    script = () => sse([delta("x"), finish, done]);
    await converse(id, "to be copied");
    const other = db.get(id) as Stored;
    other.messages.push({ role: "user", content: "from the other tab", error: null });
    other.revision += 1;
    setChatModel(qc, id, "m1"); // refused (409): this copy is stale
    await sleep(40);
    script = (signal) => sse([delta("half an answer")], { hold: true, signal });
    void sendMessage(qc, id, "asked on the stale copy", []);
    await until(() => chatEntry(id)?.chat.messages.at(-1)?.content === "half an answer");
    const copy = saveAsNewChat(qc, id);
    check(copy !== null && copy !== id && chatEntry(id) === null, "IC-131: the copy takes the place of the stale chat on the page");
    await until(() => copy !== null && db.get(copy) !== undefined);
    const saved = copy === null ? undefined : db.get(copy);
    check(
      saved?.messages.at(-1)?.content === "half an answer" && saved.messages.at(-2)?.content === "asked on the stale copy",
      "...with its last turn and what had arrived of the reply",
    );
    check(db.get(id)?.messages.at(-1)?.content === "from the other tab", "...and the stored chat is not touched");
    if (copy !== null) await removeChat(qc, copy);
  }

  // A rename keeps the settings typed just before it: they are saved with it, not dropped with their timer.
  {
    const id = createDraft();
    script = () => sse([delta("x"), finish, done]);
    await converse(id, "to edit and rename");
    setChatSettings(qc, id, { system_prompt: "typed before the rename" });
    await renameChat(qc, id, "Renamed");
    await sleep(900);
    const stored = db.get(id) as (Stored & { system_prompt?: string }) | undefined;
    check(
      stored?.title === "Renamed" && stored?.system_prompt === "typed before the rename",
      `a rename does not cancel the save of an edit made before it (title ${stored?.title}, prompt ${stored?.system_prompt})`,
    );
  }

  // RX-729: a chat whose delete failed comes back with the revision a save in flight made.
  {
    const id = createDraft();
    script = () => sse([delta("x"), finish, done]);
    await converse(id, "to delete");
    slow.put = 100;
    setChatModel(qc, id, "m1");
    await sleep(20);
    failing.delete = true;
    await removeChat(qc, id);
    failing.delete = false;
    slow.put = 0;
    check(chatEntry(id)?.chat.revision === db.get(id)?.revision, `the restored chat has the stored revision (page ${chatEntry(id)?.chat.revision}, store ${db.get(id)?.revision})`);
    setChatModel(qc, id, "m2");
    await sleep(100);
    check((db.get(id) as { model?: string | null } | undefined)?.model === "m2", "...so its next save is not refused as stale");
  }

  // DR-347: finish_reason "length" is kept with the reply (live and stored) and is no error; a cut stream has none.
  {
    const id = createDraft();
    const capped = `data: ${JSON.stringify({ choices: [{ delta: { content: "x" }, finish_reason: "length" }] })}\n\n`;
    script = () => sse([delta("abc"), capped, done]);
    await converse(id, "cap");
    check(lastMessage(id)?.error === null && (lastMessage(id) as { finish_reason?: string } | undefined)?.finish_reason === "length", "a capped reply keeps finish_reason length and no error");
    check((db.get(id)?.messages.at(-1) as { finish_reason?: string } | undefined)?.finish_reason === "length", "...stored too");
    script = () => sse([delta("abc")]);
    await converse(id, "cut");
    check(Boolean(lastMessage(id)?.error) && (lastMessage(id) as { finish_reason?: string | null } | undefined)?.finish_reason === null, "a cut stream is an error, with no finish reason");
  }

  // DR-110: the server's revision decides which copy is newer, not the browser's clock.
  {
    const id = createDraft();
    script = () => sse([delta("r"), finish, done]);
    await converse(id, "q");
    const stored = db.get(id) as Stored & { updated_at?: number };
    stored.revision += 1;
    stored.updated_at = 1; // another browser whose clock is far behind
    stored.messages.push({ role: "user", content: "from the other browser", error: null });
    await openChat(id);
    check(chatEntry(id)?.chat.messages.at(-1)?.content === "from the other browser", "a newer revision with an earlier timestamp replaces the page's copy");
  }

  // DR-111: loading the saved chat reads it first; a failed read keeps this page's copy.
  {
    const id = createDraft();
    script = () => sse([delta("keep"), finish, done]);
    await converse(id, "unique local turn");
    failing.get = true;
    await reloadChat(qc, id);
    failing.get = false;
    check(chatEntry(id) !== null && chatEntry(id)?.chat.messages.length === 2, "a failed read of the saved chat does not drop the page's copy");
  }

  // DR-604: a failed delete brings the chat back, with its unsaved edit.
  {
    const id = createDraft();
    script = () => sse([delta("x"), finish, done]);
    await converse(id, "to delete");
    failing.delete = true;
    await removeChat(qc, id);
    failing.delete = false;
    check(chatEntry(id) !== null && db.has(id), "a chat whose delete failed is still open (and stored)");
  }

  // DR-746: renames of one chat go one at a time, so a slow earlier answer cannot overwrite a later title.
  {
    const id = createDraft();
    script = () => sse([delta("x"), finish, done]);
    await converse(id, "to rename");
    renameDelays.push(80);
    const first = renameChat(qc, id, "First");
    const second = renameChat(qc, id, "Second");
    await Promise.all([first, second]);
    await sleep(60);
    check(chatEntry(id)?.chat.title === "Second" && db.get(id)?.title === "Second", `the last requested title stays (page ${chatEntry(id)?.chat.title}, store ${db.get(id)?.title})`);
    check(maxRenamesInFlight === 1, `renames did not overlap (${maxRenamesInFlight} at once)`);
  }

  // DR-332: a save that failed (a temporary disconnect) is tried again without another edit.
  {
    const id = createDraft();
    script = () => sse([delta("x"), finish, done]);
    await converse(id, "to edit");
    failing.put = 1;
    setChatSettings(qc, id, { system_prompt: "be brief" });
    await sleep(1400);
    check((db.get(id) as Stored & { system_prompt?: string }).system_prompt === "be brief", "a failed save is retried and stores the edit");
  }

  // A deleted message can be put back where it was, once.
  {
    const id = createDraft();
    sendMessage(qc, id, "first", []);
    await until(() => chatEntry(id)?.reply === null || chatEntry(id)?.reply === undefined);
    const texts = () => (chatEntry(id)?.chat.messages ?? []).map((message) => message.id).join();
    const before = texts();
    const first = chatEntry(id)?.chat.messages[0]?.id ?? "";
    const undo = deleteMessage(qc, id, first);
    check(undo !== null && !texts().includes(first), "a message is deleted");
    check(undo?.() === true && texts() === before, "its undo puts it back in its place");
    check(undo?.() === true && texts() === before, "...and not twice");
    check(deleteMessage(qc, id, "no-such-message") === null, "nothing to delete is nothing to undo");
  }

  // DR-127: a turn that would make the chat larger than the launcher stores is not sent (the draft stays).
  {
    const id = createDraft();
    const big = "x".repeat(90_000_000); // one string used three times: 270 million characters, more than 256 MiB
    const sent = sendMessage(qc, id, "pictures", [big, big, big]);
    check(sent === false && chatEntry(id)?.chat.messages.length === 0 && chatBytes([]) === 0, "an aggregate over the store's limit is refused before sending");
  }

  // DR-126: the transcript credits the model that answered (a route can pin another one) and DR-415: a chat naming no
  // model while none is loaded goes to the default model.
  {
    const config = (id: string, alias: string, vision: boolean) => ({ id, alias, vision, name: alias });
    const library = { models: [{ key: "k", configs: [config("k", "alpha", true), config("k@2", "beta", false)] }] } as unknown as Library;
    check(answeringConfig(library, "k", "beta") === "k@2", "the answer is credited to the model on the wire");
    check(answeringConfig(library, "k", "something-else") === "k", "an unknown wire name falls back to the chosen model");
    check(answeringConfig(library, null, "alpha") === "k", "no chosen model: the wire model");
    check(imageSupport(library, null, null, "k").allowed === true, "images are allowed when the default model takes them");
    check(imageSupport(library, null, null, null).allowed === false, "...and not when no model is loaded and none is the default");
    // A pinned model answers every chat, whatever model the chat names.
    const pinned = { state: "ready", pinned: true, model_key: "k", attached: false } as unknown as InstanceInfo;
    check(pinnedConfig("other", pinned) === "k" && pinnedConfig(null, pinned) === "k", "a pinned model answers a chat of another model");
    check(pinnedConfig("other", { ...pinned, pinned: false }) === "other" && pinnedConfig("other", { ...pinned, state: "idle" }) === "other" && pinnedConfig("other", null) === "other",
      "...only while it is pinned and loaded");
    check(imageSupport(library, "gone", pinned, null).allowed === true, "...and its --vision decides about images");
  }

  // IC-D411: a chat of an updated model's former id gets the answering model's thinking options and status.
  {
    const config = { id: "now@a", key: "now", alias: "Nano", args: ["--preserve-thinking"] };
    const library = {
      models: [{ key: "now", model_type: "mistral_large5", configs: [config] }],
      former_ids: { old: "now" },
    } as unknown as Library;
    qc.setQueryData(["library"], library);
    const thought = `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: "let me think" } }] })}\n\n`;
    for (const chosen of ["old@a", "now@a"]) {
      const id = createDraft({ model: chosen, options: { temperature: null, max_tokens: null, thinking: "off" } });
      script = () => sse([thought, delta("Hello"), finish, done]);
      await converse(id, "hi");
      await converse(id, "again");
      const request = (completions.at(-1) ?? {}) as {
        model?: string;
        reasoning_effort?: string;
        chat_template_kwargs?: unknown;
        messages?: { role: string; reasoning_content?: string }[];
      };
      check(
        request.model === "Nano" &&
          request.reasoning_effort === "low" &&
          request.chat_template_kwargs === undefined &&
          request.messages?.find((message) => message.role === "assistant")?.reasoning_content === "let me think",
        `the request of a chat of ${chosen} (${JSON.stringify(request)})`,
      );
    }
    qc.removeQueries({ queryKey: ["library"] });

    const ready = { state: "ready", pinned: false, model_key: "now@a", alias: "Nano", phase: "" } as unknown as InstanceInfo;
    check(
      chatModelStatus(library, "old@a", ready).state === "ready" && chatModelStatus(library, "now@a", ready).state === "ready",
      "the status of a chat of a former id",
    );
    const other = { ...ready, pinned: true, model_key: "other", alias: "Other" };
    check(chatModelStatus(library, "old@a", other).label === "Pinned: Other answers", "a pinned model answers a former id's chat too");
  }

  return failures;
}
