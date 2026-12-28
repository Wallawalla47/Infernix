// The chat's attachments (IC-43): what a file is taken for, the limits, the fence around a text file, the request parts,
// and a PDF and a text file through the chat store and back, with a mocked fetch. Run by `npm test` (scripts/test.mjs).
import { QueryClient } from "@tanstack/react-query";

import type { ChatFile, ChatMessage } from "@/lib/api-types";
import {
  decodeText,
  fenceFor,
  MAX_IMAGE_BYTES,
  MAX_PDF_BYTES,
  MAX_TEXT_BYTES,
  readAttachments,
  storedFiles,
  textFilePrompt,
  userContent,
} from "@/lib/attachments";
import { autoTitle, chatBytes, chatEntry, createDraft, editAndResend, regenerate, reloadChat, sendMessage } from "@/lib/chat";

export async function run(): Promise<string[]> {
  const failures: string[] = [];
  const check = (ok: boolean, what: string) => {
    if (!ok) failures.push(what);
  };
  const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

  // The page's globals. Node has no FileReader.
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
  const readerBefore = g.FileReader;
  g.FileReader = class {
    result: string | null = null;
    error: Error | null = null;
    onload: (() => void) | null = null;
    onerror: (() => void) | null = null;
    readAsDataURL(file: File): void {
      void file.arrayBuffer().then((buffer) => {
        const bytes = new Uint8Array(buffer);
        let binary = "";
        for (const byte of bytes) binary += String.fromCharCode(byte);
        this.result = `data:${file.type || "application/octet-stream"};base64,${btoa(binary)}`;
        this.onload?.();
      });
    }
  };

  // What is text.
  check(decodeText(new Uint8Array([0xef, 0xbb, 0xbf, 0x68])) === "h", "a byte order mark is dropped");
  check(decodeText(new Uint8Array([0x61, 0, 0x62])) === null, "NUL bytes are not text");
  check(decodeText(new Uint8Array([0xff, 0xfe, 0x41])) === null, "invalid UTF-8 is not text");
  check(decodeText(new Uint8Array([0x61, 0xc3]), true) === "a" && decodeText(new Uint8Array([0x61, 0xc3])) === null,
    "a sample may end inside a character, a whole file may not");

  // The fence is longer than any run of backticks inside.
  check(fenceFor("plain") === "```" && fenceFor("a ```` b ``") === "`````", "the fence's length");
  check(textFilePrompt("a.md", "```\ncode\n```") === "a.md:\n````\n```\ncode\n```\n````\n\n", "a fenced file in a longer fence");
  check(textFilePrompt("a\nb", "x\n") === "a b:\n```\nx\n```\n\n", "a name stays on its line and no blank line is added");

  // Type detection: by the bytes where the type says nothing or something else.
  {
    const read = await readAttachments([
      new File(["const x = 1;\n"], "main.ts", { type: "video/mp2t" }),
      new File(["a,b\n1,2\n"], "t.csv", { type: "application/vnd.ms-excel" }),
      new File(["%PDF-1.7\n"], "manual", { type: "" }),
      new File(["png"], "p.png", { type: "image/png" }),
    ]);
    check(read.rejected.length === 0, `nothing is refused (${read.rejected.join("; ")})`);
    check(same(read.files.map((file) => `${file.kind}:${file.name}`), ["text:main.ts", "text:t.csv", "pdf:manual"]), "kinds, in order");
    const pdf = read.files[2];
    check(pdf?.kind === "pdf" && pdf.data === `data:application/pdf;base64,${btoa("%PDF-1.7\n")}` && pdf.size === 9,
      "a PDF is a PDF data URL whatever type the browser gave it");
    check(read.images.length === 1 && read.images[0].startsWith("data:image/png;base64,"), "an image stays an image");
  }

  // Refusals say why, and the limits hold.
  {
    const refused = async (file: File, why: string) => {
      const read = await readAttachments([file]);
      check(read.images.length === 0 && read.files.length === 0 && (read.rejected[0]?.includes(why) ?? false),
        `${file.name} is refused as ${why} (${read.rejected.join("; ")})`);
    };
    await refused(new File([new Uint8Array([0x50, 0x4b, 3, 4, 0, 0])], "a.zip"), "not a PNG, JPEG, WebP or GIF image, a PDF or UTF-8 text");
    await refused(new File(["hello"], "fake.pdf", { type: "application/pdf" }), "no PDF header");
    await refused(new File(["%PDF-", new Uint8Array(MAX_PDF_BYTES)], "big.pdf"), "larger than 32 MB");
    await refused(new File([new Uint8Array(MAX_IMAGE_BYTES + 1)], "big.png", { type: "image/png" }), "larger than 20 MB");
    // The sample of a long file ends inside one of these two-byte characters: it is still text.
    await refused(new File(["a", "é".repeat(MAX_TEXT_BYTES / 2)], "big.log"), "larger than 4 MB");
  }

  const pdf: ChatFile = { kind: "pdf", name: "r.pdf", size: 9, data: "data:application/pdf;base64,JVBERi0=" };
  const notes: ChatFile = { kind: "text", name: "n.txt", size: 2, text: "hi" };
  const image = "data:image/png;base64,AA==";

  // Request parts: a turn without files is as it was.
  check(userContent("q", [], []) === "q", "text alone is a string");
  check(same(userContent("q", [image], []), [{ type: "text", text: "q" }, { type: "image_url", image_url: { url: image } }]),
    "text and image parts");
  const parts = [
    { type: "file", file: { file_data: pdf.data, filename: "r.pdf" } },
    { type: "text", text: "n.txt:\n```\nhi\n```\n\n" },
    { type: "text", text: "q" },
  ];
  check(same(userContent("q", [], [pdf, notes]), parts), "the files, then the question");

  check(same(storedFiles([pdf, notes, { kind: "pdf", name: "x", size: 1, data: "javascript:" }, null, { kind: "text" }]), [pdf, notes]),
    "entries of another shape are dropped");
  check(autoTitle("", 0, [notes]) === "n.txt" && autoTitle("ask", 0, [notes]) === "ask", "a turn without text is named by its file");
  const message = { content: "", reasoning: null, images: [], files: [pdf] } as unknown as ChatMessage;
  check(chatBytes([message]) === 1024 + "r.pdf".length + pdf.data.length, "files count towards the chat's size");

  // Through the store and back; editing and regenerating keep the files.
  {
    interface Stored {
      revision: number;
      messages: ChatMessage[];
    }
    const db = new Map<string, Stored>();
    const sent: { messages: { role: string; content: unknown }[] }[] = [];
    const json = (value: unknown, status = 200) =>
      new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } });
    g.fetch = async (input: string, init?: { method?: string; body?: string }) => {
      if (String(input) === "/v1/chat/completions") {
        sent.push(JSON.parse(String(init?.body)) as (typeof sent)[number]);
        return new Response(`data: ${JSON.stringify({ choices: [{ delta: { content: "ok" } }] })}\n\ndata: [DONE]\n\n`);
      }
      const id = String(input).split("/").pop() ?? "";
      if (init?.method === "PUT") {
        const next = { ...(JSON.parse(String(init.body)) as Stored), revision: (db.get(id)?.revision ?? 0) + 1 };
        db.set(id, next);
        return json({ ...next, id, messages: next.messages.length });
      }
      return db.has(id) ? json(db.get(id)) : json({ error: { message: "no chat" } }, 404);
    };
    const qc = new QueryClient();
    const settle = async () => {
      const limit = Date.now() + 5000;
      while (chatEntry(id)?.reply !== null && Date.now() < limit) await new Promise((resolve) => setTimeout(resolve, 5));
      await new Promise((resolve) => setTimeout(resolve, 40));
    };
    const userTurn = () => sent.at(-1)?.messages.find((entry) => entry.role === "user")?.content;

    const id = createDraft();
    check(sendMessage(qc, id, "q", [], [pdf, notes]), "a turn with files is sent");
    await settle();
    check(same(userTurn(), parts), "the request holds the file parts");
    check(same(db.get(id)?.messages[0]?.files, [pdf, notes]), "the files are stored with the message");
    await reloadChat(qc, id);
    check(same(chatEntry(id)?.chat.messages[0]?.files, [pdf, notes]), "and come back with the stored chat");
    regenerate(qc, id);
    await settle();
    check(sent.length === 2 && same(userTurn(), parts), "a regenerated reply answers the same files");
    editAndResend(qc, id, chatEntry(id)?.chat.messages[0]?.id ?? "", "other");
    await settle();
    check(sent.length === 3 && same(userTurn(), [parts[0], parts[1], { type: "text", text: "other" }]), "an edited turn keeps them");
    check(same(db.get(id)?.messages[0]?.files, [pdf, notes]), "stored still");
  }

  g.FileReader = readerBefore;
  return failures;
}
