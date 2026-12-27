// The live store (lib/events.ts) with a mocked EventSource and fetch: a reconnect's seed that arrives late must not put
// the last run's console back or overwrite newer live values (RX-562), a cleared console stays cleared through a
// reconnect (DR-474), history that arrives after the first live line is merged, not dropped (DR-722), and the options
// caches of other tabs are invalidated by the events (RX-614). Run by `npm test` (scripts/test.mjs).
import { QueryClient } from "@tanstack/react-query";

import { toast } from "sonner";

import { clearLogView, getLive, startEvents } from "@/lib/events";

type Handler = (event: { data: string }) => void;

export async function run(): Promise<string[]> {
  const failures: string[] = [];
  const check = (ok: boolean, what: string) => {
    if (!ok) failures.push(what);
  };
  const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
  const settle = () => sleep(30);

  const g = globalThis as unknown as Record<string, unknown>;
  g.window = {
    // The 5 s a hidden tab keeps its stream pass in 10 ms here.
    setTimeout: (fn: () => void, ms: number) => setTimeout(fn, ms === 5000 ? 10 : ms),
    clearTimeout: (id: number) => clearTimeout(id),
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
  };
  const shown = new Set<() => void>();
  const page = {
    visibilityState: "visible",
    addEventListener: (name: string, handler: () => void) => void (name === "visibilitychange" && shown.add(handler)),
    removeEventListener: (_name: string, handler: () => void) => void shown.delete(handler),
  };
  g.document = page;
  const show = (state: "visible" | "hidden") => {
    page.visibilityState = state;
    for (const handler of shown) handler();
  };

  // The event stream.
  const handlers = new Map<string, Handler[]>();
  const streams = { opened: 0, open: 0 };
  let latest: { onerror: (() => void) | null } | null = null;
  class FakeEventSource {
    onerror: (() => void) | null = null;
    constructor() {
      latest = this;
      handlers.clear();
      streams.opened += 1;
      streams.open += 1;
    }
    addEventListener(name: string, handler: Handler) {
      handlers.set(name, [...(handlers.get(name) ?? []), handler]);
    }
    close() {
      streams.open -= 1;
    }
  }
  g.EventSource = FakeEventSource;
  const emit = (name: string, data: unknown) => {
    for (const handler of handlers.get(name) ?? []) handler({ data: JSON.stringify(data) });
  };

  // The launcher's read endpoints: logs and telemetry can be held back and released by the test.
  let serverLogs: { seq: number }[] = [];
  let serverSamples: { t: number }[] = [];
  let serverState: unknown = null;
  let serverEvents: unknown[] = [];
  let refusal: string | null = null; // the state's answer to a browser the launcher refuses
  let serverMetrics: unknown = null;
  const held: { resolve: () => void; kind: string }[] = [];
  let hold: string | null = null;
  const requests: string[] = [];
  const json = (value: unknown) => new Response(JSON.stringify(value), { status: 200, headers: { "Content-Type": "application/json" } });
  const line = (seq: number) => ({ seq, instance: 1, t: seq, level: "info", source: "server", text: `line ${seq}` });
  g.fetch = async (input: string) => {
    const url = String(input);
    requests.push(url);
    const respond = (): Response => {
      if (url.includes("/logs")) {
        const after = /after=(\d+)/.exec(url);
        const floor = after ? Number(after[1]) : -1;
        const lines = serverLogs.filter((entry) => entry.seq > floor).map((entry) => line(entry.seq));
        return json({ lines, first_seq: lines[0]?.seq ?? 0, last_seq: lines.at(-1)?.seq ?? 0 });
      }
      if (url.includes("/telemetry")) return json({ interval_ms: 1000, samples: serverSamples.map((sample) => sample) });
      if (url.includes("/eventlog")) return json({ lines: serverEvents });
      if (url.endsWith("/session")) return json({ required: true, signed_in: true, key_name: "phone", key_id: "1" });
      if (url.endsWith("/state") && refusal !== null) {
        return new Response(JSON.stringify({ error: { message: refusal, code: "forbidden" } }), { status: 403, headers: { "Content-Type": "application/json" } });
      }
      if (url.endsWith("/state")) return json(serverState);
      if (url.endsWith("/metrics")) return json(serverMetrics);
      return json(null);
    };
    // The answer is what the launcher said when asked; a held one is only delivered later.
    const answer = respond();
    if (hold !== null && url.includes(hold)) {
      return new Promise<Response>((resolve) => held.push({ kind: hold as string, resolve: () => resolve(answer) }));
    }
    return answer;
  };
  const release = async () => {
    while (held.length > 0) held.shift()?.resolve();
    await settle();
  };

  const hello = (run: string) => ({
    version: "t",
    run,
    data_dir: "",
    memory_file: "",
    logs: {},
    endpoints: { openai: "", anthropic: "" },
    listen: { host: "127.0.0.1", port: 1, address_missing: false },
    restart_required: false,
    settings: {},
    instance: { state: "idle", model_key: null },
    system: { os: "Windows 11" },
  });
  const sample = (t: number) => ({ t, cpu: { usage: 0, temp_c: null, temp_source: null, temp_note: null } });
  const seqs = () => getLive().logs.map((entry) => entry.seq);
  const qc = new QueryClient();
  const stop = startEvents(qc);

  // RX-562 / DR-722: the seed of the first hello is read while the stream already delivers a line; the history that
  // arrives after the live line is merged in front of it.
  {
    serverLogs = [1, 2, 3, 4, 5, 6, 7, 8, 9].map((seq) => ({ seq }));
    hold = "/logs";
    emit("hello", hello("run-a"));
    await settle();
    emit("log", { lines: [line(10)] });
    hold = null;
    await release();
    check(JSON.stringify(seqs()) === JSON.stringify([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), `history read after the first live line is merged (got ${JSON.stringify(seqs())})`);
  }

  // RX-562: a samples seed that arrives after newer live samples does not replace them.
  {
    serverSamples = [sample(1000), sample(1500)];
    hold = "/telemetry";
    emit("hello", hello("run-a"));
    await settle();
    emit("system", sample(2000));
    hold = null;
    await release();
    const times = getLive().history.map((entry) => entry.t);
    check(getLive().system?.t === 2000, `the newest live sample stays the current one (got ${getLive().system?.t})`);
    check(times.includes(2000) && times.includes(1000) && times.join() === [...times].sort((a, b) => a - b).join(), `the history holds both, in time order (got ${times.join()})`);
  }

  // DR-474: a cleared console stays cleared when the stream reconnects to the same run.
  {
    serverLogs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map((seq) => ({ seq }));
    clearLogView();
    check(seqs().length === 0, "the view is cleared");
    emit("hello", hello("run-a"));
    await settle();
    check(seqs().length === 0, `a reconnect to the same run does not bring the cleared lines back (got ${JSON.stringify(seqs())})`);
    serverLogs.push({ seq: 11 });
    emit("log", { lines: [line(11)] });
    check(JSON.stringify(seqs()) === "[11]", `a new line after the clear shows (got ${JSON.stringify(seqs())})`);
  }

  // RX-562: the seed of a hello that a newer hello superseded (a restarted launcher) is dropped: the old run's lines
  // must not appear in the new run's console.
  {
    serverLogs = [100, 101, 102].map((seq) => ({ seq }));
    hold = "/logs";
    emit("hello", hello("run-a"));
    await settle();
    // The launcher restarted before that seed came back.
    serverLogs = [];
    hold = null;
    emit("hello", hello("run-b"));
    await settle();
    emit("log", { lines: [line(1)] });
    await release(); // the old seed (lines 100-102 of run-a) arrives now
    check(JSON.stringify(seqs()) === "[1]", `the old run's seed is not applied to the new run (got ${JSON.stringify(seqs())})`);
  }

  // RX-614 / DR-352 / DR-707: caches other tabs' changes make stale.
  {
    qc.setQueryData(["serve-options"], { found: true, options: [] });
    qc.setQueryData(["public-models", ""], []);
    qc.setQueryData(["catalog"], { entries: [] });
    emit("settings", { model_routes: [] });
    await settle();
    check(qc.getQueryState(["serve-options"])?.isInvalidated === true, "a settings event makes the serve options stale");
    check(qc.getQueryState(["public-models", ""])?.isInvalidated === true, "a settings event makes the public model list stale");
    check(qc.getQueryState(["catalog"])?.isInvalidated !== true, "...but not the catalog");
    emit("hello", hello("run-c")); // another run
    await settle();
    check(qc.getQueryState(["catalog"])?.isInvalidated === true, "a restarted launcher makes the download catalog stale");
  }

  // IC-D374: the launcher runs and refuses this browser: the page has its reason, until a stream opens.
  {
    refusal = "restart the launcher to open remote management";
    latest?.onerror?.();
    await settle();
    check(getLive().refusal === refusal, `a refused browser is not told why (got ${JSON.stringify(getLive().refusal)})`);
    refusal = null;
    emit("hello", hello("run-c"));
    await settle();
    check(getLive().refusal === null, "a refusal outlives the stream that opened");
  }

  // IC-D379: what failed while the tab was hidden is said when it is shown again, once, and only that.
  {
    const said: string[] = [];
    const real = toast.error;
    toast.error = ((message: string) => void said.push(message)) as unknown as typeof toast.error;
    const record = (seq: number, level: string, category: string, message: string) => ({ seq, t: seq, level, category, message, fields: null });
    serverEvents = [record(1, "error", "model", "an old failure")];
    emit("hello", hello("run-c"));
    await settle();
    check(said.length === 0, `an old failure is said at a first look (got ${said.join()})`);
    show("hidden");
    await sleep(40);
    serverEvents = serverEvents.concat([record(2, "error", "model", "M was not loaded"), record(3, "error", "api", "POST 500"), record(4, "info", "model", "fine")]);
    show("visible");
    emit("hello", hello("run-c"));
    await settle();
    check(said.join() === "M was not loaded", `a failure that a hidden tab missed (got ${JSON.stringify(said)})`);
    emit("hello", hello("run-c"));
    await settle();
    check(said.length === 1, "a missed failure is said twice");
    toast.error = real;
    serverEvents = [];
  }

  // RX-714: a gap's state read that a newer hello superseded (a restarted launcher) is dropped.
  {
    serverState = hello("run-old");
    hold = "/state";
    emit("gap", {});
    await settle();
    hold = null;
    emit("hello", hello("run-new"));
    await settle();
    await release();
    check(getLive().launcher?.run === "run-new", `a late gap snapshot does not replace the new run's state (got ${getLive().launcher?.run})`);
  }

  // RX-727: a snapshot read while a newer live value arrived does not roll it back.
  {
    serverMetrics = { requests: 1 };
    hold = "/metrics";
    emit("hello", hello("run-new"));
    await settle();
    emit("metrics", { requests: 2 });
    hold = null;
    await release();
    const metrics = getLive().metrics as unknown as { requests: number } | null;
    check(metrics?.requests === 2, `the live metrics stay over an older snapshot (got ${JSON.stringify(metrics)})`);
    serverState = { ...hello("run-new"), instance: { state: "idle", model_key: null } };
    hold = "/state";
    emit("gap", {});
    await settle();
    emit("instance", { state: "running", model_key: "m" });
    hold = null;
    await release();
    check(getLive().instance?.state === "running", `the live instance stays over an older gap snapshot (got ${getLive().instance?.state})`);
  }

  // RX-878: the launcher's clock set back: the newest live sample is the current one, though stamped earlier.
  {
    emit("system", sample(5_000_000));
    emit("system", sample(4_000_000));
    check(getLive().system?.t === 4_000_000, `a live sample after a clock change is the current one (got ${getLive().system?.t})`);
    emit("system", sample(4_001_000));
    check(getLive().system?.t === 4_001_000 && getLive().history.at(-1)?.t === 4_001_000, "...and the ones after it follow");
  }

  // IC-D250: a hidden tab gives its connection back and takes it again when shown, reading everything afresh.
  {
    const before = streams.opened;
    show("hidden");
    show("visible");
    await settle();
    check(streams.open === 1 && streams.opened === before, "a glance away keeps the stream");
    show("hidden");
    await settle();
    check(streams.open === 0, `a hidden tab closes its stream (open: ${streams.open})`);
    check(getLive().connected, "and does not call the launcher offline");
    qc.setQueryData(["chats"], []);
    show("visible");
    await settle();
    check(streams.open === 1, `a shown tab opens it again (open: ${streams.open})`);
    emit("hello", hello("run-new"));
    await settle();
    check(qc.getQueryState(["chats"])?.isInvalidated === true, "what changed meanwhile is read again");
  }

  // IC-D254: what the Models and Connect pages show follows a load, and the context the server then says it has.
  {
    const stale = () => [qc.getQueryState(["public-models", ""])?.isInvalidated, qc.getQueryState(["library"])?.isInvalidated];
    const fresh = () => {
      qc.setQueryData(["public-models", ""], []);
      qc.setQueryData(["library"], { models: [] });
    };
    emit("instance", { state: "starting", model_key: "m" });
    fresh();
    emit("instance", { state: "starting", model_key: "m" });
    check(stale().join() === "false,false", `the same state reads nothing again (got ${stale().join()})`);
    emit("instance", { state: "ready", model_key: "m" });
    check(stale().join() === "true,true", `a model becoming ready is read again (got ${stale().join()})`);
    fresh();
    emit("metrics", { engine: { max_context: 65536 } });
    check(stale().join() === "true,true", `and so is its context once the server says it (got ${stale().join()})`);
    fresh();
    emit("metrics", { engine: { max_context: 65536 } });
    check(stale().join() === "false,false", `but not with every sample (got ${stale().join()})`);
  }

  stop();
  void requests;
  return failures;
}
