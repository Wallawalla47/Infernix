// One EventSource to the launcher feeds a small store of live data (telemetry, the server
// instance, inference metrics, the console log, the launcher's event log, proxy activity) and
// writes the slower data (library, settings, downloads, model configs, log paths, update states)
// into the TanStack Query cache. A browser that must sign in (any management call or the stream
// answers 401 sign_in) stops the stream until signedIn().

import type { QueryClient } from "@tanstack/react-query";
import { useSyncExternalStore } from "react";
import { toast } from "sonner";

import { INFERNIX_RELEASE_KEY, MODEL_UPDATES_KEY, isSignInFailure } from "./admin";
import { ApiFailure, api } from "./api";
import { findConfig } from "./library";
import type {
  Activity,
  EventRecord,
  InfernixRelease,
  InstanceInfo,
  LauncherEvents,
  LauncherState,
  Library,
  LogLine,
  LogPaths,
  MetricsSnapshot,
  ModelUpdates,
  Settings,
  SystemSample,
} from "./api-types";

export const HISTORY_MS = 10 * 60 * 1000;
export const LOG_LIMIT = 10_000;
/** A tab hidden this long closes its event stream (startEvents). */
const HIDDEN_CLOSE_MS = 5000;
/** Event-log records kept in the page (the launcher's own ring holds as many). */
export const EVENT_LIMIT = 5000;

export interface LiveState {
  /** The event stream is open. */
  connected: boolean;
  /** It has been open at least once (distinguishes "starting up" from "lost"). */
  everConnected: boolean;
  /** When the stream last failed, for the offline banner's grace period. */
  disconnectedAt: number | null;
  launcher: LauncherState | null;
  system: SystemSample | null;
  history: SystemSample[];
  instance: InstanceInfo | null;
  metrics: MetricsSnapshot | null;
  logs: LogLine[];
  /** The launcher's event log (its own events and one record per API request), oldest first. */
  eventLog: EventRecord[];
  activity: Activity | null;
  /** The launcher wants an admin key from this browser: the page shows the sign-in card. */
  signInRequired: boolean;
  /** Why the launcher, which is running, refuses this browser (its own words); null while it does not. */
  refusal: string | null;
}

let state: LiveState = {
  connected: false,
  everConnected: false,
  disconnectedAt: null,
  launcher: null,
  system: null,
  history: [],
  instance: null,
  metrics: null,
  logs: [],
  eventLog: [],
  activity: null,
  signInRequired: false,
  refusal: null,
};

const listeners = new Set<() => void>();

function update(patch: Partial<LiveState>): void {
  state = { ...state, ...patch };
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function getLive(): LiveState {
  return state;
}

/** Reads one field (or another stable reference) of the live store. */
export function useLive<T>(selector: (live: LiveState) => T): T {
  return useSyncExternalStore(
    subscribe,
    () => selector(state),
    () => selector(state),
  );
}

/** A live sample from the stream is the current one, in arrival order: the launcher's clock may have been set back
 * (RX-878), and a sample stamped before the newest held must still show. Such a sample starts the history afresh, as
 * the chart's time axis cannot hold both clocks. */
function appendLiveSample(sample: SystemSample): void {
  const last = state.history.length > 0 ? state.history[state.history.length - 1].t : -Infinity;
  if (sample.t > last) {
    appendSamples([sample]);
    return;
  }
  update({ system: sample, history: [sample] });
}

/** Takes samples in time order: one older than what the page already holds (a seed read that arrived after live
 * samples) goes in its place, not over the newer ones. */
function appendSamples(samples: readonly SystemSample[]): void {
  if (samples.length === 0) return;
  const last = state.history.length > 0 ? state.history[state.history.length - 1].t : -Infinity;
  let all: SystemSample[];
  if (samples[0].t > last) {
    all = state.history.concat(samples);
  } else {
    const byTime = new Map<number, SystemSample>();
    for (const sample of state.history) byTime.set(sample.t, sample);
    for (const sample of samples) byTime.set(sample.t, sample);
    all = Array.from(byTime.values()).sort((a, b) => a.t - b.t);
  }
  const newest = all[all.length - 1];
  const cutoff = newest.t - HISTORY_MS;
  update({ system: newest, history: all.filter((sample) => sample.t >= cutoff) });
}

/** The highest console sequence number seen in this run, and the one the user cleared the view at (lines up to it
 * stay hidden, also when a reconnect reads them again). A restarted launcher numbers its lines afresh. */
let highestLogSeq = -1;
let clearedLogSeq = -1;

function appendLogs(lines: readonly LogLine[]): void {
  if (lines.length === 0) return;
  for (const line of lines) highestLogSeq = Math.max(highestLogSeq, line.seq);
  const fresh = lines.filter((line) => line.seq > clearedLogSeq);
  if (fresh.length === 0) return;
  update({ logs: mergeBySeq(state.logs, fresh, LOG_LIMIT) });
}

/** Drops the visible console history (the launcher keeps its own copy). */
export function clearLogView(): void {
  clearedLogSeq = highestLogSeq;
  update({ logs: [] });
}

/** `base` plus `records` in sequence order, without duplicates, keeping the newest `limit`. A history read and the
 * stream overlap, and either can arrive first. */
function mergeBySeq<T extends { seq: number }>(base: readonly T[], records: readonly T[], limit: number): T[] {
  let lastSeq = base.length > 0 ? base[base.length - 1].seq : -Infinity;
  let ordered = true;
  for (const record of records) {
    if (record.seq <= lastSeq) {
      ordered = false;
      break;
    }
    lastSeq = record.seq;
  }
  let merged: T[];
  if (ordered) {
    merged = base.concat(records);
  } else {
    const bySeq = new Map<number, T>();
    for (const record of base) bySeq.set(record.seq, record);
    for (const record of records) bySeq.set(record.seq, record);
    merged = Array.from(bySeq.values()).sort((a, b) => a.seq - b.seq);
  }
  return merged.length > limit ? merged.slice(merged.length - limit) : merged;
}

function mergeEvents(base: readonly EventRecord[], records: readonly EventRecord[]): EventRecord[] {
  return mergeBySeq(base, records, EVENT_LIMIT);
}

// Each hello re-reads the newest event-log page and replaces the history with it: a restarted
// launcher numbers its records afresh, so sequence numbers alone cannot join the two runs. The
// records the stream delivers between the hello and that page are kept aside and merged in.
let helloCount = 0;
let eventsSynced = false;
let streamedEvents: EventRecord[] = [];
/** Live events of each snapshot topic so far: a snapshot read while one arrived is older than it (RX-727), so the live
 * value stays. */
const liveCounts = { metrics: 0, activity: 0, instance: 0 };

// What the Models and Connect pages show of the loaded model is read from the launcher, not streamed: it is read again
// when the model or its state changes, and once the server says what context it serves (an automatic one is the model's
// native length until then).
let servedModel = "";
let servedContext: number | null = null;

function followServed(qc: QueryClient, model: string, context: number | null): void {
  if (model === servedModel && context === servedContext) return;
  servedModel = model;
  servedContext = context;
  void qc.invalidateQueries({ queryKey: ["library"] });
  void qc.invalidateQueries({ queryKey: ["public-models"] });
}

function appendEvents(records: readonly EventRecord[]): void {
  if (records.length === 0) return;
  if (!eventsSynced) streamedEvents = streamedEvents.concat(records);
  update({ eventLog: mergeEvents(state.eventLog, records) });
}

function patchState(qc: QueryClient, patch: Partial<LauncherState>): void {
  qc.setQueryData<LauncherState>(["state"], (old) => (old ? { ...old, ...patch } : old));
  if (state.launcher) update({ launcher: { ...state.launcher, ...patch } });
}

/** Failures that the event log recorded while a hidden tab had no stream, shown as the stream would have shown them:
 * a toast is sent once (a load that was refused, say, leaves no other sign on the page). The newest few. */
const MISSED_FAILURES = 3;

async function seed(qc: QueryClient, hello: number, restarted: boolean, missedSince: number | null = null): Promise<void> {
  const lastSeq = state.logs.length > 0 ? state.logs[state.logs.length - 1].seq : -1;
  // Lines up to the one the user cleared the view at are not read again.
  const after = Math.max(lastSeq, clearedLogSeq);
  const before = { ...liveCounts };
  const [telemetry, logs, metrics, activity, events] = await Promise.allSettled([
    api.telemetry(),
    after < 0 ? api.logs({ limit: LOG_LIMIT }) : api.logs({ after, limit: LOG_LIMIT }),
    api.metrics(),
    api.activity(),
    api.eventLog({ limit: EVENT_LIMIT }),
  ]);
  // Another hello arrived while these were read (a reconnect, or a restarted launcher): its own seed supersedes this
  // one, which may hold the old run's lines or older values than the stream has delivered since.
  if (hello !== helloCount) return;
  if (telemetry.status === "fulfilled") appendSamples(telemetry.value.samples);
  if (logs.status === "fulfilled") appendLogs(logs.value.lines);
  if (metrics.status === "fulfilled" && liveCounts.metrics === before.metrics) update({ metrics: metrics.value });
  if (activity.status === "fulfilled" && liveCounts.activity === before.activity) update({ activity: activity.value });
  // A failed read keeps the history and what the stream has added to it.
  if (events.status === "fulfilled") {
    if (missedSince !== null && !restarted) {
      const streamed = new Set(streamedEvents.map((record) => record.seq));
      const failures = events.value.lines.filter(
        (record) => record.seq > missedSince && record.level === "error" && record.category !== "api" && !streamed.has(record.seq),
      );
      for (const record of failures.slice(-MISSED_FAILURES)) showToast("error", record.message);
    }
    update({ eventLog: mergeEvents(events.value.lines, streamedEvents) });
  }
  eventsSynced = true;
  streamedEvents = [];
  void qc.invalidateQueries({ queryKey: ["library"] });
  void qc.invalidateQueries({ queryKey: ["downloads"] });
  // A launcher that restarted (an installed update) has new update states, a new download catalog and a new server.
  void qc.invalidateQueries({ queryKey: INFERNIX_RELEASE_KEY });
  void qc.invalidateQueries({ queryKey: MODEL_UPDATES_KEY });
  if (restarted) {
    void qc.invalidateQueries({ queryKey: ["catalog"] });
    void qc.invalidateQueries({ queryKey: ["serve-options"] });
  }
}

function listen<K extends keyof LauncherEvents>(
  source: EventSource,
  name: K,
  handler: (data: LauncherEvents[K]) => void,
): void {
  source.addEventListener(name, (event: MessageEvent) => {
    let data: LauncherEvents[K];
    try {
      data = JSON.parse(String(event.data)) as LauncherEvents[K];
    } catch {
      return;
    }
    handler(data);
  });
}

function showToast(level: LauncherEvents["toast"]["level"], message: string): void {
  switch (level) {
    case "success":
      toast.success(message);
      break;
    case "warning":
      toast.warning(message);
      break;
    case "error":
      toast.error(message);
      break;
    default:
      toast.info(message);
  }
}

// The running stream's controls, for requireSignIn() and signedIn().
let suspendStream: (() => void) | null = null;
let resumeStream: (() => void) | null = null;

/** The launcher answered 401 sign_in: show the sign-in card and stop the stream (it would only
 * fail again) until signedIn(). */
export function requireSignIn(): void {
  if (state.signInRequired) return;
  update({ signInRequired: true });
  suspendStream?.();
}

/** This browser signed in: reopen the stream and re-read everything. */
export function signedIn(qc: QueryClient): void {
  if (!state.signInRequired) return;
  update({ signInRequired: false });
  void qc.invalidateQueries();
  resumeStream?.();
}

/** Opens the event stream; reconnects with backoff. A hidden tab closes it and opens it again when shown: the browser
 * allows six connections to the launcher over all its tabs, and each stream holds one. Returns the function that stops
 * it. */
export function startEvents(qc: QueryClient): () => void {
  let stopped = false;
  let source: EventSource | null = null;
  let timer: number | undefined;
  let attempt = 0;
  // The stream is closed because the tab is hidden; what was missed is read when the next one says hello.
  let parked = false;
  let missed = false;
  let parkTimer: number | undefined;

  const schedule = (): void => {
    if (stopped || parked || state.signInRequired || timer !== undefined) return;
    const delay = Math.min(10_000, 500 * 2 ** attempt);
    attempt += 1;
    timer = window.setTimeout(() => {
      timer = undefined;
      connect();
    }, delay);
  };

  const connect = (): void => {
    if (stopped || parked || state.signInRequired) return;
    const es = new EventSource(`/launcher/api/events`);
    source = es;

    listen(es, "hello", (launcher: LauncherState) => {
      attempt = 0;
      // A restarted launcher (an installed update, say) numbers its console lines afresh: the
      // last run's would hide every new one from appendLogs, so they go.
      const restarted = state.launcher !== null && state.launcher.run !== launcher.run;
      update({
        connected: true,
        everConnected: true,
        disconnectedAt: null,
        refusal: null,
        launcher,
        instance: launcher.instance,
        ...(restarted ? { logs: [] } : {}),
      });
      if (restarted) {
        highestLogSeq = -1;
        clearedLogSeq = -1;
      }
      qc.setQueryData(["state"], launcher);
      qc.setQueryData(["settings"], launcher.settings);
      helloCount += 1;
      eventsSynced = false;
      streamedEvents = [];
      const held = state.eventLog;
      void seed(qc, helloCount, restarted, missed && held.length > 0 ? held[held.length - 1].seq : null);
      if (missed) {
        missed = false;
        void qc.invalidateQueries();
      }
    });
    listen(es, "system", (sample: SystemSample) => appendLiveSample(sample));
    listen(es, "instance", (instance: InstanceInfo) => {
      liveCounts.instance += 1;
      update({ instance });
      patchState(qc, { instance });
      followServed(qc, `${instance.model_key} ${instance.state}`, servedContext);
    });
    listen(es, "metrics", (metrics: MetricsSnapshot | null) => {
      liveCounts.metrics += 1;
      update({ metrics });
      followServed(qc, servedModel, metrics?.engine?.max_context ?? null);
    });
    listen(es, "log", (payload) => appendLogs(payload.lines));
    listen(es, "eventlog", (payload) => appendEvents(payload.lines));
    listen(es, "logs", (logs: LogPaths) => patchState(qc, { logs }));
    listen(es, "library", (library: Library) => {
      qc.setQueryData(["library"], library);
      // A configuration that is gone must not stay editable from its cached copy.
      for (const query of qc.getQueryCache().findAll({ queryKey: ["config"] })) {
        const configId = query.queryKey[1];
        if (typeof configId === "string" && findConfig(library, configId) === null) qc.removeQueries({ queryKey: query.queryKey, exact: true });
      }
      // The models the public API lists (Connect) follow the library and its listing.
      void qc.invalidateQueries({ queryKey: ["public-models"] });
    });
    listen(es, "downloads", (jobs) => {
      qc.setQueryData(["downloads"], jobs);
    });
    listen(es, "config", (config) => {
      // `config.key` is the artifact; `config.id` names this configuration (the artifact key for
      // its default one), so a named configuration never overwrites the default's entries.
      qc.setQueryData(["config", config.id], config);
      void qc.invalidateQueries({ queryKey: ["public-models"] });
      qc.setQueryData<Library>(["library"], (old) =>
        old
          ? {
              ...old,
              models: old.models.map((model) => {
                if (model.key !== config.key) return model;
                const known = model.configs.some((item) => item.id === config.id);
                return {
                  ...model,
                  config: config.is_default ? config : model.config,
                  configs: known
                    ? model.configs.map((item) => (item.id === config.id ? config : item))
                    : model.configs.concat(config),
                };
              }),
            }
          : old,
      );
    });
    listen(es, "activity", (activity: Activity) => {
      liveCounts.activity += 1;
      update({ activity });
    });
    // The launcher dropped events this stream was too slow to take: everything is read again.
    es.addEventListener("gap", () => {
      helloCount += 1;
      eventsSynced = false;
      streamedEvents = [];
      // The state read belongs to this gap (RX-714): a hello or another gap since supersedes it (it may describe the
      // launcher a restart replaced), and an instance event since is newer than its instance (RX-727).
      const generation = helloCount;
      const instances = liveCounts.instance;
      void api.state().then((launcher) => {
        if (generation !== helloCount) return;
        const current = liveCounts.instance === instances ? launcher : { ...launcher, instance: state.instance ?? launcher.instance };
        update({ launcher: current, instance: current.instance });
        qc.setQueryData(["state"], current);
        qc.setQueryData(["settings"], current.settings);
      }, () => undefined);
      void seed(qc, helloCount, false);
      void qc.invalidateQueries();
    });
    listen(es, "toast", (payload) => showToast(payload.level, payload.message));
    listen(es, "settings", (settings: Settings) => {
      qc.setQueryData(["settings"], settings);
      // An event can overtake or trail a save's own reply: the launcher's current settings are read again.
      void qc.invalidateQueries({ queryKey: ["settings"] });
      patchState(qc, { settings });
      void qc.invalidateQueries({ queryKey: ["state"] });
      // The serve executable may have changed (in this tab or another): its options are read again.
      void qc.invalidateQueries({ queryKey: ["serve-options"] });
      void qc.invalidateQueries({ queryKey: ["public-models"] });
    });
    listen(es, "infernix_release", (release: InfernixRelease) => {
      qc.setQueryData(INFERNIX_RELEASE_KEY, release);
    });
    listen(es, "model_updates", (updates: ModelUpdates) => {
      qc.setQueryData(MODEL_UPDATES_KEY, updates);
    });

    es.onerror = () => {
      es.close();
      if (source === es) source = null;
      if (state.connected || state.disconnectedAt === null) {
        update({ connected: false, disconnectedAt: Date.now() });
      }
      if (stopped || state.signInRequired) return;
      // EventSource hides the HTTP status: ask the session whether a sign-in is what failed, and the state why a running
      // launcher refuses this browser (management from other computers is off, or waits for a restart).
      const refused = (error: unknown): void => {
        const refusal = error instanceof ApiFailure && error.status === 403 ? error.message : null;
        if (refusal !== state.refusal) update({ refusal });
        schedule();
      };
      api.session().then((session) => {
        if (session.required && !session.signed_in) requireSignIn();
        else api.state().then(() => refused(null), refused);
      }, refused);
    };
  };

  const closeStream = (): void => {
    if (timer !== undefined) window.clearTimeout(timer);
    timer = undefined;
    source?.close();
    source = null;
  };
  suspendStream = () => {
    closeStream();
    if (state.connected) update({ connected: false, disconnectedAt: Date.now() });
  };
  resumeStream = () => {
    if (stopped || source !== null) return;
    attempt = 0;
    connect();
  };

  // Any management call answering 401 sign_in (a query or an action) asks for a sign-in.
  const unsubscribeQueries = qc.getQueryCache().subscribe((event) => {
    if (event.type === "updated" && event.action.type === "error" && isSignInFailure(event.action.error)) requireSignIn();
  });
  const unsubscribeMutations = qc.getMutationCache().subscribe((event) => {
    if (event.type === "updated" && event.action.type === "error" && isSignInFailure(event.action.error)) requireSignIn();
  });

  // Another tab may have signed in since: the session cookie is shared, so this tab's sign-in card is asked again when
  // the tab is shown, and goes if the session is valid.
  const recheckSignIn = (): void => {
    if (stopped || !state.signInRequired || document.visibilityState !== "visible") return;
    api.session().then(
      (session) => {
        if (!session.required || session.signed_in) signedIn(qc);
      },
      () => undefined,
    );
  };
  document.addEventListener("visibilitychange", recheckSignIn);
  window.addEventListener("focus", recheckSignIn);

  // The stream of a hidden tab. Not a lost launcher: `connected` stays, so no offline banner greets the return.
  const followVisibility = (): void => {
    if (document.visibilityState === "hidden") {
      if (parkTimer !== undefined || parked) return;
      parkTimer = window.setTimeout(() => {
        parkTimer = undefined;
        parked = true;
        closeStream();
      }, HIDDEN_CLOSE_MS);
      return;
    }
    if (parkTimer !== undefined) window.clearTimeout(parkTimer);
    parkTimer = undefined;
    if (!parked) return;
    parked = false;
    missed = true;
    attempt = 0;
    connect();
  };
  document.addEventListener("visibilitychange", followVisibility);

  connect();
  followVisibility(); // a tab opened in the background
  return () => {
    stopped = true;
    document.removeEventListener("visibilitychange", recheckSignIn);
    document.removeEventListener("visibilitychange", followVisibility);
    window.removeEventListener("focus", recheckSignIn);
    if (parkTimer !== undefined) window.clearTimeout(parkTimer);
    closeStream();
    unsubscribeQueries();
    unsubscribeMutations();
    suspendStream = null;
    resumeStream = null;
  };
}
