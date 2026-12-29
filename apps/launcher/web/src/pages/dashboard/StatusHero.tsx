import { useState } from "react";
import { Link, useNavigate } from "react-router";
import { useMutation } from "@tanstack/react-query";
import {
  ArrowRightLeft,
  Boxes,
  CloudDownload,
  Pin,
  Play,
  Power,
  RotateCw,
  ScrollText,
  SlidersHorizontal,
  TriangleAlert,
  Unplug,
} from "lucide-react";

import { ConfirmDialog } from "@/components/common";
import { CopyButton } from "@/components/CopyButton";
import { IncidentBanner, useActiveIncident } from "@/components/IncidentBanner";
import { StateBadge } from "@/components/StateBadge";
import { AttachDialog } from "@/pages/dashboard/AttachDialog";
import { useLoadModel, useRestartModel } from "@/components/useModelActions";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Hint } from "@/components/ui/tooltip";
import { api } from "@/lib/api";
import { configPath } from "@/lib/configs";
import { useLive } from "@/lib/events";
import { formatContext, formatUptime, quantizationLabel } from "@/lib/format";
import { useEndpoints, useLibrary, useNow, useSettings } from "@/lib/hooks";
import { findConfig, findModel } from "@/lib/library";
import { cn } from "@/lib/utils";

function Chip({ label, value, className }: { label: string; value: string; className?: string }) {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-md border bg-background/50 px-2 py-0.5 text-xs">
      <span className="text-muted-foreground">{label}</span>
      <span className={cn("font-medium tabular-nums", className)}>{value}</span>
    </span>
  );
}

/** The Engine's own warning threshold for holding requests without progress (docs/serving.md). */
const NO_PROGRESS_WARNING_S = 30;

/** Time until an idle unload: "in 14 min", "in under a minute", "in 2 h 05 min". */
function untilUnload(ms: number): string {
  if (ms < 60_000) return "in under a minute";
  const minutes = Math.ceil(ms / 60_000);
  if (minutes < 60) return `in ${minutes} min`;
  return `in ${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, "0")} min`;
}

/** The loaded model at a glance: state, startup progress, actions and the endpoint. */
export function StatusHero() {
  const instance = useLive((live) => live.instance);
  const metrics = useLive((live) => live.metrics);
  const incident = useActiveIncident();
  const { data: library } = useLibrary();
  const { data: settings } = useSettings();
  const endpoints = useEndpoints();
  const now = useNow(1000);
  const navigate = useNavigate();
  const { load, switchNow, dialog, pending: loading } = useLoadModel();
  const restart = useRestartModel();
  const [confirmUnload, setConfirmUnload] = useState(false);
  const [attaching, setAttaching] = useState(false);

  const unload = useMutation({ mutationFn: (force: boolean) => api.unload(force) });

  const state = instance?.state ?? "idle";
  // model_key, pending_model and default_model are configuration ids (an artifact key names the
  // artifact's default configuration).
  const loaded = findConfig(library, instance?.model_key);
  const model = loaded?.model ?? findModel(library, instance?.artifact_key ?? instance?.model_key);
  const config = loaded?.config ?? null;
  const pendingKey = instance?.pending_model ?? null;
  const pending = findConfig(library, pendingKey);
  const pendingName = pending?.config.alias ?? pending?.model.name ?? null;
  const defaultKey = settings?.default_model ?? null;
  const defaultConfig = findConfig(library, defaultKey);
  const emptyLibrary = state === "idle" && library?.models.length === 0 && !library.scanning;
  const title = instance?.alias ?? config?.alias ?? instance?.name ?? null;
  const engine = metrics?.engine ?? null;
  const noProgress = metrics?.live.no_progress_s ?? 0;
  const recoveries = metrics?.live.no_progress_recoveries ?? 0;
  const active = state === "ready" || state === "starting";
  // A named configuration's name; the default one is just the model.
  const configName =
    config !== null
      ? config.is_default
        ? null
        : config.name
      : instance?.config_name && instance.config_name !== "Default"
        ? instance.config_name
        : null;
  // The configuration's own idle limit, else the setting; 0: never.
  const idleMinutes = config?.idle_unload_min ?? settings?.idle_unload_min ?? 0;
  const idleFor =
    state === "ready" && instance && instance.idle_unload_at !== null && instance.in_flight === 0 && instance.waiting === 0
      ? Math.max(0, instance.idle_unload_at - now)
      : null;
  // An incident about this run of this model already explains the failure (and how to fix a load
  // that did not fit); the plain failure notice returns once it is dismissed.
  const incidentExplainsFailure =
    incident !== null &&
    instance !== null &&
    incident.model_key === instance.model_key &&
    (instance.started_at === null || incident.t >= instance.started_at);

  const controlled = instance?.controlled === true;
  const attached = instance?.attached === true && !controlled;
  const requestUnload = () => {
    // Detaching cancels nothing: the server keeps running.
    if ((instance?.in_flight ?? 0) > 0 && !attached) setConfirmUnload(true);
    else unload.mutate(false);
  };

  return (
    <Card className="hero-glow gap-3 py-4">
      {/* The buttons move below the title rather than cut it short. */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4">
        <div className="flex min-w-0 flex-auto items-center gap-3">
          <StateBadge state={state} className="shrink-0" />
          <div className="min-w-0">
            <div className="text-lg leading-tight font-semibold tracking-tight [overflow-wrap:anywhere] md:text-xl" title={title ?? undefined}>
              {title ?? "No model loaded"}
            </div>
            <div className="mt-0.5 flex min-w-0 flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
              {active && controlled ? (
                <Hint label="The launcher controls this server. Unloading, switching models or exiting stops it.">
                  <Badge variant="accent" className="cursor-default">
                    Managed · port {instance?.port}
                  </Badge>
                </Hint>
              ) : active && attached ? (
                <Hint label="A server the launcher did not start: it shows its stats and log and routes requests to it, and never stops or restarts it">
                  <Badge variant="accent" className="cursor-default">
                    <Unplug />
                    Attached · port {instance?.port}
                  </Badge>
                </Hint>
              ) : null}
              {active && instance?.pinned ? (
                <Hint label="Every request goes to this model, whatever it names (Settings, Model routing)">
                  <Badge variant="accent" className="cursor-default">
                    <Pin />
                    Pinned
                  </Badge>
                </Hint>
              ) : null}
              {configName ? (
                <Badge variant="secondary" title="Configuration" className="max-w-full whitespace-normal [overflow-wrap:anywhere]">
                  {configName}
                </Badge>
              ) : null}
              {model ? (
                <>
                  <Badge variant="outline">{model.family_label}</Badge>
                  {model.quantization ? <Badge variant="muted">{quantizationLabel(model.quantization)}</Badge> : null}
                  {model.name !== title ? <span className="[overflow-wrap:anywhere] sm:truncate">{model.name}</span> : null}
                </>
              ) : attached ? null : emptyLibrary ? (
                <span>Add a folder in Models or download your first model from Discover.</span>
              ) : state === "idle" ? (
                <span>Choose a model or let the first request load it automatically.</span>
              ) : null}
            </div>
          </div>
        </div>

        <div className="flex min-w-0 flex-wrap items-center gap-2">
          {active && attached ? (
            <Button variant="outline" size="sm" disabled={unload.isPending} onClick={requestUnload}>
              <Unplug />
              Detach
            </Button>
          ) : null}
          {active && !attached ? (
            <>
              {model ? (
                <Button variant="outline" size="sm" onClick={() => navigate(configPath(config?.id ?? model.key))}>
                  <SlidersHorizontal />
                  Configure
                </Button>
              ) : null}
              <Button variant="outline" size="sm" disabled={restart.pending} onClick={() => restart.restart()}>
                <RotateCw />
                Restart
              </Button>
              <Button variant="outline" size="sm" disabled={unload.isPending} onClick={requestUnload}>
                <Power />
                Unload
              </Button>
            </>
          ) : null}
          {state === "failed" && controlled ? (
            <Button size="sm" disabled={restart.pending} onClick={() => restart.restart()}>
              <RotateCw />
              Retry
            </Button>
          ) : state === "failed" && instance?.model_key && !attached ? (
            <Button size="sm" disabled={loading} onClick={() => load(instance.model_key ?? "", title ?? "the model")}>
              <RotateCw />
              Retry
            </Button>
          ) : null}
          {state === "idle" && defaultConfig ? (
            <Button size="sm" className="max-w-full" disabled={loading} onClick={() => load(defaultConfig.config.id, defaultConfig.config.alias)}>
              <Play />
              <span className="truncate" title={defaultConfig.config.alias}>Load {defaultConfig.config.alias}</span>
            </Button>
          ) : null}
          {state === "idle" || state === "failed" ? (
            <Button variant="outline" size="sm" onClick={() => setAttaching(true)}>
              <Unplug />
              Attach…
            </Button>
          ) : null}
          {state === "idle" || state === "failed" ? (
            <Button variant={state === "idle" && !defaultConfig && !emptyLibrary ? "default" : "outline"} size="sm" asChild>
              <Link to="/models">
                <Boxes />
                Models
              </Link>
            </Button>
          ) : null}
          {emptyLibrary ? (
            <Button size="sm" asChild>
              <Link to="/discover">
                <CloudDownload />
                Discover
              </Link>
            </Button>
          ) : null}
        </div>
      </div>

      {state === "starting" || state === "stopping" ? (
        <div className="flex flex-col gap-1.5 px-4">
          <Progress value={null} tone={state === "starting" ? "primary" : "muted"} />
          <div className="flex items-center justify-between gap-3 text-xs text-muted-foreground">
            <span className="min-w-0 truncate font-mono">
              {instance?.phase || (state === "starting" ? "Starting infernix-serve…" : "Stopping…")}
            </span>
            {instance?.started_at && state === "starting" ? (
              <span className="shrink-0 tabular-nums">{formatUptime(now - instance.started_at)}</span>
            ) : null}
          </div>
        </div>
      ) : null}

      {incident ? (
        <div className="px-4">
          <IncidentBanner key={incident.t} incident={incident} />
        </div>
      ) : null}

      {state === "failed" && instance && !incidentExplainsFailure ? (
        <div className="px-4">
          <Alert variant="destructive">
            <TriangleAlert />
            <AlertTitle>
              infernix-serve stopped{instance.exit_code !== null ? ` (exit status ${instance.exit_code})` : ""}
            </AlertTitle>
            <AlertDescription>
              <p className="font-mono text-xs break-words">{instance.error ?? instance.phase ?? "No message."}</p>
              <span className="inline-flex items-center gap-1 text-xs">
                <ScrollText className="size-3.5" />
                The console below keeps its last lines.
              </span>
            </AlertDescription>
          </Alert>
        </div>
      ) : null}

      {state === "ready" && noProgress >= NO_PROGRESS_WARNING_S ? (
        <div className="px-4">
          <Alert variant="warning">
            <TriangleAlert />
            <AlertTitle>No progress for {Math.round(noProgress)} s</AlertTitle>
            <AlertDescription>
              <p>
                The server holds requests and has completed nothing in that time. After two minutes it recovers by itself:
                the running requests end with an error and waiting ones carry on. The console below has its report.
              </p>
            </AlertDescription>
          </Alert>
        </div>
      ) : null}

      {pendingKey && instance ? (
        <div className="px-4">
          <Alert variant="info">
            <ArrowRightLeft />
            <AlertTitle>Switching to {pendingName ?? "another model"}</AlertTitle>
            <AlertDescription>
              <p>
                Waiting for {instance.in_flight} running request{instance.in_flight === 1 ? "" : "s"} on {title ?? "the current model"}{" "}
                to finish{settings ? ` (at most ${settings.drain_timeout_s} s)` : ""}; {instance.waiting} request
                {instance.waiting === 1 ? " waits" : "s wait"} for the new model.
              </p>
              {pending ? (
                <Button size="xs" variant="outline" className="mt-1" onClick={() => switchNow(pending.config.id, pending.config.alias)}>
                  Switch now
                </Button>
              ) : null}
            </AlertDescription>
          </Alert>
        </div>
      ) : null}

      <div className="flex flex-col gap-2 border-t px-4 pt-3 text-xs lg:flex-row lg:items-center lg:justify-between">
        <div className="flex flex-wrap items-center gap-1.5 empty:hidden">
          {state === "ready" && instance?.ready_at ? (
            <Chip label="Running for" value={formatUptime(now - instance.ready_at)} className="min-w-[7ch]" />
          ) : null}
          {engine ? <Chip label="Context" value={formatContext(engine.max_context)} /> : null}
          {engine ? <Chip label="Concurrent requests" value={String(engine.max_concurrency)} /> : null}
          {engine ? <Chip label="KV cache" value={engine.kv} /> : null}
          {engine && engine.speculative_backend && engine.speculative_backend !== "none" ? (
            <Chip label="Drafter" value={engine.speculative_backend} />
          ) : null}
          {state === "ready" && recoveries > 0 ? (
            <Hint label="Times the server made no progress for two minutes while holding requests and recovered by ending them with an error (since it started)">
              <span>
                <Chip label="Stalls recovered" value={String(recoveries)} />
              </span>
            </Hint>
          ) : null}
          {!engine && model ? <Chip label="Context" value={formatContext((config ?? model.config).context_length)} /> : null}
          {/* Last, and there while requests run too, so the others stay where they are. */}
          {state === "ready" && !attached && (idleFor !== null || idleMinutes > 0) ? (
            <Chip
              label="Unloads"
              value={idleFor !== null ? `${untilUnload(idleFor)} if idle` : `after ${idleMinutes} min idle`}
              className="min-w-[17ch]"
            />
          ) : null}
        </div>
        <div className="flex min-w-0 flex-wrap gap-x-5 gap-y-1">
          {[["OpenAI", endpoints.openai], ["Anthropic", endpoints.anthropic]].map(([name, url]) => (
            <div key={name} className="flex min-w-0 items-center gap-2 max-sm:w-full">
              <span className="shrink-0 text-muted-foreground max-sm:w-14">{name}</span>
              <code className="min-w-0 select-all [overflow-wrap:anywhere]">{url}</code>
              <CopyButton
                text={url}
                size="icon-xs"
                className="text-primary-text max-sm:ml-auto"
                aria-label={`Copy ${name} base URL`}
                toastMessage={`${name} base URL copied`}
              />
            </div>
          ))}
        </div>
      </div>

      {dialog}
      {restart.dialog}
      {attaching ? <AttachDialog open onOpenChange={setAttaching} /> : null}
      <ConfirmDialog
        open={confirmUnload}
        onOpenChange={setConfirmUnload}
        title="Unload the model?"
        description={`${instance?.in_flight ?? 0} request(s) are running; unloading cancels them. The prefix cache is saved first when it is set to persist.`}
        confirmLabel="Unload"
        destructive
        onConfirm={() => unload.mutate(true)}
      />
    </Card>
  );
}
