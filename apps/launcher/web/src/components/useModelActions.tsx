import { useState, type ReactNode } from "react";
import { useMutation } from "@tanstack/react-query";
import { toast } from "sonner";

import { ConfirmDialog } from "@/components/common";
import { api } from "@/lib/api";
import { useLive } from "@/lib/events";

interface Target {
  /** Configuration id: the artifact key, or `<artifact key>@<8 hex>`. */
  key: string;
  name: string;
  /** Asked to switch now: waiting for the running requests is no answer to offer. */
  now?: boolean;
}

function requests(count: number): string {
  return `${count} request${count === 1 ? " is" : "s are"} running`;
}

/** Load (or switch to) a configuration by its id. Another configuration of the same artifact is a
 * switch too (other parameters). While the loaded one has requests running, asks whether to wait
 * for them (drain, the default) or cancel them and switch at once. */
export function useLoadModel(): {
  load: (configId: string, name: string) => void;
  /** Ends a switch's wait for the running requests, after asking. */
  switchNow: (configId: string, name: string) => void;
  dialog: ReactNode;
  pending: boolean;
} {
  const instance = useLive((live) => live.instance);
  const [confirm, setConfirm] = useState<Target | null>(null);
  const mutation = useMutation({
    mutationFn: ({ key, force }: { key: string; force: boolean }) => api.load(key, force),
  });

  const run = (target: Target, force: boolean) => {
    mutation.mutate(
      { key: target.key, force },
      {
        onSuccess: () => {
          toast.info(force ? `Switching to ${target.name}` : `Loading ${target.name}`);
        },
      },
    );
  };

  const load = (configId: string, name: string) => {
    const busy =
      instance !== null &&
      instance.model_key !== null &&
      instance.model_key !== configId &&
      instance.in_flight > 0 &&
      (instance.state === "ready" || instance.state === "starting");
    if (busy) {
      setConfirm({ key: configId, name });
      return;
    }
    run({ key: configId, name }, false);
  };

  const switchNow = (configId: string, name: string) => {
    if ((instance?.in_flight ?? 0) > 0) setConfirm({ key: configId, name, now: true });
    else run({ key: configId, name }, true);
  };

  const running = instance?.in_flight ?? 0;
  const dialog = confirm?.now ? (
    <ConfirmDialog
      open
      onOpenChange={(open) => {
        if (!open) setConfirm(null);
      }}
      title={`Switch to ${confirm.name} now?`}
      description={`${requests(running)} on ${instance?.alias ?? "the loaded model"}: switching now cancels ${running === 1 ? "it" : "them"}.`}
      confirmLabel="Switch now"
      destructive
      onConfirm={() => run(confirm, true)}
    />
  ) : (
    <ConfirmDialog
      open={confirm !== null}
      onOpenChange={(open) => {
        if (!open) setConfirm(null);
      }}
      title={`Switch to ${confirm?.name ?? "this model"}?`}
      description={
        <span>
          {requests(running)} on{" "}
          <span className="font-medium text-foreground">{instance?.alias ?? "the loaded model"}</span>. The launcher can
          let {running === 1 ? "it" : "them"} finish first (up to the drain timeout), or cancel{" "}
          {running === 1 ? "it" : "them"} and switch now.
        </span>
      }
      confirmLabel="Switch when done"
      onConfirm={() => {
        if (confirm) run(confirm, false);
      }}
      secondaryLabel="Switch now"
      onSecondary={() => {
        if (confirm) run(confirm, true);
      }}
    />
  );

  return { load, switchNow, dialog, pending: mutation.isPending };
}

/** Restart the loaded model with its saved settings. A restart does not wait for the running requests, so it asks first
 * while there are some. `configId`: only while that configuration is the one loaded (the launcher checks). */
export function useRestartModel(): { restart: (configId?: string) => void; dialog: ReactNode; pending: boolean } {
  const instance = useLive((live) => live.instance);
  const [confirm, setConfirm] = useState<{ configId?: string } | null>(null);
  const mutation = useMutation({ mutationFn: (configId?: string) => api.restart(configId) });
  const running = instance?.in_flight ?? 0;
  return {
    restart: (configId) => {
      if (running > 0) setConfirm({ configId });
      else mutation.mutate(configId);
    },
    pending: mutation.isPending,
    dialog: (
      <ConfirmDialog
        open={confirm !== null}
        onOpenChange={(open) => {
          if (!open) setConfirm(null);
        }}
        title={`Restart ${instance?.alias ?? "the model"}?`}
        description={`${requests(running)}: a restart cancels ${running === 1 ? "it" : "them"}.`}
        confirmLabel="Restart now"
        destructive
        onConfirm={() => mutation.mutate(confirm?.configId)}
      />
    ),
  };
}
