// Deleting an artifact's, a drafter's, an n-gram volume's, a LoRA adapter's or an ablation sidecar's files from disk.
// The user types the file (an adapter's or sidecar's: folder) name to confirm (sent as `confirm`); files a running
// server holds are refused here as the launcher refuses them.

import { useEffect, useState, type ReactNode } from "react";
import { LoaderCircle, Lock, Trash2 } from "lucide-react";
import { toast } from "sonner";

import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import type {
  AblationSidecar,
  DrafterArtifact,
  InstanceInfo,
  LoraAdapter,
  ModelArtifact,
  NgramVolume,
} from "@/lib/api-types";
import { loadedArtifactKey, pathInUse, useDeleteFiles, volumeInUse, type FileKind } from "@/lib/configs";
import { formatBytes } from "@/lib/format";

export interface DeleteTarget {
  kind: FileKind;
  key: string;
  /** What the user types to confirm. */
  fileName: string;
  /** Shown in the title. */
  title: string;
  path: string;
  bytes: number;
  /** What goes, beyond the file itself. */
  details: ReactNode;
  /** Why it cannot be deleted now, or null. */
  blocked: string | null;
}

export function modelDeleteTarget(model: ModelArtifact, instance: InstanceInfo | null): DeleteTarget {
  const loaded = loadedArtifactKey(instance) === model.key;
  const named = model.configs.length - 1;
  return {
    kind: "model",
    key: model.key,
    fileName: model.file_name,
    title: model.name,
    path: model.path,
    bytes: model.bytes,
    details: (
      <>
        {model.file_count > 1 ? `All ${model.file_count} parts` : "The artifact"}, its .conversion.json and
        .expert-state sidecars
        {named > 0
          ? `, and its ${model.configs.length} configurations (the default and ${named} named)`
          : ", and its configuration"}
        .
        {model.locations.length > 1 ? (
          <span className="mt-1 block">
            Only the copy at the path below is deleted. The other{model.locations.length > 2 ? "s stay" : " stays"} on disk:{" "}
            <span className="font-mono text-xs break-all">{model.locations.filter((path) => path !== model.path).join(", ")}</span>
          </span>
        ) : null}
      </>
    ),
    blocked: loaded ? "This model is loaded. Unload it (or switch to another) first." : null,
  };
}

export function drafterDeleteTarget(drafter: DrafterArtifact, instance: InstanceInfo | null): DeleteTarget {
  return {
    kind: "drafter",
    key: drafter.key,
    fileName: drafter.file_name,
    title: drafter.name,
    path: drafter.path,
    bytes: drafter.bytes,
    details: "The drafter artifact. Configurations that name it with --draft-model fail to start until you pick another.",
    blocked: pathInUse(instance, drafter.path) ? "The loaded model drafts with it. Unload it first." : null,
  };
}

export function volumeDeleteTarget(volume: NgramVolume, instance: InstanceInfo | null): DeleteTarget {
  return {
    kind: "ngram",
    key: volume.key,
    fileName: volume.file_name,
    title: volume.file_name,
    path: volume.path,
    bytes: volume.bytes,
    details:
      volume.own_for.length > 0
        ? "The n-gram table, which is a model's own <entry>.ngram: that model needs another volume (--ngram-volume) to start."
        : "The n-gram table. Configurations that name it with --ngram-volume fail to start until you pick another.",
    blocked: volumeInUse(instance, volume.path, volume.own_for) ? "The loaded model reads this table. Unload it first." : null,
  };
}

export function adapterDeleteTarget(adapter: LoraAdapter, instance: InstanceInfo | null): DeleteTarget {
  const weights = `${adapter.path}${adapter.path.includes("\\") ? "\\" : "/"}adapter_model.safetensors`;
  return {
    kind: "adapter",
    key: adapter.key,
    fileName: adapter.name,
    title: adapter.name,
    path: adapter.path,
    bytes: adapter.bytes,
    details:
      "The LoRA adapter's adapter_model.safetensors and adapter_config.json (and its folder, when nothing else is in it). Configurations that name it (--lora, --dynamic-lora) fail to start until you pick another.",
    blocked:
      pathInUse(instance, adapter.path) || pathInUse(instance, weights)
        ? "The loaded model runs with this adapter. Unload it first."
        : null,
  };
}

export function sidecarDeleteTarget(sidecar: AblationSidecar, instance: InstanceInfo | null): DeleteTarget {
  return {
    kind: "sidecar",
    key: sidecar.key,
    fileName: sidecar.name,
    title: sidecar.name,
    path: sidecar.path,
    bytes: sidecar.bytes,
    details:
      `The ${sidecar.gate_only ? "gate" : "ablation sidecar"}'s .safetensors file. Configurations that name it (--ablate, --ablation-gate) fail to start until you pick another.`,
    blocked: pathInUse(instance, sidecar.path) ? "The loaded model runs with this sidecar. Unload it first." : null,
  };
}

export function DeleteFilesDialog({
  target,
  onOpenChange,
}: {
  /** null closes the dialog. */
  target: DeleteTarget | null;
  onOpenChange: (open: boolean) => void;
}) {
  const remove = useDeleteFiles();
  const [typed, setTyped] = useState("");

  useEffect(() => {
    setTyped("");
  }, [target?.kind, target?.key]);

  const matches = target !== null && typed === target.fileName;
  const submit = () => {
    const current = target;
    if (!current || !matches || current.blocked || remove.isPending) return;
    remove.mutate(
      { kind: current.kind, key: current.key, confirm: typed },
      {
        onSuccess: (answer) => {
          const { freed_bytes: freed, kept_files: kept = [] } = answer as { freed_bytes?: number; kept_files?: string[] };
          // A link of a Hugging Face cache goes alone, and the disk stays as full as it was.
          if (kept.length > 0) toast.warning(`Deleted the link ${current.fileName}: the file itself stays at ${kept[0]}`);
          else toast.success(`Deleted ${current.fileName} (${formatBytes(freed ?? current.bytes)} freed)`);
          onOpenChange(false);
        },
      },
    );
  };

  return (
    <Dialog open={target !== null} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-lg">
        {target ? (
          <>
            <DialogHeader>
              <DialogTitle>Delete {target.title} from disk?</DialogTitle>
              <DialogDescription asChild>
                <div className="flex flex-col gap-2">
                  <span>
                    {target.details} {formatBytes(target.bytes)} are freed. This cannot be undone: a file that is not
                    published for download (your own conversion, adapter or sidecar) is gone unless you have another copy.
                  </span>
                  <span className="font-mono text-xs break-all text-foreground">{target.path}</span>
                </div>
              </DialogDescription>
            </DialogHeader>
            {target.blocked ? (
              <Alert variant="warning">
                <Lock />
                <AlertDescription>{target.blocked}</AlertDescription>
              </Alert>
            ) : null}
            <form
              className="flex flex-col gap-1.5"
              onSubmit={(event) => {
                event.preventDefault();
                submit();
              }}
            >
              <label htmlFor="delete-confirm" className="text-sm">
                Type <span className="font-mono font-semibold select-all">{target.fileName}</span> to confirm
              </label>
              <Input
                id="delete-confirm"
                value={typed}
                spellCheck={false}
                autoComplete="off"
                className="font-mono text-xs"
                disabled={target.blocked !== null}
                onChange={(event) => setTyped(event.target.value)}
              />
              <DialogFooter className="mt-3">
                <Button variant="ghost" onClick={() => onOpenChange(false)}>
                  Cancel
                </Button>
                <Button
                  type="submit"
                  variant="destructive"
                  disabled={!matches || target.blocked !== null || remove.isPending}
                >
                  {remove.isPending ? <LoaderCircle className="animate-spin" /> : <Trash2 />}
                  Delete files
                </Button>
              </DialogFooter>
            </form>
          </>
        ) : null}
      </DialogContent>
    </Dialog>
  );
}
