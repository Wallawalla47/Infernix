// The folder and file browser of the computer running the launcher (GET fs): Browse beside a path box, the model
// folders, the download and log folders.
import { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowUp,
  Check,
  ChevronRight,
  File,
  Folder,
  FolderOpen,
  FolderPlus,
  HardDrive,
  LoaderCircle,
  RefreshCw,
} from "lucide-react";
import { toast } from "sonner";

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
import { api, errorMessage } from "@/lib/api";
import type { FsListing } from "@/lib/api-types";
import { formatBytes } from "@/lib/format";
import { cleanPath, cn, joinPath, pathSeparator } from "@/lib/utils";

/** Breadcrumb segments of a host path, each with the path up to it. */
function crumbs(path: string): { name: string; path: string }[] {
  if (path.length === 0) return [];
  const sep = pathSeparator(path);
  const out: { name: string; path: string }[] = [];
  if (sep === "/") {
    out.push({ name: "/", path: "/" });
    let current = "";
    for (const part of path.split("/").filter((p) => p.length > 0)) {
      current += `/${part}`;
      out.push({ name: part, path: current });
    }
    return out;
  }
  const parts = path.split("\\").filter((p) => p.length > 0);
  let current = "";
  parts.forEach((part, index) => {
    current = index === 0 ? `${part}\\` : joinPath(current, part);
    out.push({ name: part, path: current });
  });
  return out;
}

/** What a file picker offers. */
export interface FileChoice {
  /** The name endings its list shows, lowercase (".json"); every file when absent. */
  extensions?: readonly string[];
  /** A file the server writes: a name the folder does not hold yet may be typed. */
  newFile?: boolean;
}

/** Whether a file picker lists this file name. */
export function offersFile(choice: FileChoice, name: string): boolean {
  const lower = name.toLowerCase();
  return !choice.extensions || choice.extensions.length === 0 || choice.extensions.some((end) => lower.endsWith(end));
}

/** Where a picker opens for a box's value: the value itself (a file's folder lists with the file chosen), or the
 * drives when it names no folder ("off", "auto", empty). */
function startPath(value: string | undefined): string {
  const path = cleanPath(value ?? "");
  return path.includes("/") || path.includes("\\") ? path : "";
}

/** A folder picker, or with `files` a file picker: its folder's files are listed after its folders (those
 * `files.extensions` names), and the name box under the list holds the chosen file. */
export function PathPicker({
  open,
  onOpenChange,
  initialPath,
  title,
  description,
  confirmLabel,
  files,
  onSelect,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  initialPath?: string;
  title?: string;
  description?: string;
  confirmLabel?: string;
  files?: FileChoice;
  onSelect: (path: string) => void;
}) {
  const queryClient = useQueryClient();
  const fileMode = files !== undefined;
  const [path, setPath] = useState(() => startPath(initialPath));
  const [typed, setTyped] = useState(() => startPath(initialPath));
  const [newFolder, setNewFolder] = useState<string | null>(null);
  // The file name chosen or typed; null takes the listing's `selected` (a file path lists its folder with it).
  const [name, setName] = useState<string | null>(null);

  useEffect(() => {
    if (open) {
      const start = startPath(initialPath);
      setPath(start);
      setTyped(start);
      setNewFolder(null);
      setName(null);
    }
  }, [open, initialPath]);

  const listing = useQuery<FsListing>({
    queryKey: ["fs", path, fileMode ? "files" : "folders"],
    queryFn: () => api.listDir(path, fileMode),
    enabled: open,
    staleTime: 5_000,
  });

  const data = listing.data;
  const current = data?.path ?? path;
  const shownName = name ?? data?.selected ?? "";

  /** Lists `next`; a name already chosen stays (a new file's name survives a change of folder) unless `fresh`, as
   * for a typed path, which may itself name the file. */
  const go = (next: string, fresh = false) => {
    setName(fresh ? null : shownName);
    setPath(next);
    setTyped(next);
    setNewFolder(null);
  };

  const createFolder = async () => {
    const folder = (newFolder ?? "").trim();
    if (folder.length === 0 || current.length === 0) return;
    const target = joinPath(current, folder);
    try {
      await api.mkdir(target);
      await queryClient.invalidateQueries({ queryKey: ["fs"] });
      go(target);
    } catch (error) {
      toast.error(errorMessage(error));
    }
  };

  const entries = data?.entries ?? [];
  const shown = entries.filter((entry) => entry.kind !== "file" || (files && offersFile(files, entry.name)));
  const hiddenFiles = entries.length - shown.length;
  const fileName = shownName.trim();
  // The box takes a name in the listed folder, never a path (the folder is picked above).
  const notAName = /[\\/]/.test(fileName) || fileName === "." || fileName === "..";
  const listed = !(current.length === 0 || listing.isLoading || listing.isError || Boolean(data?.error));
  // A folder that could not be listed (missing, unreadable) is not offered; a file must be one it lists (of a kind
  // the picker offers) unless it is new.
  const ready = files
    ? listed &&
      fileName.length > 0 &&
      !notAName &&
      (Boolean(files.newFile) || shown.some((entry) => entry.kind === "file" && entry.name === fileName))
    : listed;
  const choose = (chosen: string) => {
    onSelect(chosen);
    onOpenChange(false);
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      {/* One column no wider than the dialog: a long path truncates instead of widening it past its buttons. */}
      <DialogContent className="grid-cols-[minmax(0,1fr)] gap-3 sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>{title ?? (fileMode ? "Choose a file" : "Choose a folder")}</DialogTitle>
          <DialogDescription>
            {description ?? (fileMode ? "Files on the computer running the launcher." : "Folders on the computer running the launcher.")}
          </DialogDescription>
        </DialogHeader>

        <form
          className="flex gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            go(cleanPath(typed), true);
          }}
        >
          <Input
            value={typed}
            onChange={(event) => setTyped(event.target.value)}
            placeholder={fileMode ? "Type or paste a path, or pick a drive below" : "Type a path, or pick a drive below"}
            className="font-mono text-xs"
            spellCheck={false}
          />
          <Button type="submit" variant="outline">
            Go
          </Button>
        </form>

        <div className="flex min-h-7 flex-wrap items-center gap-1 text-xs">
          <Button variant="ghost" size="xs" onClick={() => go("")}>
            <HardDrive />
            Drives
          </Button>
          {crumbs(current).map((crumb) => (
            <span key={crumb.path} className="flex items-center gap-1">
              <ChevronRight className="size-3 text-muted-foreground" />
              <button
                type="button"
                className="max-w-40 truncate rounded px-1 py-0.5 hover:bg-accent"
                onClick={() => go(crumb.path)}
              >
                {crumb.name}
              </button>
            </span>
          ))}
        </div>

        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" disabled={!data?.parent && current.length === 0} onClick={() => go(data?.parent ?? "")}>
            <ArrowUp />
            Up
          </Button>
          <Button variant="outline" size="sm" disabled={current.length === 0} onClick={() => setNewFolder("")}>
            <FolderPlus />
            New folder
          </Button>
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label="Refresh"
            onClick={() => void queryClient.invalidateQueries({ queryKey: ["fs", path] })}
          >
            <RefreshCw />
          </Button>
          <div className="ml-auto text-xs text-muted-foreground tabular-nums">
            {data?.free_bytes != null ? `${formatBytes(data.free_bytes)} free` : null}
            {data?.free_bytes != null && data.total_bytes != null ? ` of ${formatBytes(data.total_bytes)}` : null}
          </div>
        </div>

        {newFolder !== null ? (
          <form
            className="flex gap-2"
            onSubmit={(event) => {
              event.preventDefault();
              void createFolder();
            }}
          >
            <Input
              autoFocus
              value={newFolder}
              onChange={(event) => setNewFolder(event.target.value)}
              placeholder="New folder name"
            />
            <Button type="submit" disabled={newFolder.trim().length === 0}>
              Create
            </Button>
            <Button variant="ghost" onClick={() => setNewFolder(null)}>
              Cancel
            </Button>
          </form>
        ) : null}

        <div className="h-72 overflow-y-auto rounded-lg border">
          {listing.isLoading ? (
            <div className="flex h-full items-center justify-center text-sm text-muted-foreground">
              <LoaderCircle className="mr-2 size-4 animate-spin" />
              Reading…
            </div>
          ) : listing.isError ? (
            <div className="p-4 text-sm text-critical">{errorMessage(listing.error)}</div>
          ) : data?.error ? (
            <div className="p-4 text-sm text-critical">{data.error}</div>
          ) : (
            <>
              {shown.length === 0 ? (
                <div className="p-4 text-sm text-muted-foreground">
                  {fileMode ? "No folders or matching files here." : "No folders here."}
                </div>
              ) : (
                <ul className="divide-y">
                  {shown.map((entry) => (
                    <li key={entry.path}>
                      <button
                        type="button"
                        className={cn(
                          "flex w-full items-center gap-2.5 px-3 py-2 text-left text-sm hover:bg-accent/60",
                          entry.kind === "file" && entry.name === fileName && "bg-accent",
                        )}
                        onClick={() => (entry.kind === "file" ? setName(entry.name) : go(entry.path))}
                        onDoubleClick={() => {
                          if (entry.kind === "file") choose(entry.path);
                        }}
                      >
                        {entry.kind === "drive" ? (
                          <HardDrive className="size-4 shrink-0 text-muted-foreground" />
                        ) : entry.kind === "file" ? (
                          <File className="size-4 shrink-0 text-muted-foreground" />
                        ) : (
                          <Folder className="size-4 shrink-0 text-primary/80" />
                        )}
                        <span className="min-w-0 flex-1 truncate">{entry.name}</span>
                        {entry.kind === "file" && entry.size_bytes != null ? (
                          <span className="shrink-0 text-xs text-muted-foreground tabular-nums">{formatBytes(entry.size_bytes)}</span>
                        ) : null}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              {hiddenFiles > 0 ? (
                <div className="px-3 py-2 text-xs text-muted-foreground">
                  {hiddenFiles} other file{hiddenFiles === 1 ? "" : "s"} not shown (
                  {(files?.extensions ?? []).join(", ")} only)
                </div>
              ) : null}
            </>
          )}
        </div>

        {files ? (
          <Input
            value={shownName}
            onChange={(event) => setName(event.target.value)}
            placeholder={files.newFile ? "File name (an existing file, or a new one)" : "File name: pick one above"}
            aria-label="File name"
            className="font-mono text-xs"
            spellCheck={false}
          />
        ) : null}

        <DialogFooter className="items-center sm:justify-between">
          <div className={cn("min-w-0 truncate font-mono text-xs text-muted-foreground", current.length === 0 && "invisible")}>
            {fileMode && notAName
              ? "A file name, not a path: pick its folder above"
              : fileMode && fileName.length > 0 && current.length > 0
                ? joinPath(current, fileName)
                : current}
          </div>
          <div className="flex shrink-0 gap-2">
            <Button variant="ghost" onClick={() => onOpenChange(false)}>
              Cancel
            </Button>
            <Button disabled={!ready} onClick={() => choose(fileMode ? joinPath(current, fileName) : current)}>
              <Check />
              {confirmLabel ?? (fileMode ? "Use this file" : "Use this folder")}
            </Button>
          </div>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

/** Browse beside a path box: a file picker with `files`, else a folder picker, opened at the box's value. */
export function BrowseButton({
  value,
  title,
  description,
  files,
  onSelect,
  size = "default",
}: {
  value: string;
  title: string;
  description?: string;
  files?: FileChoice;
  onSelect: (path: string) => void;
  size?: "default" | "sm";
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button variant="outline" size={size} className="shrink-0" onClick={() => setOpen(true)}>
        <FolderOpen />
        Browse
      </Button>
      <PathPicker
        open={open}
        onOpenChange={setOpen}
        initialPath={value}
        title={title}
        description={description}
        files={files}
        onSelect={onSelect}
      />
    </>
  );
}
