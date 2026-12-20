import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ExternalLink, FolderOpen, HardDriveDownload, LoaderCircle, Puzzle, TriangleAlert } from "lucide-react";
import { toast } from "sonner";

import { PathPicker } from "@/components/PathPicker";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { api, errorMessage } from "@/lib/api";
import type { CatalogEntry, DownloadRequest, Library, RepoFile, RepoFileRole, RepoListing } from "@/lib/api-types";
import { NGRAM_FORMAT_LABELS, formatBytes } from "@/lib/format";
import { useDebounced, useSettings } from "@/lib/hooks";
import { adapterFolderName, hasDrafterFor, hasNgramVolumeFor, preselectsDrafter } from "@/lib/library";
import { baseName, cleanPath, cn, dirName, joinPath, pathInside, sum } from "@/lib/utils";

const ROLE_LABEL: Record<RepoFileRole, string> = {
  model: "model",
  "model-part": "model part",
  drafter: "drafter",
  ngram: "n-gram volume",
  "expert-state": "expert state",
  report: "report",
  adapter: "LoRA adapter",
  other: "other",
};

/** The largest rank infernix-serve's --lora applies (docs/lora.md). */
const MAX_LORA_RANK = 128;

function AdapterFacts({ listing }: { listing: RepoListing }) {
  const config = listing.adapter;
  return (
    <div className="flex flex-col gap-1 rounded-lg bg-muted/50 px-3 py-2 text-xs text-muted-foreground">
      <span className="flex items-center gap-1.5 font-medium text-foreground">
        <Puzzle className="size-3.5 shrink-0" />
        LoRA adapter
      </span>
      {config ? (
        <>
          <span>
            Base model: <span className="font-mono">{config.base_model ?? "not named"}</span>
          </span>
          <span>
            {config.rank !== null ? `Rank ${config.rank}` : "Rank not named"}
            {config.max_rank !== null && config.max_rank !== config.rank ? ` (up to ${config.max_rank})` : ""}
            {config.alpha !== null ? ` · alpha ${config.alpha}` : ""}
            {config.rslora ? " · rsLoRA" : ""}
            {config.peft_type && config.peft_type !== "LORA" ? ` · ${config.peft_type}` : ""}
          </span>
          {config.target_modules.length > 0 ? <span>Adapts {config.target_modules.join(", ")}</span> : null}
        </>
      ) : (
        <span>{listing.adapter_error ?? "Its adapter_config.json could not be read."}</span>
      )}
      <span>
        It goes in a folder of its own; then pick it on a 27B model's Configure page (LoRA adapter), whose "Will it
        fit?" check asks the server whether it can apply it.
      </span>
    </div>
  );
}

export function sameRepo(a: string, b: string): boolean {
  return a.toLowerCase() === b.toLowerCase();
}

export function repoName(repo: string): string {
  const parts = repo.split("/");
  return parts[parts.length - 1] || repo;
}

/** Whether the library already holds this catalog entry's artifact (matched by name). */
export function inLibrary(entry: CatalogEntry, library: Library | undefined): boolean {
  if (!library) return false;
  const name = repoName(entry.repo).toLowerCase();
  const match = (fileName: string, artifactName: string) =>
    fileName.toLowerCase().startsWith(name) || artifactName.toLowerCase() === name;
  if (entry.kind === "drafter") return library.drafters.some((drafter) => match(drafter.file_name, drafter.name));
  return library.models.some((model) => match(model.file_name, model.name));
}

const NONE = "none";

function optionKey(repo: string, file: string): string {
  return `${repo.toLowerCase()}|${file}`;
}

export function DownloadDialog({
  open,
  onOpenChange,
  repo,
  entry,
  library,
  onQueued,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  repo: string;
  entry: CatalogEntry | null;
  library: Library | undefined;
  onQueued: () => void;
}) {
  const queryClient = useQueryClient();
  const { data: settings } = useSettings();
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [ngram, setNgram] = useState<string>(NONE);
  const [withDrafter, setWithDrafter] = useState(false);
  const [destText, setDest] = useState("");
  // The folder the Save to box names (a pasted "Copy as path" loses its quotes).
  const dest = cleanPath(destText);
  const [subfolder, setSubfolder] = useState(true);
  const [picker, setPicker] = useState(false);
  const [submitting, setSubmitting] = useState(false);

  const listing = useQuery<RepoListing>({
    queryKey: ["repo", repo.toLowerCase()],
    queryFn: () => api.repoFiles(repo),
    enabled: open && repo.length > 0,
    staleTime: 5 * 60_000,
    retry: 0,
  });

  const drafterRepo = entry?.drafter?.repo ?? null;
  const drafterListing = useQuery<RepoListing>({
    queryKey: ["repo", (drafterRepo ?? "").toLowerCase()],
    queryFn: () => api.repoFiles(drafterRepo ?? ""),
    enabled: open && withDrafter && drafterRepo !== null,
    staleTime: 5 * 60_000,
    retry: 0,
  });

  const ngramOptions = entry?.ngram_options ?? [];
  const chooser = ngramOptions.length > 0;

  // Defaults whenever the dialog opens for a repository.
  useEffect(() => {
    if (!open) return;
    setDest(settings?.download_dir ?? "");
    setSubfolder(true);
    if (entry) {
      setWithDrafter(preselectsDrafter(entry, library));
      const recommended = entry.ngram_options.find((option) => option.recommended) ?? entry.ngram_options[0];
      setNgram(recommended && !hasNgramVolumeFor(entry, library) ? optionKey(recommended.repo, recommended.file) : NONE);
    } else {
      setWithDrafter(false);
      setNgram(NONE);
    }
    // Reset only when the dialog opens or the repository changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, repo]);

  // Settings that load after the dialog opened still give it the download folder (a folder typed meanwhile stays).
  const downloadDir = settings?.download_dir ?? "";
  useEffect(() => {
    if (open && downloadDir.length > 0) setDest((old) => (old.length > 0 ? old : downloadDir));
  }, [open, downloadDir]);

  // The files the user ticked or unticked themselves: a refreshed listing (a reconnect, a file that appeared locally)
  // recomputes the defaults but keeps these choices for the files still listed.
  const chosen = useRef(new Map<string, boolean>());
  useEffect(() => {
    chosen.current = new Map();
  }, [open, repo]);
  useEffect(() => {
    if (!listing.data) return;
    setSelected(
      new Set(
        listing.data.files
          .filter(
            (file) =>
              (chosen.current.get(file.path) ??
                (file.default_selected && file.present_locally === null)) &&
              !(chooser && file.role === "ngram"),
          )
          .map((file) => file.path),
      ),
    );
  }, [listing.data, chooser]);

  const free = useQuery({
    queryKey: ["fs", dest],
    queryFn: () => api.listDir(dest),
    enabled: open && dest.length > 0,
    staleTime: 10_000,
    retry: 0,
  });

  const files: RepoFile[] = useMemo(
    () => (listing.data?.files ?? []).filter((file) => !(chooser && file.role === "ngram")),
    [listing.data, chooser],
  );

  // A LoRA adapter's files have the same names in every adapter repository: the launcher always gives one a folder
  // of its own.
  const adapter = listing.data?.kind === "adapter";
  const perRepo = adapter || subfolder;
  const rankTooHigh = (listing.data?.adapter?.max_rank ?? 0) > MAX_LORA_RANK;

  const ngramChoice = ngramOptions.find((option) => optionKey(option.repo, option.file) === ngram) ?? null;
  const drafterFiles = (drafterListing.data?.files ?? []).filter((file) => file.default_selected);

  const mainBytes = sum(files.filter((file) => selected.has(file.path)).map((file) => file.bytes));
  const ngramBytes = ngramChoice
    ? (listing.data?.files.find((file) => sameRepo(ngramChoice.repo, repo) && file.path === ngramChoice.file)?.bytes ??
      ngramChoice.bytes)
    : 0;
  const drafterBytes = withDrafter ? sum(drafterFiles.map((file) => file.bytes)) : 0;
  // A drafter ticked but its files not known (still listing, failed, or none): the download would silently leave it out.
  const drafterMissing = withDrafter && drafterRepo !== null && drafterFiles.length === 0;
  const total = mainBytes + ngramBytes + drafterBytes;
  const freeBytes = free.data?.free_bytes ?? null;
  const requests = (): DownloadRequest[] => {
    const out: DownloadRequest[] = [];
    const main = files.filter((file) => selected.has(file.path)).map((file) => file.path);
    if (ngramChoice && sameRepo(ngramChoice.repo, repo)) main.push(ngramChoice.file);
    // The files are fetched at the revision the sizes above were listed at (not at whatever `main` is by then).
    if (main.length > 0) out.push({ repo, files: main, dest_dir: dest, subfolder: perRepo, revision: listing.data?.revision });
    if (ngramChoice && !sameRepo(ngramChoice.repo, repo)) {
      out.push({ repo: ngramChoice.repo, files: [ngramChoice.file], dest_dir: dest, subfolder: perRepo });
    }
    if (withDrafter && drafterRepo && drafterFiles.length > 0) {
      out.push({
        repo: drafterRepo,
        files: drafterFiles.map((file) => file.path),
        dest_dir: dest,
        subfolder: perRepo,
        revision: drafterListing.data?.revision,
      });
    }
    return out;
  };

  // What the launcher would still fetch for exactly these requests (partial downloads and installed files count as
  // done), and the room: the Download button is gated on this, not on the files' full size.
  // (Asked once the ticks have settled: each estimate makes the launcher read the repository's listing.)
  const plannedKey = JSON.stringify(open && dest.length > 0 && !drafterMissing && !listing.isLoading ? requests() : []);
  const settledKey = useDebounced(plannedKey, 300);
  const planned = JSON.parse(settledKey) as DownloadRequest[];
  const estimate = useQuery({
    queryKey: ["download-estimate", settledKey],
    queryFn: () => Promise.all(planned.map((request) => api.estimateDownload(request))),
    enabled: planned.length > 0,
    staleTime: 10_000,
    retry: 0,
  });
  const needed = estimate.data ? sum(estimate.data.map((item) => item.needed_bytes)) : null;
  const estimateFree = estimate.data?.map((item) => item.free_bytes).find((value) => value !== null) ?? null;
  const room = estimateFree ?? freeBytes;
  // The launcher also wants its spare room (spare_bytes, 1 GiB) beyond what is fetched.
  const spare = estimate.data ? Math.max(0, ...estimate.data.map((item) => item.spare_bytes)) : 0;
  // The estimate when the launcher answered, else the files' full size.
  const tooBig = room !== null && (needed ?? total) + spare > room;
  // Files present with the right size are hashed, and fetched again if they differ: a warning, never a block.
  const unverified = estimate.data ? sum(estimate.data.map((item) => item.unverified_bytes ?? 0)) : 0;
  const unverifiedWarn = unverified > 0 && room !== null && (needed ?? total) + spare + unverified > room;
  const upToDate = estimate.data !== undefined && estimate.data.length > 0 && needed === 0;

  /** Closing the dialog while the requests are being sent stops the ones not yet sent. */
  const dismissed = useRef(false);
  /** Counts the times the dialog opened, closed or changed repository: a submission that outlives its own dialog
   * must not close (or keep sending for) the one opened after it. */
  const dialogRun = useRef(0);
  useEffect(() => {
    dialogRun.current += 1;
  }, [open, repo]);
  const changeOpen = (next: boolean) => {
    if (!next && submitting) dismissed.current = true;
    onOpenChange(next);
  };

  const submit = async () => {
    const list = requests();
    if (list.length === 0 || dest.length === 0) return;
    setSubmitting(true);
    dismissed.current = false;
    const run = dialogRun.current;
    // The requests start one by one: once one is queued the dialog closes whatever follows, so a retry never
    // queues it twice, and a failure says which were queued.
    const queued: DownloadRequest[] = [];
    try {
      for (const request of list) {
        // Cancelled (the dialog closed) while an earlier one was being sent: the rest are not sent.
        if (dismissed.current || dialogRun.current !== run) break;
        await api.startDownload(request);
        queued.push(request);
      }
      if (queued.length < list.length) {
        toast.info(
          queued.length === 0
            ? "Download cancelled"
            : `Download cancelled: ${queued.map((request) => repoName(request.repo)).join(", ")} was already queued (remove it from the list to stop it)`,
        );
      } else {
        toast.success(list.length === 1 ? `Downloading ${repoName(list[0].repo)}` : `Queued ${list.length} downloads`);
      }
    } catch (error) {
      if (queued.length === 0) {
        toast.error(errorMessage(error));
        setSubmitting(false);
        return;
      }
      const failed = list[queued.length];
      toast.error(
        `Queued ${queued.map((request) => repoName(request.repo)).join(", ")}; ` +
          `${repoName(failed.repo)} was not queued: ${errorMessage(error)}`,
      );
    }
    try {
      await queryClient.invalidateQueries({ queryKey: ["downloads"] });
      if (queued.length > 0) onQueued();
      // Only the dialog that was submitted closes: another opened meanwhile keeps its own choice.
      if (dialogRun.current === run) onOpenChange(false);
    } finally {
      setSubmitting(false);
    }
  };

  const toggle = (path: string, checked: boolean) => {
    chosen.current.set(path, checked);
    setSelected((old) => {
      const next = new Set(old);
      if (checked) next.add(path);
      else next.delete(path);
      return next;
    });
  };

  // An adapter's folder is owner--name (its files have the same names in every adapter repository).
  const folderOf = (name: string) => (adapter ? adapterFolderName(name) : repoName(name));
  const target = dest.length > 0 ? (perRepo ? joinPath(dest, folderOf(repo)) : dest) : "";

  return (
    <Dialog open={open} onOpenChange={changeOpen}>
      {/* Its sections may shrink below their content, so a long "Already at" path truncates instead of widening them
          past the dialog. */}
      <DialogContent className="gap-4 sm:max-w-2xl [&>*]:min-w-0">
        <DialogHeader>
          <DialogTitle>Download {entry?.title ?? repoName(repo)}</DialogTitle>
          <DialogDescription asChild>
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <a
                href={`https://huggingface.co/${repo}`}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 font-mono text-xs hover:text-foreground"
              >
                {repo}
                <ExternalLink className="size-3" />
              </a>
              {listing.data ? <span className="text-xs">revision {listing.data.revision.slice(0, 10)}</span> : null}
            </div>
          </DialogDescription>
        </DialogHeader>

        <div className="flex flex-col gap-2">
          <div className="text-sm font-medium">Files</div>
          <div className="max-h-60 overflow-y-auto rounded-lg border">
            {listing.isLoading ? (
              <div className="flex items-center gap-2 p-4 text-sm text-muted-foreground">
                <LoaderCircle className="size-4 animate-spin" />
                Listing the repository…
              </div>
            ) : listing.isError ? (
              <div className="p-4 text-sm text-critical">{errorMessage(listing.error)}</div>
            ) : files.length === 0 ? (
              <div className="p-4 text-sm text-muted-foreground">No files to download.</div>
            ) : (
              <ul className="divide-y">
                {files.map((file) => (
                  <li key={file.path}>
                    <label className="flex cursor-pointer items-center gap-3 px-3 py-2 hover:bg-muted/40">
                      <Checkbox
                        checked={selected.has(file.path)}
                        onCheckedChange={(checked) => toggle(file.path, checked === true)}
                        aria-label={file.path}
                      />
                      <span className="min-w-0 flex-1">
                        <span className="block truncate font-mono text-xs">{file.path}</span>
                        {file.present_locally ? (
                          <span className="block text-[11px] break-all text-muted-foreground">
                            Already at {file.present_locally}
                            {dest.length > 0 && !pathInside(file.present_locally, target)
                              ? `: it is in ${dirName(file.present_locally)}, not in the destination; tick it to download a copy here`
                              : ""}
                          </span>
                        ) : null}
                      </span>
                      <Badge
                        variant={file.role === "model" || file.role === "model-part" || file.role === "adapter" ? "accent" : "muted"}
                      >
                        {ROLE_LABEL[file.role]}
                      </Badge>
                      <span className="w-20 text-right text-xs tabular-nums">{formatBytes(file.bytes)}</span>
                    </label>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>

        {adapter && listing.data ? <AdapterFacts listing={listing.data} /> : null}
        {rankTooHigh ? (
          <Alert variant="warning">
            <TriangleAlert />
            <AlertDescription>
              Rank {listing.data?.adapter?.max_rank}: infernix-serve applies adapters up to rank {MAX_LORA_RANK} and
              refuses this one.
            </AlertDescription>
          </Alert>
        ) : null}

        {chooser ? (
          <div className="flex flex-col gap-2">
            <div>
              <div className="text-sm font-medium">N-gram volume</div>
              <div className="text-xs text-muted-foreground">
                The model needs one on a fast drive (NVMe); any table listed runs it.
                {entry && hasNgramVolumeFor(entry, library) ? " You already have one in your folders." : ""}
              </div>
            </div>
            <div className="flex flex-col gap-1 rounded-lg border p-1" role="radiogroup" aria-label="N-gram volume">
              {[{ key: NONE, label: "None (use one I already have)", bytes: 0, recommended: false, format: null as string | null }, ...ngramOptions.map((option) => ({
                key: optionKey(option.repo, option.file),
                label: option.file,
                bytes: option.bytes,
                recommended: option.recommended,
                format: NGRAM_FORMAT_LABELS[option.format],
              }))].map((choice) => (
                <button
                  key={choice.key}
                  type="button"
                  role="radio"
                  aria-checked={ngram === choice.key}
                  onClick={() => setNgram(choice.key)}
                  className={cn(
                    "flex items-center gap-3 rounded-md px-2.5 py-2 text-left text-sm transition-colors",
                    ngram === choice.key ? "bg-primary/10" : "hover:bg-muted/50",
                  )}
                >
                  <span
                    className={cn(
                      "flex size-4 shrink-0 items-center justify-center rounded-full border",
                      ngram === choice.key ? "border-primary" : "border-input",
                    )}
                  >
                    {ngram === choice.key ? <span className="size-2 rounded-full bg-primary" /> : null}
                  </span>
                  <span className="min-w-0 flex-1 truncate font-mono text-xs">{choice.label}</span>
                  {choice.format ? <Badge variant="muted">{choice.format}</Badge> : null}
                  {choice.recommended ? <Badge variant="accent">recommended</Badge> : null}
                  {choice.bytes > 0 ? <span className="w-20 text-right text-xs tabular-nums">{formatBytes(choice.bytes)}</span> : null}
                </button>
              ))}
            </div>
          </div>
        ) : null}

        {entry?.drafter ? (
          <label className="flex cursor-pointer items-center gap-3 rounded-lg border px-3 py-2.5">
            <Checkbox checked={withDrafter} onCheckedChange={(checked) => setWithDrafter(checked === true)} />
            <span className="min-w-0 flex-1">
              <span className="block text-sm font-medium">Also download the {entry.drafter.name} drafter</span>
              <span className="block truncate text-xs text-muted-foreground">
                {drafterRepo}
                {hasDrafterFor(entry, library) ? " · you already have a compatible drafter" : ""}
              </span>
              <span className="block text-xs text-muted-foreground">
                {entry.drafter.note}
                {entry.drafter.optional ? ". To use it, choose it on the model's Configure page." : ""}
              </span>
            </span>
            <span className="text-xs tabular-nums">
              {withDrafter ? (drafterListing.isLoading ? "…" : formatBytes(drafterBytes)) : null}
            </span>
          </label>
        ) : null}

        <div className="flex flex-col gap-2">
          <div className="text-sm font-medium">Save to</div>
          <div className="flex gap-2">
            <Input
              value={destText}
              onChange={(event) => setDest(event.target.value)}
              placeholder="Choose a folder"
              className="font-mono text-xs"
              spellCheck={false}
            />
            <Button variant="outline" onClick={() => setPicker(true)}>
              <FolderOpen />
              Browse
            </Button>
          </div>
          <label className="flex items-center gap-2 text-sm">
            <Switch checked={perRepo} onCheckedChange={setSubfolder} disabled={adapter} />
            A subfolder per repository{adapter ? " (always, for an adapter)" : ""}
          </label>
          {target ? (
            <div className="text-xs text-muted-foreground">
              Files land in <span className="font-mono">{target}</span>
              {ngramChoice && !sameRepo(ngramChoice.repo, repo) && perRepo
                ? ` (the n-gram volume in ${baseName(joinPath(dest, repoName(ngramChoice.repo)))})`
                : ""}
              ; the folder is added to your model folders.
            </div>
          ) : null}
        </div>

        {drafterMissing ? (
          <Alert variant="warning">
            <TriangleAlert />
            <AlertDescription>
              {drafterListing.isError
                ? `The drafter's files could not be listed (${errorMessage(drafterListing.error)}): untick the drafter to download without it.`
                : drafterListing.isLoading
                  ? "Listing the drafter's files…"
                  : "The drafter repository lists no files to download: untick the drafter to download without it."}
            </AlertDescription>
          </Alert>
        ) : null}

        {upToDate ? (
          <div className="text-xs text-muted-foreground">These files are installed already: nothing is left to download.</div>
        ) : needed !== null && needed < total ? (
          <div className="text-xs text-muted-foreground">
            {formatBytes(needed)} of {formatBytes(total)} is still to fetch (the rest is installed or partly downloaded).
          </div>
        ) : null}

        {unverified > 0 ? (
          <div className={cn("text-xs", unverifiedWarn ? "text-warning" : "text-muted-foreground")}>
            {formatBytes(unverified)} already present will be checked and fetched again if it differs
            {unverifiedWarn ? `; if all of it differs there is not room for that on the ${formatBytes(room)} free` : ""}.
          </div>
        ) : null}

        {tooBig ? (
          <Alert variant="destructive">
            <TriangleAlert />
            <AlertDescription>
              {formatBytes(needed ?? total)} {needed !== null ? "still to download does" : "does"} not fit in the {formatBytes(room)} free on that drive.
            </AlertDescription>
          </Alert>
        ) : null}

        <DialogFooter className="items-center sm:justify-between">
          <div className="text-sm">
            <span className="font-semibold tabular-nums">{formatBytes(needed ?? total)}</span>
            <span className="text-muted-foreground">
              {room !== null ? ` of ${formatBytes(room)} free` : " to download"}
            </span>
          </div>
          <div className="flex gap-2">
            <Button variant="ghost" onClick={() => changeOpen(false)}>
              Cancel
            </Button>
            <Button
              disabled={submitting || dest.length === 0 || total === 0 || tooBig || listing.isLoading || drafterMissing || upToDate}
              onClick={() => void submit()}
            >
              {submitting ? <LoaderCircle className="animate-spin" /> : <HardDriveDownload />}
              Download
            </Button>
          </div>
        </DialogFooter>

        <PathPicker
          open={picker}
          onOpenChange={setPicker}
          initialPath={dest}
          title="Download to"
          confirmLabel="Download here"
          onSelect={setDest}
        />
      </DialogContent>
    </Dialog>
  );
}
