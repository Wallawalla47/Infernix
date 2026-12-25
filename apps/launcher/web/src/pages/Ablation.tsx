import { useState } from "react";
import { Link, useSearchParams } from "react-router";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { PageHeader } from "@/components/common";
import { useRestartModel } from "@/components/useModelActions";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { api } from "@/lib/api";
import type { Library, ModelArtifact, ModelConfig } from "@/lib/api-types";
import { dynamicLoraPair, getFlagString, hasFlag } from "@/lib/args";
import { liveInstance } from "@/lib/configs";
import { useLive } from "@/lib/events";
import { parseRepo } from "@/lib/utils";
import { choicesFor, detectorFor, dynamicLoraArgs } from "@/lib/dynamic-lora";
import { useLibrary, useServeOptions, useTakesValue } from "@/lib/hooks";
import { adapterFolderName, allConfigs } from "@/lib/library";
import { DownloadDialog } from "./discover/DownloadDialog";
import { DownloadsPanel } from "./discover/DownloadsPanel";

const selectStyle = "w-full rounded-md border bg-background px-3 py-2 text-sm";
// What the server refuses beside --dynamic-lora.
const CONFLICTS = [
  { flag: "--ablate", name: "the ablation sidecar" },
  { flag: "--dynamic-ablation", name: "dynamic ablation" },
  { flag: "--lossless", name: "the lossless route" },
];
const linkStyle = "font-medium text-primary underline-offset-4 hover:underline";

function Setup({ model, config, library }: { model: ModelArtifact; config: ModelConfig; library: Library }) {
  const qc = useQueryClient();
  const takes = useTakesValue();
  const current = dynamicLoraPair(config.args, takes);
  const choices = choicesFor(model.family, model.key);
  const download = detectorFor(model.key);
  const adapters = library.adapters.filter(a => a.compatible_models.includes(model.key));
  const gates = library.sidecars.filter(g => g.gated && g.compatible_models.includes(model.key));
  const fitted = gates.filter(g => g.fitted_models.includes(model.key));
  const customTemplate = hasFlag(config.args, "--chat-template", takes);
  const conflicts = CONFLICTS.filter(({ flag }) => hasFlag(config.args, flag, takes));
  const restart = useRestartModel();
  const running = useLive(live => liveInstance(live.instance)?.model_key === config.id);
  const [custom, setCustom] = useState("");
  const [dialog, setDialog] = useState("");
  const [pending, setPending] = useState("");
  // What was chosen on this page; until then each follows the configuration, which another tab may change.
  const [path, setPath] = useState<string>();
  const [detector, setDetector] = useState<string>();
  const [chosenAlways, setAlways] = useState<string>();
  const always = chosenAlways ?? getFlagString(config.args, "--lora", takes);
  const gate = detector ?? (current.gate || (!customTemplate && fitted.length === 1 ? fitted[0].path : ""));
  const installed = (repo: string) => library.adapters.find(a =>
    a.name.toLowerCase() === adapterFolderName(repo).toLowerCase());
  const adapter = pending ? installed(pending)?.path ?? "" : path ?? current.adapter;
  const choose = (next: string) => { setPending(""); setPath(next); };
  const refresh = () => qc.invalidateQueries({ queryKey: ["library"] });
  const scan = useMutation({ mutationFn: api.rescan, onSuccess: refresh, onError: e => toast.error(e.message) });
  const save = useMutation({
    mutationFn: (clear: boolean) => {
      const choice = clear ? null : { adapter, gate, always: chosenAlways };
      return api.saveModelConfig(config.id, { args: dynamicLoraArgs(config.args, choice, conflicts.map(({ flag }) => flag), takes) });
    },
    onSuccess: async (_, clear) => {
      await refresh();
      // What is saved now is the configuration's: follow it again.
      setPending("");
      setPath(undefined);
      setAlways(undefined);
      setDetector(clear ? "" : undefined);
      if (running) {
        toast.success("Saved. This configuration is running with its earlier settings.", {
          action: { label: "Restart it", onClick: () => restart.restart(config.id) },
        });
      } else toast.success("Saved. Load this configuration from Models to use it.");
    },
    onError: e => toast.error(e.message),
  });
  const known = gates.find(g => g.path === gate);
  return <>
    <Card className="gap-4 p-5">
      <h2 className="font-semibold">2 · Choose the LoRA to switch on when needed</h2>
      <p className="text-sm text-muted-foreground">Only the conversations the gate selects run with it. A higher LoRA rank can change the model more.</p>
      {model.family === "mistral5-nano" && <p className="text-sm text-muted-foreground">These adapters were extracted for specific NemoChonk EXL3 conversions. Verify behavior on your conversion.</p>}
      {choices.length ? choices.map(({ repo, size, rank }, i) => {
        const local = installed(repo);
        return <div key={repo} className="flex flex-wrap items-center justify-between gap-2 border-b pb-3">
          <div className="min-w-0">
            <a className={linkStyle + " break-all"} href={"https://huggingface.co/" + repo} target="_blank" rel="noreferrer">{repo}</a>
            <p className="text-sm text-muted-foreground">{i === 0 && <strong className="text-foreground">Recommended · </strong>}LoRA rank {rank} · {size}</p>
          </div>
          <Button variant={i === 0 ? "default" : "outline"} onClick={() => local ? choose(local.path) : setDialog(repo)}>
            {local ? local.path === adapter ? "Selected" : "Use installed" : "Download"}
          </Button>
        </div>;
      }) : <p>No verified recommendation for this model yet. Choose a PEFT adapter for this model.</p>}
      <div className="flex gap-2">
        <Input aria-label="Hugging Face repository" placeholder="Hugging Face URL or owner/repository" value={custom} onChange={e => setCustom(e.target.value)} />
        <Button variant="outline" disabled={!parseRepo(custom)} onClick={() => setDialog(parseRepo(custom) ?? "")}>Review files</Button>
      </div>
      {pending && !adapter && <p className="text-sm">Waiting for {pending}. It is selected here once it is downloaded and found.</p>}
      <select aria-label="Installed LoRA" className={selectStyle} value={adapter} onChange={e => choose(e.target.value)}>
        <option value="">Choose a downloaded LoRA, or paste a folder below</option>
        {adapters.map(a => <option key={a.key} value={a.path}>{a.name}</option>)}
        {adapter && !adapters.some(a => a.path === adapter) && <option value={adapter}>Custom folder · verify base model</option>}
      </select>
      <Input aria-label="LoRA folder" placeholder="Local PEFT adapter folder" value={adapter} onChange={e => choose(e.target.value)} />
    </Card>
    <DownloadsPanel />
    <Card className="gap-3 p-5">
      <h2 className="font-semibold">3 · Keep another LoRA always on (optional)</h2>
      <p className="text-sm text-muted-foreground">For example a coding-agent adapter. Every request runs with it, and a conversation the gate selects runs with both. Gates are fitted without such an adapter, so check that this one still selects what you expect.</p>
      <select aria-label="Always-on LoRA" className={selectStyle} value={always} onChange={e => setAlways(e.target.value)}>
        <option value="">None</option>
        {adapters.filter(a => a.path === always || a.path !== adapter).map(a => <option key={a.key} value={a.path}>{a.name}</option>)}
        {always && !adapters.some(a => a.path === always) && <option value={always}>Custom folder · verify base model</option>}
      </select>
      {always !== "" && always === adapter && <p className="text-sm">This is the LoRA of step 2 too: a selected conversation would apply it twice.</p>}
    </Card>
    <Card className="gap-3 p-5">
      <h2 className="font-semibold">4 · Choose the gate that decides when</h2>
      <p className="text-sm text-muted-foreground">
        {download && <><a className={linkStyle} href={download.url} target="_blank" rel="noreferrer">{download.shared ? "Download a shared gate" : "Download the matching gate"}</a>. {download.shared && "Fitted on another conversion. Check its decisions before use. "}</>}
        Save the .safetensors file in a model folder and rescan, or paste its path below. An ablation sidecar that holds a gate works too: only its gate is used.
      </p>
      <div className="flex gap-2">
        <select aria-label="Installed gate" className={selectStyle + " min-w-0"} value={gate} onChange={e => setDetector(e.target.value)}>
          <option value="">Choose a gate</option>
          {gates.map(g => <option key={g.key} value={g.path}>{g.name} · {fitted.includes(g) ? "fitted on this artifact" : "fitted on another conversion"}</option>)}
          {gate && !known && <option value={gate}>Custom file</option>}
        </select>
        <Button variant="outline" disabled={scan.isPending} onClick={() => scan.mutate()}>Rescan</Button>
      </div>
      <Input aria-label="Gate path" placeholder="Local gate .safetensors file" value={gate} onChange={e => setDetector(e.target.value)} />
      {gate && (!known || !fitted.includes(known) || customTemplate) &&
        <p className="text-sm">This gate may not have been fitted on this exact artifact and chat template: its decisions can then differ from the published ones.</p>}
      {conflicts.length > 0 && <p className="text-sm">Dynamic LoRA cannot run together with {conflicts.map(({ name }) => name).join(" or ")}. Saving turns {conflicts.length > 1 ? "them" : "it"} off in this configuration.</p>}
      <div className="flex flex-wrap items-center gap-3">
        <Button disabled={save.isPending || !adapter.trim() || !gate.trim()} onClick={() => save.mutate(false)}>
          {conflicts.length ? `Turn ${conflicts.length > 1 ? "those" : "it"} off and save` : "Save dynamic LoRA"}
        </Button>
        {(current.adapter || current.gate) && <Button variant="outline" disabled={save.isPending} onClick={() => save.mutate(true)}>Remove dynamic LoRA</Button>}
        <Link className={linkStyle} to="/models">Load from Models →</Link>
      </div>
    </Card>
    {restart.dialog}
    {dialog && <DownloadDialog open repo={dialog} library={library} entry={null}
      onOpenChange={open => { if (!open) setDialog(""); }} onQueued={() => setPending(dialog)} />}
  </>;
}

export function AblationPage() {
  const [params] = useSearchParams();
  const library = useLibrary();
  const options = useServeOptions();
  const [id, setId] = useState(params.get("model"));
  const items = allConfigs(library.data).filter(({ model }) =>
    !model.missing_files.length && !model.option_support.unsupported.includes("--dynamic-lora"));
  const selected = items.find(x => x.config.id === id) ?? items[0];
  return <div className="mx-auto max-w-4xl space-y-5">
    <PageHeader title="Dynamic LoRA" description="Requests normally run without this LoRA. A gate, a small file, reads each user message; when it expects a refusal, the prompt is processed again with the LoRA, which then stays on for that conversation." />
    {library.error || options.error ? <p>{(library.error ?? options.error)?.message}</p>
      : !library.data || !options.data ? <p>Loading configurations…</p>
      : selected ? <>
        <Card className="gap-3 p-5">
          <h2 className="font-semibold">1 · Choose a model configuration</h2>
          <select aria-label="Model configuration" className={selectStyle} value={selected.config.id} onChange={e => setId(e.target.value)}>
            {items.map(({ model, config }) => <option key={config.id} value={config.id}>{model.file_name} · {config.name} ({config.alias})</option>)}
          </select>
        </Card>
        <Setup key={selected.config.id} {...selected} library={library.data} />
      </> : <p>No compatible model installed. <Link to="/models" className={linkStyle}>View models</Link></p>}
  </div>;
}
