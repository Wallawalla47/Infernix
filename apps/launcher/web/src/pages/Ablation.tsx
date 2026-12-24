import { useState } from "react";
import { Link, useSearchParams } from "react-router";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { PageHeader } from "@/components/common";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { api } from "@/lib/api";
import type { Library, ModelArtifact, ModelConfig } from "@/lib/api-types";
import { dynamicLoraPair, getFlagString, hasFlag, setFlag } from "@/lib/args";
import { parseRepo } from "@/lib/utils";
import { choicesFor, detectorFor } from "@/lib/dynamic-lora";
import { useLibrary, useServeOptions, useTakesValue } from "@/lib/hooks";
import { adapterFolderName, allConfigs } from "@/lib/library";
import { DownloadDialog } from "./discover/DownloadDialog";
import { DownloadsPanel } from "./discover/DownloadsPanel";

const selectStyle = "w-full rounded-md border bg-background px-3 py-2 text-sm";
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
  const conflicts = ["--ablate", "--dynamic-ablation", "--lossless"]
    .filter(flag => hasFlag(config.args, flag, takes));
  const [custom, setCustom] = useState("");
  const [dialog, setDialog] = useState("");
  const [pending, setPending] = useState("");
  const [path, setPath] = useState(current.adapter);
  const [detector, setDetector] = useState<string>();
  const [always, setAlways] = useState(getFlagString(config.args, "--lora", takes));
  const gate = detector ?? (current.gate || (!customTemplate && fitted.length === 1 ? fitted[0].path : ""));
  const installed = (repo: string) => library.adapters.find(a =>
    a.name.toLowerCase() === adapterFolderName(repo).toLowerCase());
  const adapter = pending ? installed(pending)?.path ?? "" : path;
  const choose = (next: string) => { setPending(""); setPath(next); };
  const refresh = () => qc.invalidateQueries({ queryKey: ["library"] });
  const scan = useMutation({ mutationFn: api.rescan, onSuccess: refresh, onError: e => toast.error(e.message) });
  const save = useMutation({
    mutationFn: (clear: boolean) => {
      let args = config.args;
      if (!clear) for (const flag of conflicts) args = setFlag(args, flag, null, takes);
      args = setFlag(args, "--dynamic-lora", clear ? null : adapter.trim(), takes);
      args = setFlag(args, "--ablation-gate", clear ? null : gate.trim(), takes);
      if (!clear) args = setFlag(args, "--lora", always || null, takes);
      return api.saveModelConfig(config.id, { args });
    },
    onSuccess: async (_, clear) => {
      await refresh();
      if (clear) { choose(""); setDetector(""); }
      toast.success("Saved. Load this configuration from Models to apply the change.");
    },
    onError: e => toast.error(e.message),
  });
  const known = gates.find(g => g.path === gate);
  return <>
    <Card className="gap-4 p-5">
      <h2 className="font-semibold">2 · Choose an ablation LoRA</h2>
      {model.family === "mistral5-nano" && <p className="text-sm text-muted-foreground">These adapters were extracted for specific NemoChonk EXL3 conversions. Verify behavior on your conversion.</p>}
      {choices.length ? choices.map(({ repo, size, rank }, i) => {
        const local = installed(repo);
        return <div key={repo} className="flex flex-wrap items-center justify-between gap-2 border-b pb-3">
          <div className="min-w-0">
            <a className={linkStyle + " break-all"} href={"https://huggingface.co/" + repo} target="_blank" rel="noreferrer">{repo}</a>
            <p className="text-sm text-muted-foreground">{i === 0 && <strong className="text-foreground">Recommended · </strong>}Rank {rank} · {size}</p>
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
      {pending && !adapter && <p className="text-sm">Waiting for {pending}. After the download, rescan if needed.</p>}
      <select aria-label="Installed LoRA" className={selectStyle} value={adapter} onChange={e => choose(e.target.value)}>
        <option value="">Choose an installed LoRA or paste a folder below</option>
        {adapters.map(a => <option key={a.key} value={a.path}>{a.name}</option>)}
        {adapter && !adapters.some(a => a.path === adapter) && <option value={adapter}>Custom folder · verify base model</option>}
      </select>
      <Input aria-label="LoRA folder" placeholder="Local PEFT adapter folder" value={adapter} onChange={e => choose(e.target.value)} />
    </Card>
    <DownloadsPanel />
    <Card className="gap-3 p-5">
      <h2 className="font-semibold">3 · Keep another LoRA always on (optional)</h2>
      <p className="text-sm text-muted-foreground">For example a coding-agent adapter. Every request runs with it, and a selected conversation runs with both. Check the gate's decisions with it: a gate is fitted without one.</p>
      <select aria-label="Always-on LoRA" className={selectStyle} value={always} onChange={e => setAlways(e.target.value)}>
        <option value="">None</option>
        {adapters.filter(a => a.path === always || a.path !== adapter).map(a => <option key={a.key} value={a.path}>{a.name}</option>)}
        {always && !adapters.some(a => a.path === always) && <option value={always}>Custom folder · verify base model</option>}
      </select>
      {always !== "" && always === adapter && <p className="text-sm">This is the conditional LoRA too: a selected conversation would apply it twice.</p>}
    </Card>
    <Card className="gap-3 p-5">
      <h2 className="font-semibold">4 · Pair with a request gate</h2>
      <p className="text-sm text-muted-foreground">
        {download && <><a className={linkStyle} href={download.url} target="_blank" rel="noreferrer">{download.shared ? "Download a shared gate" : "Download the matching gate"}</a>. {download.shared && "Fitted on another conversion. Check its decisions before use. "}</>}
        Save the .safetensors file in a model folder and rescan, or paste its path below. A gated cut file works too. Only its detector is used.
      </p>
      <div className="flex gap-2">
        <select aria-label="Installed gate" className={selectStyle + " min-w-0"} value={gate} onChange={e => setDetector(e.target.value)}>
          <option value="">Choose a gate</option>
          {gates.map(g => <option key={g.key} value={g.path}>{g.name} · {fitted.includes(g) ? "exact artifact" : "check conversion"}</option>)}
          {gate && !known && <option value={gate}>Custom file</option>}
        </select>
        <Button variant="outline" disabled={scan.isPending} onClick={() => scan.mutate()}>Rescan</Button>
      </div>
      <Input aria-label="Gate path" placeholder="Local gate .safetensors file" value={gate} onChange={e => setDetector(e.target.value)} />
      {gate && (!known || !fitted.includes(known) || customTemplate) &&
        <p className="text-sm">Check that this gate was fitted for this exact artifact and chat template. Another conversion can give different decisions.</p>}
      {conflicts.length > 0 && <p className="text-sm">Saving replaces these incompatible settings with dynamic LoRA: {conflicts.join(", ")}</p>}
      <div className="flex flex-wrap items-center gap-3">
        <Button disabled={save.isPending || !adapter.trim() || !gate.trim()} onClick={() => save.mutate(false)}>
          {conflicts.length ? "Replace settings and save" : "Save dynamic LoRA"}
        </Button>
        {(current.adapter || current.gate) && <Button variant="outline" disabled={save.isPending} onClick={() => save.mutate(true)}>Remove pair</Button>}
        <Link className={linkStyle} to="/models">Load from Models →</Link>
      </div>
    </Card>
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
    <PageHeader title="Dynamic LoRA" description="Requests run without this LoRA. When the gate detects a likely refusal, replay the prompt with your LoRA and keep it active for that conversation." />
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
