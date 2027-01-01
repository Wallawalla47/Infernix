# Infernix Launcher

`infernix-launcher` is the front end for running Infernix: a web interface to download, configure,
run and chat with models, and one OpenAI- and Anthropic-compatible endpoint that coding tools point
at. When a request names a model that is not loaded, the launcher lets the running requests finish,
stops the current `infernix-serve`, starts the requested model with its saved configuration and
forwards the request to it, as LM Studio does.

The launcher runs no inference itself. It supervises one `infernix-serve` process at a time on a
private loopback port and relays requests and streamed answers to it. If the launcher crashes or
is forcibly closed, Windows and Linux end its child server too, freeing the GPU. A server you
[started separately](#attach-to-a-running-server) can survive a launcher crash.

## Start

Windows: run `infernix-launcher.exe` from the folder that holds `infernix-serve.exe` (the release zip
and `build-windows\apps\Release` both do). Linux: `build/apps/infernix-launcher`.

```bat
infernix-launcher.exe
```

The console prints the addresses and the browser opens the web UI:

| Address | Use |
|---|---|
| `http://127.0.0.1:1234` | the web UI |
| `http://127.0.0.1:1234/v1` | OpenAI SDKs and tools (Chat Completions and Responses) |
| `http://127.0.0.1:1234` | Anthropic SDKs and Claude Code (they append `/v1/messages`) |

| Option | Meaning |
|---|---|
| `--host H`, `--port N` | listen address for this run (default: the saved settings, `127.0.0.1:1234`) |
| `--take-over N` | [Take control of a running server](#attach-to-a-running-server) on local port N instead of autoloading a model. Quitting the launcher stops it. |
| `--data-dir DIR` | the folder of the launcher's settings file and logs (default below) |
| `--serve FILE` | the `infernix-serve` to run (default: the one beside the launcher) |
| `--no-browser` | do not open the web UI |
| `--ui-dir DIR` | serve the web UI from a folder (web UI development) |

Ctrl+C stops the loaded model in order, so it saves its prefix cache and expert-cache state, pauses
running downloads and exits. Closing the console window, signing out and shutting Windows down do the
same, and on Linux so does closing the terminal (SIGHUP), unless the launcher was started to outlive it
(`nohup`). Windows ends the launcher and the model about 5 seconds after a console window is closed: a
save not finished by then leaves the previous prefix-cache file in place (the launcher saves its own
settings and usage first). At a sign-out or shutdown the launcher is asked before the server, stops it,
and while a prefix cache is saved tells Windows why to wait; Windows may still end a program that shows
no window after about 5 seconds, or offer to shut down anyway. A connection that is still open two
seconds after the model has stopped (a client that does not read its answer) is closed, so it holds up
neither the exit nor an update. Only the launcher's own events and server
errors appear in its console; the web UI shows the server's full log. A console that holds its
output (a QuickEdit selection) or a slow log folder never holds up the server: the launcher keeps
reading its output and writes the console and `serve-logs/` from threads of their own. On Windows
the server shares the launcher's console, which carries the orderly stop; started without one (by a
program or a shortcut that gives it none), the launcher makes a hidden console of its own.

## What it remembers

Everything persists between runs in one file beside the launcher, `infernix-launcher.json`, so the
launcher is portable and its settings travel with its folder:

| In `infernix-launcher.json` | |
|---|---|
| `settings` | launcher settings, model folders, model routes, API keys (their SHA-256, never the keys) and the Hugging Face token |
| `models` | each configuration's model id, listing, launch parameters, environment and idle unload, keyed by the artifact's id (so moving or renaming the files keeps them; when an update or a new conversion gives the model at a path a new id, they move to it, with the default and last model and the routes; where two configured models would move to one new id, neither does and the event log says so, until one of the two files is removed; a named configuration is `<artifact id>@<8 hex>`) |
| `artifacts` | where each model was last found, and its family: how a new id is told, also after scans that did not find the model; forgotten when its files are deleted through the launcher or another model takes their place |
| `last_model` | the last configuration loaded |
| `downloads` | download jobs, resumed after a restart, with the revision and file hashes they fetched |

Beside it are the logs ([Event log](#event-log); **Settings → Logging** can move them to another
folder), `infernix-launcher-usage.json` ([Usage](#usage)), `chats/` (one file per chat, with its
attachments), `launcher-prefix-cache/`, each model's saved prefix cache when **Keep each model's prefix
cache** is on (several GB per model; deleting a configuration or a model in the launcher deletes its file), and the
scratch folders `plans/` and `updates/`. A saved prefix cache holds the text of past prompts and replies, of every client
and API key, and deleting a chat does not remove it: delete the file, with its model unloaded, to discard it.

A file of these that another program holds for a moment (a backup or a virus scanner) is waited for
briefly. One that still cannot be read is never written over, and the event log says so: the launcher starts
with the settings file's previous version (`infernix-launcher.json.bak`, else the defaults), writes the settings
and the usage totals again once it can read the file, and adds the changes and requests of the time in
between. A chat that cannot be read reports an error until it can; a download whose progress record cannot be
read fails and can be resumed. While the settings cannot be read and the stand-in has no API key, the models answer
this computer only (`503` to others). What a start reads from the stand-in only, the listen address and port, applies
until the next start.

The settings belong to that copy of the launcher, wherever it is started from: unzipping a new
release into another folder starts afresh, so copy `infernix-launcher.json` across (or start the new
launcher with `--data-dir` pointing at the old folder). A launcher in a folder it cannot write to
(such as `C:\Program Files`) keeps its settings in `%LOCALAPPDATA%\Infernix\launcher` instead (Linux
`$XDG_CONFIG_HOME/infernix/launcher` or `~/.config/infernix/launcher`) and says so at startup. The
file holds the Hugging Face token in plain text, like the folder's other files; API keys are shown
once when created and only their hash is kept.

A default configuration whose parameters were never changed follows the launcher's defaults, which
pick up a drafter or n-gram volume added later; once changed, the saved parameters are used until
**Restore defaults**.

## Dashboard

Every page follows the launcher over an event stream. A tab hidden for five seconds closes its stream, since a browser
allows only six connections to one address over all its tabs, and on being shown opens it again and reads everything
afresh. A reply that is streaming keeps its connection, in a hidden tab too.

One page, top to bottom:

- **Status**: the loaded model, its state (idle, starting with the latest startup line, ready,
  stopping, failed with the reason), uptime, and a pending switch with the requests it waits for.
  **Configure** opens the configuration currently running, including a named one.
  When the Engine holds requests and has completed nothing for 30 seconds, a warning says for how
  long (`live.no_progress_s`; it recovers by itself after two minutes by failing the running requests,
  [serving](serving.md)), and **Stalls recovered** counts the times it did. **Restart** and **Switch now** cancel the
  running requests, so they ask first while there are some.
- **Inference gauges**: speedometer dials for decode tok/s, prefill tok/s,
  time to first token, prompt-cache hit rate, and, when the model reports them, the VRAM expert-cache
  hit rate and drafter acceptance. A dial reads the last ten requests; under it are the session's
  value and the best (or, for time to first token, the slowest) of the requests the server keeps.
  The decode dial counts all requests' output tokens over the time spent decoding. It is **live** while the
  server's last reporting interval (5 seconds) decoded anything, and then a line under it gives the same tokens over
  the whole interval, the time spent on prompts included.
- **System gauges**: CPU, RAM, GPU and VRAM use, each with a 10-minute history and, under the dial,
  the CPU and GPU temperatures, the GPU's power and the server process's memory. **All gauges** adds
  dials for the CPU and GPU temperature, GPU power and PCIe traffic to and from the GPU (the expert
  and n-gram traffic of Qwen3.8-Flash-Next shows here); the browser remembers the choice. Everything
  comes from the operating system and the NVIDIA driver; no other software is needed. CPU temperature
  on Windows is the CPU package sensor from HWiNFO or Core Temp when one of them runs (HWiNFO needs
  *Shared Memory Support* on; the free version turns it off after 12 hours, and the gauge says **HWiNFO not
  sharing** while HWiNFO runs without it), otherwise the hottest ACPI thermal zone Windows reports, a
  motherboard sensor rather than the package. A zone counts only once its reading has changed: many boards
  report one that holds a fixed firmware value (such as 27.85 °C) whatever the load, which is not shown. A
  PC that exposes neither shows no temperature. Linux reads the kernel's
  hwmon sensors (coretemp, k10temp). With more than one NVIDIA GPU the gauges show the inference GPU,
  taken to be the one of compute capability 12.0 (the only kind `infernix-serve` runs on) with the most VRAM
  (the first of equals in the driver's order): CUDA numbers the fastest device first, so on a PC with a smaller
  or older second card `infernix-serve`'s default `--device 0` is that one. The same GPU sizes the default launch
  parameters and the advice for a load that does not fit. A fit plan credits the loaded process's VRAM
  only on a matching device. It uses the settings at process start, so saving a new device selection
  affects this credit only after a restart. When several GPUs are present and the launcher cannot
  identify the running device, only the process's RAM counts as available. When NVML has given no GPU's figures for a minute (after
  a driver update, say), the launcher opens it again.

  A dial is one arc in the accent colour, a needle and the reading. The dials with a limit turn
  amber and say **High** at the first limit, red and **Critical** at the second: CPU temperature at
  85 and 95 °C, GPU temperature at 80 and 90 °C, and RAM when less than 4 GiB and 2 GiB are
  available (how full it is says little: models with offloaded experts fill it on purpose). A
  temperature past its limit is also named beside **All gauges** while its dial is not shown.
- **Memory**: what the loaded `infernix-serve` holds, as one bar for VRAM and one for RAM: its
  parts (model weights, the drafter, a LoRA adapter, experts with their count, model state, the KV cache, the prefix
  cache, workspace, CUDA graphs, staging, the n-gram table, the n-gram archive; the KV cache and the
  prefix cache side by side, since they trade pages with every request, so only their shared boundary
  moves), then
  **Infernix other** (its memory no
  part names: the CUDA context, the driver, heaps), **Other processes** and **Free**, beside which
  VRAM shows what the server keeps free for the display (its headroom). The KV cache and the prefix
  cache are drawn faint, with the share holding tokens or entries solid. **Reserved** (Inkling 2) is
  VRAM the server's plan keeps for what it allocates later, such as CUDA graphs not yet captured: it is
  still free on the card, so it is drawn faint, counts towards the server's figure and comes out of
  **Free**, which then sits near the headroom. While the server uses an SSD
  tier (an SSD prefix cache, experts read from the artifact on the SSD, or an n-gram table read from its
  volume with `--ngram-residency volume`), each part on the SSD is listed with its size; **N-gram table on
  the SSD** also gives the share of the table left there and how much of it the RAM row cache holds (the
  RAM bar's n-gram part is that cache, its filled rows solid). A part keeps its colour in every bar; hovering one gives its exact size and
  what it is. The parts come from `memory` in the server's `/metrics?format=json`
  ([serving](serving.md#json-representation)), as do the free VRAM and RAM the other programs' share
  follows from (the server's own readings, which its headroom and reserve are kept against); an older
  `infernix-serve` reports no parts, and the panel says so. Under WSL2 RAM is the Linux VM's.
- **Inference statistics**: the same figures as `infernix-serve`'s console panel, over the last ten
  requests and the whole session of the loaded model: requests, time to first token, prompt-cache hit
  rate, prefill and decode tok/s, mean decode batch, drafter acceptance, drafted and accepted tokens per
  drafted round (the model's own token each round adds is not counted, and requests that decode together
  draft fewer tokens a round each), n-gram acceptance, and the VRAM expert-cache hit rate (models with offloaded
  experts). They come from `session_stats` in the server's `/metrics?format=json`
  ([serving](serving.md#json-representation)); with an older `infernix-serve` the UI derives them
  from its last 128 requests. The drafter's cells read **no drafts** when none of the requests'
  rounds drafted. Once they are not zero, the session's preemptions, replayed tokens and
  recovered stalls are listed too, and **Now** names paused and replaying requests. The columns keep
  their widths while the figures and **Now** change.
- **Requests**: per-request TTFT and decode speed, and the coding tools' requests as the launcher
  routed them (by pin, route, name or as the loaded model), with the client and API key and, while
  a long prompt is processed, its progress (tokens processed of the prompt, from the cache and
  computed). **Recent requests** lists the server's settled requests (all it keeps, its last 128, the
  newest first, in a box that scrolls) with their prompt, the share
  the prefix cache supplied (**From cache**) and the tokens the model computed (**Computed**); for a request
  selected by a gate, **Computed** counts the first pass on the unchanged model and the second one together.
  With a gate, the **Gate** column says whether the dynamic LoRA or the ablation cut was **applied** to the request or
  **not applied**. Hover to see the score, threshold and triggering turn. The figures come from `requests` and `engine.ablation` in the server's
  `/metrics?format=json` ([serving](serving.md#json-representation)); an `infernix-serve` built
  before 2026-12-02 reports neither, and the cells read —.
- **Console**, at the bottom: the server's log, live, in a resizable box with level filters, search,
  follow and download (the last server's log stays after it stops). **Logs** shows it full height.

### Attach to a running server

With no model loaded, choose **Attach…** on the dashboard and enter the port of a ready
`infernix-serve` on 127.0.0.1. The launcher needs a different port of its own. Both modes keep the
same server process, loaded model and caches. The launcher reads `/health`, `/metrics?format=json`
and `/v1/models`, shows live statistics and lists the model first. Requests naming that model or
no model, routes to the loaded model and the pin go to it. You can follow a log file from its
last 256 KiB. The server keeps its original console. Idle unload is disabled because clients can
still use the server directly.

**Read-only** is the default. **Detach** and quitting the launcher leave the server running.
The launcher has no process CPU or RAM readings and never stops or restarts the server. It refuses
other loads, including `/models/load`, and answers requests for another model with
`409 model_attached`. If the server stops answering for the watchdog's lock-up timeout, the launcher
detaches and reports the incident.

**Take control** makes the launcher responsible for the running process. Turn it on in **Attach…**
or start the launcher with the server's port, for example `infernix-launcher --take-over 8080`.
The startup option replaces autoload for this run and fails if the server cannot be claimed.
The management API accepts `POST /launcher/api/attach` with `{"port":8080,"take_control":true}`.
Omit `take_control` for read-only access. If already attached read-only, detach first.

- The dashboard shows **Managed**, process CPU and RAM, and follows the server's `--log-file`
  automatically unless you specify a different file.
- **Unload**, switching models and an orderly launcher exit stop the server, including any
  requests sent directly to it. The normal stop timeout and watchdog apply. Keep the original
  console open. If the launcher itself crashes, the original process can keep running and
  another launcher can take control of it.
- **Restart** and watchdog recovery start a managed child with the original executable, arguments,
  working folder and port. The child inherits the launcher's environment. Keep any referenced
  config files in place. This creates no saved library configuration.
- Use a standalone server built with takeover support, running under the same user on Windows
  (same session) or Linux (with /proc and pidfd support). The launcher checks a local, exclusive
  handoff for the server's instance id. A port alone cannot authorize a stop. Older servers and
  servers managed by a different launcher only support read-only attachment. Both modes need
  direct access to metrics and models, so leave `--api-key` off on the server; one that asks for a key is refused with that
  reason.

## Model folders and detection

On **Models**, choose **Add folder** at the top or under **Model folders**. Choose **Remove**
beside a folder to take it off the search list, even if the folder is missing or unreachable.
This leaves the folder and its files on disk.

Under **Model folders**, **Scan depth** sets how many levels of subfolders to search in every
folder (0 to 6, default 2). Choose **Rescan** to check again. The launcher reads file headers only:

- **Models**: `.infernix` and `.ninfer` v3 artifacts with a text component, recognised by family
  (Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B, Qwen3.6-27B, Qwen3.6-35B-A3B, Qwen3.5-122B-A10B, Inkling 2 Mini,
  Mistral 5 Nano and Muse Glimmer 1.5 30B). The first part of
  a numbered set (`-00001-of-00003`) stands for the set; missing or incomplete parts are reported and
  such a model cannot load. Copies of one artifact (same id) appear once, with every location.
- **Drafters**: artifacts without a text component, matched to the models whose architecture and shape they were
  trained for: DFlash2 companions such as `Qwen3.8-Flash-Next-DFlash2-Infernix.infernix` and Inkling 2 Mini's
  (in its repository's `drafter` folder), and DSpine drafters
  (`Qwen3.8-27B-DSpine-b16-Infernix.infernix`, in the QAD-Exact 27B repository's `drafter` folder) for the
  Qwen3.8-27B, and DSpine2 drafters
  ([`Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix`](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix))
  for Qwen4-35B-A3B. A drafter file that is still being copied is reported as incomplete and not offered.
- **N-gram volumes**: `.ngram` files of Qwen3.8-Flash-Next and Qwen4-35B-A3B, matched to the models that can read them:
  a model's own table first, then FP8, NVFP4, IQ4_NL and BF16 (an FP8 table without a recorded scale
  serves only its own artifact). A model is started without `--ngram-volume` only when the file beside
  it (`<artifact>.ngram`) holds its own table, its format and volume ID, as `infernix-serve` requires of
  that file; another table there is named with `--ngram-volume` like any other volume.
- **Dynamic LoRA**: an adapter that only some conversations use, and the gate that decides which.
  Choose an adapter, and a [gate file](ablate-fitting.md#export-a-gate) or an ablation sidecar that holds a gate.
  The launcher lists standalone gates from model folders when the hidden width and depth match.
  When you select an adapter, the launcher fills an empty gate field if exactly one gated file names
  this artifact ID and there is no custom chat template. Check that the template and settings match
  the fit. If more than one matches, choose one manually. Gates fitted on this artifact appear first. Gate files appear only in the **Gate** picker.
  The automatic fit check waits for both selections. An ordinary LoRA may stay beside the pair: every request runs with it, and
  selected conversations with both. A loop adapter may stay too. Leave the ablation fields empty.
  See [supported projections](lora.md#dynamic-lora).
- **LoRA adapters** ([`--lora`](lora.md)): a folder holding a Hugging Face PEFT adapter's
  `adapter_config.json` and `adapter_model.safetensors`, named by the folder, with the base model,
  rank and modules its config names. It is matched to the models of that base (an adapter of
  `Qwen/Qwen3.8-27B`, or of a repackaging such as `unsloth/Qwen3.8-27B-bnb-4bit`, to the Qwen3.8-27B
  artifacts; one of `Qwen/Qwen4-35B-A3B` to the Qwen4-35B-A3B artifacts, their experts resident or offloaded; and so
  for Qwen3.8-Flash-Next, Qwen3.6-27B, Qwen3.6-35B-A3B, Qwen3.5-122B-A10B, Inkling 2 Mini and Muse Glimmer 1.5 30B).
  For Mistral 5 Nano, the picker recognizes `mistralai/NemoChonk-Nano-95B-A7B-Preview`
  and repackagings with a hyphenated suffix, plus the two suggested NemoChonk GSQ-RCO EXL3 bases. The server validates the actual modules at load.
- **Ablation sidecars** ([`--ablate`](ablate.md)): a `.safetensors` file in the `ablate-direction-v3`
  format, named by its file (a `tools/ablate` run's `sidecar.safetensors` by its folder), with the layers
  it cuts. It is matched to the models whose hidden size and layer count it fits, the artifact it was
  fitted on (its `artifact_id`) first. A base direction that cuts no layer, another program's
  `.safetensors` file (an adapter's weights, a checkpoint) and the trial sidecars inside a `tools/ablate`
  run folder are not listed; the run's exports are. A sidecar in the old format (a folder's `sidecar.json`,
  `ablate-direction-v2`, which `infernix-serve` no longer reads) is listed in the card's **Old format** box
  with **Convert** (and **Convert all**): it writes the folder's `<folder name>.safetensors` (a `tools/ablate`
  run's `sidecar.safetensors`) with the old direction's and gate's values unchanged and the other fields in
  its config, reads it back and checks it, renames the `sidecar.json` to `sidecar.v2.json` (the old files
  stay), and points every configuration whose `--ablate` named the old file at the new one. It refuses, saying
  why, a sidecar it cannot convert as it stands and never overwrites a file of the new name; a configuration
  still naming a `sidecar.json` is warned about at load. A sidecar with a gate is marked "gated" in the
  **Ablation sidecar** field, where
  **Dynamic ablation** (`--dynamic-ablation on|off`, shown for Mistral 5 Nano, Inkling 2, Qwen3.8-27B, Qwen4-35B-A3B, Qwen3.8-Flash-Next and Muse Glimmer 1.5 when the
  server's `--help` lists it; other models leave it out) lets the gate decide per request whether the cut
  applies; it needs a gated sidecar, and the plan warns when it is on without `--ablate` or with a
  library sidecar that has no gate.

Folders are rescanned when they change in the launcher, after a download and every minute. A folder
whose listing fails part way (a network share that goes away, say) is marked as scanned only in
part, with the reason; the files found before it stay listed.

**Models** shows each folder's size, the free space on its drive (read by the last scan, so a
sleeping network drive never holds up the web UI or the API), and each model's, drafter's,
volume's, adapter's and sidecar's size on disk. **Delete files** removes a model's artifact (every
part), a drafter, an n-gram volume, a LoRA adapter or an ablation sidecar from the disk after you type
its file (an adapter's: folder) name. A model's deletion takes the files at the location shown (every
part, its `.conversion.json` and `.expert-state`) and its configurations; an adapter's takes its two
files, then the folder when nothing else is left in it, and a sidecar's its one file (a run's
`sidecar.safetensors` its folder too, when nothing else is left in it); files a running server uses
cannot be deleted.

## Configure a model

For a local [Mistral 5 Nano artifact](cli.md#mistral-5-nano-text-generation),
the launcher starts with one lane, 262,144 tokens of context, prompt reuse
and INT8 KV. With bundled MTP it requests automatic drafting. The model
can also use **FP8 blocked** for its unrotated reference KV format.
**Mistral 5 weights** chooses how many of the dense matrices run in 8
bits: all large ones (Dense 8-bit, the default), attention and
feed-forward (Mixed), or none (Exact, which lossless needs). On Qwen4-35B-A3B
artifacts with BF16 dense layers, **Dense layers** offers Exact and
[Dense8](qwen4-35b-a3b.md#dense8-at-load---weights-dense8). Automatic follows
the artifact default, Dense8 for [Unbound NVFP4](qwen4-35b-a3b.md#unbound-v20)
and Exact for Unbound FP8 and the stock BF16-dense artifacts. Automatic uses
Exact for lossless runs. Automatic drafting
runs on one to four lanes. Artifacts with Pixtral expose experimental image
input under **Vision**. Automatic vision offload keeps the tower in RAM.

Each model's page edits its launch parameters, the `infernix-serve` options after the artifact
path. The form and the **Launch parameters** text are two views of the same list: a control changes
its option in the text, an edit to the text moves the controls, and options without a control are
kept (`--option=value` is saved as two arguments, the only form `infernix-serve` reads). The form shows only what the model takes. Which options each model kind (Qwen3.5 dense, Qwen3.5-MoE with
resident or offloaded experts, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Inkling 2, Mistral 5 Nano, Muse Glimmer 1.5) takes is the Engine's one option table
(`include/infernix/option_table.h`), which the launcher reads from the `infernix-serve` it runs (`--option-table`),
with the model kinds and the `model_type` each is known by;
what the artifact holds (vision, a proposal head, a drafter, its expert formats), which `--spec` values and whether
`--max-context auto` apply are the launcher's own (`src/launcher/option_support.cpp`). Together they build the default
arguments and filter every launch, preview and **Will it fit?** plan: a saved value for an option the model does not
take is left out of the command line, and the preview names it. A model type the launcher does not know is not
restricted: `infernix-serve` says what it refuses. An `infernix-serve` that gives no option table (one older than the
launcher) is reported as the server's error, and the launcher loads no model with it. Inkling 2's defaults are
`--max-context auto` and `--spec auto --draft-tokens auto` (DSpark when the artifact bundles it). The form offers **Sliding-window KV format**
(`--kv-window-dtype`) beside **KV cache format** for Inkling 2 only. The **DFlash2 drafter** and **N-gram volume**
pickers (Qwen3.8-Flash-Next) list the compatible
files found and write `--draft-model` and `--ngram-volume`. On the Qwen3.8-27B the drafter picker is the **DSpine
drafter**, an opt-in for long agent and coding sessions (never a default): naming one writes `--spec dspine` and
drops `--lm-head-draft`, which DSpine refuses, and clearing it returns to `--spec auto`; the
**Speculative decoding** select offers DSpine there too. On Qwen4-35B-A3B it is the **DSpine2 drafter**, which
the launcher never chooses either (it is for long agent contexts at one request; the bundled DFlash2 is faster on
short prompts): naming one writes
`--spec dspine` and drops `--lm-head-draft` (the full head drafted faster), and clearing it returns to `--spec auto`. The **LoRA adapter** picker lists the adapters found, those of the model's base first (another base's is marked, and
picking it warns), or takes a folder or file elsewhere, and writes `--lora`. That picker, the **Ablation sidecar**
field and every option that names a file or folder (the chat template, log and cache files, the SSD cache folder)
have **Browse**, a browser of the folders and files of the computer running the launcher (a file the server writes
may be given a new name there); a path pasted into a box loses the double quotes around it that Explorer's **Copy as
path** adds. The full command line is previewed with
warnings (an option this `infernix-serve` does not have, a missing file, a Flash-Next model without
a volume). Every option of the installed `infernix-serve --help` is listed in the reference drawer,
**All options** (read once per build of `infernix-serve`; a `--help` that fails is run again when
next needed).

The form has a control for every option `infernix-serve` accepts, apart from the ones the launcher
sets itself (below), in sections that open and close: **Serving**, **Context and memory**,
**Speculative decoding**, **N-gram table** (Qwen3.8-Flash-Next), **Prefix cache** (the Host tier,
the SSD tier, next-turn prefill), **Offloaded experts** (models that have them), **Thinking and
tools**, **Requests and clients**, **Sampling overrides**, **Vision**, **Numerical routes and
speed**, **Ablation sidecar**, **Logging and diagnostics** and **Environment variables**. A section's badge counts the
options the configuration sets in it, so a closed section still shows that it holds settings; its
less common options are under **More options**, which stays open while one of them is set. The
browser remembers which sections are open. A control appears only for a model it applies to and
only when the installed `infernix-serve` lists its option.
[`tests/test_launcher_option_coverage.py`](../tests/test_launcher_option_coverage.py) fails when an
option of the server has no control. A number outside its option's limits, typed or saved, is said to be under its box.
The limits, the values of the lists and the defaults given as numbers are repeated in
[`tests/fixtures/launcher_option_limits.json`](../tests/fixtures/launcher_option_limits.json): that test compares the
form with it, and `tests/test_option_matrix.cpp` what the server accepts, refuses and defaults to.

**Unsaved edits.** The page asks before a link, the browser's Back button or closing the tab would lose them. A change
saved elsewhere (another tab, a phone) shows at once when the page holds no edits of its own; with some, it keeps them,
and a save sends only what was changed here.

**Help text.** Each control's **?** (hover, keyboard focus or a tap) says what the option does and what it changes, with the
server's default (what `infernix-serve` does without the option); where the model's default
configuration sets the option, **This model's default configuration:** gives that value (`int8`, `auto`,
`on` for a switch). Then, under **When to use:**, it says how and when to use it: when to turn it on or
change it, the trade-off, the recommended setting, or that it is for debugging or qualification runs and
should stay unset. The fields the page draws itself (**Context length**, **Concurrent requests**,
**Speculative decoding**, the drafter, n-gram volume, adapter and sidecar pickers) show the same parts
under their label. `tests/test_launcher_option_coverage.py` fails a control whose tooltip states no
default. The texts are
`help` and `usage` in `apps/launcher/web/src/pages/configure/options.ts`, taken from
`infernix-serve --help` and these documents; the reference drawer, **All options**, shows the server's
own text.

**⋮** beside **All options** and **Duplicate** holds the rest: a new configuration, import and
export of a launch script, copying the command line, **Restore defaults** and deleting a named
configuration.

The **model id** is the name tools see in `/v1/models` and send back; it defaults to the artifact's
file name without its part numbering, and any other name can be set (two configurations cannot
share one). A configuration can be hidden from the list.

**Configurations.** An artifact has its default configuration and any number of named ones (**New
configuration** starts from the defaults the launcher computes for the artifact, whatever its default configuration was
changed to, or from a configuration you choose; **Duplicate** copies the one on screen), each with its own model id (by default the
artifact's id with the name appended, `Qwen3.8-27B-long-context`), launch parameters, environment
and idle unload, so one artifact can be served as several models (a long-context one and a
two-request one, say). Loading another configuration of the loaded artifact restarts the server
with its parameters. A named configuration can be renamed or deleted; the default one can only be
restored to the defaults. **Restore defaults** returns the launch parameters, environment, idle unload and listing
(a hidden configuration is listed again) to the defaults, and the default configuration's model id; a named one keeps
its name and model id.

**Environment.** Variables set for the configuration's `infernix-serve` only (`CUDA_VISIBLE_DEVICES`,
`INFERNIX_*` switches), on top of the launcher's own environment. A value may add to the launcher's own one by naming its
variable between percent signs, on Linux too: `PATH` set to `%PATH%;C:\tools`. It is read when the server starts; no other name
is looked up.

**Import and export.** **Import script** reads a `.bat`, `.cmd` or `.sh` that starts `infernix-serve`
(pasted, dropped or chosen): its `set`/`export` variables become the environment and the options after the
artifact become the launch parameters (the ones the launcher sets itself are dropped, and options
this `infernix-serve` lacks are named), and its `--model-id` the model id. Where the script adds to the computer's own value
of a variable (`set PATH=%PATH%;C:\tools`, `$LD_LIBRARY_PATH`), the configuration does too, as above; any other variable it
takes from the computer is kept with the value it has now. One set nowhere is empty,
as when the script runs, and is named in a warning (`${NAME:-word}` gives its word), while a single pasted cmd command
keeps such a `%NAME%` as typed. Relative paths start at the
folder the script changes to (`cd`, `pushd`); where that is the script's own folder, which the launcher does not know,
the paths to complete are named. The script's own arguments (`%*`, `"$@"`) are dropped, as are the options of a
`--config` file, each with a warning. A bare `--tolerant-tool-calls` (NInfer's
form, and Infernix's before it took `on|off`) becomes `--tolerant-tool-calls on`, in an imported script and in a
configuration saved by an earlier launcher alike. When the artifact is in a
model folder (by path, else by file name), the import replaces one of that model's configurations
or becomes a new named one; otherwise the launcher says which artifact it needs. **Download as .bat**
and **Download as .sh** (in the **⋮** menu) write the configuration as a `.bat` (Windows; UTF-8, with
every argument quoted for cmd) or `.sh` that runs `infernix-serve` directly, with its model id and, where **Keep each
model's prefix cache** is on, the file the launcher keeps for it.

**Will it fit?** asks the installed `infernix-serve` to size the configuration without loading it
(`infernix-serve --plan`): the VRAM it would take (weights, DFlash2's draft screen, the adapters (a LoRA adapter's
factors, an ablation sidecar's direction), KV cache and the context it holds, workspace (on Qwen3.5 with a cut lane's copy of
the residual), the CUDA graph reserve, expert cache, headroom), the RAM (experts, pinned prefix cache, n-gram
table, what stays free), and the largest `--max-context` that fits. Qwen4-35B-A3B with resident experts under
`--kv-capacity auto` shows the KV capacity as a range: the start backs what its CUDA graphs leave of their reserve
once they are captured, so the pool it reports lies between the two. A configuration that does not
fit gets the same suggestions as a failed load ([Watchdog](#watchdog)). A model can stay loaded
and keep answering while you check another: the VRAM and RAM it holds, by its own metrics, count as free, since it is
unloaded before the other loads (`--plan-freed-vram-mib`, `--plan-freed-ram-mib`), and the answer says so. What other
programs hold still counts as used. A loaded model's memory counts as used only while it is still loading, where its
server does not report its memory or is on another GPU (its VRAM), or where the installed `infernix-serve` is older than
these options; the answer says that too.
Turning on **Vision** checks at once: the vision tower takes VRAM a 27B's default context was sized
without, so the default context no longer fits beside it (on a 32 GB GPU the official NVFP4 27B
fits 177,856 tokens with `--vision` against 222,272 without). Setting or changing the **LoRA adapter** checks at
once too: its factors take VRAM beside the weights (304 MiB for a rank-32 adapter on every projection of a 27B). So
does setting or changing the **Ablation sidecar**: the plan reads it against the model, so a malformed sidecar or one
fitted to another geometry is refused here rather than at launch, and its direction (a few KiB) and, on Qwen3.5, the
cut lanes' copies of the residual are counted.

**Speculative decoding.** **Off** writes `--spec off` when the server lists `off` among its `--spec`
values (such a server speculates when `--spec` is absent, and the field then shows **Auto**);
with an older server, which decodes plainly without the flag and refuses `off`, Off removes it.
A choice also changes the options that go with the drafter, which the server refuses beside another one. Off removes
the draft length, the drafter artifact, the draft trees, the forced proposal head and automatic n-gram copies (on the
Qwen3.5 and Qwen3.6 models, which copy only beside a drafter, every n-gram option). A named drafter keeps the options
it takes: one that reads no artifact removes `--draft-model`, and one that needs an artifact names the newest in the
library that fits (it cannot be chosen when there is none). Auto takes the default configuration's companion again.
**Draft tokens** takes a number only beside a named drafter, which needs a number or `auto`; Auto chooses the length
itself. Naming a DFlash2 companion while another drafter or Off is chosen returns to Auto, which reads it.
A change of **Draft tokens** or **N-gram copy drafts** takes what depends on it too: without copies their other settings
go (N-gram trees need the option itself, under Auto too), a fixed length removes a minimum probability set beside
`auto` and a tree table too small for it, and on Muse Glimmer 1.5 a fixed length removes copies and trees while setting
copies sets the length to `auto`. A choice of drafter also removes a tree table where Auto will draft without trees,
and on Inkling 2 the tree paths once no tree option is left.

**Idle unload.** Minutes without requests after which this configuration's server is stopped (the
next request loads it again); **Settings → Idle unload** is the default for configurations that do
not set their own, and 0 keeps it loaded. The dashboard shows when the loaded model will unload.

Defaults per family ([recommended settings per model](cli.md#recommended-settings-per-model)):

| Family | Default launch parameters |
|---|---|
| all | `--max-concurrency 2 --kv-dtype int8 --preserve-thinking --tolerant-tool-calls on --pending-timeout-ms 900000`, and `--spec auto --draft-tokens auto` when a drafter is available (the server then drafts from the head measured fastest for the artifact: `--lm-head-draft` or `--no-lm-head-draft` names one) |
| Qwen3.8-Flash-Next | `--max-context 262144`, the best DFlash2 drafter found (`--draft-model`) and n-gram volume (`--ngram-volume`, unless `<artifact>.ngram` exists) |
| Qwen3.8-27B | `--ngram-draft-tokens auto --max-context auto` (the context the GPU's memory holds beside the artifact, below) |
| Qwen3.6-27B, Qwen3.6-35B-A3B | the 27B's context as for Qwen3.8-27B |
| Qwen4-35B-A3B | the n-gram volume found (`--ngram-volume`, unless `<artifact>.ngram` exists); on the NVFP4 artifacts, whose routed experts stay in VRAM, `--max-context auto` as for Qwen3.8-27B; on the FP8 artifact, whose experts are offloaded, `--max-context 262144` (a default: **Context length** takes any number up to the model's 1,048,576) |
| Qwen3.5-122B-A10B | `--max-context 262144` |
| Mistral 5 Nano | instead of the first row: `--max-context 262144 --max-concurrency 1 --kv-capacity auto --kv-dtype int8 --pending-timeout-ms 900000`, and `--spec auto --draft-tokens auto` (without the bundled MTP drafter `--spec off`) |
| Muse Glimmer 1.5 30B | `--max-context auto` |
| Inkling 2 Mini | `--max-context auto`; for an artifact without the DSpark drafter, the DFlash2 companion found (`--draft-model`: `--spec auto` then drafts with it; beside DSpark it is left for you to choose, DSpark being faster in the agentic replay) |

The launcher does not set `--vram-past-budget`, which the [recommended settings](cli.md#recommended-settings-per-model)
use for Qwen3.8-Flash-Next on Windows: turn on **Use VRAM past the Windows budget** when nothing else needs the GPU.
No family sets `--host-context-mib`: `infernix-serve`'s default (`auto`) gives the Host prefix cache all the RAM
the model and its experts leave beyond `--ram-free-mib` ([serving guide](serving.md)). Only the Qwen3.5 and Qwen3.6
models take `0` there; on the others the server refuses it, and the command preview says so.

A 27B keeps all of its KV cache on the GPU, so its context is what the GPU holds beside the
weights: the launcher sets `--max-context auto`, and the server sizes the context at startup to the
largest its KV cache holds beside the weights and the automatic headroom (256 MiB when NVML reports no
display on the GPU, else 1 GiB). Raise it with `--vram-headroom-mib 0` when nothing else uses the
GPU. Before the model loads, the launcher reports the model's native context for such a configuration
(1,048,576 tokens for Qwen4-35B-A3B); once it is loaded, the one the server resolved. **Context length**'s
**Auto** sets it for any model whose experts stay in VRAM; the plan reports what it resolves to. On Qwen4-35B-A3B's
NVFP4 artifacts an expert offload option (`--expert-ram-mib N`, `--expert-csf`, `--expert-stripe`,
`--expert-tail-skip N`) keeps the routed experts offloaded, which share the VRAM with the KV cache, and the server
refuses auto there: the launcher leaves `--max-context auto` out of such a launch (the server's default context,
8,192 tokens, applies) and the preview says so, so give **Context length** a number.
The launcher takes a Qwen4-35B-A3B artifact's experts to stay in VRAM when the artifact's size and 1 GiB fit
the card; on a borderline card the server's plan decides, and starts with them offloaded, at a context of its
own in place of auto, where they do not fit.

A model whose native context is already the most `infernix-serve` serves (1,048,576 tokens: Qwen4-35B-A3B) has no
**YaRN factor** field, and a saved `--rope-yarn-factor` is left out of its launches. Qwen4-35B-A3B's artifacts bundle
their DFlash2 drafter, which `--spec auto` uses, so their drafter picker offers only the optional DSpine2 drafter; a Qwen4-35B-A3B
artifact without a bundled DFlash2 (a bare conversion) takes a DFlash2 drafter artifact there too.

The launcher sets `--host`, `--port`, `--model-id` (the model id), `--any-model-name`,
`--log-stats-panel off` and `--log-colours off` itself; they are removed from saved parameters.

## Download models

**Discover** lists the published Infernix conversions and NInfer's official artifacts. **Download**
lists the repository's files with their sizes (the model's parts are selected) and suggests what the
model also needs, unless a compatible one is already in a model folder: Qwen3.8-Flash-Next's DFlash2
drafter and an n-gram volume (the recommended table preselected). Qwen4-35B-A3B's DSpine2 drafter is offered there too, unticked: it is used only
once you choose it on the model's **Configure** page. A model repository's `drafter` folder (the
QAD-Exact 27B's DSpine drafter) is listed as a drafter and left unselected. Choose the destination folder with
the folder browser; by default each repository gets its own subfolder. Any other repository can be
entered by its `owner/name`. **In library** marks what a model folder already holds, recognised by the artifact's id
whatever the file is called. **Runs on this PC** compares the graphics card and the RAM with what the model needs to start with room
for 32,768 tokens, two requests at a time and an INT8 KV cache; a model that needs more says what. Slower settings may start on less.

**Discover → LoRA adapters** asks Hugging Face for the PEFT LoRA adapters of a base model
(one for each family above) whose repository holds `adapter_config.json` and
`adapter_model.safetensors` at its root, the files [`--lora`](lora.md) reads (GGUF exports and merged
models are left out): [Harness Hub](https://huggingface.co/harness-hub)'s adapters for agent
harnesses first (the rank-32 specialists for Pi, OpenCode and Hermes, and the rank-96 super-adapter
for all three), then the 60 most downloaded, with a search by name. Gated
ones need a token. **Download** reads the adapter's config first and shows its base model, rank and
modules (an adapter above rank 128, which `infernix-serve` refuses, is flagged) and selects its two
files; an adapter always gets a folder of its own, named `owner--name` after the repository, since
every adapter's files have the same names (two owners' adapters of one name stay apart). Once it is scanned, pick it on the model’s Configure page; **Will
it fit?** then asks the server whether it applies it and what it takes.

Downloads run one repository at a time, each file in 64 MiB pieces over several connections
(**Settings → Downloads**), into `<file>.part`. Pausing, a dropped connection or a launcher restart
resumes where it stopped (a piece counts as done once it is on the disk). A finished file is checked
against Hugging Face's hash (an LFS file's SHA-256, else its git blob id) and renamed into place;
the destination becomes a model folder and is scanned. A job that resumes checks the files it had
already finished again (with **verify** on): one that changed meanwhile is left as it is and the job
fails (an update fetches it again). A Hugging Face token (settings, `HF_TOKEN`, or the `huggingface-cli login` token file) is sent for gated repositories.
A file's `.part` and its record belong to one job: a download of a file that another unfinished job (queued,
running, paused or failed) already holds is refused, and cancelling a job never removes another job's partial files.
**Cancel** deletes what a job has partly downloaded and keeps its finished files; a failed job offers it beside
**Resume**.

## Dynamic LoRA

The page of this name sets up an adapter that only some conversations use.

1. Choose an installed model and configuration. Only complete artifacts that take `--dynamic-lora` appear.
2. Download a suggested adapter, paste a Hugging Face model URL or choose a local PEFT directory.
   Check the base model and [supported targets](lora.md#dynamic-lora) before loading.
3. Optionally choose an installed adapter that every request keeps, such as a coding-agent adapter ([both together](lora.md#an-always-on-adapter-beside-it)).
4. Save the [matching gate](../README.md#dynamic-ablation) to a model folder and **Rescan**, or paste
   the local path. When exactly one gate was fitted on the artifact it is filled in for the default template. An
   ablation sidecar that holds a gate works too: only its gate is used.
5. Save. The page names the settings that cannot run beside it (an ablation sidecar, dynamic ablation, the lossless
   route) and turns them off. Load the configuration from **Models**, or restart it when it is the one running.
   **Remove dynamic LoRA** clears the adapter and its gate, and keeps the always-on adapter and the downloaded files.

This page does not start an engine or fit sidecars. [Gate fitting and export](ablate-fitting.md#export-a-gate)
are standalone command-line tasks.

## Connect coding tools

Point a tool at the launcher instead of at `infernix-serve`. **Connect** shows the exact addresses and
the model list as tools see it, with snippets for Claude Code, Codex, Zed, Qwen Code, Hermes and the
OpenAI and Anthropic SDKs, for bash and PowerShell. The Claude Code and Codex snippets state the model's context; for a
model that sizes its context as it loads (`--max-context auto`) they do so once it is loaded. **Endpoints**, at the top
of every page, copies either base URL.

- `GET /v1/models` (also `/models`) lists the configurations not hidden, by model id, in the fields
  other servers use so each tool finds the ones it reads:
  - the OpenAI list fields; the Anthropic ones (`type`, `display_name`, `created_at`, `has_more`,
    `first_id`, `last_id`), paged by `limit` (default 20, at most 1,000), `after_id` and `before_id`
    when the request carries `anthropic-version`; the list's entries again as a top-level `models`,
    which Codex CLI's model-catalog refresh reads;
  - `name` and `description` (family, quantization, context, vision, whether it is loaded);
  - its context (`--max-context`; with `auto`, the loaded server's, else the model's own) as
    `context_length`, `context_window`, `max_model_len`,
    `max_context_length`, `max_input_tokens` and `meta.n_ctx`, and the default output limit as
    `max_tokens`; for the loaded model these, and its `image` input, are what it runs with, not settings saved since;
  - whether it is loaded, as `state` (`loaded`, `loading`, `not-loaded`; LM Studio's) and
    `status.value` (`loaded`, `loading`, `unloaded`; llama.cpp's and llama-swap's);
  - `architecture` with its `input_modalities` (`image` when started with `--vision`) and
    `output_modalities`, `capabilities`, and `supported_parameters` (the request fields
    `infernix-serve` honours, in OpenRouter's names); the model class is `meta.architecture`.

  `GET /v1/models/{id}` returns one entry, or `model_not_found` (Anthropic: `not_found_error`).
  The launcher does not answer `/api/tags`, `/api/v1/models` or `/version`, nor `/props` unless
  [llama.cpp endpoints](#llamacpp-endpoints) are on: tools such as Hermes tell Ollama, LM Studio,
  llama.cpp and vLLM apart by them.
- **Claude Code's model picker**: with `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1`, Claude Code
  asks `/v1/models` at startup and lists only ids that contain `claude` or `anthropic`. To Claude Code
  (its `claude-cli/` user agent) the launcher lists each model as `<model id>:claude-code`, which
  requests may also name; a suffix rather than a `claude-` prefix keeps
  `CLAUDE_CODE_MAX_CONTEXT_TOKENS` (Claude Code otherwise assumes 200K) in effect. **Connect**'s
  snippet sets both, and Codex's sets `model_context_window` (Codex otherwise assumes 272K).
- Generation routes are forwarded unchanged, streaming included: `POST /v1/chat/completions`,
  `/v1/responses`, `/v1/responses/input_tokens`, `/v1/responses/compact`, `/v1/messages`,
  `/v1/messages/count_tokens`, `/v1/decide`, `/v1/systemone` and `/v1/score`; `GET`/`DELETE /v1/responses/{id}`,
  `GET /v1/responses/{id}/input_items` and `POST /v1/responses/{id}/cancel` go to the loaded model.
  `infernix-serve` refuses compaction (`compaction_not_supported`) and cancellation (it has no
  background Responses), and clients get those answers. Legacy completions (`/v1/completions`), which
  `infernix-serve` does not have, are not found, and load no model. The doubled `/v1/v1/...` prefix is accepted
  as by `infernix-serve`.
- **Which model serves a request** (**Settings → Model switching**), in this order:
  1. **Pin the loaded model** (off): every request goes to the loaded (or loading) model, whatever
     it names, so a tool that names another model cannot unload it. With nothing loaded, the rules
     below apply.
  2. **Model routes**: patterns over the requested name, case-insensitive with `*` wildcards, each
     to a configuration or to the loaded model (else the default model); the first match wins. For
     example `claude-*` → `Qwen3.8-Flash-Next`, so Claude Code's own model names need no setting
     in the tool. A route to a configuration that no longer exists is skipped: the first matching
     route that has a target applies, so a later route (or the rules below) still serves the name.
  3. The name itself: a configuration's model id or id (case-insensitive), else an artifact's name,
     file name or default model id (its default configuration).
  4. An unknown name goes to the loaded model, else the default model (like `infernix-serve
     --any-model-name`), or is refused with `model_not_found` when the setting is **Reject**. A request that names no
     model goes to the loaded (or default) one either way.

  The dashboard and the event log show which rule chose the model. A request that names no model
  (the Chat page's **Loaded model** sends none) follows the same rules and reaches the server with
  the chosen configuration's model id, since `infernix-serve` requires one.
- **Switching**: requests queue in arrival order. While requests for another model wait, the loaded
  model takes no new requests; once its running requests finish (or after the drain timeout, which
  cancels them) it stops and the next model starts. They fail with HTTP 503 (Anthropic: 529
  `overloaded_error`) if the model does not load within the load timeout (`Retry-After: 10`: the load
  goes on). A load that cannot start (no `infernix-serve`, missing parts) or runs past the load timeout is an error in
  the event log and a notification. **Load** in the UI queues the same way, or switches at once when asked to. A switch that only
  requests asked for is dropped when the last of them has gone (each disconnected or timed out) before the
  switch began: the loaded model is neither drained nor stopped for a client that left. A **Load** from the UI
  stays queued without any request waiting. A load that is refused before the loaded model was stopped (the
  model's files are incomplete, say) leaves the loaded model serving; nothing restarts it. Each switch
  that ends in a ready model logs its split as one event, for example `switched from A to B in 24.1 s
  (waited 2.3 s, 2.1 s of it draining; stopping A 1.4 s; starting B until ready 20.4 s)`, timed from
  the first request for B (or **Load**); its fields `total_s`, `wait_s`, `drain_s`, `stop_s`,
  `start_s` and `forced` carry the same seconds. The new server's own console log splits its start
  further (CUDA initialization, weights, CUDA graphs).
- **After a failed load** the model is held for 2 minutes: its requests are refused at once with the
  load's error and `Retry-After` in whole seconds (over 60, so Claude Code reports the error instead
  of retrying), rather than each retry starting another load that fails the same way (coding tools
  retry 5xx answers: Claude Code up to 10 times). **Load** in the UI, a watchdog restart, a
  changed configuration or changed Settings end the hold at once.
- **While a model loads** (a large model takes a minute or more), a streaming request that has to
  wait is answered at once with HTTP 200 and an event stream that carries a keep-alive every 5
  seconds (an SSE comment `: loading <model id>`; for Anthropic clients a `ping` event), so clients
  and proxies with idle timeouts do not give up; once the model is ready the server's stream follows
  in the same response. A load that fails, or an error answer from the server, then arrives as one
  error event in the client's protocol (OpenAI `{"error": ...}`, Anthropic `event: error`) instead of
  an HTTP error status, with the server's own error type and code (a prompt that is too long stays an
  `invalid_request_error`, which Claude Code does not retry), as does a whole-body success answer the stream cannot carry
  (`upstream_not_a_stream`). A non-streaming request receives no bytes until its model is ready, and
  so does a request to a route that never streams (`count_tokens`, `input_tokens`, `compact`, `decide`,
  `systemone`, `score`), whatever its `stream` says: it gets the server's own JSON answer and status.
- **Pooled connections** stay open 6 minutes after a response (advertised as `Keep-Alive:
  timeout=360`, closed 10 s after that), as `infernix-serve`'s `--keep-alive-timeout-sec` default
  ([serving](serving.md)): longer than Bun's 5-minute `fetch` idle timeout, so opencode, whose
  client ignores the header, and clients that follow it both close a connection before the
  launcher does, rather than writing a request onto one it is closing. Each forwarded request takes
  its own connection to the server.
- **Streams relay whole events.** Only complete server-sent-event records (up to a blank line) are passed on. A
  server that ends its stream inside a record gives the client that record's predecessors, then one error event of
  its own (`upstream_unavailable`), never the cut record with the error glued to it. A client that disconnects
  from a running stream is recorded as `499 client disconnected` (failed in the request log), as one that leaves
  before the first byte already was, and its request is cancelled in the server. A stream is recorded as done only
  when its protocol's last event went by (`data: [DONE]`, `message_stop`, `response.completed` or
  `response.incomplete`): one that carries an error event (`response.failed` included) or ends without that last
  event is recorded as failed, its bytes relayed as the server sent them.
- Every forwarded request carries `X-Infernix-Proxy-Id: launcher-<n>` (replacing any the client
  sent), which ties the server's per-request figures to the launcher's record even when clients'
  labels repeat, and `X-Infernix-Request-Label: launcher-<n>` unless the client sent its own label;
  the answer carries `X-Infernix-Request-Id: <n>`.
- A request body is sent with `Content-Type: application/json`. One sent as a web form (what `curl -d` sends without that
  header) is read up to 8 KiB; a longer one is answered `415 unsupported_content_type`, as by `infernix-serve`. The
  launcher takes bodies of up to 512 MiB (`413 request_too_large` beyond). The management API takes 1 MiB
  (chats, with their attachments, 512 MiB) and needs a `Content-Length` (`411 length_required`). From another computer
  a request without the key it needs is refused before its body is read.
- Stored Responses (`previous_response_id`, `GET /v1/responses/{id}`) live in the running server and
  end with it: after a switch, earlier response ids are unknown.

### API keys and remote access

**Settings → API keys** creates named keys (`inx-` and 32 letters and digits, shown once; the
launcher keeps their SHA-256), each **API** (the `/v1` routes) or **Admin** (also the web UI and its
management API from other computers), with when it was last used. With no key, `/v1` is open; with
any key, `/v1` needs one, as `Authorization: Bearer` or `x-api-key`, except the health check
(`/health` and `/v1/health`, the state and the loaded model's alias), which stays open as
infernix-serve's `/health` does. The event log and the usage page name the key each request came
with. Listening on another address than loopback without a key logs a warning.

The web UI and its management API (`/launcher/api`) answer this computer without a key: a request from a
loopback address or from the address it was sent to (a LAN **Listen address** opened on the computer itself).
A request that carries `Forwarded`, `X-Forwarded-For`, `X-Real-IP` or `Via` counts as another computer's whatever
its address, since a proxy or tunnel on this computer forwards anybody's. A forwarder that adds none of these
headers (a plain TCP port forward, nginx without a `proxy_set_header` line for one) cannot be told from this
computer: everybody who reaches it manages the launcher without a key. From
another computer they need **Manage from other computers** on since the launcher started (turning it on takes a restart;
turning it off closes them at once), and then follow the keys as `/v1`
does: with no key they are open to every computer that reaches the launcher (listening beyond
loopback with remote management on and no key is that choice); once any key exists they need an
Admin key, which the UI asks for once and keeps as a sign-in cookie (HttpOnly, SameSite=Strict, 30
days; signing out or restarting the launcher ends it). Revoking the last key turns **Manage from other
computers** off, so that nobody opens the launcher to the network by revoking a lost phone's key. The
UI's own chat uses the endpoint without a key.

**An Admin key can do everything you can do with the launcher at this computer, including choosing the program it
runs and where files are written.** Treat it like your Windows password.

With no key, **CORS** decides what web pages may do with `/v1` (and the llama.cpp endpoints). On (the default), pages
of other sites that you visit can use the models, read the replies and, by naming another model, switch the loaded
one; a key keeps them out. Off, a request that the browser says comes from another page (`Sec-Fetch-Site`
`cross-site` or `same-site`, or an `Origin` other than the launcher's) is refused with 403, which also covers browser
extensions and desktop apps that send an `Origin`; they then need a key. It does not stop a page that renames itself
to this computer's address (DNS rebinding); a key does.

Other web pages cannot use the management API, whatever the CORS setting. It refuses requests that the
browser says come from another page (`Sec-Fetch-Site`, which images and links carry too), requests whose
`Origin` is not the launcher's own page and, unless they carry an Admin key, requests whose `Host` is a
domain name rather than an IP address or `localhost` (against DNS rebinding). Pages of other programs
on this computer (another `localhost` port) count as other pages. No other page can show the launcher in
a frame. Open the UI as `http://127.0.0.1:1234` or `http://localhost:1234` (from another computer: by its
IP address).

The launcher does not answer LM Studio's or Ollama's own APIs (`/api/v1/models`, `/api/tags`), nor
llama.cpp's unless asked ([llama.cpp endpoints](#llamacpp-endpoints)), so tools that probe them
treat it as a generic OpenAI-compatible server.

#### Using a phone or tablet on your LAN

1. On the launcher computer, create an **Admin** key under **Settings → API keys** and keep it
   for sign-in. Creating the first key also means coding tools must start sending a key.
2. Under **Settings → Launcher server**, set **Listen address** to the computer's LAN IP or
   `0.0.0.0` (all IPv4 interfaces). When the computer does not have the saved address (the router gave it
   another one, the network is not up yet, a typing error), the launcher listens on `127.0.0.1`, says so in
   its log and on the page, and tries the address again every minute. Turn on **Manage from other computers** and restart the launcher.
   Command-line `--host` and `--port` override saved values. Leave management off for API-only access.
3. From a device on the same network, open the computer's LAN IP and port in a browser,
   for example `http://192.168.1.20:1234`, and sign in with the Admin key. Use the actual IP even
   when listening on `0.0.0.0`. The connection uses unencrypted HTTP. Keep it on a trusted network.

The menu at the top left opens the same pages as the desktop sidebar. The plug icon opens
**Endpoints**. Tap a gauge's question mark to read its explanation. Wide tables scroll sideways
inside their panels. Folder pickers refer to the computer running the launcher.

### llama.cpp endpoints

**Settings → Launcher server → llama.cpp endpoints** (off) answers the router API of
`llama-server`, for tools with a llama.cpp provider: Zed's lists every launcher model with its
context, vision and tool support and follows loads as they happen (**Connect** has its settings).
With it on, tools that tell servers apart by these paths (Hermes probes `/props`) treat the
launcher as llama.cpp; with it off the paths are not answered. It applies at once, and the routes
need an API key like `/v1` when any exists.

| Route | Answer |
|---|---|
| `GET /props`, `/v1/props` | `?model=<id>`: that configuration as `llama-server` describes its loaded model, without loading it: `default_generation_settings.n_ctx` (its `--max-context`), `default_generation_settings.speculative` (its `--spec`; without one, whether the server speculates by default with a drafter the artifact bundles or `--draft-model` names), `total_slots` (`--max-concurrency`), `modalities.vision` (`--vision`), `chat_template_caps` (tool calls; `supports_preserve_reasoning` with `--preserve-thinking`), `model_path`, `model_alias`, `is_sleeping`. Without `model`, the loaded configuration, else the default model, else `llama-server`'s router answer (`n_ctx` 0). An unknown id is HTTP 400 `model '<id>' not found` |
| `POST /models/load` `{"model": id}` | queues the load like a request (the loaded model's running requests finish first) and answers `{"success": true}` at once; 404 `model is not found`, 400 `model is already running` |
| `POST /models/unload` `{"model": id}` | stops that model when it is the loaded one; 400 `model is not found` or `model is not running` |
| `GET /models/sse` | an event stream of `data: {"model", "event", "data"}` lines: `model_status` with `status` `loading`, `loaded` or `unloaded` (a failed load: `unloaded` with a non-zero `exit_code`), and `models_reload` for the model `*` when the list or a model id changes; a `: ping` comment every 15 s while idle |

`GET /v1/models` (and `/models`) already carries `status.value`, `architecture.input_modalities`
and `meta.n_ctx`, which llama.cpp clients read. Generation goes through the `/v1` routes;
`llama-server`'s own `/completion`, `/infill`, `/tokenize` and `/slots` have no counterpart in
`infernix-serve`.

## Chat

**Chat** talks to a model through the launcher's own `/v1/chat/completions`, so it loads and
switches models like any client. The chats are listed in a sidebar (a sheet on narrow screens):
new, rename, delete; each is kept in `chats/` with its model, options and messages and reopens
where it was. A chat's model is a configuration, or **Loaded model** (whatever is loaded). Every stored chat
carries a revision the launcher sets: a rename changes only the title, so turns another tab or browser saved
meanwhile stay, and a save made from an older copy of a chat is refused (HTTP 409) instead of replacing the newer
one; the page then offers to load the stored chat or to keep its copy. A chat that cannot be deleted from the disk
is reported as an error and stays in the list. A save that is rejected (a title that is not text, say) leaves the
stored chat as it was.

- Replies stream as Markdown (tables, task lists, maths, highlighted code with a copy button). Maths is between
  $$ signs, in LaTeX brackets, or between single dollars by Pandoc's rule (no space just inside them, no digit right
  after the closing one), so prices and shell variables stay text. A
  model's thinking (`reasoning_content`) shows as a collapsible block. **Stop** ends the request;
  a reply can be regenerated, a message edited and sent again, and either deleted (**Undo** puts it back). A reply ends with the server's `[DONE]`: a
  connection that closes before it keeps what arrived, marked as cut short; a reply that failed (or was cut short)
  stays visible but is not sent back to the model as history, while one you stopped is. Where the configuration has
  `--preserve-thinking` (the default), a reply goes back with its thinking, so the model finds its own text again and the
  server does not have to read the last reply anew at every turn; a long chat then fills the context sooner.
- Images (PNG, JPEG, WebP, GIF, up to 20 MB each) are attached, pasted or dropped onto the chat and
  sent as `image_url` parts. A configuration takes images only when its parameters include
  `--vision` (and the artifact has a vision tower); otherwise the chat says so before sending.
- PDFs (up to 32 MB each) and text files (UTF-8 without NUL bytes, up to 4 MB each: notes, data, logs, source code)
  are attached the same way, with or without vision. A PDF goes as a `file` part, which the server
  [reads](serving.md#documents-pdfs-and-citations) (without vision, its text only, so a scanned one is refused); a text
  file goes as text under its name, in a fenced block. A message keeps its attachments when it is edited or its reply
  regenerated, and they are stored with the chat, which holds at most 256 MB.
- **Options**: system prompt, temperature, maximum tokens and **Thinking**: **Default** (the start) sends nothing, so the
  configuration's setting decides; **On** and **Off** send `chat_template_kwargs.enable_thinking`. Mistral 5 Nano cannot
  turn reasoning off, so **Off** sends it `reasoning_effort` `low` instead.
- A new chat that holds typed text, attachments or a changed setting stays when another chat is opened, at the top
  of the list, and **New chat** returns to it.
- A reply is signed with the model id of the configuration that answered; where none has it (an attached server, a
  configuration deleted since), with the model id the server answered as.
- Under the prompt box, the last reply's figures, live while it streams: time to first token (as
  the page saw it, a model load included), prefill tok/s, decode tok/s and the prefix-cache hit
  rate (cached tokens of the prompt), from the server's `timings`, then its usage, then its prompt
  progress. While a long prompt is processed, the same row shows how far it has got. Each reply
  keeps its figures in a tooltip.

A reply keeps streaming when you switch to another chat or page and is saved when it ends; a page
closed mid-reply keeps the chat without that reply.

## Usage

**Usage** totals the requests the launcher served, per day, model and client (the API key's name,
`launcher chat` for the Chat page, else the client's address): requests, failures, prompt tokens and those from the prefix cache,
computed prefill tokens, output tokens, and prefill and decode time, with a chart and a table over
the last 7, 30 or 90 days or this month. The decode rate counts the output tokens decode produced:
each generation's first token comes from its prefill (a response that continued after a server-side
tool has one generation per round). For days saved before 2026-12-04, which kept no such count, it
is estimated as the output tokens less one per request. The figures are the server's own for each request, matched to the
launcher's record by its request label, and are kept in `infernix-launcher-usage.json` (written at
most every 30 seconds and when the launcher stops). Requests a server ended before they reached its
records (a crash) are not counted. Of an [attached server](#attach-to-a-running-server) only the requests that
came through the launcher count, not those it served before or answers directly.

## Updates

**Settings → Updates**.

**Models**: for every model downloaded through the launcher, the launcher compares each installed file
with the repository on Hugging Face (two minutes after starting, then every 6 hours, or **Check now**; a check
that reaches nothing keeps what was found and is tried again after ten minutes, as is the check for Infernix) and
lists the changed files with their size. A file's installed copy is its newest finished download, over all the
downloads of that repository into the folder, so an update of some files does not stop the others being checked;
files are compared by LFS SHA-256, git blob id (a configuration file edited to the same length is seen) and size;
a file whose identity cannot be compared (a git file that became an LFS file) is offered; a file that is no longer
in its folder (its model was deleted, from the launcher or by hand) is not. "Installed later" is the
order the downloads finished in, not their clocks. An installed file the repository no longer lists (moved or renamed
there) is shown under `missing_upstream` for you to reconcile by hand; nothing is deleted or fetched under another
name. **Update** downloads exactly the listed files at the commit the check saw (not at `main` as it is by then), into
the same folder (a model loaded from that folder must be unloaded first), and replaces the installed files only
once all of them are downloaded and checked: a file that fails, a pause or a cancel leaves the installed model
as it was, and a failed rename while installing puts the files already replaced back. While it waits, the files
show as `staged`. An update of a LoRA adapter goes into the adapter's own folder. A model the launcher did not
download is not checked.

**Infernix** (Windows): the launcher compares its own build with the latest release on GitHub
(`Wallawalla47/Infernix`) and shows the release notes. **Download** fetches the release zip and
checks its SHA-256; **Install and restart** stops the loaded model in order, exits, copies the
release over the launcher's folder (adding and replacing files; `infernix-launcher.json`, logs,
chats and anything else of yours stay; when a file there cannot be replaced, the previous version is put back, and the
launcher that starts again says so) and starts the new launcher with the same options (a relative `--data-dir`,
`--serve` or `--ui-dir` still names the place it named from the folder you started the launcher in). An installed
update removes the zip and the unpacked copy it used, and the launcher removes what older updates left in `updates/`
when it starts. A
launcher in a folder it cannot write to cannot update itself. On Linux, update from the source.

## Watchdog

While a model serves, the launcher watches its `infernix-serve` (**Settings → Watchdog**):

| It notices | When | Then |
|---|---|---|
| a crash | the server exits without being asked (the exit status is named: access violation, out of memory, killed by the system...; on Linux a SIGKILL names both memory-pressure killers, the kernel's (`journalctl -k`) and systemd-oomd (`journalctl -u systemd-oomd`), which leaves no kernel log line) | restarts the model |
| a missing DLL | Windows cannot start `infernix-serve`: a DLL it needs is missing, from another version, damaged or failed to initialize (status 0xC0000135, 0xC0000139, 0xC000007B or 0xC0000142) | reports it with the release to take the DLLs from (`https://github.com/Wallawalla47/Infernix/releases/latest`; every DLL in its zip belongs beside `infernix-serve.exe`, the Visual C++ runtime's among them) |
| a lock-up | requests are in the server or waiting on it, and it answers nothing for the lock-up timeout (60 s; at least three checks a second apart) | asks it to stop, ends it after 15 s, restarts the model |
| a stall | requests are in the server, or the launcher still waits for its answer to one (a causal score not counted), yet no prompt or output token is processed for the stall timeout (300 s; the progress counters move with every prompt chunk and token, so long prompts do not count) | the same |
| a load that does not fit | the server's own sizing error (the KV cache beside the weights, a GPU allocation, pinning RAM), or the computer's free RAM below the RAM floor (2 GiB) for three seconds while it loads (the computer would otherwise page heavily) | ends or reports the load, names the shortfall, and suggests changes |
| a port in use | `infernix-serve` binds its port exclusively and exits before loading with `cannot bind HOST:PORT` when another program holds it (or Windows reserves it) | with the automatic **Server port**, starts it again on another free port (up to 3 tries, noted in the event log only: another program can take a port in the moment between the launcher picking it and the server binding it); with a fixed port, or after 3 tries, reports it with advice: the automatic port, the program holding the port, Windows' reserved ranges |

A server sitting idle is never ended, however long it waits for requests. One that stops answering
while idle (just after the computer wakes from sleep, say) is noted once in the event log and left
running; if a request then waits on it and it still does not answer, it is treated as a lock-up at
once. Unloading an idle model after a while is a separate choice, **Idle unload** (off).

A restart loads the same model with the same parameters, at most 3 times in 15 minutes for each configuration; after that,
and when automatic restarts are off, the next request loads it again. A model unloaded around the
failure (from the launcher, idle, or for another model) is not restarted. Requests running when the
server failed end with an error (their streams stop); requests waiting for the model are served by
the restarted one. Each incident shows as a banner on the dashboard and a notification, and goes into
the [event log](#event-log). With the watchdog off, a crash is still reported, nothing is restarted
and nothing ends a lock-up, a stall or a load.

A model whose weights alone take more than the card's memory is reported as that, with no change to
try. Otherwise, for a load that did not fit, the banner lists changes worked out from the server's figures and the
model's parameters, most effective first: for VRAM, the largest context that fits by the server's
own plan (`infernix-serve --plan`, run once the failed server's memory is free and before the next
load starts; the suggestions show a second or so after the error, and a plan not done in 20 s leaves
the estimate), or a KV capacity given in tokens back to `auto`, since a shorter context alone does not make that
pool smaller (with offloaded experts both are lowered together), giving up the 1 GiB of VRAM headroom, one request at
a time, INT8 KV
when it was BF16; for RAM, more RAM left free with automatic expert sizing (`--ram-free-mib`,
`--expert-ram-mib auto`) and a smaller Host prefix cache (`--host-context-mib`); and how much other
programs hold. **Apply** makes a change in the configuration's parameters as they are then, so several can be applied
one after the other and an edit saved since the failure stays; **Apply and load** also loads it.

A GPU that fills up is normal for models with offloaded experts (their expert cache takes the VRAM
the rest leaves), so the launcher does not judge VRAM by how full the GPU is; the server sizes its
own allocations and reports a shortfall itself.

## Event log

`infernix-launcher.log`, beside the launcher (or in the folder **Settings → Logging** names), one
line per event in the server's record format:

```text
2026-10-31 07:14:56.433  ERROR  watchdog  Qwen3.8-27B: infernix-serve stopped responding: no answer for 61 s with requests waiting on it (Read); restarting it (1 of 3 in 15 minutes)
2026-10-31 07:14:58.120  INFO   api       POST /v1/chat/completions 200 in 2.1 s (first event 128 ms) · Qwen3.8-27B · stream · 127.0.0.1
```

It records the launcher starting and stopping, model loads, stops, failures and the watchdog's
incidents, downloads, settings and configuration changes, and every API request by its metadata:
client address and program (User-Agent), the API key's name, method and route, the model asked for,
the configuration that served it and the rule that chose it, streaming or not, status, duration,
time to the first event, and bytes in and out
(`GET /v1/models`, which tools poll, at debug level). It holds no prompts or answers. **Logs →
Launcher events** shows this session's records with filters and the full details of each.

**Record request and response contents** (off) also writes every proxied request's body and the
response (a stream's events as they were sent) to `infernix-launcher-requests.jsonl`, one JSON
object per request, each body cut at 16 MiB. It holds prompts and answers in full and grows quickly.

Both files rotate by size (16 MiB and 100 MiB) into `FILE.1` .. `FILE.5`; a file another program holds
open (a tail tool) keeps growing until a later rotation can move it, and the older segments stay as they
are meanwhile. The server's own console,
one file per load, is kept in `serve-logs/` in the same folder (the newest 20 generated logs; other files
there are left alone). Moving the log folder applies at once to later records of the two launcher logs,
and to the server's console file from the next load (the running server keeps its file); a folder
that cannot be written leaves the records in memory and says so, and writing resumes by itself once it
can be written. Records logged for a folder before the logs moved on are written there, not to the new
one; what still cannot be written when the launcher stops (or once four more such folders wait) is dropped
and the current log says how many lines.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| Host, port | `127.0.0.1`, `1234` | listen address (applies after a restart); the port is the launcher's alone, and an address the computer does not have falls back to `127.0.0.1` until it has it |
| API keys | none | named keys; with any, `/v1` needs one ([API keys](#api-keys-and-remote-access)) |
| Manage from other computers | off | the web UI from other computers; an Admin key once any key exists (turning it on applies after a restart, turning it off at once) |
| CORS | on | browser access headers on every answer: any origin, and `infernix-serve`'s request headers (`Authorization` named, which a wildcard does not cover), `api-key` and the rest; an [attached server](#attach-to-a-running-server)'s own are not passed on. With no API key, pages of other sites can then use the models and switch the loaded one; off, they are refused ([API keys](#api-keys-and-remote-access)) (applies after a restart) |
| llama.cpp endpoints | off | `llama-server`'s router API for llama.cpp providers ([llama.cpp endpoints](#llamacpp-endpoints)) |
| `infernix-serve` | beside the launcher | the server executable; its `--help` drives the option reference |
| Server port | automatic | the loopback port of the managed server |
| Drain timeout | 120 s | how long running requests may finish before a switch cancels them |
| Load timeout | 1200 s | how long a model may take to become ready |
| Stop timeout | 180 s | how long an orderly stop may take (saving a large prefix cache) before the process is ended |
| Idle unload | never | unload after this many minutes without requests (a configuration can set its own) |
| Pin the loaded model | off | every request goes to the loaded model ([routing](#connect-coding-tools)) |
| Model routes | none | requested-name patterns to configurations |
| Unknown model names | use the loaded model | or reject them |
| Default model, load on start | none, off | the model for unknown names when none is loaded; load it (else the last one) at startup, waiting up to ten minutes for a model whose folder is not there yet (an external or network drive) |
| Keep each model's prefix cache | off | adds `--prefix-cache-file` in the data folder for every model, except a configuration that names its own file or keeps no cache to save (`--no-prefix-reuse`, `--host-context-mib 0` or `--causal-scoring`) |
| Keep the PC awake | on | Windows does not go to sleep on its timer while a model answers (or within ten minutes of its last answer) or a download runs; the screen may still turn off. Off adds `--keep-awake off` to every load |
| Download connections, verify | 8, on | parallel connections per file; hash check |
| Log folder | the launcher's folder | the event log, the request-content log and `serve-logs/`; a folder, or a path where one can be made (the logs apply at once; `serve-logs/` from the next load) |
| Record request and response contents | off | `infernix-launcher-requests.jsonl` ([Event log](#event-log)) |
| Watchdog, restart automatically | on, on | [Watchdog](#watchdog) |
| Lock-up timeout, stall timeout | 60 s, 300 s | no answer; no progress with requests running (0: no stall check) |
| RAM floor while loading | 2048 MiB | end a load when free RAM stays below it (0: off) |

## Web UI development

The UI is React, TypeScript, Vite, Tailwind CSS, Radix (shadcn/ui-style components), Recharts and
TanStack Query, in [`apps/launcher/web`](../apps/launcher/web). Its build is one gzip-compressed HTML
file, [`apps/launcher/assets/index.html.gz`](../apps/launcher/assets), committed so that building
Infernix needs no Node.js; CMake embeds it into `infernix-launcher` with the download catalog
([`apps/launcher/catalog.json`](../apps/launcher/catalog.json); an entry's `needs` are the smallest card and RAM, in GB as they are
sold, on which `infernix-serve --plan` starts it that way, a smaller card being a larger `--vram-headroom-mib`). After changing the UI:

```bash
cd apps/launcher/web
npm ci
npm run build
```

`npm run dev` serves the UI with hot reload and forwards `/launcher`, `/v1` and `/health` to a
launcher on port 1234.

Without a GPU, `infernix_launcher_fake_serve` (built with the tests) stands in for `infernix-serve`:
start the launcher with `--serve <build>/tests/Release/infernix_launcher_fake_serve` (any artifact in
the model folders; only its header is read) and requests get plausible figures on the dashboard,
the chat (thinking, prompt progress, timings) and the usage page, and **Will it fit?** gets a plan
that fits up to 225,280 tokens of context. It crashes, locks up or stalls on request (`POST
/fake/crash`, `/fake/hang`, `/fake/stall`, `/fake/silent` on its own port) and fails or overfills its load with
`--fake-fail-load TEXT` and `--fake-hog-mib N` in the model's parameters; `--fake-experts` there
makes it an offloaded-expert model (an expert cache, experts in RAM and an SSD tier on the
dashboard's **Memory**) and `--fake-no-memory` a server too old to report its memory. With `--ablate FILE`
it reports the sidecar on every request, and with `--dynamic-ablation on` as well its gate cuts a request whose
body says `fake-cut` (a stock pass past the cache, then a cut pass from the root), so **Recent requests** shows both
kinds. Its own
`--help` lists a
dozen options, and the Configure form shows a control only for an option the server lists: set
`INFERNIX_FAKE_SERVE_HELP` to a text file holding a real `infernix-serve --help` and it prints that
instead, so the form shows every control.
[`tools/launcher/launcher_check.py`](../tools/launcher/launcher_check.py) runs a launcher against it
and checks the features (configurations, model ids, environment, the memory breakdown, script export
and import, the fit plan, keep-alive streams, routes and the pin, prompt progress, usage, API keys
and sign-in, chats, idle unload), read-only attachment (`attach`), taking control of a running server
(`takeover`), the watchdog, the event log and the request log, and, on Windows, that a launcher
started on a console without a window still stops its server in order. Its groups configure the first Qwen3.8-27B in `--models`, for which every check was written, else the
first supported model; a check of an option that model does not take (the n-gram archive
off Qwen3.5) or that needs two models is then skipped by name in its summary.
