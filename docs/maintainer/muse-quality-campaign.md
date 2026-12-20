# Operate the preregistered Muse quality campaign

This optional CPU-only coordinator uses the existing native exporter, cold
reference shards, and full-vocabulary comparison. It does not start WSL,
fetch or install anything, acquire a GPU lease, launch a runner, or choose
the winning route. The 12 prompts and 224 teacher rows stay unchanged;
reduce the lease size, not the held-out suite.

Use matching reference tool bytes from Windows and WSL. The engines are the
pinned editable checkouts: vLLM 9a768a06047ee64ea7c9b8598d4f3c67e3174162 for
official NVFP4 10be8b0abc62ea899ac715f7d9ad29517b203604, and Transformers
db29288bb61f29535a855fa8611cf7c6d4b2c74e for official BF16
4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa. The existing reference README has
the acquisition, WSL-local verification and separate guarded smoke recipes.

## 1. Prove observed reference roles

After successful vLLM and BF16 CUDA smoke rows, run these CPU commands **in
the respective WSL venvs used in smoke**. Put outputs where Windows can see
them. Use the original WSL source receipts unchanged, not the Windows
downloader's own receipt. The data paths inside the receipt remain Linux paths.

~~~bash
"$VLLM_PY" -B "$COORD" prove-reference --role external --model "$NVFP4" \
  --checkout "$VLLM_CHECKOUT" --receipt "$NVFP4_WSL_RECEIPT" \
  --batch-tokens 2400 --gpu-util .90 --smoke "$VLLM_SMOKE_JSON" \
  --out "$SHARED/external-proof.json"
"$HF_PY" -B "$COORD" prove-reference --role gold --model "$BF16" \
  --checkout "$HF_CHECKOUT" --receipt "$BF16_WSL_RECEIPT" \
  --resident 20 --gpu-gib 24 --cpu-gib 40 --smoke "$HF_SMOKE_JSON" \
  --out "$SHARED/gold-proof.json"
~~~

The tool verifies all 202,048 smoke logits, exact route, CUDA/version and
actual MLP kernel topology or BF16 placement. vLLM utilization and HF
budget arguments come from the guarded command's receipt; the smoke score
sidecar does not include them. The cold 2,400-token recipe does not accept a
fixed-KV or prefix-reuse smoke.

## 2. Freeze before any held-out capture

On Windows, get the actual exporter digest and full Git commit from the
independently recorded build. Provide a real native route receipt from
the selected variant and the original verified text conversion report.

~~~powershell
$Freeze = @("--campaign",$NewCampaign,"--suite","$Repo\tests\models\muse_glimmer\fixtures\muse_quality_holdout_v1.json",
  "--external-proof",$ExternalProof,"--external-receipt",$ExternalWslReceiptCopy,
  "--gold-proof",$GoldProof,"--gold-receipt",$GoldWslReceiptCopy,
  "--exporter",$Exporter,"--expect-exporter-sha256",$BuildExporterSha,"--source-revision",$ExactBuildCommit,
  "--artifact",$TextArtifact,"--conversion",$TextConversionReport,"--native-route-receipt",$ObservedNativeRoute,
  "--variant","block-mlp","--cuda-device","NVIDIA GeForce RTX 5090")
& $WinPython -B $Coord freeze @Freeze
~~~

The tool reads the actual v3 header and checks its ID against the official
text conversion report; it does not rehash the 15.7GB converted payload nor
reconstruct the binary's build provenance. Preserve the original build,
audit, smoke and conversion logs. Publish both hashes from freeze in the
separate immutable experiment receipt: campaign SHA freezes role evidence
and settings, plan SHA freezes teacher cases and the gate.

## 3. Generate one lease-sized command at a time

Use the campaign path as each host sees it. Use independently published SHA
values rather than recomputing them from files you just received.

~~~bash
set -- --campaign "$WSL_CAMPAIGN" --plan-sha256 "$PLAN_SHA" --campaign-sha256 "$CAMPAIGN_SHA"
"$VLLM_PY" -B "$COORD" next "$@" --role external --case coast-record --max-cases 1
"$HF_PY" -B "$COORD" next "$@" --role gold --case coast-record --max-cases 1
~~~

~~~powershell
$Common = @("--campaign",$WinCampaign,"--plan-sha256",$PlanSha,"--campaign-sha256",$CampaignSha)
& $WinPython -B $Coord next @Common --role candidate --native-run native-01 --native-timeout 900
~~~

These commands **only print JSON**. Use the returned argv and env in the
existing protected GPU wrapper using argument arrays, not interpolated
shell commands. Apply the guard's existing timeout. Command issuance does
not acquire a lease.

Reference default is one remaining frozen case; the selector can narrow
only a lease's list. After startup and one complete longest case are
measured, set the next lease size from those times. Persistent role
directories retain atomically committed whole cases, and asking for an
already-completed case prints no argv. Do not swap backend or process
configuration in the middle. Native captures all 12 in one resident run;
use a new native-02 (etc.) for failed attempts, never a partial run.

## 4. Verify and compare without the GPU

~~~powershell
& $WinPython -B $Coord status @Common
& $WinPython -B $Coord finish @Common --candidate "$WinCampaign\native-01\candidate.json"
~~~

Status validates identity and rehashes completed reference rows. Avoid the
final dense scan alongside another storage-sensitive task. Finish requires
both complete references and the chosen sealed native capture, verifies
every full-vocabulary row and atomically publishes result/quality.json
alongside the sealed two reference capture pairs. Gate exit codes:
0 pass, 2 not qualified, 1 blocked. Finishing a capture is not a pass.
