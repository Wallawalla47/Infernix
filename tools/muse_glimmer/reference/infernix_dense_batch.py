"""Prepare, run, and seal an explicitly pinned single-resident Muse quality batch."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from dense_quality_gate import (
    CONTEXT, SEMANTICS, VOCAB, ContractError, demand, exact_json, ids_sha, is_sha, pack,
    read_json, sha, validate_plan, write_json,
)

REQUEST = "muse-native-score-batch.v1"
COMPLETE = "muse-native-score-batch-result.v1"
SCALAR_ATTN, MMA_ATTN = "packed_scalar_w4a16", "sm120a_tensorcore_w4a16"
SCALAR_MLP, MMA_MLP = "packed_scalar_static_w4a4", "sm120a_tensorcore_static_w4a4"
SCALAR_HEAD, FUSED_HEAD = "rg16_scalar", "rg16_fused_one_column"
COMPONENTS = {
    "scalar": (SCALAR_ATTN,SCALAR_MLP,SCALAR_HEAD),
    "block": (MMA_ATTN,MMA_MLP,SCALAR_HEAD),
    "block-mlp": (SCALAR_ATTN,MMA_MLP,SCALAR_HEAD),
    "block-attention": (MMA_ATTN,SCALAR_MLP,SCALAR_HEAD),
    "head1": (SCALAR_ATTN,SCALAR_MLP,FUSED_HEAD),
    "block-head1": (MMA_ATTN,MMA_MLP,FUSED_HEAD),
}


def components(variant: str) -> dict:
    base=variant.removesuffix("+attn-wmma")
    base="scalar" if base == "attn-wmma" else base
    demand(base in COMPONENTS,"unsupported native batch projection variant")
    return dict(zip(("attention_projection","mlp_projection","output_head"),COMPONENTS[base],strict=True))


def pinned_plan(plan_file: Path, expected: str, exporter: Path, verified_manifest: Path,
                source_revision: str) -> tuple[dict,dict]:
    demand(is_sha(expected) and sha(plan_file) == expected,"native batch requires the preregistered plan SHA")
    plan=read_json(plan_file)
    rows=validate_plan(plan)
    pin=plan.get("native_build")
    demand(pin is not None,"freeze native_build (actual exporter binary SHA and CUDA backend) before capture")
    components(pin["variant"])
    wmma = pin["variant"] == "attn-wmma" or pin["variant"].endswith("+attn-wmma")
    demand(pin["prefill_attention_backend"] == ("sm120a-wmma-bf16" if wmma else "serial-kv-bf16"),
           "native plan variant and attention backend disagree")
    expected_role=plan["roles"]["candidate"]
    demand(expected_role["source_revision"] == source_revision,"actual native build source does not match the frozen role")
    demand(not exporter.is_symlink() and exporter.is_file() and sha(exporter) == pin["exporter_sha256"],
           "native exporter binary missing, changed, or not the pinned file")
    demand(sha(verified_manifest) == expected_role["weights_manifest_sha256"],
           "actual verified artifact/shard manifest differs from the frozen candidate role")
    demand(len(plan["cases"]) <= 64 and len(rows) <= 1024 and
           all(len(c["teacher_indices"]) <= 48 for c in plan["cases"]),"frozen plan exceeds native batch bounds")
    # Native Windows targets must not write files interpreted as device names.
    reserved={"con","prn","aux","nul",*(f"{pre}{i}" for pre in ("com","lpt") for i in range(1,10))}
    demand(not any(c["case"] in reserved for c in plan["cases"]),"case includes a reserved Windows basename")
    return plan,pin


def request_for(plan: dict, pin: dict) -> dict:
    req = {k:v for k,v in pin.items() if k not in ("exporter_sha256","variant")}
    return {"schema":REQUEST,**req,"projection_signature":plan["roles"]["candidate"]["route"],
            "cases":[{"name":c["case"],"token_ids":c["ids"],"query_positions":[t-1 for t in c["teacher_indices"]]}
                     for c in plan["cases"]]}


def fields(obj: Any, expected: dict, label: str) -> None:
    demand(isinstance(obj,dict),f"{label}: not a JSON object")
    for key,value in expected.items():
        demand(exact_json(obj.get(key),value),f"{label}: invalid, missing or changed {key}")


def check_timing(receipt: dict, key: str) -> float:
    val=receipt.get(key)
    demand(type(val) in (int,float) and math.isfinite(val) and val >= 0,f"bad native timing field {key}")
    return float(val)



def wmma_case_exposure(receipt: dict, queries: list[int], label: str) -> int:
    proof=receipt.get("prefill_attention_execution")
    demand(isinstance(proof,dict),f"{label}: missing WMMA launch proof")
    fields=("wmma_trials","wmma_input_rows","wmma_global_layer_launches","wmma_local_layer_launches",
            "tiny_scalar_trials","tiny_scalar_input_rows","tiny_scalar_layers","first_wmma_position",
            "selected_query_rows_with_wmma_prefix")
    demand(all(type(proof.get(k)) is int and proof[k] >= 0 for k in fields),
           f"{label}: malformed WMMA launch proof")
    trials=proof["wmma_trials"]
    first=proof["first_wmma_position"]
    expected=sum(q >= first for q in queries)
    demand(trials > 0 and proof["wmma_input_rows"] >= 16*trials and
           proof["wmma_global_layer_launches"] == 13*trials and proof["wmma_local_layer_launches"] == 39*trials and
           proof["tiny_scalar_layers"] == 52*proof["tiny_scalar_trials"] and
           0 < expected == proof["selected_query_rows_with_wmma_prefix"],
           f"{label}: no complete WMMA trial or measured-query exposure")
    return expected

def produce_declaration(plan: dict, pin: dict, expected: str, raw: Path,
                        declaration: Path, run_process_receipt: dict) -> None:
    completion_file=raw/"batch.receipt.json"
    completion=read_json(completion_file)
    req=request_for(plan,pin)
    binding={k:v for k,v in req.items() if k not in ("schema","cases")}
    binding["projection_variant"]=pin["variant"]
    rows=sum(len(c["teacher_indices"]) for c in plan["cases"])
    names=[c["case"] for c in plan["cases"]]
    fields(completion,{
        "schema":COMPLETE,"status":"complete","cases":names,"full_rows":rows,"resident_model_loads":1,**binding,
    },"native completion")
    startup=check_timing(completion,"startup_seconds")
    wall=check_timing(completion,"wall_seconds")
    demand(wall >= startup,"native batch wall time is shorter than its startup")
    demand(declaration.parent.resolve() == raw.resolve(),"native declaration must stay beside the original logits")
    allowed={"batch.receipt.json",*(n+s for n in names for s in (".f32",".receipt.json"))}
    for f in raw.iterdir():
        demand(f.name in allowed and not f.is_symlink(),f"unexpected or redirected native result {f.name}")
    records=[]
    score_wall=0.
    wmma_exposed=0
    wmma=pin["prefill_attention_backend"] == "sm120a-wmma-bf16"
    for ordinal,c in enumerate(plan["cases"]):
        name=c["case"]
        rpath=raw/(name+".receipt.json")
        scores=raw/(name+".f32")
        receipt=read_json(rpath)
        fields(receipt,{
            "architecture":SEMANTICS["architecture"],"case":name,"ordinal":ordinal,"token_ids":c["ids"],
            "score_stage":"post_softcap_logits","dtype":"f32_le","vocab_size":VOCAB,
            "query_positions":[i-1 for i in c["teacher_indices"]],"prompt_token_count":len(c["ids"]),
            "absolute_raw_ids":True,"local_window":2048,"max_context":CONTEXT,"full_rows":len(c["teacher_indices"]),
            **binding,**components(pin["variant"]),
        },name)
        if wmma:
            fields(receipt,{"prefill_attention_signature":"muse.prefill.sm120a-bf16-wmma-pbf16.v1"},name)
            wmma_exposed += wmma_case_exposure(receipt,[i-1 for i in c["teacher_indices"]],name)
        scoring=check_timing(receipt,"scoring_seconds")
        elapsed=check_timing(receipt,"case_wall_seconds")
        demand(elapsed >= scoring,f"{name}: case wall time is shorter than scoring")
        score_wall += elapsed
        demand(scores.stat().st_size == len(c["teacher_indices"])*VOCAB*4,
               f"{name}: incomplete or non-dense FP32 logit file")
        records.append({
            "case":name,"ids_sha256":ids_sha(receipt["token_ids"]),"teacher_indices":c["teacher_indices"],
            "file":scores.name,"sha256":sha(scores),"native_receipt_sha256":sha(rpath),
            "scoring_seconds":scoring,
        })
    if wmma:
        fields(completion,{"prefill_attention_signature":"muse.prefill.sm120a-bf16-wmma-pbf16.v1",
                           "wmma_selected_query_rows":wmma_exposed},"native WMMA completion")
    demand(score_wall+startup <= wall+1e-3,"per-case native timing inconsistent with full wall interval")
    write_json(declaration,{
        "schema":"muse-native-dense-case-files.v1","role":"candidate","plan_sha256":expected,
        "provenance":plan["roles"]["candidate"],"native_build":pin,"semantics":SEMANTICS,
        "format":"le-f32-row-major-all-vocab","cases":records,"batch_receipt_sha256":sha(completion_file),
        "native_process_receipt":run_process_receipt,
    })


def capture(plan_file: Path, expected: str, exporter: Path, artifact: Path, verified_manifest: Path,
            source: str, work: Path, timeout: int) -> dict:
    plan,pin=pinned_plan(plan_file,expected,exporter,verified_manifest,source)
    demand(artifact.is_file() and not artifact.is_symlink(),"native target artifact must be an existing local file")
    demand(10 <= timeout <= 3600,"native batch timeout must be 10..3600s")
    work.mkdir(exist_ok=False)  # Refuse to overwrite or reuse partial captures.
    raw=work/"native-raw"
    request=work/"request.json"
    write_json(request,request_for(plan,pin))
    started=time.monotonic()
    with (work/"exporter.stdout").open("xb") as stdout:
        # Native stderr remains live as bounded per-case progress; one process, no child-shell commands.
        command=[str(exporter.resolve()),"--batch",str(artifact.resolve()),str(request.resolve()),str(raw.resolve()),pin["variant"]]
        rc=subprocess.run(command,stdout=stdout,timeout=timeout,check=False).returncode
    demand(rc == 0,f"native batch failed with exit {rc}; no capture sealed")
    pinned_plan(plan_file,expected,exporter,verified_manifest,source)
    request_hash=sha(request)
    demand(exact_json(read_json(request),request_for(plan,pin)),"native batch request changed during the run")
    declaration=raw/"declaration.json"
    produce_declaration(plan,pin,expected,raw,declaration,{
        "returncode":rc,"elapsed_seconds":time.monotonic()-started,
        "request_sha256":request_hash,"stdout_sha256":sha(work/"exporter.stdout"),
    })
    out=work/"candidate.json"
    pack(plan_file,expected,declaration,out)
    return {"status":"capture-complete","quality_pass":False,"capture":str(out),"capture_sha256":sha(out),
            "logits_sha256":sha(out.with_suffix(".f32")),"resident_model_loads":1,"native_build":pin}


def cli() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","exporter","artifact","verified-manifest","output-directory"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--expect-plan-sha256",required=True)
    p.add_argument("--source-revision",required=True)
    p.add_argument("--timeout",type=int,default=900)
    a=p.parse_args()
    try:
        receipt=capture(a.plan,a.expect_plan_sha256,a.exporter,a.artifact,a.verified_manifest,a.source_revision,
                        a.output_directory,a.timeout)
        write_json(a.output_directory/"capture.receipt.json",receipt)
        print(f"Native dense candidate capture complete: {receipt['capture']} (not a quality pass)")
        return 0
    except (OSError,ValueError,subprocess.TimeoutExpired) as exc:
        print(f"BLOCKED: {exc}",file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(cli())
