"""Validate test-only Infernix exporter input/receipts and create a dense packing declaration."""
from __future__ import annotations

import argparse
from pathlib import Path

from dense_quality_gate import (
    CONTEXT, SEMANTICS, VOCAB, ContractError, demand, exact_json, ids_sha,
    is_sha, read_json, sha, validate_plan, write_json,
)

SIGNATURE = {
    "scalar": "muse.nvfp4.text.packed-scalar.v1",
    "block": "muse.nvfp4.text.sm120a-blockscale-mma.v1",
    "head1": "muse.nvfp4.text.packed-scalar.v1.rg16-fused-t1.v1",
    "block-head1": "muse.nvfp4.text.sm120a-blockscale-mma.v1.rg16-fused-t1.v1",
}


def declare(plan_file: Path, expected: str, case_inputs: Path, outputs: Path, native_mode: str,
            verified_manifest: Path, source_revision: str, out: Path) -> None:
    digest=sha(plan_file)
    demand(is_sha(expected) and digest == expected,"changed preregistered plan")
    plan=read_json(plan_file)
    validate_plan(plan)
    provenance=plan["roles"]["candidate"]
    demand(provenance["weights_manifest_sha256"] == sha(verified_manifest)
           and provenance["source_revision"] == source_revision
           and provenance["route"] == SIGNATURE[native_mode],
           "native build source/route or independently verified artifact manifest differs from preregistration")
    demand(out.parent.resolve() == outputs.resolve(),"put declaration beside exporter logits files")
    cases=[]
    for case in plan["cases"]:
        name=case["case"]
        ipath=case_inputs/(name+".json")
        receipt=outputs/(name+".receipt.json")
        row_file=outputs/(name+".f32")
        user_input=read_json(ipath)
        native=read_json(receipt)
        demand(isinstance(native,dict),f"{name}: native receipt is not a JSON object")
        queries=[t-1 for t in case["teacher_indices"]]
        expected_input={"token_ids":case["ids"],"query_positions":queries,"candidates":[],"top_k":1}
        demand(exact_json(user_input,expected_input), f"{name}: native invocation input differs from the frozen raw IDs")
        expected_native={
            "architecture":SEMANTICS["architecture"], "projection_signature":SIGNATURE[native_mode],
            "score_stage":"post_softcap_logits","dtype":"f32_le","vocab_size":VOCAB,"query_positions":queries,
            "prompt_token_count":len(case["ids"]),"absolute_raw_ids":True,"local_window":2048,"prefill_chunk":32,
            "max_context":CONTEXT,
        }
        for key,value in expected_native.items():
            demand(exact_json(native.get(key),value),f"{name}: unexpected native receipt field {key}")
        demand(not row_file.is_symlink() and row_file.stat().st_size == len(queries)*VOCAB*4,
               f"{name}: native exporter did not produce dense FP32 rows")
        cases.append({"case":name,"ids_sha256":ids_sha(user_input["token_ids"]),
                      "teacher_indices":case["teacher_indices"],"file":row_file.name,"sha256":sha(row_file),
                      "native_input_sha256":sha(ipath),"native_receipt_sha256":sha(receipt)})
    write_json(out,{"schema":"muse-native-dense-case-files.v1","role":"candidate","plan_sha256":digest,
                    "provenance":provenance,"semantics":SEMANTICS,"format":"le-f32-row-major-all-vocab","cases":cases})


def cli() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("plan","case-inputs","outputs","verified-manifest","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--expect-plan-sha256",required=True)
    p.add_argument("--source-revision",required=True)
    p.add_argument("--native-mode",required=True,choices=SIGNATURE)
    a=p.parse_args()
    try:
        declare(a.plan,a.expect_plan_sha256,a.case_inputs,a.outputs,a.native_mode,a.verified_manifest,a.source_revision,a.out)
    except (OSError,ValueError) as exc:
        print(f"BLOCKED: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
