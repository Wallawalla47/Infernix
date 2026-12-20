"""Teacher-index and causality smoke diagnostic. Never a model quality pass."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
from typing import Callable
import numpy as np

if __package__:
    from .dense_quality_gate import (BOS,CAP,CONTEXT,SEMANTICS,VOCAB,demand,exact_json,
                                    log_softmax,read_json,sha,validate_native_build,write_json)
else:
    from dense_quality_gate import (BOS,CAP,CONTEXT,SEMANTICS,VOCAB,demand,exact_json,
                                   log_softmax,read_json,sha,validate_native_build,write_json)

T = 12
POSITIONS = (9,T)
ORIGINAL = (BOS,517,532,700,986,3000,1024,958,625,765,523,230,771,310,550,997)
NEW_TEACHER = 1977
MUTATED = ORIGINAL[:T] + (NEW_TEACHER,) + ORIGINAL[T+1:]
POLICIES = ("exact","bf16-shape-1ulp")
SCHEMA = "muse-causal-alignment-smoke.v1"


def dense(value) -> np.ndarray:
    out=np.asarray(value)
    demand(out.dtype == np.dtype("<f4") and out.shape == (len(POSITIONS),VOCAB),
           "causal probe needs precisely two dense FP32 rows in official token-ID order")
    demand(bool(np.isfinite(out).all()) and bool((np.abs(out)<=CAP).all()),
           "causal probe found non-finite, masked or non-softcapped data")
    return np.ascontiguousarray(out)


def bf16_ordered(a: np.ndarray) -> np.ndarray:
    bits=a.view("<u4")
    demand(not bool((bits & 0xffff).any()),"shape-ULP policy requires BF16-valued source logits, not arbitrary FP32")
    values=(bits >> 16).astype(np.int32)
    return np.where((values & 0x8000)!=0, 0x8000-(values & 0x7fff), 0x8000+values)


def check_same(a: np.ndarray, b: np.ndarray, label: str, policy: str) -> dict:
    demand(policy in POLICIES,"unknown causal probe arithmetic policy")
    differing=int(np.count_nonzero(a.view("<u4")!=b.view("<u4")))
    dist=float(np.max(np.abs(a.astype(np.float64)-b)))
    if policy=="exact":
        demand(differing==0,f"{label}: {differing} FP32 words changed, max abs {dist}")
        return {"different_words":differing,"max_abs_logit_difference":dist,"policy":policy}
    ulp=int(np.max(np.abs(bf16_ordered(a)-bf16_ordered(b))))
    demand(ulp<=1,f"{label}: changed by {ulp} BF16 ULPs; only one shape ULP was preregistered")
    return {"different_words":differing,"max_abs_logit_difference":dist,"max_bf16_ulp":ulp,"policy":policy}


def evidence(prefix, original, mutated, role: str, shape_policy: str, scope: str) -> dict:
    prefix,original,mutated=(dense(a) for a in (prefix,original,mutated))
    # No tolerance between full original and full mutated: identical input shape,
    # same retained logits before the changed future teacher.
    mutation=check_same(original,mutated,"same-shape teacher mutation (possible future leakage)","exact")
    control=check_same(prefix,original,"prefix vs future-bearing selected logits",shape_policy)
    old_id=ORIGINAL[T]
    a,b=log_softmax(original[-1])[0],log_softmax(mutated[-1])[0]
    old_nll,new_nll=float(-a[old_id]),float(-b[NEW_TEACHER])
    expected=float(original[-1,old_id])-float(original[-1,NEW_TEACHER])
    demand(expected != 0.0, "fixed teacher IDs tie at this row; NLL lookup witness is inconclusive")
    demand(math.isclose(new_nll-old_nll,expected,rel_tol=0,abs_tol=1e-12),
           "teacher NLL delta differs from ID-only lookup with unchanged normalizer")
    return {
        "schema":SCHEMA,"status":"diagnostic-pass","quality_pass":False,"role":role,"scope":scope,
        "teacher_position":T,"selected_query_positions":[t-1 for t in POSITIONS],"full_vocab":VOCAB,
        "original_teacher_id":old_id,"mutated_teacher_id":NEW_TEACHER,"same_shape_mutation":mutation,
        "prefix_control":control,"old_teacher_nll_nats":old_nll,"new_teacher_nll_nats":new_nll,
        "teacher_nll_delta_nats":new_nll-old_nll,"expected_id_only_delta_nats":expected,
        "logits_sha256":{k:hashlib.sha256(x.tobytes()).hexdigest()
                         for k,x in (("prefix",prefix),("original",original),("mutated",mutated))},
    }


def reference_proof(score: Callable, role: str, shape_policy: str) -> dict:
    demand(role in ("gold","external"),"causal reference role not known")
    demand(shape_policy in POLICIES and (role=="gold" or shape_policy=="exact"),
           "only explicitly BF16 HF prefix-vs-full shape control permits one ULP")
    selected=list(POSITIONS)
    prefix=list(score(list(ORIGINAL[:T]),selected))
    if role=="external":
        # The vLLM callable forwards each separate exact ids[:t] to raw-logit transport,
        # which audits the engine-echoed token array and restores all raw token IDs in order.
        original=list(score(list(ORIGINAL),selected))
        mutated=list(score(list(MUTATED),selected))
        scope="vLLM exact delivered prefixes; mutated teacher and future never submitted"
    else:
        original=list(score(list(ORIGINAL),selected,full_context=True))
        mutated=list(score(list(MUTATED),selected,full_context=True))
        scope="HF BF16 selective logits; full causal input really includes the changed teacher and suffix"
    return evidence(prefix,original,mutated,role,shape_policy,scope)


def native_cases() -> list[dict]:
    # Native causal scorer requires ids[q+1] present, then forwards tokens[:-1].
    return [{"name":name,"token_ids":list(ids),"query_positions":[t-1 for t in POSITIONS]}
            for name,ids in (("prefix-control",ORIGINAL[:T+1]),("full-original",ORIGINAL),
                             ("full-mutated",MUTATED))]


def request_for(pin: dict, signature: str) -> dict:
    validate_native_build(pin)
    demand(isinstance(signature,str) and signature.startswith("muse.nvfp4."),"expected explicit native projection signature")
    fields={k:v for k,v in pin.items() if k not in ("exporter_sha256","variant")}
    return {"schema":"muse-native-score-batch.v1",**fields,"projection_signature":signature,"cases":native_cases()}


def native_proof(raw: Path, pin: dict, signature: str, shape_policy: str) -> dict:
    demand(shape_policy=="exact","native alignment proof requires exact output words")
    request=request_for(pin,signature)
    actual={k:v for k,v in request.items() if k not in ("schema","cases")}
    actual["projection_variant"]=pin["variant"]
    def require_fields(obj, fields, name):
        demand(isinstance(obj,dict),f"{name}: malformed native receipt")
        for key,value in fields.items():
            demand(exact_json(obj.get(key),value),f"{name}: inconsistent native {key}")
    completion=raw/"batch.receipt.json"
    demand(not completion.is_symlink(),"redirected native batch completion")
    require_fields(read_json(completion),{"schema":"muse-native-score-batch-result.v1","status":"complete",
                    "cases":[c["name"] for c in native_cases()],"full_rows":len(native_cases())*len(POSITIONS),
                    "resident_model_loads":1,**actual},"batch")
    arrays=[]
    receipt_hashes={}
    for i,case in enumerate(native_cases()):
        name=case["name"]
        rp=raw/(name+".receipt.json")
        lp=raw/(name+".f32")
        demand(not rp.is_symlink() and not lp.is_symlink(),f"{name}: native result redirected")
        require_fields(read_json(rp),{"case":name,"ordinal":i,"token_ids":case["token_ids"],
                       "query_positions":case["query_positions"],"prompt_token_count":len(case["token_ids"]),
                       "score_stage":"post_softcap_logits","dtype":"f32_le","vocab_size":VOCAB,"full_rows":len(POSITIONS),
                       "architecture":SEMANTICS["architecture"],"absolute_raw_ids":True,"local_window":2048,
                       "max_context":CONTEXT,**actual},name)
        demand(lp.stat().st_size==len(POSITIONS)*VOCAB*4,f"{name}: native file is not full FP32")
        arrays.append(np.fromfile(lp,dtype="<f4").reshape(len(POSITIONS),VOCAB))
        receipt_hashes[name]=sha(rp)
    report=evidence(*arrays,"candidate",shape_policy,"native causal-score Program, same resident target, three fresh cases")
    report.update({"native_build":pin,"projection_signature":signature,"completion_sha256":sha(completion),
                   "native_receipts_sha256":receipt_hashes})
    return report


def cli() -> int:
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="action",required=True)
    request=sub.add_parser("native-request")
    check=sub.add_parser("native-check")
    for p in (request,check):
        for opt in ("native-build","exporter","out"):
            p.add_argument("--"+opt,type=Path,required=True)
        p.add_argument("--signature",required=True)
    check.add_argument("--raw",type=Path,required=True)
    args=ap.parse_args()
    try:
        pin=read_json(args.native_build)
        validate_native_build(pin)
        demand(not args.exporter.is_symlink() and sha(args.exporter)==pin["exporter_sha256"],"unexpected native exporter bytes")
        if args.action=="native-request":
            write_json(args.out,request_for(pin,args.signature))
        else:
            write_json(args.out,native_proof(args.raw,pin,args.signature,"exact"))
        return 0
    except (OSError,ValueError) as exc:
        print(f"BLOCKED: {exc}")
        return 1


if __name__=="__main__":
    raise SystemExit(cli())
