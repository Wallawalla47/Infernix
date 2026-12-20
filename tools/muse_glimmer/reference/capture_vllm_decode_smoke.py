"""Standalone pinned vLLM one-real-decode raw-logit smoke. Not a quality capture."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

import numpy as np

if __package__:
    from .capture_dense_reference import (SMOKE_IDS, VLLM_REV, check_mlp_kernels, check_snapshot,
        exact_checkout, list_mlp_kernels, observable_provenance, reconstruct, vllm_rows)
    from .dense_quality_gate import (BOS, CAP, CONTEXT, VOCAB, ContractError, demand,
        forward_kl, ids_sha, log_softmax, read_json, write_json)
else:
    from capture_dense_reference import (SMOKE_IDS, VLLM_REV, check_mlp_kernels, check_snapshot,
        exact_checkout, list_mlp_kernels, observable_provenance, reconstruct, vllm_rows)
    from dense_quality_gate import (BOS, CAP, CONTEXT, VOCAB, ContractError, demand,
        forward_kl, ids_sha, log_softmax, read_json, write_json)

SCHEMA = "muse-vllm-one-real-decode-smoke.v1"
RUNNER = "vllm.v1.worker.gpu.model_runner.GPUModelRunner"
SAMPLER = "vllm.v1.worker.gpu.sample.sampler.Sampler"
TRACE = "vllm.v1.worker.gpu.sample.trace_replay.TraceReplayState"
STATES = ("prefill_anchor_a","decode_after_anchor_a","prefill_anchor_b","decode_after_anchor_b",
          "prefill_terminal_control","decode_terminal_control")
MAX_PREFIX = CONTEXT-2


def known_text_prefix(value: Any, maximum: int = MAX_PREFIX) -> list[int]:
    demand(isinstance(value,list) and 1 <= len(value) <= maximum and value[0] == BOS and
           all(type(i) is int and 0 <= i < VOCAB for i in value) and value.count(BOS) == 1 and
           not any(x in (200091,200092) for x in value),
           "need an exact raw text prefix with one BOS and two free output positions")
    return list(value)


def qualified_class(o: Any) -> str:
    return type(o).__module__+"."+type(o).__name__


def worker_metadata(worker: Any) -> dict:
    """Metadata-only callback sent via the pinned public collective_rpc API."""
    r=worker.model_runner
    s=r.sampler
    return {"runner":qualified_class(r),"sampler":qualified_class(s),
            "trace_state":qualified_class(s.trace_replay_state),
            "decode_query_len":r.decode_query_len,"vocab_size":r.vocab_size,"max_num_reqs":r.max_num_reqs,
            "device_type":r.device.type,"activation_dtype":str(r.dtype),"kv_dtype":str(r.kv_cache_dtype),
            "logprobs_mode":s.logprobs_mode,"speculator_absent":r.speculator is None,
            "uses_flashinfer_sampler":s.use_flashinfer}


def audit_engine(engine: Any, required_batch: int) -> dict:
    cfg=engine.llm_engine.vllm_config
    mc,sc,pc,cc=cfg.model_config,cfg.scheduler_config,cfg.parallel_config,cfg.cache_config
    demand(mc.enable_trace_replay is True and mc.logprobs_mode=="raw_logits" and mc.max_logprobs==-1
           and mc.enforce_eager and not mc.logits_processors and mc.max_model_len==CONTEXT,
           "engine did not resolve eager full raw-logit trace replay")
    demand(cfg.speculative_config is None and sc.max_num_seqs==1 and sc.max_num_batched_tokens==required_batch
           and pc.tensor_parallel_size==pc.pipeline_parallel_size==pc.data_parallel_size==1
           and cc.enable_prefix_caching is False,
           "decode smoke requires exactly one request/worker, no speculation and no prefix cache")
    workers=engine.collective_rpc(worker_metadata,timeout=20)
    expected={"runner":RUNNER,"sampler":SAMPLER,"trace_state":TRACE,"decode_query_len":1,
              "vocab_size":VOCAB,"max_num_reqs":1,"device_type":"cuda","activation_dtype":"torch.bfloat16",
              "kv_dtype":"torch.bfloat16","logprobs_mode":"raw_logits","speculator_absent":True,
              "uses_flashinfer_sampler":False}
    demand(len(workers)==1 and workers[0]==expected,"worker did not attest actual BF16 one-token decode trace path")
    return {"worker":workers[0],"batch_tokens":required_batch,"tp":1,"pp":1,"dp":1,
            "prefix_cache":False,"speculation":False,"enforce_eager":True,"model_context":CONTEXT}


def replay(engine: Any, params: Callable, prefix: list[int], forced: tuple[int,int]) -> tuple[np.ndarray, list[int]]:
    args=params(n=1, temperature=0.0, max_tokens=2, logprobs=-1, prompt_logprobs=None,
                detokenize=False, flat_logprobs=False, ignore_eos=True, trace_decode_token_ids=list(forced))
    results=engine.generate([{"prompt_token_ids":list(prefix)}],args,use_tqdm=False)
    demand(len(results)==1,"expected one output request")
    request=results[0]
    demand(list(request.prompt_token_ids)==prefix and request.finished and getattr(request,"num_cached_tokens",0) in (0,None),
           "trace runner changed the raw prefix, returned incomplete output, or reused cached tokens")
    demand(len(request.outputs)==1,"trace runner completed more than one sequence")
    completion=request.outputs[0]
    actual=list(completion.token_ids)
    demand(actual==list(forced) and completion.finish_reason=="length",
           "trace outputs did not commit exactly the two requested forced token IDs")
    packed=completion.logprobs
    demand(packed is not None and len(packed)==2,"trace needs both raw prefill and real decode rows")
    return np.stack([reconstruct(r) for r in packed]),actual


def row_diff(a: np.ndarray,b: np.ndarray) -> dict:
    return {"unequal_words":int(np.count_nonzero(a.view("<u4")!=b.view("<u4"))),
            "max_abs_logit_delta":float(np.max(np.abs(a.astype(np.float64)-b)))}


def diag(a: np.ndarray,b: np.ndarray) -> dict:
    p,q=log_softmax(a),log_softmax(b)
    return {**row_diff(a,b),"kl_decode_to_cold":forward_kl(*p,*q),
            "kl_cold_to_decode":forward_kl(*q,*p),"same_lowest_id_top1":int(np.argmax(a))==int(np.argmax(b))}


def validate_forced_ids(ids: tuple[int,...]) -> None:
    demand(all(type(i) is int and 0<=i<BOS for i in ids) and len(ids)==len(set(ids))==4,
           "need four distinct ordinary (non-special) trace token IDs")


def run_probe(engine: Any, params: Callable, prefix: list[int], anchor_a: int, anchor_b: int,
              terminal: int, terminal_control: int, *, cold_control: bool=False) -> tuple[dict,np.ndarray]:
    validate_forced_ids((anchor_a,anchor_b,terminal,terminal_control))
    prefix=known_text_prefix(prefix)
    a,actual_a=replay(engine,params,prefix,(anchor_a,terminal))
    b,actual_b=replay(engine,params,prefix,(anchor_b,terminal))
    c,actual_c=replay(engine,params,prefix,(anchor_a,terminal_control))
    p_ab=row_diff(a[0],b[0])
    p_ac=row_diff(a[0],c[0])
    d_ab=row_diff(a[1],b[1])
    d_ac=row_diff(a[1],c[1])
    demand(p_ab["unequal_words"]==p_ac["unequal_words"]==0,
           "same raw prefix produced different prefill words before trace insertion")
    anchor_delta=a[1].astype(np.float64)-b[1]
    d_ab["logit_delta_span"]=float(np.ptp(anchor_delta))
    demand(d_ab["unequal_words"]>0 and d_ab["logit_delta_span"]>0,
           "changed first committed token did not change the real decode distribution")
    demand(d_ac["unequal_words"]==0,"second forced token leaked into logits that precede its insertion")
    kinds=list(STATES)
    arrays=[*a,*b,*c]
    report={"schema":SCHEMA,"status":"diagnostic-pass","quality_pass":False,"score_stage":"raw_post_softcap_logits",
            "prompt_token_ids":prefix,"prompt_ids_sha256":ids_sha(prefix),"vocab_size":VOCAB,
            "prefill_query_index":len(prefix)-1,"real_decode_query_index":len(prefix),
            "forced_and_emitted":[actual_a,actual_b,actual_c],
            "prefill_anchor_control":p_ab,"prefill_terminal_control":p_ac,
            "decode_anchor_control":d_ab,"decode_terminal_control":d_ac,
            "transport":"little-endian IEEE FP32, complete raw token-ID order"}
    if cold_control:
        cold=params(n=1,temperature=0.0,max_tokens=1,logprobs=-1,prompt_logprobs=None,
                    detokenize=False,flat_logprobs=False)
        comparisons={}
        for label,anchor,decode in (("a",anchor_a,a[1]),("b",anchor_b,b[1])):
            full=prefix+[anchor]
            rows=list(vllm_rows(engine,cold,full,[len(full)]))
            demand(len(rows)==1,"missing independently requested cold-prefill row")
            comparisons[label]=diag(decode,rows[0])
            kinds.append("cold_prefill_with_anchor_"+label)
            arrays.append(rows[0])
        report["cold_prefill_diagnostic_only"]=comparisons
    report["row_order"]=kinds
    matrix=np.asarray(arrays,dtype="<f4",order="C")
    demand(matrix.shape==(len(kinds),VOCAB) and np.isfinite(matrix).all() and (np.abs(matrix)<=CAP).all(),
           "trace transport did not preserve the complete finite raw-softcap vocabulary")
    return report,matrix


def main(argv: list[str] | None=None) -> int:
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("model","receipt","engine-checkout","out"):
        p.add_argument("--"+x,type=Path,required=True)
    p.add_argument("--prefix",type=Path,help="JSON raw ID array with BOS; omit for the fixed short smoke")
    p.add_argument("--anchor-a",type=int,default=771)
    p.add_argument("--anchor-b",type=int,default=1977)
    p.add_argument("--terminal",type=int,default=310)
    p.add_argument("--terminal-control",type=int,default=550)
    p.add_argument("--batch-tokens",type=int,default=512)
    p.add_argument("--gpu-memory-utilization",type=float,default=.72)
    p.add_argument("--cold-prefill-control",action="store_true")
    a=p.parse_args(argv)
    try:
        demand(a.out.suffix==".json" and not a.out.exists() and not a.out.with_suffix(".f32").exists(),
               "new decode-only .json and sibling .f32 required")
        demand(os.environ.get("VLLM_USE_FLASHINFER_SAMPLER")=="0","use this diagnostic with VLLM_USE_FLASHINFER_SAMPLER=0")
        demand(128<=a.batch_tokens<=CONTEXT and .56<=a.gpu_memory_utilization<=.9,"bad engine profiling bounds")
        validate_forced_ids((a.anchor_a,a.anchor_b,a.terminal,a.terminal_control))
        demand(a.prefix is None or a.prefix.stat().st_size <= (1<<20),"raw prefix fixture is oversized")
        # The prefill and optional cold prefill plus anchor must fit a single scheduler chunk.
        prefix=known_text_prefix(read_json(a.prefix) if a.prefix else SMOKE_IDS[:-1],
                                 min(a.batch_tokens-1,MAX_PREFIX))
        model=a.model.resolve(strict=True)
        pin,source_hash=check_snapshot(model,a.receipt,"nvfp4")
        provenance=observable_provenance("external",pin,source_hash)
        import torch
        import vllm
        exact_checkout(vllm,a.engine_checkout,VLLM_REV)
        demand(torch.cuda.is_available() and torch.cuda.get_device_capability(0)==(12,0),
               "pinned Muse NVFP4 decode smoke requires SM120a")
        engine=vllm.LLM(model=str(model),tokenizer=str(model),language_model_only=True,
                        tensor_parallel_size=1,pipeline_parallel_size=1,max_num_seqs=1,
                        dtype="bfloat16",max_model_len=CONTEXT,max_num_batched_tokens=a.batch_tokens,
                        logprobs_mode="raw_logits",max_logprobs=-1,enable_trace_replay=True,
                        enable_prefix_caching=False,enforce_eager=True,kv_cache_dtype="auto",
                        gpu_memory_utilization=a.gpu_memory_utilization,trust_remote_code=False,
                        kernel_config={"linear_backend_per_quant":{"nvfp4_w4a4":"cutlass","nvfp4_w4a16":"marlin"}})
        actual=audit_engine(engine,a.batch_tokens)
        names=engine.apply_model(list_mlp_kernels)
        demand(len(names)==1,"expected a single GPU model worker")
        check_mlp_kernels(names[0],exact_backend="CutlassNvFp4LinearKernel")
        report,matrix=run_probe(engine,vllm.SamplingParams,prefix,a.anchor_a,a.anchor_b,a.terminal,a.terminal_control,
                                cold_control=a.cold_prefill_control)
        _,latest=check_snapshot(model,a.receipt,"nvfp4",hash_metadata=False)
        demand(latest==source_hash,"verified official source receipt changed during diagnostic")
        binary=a.out.with_suffix(".f32")
        words=matrix.tobytes()
        report.update({"provenance":provenance,"observed_runtime":actual,"required_mlp_kernel":"CutlassNvFp4LinearKernel",
                       "observed_mlp_kernel_count":len(names[0]),"engine_version":vllm.__version__,
                       "torch_version":str(torch.__version__),"cuda_device":torch.cuda.get_device_name(0),
                       "logits_file":binary.name,"logits_sha256":hashlib.sha256(words).hexdigest()})
        with binary.open("xb") as f:
            f.write(words)
        write_json(a.out,report)
        return 0
    except (ContractError,OSError,ValueError,subprocess.CalledProcessError,AttributeError,TimeoutError) as exc:
        print(f"BLOCKED: {exc}",file=sys.stderr)
        return 1


if __name__=="__main__":
    raise SystemExit(main())
