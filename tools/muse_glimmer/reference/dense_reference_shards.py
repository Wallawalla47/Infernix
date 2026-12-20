"""Case-atomic reference captures, preserving the frozen dense quality contract."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Callable

import numpy as np

if __package__:
    from .dense_quality_gate import (CAP,CAPTURE_SCHEMA,SEMANTICS,VOCAB,demand,exact_json,
                                    is_sha,read_json,sha,validate_plan,write_json)
else:
    from dense_quality_gate import (CAP,CAPTURE_SCHEMA,SEMANTICS,VOCAB,demand,exact_json,
                                   is_sha,read_json,sha,validate_plan,write_json)

SHARD = "muse-dense-reference-case.v1"
FORMAT = "le-f32-row-major-all-vocab"


def load_plan(file: Path, expected: str) -> dict:
    demand(is_sha(expected) and sha(file)==expected,"missing or changed preregistered plan digest")
    plan=read_json(file)
    demand(sha(file)==expected,"plan changed while reading")
    validate_plan(plan)
    return plan


class Shards:
    def __init__(self, directory: Path, plan: dict, plan_sha: str, role: str):
        demand(role in ("external","gold"), "only independent reference roles use this case transport")
        demand(is_sha(plan_sha), "missing frozen plan digest")
        self.root,self.plan,self.digest,self.role=directory,plan,plan_sha,role
        self.provenance=plan["roles"][role]
        self.cases=plan["cases"]
        self.rows=validate_plan(plan)
        self.rows_for={c["case"]:[] for c in self.cases}
        for row in self.rows:
            self.rows_for[row["case"]].append(row)
        self.names={c["case"]:f"{i:03d}-{c['case']}" for i,c in enumerate(self.cases)}
        demand(not directory.is_symlink(),"shard directory cannot be a symbolic link")

    def _base(self, case: str) -> dict:
        return {"schema":SHARD,"role":self.role,"plan_sha256":self.digest,"semantics":SEMANTICS,
                "provenance":self.provenance,"format":FORMAT,"case":case,"rows":self.rows_for[case],
                "logits_file":"logits.f32"}

    def _manifest(self, case: str) -> tuple[Path,dict]:
        path=self.root/self.names[case]
        demand(path.is_dir() and not path.is_symlink(),f"{case}: missing or redirected committed shard")
        meta,binary=path/"receipt.json",path/"logits.f32"
        demand(not meta.is_symlink() and not binary.is_symlink(),f"{case}: redirected shard component")
        data=read_json(meta)
        demand(isinstance(data,dict) and all(exact_json(data.get(k),v) for k,v in self._base(case).items()),
               f"{case}: shard manifest has wrong role, plan, case, IDs, stage or row alignment")
        demand(is_sha(data.get("logits_sha256")) and binary.stat().st_size==len(self.rows_for[case])*VOCAB*4,
               f"{case}: incomplete or sparse dense shard")
        demand(isinstance(data.get("execution_identity"),dict) and data["execution_identity"],
               f"{case}: missing route/build/runtime identity")
        elapsed=data.get("capture_seconds")
        demand(type(elapsed) in (int,float) and math.isfinite(elapsed) and elapsed>=0,
               f"{case}: malformed capture duration")
        return binary,data

    def inspect(self, *, hash_files: bool=True) -> tuple[list[str],dict | None]:
        if not self.root.exists():
            return [],None
        names=set(self.names.values())
        demand(all(p.name in names or (p.name.startswith(".partial-") and p.is_dir() and not p.is_symlink())
                   for p in self.root.iterdir()),"unexpected file in case directory")
        present=[]
        identity=None
        for c,target in self.names.items():
            if not (self.root/target).exists() and not (self.root/target).is_symlink():
                continue
            binary,m=self._manifest(c)
            if hash_files:
                demand(sha(binary)==m["logits_sha256"],f"{c}: committed shard digest differs")
            if identity is None:
                identity=m["execution_identity"]
            else:
                demand(exact_json(m["execution_identity"],identity),f"{c}: different numerical runtime/engine settings")
            present.append(c)
        return present,identity

    def pending(self, cases: list[str], limit: int) -> tuple[list[dict],dict | None]:
        demand(1<=limit<=len(self.cases),"case limit outside frozen suite")
        demand(len(set(cases))==len(cases) and set(cases)<=set(self.names),"duplicate or unknown frozen case name")
        complete,identity=self.inspect()
        remaining=[c for c in self.cases if c["case"] not in complete and (not cases or c["case"] in cases)]
        return remaining[:limit],identity

    def capture(self, chosen: list[dict], prior: dict | None, execution_identity: dict, score: Callable,
                validate_logits: Callable, *, recheck: Callable) -> None:
        demand(prior is None or exact_json(prior,execution_identity),
               "route/build/runtime changed since previous shard; no capture mixed across leases")
        self.root.mkdir(exist_ok=True)
        for c in chosen:
            name=c["case"]
            final=self.root/self.names[name]
            demand(not final.exists() and not final.is_symlink(),f"{name}: refusing to replace a committed shard")
            start=time.perf_counter()
            with tempfile.TemporaryDirectory(dir=self.root,prefix=".partial-") as tmp:
                stage=Path(tmp)
                digest=hashlib.sha256()
                targets=list(c["teacher_indices"])
                with (stage/"logits.f32").open("xb") as out:
                    actual=score(list(c["ids"]),targets)
                    for row,_ in zip(actual,targets,strict=True):
                        bits=validate_logits(np.asarray(row)[None,:],1).tobytes()
                        demand(len(bits)==VOCAB*4,f"{name}: transport is not full FP32")
                        out.write(bits)
                        digest.update(bits)
                    out.flush()
                    os.fsync(out.fileno())
                # Check source identity again before making any completed shard visible.
                recheck()
                elapsed=time.perf_counter()-start
                write_json(stage/"receipt.json",{**self._base(name),"logits_sha256":digest.hexdigest(),
                            "execution_identity":execution_identity,"capture_seconds":elapsed})
                # All in-flight files live in an uncommitted sibling; create a visible complete case at once.
                stage.rename(final)
            print(f"committed {name}: {len(targets)} dense rows in {elapsed:.2f}s",file=sys.stderr,flush=True)

    def assemble(self, out: Path) -> None:
        final=out.with_suffix(".f32")
        demand(out.suffix==".json" and not out.exists() and not final.exists(),
               "assembly requires a new JSON sidecar and .f32")
        present,identity=self.inspect(hash_files=False)
        missing=[c for c in self.names if c not in present]
        demand(not missing,"cannot assemble missing cases: "+", ".join(missing))
        total=hashlib.sha256()
        receipts=[]
        raw_created=False
        meta_created=False
        try:
            with final.open("xb") as dest:
                raw_created=True
                for case in self.names:
                    source,m=self._manifest(case)
                    demand(exact_json(m["execution_identity"],identity),f"{case}: execution identity changed")
                    h=hashlib.sha256()
                    count=0
                    with source.open("rb") as stream:
                        while block:=stream.read(1<<20):
                            values=np.frombuffer(block,dtype="<f4")
                            demand(bool(np.isfinite(values).all()) and bool((np.abs(values)<=CAP).all()),
                                   f"{case}: shard is not finite post-softcap data")
                            count+=len(block)
                            dest.write(block)
                            h.update(block)
                            total.update(block)
                    demand(count==len(self.rows_for[case])*VOCAB*4 and h.hexdigest()==m["logits_sha256"],
                           f"{case}: shard length or digest changed during assembly")
                    receipts.append({"case":case,"sha256":m["logits_sha256"],"capture_seconds":m["capture_seconds"],
                                     "receipt_sha256":sha(source.with_name("receipt.json"))})
            # No quality sidecar until every frozen case was assembled in the original order.
            import json
            with out.open("x",encoding="utf-8",newline="\n") as side:
                meta_created=True
                json.dump({"schema":CAPTURE_SCHEMA,"role":self.role,"plan_sha256":self.digest,"semantics":SEMANTICS,
                           "provenance":self.provenance,"format":FORMAT,"rows":self.rows,"logits_file":final.name,
                           "logits_sha256":total.hexdigest(),"observed_execution":identity,"assembled_cases":receipts},
                          side,sort_keys=True,indent=2,allow_nan=False)
                side.write("\n")
        except BaseException:
            if raw_created:
                final.unlink(missing_ok=True)
            if meta_created:
                out.unlink(missing_ok=True)
            raise
