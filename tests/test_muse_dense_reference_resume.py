"""CPU fixtures for case-atomic resume and frozen dense assembly."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"/"muse_glimmer"/"reference"))
import capture_dense_reference as capture
import dense_quality_gate as gate
import dense_reference_shards as resume


class Resume(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp=Path(temp.name)
        sem={**gate.SEMANTICS,"vocab_size":7,"bos_id":6}
        for module,values in ((gate,dict(VOCAB=7,BOS=6,SEMANTICS=sem)),
                              (resume,dict(VOCAB=7,SEMANTICS=sem)),(capture,dict(VOCAB=7))):
            shim=patch.multiple(module,**values)
            shim.start()
            self.addCleanup(shim.stop)
        roles={}
        roles["external"]=capture.observable_provenance("external",{"repo":gate.RELEASE["nvfp4"][0],"revision":gate.NVFP4_REV},"b"*64)
        roles["gold"]=capture.observable_provenance("gold",{"repo":gate.RELEASE["bf16"][0],"revision":gate.BF16_REV},"c"*64)
        roles["candidate"]=dict(roles["external"],engine="infernix",source_revision="a"*40,route="synthetic")
        cases=[]
        for i in range(12):
            n=(32 if i<8 else 2061)+i
            ids=[6]+[(i+k)%6 for k in range(n-1)]
            positions=list(range(1,9))
            if i>=8:
                positions += [2048,2049,2050]
            cases.append({"case":f"case-{i}","domain":f"domain-{i%7}","ids":ids,"ids_sha256":gate.ids_sha(ids),
                          "teacher_indices":positions,"stratum":"short" if i<8 else "window-crossing"})
        self.plan={"schema":gate.PLAN_SCHEMA,"roles":roles,"semantics":sem,"purpose":"held-out-quality-not-tuning",
                   "cases":cases,"safety_margins":dict.fromkeys(gate.HARM,0.0),"bootstrap_draws":2000,
                   "bootstrap_seed":45,"familywise_alpha":.05}
        self.file=self.tmp/"plan.json"
        gate.write_json(self.file,self.plan)
        self.digest=gate.sha(self.file)
        self.directory=self.tmp/"shards"
        self.run=resume.Shards(self.directory,self.plan,self.digest,"external")
        self.identity={"backend":"test-native-w4a4","engine_revision":"test","prefix_cache":False}

    def score(self, ids, target):
        for t in target:
            yield np.arange(gate.VOCAB,dtype="<f4") / 4 + (ids[1] + t%5)/8

    def take(self, *, count=None, named=None):
        cases,prior=self.run.pending(named or [],count or len(self.plan["cases"]))
        self.run.capture(cases,prior,self.identity,self.score,capture.validate_logits,recheck=lambda:None)

    def test_atomic_resume_preserves_completed_cases_and_assembles_in_plan_order(self):
        wanted,prior=self.run.pending([],4)
        seen=0
        def partial(ids,t):
            nonlocal seen
            seen+=1
            if seen==2:
                yield next(self.score(ids,t))
                raise RuntimeError("simulated lease expiration")
            yield from self.score(ids,t)
        with self.assertRaises(RuntimeError):
            self.run.capture(wanted,prior,self.identity,partial,capture.validate_logits,recheck=lambda:None)
        self.assertEqual(self.run.inspect()[0],["case-0"])
        stale=self.directory/".partial-interrupted"
        stale.mkdir()
        (stale/"logits.f32").write_bytes(b"hard-killed partial file")
        self.take(named=["case-10","case-8"])
        self.take(count=4)
        self.take()
        out=self.tmp/"reference.json"
        self.run.assemble(out)
        meta,rows=gate.open_capture(out,"external",self.plan,self.digest,gate.validate_plan(self.plan))
        expected=np.stack([r for c in self.plan["cases"] for r in self.score(c["ids"],c["teacher_indices"])])
        np.testing.assert_array_equal(rows,expected)
        self.assertEqual([c["case"] for c in meta["assembled_cases"]],[c["case"] for c in self.plan["cases"]])
        with self.assertRaisesRegex(gate.ContractError,"new JSON"):
            self.run.assemble(out)

    def test_missing_and_tampered_case_fail_closed(self):
        self.take(count=1)
        final=self.tmp/"out.json"
        with self.assertRaisesRegex(gate.ContractError,"missing cases"):
            self.run.assemble(final)
        self.assertFalse(final.exists())
        bad=self.directory/"000-case-0"/"logits.f32"
        with bad.open("r+b") as f:
            f.write(np.array([1.125],dtype="<f4").tobytes())
        with self.assertRaisesRegex(gate.ContractError,"digest"):
            self.run.inspect()

    def test_different_runtime_or_role_does_not_mix(self):
        self.take(count=1)
        chosen,prior=self.run.pending([],1)
        with self.assertRaisesRegex(gate.ContractError,"changed since previous"):
            self.run.capture(chosen,prior,{**self.identity,"backend":"wrong"},
                             self.score,capture.validate_logits,recheck=lambda:None)
        self.assertEqual(self.run.inspect()[0],["case-0"])
        other=resume.Shards(self.directory,self.plan,self.digest,"gold")
        with self.assertRaisesRegex(gate.ContractError,"wrong role"):
            other.inspect()

    def test_source_recheck_failure_leaves_no_committed_case(self):
        chosen,prior=self.run.pending([],1)
        def changed():
            raise gate.ContractError("changed source")
        with self.assertRaisesRegex(gate.ContractError,"changed source"):
            self.run.capture(chosen,prior,self.identity,self.score,capture.validate_logits,recheck=changed)
        self.assertEqual(self.run.inspect()[0],[])

    def test_warm_profile_refused_before_engine_start(self):
        model=self.tmp/"model"
        model.mkdir()
        cmd=["capture","--role","external","--model",str(model),"--receipt",str(model/"source"),
             "--prefix-cache","--engine-checkout",str(model),"--shard-dir",str(self.directory)]
        with patch.object(capture,"check_snapshot",return_value=({"repo":"test","revision":"0"*40},"b"*64)), \
             patch.object(capture,"make_vllm") as make:
            self.assertEqual(capture.main(cmd),1)
        self.assertFalse(make.called)


if __name__=="__main__":
    unittest.main()
