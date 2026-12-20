"""One native process, binding and failure-path tests using a synthetic exporter only."""
from __future__ import annotations

from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import numpy as np

import test_muse_dense_quality as synthetic
import dense_quality_gate as gate
import infernix_dense_batch as batch


class Batch(unittest.TestCase):
    def setUp(self):
        synthetic.Capture.setUp(self)
        shim=patch.multiple(batch,VOCAB=gate.VOCAB,SEMANTICS=gate.SEMANTICS)
        shim.start()
        self.addCleanup(shim.stop)
        self.exporter=self.path/"native.exe"
        self.exporter.write_bytes(b"synthetic native build for CPU fixtures")
        self.artifact=self.path/"target.infernix"
        self.artifact.write_bytes(b"synthetic artifact; not a model")
        self.manifest=self.path/"audited.json"
        self.manifest.write_bytes(b'{"synthetic":true}')
        self.pin={"exporter_sha256":gate.sha(self.exporter),"artifact_container_id":"a"*32,
                  "variant":"block-mlp","backend":"cuda","compute_capability":120,"cuda_device":"Synthetic GPU",
                  "prefill_chunk":32,"prefill_attention_backend":"serial-kv-bf16"}
        self.plan["native_build"]=self.pin
        self.plan["roles"]["candidate"]["weights_manifest_sha256"]=gate.sha(self.manifest)
        self.plan["roles"]["candidate"]["route"]="muse.nvfp4.text.sm120a-blockscale-static-mlp-mma.v1"
        self.reseal()
        self.work=self.path/"capture"

    def reseal(self):
        self.plan_file.unlink(missing_ok=True)
        gate.write_json(self.plan_file,self.plan)
        self.digest=gate.sha(self.plan_file)

    @property
    def source(self):
        return self.plan["roles"]["candidate"]["source_revision"]

    def launch(self):
        return batch.capture(self.plan_file,self.digest,self.exporter,self.artifact,self.manifest,self.source,self.work,60)

    def emit(self, command, **_):
        self.assertEqual(len(command),6)
        self.assertEqual(command[1],"--batch")
        req=gate.read_json(Path(command[3]))
        raw=Path(command[4])
        raw.mkdir(exist_ok=False)
        summary_binding={k:v for k,v in req.items() if k not in ("schema","cases")}
        summary_binding["projection_variant"]=command[-1]
        names=[]
        rows=0
        for i,c in enumerate(req["cases"]):
            name=c["name"]
            names.append(name)
            n=len(c["query_positions"])
            rows+=n
            arr=np.zeros((n,gate.VOCAB),dtype="<f4")
            arr[:,0]=float(i)
            arr.tofile(raw/(name+".f32"))
            gate.write_json(raw/(name+".receipt.json"),{
                "case":name,"ordinal":i,"token_ids":c["token_ids"],"query_positions":c["query_positions"],
                "prompt_token_count":len(c["token_ids"]),"full_rows":n,"architecture":gate.SEMANTICS["architecture"],
                "score_stage":"post_softcap_logits","dtype":"f32_le","absolute_raw_ids":True,"local_window":2048,
                "max_context":4096,"vocab_size":gate.VOCAB,"scoring_seconds":.1,"case_wall_seconds":.12,
                **summary_binding,**batch.components(command[-1]),
            })
        gate.write_json(raw/"batch.receipt.json",{
            "schema":batch.COMPLETE,"status":"complete","cases":names,"full_rows":rows,"resident_model_loads":1,
            "startup_seconds":1.0,"wall_seconds":5.0,**summary_binding,
        })
        return subprocess.CompletedProcess(command,0)

    def corrupt(self, which, mut):
        def fn(cmd,**kwargs):
            result=self.emit(cmd,**kwargs)
            path=Path(cmd[4])/which
            item=gate.read_json(path)
            mut(item)
            path.unlink()
            gate.write_json(path,item)
            return result
        return fn

    def test_one_process_for_all_cases_no_overwrite(self):
        with patch.object(batch.subprocess,"run",side_effect=self.emit) as proc:
            r=self.launch()
            self.assertEqual(proc.call_count,1)
            self.assertFalse(r["quality_pass"])
            with self.assertRaises(FileExistsError):
                self.launch()
            self.assertEqual(proc.call_count,1)
        side=gate.read_json(self.work/"candidate.json")
        self.assertEqual(side["native_build"],self.pin)
        self.assertEqual(side["rows"],gate.validate_plan(self.plan))
        self.assertEqual(side["logits_sha256"],gate.sha(self.work/"candidate.f32"))

    def test_changed_exporter_refused_before_start(self):
        self.exporter.write_bytes(b"stale binary")
        with patch.object(batch.subprocess,"run") as proc, self.assertRaisesRegex(gate.ContractError,"binary"):
            self.launch()
        self.assertFalse(proc.called)
        self.assertFalse(self.work.exists())

    def test_verified_artifact_receipt_changed(self):
        self.manifest.write_bytes(b"wrong artifact")
        with patch.object(batch.subprocess,"run") as proc, self.assertRaisesRegex(gate.ContractError,"verified artifact"):
            self.launch()
        self.assertFalse(proc.called)

    def test_wrong_actual_attention_or_raw_tokens_refused(self):
        for idx,(key,val) in enumerate((("prefill_attention_backend","wrong"),("token_ids",[1,2,3]),
                                         ("mlp_projection",batch.SCALAR_MLP),("query_positions",[1,2,3]))):
            self.work=self.path/("corrupt-"+str(idx))
            ref=self.plan["cases"][0]["case"]+".receipt.json"
            with patch.object(batch.subprocess,"run",side_effect=self.corrupt(ref,lambda j:j.update({key:val}))):
                with self.assertRaisesRegex(gate.ContractError,key):
                    self.launch()
            self.assertFalse((self.work/"candidate.json").exists())

    def test_missing_completion_or_process_failure_blocks(self):
        def partial(cmd,**kwargs):
            self.emit(cmd,**kwargs)
            (Path(cmd[4])/"batch.receipt.json").unlink()
            return subprocess.CompletedProcess(cmd,0)
        with patch.object(batch.subprocess,"run",side_effect=partial),self.assertRaises(FileNotFoundError):
            self.launch()
        self.assertFalse((self.work/"candidate.json").exists())
        self.work=self.path/"failure"
        with patch.object(batch.subprocess,"run",return_value=subprocess.CompletedProcess([],4)):
            with self.assertRaisesRegex(gate.ContractError,"exit 4"):
                self.launch()
        self.assertFalse((self.work/"candidate.json").exists())

    def test_unpinned_plan_refused(self):
        self.plan.pop("native_build")
        self.reseal()
        with patch.object(batch.subprocess,"run") as proc, self.assertRaisesRegex(gate.ContractError,"native_build"):
            self.launch()
        self.assertFalse(proc.called)


if __name__=="__main__":
    unittest.main()
