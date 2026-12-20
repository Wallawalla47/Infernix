"""CPU-only tests. No model runner, weights, or GPU required."""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools/muse_glimmer/reference"))
import dense_quality_gate as gate
import dense_quality_suite as suite


class Math(unittest.TestCase):
    def test_exact_and_lowest_id_ties(self):
        a=np.array([1.0,1.0,-1.0])
        b=np.array([0.9,1.0,-1.0])
        identical=gate.compare_row(a,a,a,2)
        self.assertEqual(identical["gold_to_candidate_kl_nats"],0)
        self.assertEqual(identical["candidate_top1_vs_gold"],1)
        self.assertEqual(identical["gold_teacher_top1"],0)
        results=gate.compare_row(a,a,b,2)
        self.assertEqual(results["candidate_top1_vs_gold"],0)
        self.assertEqual(results["candidate_in_gold_top_ties"],1)
        self.assertGreater(results["gold_to_candidate_kl_nats"],0)

    def test_known_entropy_kl_direction_and_perplexity(self):
        gold=np.log([.75,.25])
        reference=np.log([.5,.5])
        candidate=np.log([.25,.75])
        r=gate.compare_row(gold,reference,candidate,1)
        self.assertAlmostEqual(r["gold_to_external_kl_nats"],.75*math.log(1.5)+.25*math.log(.5))
        self.assertAlmostEqual(r["gold_to_candidate_kl_nats"],.5*math.log(3.0))
        self.assertAlmostEqual(r["external_to_candidate_kl_nats"],.5*math.log(2)+.5*math.log(2/3))
        self.assertAlmostEqual(r["candidate_to_external_kl_nats"],.25*math.log(.5)+.75*math.log(1.5))
        self.assertAlmostEqual(math.exp(r["gold_teacher_nll_nats"]),4.0)
        self.assertAlmostEqual(math.exp(r["external_teacher_nll_nats"]),2.0)
        self.assertAlmostEqual(math.exp(r["candidate_teacher_nll_nats"]),4/3)
        self.assertGreater(r["gold_to_candidate_kl_nats"],r["gold_to_external_kl_nats"],
                           "better teacher PPL alone must not imply better distribution")

    def test_large_error_and_offsets(self):
        a=np.array([1e8,-1e8,0])
        b=np.array([-1e8,1e8,0])
        r=gate.compare_row(a,b,a,1,validate_cap=False)
        self.assertEqual(r["gold_to_external_kl_nats"],2e8)
        self.assertEqual(r["external_teacher_nll_nats"],0)
        self.assertEqual(r["gold_teacher_nll_nats"],2e8)
        x=np.array([-.3,.2,1.1])
        np.testing.assert_allclose(gate.log_softmax(x)[0],gate.log_softmax(x+1e4)[0],rtol=0,atol=2e-12)
        self.assertAlmostEqual(float(gate.log_softmax(x)[1].sum()),1.0)

    def test_softcap_requires_declared_stage_and_finite_support(self):
        raw=np.asarray([-1e6,20,1e6],dtype=np.float32)
        capped=gate.CAP*np.tanh(raw*gate.GAIN/gate.CAP)
        r=gate.compare_row(capped,capped,capped,1)
        self.assertEqual(r["gold_to_candidate_kl_nats"],0)
        for bad in (raw,np.array([0,1,np.inf]),np.array([0,1,np.nan])):
            with self.assertRaisesRegex(gate.ContractError,"softcapped"):
                gate.compare_row(capped,bad,capped,1)
        bad=copy.deepcopy(gate.SEMANTICS)
        bad["logit_stage"]="pre-softcap"
        with self.assertRaisesRegex(gate.ContractError,"score stage"):
            gate.matches_semantics(bad)

    def test_tiny_variation_has_nonnegative_nonzero_kl(self):
        a=np.asarray([-.25,.25,0])
        b=a+np.asarray([0,6e-12,0])
        p,p_prob=gate.log_softmax(a)
        q,q_prob=gate.log_softmax(b)
        self.assertGreater(gate.forward_kl(p,p_prob,q,q_prob),0)


def roles() -> dict:
    return {role: {"engine":engine,"source_revision":f"{i+1:040x}","weights_precision":precision,
                   "weights_repo":gate.RELEASE[precision][0],"weights_revision":gate.RELEASE[precision][1],
                   "weights_manifest_sha256":f"{i+1:064x}","route":"synthetic-test-not-a-real-model",
                   "arithmetic":"test","logit_arithmetic":"test"}
            for i,(role,engine,precision) in enumerate(
                (("gold","transformers","bf16"),("external","sglang","nvfp4"),("candidate","infernix","nvfp4")))}


class Capture(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)
        self.shim=patch.multiple(gate,VOCAB=7,BOS=6,SEMANTICS={**gate.SEMANTICS,"vocab_size":7,"bos_id":6})
        self.shim.start()
        self.addCleanup(self.shim.stop)
        cs=[]
        for i in range(12):
            long=i>=8
            n=2060+i if long else 32+i
            ids=[6]+[(k+i)%6 for k in range(n-1)]
            picks=[1,2,4,5,8,9,10,11]
            if long:
                picks.extend([2048,2049,2050])
            cs.append({"case":f"prompt-{i}","domain":f"domain-{i%6}","stratum":"window-crossing" if long else "short",
                       "ids":ids,"ids_sha256":gate.ids_sha(ids),"teacher_indices":picks})
        self.plan={"schema":gate.PLAN_SCHEMA,"semantics":gate.SEMANTICS,"purpose":"held-out-quality-not-tuning",
                   "roles":roles(),"cases":cs,"bootstrap_seed":42,"bootstrap_draws":2000,"familywise_alpha":.05,
                   "safety_margins":dict.fromkeys(gate.HARM,0.0)}
        self.rows=gate.validate_plan(self.plan)
        self.plan_file=self.path/"plan.json"
        gate.write_json(self.plan_file,self.plan)
        self.digest=gate.sha(self.plan_file)
        self.inputs={r:self.path/(r+".json") for r in gate.ROLES}

    def store(self, role: str, amplitude: float, change_meta=None):
        mat=np.zeros((len(self.rows),gate.VOCAB),dtype="<f4")
        for i,row in enumerate(self.rows):
            mat[i,row["teacher_id"]]=amplitude
        fname=self.path/(role+".f32")
        mat.tofile(fname)
        m={"schema":gate.CAPTURE_SCHEMA,"role":role,"plan_sha256":self.digest,"semantics":gate.SEMANTICS,
           "provenance":self.plan["roles"][role],"format":"le-f32-row-major-all-vocab","rows":self.rows,
           "logits_file":fname.name,"logits_sha256":gate.sha(fname)}
        if change_meta:
            m=change_meta(copy.deepcopy(m))
        self.inputs[role].unlink(missing_ok=True)
        gate.write_json(self.inputs[role],m)

    def compare(self):
        return gate.evaluate(self.plan_file,self.digest,self.inputs)

    def test_identical_pass_and_whole_cluster_gate(self):
        for r in gate.ROLES:
            self.store(r,2)
        result=self.compare()
        self.assertTrue(result["quality_pass"])
        self.assertEqual(result["overall"]["prompts"],12)
        self.assertEqual(result["per_stratum"]["window-crossing"]["prompts"],4)
        self.assertTrue(all(x["upper_bound"]==0 for x in
                            result["uncertainty"]["harm_deltas_candidate_minus_external"].values()))
        self.store("candidate",-4)
        bad=self.compare()
        self.assertFalse(bad["quality_pass"])
        self.assertGreater(bad["overall"]["micro_averages"]["gold_to_candidate_kl_nats"],0)

    def test_missing_gold_writes_blocked_cli_receipt(self):
        self.store("candidate",2)
        self.store("external",2)
        out=self.path/"report.json"
        rc=gate.cli(["compare","--plan",str(self.plan_file),"--expect-plan-sha256",self.digest,"--out",str(out),
                     *[a for r in gate.ROLES for a in ("--"+r,str(self.inputs[r]))]])
        self.assertEqual(rc,1)
        self.assertEqual(gate.read_json(out)["status"],"blocked")
        self.assertFalse(gate.read_json(out)["quality_pass"])

    def test_wrong_tokenizer_positions_hash_and_stage(self):
        self.store("gold",2)
        self.store("external",2)
        for test in (
            lambda m: {**m,"semantics":{**m["semantics"],"tokenizer_sha256":"0"*64}},
            lambda m: {**m,"semantics":{**m["semantics"],"logit_stage":"pre-softcap"}},
            lambda m: {**m,"rows":[{**m["rows"][0],"teacher_index":2},*m["rows"][1:]]},
            lambda m: {**m,"rows":[{**m["rows"][0],"ids_sha256":"f"*64},*m["rows"][1:]]},
            lambda m: {**m,"logits_sha256":"0"*64},
            lambda m: {**m,"provenance":{**m["provenance"],"weights_revision":"f"*40}},
        ):
            self.store("candidate",2,test)
            with self.assertRaises(gate.ContractError):
                self.compare()

    def test_sparse_truncated_or_aliased_rejected(self):
        for r in gate.ROLES:
            self.store(r,2)
        with (self.path/"candidate.f32").open("r+b") as f:
            f.truncate(16)
        with self.assertRaisesRegex(gate.ContractError,"sparse"):
            self.compare()
        h=gate.sha(self.path/"external.f32")
        self.store("candidate",2,lambda m:{**m,"logits_file":"external.f32","logits_sha256":h})
        with self.assertRaisesRegex(gate.ContractError,"alias"):
            self.compare()

    def test_match_case_pack_exact_order_bits(self):
        declared=[]
        for i,c in enumerate(self.plan["cases"]):
            row=np.full((len(c["teacher_indices"]),gate.VOCAB),i,dtype="<f4")
            p=self.path/(c["case"]+".f32")
            row.tofile(p)
            declared.append({"file":p.name,"sha256":gate.sha(p),
                             **{k:c[k] for k in ("case","ids_sha256","teacher_indices")}})
        source=self.path/"decl.json"
        gate.write_json(source,{"schema":"muse-native-dense-case-files.v1","role":"candidate","plan_sha256":self.digest,
                                "semantics":gate.SEMANTICS,"format":"le-f32-row-major-all-vocab","cases":declared,
                                "provenance":self.plan["roles"]["candidate"]})
        gate.pack(self.plan_file,self.digest,source,self.inputs["candidate"])
        expected=hashlib.sha256(b"".join((self.path/d["file"]).read_bytes() for d in declared)).hexdigest()
        self.assertEqual(gate.sha(self.path/"candidate.f32"),expected)
        self.assertEqual(gate.read_json(self.inputs["candidate"])["rows"],self.rows)

    def test_plan_rejects_changed_ids_or_local_boundary(self):
        modified=copy.deepcopy(self.plan)
        modified["cases"][0]["ids"][1]=1
        with self.assertRaisesRegex(gate.ContractError,"raw IDs"):
            gate.validate_plan(modified)
        modified=copy.deepcopy(self.plan)
        modified["cases"][8]["teacher_indices"].remove(2049)
        with self.assertRaisesRegex(gate.ContractError,"boundary"):
            gate.validate_plan(modified)

    def test_suite_probe_positions_do_not_change_by_route(self):
        selected=suite.selected(2368,True)
        self.assertTrue({2048,2049,2050}.issubset(selected))
        self.assertEqual(selected[0],1)
        self.assertEqual(selected[-1],2367)

    def test_json_duplicate_keys_rejected(self):
        path=self.path/"duplicate.json"
        path.write_text('{"schema":"x","schema":"y"}')
        with self.assertRaisesRegex(gate.ContractError,"duplicate"):
            gate.read_json(path)


if __name__=="__main__":
    unittest.main()
