"""Full official-shape causal mutation transport tests, no real engine or GPU."""
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"/"muse_glimmer"/"reference"))
import causal_alignment_probe as probe
from dense_quality_gate import ContractError, write_json


def stable():
    score=np.zeros((len(probe.POSITIONS),probe.VOCAB),dtype="<f4")
    score[:,probe.ORIGINAL[probe.T]]=-.5
    score[:,probe.NEW_TEACHER]=.75
    return score


class Proof(unittest.TestCase):
    def test_reference_exact_vllm_and_hf_real_selected_shape(self):
        seen=[]
        def runner(ids, targets, *, full_context=False):
            seen.append((tuple(ids),targets,full_context))
            return stable()
        for role in ("external","gold"):
            r=probe.reference_proof(runner,role,"exact")
            self.assertFalse(r["quality_pass"])
            self.assertEqual(r["full_vocab"],202048)
            self.assertAlmostEqual(r["teacher_nll_delta_nats"],-1.25)
        self.assertEqual(seen[-2],(probe.ORIGINAL,list(probe.POSITIONS),True))
        self.assertEqual(seen[-1],(probe.MUTATED,list(probe.POSITIONS),True))
        self.assertEqual(seen[-3][0],probe.ORIGINAL[:probe.T])

    def test_teacher_leak_rejected_even_with_shape_tolerance(self):
        def leaking(ids, positions, *, full_context=False):
            rows=stable()
            if full_context and ids[probe.T]==probe.NEW_TEACHER:
                rows[0,123]=.015625
            return rows
        for policy in probe.POLICIES:
            with self.assertRaisesRegex(ContractError,"possible future leakage"):
                probe.reference_proof(leaking,"gold",policy)

    def test_shape_control_explicit_bf16_only_no_loosen_same_shape(self):
        base=stable()
        wider=base.copy()
        wider[:,probe.NEW_TEACHER] = .75390625   # exactly one BF16 representable step above .75
        with self.assertRaisesRegex(ContractError,"prefix vs"):
            probe.evidence(base,wider,wider,"gold","exact","synthetic")
        r=probe.evidence(base,wider,wider,"gold","bf16-shape-1ulp","synthetic")
        self.assertEqual(r["prefix_control"]["max_bf16_ulp"],1)
        wider[:,probe.NEW_TEACHER] = np.float32(.751)
        with self.assertRaisesRegex(ContractError,"BF16-valued"):
            probe.evidence(base,wider,wider,"gold","bf16-shape-1ulp","synthetic")
        wider[:,probe.NEW_TEACHER] = .7578125
        with self.assertRaisesRegex(ContractError,"2 BF16"):
            probe.evidence(base,wider,wider,"gold","bf16-shape-1ulp","synthetic")

    def test_sparse_or_inconclusive_witness_rejected(self):
        a=stable()
        for bad in (a[:,:16],a.astype("float64")):
            with self.assertRaisesRegex(ContractError,"precisely two dense"):
                probe.evidence(a,bad,a,"external","exact","synthetic")
        a[:]=0
        with self.assertRaisesRegex(ContractError,"teacher IDs tie"):
            probe.evidence(a,a,a,"external","exact","synthetic")

    def test_native_exact_ids_and_ordinal_receipt_sane(self):
        pin={"exporter_sha256":"a"*64,"artifact_container_id":"b"*32,"variant":"scalar",
             "backend":"cuda","compute_capability":120,"cuda_device":"synthetic","prefill_chunk":32,
             "prefill_attention_backend":"serial-kv-bf16"}
        sig="muse.nvfp4.text.packed-scalar.v1"
        req=probe.request_for(pin,sig)
        attested={k:v for k,v in req.items() if k not in ("schema","cases")}
        attested["projection_variant"]="scalar"
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            write_json(p/"batch.receipt.json",{"schema":"muse-native-score-batch-result.v1","status":"complete","full_rows":6,
                       "cases":[case["name"] for case in req["cases"]],"resident_model_loads":1,**attested})
            for i,c in enumerate(req["cases"]):
                name=c["name"]
                write_json(p/(name+".receipt.json"),{"case":name,"ordinal":i,"token_ids":c["token_ids"],
                           "query_positions":c["query_positions"],"prompt_token_count":len(c["token_ids"]),
                           "score_stage":"post_softcap_logits","dtype":"f32_le","vocab_size":probe.VOCAB,"full_rows":2,
                           "architecture":probe.SEMANTICS["architecture"],"absolute_raw_ids":True,
                           "local_window":2048,"max_context":probe.CONTEXT,**attested})
                stable().tofile(p/(name+".f32"))
            self.assertEqual(probe.native_proof(p,pin,sig,"exact")["same_shape_mutation"]["different_words"],0)
            changed=stable()
            changed[1,77]=.25
            changed.tofile(p/"full-mutated.f32")
            with self.assertRaisesRegex(ContractError,"possible future leakage"):
                probe.native_proof(p,pin,sig,"exact")


if __name__=="__main__":
    unittest.main()
