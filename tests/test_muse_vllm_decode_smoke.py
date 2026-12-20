"""Host-only tests for the independent one-real-decode evidence contract."""
from pathlib import Path
import sys
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"/"muse_glimmer"/"reference"))
import capture_vllm_decode_smoke as probe
from capture_dense_reference import reconstruct
from dense_quality_gate import ContractError


def cold_mock(engine, params, ids, positions):
    output=engine.generate([{"prompt_token_ids":ids}],params,use_tqdm=False)
    yield probe.reconstruct(output[0].outputs[0].logprobs[0])


class Engine:
    def __init__(self,error=None):
        self.error=error
        self.requests=[]
    def generate(self,payload,params,use_tqdm):
        ids=list(payload[0]["prompt_token_ids"])
        trace=getattr(params,"trace_decode_token_ids",None)
        self.requests.append((ids,trace))
        if trace:
            first,second=trace
            before={k:float(k%512)/32 for k in reversed(range(probe.VOCAB))}
            after={k:float(k%512+first*(k%3+1))/32 for k in reversed(range(probe.VOCAB))}
            if self.error=="terminal-leak":
                after[1]=float(second)
            if self.error=="no-anchor-effect":
                after[1]=.125
                after={k:float(k)/32 for k in range(probe.VOCAB)}
            if self.error=="prefill-leak":
                before[0]=float(first)
            if self.error=="sparse":
                del before[2]
            if self.error=="uncapped":
                after[2]=30.0
            tokens=trace if self.error!="unforced" else [3,4]
            if self.error=="wrong-prefix":
                ids.append(3)
            return [S(prompt_token_ids=ids,finished=True,num_cached_tokens=0,
                      outputs=[S(token_ids=tokens,finish_reason="length",logprobs=[before,after])])]
        old={k:float(k+ids[-1]*(k%3+1))/32 for k in reversed(range(probe.VOCAB))}
        return [S(outputs=[S(token_ids=[1],logprobs=[old])])]


class DecodeProbe(unittest.TestCase):
    def setUp(self):
        fixture=patch.multiple(probe,VOCAB=12,BOS=10,reconstruct=lambda packed:reconstruct(packed,vocab=12),
                               vllm_rows=cold_mock)
        fixture.start()
        self.addCleanup(fixture.stop)
        self.ids=[probe.BOS,1,7]

    def test_trace_order_real_anchor_effect_and_cold_comparison(self):
        fake=Engine()
        r,x=probe.run_probe(fake,S,self.ids,4,5,6,7,cold_control=True)
        self.assertEqual(fake.requests,[(self.ids,[4,6]),(self.ids,[5,6]),(self.ids,[4,7]),
                                        (self.ids+[4],None),(self.ids+[5],None)])
        self.assertEqual(x.shape,(8,12))
        self.assertEqual((r["prefill_query_index"],r["real_decode_query_index"]),(2,3))
        self.assertEqual(r["decode_anchor_control"]["unequal_words"],12)
        self.assertEqual(r["cold_prefill_diagnostic_only"]["a"]["kl_decode_to_cold"],0.0)
        self.assertFalse(r["quality_pass"])
        self.assertNotIn("plan_sha256",r)
        self.assertNotEqual(x[0,0],x[1,0])

    def test_refuses_equal_anchor_misalignment_leaking_terminal_or_forged_ids(self):
        for kind,msg in (("no-anchor-effect","did not change"),("prefill-leak","different prefill"),
                         ("terminal-leak","leaked"),("unforced","did not commit"),("wrong-prefix","changed the raw prefix"),
                         ("sparse","missing vocabulary"),("uncapped","uncapped")):
            with self.subTest(kind=kind),self.assertRaisesRegex(ContractError,msg):
                probe.run_probe(Engine(kind),S,self.ids,4,5,6,7)

    def test_strict_worker_audit(self):
        cfg=S(model_config=S(enable_trace_replay=True,logprobs_mode="raw_logits",max_logprobs=-1,enforce_eager=True,
                             logits_processors=None,max_model_len=probe.CONTEXT),
              scheduler_config=S(max_num_seqs=1,max_num_batched_tokens=512),
              parallel_config=S(tensor_parallel_size=1,pipeline_parallel_size=1,data_parallel_size=1),
              cache_config=S(enable_prefix_caching=False),speculative_config=None)
        actual={"runner":probe.RUNNER,"sampler":probe.SAMPLER,"trace_state":probe.TRACE,"decode_query_len":1,
                "vocab_size":12,"max_num_reqs":1,"device_type":"cuda","activation_dtype":"torch.bfloat16",
                "kv_dtype":"torch.bfloat16","logprobs_mode":"raw_logits","speculator_absent":True,
                "uses_flashinfer_sampler":False}
        e=S(llm_engine=S(vllm_config=cfg),collective_rpc=lambda f,timeout:[dict(actual)])
        self.assertTrue(probe.audit_engine(e,512)["enforce_eager"])
        for k,v in (("decode_query_len",2),("kv_dtype","torch.float16"),("trace_state","None"),
                    ("uses_flashinfer_sampler",True),("logprobs_mode","raw_logprobs")):
            with self.subTest(k=k),patch.dict(actual,{k:v}),self.assertRaisesRegex(ContractError,"worker did not attest"):
                probe.audit_engine(e,512)
        cfg.cache_config.enable_prefix_caching=True
        with self.assertRaisesRegex(ContractError,"no prefix cache"):
            probe.audit_engine(e,512)

    def test_full_vocabulary_both_raw_rows_restore_actual_id_order(self):
        with patch.multiple(probe,VOCAB=202048,BOS=200000,reconstruct=reconstruct):
            scores,emitted=probe.replay(Engine(),S,[200000,1],(4,6))
            self.assertEqual(emitted,[4,6])
            self.assertEqual(scores.shape,(2,202048))
            self.assertEqual(float(scores[0,-1]),float(202047%512)/32)
            self.assertEqual(float(scores[1,-1]),float(202047%512+4*(202047%3+1))/32)

    def test_prompt_and_forced_id_domain(self):
        for ids in ([],[1,2],[probe.BOS,probe.BOS],[probe.BOS,False],self.ids*2):
            with self.subTest(ids=ids),self.assertRaisesRegex(ContractError,"raw text prefix"):
                probe.known_text_prefix(ids)
        probe.validate_forced_ids((3,4,5,6))
        with self.assertRaisesRegex(ContractError,"distinct ordinary"):
            probe.validate_forced_ids((3,4,5,probe.BOS))


if __name__=="__main__":
    unittest.main()
