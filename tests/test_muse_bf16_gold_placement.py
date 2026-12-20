"""CPU contract checks for the real 52-layer BF16 placement geometry."""
from pathlib import Path
import sys
from types import SimpleNamespace as S
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"/"muse_glimmer"/"reference"))
import bf16_gold_placement as gold
import capture_dense_reference as capture
from dense_quality_gate import ContractError


def placement():
    return gold.explicit_placement(20,24*gold.GIB,40*gold.GIB,31*gold.GIB,88*gold.GIB)


def mock_model(plan):
    class Param:
        dtype="torch.bfloat16"
        def __init__(self,count,device):
            self.count,self.device=count,device
        def numel(self):
            return self.count
        def element_size(self):
            return 2

    class Model:
        hf_device_map=dict(plan.device_map)
        params={}
        submodules={}
        def add(self,n,count):
            dev=gold.mapped(n,self.hf_device_map)
            self.params[n]=Param(count,"meta" if dev=="cpu" else dev)
            self.submodules[n.rpartition(".")[0]]=S(_hf_hook=S(offload=dev=="cpu",execution_device="cuda:0"))
            return self.params[n]
        def named_parameters(self):
            return self.params.items()
        def get_submodule(self,n):
            return self.submodules[n]
        def get_input_embeddings(self):
            return self.emb

    m=Model()
    cfg=S(_attn_implementation="eager",sliding_window=2048,
          layer_types=["full_attention" if i%4==3 else "sliding_attention" for i in range(52)])
    m.model=S(language_model=S(config=cfg,layers=[S(self_attn=S(config=cfg)) for _ in range(52)]))
    for i in range(52):
        for j,n in enumerate([gold.H*gold.Q]*3+[gold.H*gold.KV]*2+[gold.H*gold.F]*3+[gold.H]*4):
            m.add(f"{gold.LANG}.layers.{i}.module{j}.weight",n)
    m.add(f"{gold.LANG}.norm.weight",gold.H)
    m.lm_head=S(weight=m.add("lm_head.weight",gold.H*gold.V))
    m.emb=S(weight=m.add(f"{gold.LANG}.embed_tokens.weight",gold.H*gold.V))
    m.add("model.vision_tower.test.weight",100)
    return m


class ExplicitGold(unittest.TestCase):
    def test_exact_staging_geometry_and_long_eager_workload(self):
        p=placement()
        self.assertEqual(p.resident_bytes,24_737_117_184)
        self.assertEqual(p.resident_bytes+p.cpu_bytes,59_553_253_376)
        self.assertEqual(gold.mapped("model.vision_tower.layer.weight",p.device_map),"cpu")
        self.assertEqual(gold.mapped("model.language_model.layers.20.mlp.up.weight",p.device_map),"cpu")
        self.assertEqual(gold.mapped("model.language_model.layers.19.mlp.up.weight",p.device_map),"cuda:0")
        self.assertEqual(gold.workload(2367,24)["fp32_softmax_plane_bytes"],717_144_192)
        self.assertEqual(gold.workload(2367,24)["matrix_flops"],119_189_634_809_856)

    def test_budgets_not_best_effort(self):
        with self.assertRaisesRegex(ContractError,"GPU weight"):
            gold.explicit_placement(20,24*gold.GIB,40*gold.GIB,27*gold.GIB,88*gold.GIB)
        with self.assertRaisesRegex(ContractError,"GPU weight"):
            gold.explicit_placement(24,24*gold.GIB,40*gold.GIB,31*gold.GIB,88*gold.GIB)
        with self.assertRaisesRegex(ContractError,"CPU weight"):
            gold.explicit_placement(20,24*gold.GIB,40*gold.GIB,31*gold.GIB,38*gold.GIB)

    def test_reject_fp32_sdpa_disk_and_cpu_compute(self):
        plan=placement()
        m=mock_model(plan)
        self.assertEqual(gold.audit_model(m,plan)["text_parameters"],627)
        m.model.language_model.config._attn_implementation="sdpa"
        with self.assertRaisesRegex(ContractError,"nested eager"):
            gold.audit_model(m,plan)
        m=mock_model(plan)
        m.lm_head.weight.dtype="torch.float32"
        with self.assertRaisesRegex(ContractError,"627 BF16"):
            gold.audit_model(m,plan)
        m=mock_model(plan)
        m.hf_device_map["model.vision_tower"]="disk"
        with self.assertRaisesRegex(ContractError,"disk"):
            gold.audit_model(m,plan)
        m=mock_model(plan)
        m.submodules["model.language_model.layers.20.module0"]._hf_hook.execution_device="cpu"
        with self.assertRaisesRegex(ContractError,"CUDA offload hook"):
            gold.audit_model(m,plan)

    def test_explicit_map_route_is_separately_frozen(self):
        pin={"repo":"the pinned BF16 source","revision":"r"}
        ordinary=capture.observable_provenance("gold",pin,"a"*64)
        exact=capture.observable_provenance("gold",pin,"a"*64,hf_text_resident_layers=20)
        self.assertNotEqual(ordinary["route"],exact["route"])
        self.assertEqual(ordinary["weights_manifest_sha256"],exact["weights_manifest_sha256"])
        with self.assertRaises(ContractError):
            capture.observable_provenance("external",pin,"a"*64,hf_text_resident_layers=20)


if __name__=="__main__":
    unittest.main()
