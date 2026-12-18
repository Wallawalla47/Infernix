"""An independent PyTorch reference of Tencent's Qwen4-35B-A3B DSpine2 drafter (one draft step).

It follows Tencent's DSpine reference (github.com/Tencent/DSpine at eeca6fc78f8f,
sglang_dspine/models/qwen4_dspine2.py ``forward_draft_step`` and its kernels) with BF16 weights instead of its FP8
copies: FP32 arithmetic over the represented BF16 inputs, rounded to BF16 wherever the reference stores a BF16
tensor. It drafts the 7 tokens of one block for one request and is the model-level oracle of Infernix's drafter
(docs/maintainer/dspine2.md); tools/dspine2/accept.py replays the target's dumped states through it.

Inputs (DraftInputs): the anchor token at position a (the committed length), the target's final mixer output and the
mixer inputs of layers 20/24/28/32/36 at a - 1, the mixer inputs of layers 34/38 at a - 3 .. a - 1, their recurrent
states after a - 1 ([value heads, value dim, key dim] FP32), and per attention layer 23/27/31/35/39 the K (normalized,
rotated) and V rows of the attended positions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional

import torch
import torch.nn.functional as F

H = 2048
B = 7  # proposals (block of 8 = anchor + 7)
QSA_LAYERS = (23, 27, 31, 35, 39)
GDN_LAYERS = (34, 38)
EPS = 1e-6


def bf(x: torch.Tensor) -> torch.Tensor:
    """Round to BF16 and back (the reference's BF16 tensors)."""
    return x.to(torch.bfloat16).float()


def rms(x: torch.Tensor, w: Optional[torch.Tensor], eps: float = EPS) -> torch.Tensor:
    y = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


def lin(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """A BF16 linear: FP32 products and sums of BF16 inputs, output rounded to BF16."""
    return bf(x @ w.t())


@dataclass
class DraftInputs:
    anchor: int
    position: int  # a: the anchor's position (the committed length)
    h_prev: torch.Tensor  # [H]
    aux: torch.Tensor  # [5, H]
    bnd: Dict[int, torch.Tensor]  # layer -> [3, H] (oldest first)
    bnd_valid: torch.Tensor  # [3] bool
    state: Dict[int, torch.Tensor]  # layer -> [32, 128 (v), 128 (k)] FP32
    keys: Dict[int, torch.Tensor]  # layer -> [n, 2, 256]
    values: Dict[int, torch.Tensor]  # layer -> [n, 2, 256]


@dataclass
class DraftOutputs:
    tokens: list
    candidates: torch.Tensor  # [7, K] pass-1 candidate ids
    scores: torch.Tensor  # [7, K] the tail's rescored edges of each step (at its own candidates)
    extras: dict = field(default_factory=dict)


class DSpine2Reference:
    def __init__(self, checkpoint: str | Path, embed: torch.Tensor, head: torch.Tensor, device: str = "cuda",
                 candidates: int = 1024, quantize: Optional[Callable[[str, torch.Tensor], torch.Tensor]] = None):
        """embed and head: the target's BF16 [V, H] tables. `quantize(name, weight)` returns a fake-quantized copy of a
        drafter weight (screens of storage formats); None keeps BF16."""
        from safetensors.torch import load_file

        self.device = torch.device(device)
        raw = load_file(str(Path(checkpoint) / "model.safetensors"))
        self.w: Dict[str, torch.Tensor] = {}
        for name, t in raw.items():
            name = name[len("model."):] if name.startswith("model.") else name
            t = t.to(self.device)
            if t.dtype == torch.bfloat16 and t.dim() == 2 and quantize is not None and not name.endswith("slot_embed"):
                t = quantize(name, t.float()).to(torch.bfloat16)
            self.w[name] = t
        self.embed = embed.to(self.device)
        self.head = head.to(self.device)
        self.k_cand = candidates
        w = self.w
        f = lambda n: w[n].float()
        self.core_ids = w["bridge.core_ids"].long()
        self.probs = bf(torch.softmax(f("layer_fusion_weights"), -1))  # [5, 6]
        self.inv_freq = 1.0 / (1.0e7 ** (torch.arange(0, 64, 2, device=self.device, dtype=torch.float32) / 64.0))
        slopes = torch.tensor([-0.25 * 2.0 ** (i / 7.0) for i in range(8)], device=self.device)
        dist = (torch.arange(B, device=self.device)[:, None] - torch.arange(B, device=self.device)[None, :]).clamp_min(0)
        self.qsp_alibi = slopes[:, None, None] * dist[None].float()  # [8, 7, 7]
        slopes_t = torch.tensor([-0.25 * 2.0 ** (i / 15.0) for i in range(16)], device=self.device)
        self.tail_alibi = slopes_t[:, None, None] * dist[None].float()  # [16, 7, 7]
        self.mtp_eh = bf(f("mtp_slot0.eh_proj.weight") * f("mtp_slot0.gate")[:, None])
        self.ctx_inject = [bf(f(f"layers.{i}.ctx_inject_proj.weight") * f(f"layers.{i}.ctx_inject_gate")[:, None])
                           for i in range(5)]

    # --- pieces -----------------------------------------------------------------------------------------------------

    def _conv(self, x: torch.Tensor, coef: torch.Tensor, base: torch.Tensor, which: int) -> torch.Tensor:
        """The sublayer's dynamic 2-tap causal conv across block rows. x [7, H]; coef [7, 512] (the kernel
        projection); base [2, 2, H]; which 0: prepare, 1: finish. Returns FP32 (the caller rounds)."""
        g = torch.arange(H, device=self.device) // 16
        c0 = coef[:, which * 256 + g]  # [7, H]
        c1 = coef[:, which * 256 + 128 + g]
        out = (base[which, 0][None] + c0) * x
        prev = torch.zeros_like(x)
        prev[1:] = x[:-1]
        tap = (base[which, 1][None] + c1) * prev
        tap[0] = 0.0
        return out + tap

    def _rope(self, x: torch.Tensor, pos: torch.Tensor) -> tuple:
        ang = pos[:, None] * self.inv_freq[None]  # [7, 32]
        return torch.cos(ang), torch.sin(ang)

    def _qsa(self, li: int, hq: torch.Tensor, hkv: torch.Tensor, inp: DraftInputs, layer: int) -> tuple:
        """The QSA reader of layer li over target layer `layer`. hq/hkv [7, H] (BF16 values). Returns (ao_heads
        [7, 16*256] BF16, stats [7, 32])."""
        w = self.w
        p = f"layers.{li}.qsa_reader."
        q_all = lin(hq, w[p + "q_proj.weight"].float()).view(B, 16, 512)
        k_all = lin(hkv, w[p + "k_proj.weight"].float()).view(B, 2, 256)
        v_all = lin(hkv, w[p + "v_proj.weight"].float()).view(B, 2, 256)
        qn_w = 1.0 + w[p + "q_norm.weight"].float()
        kn_w = 1.0 + w[p + "k_norm.weight"].float()
        qs_w = bf(1.0 + w[p + "q_scale"].float())  # [16, 256]
        pos = torch.tensor([inp.position + s for s in range(B)], device=self.device, dtype=torch.float32)
        cos, sin = self._rope(None, pos) if False else self._rope(q_all, pos)
        q, gate = q_all[..., :256], q_all[..., 256:]
        qn = bf(rms(q, qn_w))  # [7, 16, 256]
        x1, x2 = qn[..., :32], qn[..., 32:64]
        r1 = bf(x1 * cos[:, None] - x2 * sin[:, None])
        r2 = bf(x2 * cos[:, None] + x1 * sin[:, None])
        qr = torch.cat([r1, r2, qn[..., 64:]], -1)
        qr = bf(qr * qs_w[None])
        kn = bf(rms(k_all, kn_w))
        k1, k2 = kn[..., :32], kn[..., 32:64]
        kr = torch.cat([bf(k1 * cos[:, None] - k2 * sin[:, None]), bf(k2 * cos[:, None] + k1 * sin[:, None]),
                        kn[..., 64:]], -1)  # [7, 2, 256]
        sink = w[p + "sink_logits"].float()
        keys, values = inp.keys[layer].float(), inp.values[layer].float()  # [n, 2, 256]
        ao = torch.zeros(B, 16, 256, device=self.device)
        stats = torch.zeros(B, 32, device=self.device)
        for h in range(16):
            kvh = h // 8
            qh = qr[:, h]  # [7, 256]
            # Prefix (target context) and block parts, each as (o, lse).
            if keys.shape[0] > 0:
                sc = (qh @ keys[:, kvh].t()) / 16.0  # [7, n]
                lse_pre = torch.logsumexp(sc, -1)
                o_pre = torch.softmax(sc, -1) @ values[:, kvh]
            else:
                lse_pre = torch.full((B,), -1e30, device=self.device)
                o_pre = torch.zeros(B, 256, device=self.device)
            sb = (qh @ kr[:, kvh].t()) / 16.0  # [7, 7]
            sb = sb.masked_fill(torch.triu(torch.ones(B, B, dtype=torch.bool, device=self.device), 1), -float("inf"))
            lse_blk = torch.logsumexp(sb, -1)
            o_blk = torch.softmax(sb, -1) @ v_all[:, kvh]
            lse_kv = torch.logaddexp(lse_pre, lse_blk)
            lse_all = torch.logaddexp(lse_kv, sink[h].expand(B))
            o = torch.exp(lse_pre - lse_all)[:, None] * o_pre + torch.exp(lse_blk - lse_all)[:, None] * o_blk
            ao[:, h] = bf(o * torch.sigmoid(gate[:, h]))
            stats[:, h] = torch.sigmoid(sink[h] - lse_kv)
            stats[:, 16 + h] = 2.0 * torch.sigmoid(0.2 * lse_kv) - 1.0
        return ao.view(B, 16 * 256), stats

    def _gdn(self, li: int, mode: str, layer: int, hq: torch.Tensor, hkv: torch.Tensor, inp: DraftInputs) -> torch.Tensor:
        """The GDN reader: [7, 32*128] gated, normalized outputs (BF16)."""
        w = self.w
        p = f"layers.{li}.gdn_reader."
        bnd = inp.bnd[layer].to(self.device).float()  # [3, H]
        valid = inp.bnd_valid.to(self.device)
        wq = w[p + "q_proj.weight"].float()
        q_cur = lin(hq, wq).view(B, 16, 128)
        q_bnd = lin(bnd, wq).view(3, 16, 128)
        z = lin(hkv, w[p + "in_proj_z.weight"].float()).view(B, 32, 128)
        conv_q = w[p + "conv_q_weight"].float().view(16, 128, 4)

        def conv(cur, bnd_rows, cw):  # cur [7, nh, 128], bnd [3, nh, 128], cw [nh, 128, 4]
            seq = torch.cat([bnd_rows * valid[:, None, None], cur], 0)  # [10, nh, 128]
            out = []
            for s in range(B):
                win = seq[s:s + 4]  # t-3 .. t
                out.append((win.permute(1, 2, 0) * cw).sum(-1))
            x = torch.stack(out, 0)
            return x * torch.sigmoid(x)

        def l2(x):
            return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)

        q = l2(conv(q_cur, q_bnd, conv_q))  # [7, 16, 128]
        q = q.repeat_interleave(2, dim=1)  # [7, 32, 128]: value head h reads key head h // 2
        S = inp.state[layer].to(self.device).float()  # [32, v, k]
        scale = 128 ** -0.5
        if mode == "readonly":
            o = torch.einsum("bhk,hvk->bhv", bf(q), bf(S)) * scale
        else:
            kv = w[p + "kv_proj.weight"].float()
            k_cur = lin(hkv, kv[:2048]).view(B, 16, 128)
            v_cur = lin(hkv, kv[2048:]).view(B, 32, 128)
            k_bnd = lin(bnd, kv[:2048]).view(3, 16, 128)
            v_bnd = lin(bnd, kv[2048:]).view(3, 32, 128)
            ckv = w[p + "conv_kv_weight"].float()
            k = l2(conv(k_cur, k_bnd, ckv[:2048].view(16, 128, 4))).repeat_interleave(2, dim=1)
            v = conv(v_cur, v_bnd, ckv[2048:].view(32, 128, 4))
            a = lin(hkv, w[p + "in_proj_a.weight"].float())  # [7, 32]
            b = lin(hkv, w[p + "in_proj_b.weight"].float())
            x_sp = a + w[p + "dt_bias"].float()
            g = -torch.exp(w[p + "A_log"].float()) * F.softplus(x_sp)  # [7, 32]
            beta = torch.sigmoid(b)
            o = torch.zeros(B, 32, 128, device=self.device)
            for h in range(32):
                Sh = S[h]  # [v, k]
                cg = torch.cumsum(g[:, h], 0)  # [7]
                r_q = torch.einsum("bk,vk->bv", bf(q[:, h]), bf(Sh))  # [7, v]
                r_k = torch.einsum("bk,vk->bv", bf(k[:, h]), bf(Sh))
                kk = k[:, h] @ k[:, h].t()
                qk = (q[:, h] * scale) @ k[:, h].t()
                diff = cg[:, None] - cg[None, :]
                lower = torch.tril(torch.ones(B, B, device=self.device), -1)
                pd = torch.exp(diff) * lower
                Lm = kk * beta[:, h][:, None] * pd
                inv = torch.linalg.inv(torch.eye(B, device=self.device) + Lm)
                rhs = (v[:, h] - r_k * torch.exp(cg)[:, None]) * beta[:, h][:, None]
                delta = inv @ rhs
                o[:, h] = (r_q * scale) * torch.exp(cg)[:, None] + (qk * (pd + torch.eye(B, device=self.device))) @ delta
        nw = w[p + "norm.weight"].float()
        out = rms(o, nw, EPS) * torch.sigmoid(z)
        return bf(out).reshape(B, 32 * 128)

    # --- the step -----------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def draft(self, inp: DraftInputs, temperature: float = 0.0) -> DraftOutputs:
        w = self.w
        f = lambda n: w[n].float()
        e_a = self.embed[inp.anchor].float()
        h_prev, aux = inp.h_prev.float().to(self.device), inp.aux.float().to(self.device)
        # 1. Entry and the five layers' context.
        aux_cat = torch.cat([bf(rms(aux[t], f(f"aux_fusion.norms.{t}.weight"))) for t in range(5)])
        aux_lat = bf(F.silu(lin(aux_cat, f("aux_fusion.down.weight"))))
        h_fused = bf(h_prev + lin(aux_lat, f("aux_fusion.up.weight")))
        e_n = lambda wn: bf(rms(e_a, f(wn)))
        h_n = lambda wn: bf(rms(h_fused, f(wn)))
        anc_rms = math.sqrt(max(float((e_a * e_a).mean()), 1e-6))
        mtp_delta = lin(torch.cat([e_n("mtp_slot0.enorm.weight"), h_n("mtp_slot0.hnorm.weight")]), self.mtp_eh)
        si_lat = bf(F.silu(lin(torch.cat([e_n("slot_init.enorm.weight"), h_n("slot_init.hnorm.weight")]),
                               f("slot_init.down.weight")))).view(6, 512)
        tail_delta = bf(torch.einsum("sr,srh->sh", si_lat, f("slot_init.up")))  # [6, H]
        taps6 = torch.cat([aux, h_prev[None]], 0)  # [6, H]
        base_ctx = lin(taps6.reshape(-1), f("context_proj.weight"))
        res_ctx = bf(self.probs @ taps6)  # [5, H]
        raw_ctx = bf(base_ctx[None] + res_ctx)
        ctx_n = bf(rms(raw_ctx, f("context_norm.weight")))
        ctx_delta = [lin(ctx_n[i], self.ctx_inject[i]) for i in range(5)]
        h = torch.zeros(B, H, device=self.device)
        h[0] = bf(e_a + mtp_delta)
        for s in range(1, B):
            h[s] = bf(anc_rms * (f("slot_init.slot_embed")[s - 1] + tail_delta[s - 1]))
        h = bf(h + ctx_delta[0][None])
        hn = bf(rms(h, f("layers.0.input_layernorm.weight")))

        # 2. The five layers.
        q_steer = None
        u_spine = None
        e_in_last = None
        gdn_map = {2: ("readonly", 34), 3: ("inblock_wy", 34), 4: ("inblock_wy", 38)}
        for li in range(5):
            p = f"layers.{li}."
            res = h
            ak = lin(hn, f(p + "attn_conv.kernel_projection.weight"))
            base = f(p + "attn_conv.base_kernel")
            hn_conv = bf(self._conv(hn, ak, base, 0))
            if q_steer is None:
                hq = hkv = hn_conv
            else:
                hq = bf(hn_conv + q_steer)
                hkv = bf(hn_conv + 0.5 * q_steer)
            ao_heads, stats = self._qsa(li, hq, hkv, inp, QSA_LAYERS[li])
            ao = lin(ao_heads, f(p + "qsa_reader.o_proj.weight"))
            adapt = lambda x: bf(x + lin(bf(F.silu(lin(x, f(p + "qsa_reader.o_adapt_down.weight")))),
                                         f(p + "qsa_reader.o_adapt_up.weight")))
            if li in gdn_map:
                mode, layer = gdn_map[li]
                g_out = self._gdn(li, mode, layer, hq, hn_conv, inp)
                go = lin(g_out, f(p + "gdn_reader.out_proj.weight"))
                ao = adapt(ao)
                cg = p + "clsm_gate."
                s_lat = stats @ f(cg + "s_down.weight").t() + f(cg + "s_down.bias")
                lat_g = bf(F.silu(lin(hn_conv, f(cg + "h_down.weight")) + s_lat))
                dyn = lin(lat_g, f(cg + "gate_up.weight"))
                ao = bf(ao + bf(go * (f(cg + "base_scale") + 0.5 * torch.tanh(dyn))))
            else:
                ao = adapt(ao)
            h = bf(res + bf(self._conv(ao, ak, base, 1)))
            hn = bf(rms(h, f(p + "post_attention_layernorm.weight")))
            res = h
            mk = lin(hn, f(p + "mlp_conv.kernel_projection.weight"))
            mbase = f(p + "mlp_conv.base_kernel")
            hm = bf(self._conv(hn, mk, mbase, 0))
            gate = lin(hm, f(p + "mlp.gate_proj.weight"))
            up = lin(hm, f(p + "mlp.up_proj.weight"))
            act = bf(F.silu(gate) * up)
            mo = lin(act, f(p + "mlp.down_proj.weight"))
            h = bf(res + bf(self._conv(mo, mk, mbase, 1)))
            if li == 4:
                hn = bf(rms(h, f("norm.weight")))
                break
            # The QSP bridge hop li -> li + 1.
            hop = li
            bp = "bridge."
            hq_n = bf(rms(h[:6], f(bp + f"read_norms.{hop}.weight")))
            gd = lin(hq_n, torch.cat([f(bp + f"read_gate.{hop}.weight"), f(bp + f"read_down.{hop}.weight")]))
            v_act = bf(F.silu(gd[:, :384]) * gd[:, 384:])
            read_up = bf(f(bp + f"read_up.{hop}.weight") * f(bp + "read_res_scales")[hop])
            h_q = bf(hq_n + lin(v_act, read_up))
            logits_core = lin(h_q, self.head[self.core_ids].float())  # [6, 8192]
            c_logits = lin(h_q, f(bp + f"cluster_routers.{hop}.weight"))
            top_c = c_logits.topk(2, -1).indices  # [6, 2]
            dyn_ids = w[bp + "cluster_token_ids"][top_c].reshape(6, -1).long()
            dyn_nov = w[bp + "cluster_is_novel"][top_c].reshape(6, -1)
            logits_dyn = torch.einsum("sh,skh->sk", h_q, self.head[dyn_ids].float())
            logits_dyn = torch.where(dyn_nov, logits_dyn, torch.full_like(logits_dyn, -1e9))
            beta = 0.5 + 11.5 * torch.sigmoid(f(bp + "raw_inv_temp")[hop])
            allp = torch.softmax(torch.cat([logits_core, logits_dyn], -1) * beta, -1)
            p_core, p_dyn = bf(allp[:, :8192]), bf(allp[:, 8192:])
            e_pred = bf(p_core @ self.embed[self.core_ids].float())
            e_pred = bf(e_pred + torch.einsum("sk,skh->sh", p_dyn, self.embed[dyn_ids].float()))
            e_in = torch.cat([e_a[None], e_pred], 0)  # [7, H]
            e_in_last = e_in
            en = bf(rms(e_in, f(bp + f"emb_norms.{hop}.weight")))
            en_all = lin(en, torch.cat([f(bp + "pfx_k.weight"), f(bp + "pfx_v.weight"), f(bp + "adj_v.weight"),
                                        f(bp + "gate_e.weight"), f(bp + f"steer_e_projs.{hop}.weight")]))
            hn7 = bf(rms(h, f(bp + f"state_norms.{hop}.weight")))
            hn_all = lin(hn7, torch.cat([f(bp + "pfx_q.weight"), f(bp + "gate_q.weight"),
                                         f(bp + f"ctx_mods.{hop}.weight")]))
            qs, gq, cx = hn_all[:, :512], hn_all[:, 512:1024], hn_all[:, 1024:]
            ks, vs, adj, ge, elat = (en_all[:, i * 512:(i + 1) * 512] for i in range(5))
            sc = torch.einsum("ihd,jhd->hij", qs.view(B, 8, 64), ks.view(B, 8, 64)) * 0.125 + self.qsp_alibi
            sc = sc.masked_fill(torch.triu(torch.ones(B, B, dtype=torch.bool, device=self.device), 1)[None], -float("inf"))
            agg = torch.einsum("hij,jhd->ihd", torch.softmax(sc, -1), vs.view(B, 8, 64)).reshape(B, 512)
            g_s = torch.sigmoid(gq + ge + f(bp + "gate_biases")[hop])
            msg = g_s * (agg + adj)
            if hop > 0:
                u = torch.sigmoid(f(bp + "rec_gate_biases")[hop - 1]) * u_spine + msg
            else:
                u = msg
            u_spine = u
            u_mod = bf(u * (1.0 + torch.tanh(cx)))
            wproj = lin(u_mod, f(bp + f"write_projs.{hop}.weight"))
            rmsh = torch.sqrt(torch.clamp((h * h).mean(-1, keepdim=True), min=1e-30))
            h = bf(h + rmsh * float(f(bp + "write_scales")[hop]) * wproj)
            h = bf(h + ctx_delta[li + 1][None])
            hn = bf(rms(h, f(f"layers.{li + 1}.input_layernorm.weight")))
            steer_w = bf(f(bp + f"steer_out_projs.{hop}.weight") * f(bp + "steer_scales")[hop])
            q_steer = lin(torch.cat([elat, bf(u)], -1), steer_w)

        h_raw = hn  # [7, H]
        # 3. Pass 1: the head's top-K candidates of every row.
        p1 = h_raw @ self.head.float().t()  # [7, V]
        cand = p1.topk(self.k_cand, -1).indices  # [7, K]
        # 4. The causal tail corrector.
        tp = "tail_corrector."
        w_gu = torch.cat([f(tp + "gate_proj.weight"), f(tp + "up_proj.weight")])
        w_qkv = torch.cat([f(tp + "pfx_q.weight"), f(tp + "pfx_k.weight"), f(tp + "pfx_v.weight")])
        cur = inp.anchor
        out, step_scores = [], []
        tk = torch.zeros(B, 16, 128, device=self.device)
        tv = torch.zeros(B, 16, 128, device=self.device)
        for s in range(B):
            e = self.embed[cur].float()
            wr = self.head[cur].float()
            en = bf(rms(e, f(tp + "embed_norm.weight")))
            wn = bf(rms(wr, f(tp + "lm_norm.weight")))
            diff = bf(e - e_in_last[s])
            u_bf = bf(u_spine[s])
            innov = torch.cat([bf(rms(diff, f("bridge.innov_norm.weight"))), bf(rms(u_bf, f("bridge.spine_norm.weight")))])
            in_delta = lin(bf(F.silu(lin(innov, f("bridge.innov_down.weight")))), f("bridge.innov_up.weight"))
            m = bf(h_raw[s] + in_delta)
            hn_t = bf(rms(m, f(tp + "h_norm.weight")))
            gu = lin(torch.cat([hn_t, en, wn]), w_gu)
            act = bf(F.silu(gu[:2048]) * gu[2048:])
            m = bf(m + lin(act, f(tp + "down_proj.weight")))
            mn = bf(rms(m, f(tp + "pfx_norm.weight")))
            qkv = lin(mn, w_qkv)
            q, k, v = qkv[:2048].view(16, 128), qkv[2048:4096].view(16, 128), qkv[4096:].view(16, 128)
            tk[s], tv[s] = k, v
            if s == 0:
                ao = bf(v.reshape(-1))
            else:
                scs = torch.einsum("hd,jhd->hj", q, tk[:s + 1]) * (128 ** -0.5) + self.tail_alibi[:, s, :s + 1]
                ao = bf(torch.einsum("hj,jhd->hd", torch.softmax(scs, -1), tv[:s + 1]).reshape(-1))
            pfx = lin(ao, f(tp + "pfx_o.weight"))
            x = bf(m + pfx)
            ids = cand[s]
            sc = self.head[ids].float() @ x
            step_scores.append(sc)
            if temperature <= 0.0:
                cur = int(ids[int(torch.argmax(sc))])
            else:
                probs = torch.softmax(sc / temperature, -1)
                cur = int(ids[int(torch.multinomial(probs, 1))])
            out.append(cur)
        return DraftOutputs(tokens=out, candidates=cand, scores=torch.stack(step_scores),
                            extras={"h_raw": h_raw, "p1": None})
