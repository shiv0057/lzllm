"""Fused elementwise kernels vs the eager code in model.py, and ZN4 concat, on every GPU."""
import dataclasses

import torch
import torch.nn.functional as F
from lzllm.kernels import ops, zn4
from lzllm.model import Config, Layer, Rope, gemma_norm, rms_norm, rms_norm_f32w

cfg = Config("Qwen3ForCausalLM", 4096, 1, 32, 8, 128, 12288, 1e-6, 1e6, None, False, 1000, 4096, True)
torch.manual_seed(0)
for gi in range(torch.cuda.device_count()):
    d = torch.device(f"cuda:{gi}")
    bf = lambda *s, sc=1.0: (torch.randn(*s, device=d) * sc).to(torch.bfloat16)
    eq = lambda a, b: f"{(a == b).float().mean().item()*100:.3f}% bit-equal, max abs diff {(a.float()-b.float()).abs().max().item():.2e}"
    for T in (1, 7):
        x, r, w = bf(T, 4096), bf(T, 4096), bf(4096, sc=0.1) + 1
        h, xo = ops.rmsnorm(x, w, cfg.eps, residual=r)
        assert torch.equal(xo, x + r)
        print(f"cuda:{gi} T={T} rmsnorm+res : {eq(h, rms_norm(x + r, w, cfg.eps))}")
        qkv = bf(T, (32 + 16) * 128)
        qn, kn = bf(128, sc=0.1) + 1, bf(128, sc=0.1) + 1
        rope = Rope(cfg, 4096, d)
        kc, vc = torch.zeros(8, 4096, 128, dtype=torch.bfloat16, device=d), torch.zeros(8, 4096, 128, dtype=torch.bfloat16, device=d)
        pos0 = 100
        q = ops.qkv_rope(qkv, cfg, qn, kn, rope.cos, rope.sin, pos0, kc, vc)
        q_ref = qkv[:, :4096].view(T, 32, 128).transpose(0, 1)
        k_ref = qkv[:, 4096:5120].view(T, 8, 128).transpose(0, 1)
        v_ref = qkv[:, 5120:].view(T, 8, 128).transpose(0, 1)
        q_ref = rope.apply(rms_norm(q_ref, qn, cfg.eps), pos0)
        k_ref = rope.apply(rms_norm(k_ref, kn, cfg.eps), pos0)
        assert torch.equal(vc[:, pos0:pos0 + T], v_ref)
        print(f"cuda:{gi} T={T} qkv_rope q  : {eq(q, q_ref)}")
        print(f"cuda:{gi} T={T} qkv_rope k  : {eq(kc[:, pos0:pos0 + T], k_ref)}")
        gu = bf(T, 2 * 12288)
        print(f"cuda:{gi} T={T} silu_mul    : {eq(ops.silu_mul(gu), F.silu(gu[:, :12288]) * gu[:, 12288:])}")
        # Gemma 3 fused path (forward_gemma3_fused): fp32-weight norms, sandwich residual, gemma QK-norm, gelu_mul
        g1, g2 = 1.0 + (bf(4096, sc=0.1)).float(), 1.0 + (bf(4096, sc=0.1)).float()
        print(f"cuda:{gi} T={T} norm f32w   : {eq(ops.rmsnorm(x, g1, cfg.eps, f32w=True), rms_norm_f32w(x, g1, cfg.eps))}")
        a = bf(T, 4096, sc=3.0)
        xo2, h2 = ops.sandwich(a, x, g1, cfg.eps, g2)
        x_ref = x + rms_norm_f32w(a, g1, cfg.eps)
        print(f"cuda:{gi} T={T} sandwich x  : {eq(xo2, x_ref)}")
        print(f"cuda:{gi} T={T} sandwich h  : {eq(h2, rms_norm_f32w(x_ref, g2, cfg.eps))}")
        gq, gk = bf(128, sc=0.1), bf(128, sc=0.1)
        kc.zero_(); vc.zero_()
        q = ops.qkv_rope(qkv, cfg, 1.0 + gq.float(), 1.0 + gk.float(), rope.cos, rope.sin, pos0, kc, vc, f32w=True)
        q_ref = rope.apply(gemma_norm(qkv[:, :4096].view(T, 32, 128).transpose(0, 1), gq, cfg.eps), pos0)
        k_ref = rope.apply(gemma_norm(qkv[:, 4096:5120].view(T, 8, 128).transpose(0, 1), gk, cfg.eps), pos0)
        print(f"cuda:{gi} T={T} gemma qk q  : {eq(q, q_ref)}")
        print(f"cuda:{gi} T={T} gemma qk k  : {eq(kc[:, pos0:pos0 + T], k_ref)}")
        gu3 = bf(T, 2 * 12288, sc=2.0)
        print(f"cuda:{gi} T={T} gelu_mul    : {eq(ops.gelu_mul(gu3), F.gelu(gu3[:, :12288], approximate='tanh') * gu3[:, 12288:])}")
        # GLM-4-MoE partial RoPE (first 64 of 128 rotate), with and without QK-norm
        cg = dataclasses.replace(cfg, arch="Glm4MoeForCausalLM", glm=True, rot_dim=64)
        rg = Rope(cg, 4096, d)
        for qk in (False, True):
            kc.zero_(); vc.zero_()
            q = ops.qkv_rope(qkv, cg, qn if qk else None, kn if qk else None, rg.cos, rg.sin, pos0, kc, vc)
            q_ref = qkv[:, :4096].view(T, 32, 128).transpose(0, 1)
            k_ref = qkv[:, 4096:5120].view(T, 8, 128).transpose(0, 1)
            if qk:
                q_ref, k_ref = rms_norm(q_ref, qn, cfg.eps), rms_norm(k_ref, kn, cfg.eps)
            assert torch.equal(vc[:, pos0:pos0 + T], qkv[:, 5120:].view(T, 8, 128).transpose(0, 1))
            print(f"cuda:{gi} T={T} part rope q{' (qk-norm)' if qk else ''}: {eq(q, rg.apply(q_ref, pos0))}")
            print(f"cuda:{gi} T={T} part rope k{' (qk-norm)' if qk else ''}: {eq(kc[:, pos0:pos0 + T], rg.apply(k_ref, pos0))}")
    def attn_f32(q, kc, vc, pos0, scale, W, sinks=None):
        """fp32 attention of q [H, T, hd] at positions pos0.. (window W, optional sink logits) -> [T, H * hd]."""
        H, T, hd = q.shape
        L, rep = pos0 + T, H // kc.shape[0]
        a = q.float() @ kc[:, :L].repeat_interleave(rep, 0).float().transpose(1, 2) * scale
        i = torch.arange(T, device=d)[:, None] + pos0
        j = torch.arange(L, device=d)[None, :]
        a = a.masked_fill(~((j <= i) & (j > i - W) if W else j <= i), float("-inf"))
        if sinks is not None:
            a = torch.cat([a, sinks.float().reshape(-1, 1, 1).expand(-1, T, 1)], -1)
        p = torch.softmax(a, -1)[..., :L]
        return (p @ vc[:, :L].repeat_interleave(rep, 0).float()).transpose(0, 1).reshape(T, -1)

    # gpt-oss decode (forward_gptoss_fused): attention with sinks vs Layer.attn_gptoss, expert activation, combine
    co = dataclasses.replace(cfg, arch="GptOssForCausalLM", gptoss=True, hidden=2880, heads=64, kv_heads=8,
                             head_dim=64, windows=[128, None])
    sinks = bf(64, sc=2.0)
    kc, vc = bf(8, 4096, 64, sc=4.0), bf(8, 4096, 64)
    for li, pos0 in ((0, 5), (0, 127), (0, 1000), (1, 0), (1, 300), (1, 3000)):
        lay = Layer(co, {}, index=li)
        q = bf(64, 1, 64, sc=4.0)
        ref = lay.attn_gptoss(q, kc, vc, pos0, {"sinks": sinks})
        j0 = max(0, pos0 - 127) if li == 0 else 0
        o = ops.sink_attention(q, kc, vc, sinks, j0, pos0 + 1, co.head_dim ** -0.5)
        rel = ((o.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
        assert rel < 2e-2, rel
        print(f"cuda:{gi} sink attn {'sliding' if li == 0 else 'full   '} L={pos0 + 1:4d}: {eq(o, ref)}, max rel {rel:.1e}")
        # split-K decode attention (fp32 softmax, spec/SPEC_44 §2.3) vs fp32 attention, the eager one's error for scale
        o = ops.decode_attention(q, kc, vc, pos0, co.head_dim ** -0.5, co.windows[li], sinks)
        f32 = attn_f32(q, kc, vc, pos0, co.head_dim ** -0.5, co.windows[li], sinks)
        rel = ((o.float() - f32).abs().max() / f32.abs().max()).item()
        re = ((ref.float() - f32).abs().max() / f32.abs().max()).item()
        assert rel < max(1e-2, re), (rel, re)
        print(f"cuda:{gi} decode attn (sinks) {'sliding' if li == 0 else 'full   '} L={pos0 + 1:4d}: max rel {rel:.1e} "
              f"(eager {re:.1e})")
    # split-K decode attention (spec/SPEC_44_decode_attention.md) vs fp32 attention; SDPA's own error for scale
    for H, KV, hd, T, L, W in ((32, 8, 128, 1, 1, None), (32, 8, 128, 1, 65, None), (32, 8, 128, 1, 4096, None),
                               (32, 8, 128, 1, 32768, None), (32, 8, 128, 3, 1000, None), (32, 8, 128, 16, 4096, None),
                               (16, 2, 128, 4, 300, None), (8, 8, 64, 1, 777, None), (8, 1, 256, 1, 2000, 512),
                               (8, 1, 256, 1, 300, 512), (8, 1, 256, 5, 9000, 512), (8, 1, 256, 1, 9000, None)):
        pos0 = L - T
        q, kc, vc = bf(H, T, hd, sc=3.0), bf(KV, L + 5, hd), bf(KV, L + 5, hd)
        sc = hd ** -0.5
        ref = attn_f32(q, kc, vc, pos0, sc, W)
        o = ops.decode_attention(q, kc, vc, pos0, sc, W)
        rel = ((o.float() - ref).abs().max() / ref.abs().max()).item()
        i = torch.arange(T, device=d)[:, None] + pos0
        j = torch.arange(L, device=d)[None, :]
        m = (j <= i) & (j > i - W) if W else j <= i
        sd = F.scaled_dot_product_attention(q[None], kc[None, :, :L], vc[None, :, :L], attn_mask=m, enable_gqa=True,
                                            scale=sc)[0].transpose(0, 1).reshape(T, -1)
        rs = ((sd.float() - ref).abs().max() / ref.abs().max()).item()
        assert rel < max(2e-2, 2 * rs), (rel, rs)
        print(f"cuda:{gi} decode attn H{H}/KV{KV} hd{hd} T={T} L={L} W={W}: max rel {rel:.1e} (sdpa {rs:.1e})")
    # batched decode (spec/SPEC_48 §3.1): rows at their own positions / KV slots of caches [slots, KV, ctx, hd];
    # qkv_rope bit-identical to one row at a time, decode attention to each sequence alone when the split is the
    # same (lengths <= SPLIT_MIN, or all equal), else within the fp32 attention's rounding
    S_, ctx_ = 5, 3000
    for H, KV, hd, W, sinks_, pos in ((32, 8, 128, None, None, [4, 100, 250, 7]), (32, 8, 128, None, None, [2999, 17, 1200]),
                                      (32, 8, 128, None, None, [900, 900, 900]), (64, 8, 64, 128, True, [5, 700, 2000]),
                                      (8, 1, 256, 512, None, [300, 2500, 9])):
        B = len(pos)
        slots = [4, 0, 2, 3][:B]
        cb = dataclasses.replace(cfg, heads=H, kv_heads=KV, head_dim=hd)
        rp = Rope(cb, ctx_, d)
        K1, V1 = bf(S_, KV, ctx_, hd), bf(S_, KV, ctx_, hd)
        K2, V2 = K1.clone(), V1.clone()
        qkv = bf(B, (H + 2 * KV) * hd)
        qn, kn = bf(hd, sc=0.1) + 1, bf(hd, sc=0.1) + 1
        bt = ops.Batch(pos, slots)
        qb = ops.qkv_rope(qkv, cb, qn, kn, rp.cos, rp.sin, bt, K1, V1)
        q1 = torch.cat([ops.qkv_rope(qkv[b:b + 1], cb, qn, kn, rp.cos, rp.sin, pos[b], K2[slots[b]], V2[slots[b]])
                        for b in range(B)], 1)
        assert torch.equal(qb, q1) and torch.equal(K1, K2) and torch.equal(V1, V2), "qkv_rope batch"
        sk = bf(H, sc=2.0) if sinks_ else None
        ob = ops.decode_attention(qb, K1, V1, bt, hd ** -0.5, W, sk)
        o1 = torch.cat([ops.decode_attention(qb[:, b:b + 1].contiguous(), K1[slots[b]], V1[slots[b]], pos[b], hd ** -0.5, W, sk)
                        for b in range(B)])
        spans = [min(p + 1, W) if W else p + 1 for p in pos]
        same = max(spans) <= ops.SPLIT_MIN or len(set(spans)) == 1
        rel = ((ob.float() - o1.float()).abs().max() / o1.float().abs().max()).item()
        assert (torch.equal(ob, o1) if same else rel < 2e-2), (same, rel)
        print(f"cuda:{gi} batched decode H{H}/KV{KV} hd{hd} W={W} pos={pos}: qkv_rope bit-identical, attention "
              f"{'bit-identical' if torch.equal(ob, o1) else f'max rel {rel:.1e}'}")
    E, I, ids = 32, 2880, torch.tensor([1, 4, 9, 30], device=d)
    y, bg = bf(4, 2 * I, sc=4.0), bf(E, 2 * I, sc=0.5)
    yb = y + bg[ids]
    gate, up = yb[:, :I].clamp(max=7.0), yb[:, I:].clamp(min=-7.0, max=7.0)
    print(f"cuda:{gi} gptoss glu  : {eq(ops.gptoss_glu(y, bg, ids, 1.702, 7.0), (up + 1) * (gate * torch.sigmoid(gate * 1.702)))}")
    y, bd, wt = bf(4, 2880), bf(E, 2880, sc=0.5), bf(4, sc=0.3).abs()
    assert torch.equal(ops.weighted_seq_sum(y, wt, bd, ids), ops.weighted_seq_sum(y + bd[ids], wt)), "wsum bias"
    yy, ww, ii = torch.cat([y, y.flip(0), 2 * y]), torch.cat([wt, wt.flip(0), wt]), torch.cat([ids, ids.flip(0), ids])
    many = ops.weighted_seq_sum(yy, ww, bd, ii, rows=3)
    G = y.shape[0]
    assert all(torch.equal(many[t:t + 1], ops.weighted_seq_sum(yy[t * G:(t + 1) * G], ww[t * G:(t + 1) * G], bd,
                                                            ii[t * G:(t + 1) * G])) for t in range(3)), "wsum rows"
    print(f"cuda:{gi} wsum + bias : bit-identical")
    ws = [bf(n, 4096, sc=0.02) for n in (4096, 1024, 1024)]
    m = zn4.concat([zn4.encode(w) for w in ws])
    out = torch.empty(6144 * 4096, dtype=torch.bfloat16, device=d)
    assert torch.equal(zn4.decode(m, 6144, 4096, out), torch.cat(ws)), "concat decode"
    print(f"cuda:{gi} zn4 concat: lossless")
print("OK")
