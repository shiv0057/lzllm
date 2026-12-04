"""balanced policy: which tensors go to EH (CPU only, spec/SPEC_20_moe_compression.md).

  * MoE: routed experts (read by top_k / E of the tokens) go to EH before lm_head / attention (read every token)
  * tensors the engine never loads (_src/) are always EH and do not count against the budget
  * the token embedding stays ZN4-RS
  * a layer's routed experts switch together (grouped expert GEMV needs one format per layer)
  * dense models (no experts): largest saving first, as before"""
from lzllm.compress import DROPPED, EMBED, choose, read_fraction

fails = 0


def ok(tag, cond):
    global fails
    fails += not cond
    print(f"{'ok  ' if cond else 'FAIL'} {tag}")


fr = read_fraction({"num_experts": 128, "num_experts_per_tok": 8})
ok("read fraction: routed expert = 8/128", fr("model.layers.3.mlp.experts.17.gate_up_proj.weight") == 8 / 128)
ok("read fraction: shared expert / attention = 1", fr("model.layers.3.mlp.shared_expert.gate_proj.weight") == 1
   and fr("model.layers.3.self_attn.q_proj.weight") == 1)
ok("read fraction: Qwen3.5 text_config, Mixtral block_sparse_moe",
   read_fraction({"text_config": {"num_experts": 256, "num_experts_per_tok": 8}})("model.layers.0.mlp.experts.1.down_proj.weight") == 8 / 256
   and read_fraction({"num_local_experts": 8, "num_experts_per_tok": 2})("model.layers.0.block_sparse_moe.experts.1.w1.weight") == 2 / 8)
ok("read fraction: dense model = 1", read_fraction({"hidden_size": 4096})("model.layers.0.mlp.down_proj.weight") == 1)

ex = [f"model.layers.0.mlp.experts.{e}.down_proj.weight" for e in range(4)]
est = {EMBED: {"raw": 100, "zn4": 75, "eh": 60},
       "lm_head.weight": {"raw": 100, "zn4": 75, "eh": 70},
       "model.layers.0.self_attn.q_proj.weight": {"raw": 40, "zn4": 30, "eh": 27},
       DROPPED + "mtp.layers.0.mlp.experts.0.down_proj.weight": {"raw": 80, "zn4": 60, "eh": 54},
       **{k: {"raw": 8, "zn4": 6, "eh": 5.4} for k in ex}}
loaded_zn4 = 75 + 75 + 30 + 4 * 6
f = choose(est, "balanced", loaded_zn4 - 2, fr)
ok("MoE: experts go to EH first, lm_head / attention stay ZN4-RS",
   all(f[k] == "eh" for k in ex) and f["lm_head.weight"] == "zn4" and f["model.layers.0.self_attn.q_proj.weight"] == "zn4")
ok("_src/ tensors are EH", f[DROPPED + "mtp.layers.0.mlp.experts.0.down_proj.weight"] == "eh")
ok("embedding stays ZN4-RS", f[EMBED] == "zn4")
f = choose(est, "balanced", loaded_zn4, fr)
ok("budget met by the loaded weights alone: nothing loaded changes", all(f[k] == "zn4" for k in est if not k.startswith(DROPPED)))
f = choose({k: v for k, v in est.items() if not k.startswith(DROPPED)}, "balanced", loaded_zn4 - 3)
ok("dense weighting (no frac): largest saving first (lm_head)", f["lm_head.weight"] == "eh" and all(f[k] == "zn4" for k in ex))

two = {f"model.layers.{l}.mlp.experts.{e}.{p}.weight": {"raw": 8, "zn4": 6, "eh": 5 + 0.1 * l}
       for l in range(2) for e in range(4) for p in ("gate_up_proj", "down_proj")}
f = choose(two, "balanced", 6 * 16 - 1, fr)
lay = [{f[k] for k in two if f".layers.{l}." in k} for l in range(2)]
ok("one expert's saving is enough, but the whole layer switches; the other layer stays ZN4-RS",
   lay == [{"eh"}, {"zn4"}])
print("-> all passed" if not fails else f"-> {fails} FAILED")
