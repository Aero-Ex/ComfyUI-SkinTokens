"""Convert the SkinTokens release checkpoint (VAST-AI/SkinTokens experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt)
into the single safetensors file the ComfyUI nodes load (place it in models/checkpoints).

    python convert_skintokens.py grpo_1400.ckpt skintokens_bf16.safetensors
    python convert_skintokens.py --int8 grpo_1400.ckpt skintokens_int8_convrot.safetensors

--int8 stores the LLM linears as per-row INT8 with ConvRot (needs CUDA).
"""
import argparse
import json
import re

import torch
from comfy_kitchen.tensor import QuantizedTensor
from safetensors.torch import save_file

INT8_LINEAR = re.compile(r"^llm\.model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight$")


def heads_to_blocks(w, heads, parts):
    """Upstream splits fused projections per head ([h][q|k|v][d]); reorder rows to [q|k|v][h][d]."""
    return w.reshape(heads, parts, -1, w.shape[-1]).transpose(0, 1).reshape(w.shape)


def block(sd, out, src, dst, heads, cross, michelangelo):
    if michelangelo:
        names = {"norm1": "ln_1", "norm_context": "ln_2", "norm2": "ln_3" if cross else "ln_2", "mlp.0": "mlp.c_fc", "mlp.2": "mlp.c_proj", "attn.to_out": "attn.c_proj"}
        if cross:
            out[f"{dst}.attn.to_q.weight"] = sd[f"{src}.attn.c_q.weight"]
            out[f"{dst}.attn.to_kv.weight"] = heads_to_blocks(sd[f"{src}.attn.c_kv.weight"], heads, 2)
        else:
            out[f"{dst}.attn.to_qkv.weight"] = heads_to_blocks(sd[f"{src}.attn.c_qkv.weight"], heads, 3)
    else:
        a = "attn2" if cross else "attn1"
        names = {"norm1": "norm2" if cross else "norm1", "norm_context": f"{a}.norm_cross", "norm2": "norm3", "mlp.0": "ff.net.0.proj", "mlp.2": "ff.net.2", "attn.to_out": f"{a}.to_out.0"}
        if cross:
            out[f"{dst}.attn.to_q.weight"] = sd[f"{src}.{a}.to_q.weight"]
            kv = torch.cat([sd[f"{src}.{a}.to_k.weight"], sd[f"{src}.{a}.to_v.weight"]])
            out[f"{dst}.attn.to_kv.weight"] = heads_to_blocks(kv, heads, 2)
        else:
            qkv = torch.cat([sd[f"{src}.{a}.to_q.weight"], sd[f"{src}.{a}.to_k.weight"], sd[f"{src}.{a}.to_v.weight"]])
            out[f"{dst}.attn.to_qkv.weight"] = heads_to_blocks(qkv, heads, 3)
    for new, old in names.items():
        if new == "norm_context" and not cross:
            continue
        for p in ("weight", "bias"):
            out[f"{dst}.{new}.{p}"] = sd[f"{src}.{old}.{p}"]


def convert(sd):
    out = {}
    me = "mesh_encoder.encoder"
    for p in ("weight", "bias"):
        out[f"mesh_encoder.proj_in.{p}"] = sd[f"{me}.input_proj.{p}"]
        out[f"mesh_encoder.norm_out.{p}"] = sd[f"{me}.ln_post.{p}"]
        out[f"mesh_proj.{p}"] = sd[f"output_proj.0.{p}"]
    out["mesh_norm.weight"] = sd["output_proj.1.weight"]
    block(sd, out, f"{me}.cross_attn", "mesh_encoder.cross", 8, True, True)
    for i in range(8):
        block(sd, out, f"{me}.self_attn.resblocks.{i}", f"mesh_encoder.blocks.{i}", 8, False, True)

    v = "vae.model"
    for p in ("weight", "bias"):
        out[f"vae.cond_encoder.proj_in.{p}"] = sd[f"{v}.cond_encoder.proj_in.{p}"]
        out[f"vae.cond_encoder.norm_out.{p}"] = sd[f"{v}.cond_encoder.norm_out.{p}"]
        for name in ("cond_quant", "post_quant"):
            out[f"vae.{name}.{p}"] = sd[f"{v}.{name}.{p}"]
        for name in ("proj_query", "norm_out", "proj_out"):
            out[f"vae.{name}.{p}"] = sd[f"{v}.decoder.{name}.{p}"]
        out[f"vae.fsq_out.{p}"] = sd[f"{v}.FSQ.project_out.{p}"]
    block(sd, out, f"{v}.cond_encoder.blocks.0", "vae.cond_encoder.cross", 12, True, False)
    for i in range(2):
        block(sd, out, f"{v}.cond_encoder.blocks.{i + 1}", f"vae.cond_encoder.blocks.{i}", 12, False, False)
    for i in range(10):
        block(sd, out, f"{v}.decoder.blocks.{i}", f"vae.blocks.{i}", 12, False, False)
    block(sd, out, f"{v}.decoder.blocks.10", "vae.cross", 12, True, False)

    if not torch.equal(sd["transformer.lm_head.weight"], sd["transformer.model.embed_tokens.weight"]):
        raise ValueError("expected tied LM head and input embeddings")
    for k, t in sd.items():
        if k.startswith("transformer.model."):
            out["llm.model." + k[len("transformer.model."):]] = t
    return {k: t.to(torch.bfloat16).contiguous() for k, t in out.items()}


def quantize_int8(out):
    for key in [k for k in out if INT8_LINEAR.match(k)]:
        weight = out.pop(key)
        groupsize = 256 if weight.shape[-1] % 256 == 0 else 64  # ConvRot groups are powers of 4
        q = QuantizedTensor.from_float(weight.cuda(), "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=groupsize).state_dict(key)
        out.update({k: t.cpu().contiguous() for k, t in q.items()})
        config = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": groupsize}
        out[key[:-len("weight")] + "comfy_quant"] = torch.tensor(list(json.dumps(config).encode("utf-8")), dtype=torch.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    parser.add_argument("--int8", action="store_true", help="INT8 ConvRot LLM linears (needs CUDA)")
    args = parser.parse_args()
    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    out = convert(sd)
    if args.int8:
        quantize_int8(out)
    save_file(out, args.output)


if __name__ == "__main__":
    main()
