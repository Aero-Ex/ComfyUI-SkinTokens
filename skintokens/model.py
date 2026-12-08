import torch
import torch.nn as nn

import comfy.model_management
import comfy.model_prefetch
import comfy.utils
from comfy.ldm.hunyuan3d.vae import FourierEmbedder
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention
from comfy.text_encoders.llama import FixedKV, Qwen3_06B, RMSNorm, rope_matrix

from . import tokenizer as tk

TOKENS_PER_SKIN = 4
MESH_TOKENS = 512
COND_TOKENS = 384
SKIN_VOCAB = 8 ** 5  # FSQ, 5 dims x 8 levels
VOCAB = tk.VOCAB_SIZE + SKIN_VOCAB + 1
EOS = VOCAB - 1
MAX_LENGTH = 2048
KV_CHUNK = 256
DECODE_BUDGET = 512 << 20  # bytes of the widest decoder activation (MLP hidden) per query chunk


class PhaseFourierEmbedder(nn.Module):
    """Sin/cos frequency embedding with the phase-modulated (PMPE) term of the skin VAE.
    Upstream casts the VAE to bf16, rounding these buffers; the LLM was trained on and runs with the rounded values."""

    def __init__(self, num_freqs=8):
        super().__init__()
        i = torch.arange(1, num_freqs + 1, dtype=torch.float32)
        frequencies = 2.0 ** torch.arange(num_freqs, dtype=torch.float32) * torch.pi
        phase = (num_freqs ** (1.0 - i / num_freqs) + i / num_freqs) * torch.pi * 2
        self.register_buffer("frequencies", frequencies.bfloat16().float(), persistent=False)
        self.register_buffer("phase", phase.bfloat16().float(), persistent=False)

    def forward(self, x):
        embed = (x[..., None] * self.frequencies.to(x.device)).flatten(-2)
        phase = (x[..., None] * (torch.pi * 0.5) + self.phase.to(x.device)).flatten(-2)
        return torch.cat((x, embed.sin() + phase.sin(), embed.cos() + phase.cos()), dim=-1)


class Attention(nn.Module):
    def __init__(self, dim, heads, cross, dtype, device, operations):
        super().__init__()
        self.heads = heads
        self.comfy_attention = ComfyAttention()
        if cross:
            self.to_q = operations.Linear(dim, dim, bias=False, dtype=dtype, device=device)
            self.to_kv = operations.Linear(dim, dim * 2, bias=False, dtype=dtype, device=device)
        else:
            self.to_qkv = operations.Linear(dim, dim * 3, bias=False, dtype=dtype, device=device)
        self.to_out = operations.Linear(dim, dim, dtype=dtype, device=device)

    def forward(self, x, context=None):
        if context is None:
            q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        else:
            q = self.to_q(x)
            k, v = self.to_kv(context).chunk(2, dim=-1)
        q, k, v = AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v)
        return self.to_out(optimized_attention(q, k, v, self.heads, preferred_attention=self.comfy_attention))


class Block(nn.Module):
    """Pre-norm attention + GELU MLP block shared by the Michelangelo perceiver and the Tripo2-style skin VAE."""

    def __init__(self, dim, heads, cross, dtype, device, operations):
        super().__init__()
        self.norm1 = operations.LayerNorm(dim, dtype=dtype, device=device)
        self.norm_context = operations.LayerNorm(dim, dtype=dtype, device=device) if cross else None
        self.attn = Attention(dim, heads, cross, dtype, device, operations)
        self.norm2 = operations.LayerNorm(dim, dtype=dtype, device=device)
        self.mlp = nn.Sequential(
            operations.Linear(dim, dim * 4, dtype=dtype, device=device),
            nn.GELU(),
            operations.Linear(dim * 4, dim, dtype=dtype, device=device),
        )

    def forward(self, x, context=None):
        if context is not None:
            context = self.norm_context(context)
        x = x + self.attn(self.norm1(x), context)
        return x + self.mlp(self.norm2(x))


def run_blocks(blocks, x):
    queue = comfy.model_prefetch.make_prefetch_queue(list(blocks), x.device, {"prefetch_dynamic_vbars": True})
    for block in blocks:
        def core(block=block):
            nonlocal x
            x = block(x)
        comfy.model_prefetch.prefetch_queue_pop(queue, x.device, block, x.dtype, core=core, malloc_scope="block")
    comfy.model_prefetch.prefetch_queue_pop(queue, x.device, None, malloc_scope="block")
    return x


class PointPerceiver(nn.Module):
    """Cross-attends a farthest-point subset of the surface samples to all of them, then runs self-attention."""

    def __init__(self, dim, heads, depth, dtype, device, operations):
        super().__init__()
        self.proj_in = operations.Linear(54, dim, dtype=dtype, device=device)
        self.cross = Block(dim, heads, True, dtype, device, operations)
        self.blocks = nn.ModuleList([Block(dim, heads, False, dtype, device, operations) for _ in range(depth)])
        self.norm_out = operations.LayerNorm(dim, dtype=dtype, device=device)

    def forward(self, feats, query_index):
        data = self.proj_in(feats)
        x = self.cross(data[:, query_index], data)
        return self.norm_out(run_blocks(self.blocks, x))


class SkinVAE(nn.Module):
    """Decoder half of the FSQ skin VAE: 4 skin tokens + 384 shape tokens -> one bone's weight at every query point."""

    def __init__(self, dtype, device, operations):
        super().__init__()
        self.embedder = PhaseFourierEmbedder()
        self.cond_encoder = PointPerceiver(768, 12, 2, dtype, device, operations)
        self.cond_quant = operations.Linear(768, 512, dtype=dtype, device=device)
        self.fsq_out = operations.Linear(5, 512, dtype=dtype, device=device)
        self.post_quant = operations.Linear(512, 768, dtype=dtype, device=device)
        self.blocks = nn.ModuleList([Block(768, 12, False, dtype, device, operations) for _ in range(10)])
        self.cross = Block(768, 12, True, dtype, device, operations)
        self.proj_query = operations.Linear(54, 768, dtype=dtype, device=device)
        self.norm_out = operations.LayerNorm(768, dtype=dtype, device=device)
        self.proj_out = operations.Linear(768, 1, dtype=dtype, device=device)

    def decode(self, skin_ids, cond, feats, rows):
        """skin_ids [J, 4] FSQ indices, cond [1, 384, 512], feats [1, N, 54], rows: per joint the indices of the points
        to decode it at -> weights [N, J], zero where not decoded."""
        basis = 8 ** torch.arange(5, device=skin_ids.device)
        codes = ((skin_ids[..., None] // basis) % 8 - 4) / 4
        z = self.fsq_out(codes.to(cond.dtype))
        joints = z.shape[0]
        x = run_blocks(self.blocks, self.post_quant(torch.cat([z, cond.expand(joints, -1, -1)], dim=1)))
        chunk = max(1, DECODE_BUDGET // (4 * x.shape[-1] * x.element_size()))
        out = torch.zeros((feats.shape[1], joints), device=feats.device)
        for j, idx in enumerate(rows):
            for s in range(0, idx.shape[0], chunk):
                i = idx[s:s + chunk]
                q = self.proj_query(feats[:, i])
                out[i, j] = self.proj_out(self.norm_out(self.cross(q, x[j:j + 1]))).squeeze(-1)[0].float().sigmoid()
        return out


def rope_table(length, device):
    """Qwen3 RoPE (theta 1e6, head dim 128) rotation matrices for positions [0, length), using the bf16-rounded
    inv_freq buffer the upstream model was trained and runs with."""
    inv_freq = (1.0 / (1e6 ** (torch.arange(0, 128, 2, device=device).float() / 128))).bfloat16().float()
    freqs = torch.arange(length, device=device).float()[:, None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)[None, None]
    sin = emb.sin()
    return rope_matrix((emb.cos(), sin[..., :64], -sin[..., 64:]))


class SkinTokens(nn.Module):
    def __init__(self, dtype, device, operations, compute_dtype):
        super().__init__()
        self.dtype = compute_dtype
        self.mesh_embedder = FourierEmbedder(num_freqs=8, include_pi=False)
        self.mesh_encoder = PointPerceiver(512, 8, 8, dtype, device, operations)
        self.mesh_proj = operations.Linear(512, 896, dtype=dtype, device=device)
        self.mesh_norm = RMSNorm(896, eps=torch.finfo(torch.float32).eps, device=device, dtype=dtype)
        self.llm = Qwen3_06B({"vocab_size": VOCAB, "hidden_size": 896, "max_position_embeddings": 3192}, dtype, device, operations)
        self.llm.model.fixed_kv = compute_dtype == torch.bfloat16  # flash decode caches are bf16 only
        self.llm.model.prefetch_dynamic_vbars = True
        self.llm.model.graph_dynamic_vbar_blocks = True
        self.vae = SkinVAE(dtype, device, operations)

    def get_dynamic_vram__units(self):
        return self.llm.model.get_dynamic_vram__units()

    def encode(self, points, normals, mesh_query, cond_query):
        """Surface samples points/normals [1, N, 3] float32 -> LLM prefix [1, 512, 896] and skin VAE shape tokens [1, 384, 512]."""
        mesh_feats = torch.cat([self.mesh_embedder(points), normals], dim=-1).to(self.dtype)
        prefix = self.mesh_norm(self.mesh_proj(self.mesh_encoder(mesh_feats, mesh_query)))
        feats = torch.cat([self.vae.embedder(points), normals], dim=-1).to(self.dtype)
        cond = self.vae.cond_quant(self.vae.cond_encoder(feats, cond_query))
        return prefix, cond

    def skin_weights(self, skin_ids, cond, points, normals, rows):
        """Bone weights [N, J] at query points/normals [1, N, 3] from the skin tokens [J, 4], decoded for joint j only at points rows[j]."""
        feats = torch.cat([self.vae.embedder(points), normals], dim=-1).to(self.dtype)
        return self.vae.decode(skin_ids, cond, feats, rows)

    def generate(self, prefix, start_tokens, num_beams, top_k, top_p, temperature, repetition_penalty, seed):
        llm = self.llm.model
        device = prefix.device
        start = torch.tensor([start_tokens], device=device)
        embeds = torch.cat([prefix, llm.embed_tokens(start, out_dtype=self.dtype)], dim=1)
        length = embeds.shape[1]
        rope = rope_table(MAX_LENGTH, device)
        compile_allocations = comfy.model_prefetch.malloc_graph_enabled(device)
        graphs = compile_allocations and not comfy.model_management.args.disable_cuda_graphs
        state = {"caches": llm.init_kv_cache(1, length, device, self.dtype)}

        def logits_fn(tokens, beam_idx):
            if tokens is None:
                x, _, state["caches"] = llm(None, embeds=embeds, past_key_values=state["caches"], freqs_cis=rope[:, :, :length])
                if hasattr(llm.embed_tokens, "_v"):
                    # prefill's transients can evict body pages and lower the VBAR watermark: let the decode fault them back
                    comfy.model_management.reset_cast_buffers()
                    llm.embed_tokens._v[0].set_watermark(llm.embed_tokens._v[0].max_size)
                return self.llm.logits(x)[:, -1].float()
            caches = state["caches"]
            batch, index = tokens.shape[0], llm.get_past_len(caches)
            fixed = isinstance(caches[0], FixedKV)  # flash decode layout [B, T, H, D], else [B, H, T, D] tuples
            dim = 1 if fixed else 2
            if kv(caches[0])[0].shape[0] != batch or kv(caches[0])[0].shape[dim] <= index:
                # captured decode graphs hold the old cache pointers
                comfy.model_prefetch.cleanup_prefetch_queues()
                grown = llm.init_kv_cache(batch, index + KV_CHUNK, device, self.dtype)
                for new, old in zip(grown, caches):
                    for n, o in zip(kv(new), kv(old)):
                        n.narrow(dim, 0, index).copy_(o.narrow(dim, 0, index))
                if fixed:
                    grown[0].seqlen.fill_(index)
                    for c in grown:
                        c.index = index
                else:
                    grown = [(k, v, index) for k, v, _ in grown]
                caches = state["caches"] = grown
                if state.get("batch") != batch:
                    state.update(batch=batch, logits=torch.empty((batch, VOCAB), device=device),
                                 buffers=llm.init_decode_buffers(batch, device, self.dtype) if graphs and fixed else None)
            if beam_idx is not None:
                # the prompt part of the cache is the same in every beam
                for c in caches:
                    for t in kv(c):
                        t.narrow(dim, length, index - length).copy_(t.narrow(dim, length, index - length)[beam_idx])
            embeds_step = llm.embed_tokens(tokens[:, None], out_dtype=self.dtype)
            if compile_allocations:
                comfy.model_prefetch.malloc_graph_begin(device)
            x, _, state["caches"] = llm(None, embeds=embeds_step, past_key_values=caches, freqs_cis=rope[:, :, index:index + 1], decode_buffers=state["buffers"])
            state["logits"].copy_(self.llm.logits(x)[:, -1])
            del x
            if compile_allocations:
                comfy.model_prefetch.malloc_graph_end()
            return state["logits"]

        generator = torch.Generator(device=device).manual_seed(seed)
        try:
            return beam_sample(logits_fn, start_tokens, MAX_LENGTH - length, num_beams, top_k, top_p, temperature, repetition_penalty, generator)
        finally:
            comfy.model_prefetch.cleanup_prefetch_queues()


def kv(cache):
    return (cache.key, cache.value) if isinstance(cache, FixedKV) else cache[:2]


def process_scores(scores, seen, masks, repetition_penalty, temperature, top_k, top_p, min_keep):
    """transformers' processor chain for this model: repetition penalty, grammar mask, temperature, top-k, top-p."""
    if repetition_penalty != 1.0:
        scores = torch.where(seen, torch.where(scores < 0, scores * repetition_penalty, scores / repetition_penalty), scores)
    scores = scores + masks
    if temperature != 1.0:
        scores = scores / temperature
    if top_k > 0:
        k = min(max(top_k, min_keep), scores.shape[-1])
        scores = scores.masked_fill(scores < torch.topk(scores, k)[0][..., -1, None], float("-inf"))
    if top_p < 1.0:
        sorted_scores, sorted_idx = torch.sort(scores, descending=False)
        remove = sorted_scores.softmax(dim=-1).cumsum(dim=-1) <= (1 - top_p)
        remove[..., -min_keep:] = False
        scores = scores.masked_fill(remove.scatter(1, sorted_idx, remove), float("-inf"))
    return scores


def beam_sample(logits_fn, start_tokens, max_new, num_beams, top_k, top_p, temperature, repetition_penalty, generator):
    """Constrained sampling with the semantics of transformers' generate(do_sample=True): beam sampling when num_beams > 1.
    logits_fn(tokens, beam_idx) returns next-token logits [B, V]; tokens=None runs the prefill."""
    logits = logits_fn(None, None)
    device = logits.device
    masks = tk.state_masks(EOS, device)
    grammar = tk.Grammar(TOKENS_PER_SKIN)
    for t in start_tokens:
        grammar.push(t)
    pbar = comfy.utils.ProgressBar(max_new)

    if num_beams == 1:
        tokens = []
        seen = torch.zeros((1, VOCAB), dtype=torch.bool, device=device)
        for step in range(max_new):
            comfy.model_management.throw_exception_if_processing_interrupted()
            if step > 0:
                logits = logits_fn(torch.tensor([tokens[-1]], device=device), None)
            scores = process_scores(logits, seen, masks[grammar.state], repetition_penalty, temperature, top_k, top_p, 1)
            token = int(torch.multinomial(scores.softmax(dim=-1), 1, generator=generator))
            tokens.append(token)
            seen[0, token] = True
            grammar.push(token)
            pbar.update(1)
            if token == EOS:
                return tokens
        raise RuntimeError("SkinTokens did not finish the rig within the maximum sequence length.")

    beams_to_keep = 2 * num_beams
    run_scores = torch.full((num_beams,), -1e9, device=device)
    run_scores[0] = 0.0
    run_tokens = [[] for _ in range(num_beams)]
    run_grammar = [grammar.copy() for _ in range(num_beams)]
    seen = torch.zeros((num_beams, VOCAB), dtype=torch.bool, device=device)
    fin_scores = torch.full((num_beams,), -1e9, device=device)
    fin_tokens = [None] * num_beams
    fin_done = torch.zeros((num_beams,), dtype=torch.bool, device=device)
    improvable = True
    logits = logits.expand(num_beams, -1)
    for step in range(max_new):
        comfy.model_management.throw_exception_if_processing_interrupted()
        states = torch.tensor([g.state for g in run_grammar], device=device)
        scores = process_scores(logits.log_softmax(dim=-1), seen, masks[states], repetition_penalty, temperature, top_k, top_p, 2)
        flat = (scores + run_scores[:, None]).reshape(1, -1)
        pick = torch.multinomial(flat.softmax(dim=-1), beams_to_keep, generator=generator)
        cand_scores, order = flat.gather(1, pick).sort(dim=-1, descending=True)
        pick = pick.gather(1, order)[0]
        cand_scores = cand_scores[0]
        cand_beam = pick // VOCAB
        cand_token = pick % VOCAB
        hits = (cand_token == EOS) | (step + 1 >= max_new)

        keep = torch.topk(cand_scores + hits.float() * -1e9, num_beams)[1]
        # finished hypotheses: only the top num_beams candidates count, scored with length penalty 1
        top = torch.arange(beams_to_keep, device=device) < num_beams
        just = hits & top
        fin_cand = cand_scores / (step + 1) + (~just).float() * -1e9 + (0.0 if improvable else -1e9)
        merged = torch.topk(torch.cat([fin_scores, fin_cand]), num_beams)[1]

        cand_beam_l, cand_token_l, merged_l, keep_l = cand_beam.tolist(), cand_token.tolist(), merged.tolist(), keep.tolist()
        new_fin = []
        for m in merged_l:
            if m < num_beams:
                new_fin.append(fin_tokens[m])
            else:
                c = m - num_beams
                new_fin.append(run_tokens[cand_beam_l[c]] + [cand_token_l[c]])
        fin_scores = torch.cat([fin_scores, fin_cand])[merged]
        fin_done = torch.cat([fin_done, just])[merged]
        fin_tokens = new_fin

        src = cand_beam[keep]
        run_scores = (cand_scores + hits.float() * -1e9)[keep]
        new_tokens, new_grammar = [], []
        for c in keep_l:
            b, t = cand_beam_l[c], cand_token_l[c]
            new_tokens.append(run_tokens[b] + [t])
            g = run_grammar[b].copy()
            g.push(t)
            new_grammar.append(g)
        run_tokens, run_grammar = new_tokens, new_grammar
        seen = seen[src]
        seen[torch.arange(num_beams, device=device), cand_token[keep]] = True
        pbar.update(1)

        # transformers' early stop heuristic (early_stopping=False): stop once no running beam can beat the worst finished one
        worst = torch.where(fin_done, fin_scores.min(), torch.full_like(fin_scores, -1e9))
        improvable = improvable and bool((run_scores[0] / (step + 1) > worst).any())
        if not improvable or bool(hits.all()):
            break
        logits = logits_fn(cand_token[keep], src)

    if not bool(fin_done[0]):
        raise RuntimeError("SkinTokens did not finish the rig within the maximum sequence length.")
    return fin_tokens[0]
