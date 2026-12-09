"""
Write the reference data the C tests compare against.

A small PyTorch Llama (the same math as llm-zero-to-hero/04-gpt-to-llama) runs on
stories15M in float32 on the CPU and dumps raw little-endian files:

  ref/ops/     inputs + expected outputs for each op       (test_ops.c)
  ref/model/   intermediates, logits and greedy output      (test_model.c)

Usage:
    python tools/export_ref.py
    python tools/export_ref.py --check PATH/TO/reference.pt   # also compare with your own reference

float32 files are "<f4", token ids are "<i4". Shapes are listed when the script runs.
"""

import argparse
import math
import os

import sentencepiece as spm
import torch
import torch.nn.functional as F

from export_model import load_checkpoint

PROMPT = "Once upon a time"
N_GEN = 50          # greedy tokens generated after the prompt
EPS = 1e-5
THETA = 10000.0


# ---------------------------------------------------------------- reference model

def rmsnorm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(x, positions):
    """x: (T, n_heads, head_size). Rotates neighbor pairs (x[2i], x[2i+1])."""
    hs = x.shape[-1]
    freqs = 1.0 / (THETA ** (torch.arange(0, hs, 2).float() / hs))       # (hs/2,)
    angles = positions.float()[:, None] * freqs[None, :]                   # (T, hs/2)
    cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]          # (T, 1, hs/2)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)


class Llama:
    def __init__(self, cfg, sd):
        self.cfg, self.sd = cfg, {k: v.float() for k, v in sd.items()}
        self.trace = {}     # layer-0 intermediates of the last forward()

    def w(self, name, layer=None):
        return self.sd[name if layer is None else f"layers.{layer}.{name}"]

    def forward(self, ids):
        """ids: (T,) -> logits (T, vocab). Full causal pass over the sequence."""
        c = self.cfg
        T, H = len(ids), c["n_heads"]
        hs = c["dim"] // H
        pos = torch.arange(T)
        mask = torch.full((T, T), float("-inf")).triu(1)

        x = self.w("tok_embeddings.weight")[ids]
        self.trace = {"emb": x.clone()}
        for l in range(c["n_layers"]):
            h = rmsnorm(x, self.w("attention_norm.weight", l))
            q = (h @ self.w("attention.wq.weight", l).T).view(T, H, hs)
            k = (h @ self.w("attention.wk.weight", l).T).view(T, H, hs)
            v = (h @ self.w("attention.wv.weight", l).T).view(T, H, hs)
            q, k = rope(q, pos), rope(k, pos)

            att = torch.einsum("thd,shd->hts", q, k) / math.sqrt(hs) + mask   # (H, T, T)
            out = torch.einsum("hts,shd->thd", att.softmax(-1), v).reshape(T, -1)
            x = x + out @ self.w("attention.wo.weight", l).T
            if l == 0:
                self.trace.update(q0=q.reshape(T, -1), k0=k.reshape(T, -1), v0=v.reshape(T, -1),
                                  after_attn0=x.clone())

            h = rmsnorm(x, self.w("ffn_norm.weight", l))
            g = F.silu(h @ self.w("feed_forward.w1.weight", l).T) * (h @ self.w("feed_forward.w3.weight", l).T)
            x = x + g @ self.w("feed_forward.w2.weight", l).T
            if l == 0:
                self.trace["layer0_out"] = x.clone()

        x = rmsnorm(x, self.w("norm.weight"))
        self.trace["final_norm"] = x.clone()
        return x @ self.w("tok_embeddings.weight").T       # weight tying


# ---------------------------------------------------------------- writing

def save(folder, name, t, dtype="<f4"):
    t.detach().contiguous().numpy().astype(dtype).tofile(os.path.join(folder, name + ".bin"))
    print(f"  {folder}/{name:16s} {str(tuple(t.shape)):14s} {dtype}")


def export_ops(folder, cfg):
    os.makedirs(folder, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    dim, hidden, H = cfg["dim"], cfg["hidden_dim"], cfg["n_heads"]

    x, w = torch.randn(dim, generator=g), torch.randn(dim, generator=g)
    save(folder, "rmsnorm_x", x); save(folder, "rmsnorm_w", w); save(folder, "rmsnorm_out", rmsnorm(x, w))

    W, x = torch.randn(hidden, dim, generator=g), torch.randn(dim, generator=g)
    save(folder, "matmul_W", W); save(folder, "matmul_x", x); save(folder, "matmul_out", W @ x)

    x = 5 * torch.randn(37, generator=g)                     # odd length, large values
    save(folder, "softmax_x", x); save(folder, "softmax_out", x.softmax(-1))

    x = torch.randn(dim, generator=g)                        # one q vector, all heads, position 7
    out = rope(x.view(1, H, dim // H), torch.tensor([7])).reshape(-1)
    save(folder, "rope_x", x); save(folder, "rope_out", out)

    a, b = torch.randn(hidden, generator=g), torch.randn(hidden, generator=g)
    save(folder, "swiglu_a", a); save(folder, "swiglu_b", b); save(folder, "swiglu_out", F.silu(a) * b)


@torch.no_grad()
def export_model_ref(folder, model, sp):
    os.makedirs(folder, exist_ok=True)
    ids = torch.tensor([sp.bos_id()] + sp.encode(PROMPT))

    logits = model.forward(ids)
    save(folder, "prompt_ids", ids, "<i4")
    for name in ["emb", "q0", "k0", "v0", "after_attn0", "layer0_out", "final_norm"]:
        save(folder, name, model.trace[name])
    save(folder, "logits", logits[-1])                       # last prompt position

    seq = ids.tolist()
    for _ in range(N_GEN):
        seq.append(int(model.forward(torch.tensor(seq))[-1].argmax()))
    gen = torch.tensor(seq[len(ids):])
    save(folder, "greedy_ids", gen, "<i4")

    text = sp.decode(seq[1:])                                # prompt + generated, no BOS
    with open(os.path.join(folder, "greedy_text.txt"), "w") as f:
        f.write(text)
    print("\n" + text + "\n")
    return ids, logits, gen


def check_against(path, ids, layer0_out, logits_last, gen):
    """Compare with the reference.pt saved by your PyTorch Llama."""
    r = torch.load(path, map_location="cpu")
    print(f"comparing with {path}")
    print("  prompt_ids  equal:", torch.equal(r["prompt_ids"].long(), ids))
    print("  layer0_out  max abs diff: %.2e" % (r["layer0_out"].float() - layer0_out).abs().max())
    print("  logits      max abs diff: %.2e" % (r["logits"].float() - logits_last).abs().max())
    g = r["greedy_ids"].long()
    full = torch.cat([ids, gen])
    same = torch.equal(g, gen[: len(g)]) or torch.equal(g, full[: len(g)])
    print("  greedy_ids  equal:", same)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="models/stories15M.pt")
    p.add_argument("--tokenizer", default="models/tokenizer.model")
    p.add_argument("--check", help="optional: your reference.pt to compare against")
    a = p.parse_args()

    torch.set_num_threads(1)                                 # deterministic sums
    cfg, sd = load_checkpoint(a.checkpoint)
    sp = spm.SentencePieceProcessor(model_file=a.tokenizer)
    model = Llama(cfg, sd)

    export_ops("ref/ops", cfg)
    ids, logits, gen = export_model_ref("ref/model", model, sp)
    if a.check:
        with torch.no_grad():
            model.forward(ids)                               # refresh the layer-0 trace
        check_against(a.check, ids, model.trace["layer0_out"], logits[-1], gen)


if __name__ == "__main__":
    main()
