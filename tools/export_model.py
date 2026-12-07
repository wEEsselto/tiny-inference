"""
Export Karpathy's llama2.c checkpoint (stories15M.pt) to tiny-inference's model.bin.

Usage:
    python tools/export_model.py                       # models/stories15M.pt -> models/model.bin
    python tools/export_model.py IN.pt OUT.bin

File format v1 (all little-endian)
----------------------------------
Header, 64 bytes:
  offset  0  char[4]  magic "TINY"
  offset  4  int32    version (= 1)
  offset  8  int32    dim
  offset 12  int32    hidden_dim
  offset 16  int32    n_layers
  offset 20  int32    n_heads
  offset 24  int32    n_kv_heads
  offset 28  int32    vocab_size
  offset 32  int32    max_seq_len
  offset 36  zeros up to offset 64

Weights, float32, row-major, starting at offset 64, in this order.
Matrices keep PyTorch's nn.Linear layout (out_features, in_features),
so y = W @ x reads W row by row.
  tok_embeddings  (vocab_size, dim)          also the classifier (weight tying)
  attention_norm  (n_layers, dim)
  wq              (n_layers, dim, dim)
  wk              (n_layers, kv_dim, dim)    kv_dim = n_kv_heads * (dim / n_heads)
  wv              (n_layers, kv_dim, dim)
  wo              (n_layers, dim, dim)
  ffn_norm        (n_layers, dim)
  w1              (n_layers, hidden_dim, dim)
  w2              (n_layers, dim, hidden_dim)
  w3              (n_layers, hidden_dim, dim)
  norm            (dim,)
RoPE tables are not stored; the engine computes them.
"""

import argparse
import struct

import numpy as np
import torch

MAGIC = b"TINY"
VERSION = 1
HEADER_SIZE = 64
CONFIG_KEYS = ["dim", "hidden_dim", "n_layers", "n_heads", "n_kv_heads", "vocab_size", "max_seq_len"]

# (name in file, key in the state dict), stacked over all layers
PER_LAYER = [
    ("attention_norm", "layers.{}.attention_norm.weight"),
    ("wq", "layers.{}.attention.wq.weight"),
    ("wk", "layers.{}.attention.wk.weight"),
    ("wv", "layers.{}.attention.wv.weight"),
    ("wo", "layers.{}.attention.wo.weight"),
    ("ffn_norm", "layers.{}.ffn_norm.weight"),
    ("w1", "layers.{}.feed_forward.w1.weight"),
    ("w2", "layers.{}.feed_forward.w2.weight"),
    ("w3", "layers.{}.feed_forward.w3.weight"),
]


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    args = ckpt["model_args"]
    # checkpoints saved after torch.compile carry this prefix
    sd = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    cfg = {
        "dim": args["dim"],
        "hidden_dim": sd["layers.0.feed_forward.w1.weight"].shape[0],  # not stored in model_args
        "n_layers": args["n_layers"],
        "n_heads": args["n_heads"],
        "n_kv_heads": args.get("n_kv_heads") or args["n_heads"],
        "vocab_size": args["vocab_size"],
        "max_seq_len": args["max_seq_len"],
    }
    if "output.weight" in sd:
        assert torch.equal(sd["output.weight"], sd["tok_embeddings.weight"]), "classifier is not tied"
    return cfg, sd


def tensors_in_order(cfg, sd):
    """Yield (name, float32 tensor) in file order."""
    yield "tok_embeddings", sd["tok_embeddings.weight"].float()
    for name, key in PER_LAYER:
        yield name, torch.stack([sd[key.format(i)] for i in range(cfg["n_layers"])]).float()
    yield "norm", sd["norm.weight"].float()


def pack_header(cfg):
    header = struct.pack("<4s8i", MAGIC, VERSION, *(cfg[k] for k in CONFIG_KEYS))
    return header + b"\0" * (HEADER_SIZE - len(header))


def export(cfg, sd, out_path):
    with open(out_path, "wb") as f:
        f.write(pack_header(cfg))
        for name, t in tensors_in_order(cfg, sd):
            f.write(t.detach().contiguous().numpy().astype("<f4").tobytes())
            print(f"  {name:15s} {str(tuple(t.shape)):22s} {t.numel():>10,d}")


def verify(cfg, sd, out_path):
    data = open(out_path, "rb").read()

    magic, version, *values = struct.unpack_from("<4s8i", data, 0)
    assert magic == MAGIC, f"bad magic {magic}"
    assert version == VERSION, f"bad version {version}"
    assert dict(zip(CONFIG_KEYS, values)) == cfg, "config mismatch"

    n_params = sum(t.numel() for _, t in tensors_in_order(cfg, sd))
    assert len(data) == HEADER_SIZE + 4 * n_params, "file size mismatch"

    offset = HEADER_SIZE
    for name, t in tensors_in_order(cfg, sd):
        arr = np.frombuffer(data, dtype="<f4", count=t.numel(), offset=offset).reshape(t.shape)
        assert torch.equal(torch.from_numpy(arr.copy()), t), f"{name} differs"
        offset += 4 * t.numel()
    assert offset == len(data)
    return n_params


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", nargs="?", default="models/stories15M.pt")
    p.add_argument("out", nargs="?", default="models/model.bin")
    a = p.parse_args()

    cfg, sd = load_checkpoint(a.checkpoint)
    print("config:", cfg)
    export(cfg, sd, a.out)
    n_params = verify(cfg, sd, a.out)
    print(f"OK: {n_params:,d} params, {HEADER_SIZE + 4 * n_params:,d} bytes -> {a.out}")


if __name__ == "__main__":
    main()