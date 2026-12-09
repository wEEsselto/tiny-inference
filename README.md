# tiny-inference

A Llama inference engine in plain C, made faster one measured step at a time.
Runs Karpathy's `stories15M` (llama2.c) on a MacBook Air (Apple Silicon, CPU only).

**Status:** phase 1 done. A correct fp32 engine that matches a PyTorch reference:
layer 0 to ~1e-6, logits to ~3e-5, greedy output token for token.

## Build and run

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
# put stories15M.pt and tokenizer.model (both from llama2.c) into models/
make data                  # models/model.bin, models/tok.bin, ref/
make test                  # every op, then the whole model, against PyTorch
make release && ./build/tiny -p "Once upon a time" -n 100
```

Options: `-m` model, `-t` tokenizer, `-p` prompt, `-n` tokens to generate.

## Layout

| Path | What |
|---|---|
| `src/ops.c` | the math kernels: rmsnorm, matmul, softmax, rope, swiglu |
| `src/model.c` | loading `model.bin`, KV cache, forward pass |
| `src/tokenizer.c` | BPE encode, decode |
| `src/sampler.c` | greedy sampling |
| `src/main.c` | command line, generation loop |
| `tests/` | `test_ops`, `test_model` |
| `tools/` | Python: export weights, tokenizer and reference data |
| `docs/phase1.md` | walkthrough of the forward pass |
| `docs/log.md` | optimization log: one row per change, with measurements |

## Plan

1. Correct engine in C ✅
2. Benchmark setup: prefill/decode tok/s, peak memory, energy, accuracy
3. Optimizations: compiler flags, profiling, roofline, NEON, threads, int8, prefill as GEMM
