# Phase 1 walkthrough

How one token goes through the engine. Read alongside `src/model.c`.

## Data

- **Weights** (`Model`): one `malloc`'d buffer of 15.2M floats (60 MB). `Weights` holds 11 pointers into it.
  Layer `l` of a stacked tensor starts at `w->wq + l * rows * cols`.
- **Activations** (`RunState`): small vectors for the current token, allocated once.
  `forward()` never allocates.
- **KV cache**: `key_cache` and `value_cache`, each `(n_layers, max_seq_len, kv_dim)`.
  Row `(l, t)` holds the key/value of the token at position `t` in layer `l`.
  That is 6 × 256 × 288 floats = 1.8 MB each.

Every matrix is row-major `(rows, cols)`: element `(i, j)` is `W[i * cols + j]`.

## One forward step: `forward(m, s, token, pos)`

```
x = tok_embeddings[token]                         embed()            (288)
for each layer l:                                 attention_block()
    xb  = rmsnorm(x) * attention_norm[l]
    q   = wq[l] @ xb                              (288)
    k   = wk[l] @ xb  -> key_cache[l][pos]        written in place
    v   = wv[l] @ xb  -> value_cache[l][pos]
    rope(q), rope(k)                              rotate pairs (2i, 2i+1) by pos * freq_i
    per head h (48 floats each):
        att[t] = q_h . k_h[t] / sqrt(48)          t = 0 .. pos
        att    = softmax(att)
        xb_h   = sum_t att[t] * v_h[t]
    x  += wo[l] @ xb                              residual
                                                  ffn_block()
    xb  = rmsnorm(x) * ffn_norm[l]
    hb  = silu(w1[l] @ xb) * (w3[l] @ xb)         (768)
    x  += w2[l] @ hb                              residual
x = rmsnorm(x) * norm                             classify()
logits = tok_embeddings @ x                       (32000)   weight tying
```

Positions must come in order 0, 1, 2, …, because position `pos` reads the cache rows
`0 .. pos` written by the earlier calls. That is the whole point of the KV cache:
each step computes k and v once for the new token only, and attention reuses the old ones.

## Generation (`main.c`)

```
ids = encode(prompt)                  BOS + BPE tokens
for pos = 0, 1, ...:
    logits = forward(token, pos)
    next = (pos < n_prompt - 1) ? ids[pos + 1]      prefill: just feed the prompt
                                : argmax(logits)    decode: greedy
    print decode(token, next); token = next
```

Prefill and decode run the same code here: one token per `forward()`. Phase 3 (O9)
turns prefill into matrix × matrix.

## Where the time goes (expected, check in O2)

Per token, the matmuls touch every weight once: ~15.2M multiply-adds, with 60 MB read.
The classifier alone (`32000 × 288`) is 9.2M of them, about 60% of all weights.
Attention over the cache is tiny at 256 positions. So: matmul is everything, and
it is limited by memory bandwidth, not arithmetic.

## Tokenizer (`tokenizer.c`)

1. Prepend a space ("dummy prefix"), then one token per UTF-8 character
   (unknown characters become byte tokens `<0x..>`, ids 3..258).
2. Repeatedly merge the adjacent pair whose merged piece has the highest score.
3. Decode: look up the piece; drop the leading space after BOS; print byte tokens as raw bytes.

## Tests

| Test | Checks | Typical error |
|---|---|---|
| `test_ops` | each op on random inputs | 1e-7 … 3e-5 |
| `test_model` 1 | `encode("Once upon a time")` | exact |
| `test_model` 2 | layer 0 piece by piece, all 5 positions | ≤ 6e-6 |
| `test_model` 3 | logits after the prompt | ~3e-5 |
| `test_model` 4 | 50 greedy tokens and their text | exact |

Errors come from float32 sums in a different order than PyTorch. They must stay
small after every optimization: `make test` is the gate for each phase-3 commit.
