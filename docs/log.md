# Optimization log

One row per change, measured with `python3 bench/run.py "<label>"` (median of 5 runs,
stories15M, 1 thread unless noted). Full data in `bench/results.csv`.

Tokens/J: CPU = CPU power from powermetrics; Mac = whole-Mac power above idle (includes DRAM).

| Commit | Change | Prefill tok/s | Decode tok/s | Peak MB | Perplexity | Top-1 | Tokens/J CPU | Tokens/J Mac |
|---|---|---|---|---|---|---|---|---|
| baseline | baseline fp32 | 115.2 | 110.9 | 64 | 4.5948 | 100.0% | 47.0 | 23.7 |
