# Phase 2: how we measure

One command per measurement: `python3 bench/run.py "<what changed>"`.
It builds `build/bench` with the release flags and appends one row to `bench/results.csv`.

## Metrics

| Metric | How | Why |
|---|---|---|
| prefill tok/s | time to feed 64 prompt tokens | speed of reading the prompt |
| decode tok/s | time to generate the next 128 tokens, greedy | speed users feel; the main target |
| min / max | over `--runs` (default 5) after 1 warm-up | spread > ~3% means noisy conditions |
| peak memory | `getrusage` max RSS | weights (60 MB fp32) dominate |
| perplexity | on `bench/eval.txt` (4 short stories, 452 tokens) | must stay ~equal after optimizations |
| top-1 agreement | argmax per position vs the fp32 baseline | catches quantization damage that perplexity hides |
| CPU power, tokens/J | `sudo powermetrics` while decoding nonstop (15 s) | energy in the CPU cores and caches |
| Mac power, tokens/J | `--mac-power`: battery-controller counters via `ioreg`, one idle and one decode window, load minus idle (~4 min) | energy the inference adds to the whole Mac, DRAM included |

Baseline perplexity (fp32): **4.5948**. The PyTorch reference gives the same value.

The prompt and the generated text are fixed, so every run does exactly the same work.
Prefill and decode use the same one-token-at-a-time code until O9, so their speeds
are close for now.

## Fixed conditions

- Power adapter plugged in, Low Power Mode off (`run.py` warns otherwise).
- Close other apps. Nothing running in the background (Spotlight indexing, updates).
- The Air has no fan: it slows down when hot. Wait a minute between runs, and compare
  runs made under the same conditions.

## Limits of the numbers

- `powermetrics` reports CPU power (cores and caches), not DRAM. A memory-bound engine
  spends real energy in DRAM that this does not see.
- The whole-Mac reading includes DRAM, but also everything else that changes with load
  (the SoC's memory fabric, power delivery losses). Keep the display brightness fixed;
  the load-minus-idle difference cancels the rest of the baseline.
- The counters (`AccumulatedSystemLoad`, `SystemLoadAccumulatorCount`) are undocumented.
  Their meaning is inferred: the sum grows by one power sample in mW per second, and macOS
  publishes both about once a minute. On battery, `SystemLoad` equals the battery's
  discharge power. Treat both tokens/J values as numbers for comparing versions,
  not as absolute truth.
- The top-1 reference (`bench/ref_top1.bin`) is written by the first run. Make that the
  fp32 baseline. Delete the file to recreate it.
- Each optimization is compared against the row before it, from the same day if possible.
