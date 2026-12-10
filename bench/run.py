"""
Run the full benchmark for the current code and append one row to bench/results.csv.

Usage (from the repo root, standard library only):
    python3 bench/run.py "baseline fp32"
    python3 bench/run.py "O1 -O3" --runs 7
    python3 bench/run.py "quick check" --no-energy
    python3 bench/run.py "baseline fp32" --mac-power    # + whole-Mac energy, ~4 min

Steps:
  1. check fixed conditions (power adapter, Low Power Mode)
  2. build build/bench with the release flags
  3. speed:    prefill + decode tok/s (median of --runs), peak memory
  4. accuracy: perplexity on bench/eval.txt, top-1 agreement with the fp32 baseline
               (the first run ever writes bench/ref_top1.bin: make that the fp32 baseline)
  5. energy:   while decoding nonstop (macOS only):
               - CPU power from `sudo powermetrics` (cores + caches, no DRAM), ~25 s
               - with --mac-power also whole-Mac power from the battery controller
                 (`ioreg`, AccumulatedSystemLoad / SystemLoadAccumulatorCount): SoC + DRAM
                 + display + SSD, load minus idle. macOS publishes it only about once a
                 minute, so this takes ~4 minutes. Use it for milestone measurements.
  6. append the row to bench/results.csv and print it as a line for docs/log.md
"""

import argparse
import csv
import datetime
import os
import re
import signal
import subprocess
import sys
import time

CSV_PATH = "bench/results.csv"
REF_TOP1 = "bench/ref_top1.bin"
BENCH = "./build/bench"
FIELDS = ["date", "commit", "label", "cflags", "threads",
          "prefill_tok_s", "decode_tok_s", "decode_min", "decode_max", "peak_mb",
          "ppl", "top1_agree", "idle_w", "cpu_w", "j_per_tok", "tok_per_j",
          "sys_idle_w", "sys_w", "sys_j_per_tok", "sys_tok_per_j"]


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def parse_kv(text):
    out = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def run_bench(args):
    r = sh([BENCH] + args)
    sys.stderr.write(r.stderr)
    if r.returncode != 0:
        sys.exit(f"bench {' '.join(args)} failed")
    return parse_kv(r.stdout)


def check_conditions():
    if sys.platform != "darwin":
        print("note: not macOS, skipping power-adapter and Low Power Mode checks")
        return
    batt = sh(["pmset", "-g", "batt"]).stdout
    if "AC Power" not in batt:
        print("WARNING: running on battery. Plug in the power adapter for comparable numbers.")
    if re.search(r"lowpowermode\s+1", sh(["pmset", "-g"]).stdout):
        print("WARNING: Low Power Mode is on. Turn it off for comparable numbers.")
    print("reminder: close other apps; the Air has no fan, so let it cool between runs.")


def cpu_power_mw(n_samples, interval_ms=500):
    """Average CPU power over n samples from powermetrics (needs sudo)."""
    r = sh(["sudo", "-n", "powermetrics", "--samplers", "cpu_power",
            "-i", str(interval_ms), "-n", str(n_samples)])
    vals = [float(v) for v in re.findall(r"CPU Power:\s*([\d.]+)\s*mW", r.stdout)]
    if not vals:
        sys.exit("powermetrics gave no 'CPU Power' samples:\n" + r.stdout[-500:] + r.stderr[-500:])
    return sum(vals) / len(vals)


def mac_load_counters():
    """(AccumulatedSystemLoad, SystemLoadAccumulatorCount) from the battery controller, or None.
    The sum grows by about one power sample in mW per second; macOS publishes both about once
    a minute. Average power over a window = delta(sum) / delta(count), in mW."""
    out = sh(["ioreg", "-rw0", "-c", "AppleSmartBattery"]).stdout
    a = re.search(r'"AccumulatedSystemLoad"=(\d+)', out)
    n = re.search(r'"SystemLoadAccumulatorCount"=(\d+)', out)
    return (int(a.group(1)), int(n.group(1))) if a and n else None


def wait_mac_update(prev, timeout=150):
    """Poll until the counters change. Returns the new counters and the time, or exits."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        cur = mac_load_counters()
        if cur and cur[1] != prev[1]:
            return cur, time.time()
        time.sleep(0.5)
    sys.exit("whole-Mac power: no update from ioreg within %d s; rerun without --mac-power" % timeout)


def window_w(a, b):
    return (b[0] - a[0]) / (b[1] - a[1]) / 1000.0


def measure_mac_power():
    """Idle window, then a window fully inside nonstop decoding. Returns a dict of CSV fields."""
    c0 = mac_load_counters()
    if not c0:
        print("mac-power: no AccumulatedSystemLoad in ioreg, skipping")
        return {}
    print("mac-power: waiting for macOS updates (about once a minute), ~4 min in total")
    c1, _ = wait_mac_update(c0)                 # sync to an update
    c2, t2 = wait_mac_update(c1)                # one full idle window
    idle_w = window_w(c1, c2)
    print(f"mac-power: idle {idle_w:.2f} W")

    bench = subprocess.Popen([BENCH, "energy", "-s", "400"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    c3, _ = wait_mac_update(c2)                 # window with the start-up in it: skipped
    c4, _ = wait_mac_update(c3)                 # fully inside decoding
    bench.send_signal(signal.SIGINT)
    out, err = bench.communicate()
    sys.stderr.write(err)
    kv = parse_kv(out)
    tok_s = float(kv["energy_tokens"]) / float(kv["energy_seconds"])
    load_w = window_w(c3, c4)

    if load_w <= idle_w:
        print(f"mac-power: load {load_w:.2f} W is not above idle {idle_w:.2f} W, skipping")
        return {}
    sys_j = (load_w - idle_w) / tok_s
    print(f"mac-power: whole Mac {idle_w:.2f} W idle -> {load_w:.2f} W while decoding at "
          f"{tok_s:.1f} tok/s: {1000 * sys_j:.1f} mJ/token above idle, {1 / sys_j:.1f} tokens/J")
    return {"sys_idle_w": f"{idle_w:.3f}", "sys_w": f"{load_w:.3f}",
            "sys_j_per_tok": f"{sys_j:.5f}", "sys_tok_per_j": f"{1 / sys_j:.2f}"}


def measure_energy(seconds):
    print("energy: powermetrics needs sudo, enter your Mac password if asked")
    if subprocess.run(["sudo", "-v"]).returncode != 0:
        sys.exit("sudo failed; rerun with --no-energy to skip energy")

    idle_w = cpu_power_mw(10) / 1000.0                # 5 s of idle
    print(f"energy: idle CPU power {idle_w:.2f} W")

    # decode nonstop; sample the power in the middle of the run (skip 1 s at each end)
    bench = subprocess.Popen([BENCH, "energy", "-s", str(seconds)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(1.0)
    cpu_w = cpu_power_mw(max(1, int((seconds - 2) * 2))) / 1000.0
    out, err = bench.communicate()
    sys.stderr.write(err)
    kv = parse_kv(out)
    tok_s = float(kv["energy_tokens"]) / float(kv["energy_seconds"])

    j_per_tok = cpu_w / tok_s
    print(f"energy: CPU {cpu_w:.2f} W at {tok_s:.1f} tok/s -> {1000 * j_per_tok:.1f} mJ/token, "
          f"{1 / j_per_tok:.1f} tokens/J")
    return {"idle_w": f"{idle_w:.3f}", "cpu_w": f"{cpu_w:.3f}",
            "j_per_tok": f"{j_per_tok:.5f}", "tok_per_j": f"{1 / j_per_tok:.2f}"}


def append_csv(row):
    """Append a row. If the file has an older header, rewrite it with the current columns."""
    rows = []
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != FIELDS:
                rows = list(reader)
    if rows or not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in FIELDS})
    with open(CSV_PATH, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writerow({k: row.get(k, "") for k in FIELDS})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("label", help="what changed, e.g. 'baseline fp32' or 'O5 NEON matmul'")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--seconds", type=float, default=15.0, help="length of the energy run")
    p.add_argument("--threads", type=int, default=1, help="recorded in the CSV (used from O6 on)")
    p.add_argument("--cooldown", type=float, default=5.0, help="pause between the measurements")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--energy", dest="energy", action="store_true", default=None)
    g.add_argument("--no-energy", dest="energy", action="store_false")
    p.add_argument("--mac-power", action="store_true",
                   help="also measure whole-Mac power incl. DRAM (macOS, ~4 extra minutes)")
    a = p.parse_args()
    energy = (sys.platform == "darwin") if a.energy is None else a.energy

    check_conditions()

    build = sh(["make", "-s", "bench"])
    if build.returncode != 0:
        sys.exit("build failed:\n" + build.stdout + build.stderr)
    cflags = sh(["make", "-s", "print-flags"]).stdout.strip()

    row = {"date": datetime.datetime.now().isoformat(timespec="seconds"),
           "commit": sh(["git", "describe", "--always", "--dirty"]).stdout.strip() or "none",
           "label": a.label, "cflags": cflags, "threads": a.threads}

    speed = run_bench(["speed", "-R", str(a.runs)])
    for k in ["prefill_tok_s", "decode_tok_s", "decode_min", "decode_max", "peak_mb"]:
        row[k] = speed[k]
    time.sleep(a.cooldown)

    if os.path.exists(REF_TOP1):
        acc = run_bench(["accuracy", "-r", REF_TOP1])
    else:
        print(f"note: {REF_TOP1} missing, writing it now. This run is the fp32 reference.")
        acc = run_bench(["accuracy", "-w", REF_TOP1])
        acc["top1_agree"] = "1.0000"
    row["ppl"], row["top1_agree"] = acc["ppl"], acc.get("top1_agree", "")
    time.sleep(a.cooldown)

    if energy:
        row.update(measure_energy(a.seconds))
    if a.mac_power:
        time.sleep(a.cooldown)
        row.update(measure_mac_power())

    append_csv(row)

    tpj, stpj = row.get("tok_per_j", "–"), row.get("sys_tok_per_j", "–")
    print(f"\nappended to {CSV_PATH}. Line for docs/log.md:")
    print(f"| {row['commit']} | {a.label} | {float(row['prefill_tok_s']):.1f} | "
          f"{float(row['decode_tok_s']):.1f} | {float(row['peak_mb']):.0f} | "
          f"{float(row['ppl']):.4f} | {100 * float(row['top1_agree']):.1f}% | {tpj} | {stpj} |")


if __name__ == "__main__":
    main()
