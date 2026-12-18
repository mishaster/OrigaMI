#!/usr/bin/env python3
"""
kv_log_analyzer.py

Analyze a vLLM-style KV-cache stress log and emit a CSV summary.

Extracts:
  1. Free KV cache at startup  ("Available KV cache memory: X GiB")
  2. Time-weighted average GPU KV cache usage (%) + a time-weighted histogram
       - 10% buckets for [0,50), 5% buckets for [50,100]
  3. Time-weighted average batching (Running reqs) + a time-weighted histogram
       - buckets of 3 for the lower 70% of the max observed batch size,
         buckets of 1 above that

Weighting: each metric line is weighted by the elapsed wall-clock seconds until
the next metric line (from the log timestamps). The final line is assigned the
median interval, since it has no successor.

Usage:
    python3 kv_log_analyzer.py <logfile> [-o output.csv]
    python3 kv_log_analyzer.py log1 log2 log3 -o combined.csv [-t combined.txt]

With multiple logs, each analysis is written consecutively into one CSV and one
console/text output, with no cross-log aggregation.
"""

import argparse
import csv
import re
import statistics
import sys
from pathlib import Path

TS_RE = re.compile(r"\b(\d{2}):(\d{2}):(\d{2})\b")
AVAIL_RE = re.compile(r"Available KV cache memory:\s*([\d.]+)\s*GiB")
USAGE_RE = re.compile(r"GPU KV cache usage:\s*([\d.]+)%")
RUNNING_RE = re.compile(r"Running:\s*(\d+)\s*reqs")
THROUGHPUT_RE = re.compile(
    r"Throughput:\s*([\d.]+)\s*requests/s,\s*"
    r"([\d.]+)\s*total tokens/s,\s*"
    r"([\d.]+)\s*output tokens/s"
)
PROMPT_TOKENS_RE = re.compile(r"Total num prompt tokens:\s*(\d+)")
OUTPUT_TOKENS_RE = re.compile(r"Total num output tokens:\s*(\d+)")


def parse_time_seconds(line):
    m = TS_RE.search(line)
    if not m:
        return None
    h, mm, s = (int(x) for x in m.groups())
    return h * 3600 + mm * 60 + s


def parse_log(path):
    """Return (available_gib, samples) where samples is a list of dicts."""
    available = None
    samples = []
    final = {
        "requests_per_s": None,
        "total_tokens_per_s": None,
        "output_tokens_per_s": None,
        "total_prompt_tokens": None,
        "total_output_tokens": None,
    }
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if available is None:
                a = AVAIL_RE.search(line)
                if a:
                    available = float(a.group(1))
            u = USAGE_RE.search(line)
            r = RUNNING_RE.search(line)
            if u and r:
                samples.append(
                    {
                        "t": parse_time_seconds(line),
                        "usage": float(u.group(1)),
                        "running": int(r.group(1)),
                    }
                )
            th = THROUGHPUT_RE.search(line)
            if th:
                final["requests_per_s"] = float(th.group(1))
                final["total_tokens_per_s"] = float(th.group(2))
                final["output_tokens_per_s"] = float(th.group(3))
            pt = PROMPT_TOKENS_RE.search(line)
            if pt:
                final["total_prompt_tokens"] = int(pt.group(1))
            ot = OUTPUT_TOKENS_RE.search(line)
            if ot:
                final["total_output_tokens"] = int(ot.group(1))
    return available, samples, final


def assign_weights(samples):
    """Time-weight each sample by seconds until the next sample.
    Handles midnight wrap. Last sample gets the median interval."""
    n = len(samples)
    if n == 0:
        return
    intervals = []
    for i in range(n - 1):
        t0, t1 = samples[i]["t"], samples[i + 1]["t"]
        if t0 is None or t1 is None:
            dt = None
        else:
            dt = t1 - t0
            if dt < 0:            # crossed midnight
                dt += 86400
        intervals.append(dt)
    valid = [d for d in intervals if d and d > 0]
    fallback = statistics.median(valid) if valid else 1.0
    for i in range(n - 1):
        d = intervals[i]
        samples[i]["w"] = d if (d and d > 0) else fallback
    samples[-1]["w"] = fallback


def weighted_mean(samples, key):
    tw = sum(s["w"] for s in samples)
    if tw == 0:
        return 0.0
    return sum(s[key] * s["w"] for s in samples) / tw


def build_usage_buckets():
    """(low, high, label) with high exclusive except final bin includes 100."""
    b = []
    for lo in range(0, 50, 10):
        b.append((lo, lo + 10, f"{lo}-{lo+10}%"))
    for lo in range(50, 100, 5):
        hi = lo + 5
        label = f"{lo}-{hi}%"
        b.append((lo, hi, label))
    return b


def build_running_buckets(max_running):
    """Buckets of 3 for lower 70% of max, buckets of 1 above."""
    threshold = int(round(0.7 * max_running))
    buckets = []
    lo = 0
    while lo < threshold:
        hi = min(lo + 3, threshold)      # inclusive upper
        buckets.append((lo, hi))
        lo = hi + 1
    v = threshold + 1 if buckets else 0
    if not buckets:                      # tiny workloads
        v = 0
    while v <= max_running:
        buckets.append((v, v))
        v += 1
    return buckets


def histogram(samples, key, buckets, upper_inclusive_final=False):
    """Time-weighted histogram. buckets: list of (lo, hi[, label]).
    Ranges are [lo, hi) except the final bin is [lo, hi] when
    upper_inclusive_final is True. Returns list of (label, weight, pct)."""
    total_w = sum(s["w"] for s in samples)
    counts = [0.0] * len(buckets)
    for s in samples:
        val = s[key]
        for i, bk in enumerate(buckets):
            lo, hi = bk[0], bk[1]
            is_last = i == len(buckets) - 1
            if lo <= val < hi or (is_last and upper_inclusive_final and val <= hi) \
               or (val == lo and lo == hi):
                counts[i] += s["w"]
                break
    out = []
    for i, bk in enumerate(buckets):
        if len(bk) == 3:
            label = bk[2]
        else:
            lo, hi = bk[0], bk[1]
            label = f"{lo}" if lo == hi else f"{lo}-{hi}"
        pct = (counts[i] / total_w * 100) if total_w else 0.0
        out.append((label, counts[i], pct))
    return out


def _fmt(v):
    return v if v is not None else "N/A"


def write_csv_rows(w, log_path, available, samples,
                   usage_hist, running_hist, avg_usage, avg_running, max_running,
                   final):
    total_w = sum(s["w"] for s in samples)
    w.writerow(["section", "metric", "value"])
    w.writerow(["summary", "log_file", Path(log_path).name])
    w.writerow(["summary", "available_kv_cache_gib_at_start",
                available if available is not None else "N/A"])
    w.writerow(["summary", "num_samples", len(samples)])
    w.writerow(["summary", "total_weighted_seconds", round(total_w, 1)])
    w.writerow(["summary", "avg_kv_cache_usage_pct_time_weighted",
                round(avg_usage, 3)])
    w.writerow(["summary", "avg_running_reqs_time_weighted",
                round(avg_running, 3)])
    w.writerow(["summary", "max_running_reqs_observed", max_running])
    w.writerow([])

    w.writerow(["throughput", "requests_per_s",
                _fmt(final["requests_per_s"])])
    w.writerow(["throughput", "total_tokens_per_s",
                _fmt(final["total_tokens_per_s"])])
    w.writerow(["throughput", "output_tokens_per_s",
                _fmt(final["output_tokens_per_s"])])
    w.writerow(["throughput", "total_num_prompt_tokens",
                _fmt(final["total_prompt_tokens"])])
    w.writerow(["throughput", "total_num_output_tokens",
                _fmt(final["total_output_tokens"])])
    w.writerow([])

    w.writerow(["kv_usage_histogram", "bucket",
                "weighted_seconds", "pct_of_time"])
    for label, wt, pct in usage_hist:
        w.writerow(["kv_usage_histogram", label, round(wt, 1), round(pct, 3)])
    w.writerow([])

    w.writerow(["running_reqs_histogram", "bucket",
                "weighted_seconds", "pct_of_time"])
    for label, wt, pct in running_hist:
        w.writerow(["running_reqs_histogram", label, round(wt, 1), round(pct, 3)])


def build_console_text(log_path, available, samples, usage_hist, running_hist,
                       avg_usage, avg_running, max_running, final, out_path=None):
    lines = []
    lines.append(f"Log: {Path(log_path).name}")
    lines.append(f"Available KV cache at start: "
                 f"{available if available is not None else 'N/A'} GiB")
    lines.append(f"Samples: {len(samples)}  |  "
                 f"weighted seconds: {sum(s['w'] for s in samples):.0f}")
    lines.append(f"Avg KV cache usage (time-weighted): {avg_usage:.2f}%")
    lines.append(f"Avg running reqs (time-weighted):   {avg_running:.2f}  "
                 f"(max observed {max_running})")
    lines.append("")
    lines.append("Throughput / totals (end of log):")
    lines.append(f"  requests/s:            {_fmt(final['requests_per_s'])}")
    lines.append(f"  total tokens/s:        {_fmt(final['total_tokens_per_s'])}")
    lines.append(f"  output tokens/s:       {_fmt(final['output_tokens_per_s'])}")
    lines.append(f"  total prompt tokens:   {_fmt(final['total_prompt_tokens'])}")
    lines.append(f"  total output tokens:   {_fmt(final['total_output_tokens'])}")
    lines.append("")
    lines.append("KV cache usage histogram:")
    for label, _, pct in usage_hist:
        if pct > 0:
            bar = "#" * int(round(pct / 2))
            lines.append(f"  {label:>9}: {pct:6.2f}%  {bar}")
    lines.append("")
    lines.append("Running reqs histogram:")
    for label, _, pct in running_hist:
        if pct > 0:
            bar = "#" * int(round(pct / 2))
            lines.append(f"  {label:>7}: {pct:6.2f}%  {bar}")
    if out_path:
        lines.append("")
        lines.append(f"CSV written to: {out_path}")
    return "\n".join(lines)


def analyze_one(log_path):
    """Parse and compute everything for one log. Returns a result dict or None."""
    available, samples, final = parse_log(log_path)
    if not samples:
        return None
    assign_weights(samples)
    avg_usage = weighted_mean(samples, "usage")
    avg_running = weighted_mean(samples, "running")
    max_running = max(s["running"] for s in samples)
    usage_hist = histogram(samples, "usage", build_usage_buckets(),
                           upper_inclusive_final=True)
    running_hist = histogram(samples, "running",
                             build_running_buckets(max_running))
    return {
        "log_path": log_path,
        "available": available,
        "samples": samples,
        "final": final,
        "avg_usage": avg_usage,
        "avg_running": avg_running,
        "max_running": max_running,
        "usage_hist": usage_hist,
        "running_hist": running_hist,
    }


def main():
    ap = argparse.ArgumentParser(description="Analyze one or more KV-cache stress logs.")
    ap.add_argument("logfile", nargs="+", help="Path(s) to the .log file(s)")
    ap.add_argument("-o", "--output", help="CSV output path. With a single log, "
                    "defaults to <logfile stem>_analysis.csv. With multiple logs, "
                    "this is required (all analyses are concatenated into it).")
    ap.add_argument("-t", "--text-output", help="Optional path to also write the "
                    "combined console output to a plain-text file.")
    args = ap.parse_args()

    logs = args.logfile

    if len(logs) > 1 and not args.output:
        sys.exit("Error: -o/--output is required when analyzing multiple logs "
                 "(they are concatenated into one CSV).")

    # Determine CSV path
    if args.output:
        csv_path = args.output
    else:
        p = logs[0]
        csv_path = str(Path(p).with_name(Path(p).stem + "_analysis.csv"))

    console_blocks = []
    csv_blocks_written = 0

    with open(csv_path, "w", newline="") as csv_fh:
        writer = csv.writer(csv_fh)
        for i, log_path in enumerate(logs):
            if not Path(log_path).is_file():
                msg = f"Error: file not found: {log_path} (skipped)"
                console_blocks.append(msg)
                continue
            res = analyze_one(log_path)
            if res is None:
                msg = (f"Log: {Path(log_path).name}\n"
                       f"  No metric lines (Running / GPU KV cache usage) found. "
                       f"(skipped)")
                console_blocks.append(msg)
                continue

            # CSV: separate consecutive blocks with several blank rows
            if csv_blocks_written > 0:
                for _ in range(4):
                    writer.writerow([])
            write_csv_rows(writer, res["log_path"], res["available"],
                           res["samples"], res["usage_hist"], res["running_hist"],
                           res["avg_usage"], res["avg_running"],
                           res["max_running"], res["final"])
            csv_blocks_written += 1

            block = build_console_text(
                res["log_path"], res["available"], res["samples"],
                res["usage_hist"], res["running_hist"], res["avg_usage"],
                res["avg_running"], res["max_running"], res["final"],
                out_path=None)
            console_blocks.append(block)

    # Consecutive console output, separated by a rule
    sep = "\n\n" + "=" * 70 + "\n\n"
    combined = sep.join(console_blocks)
    combined += f"\n\n{'=' * 70}\nCSV written to: {csv_path}"
    print(combined)

    if args.text_output:
        with open(args.text_output, "w") as tf:
            tf.write(combined + "\n")
        print(f"Combined console output written to: {args.text_output}")


if __name__ == "__main__":
    main()
