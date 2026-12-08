#!/usr/bin/env python3
"""Benchmark DFlash/DSpark acceptance and synchronized draft/verify time.

Start the server with speculative config fields drafter_num_layers=N and
log_draft_verify_time=true, with stdout redirected to --server-log. Run on an
otherwise idle server. The log must be accessible on the benchmark host.

Example:
    python scripts/test_drafter_layers.py --layers 4 \
      --server http://127.0.0.1:8001 --model Qwen3-4B \
      --server-log logs/serve_vllm.log --requests 32 --batch-size 8

All remaining arguments are forwarded to scripts/test.py. Only new timing log
entries are included. Each timing sample describes a worker batch iteration;
Prometheus draft counts describe requests and use a different denominator.
"""

import argparse
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path

from test import APIError
from test import main as benchmark_main

TIMING_MARKER = "SPEC_DECODE_TIMING "
DEFAULT_SERVER_LOG = Path(__file__).resolve().parents[1] / "logs/serve_vllm.log"
REPORT_BATCH_SIZES = (4, 8, 16, 32, 64, 128, 256)
METRICS_MARKER = '"GET /metrics HTTP/1.1" 200 OK'


def split_benchmark_intervals(lines):
    """Split log lines between each before/after metrics request pair."""
    intervals = []
    current = None
    for line in lines:
        if METRICS_MARKER in line:
            if current is None:
                current = []
            else:
                intervals.append(current)
                current = None
        elif current is not None:
            current.append(line)
    return intervals


def summarize_timing(lines, rank, layers):
    paired_durations = {"draft": [], "verify": []}
    paired_by_num_reqs = {}
    discarded = {"draft": 0, "verify": 0}
    pending = None
    seen = set()
    decoder = json.JSONDecoder()
    for line in lines:
        if TIMING_MARKER not in line:
            continue
        try:
            # Worker log prefixes and ANSI suffixes may surround the JSON.
            record, _ = decoder.raw_decode(line.split(TIMING_MARKER, 1)[1])
        except json.JSONDecodeError:
            continue
        phase = record.get("phase")
        if (
            record.get("event") != "end"
            or record.get("rank") != rank
            or phase not in paired_durations
        ):
            continue
        configured_layers = record.get("drafter_num_layers")
        if configured_layers is not None and configured_layers != layers:
            raise ValueError(
                f"Server uses {configured_layers} drafter layers, "
                f"but --layers is {layers}"
            )
        key = (record.get("pid"), record.get("id"), record.get("start_unix_ns"))
        if key in seen:
            continue
        duration = float(record["duration_sec"])
        if not math.isfinite(duration) or duration < 0:
            raise ValueError(f"Invalid {phase} duration: {duration}")
        seen.add(key)
        current = (phase, record.get("num_reqs"), duration)
        if pending is None:
            pending = current
        elif (
            pending[0] != phase
            and pending[1] is not None
            and pending[1] == current[1]
        ):
            paired_durations[pending[0]].append(pending[2])
            paired_durations[phase].append(duration)
            by_phase = paired_by_num_reqs.setdefault(
                current[1], {"draft": [], "verify": []}
            )
            by_phase[pending[0]].append(pending[2])
            by_phase[phase].append(duration)
            pending = None
        else:
            discarded[pending[0]] += 1
            pending = current

    if pending is not None:
        discarded[pending[0]] += 1

    summary = {
        "type": "timing_summary",
        "rank": rank,
        "drafter_num_layers": layers,
        "unit": "seconds",
        "scope": "paired synchronized worker batch iterations",
        "pairing": "adjacent draft/verify records with equal num_reqs",
        "paired_iterations": len(paired_durations["draft"]),
        "discarded_unpaired": discarded,
        "by_num_reqs": {},
    }
    for phase, values in paired_durations.items():
        summary[phase] = {
            "iterations": len(values),
            "total_sec": sum(values),
            "mean_sec": statistics.mean(values) if values else None,
            "median_sec": statistics.median(values) if values else None,
        }
    combined_sec = sum(summary[phase]["total_sec"] for phase in paired_durations)
    for phase in paired_durations:
        total_sec = summary[phase]["total_sec"]
        summary[phase]["share_pct"] = (
            total_sec / combined_sec * 100 if combined_sec else None
        )
    for num_reqs, phase_durations in sorted(paired_by_num_reqs.items()):
        totals = {phase: sum(values) for phase, values in phase_durations.items()}
        combined = sum(totals.values())
        summary["by_num_reqs"][str(num_reqs)] = {
            phase: {
                "iterations": len(phase_durations[phase]),
                "total_sec": totals[phase],
                "share_pct": totals[phase] / combined * 100 if combined else None,
            }
            for phase in ("draft", "verify")
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--server-log", type=Path, default=DEFAULT_SERVER_LOG)
    parser.add_argument(
        "--timing-rank",
        type=int,
        default=0,
        help="Global worker rank to summarize (avoids counting TP replicas twice)",
    )
    parser.add_argument("--log-file", type=Path)
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Summarize the entire existing server log without sending requests",
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=REPORT_BATCH_SIZES,
        metavar="BS",
        help=(
            "Batch sizes in the order their benchmark intervals appear in the "
            "server log (default: %(default)s)"
        ),
    )
    if "--help" in sys.argv or "-h" in sys.argv:
        parser.print_help()
        print("\nBatch benchmark options from scripts/test.py:\n")
        sys.argv = [sys.argv[0], "--help"]
        return benchmark_main()
    args, benchmark_args = parser.parse_known_args()
    if (
        args.layers <= 0
        or args.timing_rank < 0
        or any(batch_size <= 0 for batch_size in args.batch_sizes)
    ):
        parser.error(
            "--layers and --batch-sizes must be positive; "
            "--timing-rank must be nonnegative"
        )

    output_path = args.log_file or (
        Path(__file__).resolve().parents[1]
        / "logs"
        / f"drafter_layers_{args.layers}_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    )
    output_path = output_path.expanduser().resolve()
    server_log = args.server_log.expanduser().resolve()
    if output_path == server_log:
        parser.error("--log-file and --server-log must be different files")
    # Keep the file open to distinguish truncation/rotation from an idle server.
    with server_log.open("rb") as log:
        if not args.summarize_only:
            log.seek(0, 2)
        position = log.tell()
        original_stat = server_log.stat()
        if args.summarize_only:
            result = 0
        else:
            sys.argv = [
                sys.argv[0],
                *benchmark_args,
                "--drafter-num-layers",
                str(args.layers),
                "--log-file",
                str(output_path),
            ]
            result = benchmark_main()
        current_stat = server_log.stat()
        if (
            current_stat.st_ino != original_stat.st_ino
            or current_stat.st_size < position
        ):
            raise ValueError("Server log rotated/truncated during the benchmark")
        lines = [line.decode("utf-8", errors="replace") for line in log]
        summary = summarize_timing(lines, args.timing_rank, args.layers)
        intervals = split_benchmark_intervals(lines)
        batch_summaries = {}
        for batch_size, interval in zip(args.batch_sizes, intervals):
            batch_summary = summarize_timing(interval, args.timing_rank, args.layers)
            batch_summaries[str(batch_size)] = {
                "paired_iterations": batch_summary["paired_iterations"],
                "draft": batch_summary["draft"],
                "verify": batch_summary["verify"],
                "discarded_unpaired": batch_summary["discarded_unpaired"],
            }
        summary["by_batch_size"] = batch_summaries

    summary["server_log"] = str(server_log)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(summary, ensure_ascii=False) + "\n")
    for phase in ("draft", "verify"):
        stats = summary[phase]
        if stats["iterations"]:
            print(
                f"{phase}: iterations={stats['iterations']}, "
                f"total={stats['total_sec']:.6f}s, "
                f"mean={stats['mean_sec'] * 1000:.3f}ms, "
                f"median={stats['median_sec'] * 1000:.3f}ms, "
                f"share={stats['share_pct']:.2f}%"
            )
        else:
            print(f"{phase}: no completed timing records for rank {args.timing_rank}")
    print(
        "paired iterations="
        f"{summary['paired_iterations']}, discarded unpaired="
        f"draft:{summary['discarded_unpaired']['draft']}, "
        f"verify:{summary['discarded_unpaired']['verify']}"
    )
    print("\nShare by benchmark batch size (paired records only):")
    print("BS  pairs  draft(s)  verify(s)  draft%  verify%  dropped D/V")
    for batch_size in args.batch_sizes:
        group = summary["by_batch_size"].get(str(batch_size))
        if group is None:
            print(f"{batch_size:<4} 0      -         -          -       -")
            continue
        draft = group["draft"]
        verify = group["verify"]
        print(
            f"{batch_size:<4} {draft['iterations']:<6} "
            f"{draft['total_sec']:<9.4f} {verify['total_sec']:<10.4f} "
            f"{draft['share_pct']:<7.2f} {verify['share_pct']:<7.2f} "
            f"{group['discarded_unpaired']['draft']}/"
            f"{group['discarded_unpaired']['verify']}"
        )
    if len(intervals) != len(args.batch_sizes):
        print(
            f"[WARN] Found {len(intervals)} benchmark intervals; expected "
            f"{len(args.batch_sizes)} batch sizes. Results map intervals to "
            "--batch-sizes in order, so confirm the run sequence."
        )
    print(f"Timing summary saved: {output_path}")
    if not all(summary[phase]["iterations"] for phase in ("draft", "verify")):
        print("Enable log_draft_verify_time=true and check --server-log/--timing-rank.")
        return result or 2
    return result


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (APIError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
