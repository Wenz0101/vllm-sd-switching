#!/usr/bin/env python3
"""Batch-test vLLM DFlash with coding prompts from an MBPP Parquet file.

All full model responses are written to a JSONL log, not stdout.
Requires: pip install pyarrow

Example:
    python test_dflash_batch_mbpp.py \
      --dataset /home/wenv/dataset/mbpp/full/test-00000-of-00001.parquet \
      --server http://172.16.33.142:8001 \
      --requests 32 --batch-size 32 --max-tokens 1024
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import random
import re
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROMETHEUS_METRICS = {
    "draft_steps": "vllm:spec_decode_num_drafts",
    "draft_tokens": "vllm:spec_decode_num_draft_tokens",
    "accepted_tokens": "vllm:spec_decode_num_accepted_tokens",
}
METRIC_LINE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)(?:\s|$)"
)
DEFAULT_DATASET = "/home/wenv/dataset/mbpp/full/test-00000-of-00001.parquet"


class APIError(Exception):
    pass


def load_mbpp(path, prompt_column, id_column, offset, requests, shuffle, seed):
    """Read only problem text and task ID, never the ground-truth 'code' field."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError(f"Dataset not found: {path} (check the path on the server)")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("Reading Parquet requires pyarrow: pip install pyarrow") from exc

    schema = pq.read_schema(str(path))
    names = schema.names
    if prompt_column not in names:
        raise ValueError(
            f"Prompt column '{prompt_column}' not found. Available Parquet columns: {names}. "
            "Use --prompt-column to select the problem text."
        )
    read_cols = [prompt_column]
    have_id_column = id_column in names
    if have_id_column and id_column != prompt_column:
        read_cols.append(id_column)
    if not have_id_column:
        print(f"[WARN] ID column '{id_column}' absent; using Parquet row indices instead")

    table = pq.read_table(str(path), columns=read_cols)
    all_rows = table.to_pylist()
    records = []
    for row_idx, row in enumerate(all_rows):
        value = row.get(prompt_column)
        if not isinstance(value, str) or not value.strip():
            continue
        records.append({
            "source_row": row_idx,
            "task_id": row.get(id_column) if have_id_column else row_idx,
            "prompt": value,  # Use original MBPP problem; do not concatenate reference solutions/tests.
        })

    if shuffle:
        random.Random(seed).shuffle(records)
    selected = records[offset:] if requests == 0 else records[offset:offset + requests]
    if not selected:
        raise ValueError(f"No usable prompts selected: {len(records)} valid rows, offset={offset}")
    if requests and len(selected) != requests:
        raise ValueError(
            f"Requested {requests} prompts from offset {offset}, but only {len(selected)} "
            f"remain (dataset has {len(records)} usable rows). Reduce --requests or --offset."
        )
    return selected, len(records)


def request(server, path, *, method="GET", payload=None, api_key="EMPTY", timeout=30):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Authorization": f"Bearer {api_key}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = Request(server.rstrip("/") + path, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8")
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise APIError(f"HTTP {exc.code} on {path}: {body[:1500]}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise APIError(f"Cannot reach {path}: {exc}") from exc


def read_metrics(server, api_key):
    try:
        content = request(server, "/metrics", api_key=api_key, timeout=15)
    except APIError as exc:
        print(f"[WARN] /metrics unavailable: {exc}")
        return None

    by_name = {}
    for line in content.splitlines():
        if not line or line.startswith("#"):
            continue
        match = METRIC_LINE.match(line)
        if match:
            name, number = match.groups()
            by_name[name] = by_name.get(name, 0.0) + float(number)

    return {
        key: by_name.get(metric + "_total", by_name.get(metric))
        for key, metric in PROMETHEUS_METRICS.items()
    }


def wait_until_healthy(server, api_key, wait_seconds):
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            request(server, "/health", api_key=api_key, timeout=5)
            print("[PASS] /health")
            return
        except APIError as exc:
            if time.monotonic() >= deadline:
                raise APIError(f"Server not healthy: {exc}") from exc
            time.sleep(min(2, max(0, deadline - time.monotonic())))


def run_chat(server, api_key, model, item, max_tokens, timeout, start_event, req_id):
    start_event.wait()
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": item["prompt"]}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    start = time.perf_counter()
    raw = request(server, "/v1/chat/completions", method="POST", payload=payload,
                  api_key=api_key, timeout=timeout)
    elapsed = time.perf_counter() - start
    response = json.loads(raw)
    choices = response.get("choices") or []
    if not choices:
        raise APIError(f"Request {req_id}: no choices: {raw[:1000]}")
    return {
        "type": "request",
        "request_id": req_id,
        "status": "ok",
        "task_id": item["task_id"],
        "source_row": item["source_row"],
        "prompt": item["prompt"],
        "latency_sec": round(elapsed, 4),
        "completion_tokens": int((response.get("usage") or {}).get("completion_tokens") or 0),
        "response": response,  # Full response retained in the JSONL log only.
    }


def metric_delta(before, after, key):
    if before is None or after is None:
        return None
    a, b = before.get(key), after.get(key)
    return b - a if a is not None and b is not None else None


def save_jsonl(handle, record):
    handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    handle.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Path to local MBPP Parquet")
    parser.add_argument("--prompt-column", default="text", help="MBPP question column")
    parser.add_argument("--id-column", default="task_id", help="Optional MBPP task ID column")
    parser.add_argument("--offset", type=int, default=0, help="Starting index in usable dataset rows")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle rows before selecting prompts")
    parser.add_argument("--seed", type=int, default=42, help="Seed for reproducible shuffle")
    parser.add_argument("--server", default="http://172.16.33.142:8001")
    parser.add_argument("--model", default="Qwen3-4B")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--wait", type=float, default=0)
    parser.add_argument("--requests", type=int, default=64,
                        help="Total requests; 0 uses all usable rows after offset")
    parser.add_argument("--batch-size", type=int, default=64, help="Concurrent requests per batch")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--drafter-num-layers", type=int, default=None,
        help=("Experiment label. Start the server with "
              "--speculative-config '{\"drafter_num_layers\": N}' to apply it."),
    )
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--metrics-wait", type=float, default=1.0)
    parser.add_argument("--log-file", default=None, help="Full JSONL responses and summary")
    args = parser.parse_args()
    if (args.requests < 0 or args.offset < 0 or args.batch_size <= 0 or args.max_tokens <= 0
            or args.wait < 0 or args.timeout <= 0 or args.metrics_wait < 0
            or (args.drafter_num_layers is not None and args.drafter_num_layers <= 0)):
        parser.error("requests/offset/waits >= 0; batch-size/max-tokens/timeout > 0")

    items, total_dataset_prompts = load_mbpp(
        args.dataset, args.prompt_column, args.id_column,
        args.offset, args.requests, args.shuffle, args.seed,
    )
    n_requests = len(items)
    output_path = Path(args.log_file or (
        f"/home/wenv/vllm-v0.26.0/logs/dflash_mbpp_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    ))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Dataset: {args.dataset} | usable prompts: {total_dataset_prompts} "
          f"| selected: {n_requests} | offset: {args.offset} | shuffle: {args.shuffle}")
    print(f"Server: {args.server} | model: {args.model} | batch-size: {args.batch_size}")
    print(f"Full responses: {output_path.resolve()}")
    wait_until_healthy(args.server, args.api_key, args.wait)

    model_info = json.loads(request(args.server, "/v1/models", api_key=args.api_key))
    model_ids = [item.get("id") for item in model_info.get("data", [])]
    if args.model not in model_ids:
        raise APIError(f"Model {args.model!r} not advertised: {model_ids}")
    print(f"[PASS] /v1/models: {model_ids}")

    before = read_metrics(args.server, args.api_key)
    total_generated = successful = failed = 0
    all_latencies = []

    with output_path.open("w", encoding="utf-8") as log:
        save_jsonl(log, {
            "type": "config", "dataset": str(args.dataset),
            "prompt_column": args.prompt_column, "id_column": args.id_column,
            "offset": args.offset, "shuffle": args.shuffle, "seed": args.seed,
            "server": args.server, "model": args.model,
            "requests": n_requests, "batch_size": args.batch_size,
            "max_tokens": args.max_tokens, "metrics_before": before,
            "drafter_num_layers": args.drafter_num_layers,
        })
        for start_idx in range(0, n_requests, args.batch_size):
            count = min(args.batch_size, n_requests - start_idx)
            batch_id = start_idx // args.batch_size + 1
            event = threading.Event()
            batch_results = []
            batch_start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=count) as pool:
                futures = {}
                for offset in range(count):
                    req_id = start_idx + offset + 1
                    item = items[req_id - 1]
                    future = pool.submit(
                        run_chat, args.server, args.api_key, args.model,
                        item, args.max_tokens, args.timeout, event, req_id,
                    )
                    futures[future] = (req_id, item)
                event.set()  # Release the entire batch nearly simultaneously.
                for future in as_completed(futures):
                    req_id, item = futures[future]
                    try:
                        result = future.result()
                        successful += 1
                        total_generated += result["completion_tokens"]
                        all_latencies.append(result["latency_sec"])
                        batch_results.append(result)
                    except Exception as exc:
                        failed += 1
                        batch_results.append({
                            "type": "request", "request_id": req_id, "status": "error",
                            "task_id": item["task_id"], "source_row": item["source_row"],
                            "prompt": item["prompt"], "error": str(exc),
                        })
            batch_elapsed = time.perf_counter() - batch_start
            for record in sorted(batch_results, key=lambda x: x["request_id"]):
                record["batch_id"] = batch_id
                save_jsonl(log, record)
            ok = [r for r in batch_results if r["status"] == "ok"]
            tokens = sum(r["completion_tokens"] for r in ok)
            mean_latency = sum(r["latency_sec"] for r in ok) / len(ok) if ok else 0.0
            print(f"[BATCH {batch_id}] requests={count}, success={len(ok)}, "
                  f"failed={count - len(ok)}, tokens={tokens}, "
                  f"wall_time={batch_elapsed:.2f}s, mean_latency={mean_latency:.2f}s")

        time.sleep(args.metrics_wait)
        after = read_metrics(args.server, args.api_key)
        diffs = {key: metric_delta(before, after, key) for key in PROMETHEUS_METRICS}
        ratio = (diffs["accepted_tokens"] / diffs["draft_tokens"]
                 if diffs["accepted_tokens"] is not None
                 and diffs["draft_tokens"] is not None and diffs["draft_tokens"] > 0
                 else None)
        summary = {
            "type": "summary", "total_requests": n_requests, "successful": successful,
            "failed": failed, "generated_tokens": total_generated,
            "average_latency_sec": (sum(all_latencies) / len(all_latencies)
                                    if all_latencies else None),
            "metrics_before": before, "metrics_after": after, "metric_deltas": diffs,
            "acceptance_ratio": ratio,
            "drafter_num_layers": args.drafter_num_layers,
        }
        save_jsonl(log, summary)

    print("\n========== SUMMARY ==========")
    print(f"Requests: {successful}/{n_requests} successful | Generated tokens: {total_generated}")
    print(f"Mean request latency: {summary['average_latency_sec'] or 0:.3f}s")
    for key, value in diffs.items():
        print(f"{key}: {value if value is not None else 'unavailable'}")
    if ratio is not None:
        print(f"Acceptance ratio: {ratio:.2%}")
    if diffs["draft_steps"] is not None and diffs["draft_steps"] > 0:
        print("[PASS] Speculative decoding observed. Confirm method=dflash in startup logs.")
    elif any(value is None for value in diffs.values()):
        print("[WARN] SD metrics incomplete; check /metrics and startup logs.")
    else:
        print("[WARN] No draft steps observed; check dynamic SD batch threshold.")
    print(f"Full responses and summary saved: {output_path.resolve()}")
    return 1 if failed else (2 if diffs["draft_steps"] is None else
                             0 if diffs["draft_steps"] > 0 else 1)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (APIError, ValueError, json.JSONDecodeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
