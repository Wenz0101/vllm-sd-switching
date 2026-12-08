#!/usr/bin/env python3
"""Record concurrent MBPP prompt outputs under speculative-decoding switch modes.

Start a server with any supported speculative method (for example Eagle3,
DFlash, or DSpark), then run this script once per mode. This script never
starts or stops the server.

Examples:
    python scripts/test_eagle3_sd_switch.py nonsd
    python scripts/test_eagle3_sd_switch.py sd
    python scripts/test_eagle3_sd_switch.py sd-to-nonsd
    python scripts/test_eagle3_sd_switch.py nonsd-to-sd
    python scripts/test_eagle3_sd_switch.py sd-to-nonsd --count 16 \
      --switch-after-seconds 0.5

Each invocation writes a separate JSONL output file by default.
For transition modes, the toggle is sent after all requests have started
streaming; the engine applies it to subsequent scheduler iterations.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_DATASET = "/home/wenv/dataset/mbpp/full/test-00000-of-00001.parquet"


class TestError(RuntimeError):
    pass


def load_mbpp_prompts(
    path: Path, prompt_column: str, id_column: str, offset: int, count: int
) -> list[dict]:
    if not path.is_file():
        raise TestError(f"MBPP dataset does not exist: {path}")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise TestError("Reading MBPP Parquet requires pyarrow in this Python environment") from exc

    schema = pq.read_schema(str(path))
    if prompt_column not in schema.names:
        raise TestError(
            f"Prompt column {prompt_column!r} not found in {path}; "
            f"available columns: {schema.names}"
        )
    columns = [prompt_column]
    has_id = id_column in schema.names
    if has_id and id_column != prompt_column:
        columns.append(id_column)
    table = pq.read_table(str(path), columns=columns)

    records = []
    for source_row, row in enumerate(table.to_pylist()):
        prompt = row.get(prompt_column)
        if isinstance(prompt, str) and prompt.strip():
            records.append(
                {
                    "source_row": source_row,
                    "task_id": row.get(id_column) if has_id else source_row,
                    "prompt": prompt,
                }
            )

    selected = records[offset : offset + count]
    if len(selected) != count:
        raise TestError(
            f"Requested {count} prompts at offset {offset}, but only "
            f"{len(selected)} usable MBPP prompts are available there"
        )
    return selected


def request_json(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    api_key: str = "EMPTY",
    timeout: float = 30,
) -> dict:
    data = None
    headers = {"Authorization": f"Bearer {api_key}"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = Request(
        base_url.rstrip("/") + path,
        data=data,
        headers=headers,
        method=method,
    )
    try:
        with urlopen(req, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise TestError(f"HTTP {exc.code} on {path}: {detail[:1000]}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise TestError(f"Request to {path} failed: {exc}") from exc
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise TestError(f"Invalid JSON response from {path}: {body[:1000]}") from exc


def wait_for_server(base_url: str, api_key: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    req = Request(
        base_url.rstrip("/") + "/health",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    while time.monotonic() < deadline:
        try:
            with urlopen(req, timeout=5):
                return
        except HTTPError as exc:
            last_error = exc
            time.sleep(2)
        except (URLError, TimeoutError, OSError) as exc:
            last_error = exc
            time.sleep(2)
    raise TestError(f"Server did not become healthy within {timeout:g}s: {last_error}")


def set_speculative_decoding(base_url: str, api_key: str, enabled: bool) -> None:
    result = request_json(
        base_url,
        "/v1/engine/speculative_decoding",
        method="POST",
        payload={"enabled": enabled},
        api_key=api_key,
    )
    if result.get("status") != "success":
        raise TestError(
            "The server did not apply the SD toggle. Make sure it uses the modified "
            "vLLM source and has a speculative decoding method configured. "
            f"Response: {result}"
        )
    if result.get("speculative_decoding_enabled") is not enabled:
        raise TestError(f"Unexpected SD toggle response: {result}")


def stream_chat(
    *,
    index: int,
    prompt: str,
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
    timeout: float,
    condition: threading.Condition,
    states: list[dict],
) -> None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "top_p": 1,
        "seed": 20261207 + index,
        "max_tokens": max_tokens,
        "stream": True,
    }
    req = Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(req, timeout=timeout) as response:
            with condition:
                states[index]["started"] = True
                condition.notify_all()
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                event = json.loads(data)
                choices = event.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                content = (choice.get("delta") or {}).get("content")
                with condition:
                    if isinstance(content, str):
                        states[index]["output"] += content
                    if choice.get("finish_reason") is not None:
                        states[index]["done"] = True
                    condition.notify_all()
        with condition:
            states[index]["done"] = True
            condition.notify_all()
    except Exception as exc:
        with condition:
            states[index]["error"] = str(exc)
            states[index]["done"] = True
            condition.notify_all()


def run_batch(args: argparse.Namespace) -> Path:
    base_url = args.server.rstrip("/")
    prompts = load_mbpp_prompts(
        args.dataset, args.prompt_column, args.id_column, args.offset, args.count
    )
    wait_for_server(base_url, args.api_key, args.wait)

    starts_with_sd = args.mode in ("sd", "eagle", "sd-to-nonsd")
    set_speculative_decoding(base_url, args.api_key, starts_with_sd)

    condition = threading.Condition()
    states = [
        {"output": "", "started": False, "done": False, "error": None}
        for _ in prompts
    ]
    threads = [
        threading.Thread(
            target=stream_chat,
            kwargs={
                "index": index,
                "prompt": prompt["prompt"],
                "base_url": base_url,
                "api_key": args.api_key,
                "model": args.model,
                "max_tokens": args.max_tokens,
                "timeout": args.request_timeout,
                "condition": condition,
                "states": states,
            },
            daemon=True,
        )
        for index, prompt in enumerate(prompts)
    ]
    for thread in threads:
        thread.start()

    if args.mode in ("sd-to-nonsd", "nonsd-to-sd"):
        target_sd_state = args.mode == "nonsd-to-sd"
        deadline = time.monotonic() + args.request_timeout
        try:
            with condition:
                while not all(state["started"] for state in states):
                    errors = [
                        f"request {i + 1}: {state['error']}"
                        for i, state in enumerate(states)
                        if state["error"]
                    ]
                    if errors:
                        raise TestError("Streaming request failed: " + "; ".join(errors))
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TestError(
                            "Timed out waiting for every request to start streaming."
                        )
                    condition.wait(min(remaining, 1.0))
            # Start the delay only after every request has received a streaming
            # response, so the whole concurrent batch is already in flight.
            time.sleep(args.switch_after_seconds)
            set_speculative_decoding(base_url, args.api_key, target_sd_state)
        except Exception:
            # Restore the requested final state even if the mid-run wait fails.
            set_speculative_decoding(base_url, args.api_key, target_sd_state)
            raise

    for thread in threads:
        thread.join(timeout=args.request_timeout)
    still_running = [i + 1 for i, thread in enumerate(threads) if thread.is_alive()]
    if still_running:
        raise TestError(f"Timed out waiting for requests: {still_running}")
    errors = [
        f"request {i + 1}: {state['error']}"
        for i, state in enumerate(states)
        if state["error"]
    ]
    if errors:
        raise TestError("Streaming request failed: " + "; ".join(errors))

    output_path = args.output
    if output_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_path = Path("outputs/eagle3_toggle") / f"{args.mode}_{stamp}.jsonl"
    if output_path.exists():
        raise TestError(f"Refusing to overwrite existing output file: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        for index, (item, state) in enumerate(zip(prompts, states), start=1):
            output_file.write(
                json.dumps(
                    {
                        "request_id": index,
                        "task_id": item["task_id"],
                        "source_row": item["source_row"],
                        "prompt": item["prompt"],
                        "output": state["output"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("nonsd", "sd", "eagle", "sd-to-nonsd", "nonsd-to-sd")
    )
    parser.add_argument("--dataset", type=Path, default=Path(DEFAULT_DATASET))
    parser.add_argument("--prompt-column", default="text")
    parser.add_argument("--id-column", default="task_id")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--server", default="http://172.16.33.142:8001")
    parser.add_argument("--model", default="Qwen3-4B")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--switch-after-seconds", type=float, default=0.5)
    parser.add_argument("--wait", type=float, default=600)
    parser.add_argument("--request-timeout", type=float, default=900)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.count < 1 or args.offset < 0:
        parser.error("--count must be positive and --offset must be non-negative")
    if args.max_tokens <= 0 or args.switch_after_seconds < 0:
        parser.error("--max-tokens must be positive and --switch-after-seconds >= 0")
    if args.wait <= 0 or args.request_timeout <= 0:
        parser.error("--wait and --request-timeout must be positive")

    output_path = run_batch(args)
    print(f"Recorded {args.count} request outputs to {output_path}")


if __name__ == "__main__":
    main()
