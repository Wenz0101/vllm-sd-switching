# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Optional synchronized wall timing outside draft/target CUDA graphs."""

import json
import os
import time
from dataclasses import dataclass
from itertools import count

import torch

from vllm.config import SpeculativeConfig

_IDS = count()
_PREFIX = "SPEC_DECODE_TIMING "


@dataclass
class SpecDecodeTimer:
    device: torch.device
    record: dict
    start_ns: int
    elapsed_ns: int = 0
    running: bool = True


def start_spec_decode_timer(
    config: SpeculativeConfig | None,
    device: torch.device,
    phase: str,
    *,
    enabled: bool = True,
    **metadata: int,
) -> SpecDecodeTimer | None:
    if (
        not enabled
        or config is None
        or not config.log_draft_verify_time
        or config.method not in ("dflash", "dspark")
    ):
        return None
    torch.get_device_module(device).synchronize(device)
    record = {
        "event": "start",
        "phase": phase,
        "id": next(_IDS),
        "pid": os.getpid(),
        "rank": (
            torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        ),
        "method": config.method,
        "drafter_num_layers": config.drafter_num_layers,
        **metadata,
    }
    # Print before starting the interval so log I/O is excluded from the duration.
    print(_PREFIX + json.dumps({**record, "time_unix_ns": time.time_ns()}), flush=True)
    record["start_unix_ns"] = time.time_ns()
    return SpecDecodeTimer(device, record, time.perf_counter_ns())


def finish_spec_decode_timer(timer: SpecDecodeTimer | None) -> None:
    if timer is None:
        return
    torch.get_device_module(timer.device).synchronize(timer.device)
    if timer.running:
        timer.elapsed_ns += time.perf_counter_ns() - timer.start_ns
    print(
        _PREFIX
        + json.dumps(
            {
                **timer.record,
                "event": "end",
                "end_unix_ns": time.time_ns(),
                "duration_sec": timer.elapsed_ns / 1e9,
            }
        ),
        flush=True,
    )


def pause_spec_decode_timer(timer: SpecDecodeTimer | None) -> None:
    if timer is None or not timer.running:
        return
    torch.get_device_module(timer.device).synchronize(timer.device)
    timer.elapsed_ns += time.perf_counter_ns() - timer.start_ns
    timer.running = False


def resume_spec_decode_timer(timer: SpecDecodeTimer | None) -> None:
    if timer is None or timer.running:
        return
    torch.get_device_module(timer.device).synchronize(timer.device)
    timer.start_ns = time.perf_counter_ns()
    timer.running = True
