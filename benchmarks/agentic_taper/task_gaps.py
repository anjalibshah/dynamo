# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Idle gaps within a task, to fix taskcap's T_idle (NEXT_STEPS 7.3w), no GPU.

taper_router's taskcap mode has no task-end signal: a task stops counting as
active once it has no request in flight and none has started or finished for
T_idle seconds. Too short, and a task in a long tool call is reaped while still
running (it is re-admitted at once, over the cap). Too long, and a finished
task holds its slot for T_idle.

Per run, tasks are keyed as the router keys them (parent_session_id, else
session_id; interactive sessions excluded). A task's idle gaps are the
intervals between the union of its requests' [start, end] spans. Reports the
gap distribution, the share of gaps above candidate T_idle values, median task
span, and the pre-registered choice: max(60 s, p99.5 gap), rounded up to 10 s.

    python3 task_gaps.py sws1-kv-n24=/data/$USER/harbor_ab-mm/sws1-kv-n24 ...

Each run dir needs trace.jsonl. Stdlib only.
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
from collections import defaultdict

from trace_fanout import _records

CANDIDATES_S = (30, 60, 90, 120, 180, 300)


def _pct(v: list[float], q: float) -> float:
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def load_spans(path: str, victim_prefix: str) -> dict[str, list[tuple[float, float]]]:
    """task id -> [(start_s, end_s)] of its requests, task keyed as the router does."""
    spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in _records([path]):
        m, ctx = r["request"], r.get("agent_context") or {}
        start, total = m.get("request_received_ms"), m.get("total_time_ms")
        sess = ctx.get("session_id") or ""
        if start is None or total is None or not sess or sess.startswith(victim_prefix):
            continue
        task = ctx.get("parent_session_id") or sess
        spans[task].append((float(start) / 1e3, (float(start) + float(total)) / 1e3))
    return spans


def idle_gaps(spans: list[tuple[float, float]]) -> list[float]:
    """Gaps between the merged busy intervals of one task."""
    gaps, busy_until = [], None
    for start, end in sorted(spans):
        if busy_until is not None and start > busy_until:
            gaps.append(start - busy_until)
        busy_until = end if busy_until is None else max(busy_until, end)
    return gaps


def choose_t_idle(gaps: list[float]) -> int:
    return int(math.ceil(max(60.0, _pct(gaps, 0.995)) / 10.0) * 10)


def summarize(spans_by_task: dict[str, list[tuple[float, float]]]) -> dict:
    gaps = [g for s in spans_by_task.values() for g in idle_gaps(s)]
    task_spans = [max(e for _, e in s) - min(b for b, _ in s) for s in spans_by_task.values()]
    return {
        "tasks": len(spans_by_task),
        "gaps": len(gaps),
        "p50": _pct(gaps, 0.50), "p90": _pct(gaps, 0.90), "p99": _pct(gaps, 0.99),
        "p995": _pct(gaps, 0.995), "max": max(gaps) if gaps else float("nan"),
        "over": {c: (sum(g > c for g in gaps) / len(gaps) if gaps else float("nan"))
                 for c in CANDIDATES_S},
        "task_span_p50": statistics.median(task_spans) if task_spans else float("nan"),
        "all_gaps": gaps,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="name=run_dir (each with trace.jsonl)")
    ap.add_argument("--victim-prefix", default="victim-")
    args = ap.parse_args()

    pooled: list[float] = []
    head = "run                     tasks  gaps    p50    p90    p99  p99.5    max  " + \
        "  ".join(f">{c}s" for c in CANDIDATES_S) + "  task_p50"
    print(head)
    for spec in args.runs:
        name, _, run_dir = spec.partition("=")
        s = summarize(load_spans(os.path.join(run_dir, "trace.jsonl"), args.victim_prefix))
        pooled += s["all_gaps"]
        over = "  ".join(f"{100 * s['over'][c]:4.1f}%" for c in CANDIDATES_S)
        print(f"{name:22s} {s['tasks']:6d} {s['gaps']:5d} {s['p50']:6.1f} {s['p90']:6.1f} "
              f"{s['p99']:6.1f} {s['p995']:6.1f} {s['max']:6.1f}  {over}  {s['task_span_p50']:7.0f}s")
    print(f"\npooled gaps: {len(pooled)}, p99.5 = {_pct(pooled, 0.995):.1f} s")
    print(f"pre-registered T_idle = max(60, p99.5) rounded up to 10 s: {choose_t_idle(pooled)} s")


if __name__ == "__main__":
    main()
