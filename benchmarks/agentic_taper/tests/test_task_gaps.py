# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from task_gaps import choose_t_idle, idle_gaps, load_spans, summarize  # noqa: E402


def _line(session: str, start_ms: float, total_ms: float, parent: str | None = None) -> str:
    ctx = {"session_id": session}
    if parent:
        ctx["parent_session_id"] = parent
    event = {"event_type": "request_end", "agent_context": ctx,
             "request": {"request_received_ms": start_ms, "total_time_ms": total_ms}}
    return json.dumps({"timestamp": 0, "event": event})


class TaskGapsTest(unittest.TestCase):
    def test_gaps_are_between_merged_busy_intervals(self):
        # [0,10] and [5,20] overlap (a subagent during a trunk turn): one busy span.
        self.assertEqual(idle_gaps([(0, 10), (5, 20), (50, 60), (100, 110)]), [30, 40])

    def test_subagents_count_toward_their_parent_task_and_victims_are_skipped(self):
        lines = [_line("root", 0, 10_000), _line("sub", 15_000, 5_000, parent="root"),
                 _line("root", 40_000, 1_000), _line("victim-1", 0, 1_000)]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "trace.jsonl")
            with open(path, "w") as f:
                f.write("\n".join(lines))
            spans = load_spans(path, "victim-")
        self.assertEqual(set(spans), {"root"})
        self.assertEqual(idle_gaps(spans["root"]), [5.0, 20.0])
        self.assertEqual(summarize(spans)["gaps"], 2)

    def test_t_idle_is_at_least_60s_and_rounded_up_to_10s(self):
        self.assertEqual(choose_t_idle([1.0] * 100), 60)
        self.assertEqual(choose_t_idle([1.0] * 99 + [123.0] * 1), 130)


if __name__ == "__main__":
    unittest.main()
