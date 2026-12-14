# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from taskcap_report import gate_log  # noqa: E402

LOG = """\
2026-12-13T06:10:00Z  INFO agentic_gate: taper.task_activate task=a waited=0.00s active=1 queued=0
2026-12-13T06:10:01Z  INFO agentic_gate: taper.defer task=b request=r1 mode=taskcap prompt=10 pending=1
2026-12-13T06:10:05Z  INFO agentic_gate: taper.task_activate task=b waited=4.20s active=2 queued=0
2026-12-13T06:10:06Z  INFO agentic_gate._maybe_log: taper.load mode=taskcap tasks=2 stats={'activated': 2, 'task_forced': 0}
2026-12-13T06:10:09Z  INFO agentic_gate._maybe_log: taper.load mode=taskcap tasks=2 stats={'activated': 2, 'task_forced': 1}
"""


class GateLogTest(unittest.TestCase):
    def _parse(self, text: str) -> dict:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "stack.log")
            with open(path, "w") as f:
                f.write(text)
            return gate_log(path)

    def test_final_stats_and_queue_waits(self):
        g = self._parse(LOG)
        self.assertEqual(g["stats"]["task_forced"], 1)
        self.assertEqual(g["waits"], [4.2])
        self.assertEqual(g["active_held"], 0)

    def test_hold_of_an_active_task_is_counted(self):
        bad = LOG + "2026-12-13T06:10:10Z  INFO agentic_gate: taper.defer task=a request=r2 mode=taskcap prompt=10 pending=1\n"
        self.assertEqual(self._parse(bad)["active_held"], 1)

    def test_missing_log(self):
        self.assertIsNone(gate_log("/nonexistent/stack.log")["active_held"])


if __name__ == "__main__":
    unittest.main()
