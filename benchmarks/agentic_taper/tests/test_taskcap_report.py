# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine_ab_report import engine_health  # noqa: E402
from taskcap_report import ARM, engine_rule, gate_log, healthy  # noqa: E402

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


class ArmNameTest(unittest.TestCase):
    def test_arms_and_tags(self):
        for name, want in [("swe1-kv-n28", ("e1", "kv", "28")),
                           ("swe1-tc20-n28", ("e1", "tc20", "28")),
                           ("swe1-cbsn0.9-n28", ("e1", "cbsn0.9", "28")),
                           ("swe1-tc20cbsn0.9-n28", ("e1", "tc20cbsn0.9", "28")),
                           ("swev1-dr0.9-n28", ("ev1", "dr0.9", "28")),
                           ("swev1-tc20dr0.9-n28", ("ev1", "tc20dr0.9", "28"))]:
            self.assertEqual(ARM.match(name).groups(), want)
        self.assertIsNone(ARM.match("swe1-cbs0.9-n28"))


class EngineRuleTest(unittest.TestCase):
    M = {"inter": 0.80, "kv_inter": 0.55, "p90": 1.20, "thr_kv": 0.95, "thr": 250.0}

    def test_boundaries_pass(self):
        self.assertTrue(all(engine_rule(self.M, {"thr": 250.0, "inter": 0.85}).values()))

    def test_each_rule_fails_alone(self):
        for key, val, rule in [("inter", 0.79, "E1"), ("kv_inter", 0.56, "E2"),
                               ("p90", 1.21, "E3"), ("thr_kv", 0.94, "E4")]:
            got = engine_rule({**self.M, key: val})
            self.assertFalse(got[rule], rule)
            self.assertEqual(sum(not v for v in got.values()), 1 + (rule == "E1"), rule)

    def test_comparison_with_taskcap(self):
        got = engine_rule(self.M, {"thr": 250.1, "inter": 0.86})
        self.assertEqual((got["C1"], got["C2"]), (False, False))


class HealthTest(unittest.TestCase):
    A = type("A", (), {"max_pred_err": 0.15, "max_decide_p99_us": 1000.0})
    H = {"disabled": False, "regulated": 100, "skipped": 10, "pred_err": 0.08, "decide_p99_us": 400.0}

    def test_healthy(self):
        self.assertTrue(healthy(self.H, self.A))

    def test_unhealthy(self):
        for k, v in [("disabled", True), ("regulated", 0), ("skipped", 0), ("pred_err", None),
                     ("pred_err", 0.16), ("decide_p99_us", 1001.0)]:
            self.assertFalse(healthy({**self.H, k: v}, self.A), (k, v))


class EngineHealthLogTest(unittest.TestCase):
    def test_both_log_names(self):
        for prefix in ("taper.engine", "decode_regulation"):
            with tempfile.TemporaryDirectory() as d:
                os.mkdir(os.path.join(d, "r"))
                with open(os.path.join(d, "r", "stack.log"), "w") as f:
                    f.write(f"INFO {prefix} steps=500 interactive=40 regulated=300 engaged=200 "
                            "skipped=90 forced=1 max_skip_run=3 pred_err_p50=6.0% bias=1.010 "
                            "decide_p50/p99=40/300us\n")
                h = engine_health(d, "r")
            self.assertEqual((h["regulated"], h["skipped"], h["decide_p99_us"]), (300, 90, 300.0), prefix)
            self.assertAlmostEqual(h["pred_err"], 0.06)


if __name__ == "__main__":
    unittest.main()
