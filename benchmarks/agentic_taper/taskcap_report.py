# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score the task-admission experiment (TASK_ADMISSION_PREREG.md §4.4-§4.5).

Pools runs sw<tag>-<arm>-n<agents> over every --sweep (one tag per rep). Arms:
kv (stock) and tc<C> (taskcap, cap C). Per run, as tradeoff_report.py:
interactive on target (500 ms + 3 x 6.16 ms per token, T80 window), tasks/h to
T80, agent task wall time p90, solved. From the taper_router stack.log of tc
runs: queue waits (taper.task_activate waited=), forced task admits, and
held requests of tasks that were already active (must be 0).

Noise check: if the two kv runs at a load differ by more than --noise in
interactive on target, that load is inconclusive and no verdict is given.

Rule, per cap, means over reps against the mean kv at the same load:
  B1  interactive >= 0.60 at both loads
  B2  interactive >= kv + 0.25 at both loads
  B3  task p90 <= 1.20 x kv at both loads
  B4  throughput >= 0.95 x kv at both loads
  B5  solved rate within 5 points of kv (all runs of the arm vs all kv runs)
  B6  no request of an active task held; forced task admits < 5% of tasks

    python3 taskcap_report.py --sweep t1 --sweep t2 --suite=-mm \\
        --root $REPO/harbor_ab-mm

Stdlib only.
"""

from __future__ import annotations

import argparse
import ast
import glob
import os
import re
import statistics
from collections import defaultdict

from engine_ab_report import pct, score
from sweep_report import score_run

ARM = re.compile(r"sw.+?-(kv|tc\d+)-n(\d+)$")
LOAD = re.compile(r"taper\.load .*stats=(\{.*\})")
ACTIVATE = re.compile(r"taper\.task_activate task=(\S+) waited=([\d.]+)s")
DEFER = re.compile(r"taper\.defer task=(\S+)")


def mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else float("nan")


def gate_log(path: str) -> dict:
    """Final gate counters, queue waits, and held requests of active tasks."""
    stats, waits, active, bad = {}, [], set(), 0
    if not os.path.exists(path):
        return {"stats": stats, "waits": waits, "active_held": None}
    for line in open(path, errors="replace"):
        if m := ACTIVATE.search(line):
            active.add(m.group(1))
            if float(m.group(2)) > 0:
                waits.append(float(m.group(2)))
        elif m := DEFER.search(line):
            bad += m.group(1) in active
        elif m := LOAD.search(line):
            stats = ast.literal_eval(m.group(1))
    return {"stats": stats, "waits": sorted(waits), "active_held": bad}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep", action="append", required=True)
    p.add_argument("--suite", default="")
    p.add_argument("--root", default=None)
    p.add_argument("--n-tasks", type=int, default=64)
    p.add_argument("--factor", type=float, default=3.0)
    p.add_argument("--anchor-ms", type=float, default=6.16)
    p.add_argument("--alt-anchor-ms", type=float, default=4.95, help="reported, not scored")
    p.add_argument("--ttft-ms", type=float, default=500.0)
    p.add_argument("--noise", type=float, default=0.15)
    a = p.parse_args()
    a.root = a.root or f"harbor_ab{a.suite}"

    runs = defaultdict(list)  # (arm, agents) -> run names
    for tag in a.sweep:
        for d in sorted(glob.glob(os.path.join(a.root, f"sw{tag}-*"))):
            m = ARM.match(os.path.basename(d))
            if m:
                runs[(m.group(1), int(m.group(2)))].append(os.path.basename(d))

    res = {}
    print(f"{'run':20s} {'inter':>6s} {'@4.95':>6s} {'tasks/h':>7s} {'p50/p90 min':>12s} "
          f"{'solved':>6s}  {'wait p50/p90/max s':>18s} {'forced':>6s} {'react':>5s} {'held!':>5s}")
    for key in sorted(runs, key=lambda k: (k[1], k[0] != "kv", k[0])):
        for run in runs[key]:
            r = res[run] = score(a.root, run, a)
            if "error" in r:
                print(f"{run:20s} {r['error']}")
                continue
            r["alt"] = score_run(a.root, run, a.n_tasks, a.factor, a.alt_anchor_ms,
                                 a.ttft_ms, a.suite)["interactive"]
            g = r["gate"] = gate_log(os.path.join(a.root, run, "stack.log"))
            tail = ""
            if key[0] != "kv":
                w, s = g["waits"], g["stats"]
                tail = (f"{pct(w, .5):6.0f}/{pct(w, .9):4.0f}/{max(w, default=0):6.0f} "
                        f"{s.get('task_forced', '?'):>6} {s.get('reactivated', '?'):>5} "
                        f"{g['active_held'] if g['active_held'] is not None else '?':>5}")
            print(f"{run:20s} {r['interactive']:6.3f} {r['alt']:6.3f} {r['throughput']:7.1f} "
                  f"{r['task_p50']:5.1f}/{r['task_p90']:<6.1f} {r['solved']:6d}  {tail}")

    def ok(arm, n):
        return [res[r] for r in runs.get((arm, n), []) if "error" not in res[r]]

    loads = sorted({n for _, n in runs})
    kv = {n: ok("kv", n) for n in loads}
    conclusive = {}
    print("\n### noise check (kv vs kv, interactive on target)")
    for n in loads:
        x = [r["interactive"] for r in kv[n]]
        conclusive[n] = len(x) >= 2 and max(x) - min(x) <= a.noise
        spread = f"{max(x) - min(x):.3f}" if len(x) >= 2 else "n/a"
        print(f"  {n} agents: kv {', '.join(f'{v:.3f}' for v in x)}  spread {spread}  "
              f"{'ok' if conclusive[n] else 'INCONCLUSIVE (rerun, not scored)'}")

    kv_solved = mean([r["solved"] / a.n_tasks for n in loads for r in kv[n]])
    print("\n### rule (means over reps vs mean kv at the same load)")
    print(f"{'arm':6s} {'load':>4s} {'inter':>6s} {'kv':>6s} {'p90/kv':>6s} {'thr/kv':>6s}")
    for arm in sorted({k[0] for k in runs if k[0] != "kv"}, key=lambda s: int(s[2:])):
        checks = defaultdict(list)
        for n in loads:
            rs = ok(arm, n)
            if not rs or not kv[n]:
                continue
            inter, kv_inter = mean([r["interactive"] for r in rs]), mean([r["interactive"] for r in kv[n]])
            p90 = mean([r["task_p90"] for r in rs]) / mean([r["task_p90"] for r in kv[n]])
            thr = mean([r["throughput"] for r in rs]) / mean([r["throughput"] for r in kv[n]])
            print(f"{arm:6s} {n:4d} {inter:6.3f} {kv_inter:6.3f} {p90:6.2f} {thr:6.2f}")
            checks["B1"].append(inter >= 0.60)
            checks["B2"].append(inter >= kv_inter + 0.25)
            checks["B3"].append(p90 <= 1.20)
            checks["B4"].append(thr >= 0.95)
        rs = [r for n in loads for r in ok(arm, n)]
        solved = mean([r["solved"] / a.n_tasks for r in rs])
        held = [r["gate"]["active_held"] for r in rs]
        forced = sum(r["gate"]["stats"].get("task_forced", 0) for r in rs)
        checks["B5"].append(abs(solved - kv_solved) <= 0.05)
        checks["B6"].append(None not in held and sum(held) == 0
                            and forced < 0.05 * a.n_tasks * len(rs))
        both = len(checks["B1"]) == len(loads)
        failed = [k for k, v in sorted(checks.items()) if not all(v)] + ([] if both else ["missing load"])
        print(f"  {arm}: solved {solved:.3f} vs kv {kv_solved:.3f}; held active-task requests "
              f"{sum(h or 0 for h in held)}; forced task admits {forced}")
        if not all(conclusive.values()):
            verdict = "no verdict: noise check failed at " + \
                ", ".join(str(n) for n in loads if not conclusive[n])
        else:
            verdict = "PASS" if not failed else "fails " + ", ".join(failed)
        print(f"  {arm}: {verdict}\n")


if __name__ == "__main__":
    main()
