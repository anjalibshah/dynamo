# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score the task-admission experiments against their pre-registered rules.

Pools runs sw<tag>-<arm>-n<agents> over every --sweep (one tag per rep). Arms:
kv (stock), tc<C> (taskcap, cap C), engine decode regulation (cbsn<M>, or dr<M>
for the decode-regulation PR's scheduler) and tc<C>cbsn<M> / tc<C>dr<M> (both).
Per run, as tradeoff_report.py: interactive on target (500 ms + 3 x 6.16 ms per
token, T80 window), tasks/h to T80, agent task wall time p90, solved. From the taper_router stack.log of tc runs: queue waits
(taper.task_activate waited=), forced task admits, and held requests of tasks
that were already active (must be 0). From engine runs: engine health as
engine_ab_report.py (skip share, step-time error, decision p99).

Noise check: if the kv runs at a load differ by more than --noise in
interactive on target, that load is inconclusive and no verdict is given.

--rules taskcap (TASK_ADMISSION_PREREG.md §4.5), per tc cap, means over reps
against the mean kv at the same load:
  B1  interactive >= 0.60 at both loads
  B2  interactive >= kv + 0.25 at both loads
  B3  task p90 <= 1.20 x kv at both loads
  B4  throughput >= 0.95 x kv at both loads
  B5  solved rate within 5 points of kv (all runs of the arm vs all kv runs)
  B6  no request of an active task held; forced task admits < 5% of tasks

--rules engine (ENGINE_VS_TASKCAP_PREREG.md §7), per engine arm, same means:
  E1  interactive >= 0.80
  E2  interactive >= kv + 0.25
  E3  task p90 <= 1.20 x kv
  E4  throughput >= 0.95 x kv
  E5  solved rate within 5 points of kv
  E6  every run regulated (not failed open, steps regulated and skipped),
      step-time median error <= 0.15, decision p99 <= 1000 us
and against each tc arm (no combined arm):
  C1  engine arm throughput >= tc throughput
  C2  engine arm interactive >= tc interactive - 0.05
Other arms are reported against kv with no rule; per-rep pairs are printed.

    python3 taskcap_report.py --sweep t1 --sweep t2 --suite=-mm \\
        --root $REPO/harbor_ab-mm [--rules engine]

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

from engine_ab_report import engine_health, pct, score
from sweep_report import score_run

ARM = re.compile(r"sw(.+?)-(kv|tc\d+|(?:tc\d+)?(?:cbsn|dr)[\d.]+)-n(\d+)$")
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


def healthy(h: dict, a) -> bool:
    """E6 for one run: regulation ran and stayed within its error and time bounds."""
    return (not h["disabled"] and h["regulated"] > 0 and h["skipped"] > 0
            and h["pred_err"] is not None and h["pred_err"] <= a.max_pred_err
            and h["decide_p99_us"] is not None and h["decide_p99_us"] <= a.max_decide_p99_us)


def engine_rule(m: dict, tc: dict | None = None) -> dict:
    """E1-E4 for one load from the arm's means (and C1-C2 against a tc arm's)."""
    out = {"E1": m["inter"] >= 0.80, "E2": m["inter"] >= m["kv_inter"] + 0.25,
           "E3": m["p90"] <= 1.20, "E4": m["thr_kv"] >= 0.95}
    if tc is not None:
        out["C1"] = m["thr"] >= tc["thr"]
        out["C2"] = m["inter"] >= tc["inter"] - 0.05
    return out


def is_engine(arm: str) -> bool:
    return "cbsn" in arm or "dr" in arm


def arm_order(arm: str) -> tuple:
    kind = 0 if arm == "kv" else 1 if not is_engine(arm) else 3 if arm.startswith("tc") else 2
    return kind, arm


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep", action="append", required=True)
    p.add_argument("--suite", default="")
    p.add_argument("--root", default=None)
    p.add_argument("--rules", choices=("taskcap", "engine"), default="taskcap")
    p.add_argument("--n-tasks", type=int, default=64)
    p.add_argument("--factor", type=float, default=3.0)
    p.add_argument("--anchor-ms", type=float, default=6.16)
    p.add_argument("--alt-anchor-ms", type=float, default=4.95, help="reported, not scored")
    p.add_argument("--ttft-ms", type=float, default=500.0)
    p.add_argument("--noise", type=float, default=0.15)
    p.add_argument("--max-pred-err", type=float, default=0.15)
    p.add_argument("--max-decide-p99-us", type=float, default=1000.0)
    a = p.parse_args()
    a.root = a.root or f"harbor_ab{a.suite}"

    runs = defaultdict(list)  # (arm, agents) -> run names
    tag_of = {}
    for tag in a.sweep:
        for d in sorted(glob.glob(os.path.join(a.root, f"sw{tag}-*"))):
            m = ARM.match(os.path.basename(d))
            if m and m.group(1) == tag:
                runs[(m.group(2), int(m.group(3)))].append(os.path.basename(d))
                tag_of[os.path.basename(d)] = tag

    res = {}
    print(f"{'run':24s} {'inter':>6s} {'@4.95':>6s} {'tasks/h':>7s} {'p50/p90 min':>12s} "
          f"{'solved':>6s}  {'wait p50/p90/max s':>18s} {'forced':>6s} {'react':>5s} {'held!':>5s}"
          f"  {'skip/err/p99us':>16s}")
    for key in sorted(runs, key=lambda k: (k[1], arm_order(k[0]))):
        for run in runs[key]:
            r = res[run] = score(a.root, run, a)
            if "error" in r:
                print(f"{run:24s} {r['error']}")
                continue
            r["alt"] = score_run(a.root, run, a.n_tasks, a.factor, a.alt_anchor_ms,
                                 a.ttft_ms, a.suite)["interactive"]
            g = r["gate"] = gate_log(os.path.join(a.root, run, "stack.log"))
            tail = f"{'':18s} {'':>6s} {'':>5s} {'':>5s}"
            if key[0].startswith("tc"):
                w, s = g["waits"], g["stats"]
                tail = (f"{pct(w, .5):6.0f}/{pct(w, .9):4.0f}/{max(w, default=0):6.0f} "
                        f"{s.get('task_forced', '?'):>6} {s.get('reactivated', '?'):>5} "
                        f"{g['active_held'] if g['active_held'] is not None else '?':>5}")
            if is_engine(key[0]):
                h = r["engine"] = engine_health(a.root, run)
                share = f"{h['skipped'] / h['regulated']:.0%}" if h["regulated"] else "-"
                err = "-" if h["pred_err"] is None else f"{h['pred_err']:.0%}"
                tail += (f"  {share:>4s}/{err:>4s}/{h['decide_p99_us'] or 0:<5.0f}"
                         + (" OFF" if h["disabled"] else "" if healthy(h, a) else " !"))
            print(f"{run:24s} {r['interactive']:6.3f} {r['alt']:6.3f} {r['throughput']:7.1f} "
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
    noise_note = ("" if all(conclusive.values()) else "no verdict: noise check failed at "
                  + ", ".join(str(n) for n in loads if not conclusive[n]))

    kv_solved = mean([r["solved"] / a.n_tasks for n in loads for r in kv[n]])
    arms = sorted({k[0] for k in runs if k[0] != "kv"}, key=arm_order)
    print("\n### means over reps vs mean kv at the same load")
    print(f"{'arm':12s} {'load':>4s} {'reps':>4s} {'inter':>6s} {'kv':>6s} {'p90/kv':>6s} "
          f"{'thr/kv':>6s} {'solved':>6s}")
    summary = {}  # (arm, n) -> means
    for arm in arms:
        for n in loads:
            rs = ok(arm, n)
            if not rs or not kv[n]:
                continue
            m = summary[(arm, n)] = {
                "inter": mean([r["interactive"] for r in rs]),
                "kv_inter": mean([r["interactive"] for r in kv[n]]),
                "thr": mean([r["throughput"] for r in rs]),
                "p90": mean([r["task_p90"] for r in rs]) / mean([r["task_p90"] for r in kv[n]]),
                "thr_kv": mean([r["throughput"] for r in rs]) / mean([r["throughput"] for r in kv[n]]),
                "solved": mean([r["solved"] / a.n_tasks for r in rs]),
            }
            print(f"{arm:12s} {n:4d} {len(rs):4d} {m['inter']:6.3f} {m['kv_inter']:6.3f} "
                  f"{m['p90']:6.2f} {m['thr_kv']:6.2f} {m['solved']:6.3f}")
    print(f"{'kv':12s} {'':4s} {'':4s} {'':6s} {'':6s} {'':6s} {'':6s} {kv_solved:6.3f}")

    def verdict(checks, missing):
        failed = [k for k, v in sorted(checks.items()) if not all(v)] + (["missing load"] if missing else [])
        if noise_note:
            return noise_note
        return "PASS" if not failed else "fails " + ", ".join(failed)

    if a.rules == "taskcap":
        print("\n### rule B1-B6 (TASK_ADMISSION_PREREG.md)")
        for arm in [x for x in arms if not is_engine(x)]:
            checks = defaultdict(list)
            for n in loads:
                if (m := summary.get((arm, n))) is None:
                    continue
                checks["B1"].append(m["inter"] >= 0.60)
                checks["B2"].append(m["inter"] >= m["kv_inter"] + 0.25)
                checks["B3"].append(m["p90"] <= 1.20)
                checks["B4"].append(m["thr_kv"] >= 0.95)
            rs = [r for n in loads for r in ok(arm, n)]
            solved = mean([r["solved"] / a.n_tasks for r in rs])
            held = [r["gate"]["active_held"] for r in rs]
            forced = sum(r["gate"]["stats"].get("task_forced", 0) for r in rs)
            checks["B5"].append(abs(solved - kv_solved) <= 0.05)
            checks["B6"].append(None not in held and sum(held) == 0
                                and forced < 0.05 * a.n_tasks * len(rs))
            print(f"  {arm}: solved {solved:.3f} vs kv {kv_solved:.3f}; held active-task requests "
                  f"{sum(h or 0 for h in held)}; forced task admits {forced}")
            print(f"  {arm}: {verdict(checks, len(checks['B1']) != len(loads))}\n")
        return

    print("\n### rule E1-E6, C1-C2 (ENGINE_VS_TASKCAP_PREREG.md)")
    tcs = [x for x in arms if x.startswith("tc") and not is_engine(x)]
    for arm in [x for x in arms if is_engine(x) and not x.startswith("tc")]:
        checks = defaultdict(list)
        for n in loads:
            if (m := summary.get((arm, n))) is None:
                continue
            for k, v in engine_rule(m).items():
                checks[k].append(v)
            for tc in tcs:
                if (t := summary.get((tc, n))) is None:
                    checks[f"C1/C2 vs {tc} (missing)"].append(False)
                    continue
                for k, v in engine_rule(m, t).items():
                    if k[0] == "C":
                        checks[f"{k} vs {tc}"].append(v)
                print(f"  {arm} vs {tc} at {n}: throughput {m['thr']:.1f} vs {t['thr']:.1f}, "
                      f"interactive {m['inter']:.3f} vs {t['inter']:.3f}")
                for tag in a.sweep:
                    pair = [res[r] for x in (arm, tc) for r in runs.get((x, n), [])
                            if tag_of[r] == tag and "error" not in res[r]]
                    if len(pair) == 2:
                        print(f"    rep {tag}: throughput {pair[0]['throughput']:.1f} vs "
                              f"{pair[1]['throughput']:.1f}, interactive "
                              f"{pair[0]['interactive']:.3f} vs {pair[1]['interactive']:.3f}")
        rs = [r for n in loads for r in ok(arm, n)]
        solved = mean([r["solved"] / a.n_tasks for r in rs])
        checks["E5"].append(abs(solved - kv_solved) <= 0.05)
        sick = [r for n in loads for r in runs.get((arm, n), [])
                if "error" not in res[r] and not healthy(res[r]["engine"], a)]
        checks["E6"].append(bool(rs) and not sick)
        print(f"  {arm}: solved {solved:.3f} vs kv {kv_solved:.3f}; runs failing engine health: "
              f"{', '.join(sick) or 'none'}")
        engine = [k for k in checks if k[0] == "E"]
        comp = [k for k in checks if k[0] == "C"]
        missing = len(checks["E1"]) != len(loads)
        print(f"  {arm} E1-E6: {verdict({k: checks[k] for k in engine}, missing)}")
        if comp:
            print(f"  {arm} C1-C2: {verdict({k: checks[k] for k in comp}, missing)}")
        print()


if __name__ == "__main__":
    main()
