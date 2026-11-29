"""Tabulate bench_*.json of one or more run_bench.sh jobs.

    python summarize.py 795531 795532            # plain table
    python summarize.py --tex 795531             # LaTeX rows for the document

Per batch size: nano (production; fastest and slowest of the job's nano processes), the three
PyTorch variants, Delta = median over trials of (had - noh) with its IQR, and Delta relative to
the fastest nano (the largest ratio) and to noh. Also the run-to-run spread across jobs and the
SM clocks nvidia-smi saw during the timed trials (when the bench recorded them).
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")


def load(job):
    nanos = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(LOGS, f"bench_nano_{job}_*.json")))]
    return nanos, json.load(open(os.path.join(LOGS, f"bench_torch_{job}.json")))


def row(job, B):
    nanos, t = load(job)
    B = str(B)
    tb = t["batches"][B]
    d = tb["had_minus_noh"]
    ns = [n["batches"][B]["bf16"]["median"] for n in nanos]
    return {"nano_min": min(ns), "nano_max": max(ns), "nanos": ns,
            "bf16": tb["bf16"]["median"], "noh": tb["noh"]["median"], "had": tb["had"]["median"],
            "delta": d["median"], "delta_iqr": d["q3"] - d["q1"],
            "rel_nano_max": d["median"] / min(ns), "rel_nano_min": d["median"] / max(ns),
            "rel_noh": d["median"] / tb["noh"]["median"]}


def clocks(entry):
    sm = [g["sm_mhz"] for g in entry.get("gpu", []) if "sm_mhz" in g]
    return f"{min(sm):.0f}-{max(sm):.0f}" if sm else "-"


def main(args):
    tex = args and args[0] == "--tex"
    jobs = args[1:] if tex else args
    batches = list(load(jobs[0])[1]["batches"].keys())
    for job in jobs:
        nanos, t = load(job)
        if tex:
            print(f"% job {job}")
            for B in batches:
                r = row(job, B)
                ns = r["nano_min"] if r["nano_max"] - r["nano_min"] < 0.0005 else None
                nano = f"{ns:.3f}" if ns is not None else f"{r['nano_min']:.3f}--{r['nano_max']:.3f}"
                rel = (f"{100 * r['rel_nano_max']:.1f}" if ns is not None
                       else f"{100 * r['rel_nano_min']:.1f}--{100 * r['rel_nano_max']:.1f}")
                print(f"    {B:>2} & {nano} & {r['bf16']:.3f} & {r['noh']:.3f} & {r['had']:.3f} & "
                      f"{r['delta']:.3f} & {r['delta_iqr']:.3f} & {rel}\\% & {100 * r['rel_noh']:.1f}\\% \\\\")
            continue
        print(f"job {job}  node {t['node']}  ({len(nanos)} nano processes)")
        print(f"{'B':>3} {'nano':>22} {'bf16':>7} {'noh':>7} {'had':>7} {'Delta':>7} {'IQR':>6} "
              f"{'D/nano':>13} {'D/noh':>6}  SM MHz (noh / had / nano procs)")
        for B in batches:
            r = row(job, B)
            nano = "/".join(f"{x:.3f}" for x in r["nanos"])
            sm = " / ".join([clocks(t["batches"][B]["noh"]), clocks(t["batches"][B]["had"])]
                            + [clocks(n["batches"][B]["bf16"]) for n in nanos])
            print(f"{B:>3} {nano:>22} {r['bf16']:7.3f} {r['noh']:7.3f} {r['had']:7.3f} {r['delta']:7.3f} "
                  f"{r['delta_iqr']:6.3f} {100 * r['rel_nano_min']:5.1f}-{100 * r['rel_nano_max']:5.1f}% "
                  f"{100 * r['rel_noh']:5.1f}%  {sm}")
        p = t.get("profile_b1")
        if p:
            print("profile (B=1, eager):", json.dumps(p))
    if len(jobs) > 1 and not tex:
        print("max run-to-run difference of the medians (ms):")
        for B in batches:
            rs = [row(j, B) for j in jobs]
            print(f"{B:>3}", {k: round(max(r[k] for r in rs) - min(r[k] for r in rs), 4)
                              for k in ("nano_min", "noh", "had", "delta")})


if __name__ == "__main__":
    main(sys.argv[1:])
