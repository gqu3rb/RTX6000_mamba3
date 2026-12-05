"""Histogram page for act_dist runs: copies act_hist.html (this folder) to logs/act_dist/ and writes
act_hist_data.js beside it. The page opens from disk, with no server.

    python act_hist_page.py                  # the three GPTQ runs: noh, fused, had
    python act_hist_page.py a.pt b.pt ...    # any act_dist runs (at most MAX_RUNS)

Per run and tap: the log2|x| histogram of each layer (tap.py: 1/16-octave bins, x > 0 and x < 0
kept apart) and "all/<tap>", the average over the layers. Every layer of a tap sees the same number
of values (asserted), so that average is also the pooled histogram of act_metrics' _pooled.csv.
The numbers in the page's table come from each run's <tag>.csv and <tag>_pooled.csv.
"""
import argparse
import base64
import csv
import json
import math
import os
import shutil
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # this tree's mamba_ssm, not the site-packages copy
from act_metrics import TAP_ORDER                  # noqa: E402
from had_quant import GROUP_OF                     # noqa: E402

OUTDIR = os.path.join(HERE, "logs", "act_dist")
DEFAULT = [os.path.join(OUTDIR, f"act_dist_torch_{v}_gptq.pt") for v in ("noh", "fused", "had")]
STATS = ["count", "mean", "std", "absmax", "p9999_abs", "excess_kurt", "frac_zero",
         "best_clip_sqnr_int8", "best_clip_sqnr_int4", "best_clip_int8", "best_clip_int4",
         "int_width_eq_bf16", "frac_zero_code_int8", "ch_spread_bits"]
EMPTY = 65535                                      # uint16 code of an empty bin
MAX_RUNS = 8                                       # series colours defined in act_hist.html


def encode(counts):
    """Counts as uint16 round(1024 log2 count), base64: <= 0.034 % error, half the size of float32."""
    q = np.full(counts.shape, EMPTY, np.uint16)
    nz = counts > 0
    q[nz] = np.round(1024 * np.log2(counts[nz]))
    assert (q[nz] < EMPTY).all()
    return base64.b64encode(q.astype("<u2").tobytes()).decode()


def entry(pos, neg, count):
    """[first bin, element count (zeros included), codes of x>0 then x<0 over the occupied bins]."""
    nz = np.flatnonzero(pos + neg)
    if not len(nz):
        return [0, count, ""]
    a, b = nz[0], nz[-1] + 1
    return [int(a), count, encode(np.concatenate([pos[a:b], neg[a:b]]))]


def num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None         # JSON has no nan / inf


def read_stats(path, key_of):
    if not os.path.exists(path):
        print(f"warning: {path} missing, the page shows no numbers for this run")
        return {}
    with open(path) as f:
        return {key_of(r): [num(r.get(c)) for c in STATS] for r in csv.DictReader(f)}


def load(pt):
    d = torch.load(pt, map_location="cpu", weights_only=False)
    meta, stats = d["meta"], d["stats"]
    a = meta["args"]
    label = a.get("variant", "noh") + (f" − {'+'.join(a['off'])}" if a.get("off") else "")
    if a["impl"] != "torch":
        label = f"{a['impl']} {label}"
    if a["weights"] != "gptq":
        label += f" ({a['weights']} weights)"
    hist, per_tap = {}, {}
    for key, st in stats.items():
        name = key.split("/")[-1]
        neg = st["hist_neg"].numpy()
        pos = st["hist"].numpy() - neg
        hist[key] = entry(pos, neg, int(st["count"]))
        if "/" in key:
            per_tap.setdefault(name, []).append((pos, neg, int(st["count"])))
    for name, ls in per_tap.items():
        counts = {c for _, _, c in ls}
        assert len(counts) == 1, f"{pt}: {name} has unequal counts over layers, so all/ is not the average"
        hist[f"all/{name}"] = entry(sum(p for p, _, _ in ls), sum(n for _, n, _ in ls), counts.pop() * len(ls))
    base = pt[:-3]
    rows = read_stats(base + ".csv", lambda r: f"L{int(r['layer']):02d}/{r['tap']}" if r["layer"] else r["tap"])
    rows.update(read_stats(base + "_pooled.csv", lambda r: f"all/{r['tap']}"))
    info = {"label": label, "tag": meta["tag"], "job": meta.get("job"), "tokens": a["n_seq"] * 2048,
            "shard": a["shard"], "weights": a["weights"], "file": os.path.basename(pt)}
    st0 = next(iter(stats.values()))
    grid = (st0["hist_lo"], st0["hist_hi"], st0["hist_bins"])
    return info, hist, rows, grid, {k.split("/")[-1]: ("/" in k) for k in stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pt", nargs="*", default=DEFAULT)
    ap.add_argument("-o", "--outdir", default=OUTDIR)
    args = ap.parse_args()
    assert len(args.pt) <= MAX_RUNS, f"at most {MAX_RUNS} runs on one page"
    runs, hists, rows, grids, layered = [], [], [], set(), {}
    for pt in args.pt:
        info, h, r, g, lay = load(pt)
        runs.append(info), hists.append(h), rows.append(r), grids.add(g), layered.update(lay)
        print(f"{info['label']:<12} {len(h)} histograms, {len(r)} stat rows  <- {pt}")
    assert len(grids) == 1, f"runs use different histogram grids: {grids}"
    lo, hi, bins = grids.pop()
    names = sorted(layered, key=lambda n: (TAP_ORDER.index(n) if n in TAP_ORDER else len(TAP_ORDER), n))
    layers = sorted({int(k[1:3]) for h in hists for k in h if k.startswith("L")})
    data = {"lo": lo, "perOct": bins / (hi - lo), "stats": STATS, "runs": runs, "layers": layers,
            "taps": [{"name": n, "group": GROUP_OF.get(n), "layered": layered[n]} for n in names],
            "hist": hists, "rows": rows}
    os.makedirs(args.outdir, exist_ok=True)
    js = os.path.join(args.outdir, "act_hist_data.js")
    with open(js, "w") as f:
        f.write("window.ACT_HIST=" + json.dumps(data, separators=(",", ":")) + ";\n")
    page = os.path.join(args.outdir, "act_hist.html")
    shutil.copyfile(os.path.join(HERE, "act_hist.html"), page)
    print(f"{page}\n{js} ({os.path.getsize(js) / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
