"""Metrics of the activation statistics that act_dist.py writes (tap.py schema), as CSV.

    python act_metrics.py logs/act_dist/<tag>.pt        # -> <tag>.csv (per layer), <tag>_pooled.csv
    python act_metrics.py --compare a.pt b.pt           # shared taps of two runs (the nano check)

Columns not defined here come from mamba3_distribution/distribution.py (same definitions).
New ones:
  rms                    sqrt(std^2 + mean^2)
  p99999_abs             like p999_abs / p9999_abs (upper edge of the histogram bin)
  best_clip_sqnr_int{b}  best SQNR (dB) of a symmetric uniform b-bit quantizer (levels -m..m,
                         m = 2^(b-1) - 1, step = clip / m), one clip per tensor per layer, over the
                         clips absmax * 2^(-k/8), k = 0..120 (15 octaves in 1/8-octave steps)
  best_clip_int{b}       that clip; best_clip_q_int{b}: the fraction of nonzero |x| <= clip
  int_width_eq_bf16      smallest b in 2..32 with best_clip_sqnr >= BF16_SQNR_DB (nan if none)
  frac_zero_code_int{b}  fraction of all elements (exact zeros included) with |x| < step / 2
  ch_meanabs_spread_bits log2(max / median) of the per-channel mean |x|, like ch_spread_bits
  ch_absmax_max/_min     extremes of the per-channel absmax
  asym_bit_save          log2(2 max(q+, q-) / (q+ + q-)), q+- = p99.99 of the positive / negative
                         histogram (0 for an empty side)
SQNR = signal / error energy. Signal: exact, count * (std^2 + mean^2). Error: from the histogram,
integrated exactly over intervals in which the elements are taken as uniform in x (sub_intervals):
rounding error inside the clip, (|x| - clip)^2 beyond it. (Point samples would alias once the step
is finer than the sub-point spacing, e.g. INT16.) The intervals: one per bin with the bin's exact
mean and variance of |x| (tap.py hist_sum / hist_sumsq), or, for files without those, SUB = 16
sub-intervals per 1/16-octave bin evenly spaced in log2|x|. The second is off by up to 2 dB where
most of a tap sits inside one bin (alpha piled just below 1). Exact zeros are not in the histogram
and cost no error. Needs n_nonfinite == 0; values >= 2^16 (or < 2^-32) sit clamped in the end bin
(warned), which only the moment intervals place correctly.
"""
import argparse
import csv
import math
import os
import sys

import torch

sys.path.insert(0, "/home/m314510193/GithubMamba3Train/mamba3_distribution")
import distribution as D  # noqa: E402  (hist_quantile, summarize, merge_stats, parse_key)

BF16_SQNR_DB = 55.6            # BF16 rounding of a Gaussian-like tensor (given)
CLIP_K = torch.arange(15 * 8 + 1, dtype=torch.float64)
SUB = 16
BITS = (4, 8, 16)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NAN = float("nan")

# data-flow order of the taps, for the CSV rows
TAP_ORDER = ["resid_in", "u", "dd_dt", "dd_A", "trap_raw", "angles_raw", "z", "x", "B_raw", "C_raw",
             "A", "dt_biased", "DT", "ADT", "alpha", "beta", "gamma", "B_normed", "C_normed",
             "B_biased", "C_biased", "angles_inc", "angles_cumsum", "B_rope", "C_rope", "x_post_mimo",
             "z_post_mimo", "z_post_silu", "ssm_u_gamma", "ssm_u", "ssm_state", "ssm_mimo_ver_out", "y_mimo_ver_ew_mult",
             "y_pre_outproj", "out", "resid_mid", "mlp_in", "mlp_up", "mlp_gate", "mlp_silu", "mlp_act",
             "mlp_out", "resid_final", "norm_f_out"]


def _rank(name):
    return TAP_ORDER.index(name) if name in TAP_ORDER else len(TAP_ORDER)


def sub_intervals(st):
    """(a, b, w): edges in |x| and element counts of intervals over which the elements are taken
    as uniform in x.
    With hist_sum / hist_sumsq (this branch's tap.py): one interval per nonzero bin, with the bin's
    exact mean and variance of |x| (mean -+ sqrt(3) std), inside [absmin_nonzero, absmax]. Exact
    for a bin that falls inside one quantization cell, whatever its shape inside the bin.
    Without them (e.g. nano's files): SUB sub-intervals per bin, evenly spaced in log2|x|; the top
    bin ends at the exact absmax and the bottom one starts at absmin_nonzero."""
    h = st["hist"].to(torch.float64)
    width = (st["hist_hi"] - st["hist_lo"]) / st["hist_bins"]
    idx = torch.nonzero(h > 0).flatten()
    amin = st.get("absmin_nonzero", NAN)
    if "hist_sum" in st:
        n = h[idx]
        mu = st["hist_sum"].to(torch.float64)[idx] / n
        half = (3 * (st["hist_sumsq"].to(torch.float64)[idx] / n - mu * mu).clamp_min(0)).sqrt()
        half = torch.maximum(half, 1e-7 * mu)           # a point mass: a vanishing interval
        a = (mu - half).clamp_min(amin if 0 < amin < math.inf else 0.0)
        b = (mu + half).clamp_max(st["absmax"])
        a = torch.minimum(a, b * (1 - 1e-7))
        return a.to(DEV), b.to(DEV), n.to(DEV)
    lo = st["hist_lo"] + width * idx.double()            # log2 edges of each nonzero bin
    hi = lo + width
    hi[-1] = min(float(hi[-1]), math.log2(st["absmax"]))
    lo[-1] = min(float(lo[-1]), float(hi[-1]) - width / SUB)
    if 0 < amin < math.inf:
        lo[0] = max(float(lo[0]), math.log2(amin))
        hi[0] = max(float(hi[0]), float(lo[0]) + width / SUB)
    e = lo[:, None] + (hi - lo)[:, None] * (torch.arange(SUB + 1, dtype=torch.float64) / SUB)
    a, b = torch.exp2(e[:, :-1]).flatten(), torch.exp2(e[:, 1:]).flatten()
    w = (h[idx] / SUB)[:, None].expand(-1, SUB).flatten()
    return a.to(DEV), b.to(DEV), w.to(DEV)


def error_energy(sub, clips, bits):
    """Squared error summed over the elements, for each clip (tensor (C,))."""
    a, b, w = sub
    m = 2 ** (bits - 1) - 1
    c = clips.to(DEV)[:, None]
    s = c / m

    def F(x):  # integral of e(u)^2 from -s/2 to x, e = rounding error: n whole periods + a part
        n = torch.floor(x / s + 0.5)
        r = x - n * s
        return n * s ** 3 / 12 + (r ** 3 + (s / 2) ** 3) / 3

    top = torch.minimum(b, c)              # [a, top]: inside the clip
    bot = torch.maximum(a, c)              # [bot, b]: saturated to the clip
    rnd = torch.where(top > a, F(top) - F(a), 0.0)
    sat = torch.where(b > bot, ((b - c) ** 3 - (bot - c) ** 3) / 3, 0.0)
    return ((rnd + sat) / (b - a) * w).sum(-1)


def signal_energy(st):
    return st["count"] * (st["std"] ** 2 + st["mean"] ** 2)


def best_clip(st, sub, bits):
    """(clip, SQNR dB) maximizing the SQNR over the clip grid."""
    clips = st["absmax"] * torch.exp2(-CLIP_K / 8)
    db = 10 * torch.log10(signal_energy(st) / error_energy(sub, clips, bits))
    k = int(torch.argmax(db))
    return float(clips[k]), float(db[k])


def mass_below(sub, t):
    """Elements in the histogram with |x| < t."""
    a, b, w = sub
    return float((((t - a) / (b - a)).clamp(0, 1) * w).sum())


def asym_bit_save(st):
    neg = st["hist_neg"].to(torch.float64)
    q = [D.hist_quantile({**st, "hist": h}, 0.9999) if float(h.sum()) > 0 else 0.0
         for h in (st["hist"].to(torch.float64) - neg, neg)]
    return math.log2(2 * max(q) / sum(q)) if max(q) > 0 else NAN


def metrics(st, key="", warn=True):
    s = D.summarize(st)
    row = {k: s[k] for k in ("count", "min", "max", "absmax", "absmin_nonzero", "mean", "std")}
    row["rms"] = math.sqrt(st["std"] ** 2 + st["mean"] ** 2)
    row.update(mean_abs=s["mean_abs"], p999_abs=s["p999_abs"], p9999_abs=s["p9999_abs"],
               p99999_abs=D.hist_quantile(st, 0.99999))
    ok = st["n_nonfinite"] == 0 and st["count"] > st["n_zero"] and st["absmax"] > 0
    if st["n_nonfinite"] and warn:
        print(f"WARNING {key}: {st['n_nonfinite']} non-finite values, SQNR metrics left nan", flush=True)
    if st["absmax"] >= 2.0 ** st["hist_hi"] and warn:
        print(f"WARNING {key}: absmax {st['absmax']:.4g} >= 2^{st['hist_hi']:g}, values clamped into "
              f"the last histogram bin", flush=True)
    # values below 2^hist_lo sit clamped in bin 0; only their energy can matter to the SQNR
    if float(st["hist"][0]) * 2.0 ** (2 * st["hist_lo"]) > 1e-9 * signal_energy(st) and warn:
        print(f"WARNING {key}: {int(st['hist'][0])} values below 2^{st['hist_lo']:g} clamped into the "
              f"first histogram bin carry > 1e-9 of the energy", flush=True)
    sub = sub_intervals(st) if ok else None
    n_nz = st["count"] - st["n_zero"]
    best = {}
    for b in BITS:
        clip, db = best_clip(st, sub, b) if ok else (NAN, NAN)
        best[b] = clip
        row[f"best_clip_sqnr_int{b}"] = db
    for b in BITS:
        row[f"best_clip_int{b}"] = best[b]
    for b in BITS:
        row[f"best_clip_q_int{b}"] = mass_below(sub, best[b]) / n_nz if ok else NAN
    row["int_width_eq_bf16"] = NAN
    if ok:
        for b in range(2, 33):
            if best_clip(st, sub, b)[1] >= BF16_SQNR_DB:
                row["int_width_eq_bf16"] = b
                break
    for b in (4, 8):
        step = best[b] / (2 ** (b - 1) - 1)
        row[f"frac_zero_code_int{b}"] = ((st["n_zero"] + mass_below(sub, step / 2)) / st["count"]
                                          if ok else NAN)
    ca = st["ch_absmax"]
    row.update(outlier_ratio=s["outlier_ratio"], had_bit_save=s["had_bit_save"],
               ch_spread_bits=s["ch_spread_bits"],
               # the same max / median rule, applied to the per-channel mean |x|
               ch_meanabs_spread_bits=D.channel_spread_bits({"ch_absmax": st["ch_meanabs"]}),
               ch_absmax_max=float(ca.max()) if ca.numel() else NAN,
               ch_absmax_min=float(ca.min()) if ca.numel() else NAN,
               asym_bit_save=asym_bit_save(st) if "hist_neg" in st else NAN,
               meanabs_ratio_normal=s["meanabs_ratio_normal"], excess_kurt=s["excess_kurt"],
               frac_zero=s["frac_zero"], n_nonfinite=s["n_nonfinite"])
    return row


def by_tap(stats):
    """{tap: [(layer, st), ...]} in data-flow order, layers ascending (None for model-level taps)."""
    out = {}
    for k, st in stats.items():
        layer, name = D.parse_key(k)
        out.setdefault(name, []).append((layer, st))
    return {n: sorted(v, key=lambda x: -1 if x[0] is None else x[0])
            for n, v in sorted(out.items(), key=lambda kv: (_rank(kv[0]), kv[0]))}


def table(stats, warn=True):
    """(per-layer rows, pooled rows)."""
    rows, pooled = [], []
    for name, sts in by_tap(stats).items():
        for layer, st in sts:
            rows.append({"layer": "" if layer is None else layer, "tap": name,
                         **metrics(st, f"L{layer}/{name}", warn)})
        absmax = [st["absmax"] for _, st in sts]
        merged = D.merge_stats([st for _, st in sts])
        for f in ("hist_sum", "hist_sumsq"):          # merge_stats does not know these
            if all(f in st for _, st in sts):
                merged[f] = sum(st[f].to(torch.float64) for _, st in sts)
        pooled.append({"tap": name, "n_layers": len(sts), "absmax_layer_min": min(absmax),
                       "absmax_layer_max": max(absmax), **metrics(merged, f"pooled/{name}", False)})
    return rows, pooled


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def write_csvs(pt):
    stats = torch.load(pt, weights_only=False)["stats"]
    rows, pooled = table(stats)
    base = pt[:-3] if pt.endswith(".pt") else pt
    return write_csv(rows, base + ".csv"), write_csv(pooled, base + "_pooled.csv")


def check_sqnr(tensors, tol_db=0.1):
    """Histogram SQNR at the chosen clip vs exact fake quantization of the same tensor.
    tensors: {key: tensor}. Returns [(key, bits, hist dB, exact dB)] and the worst |difference|."""
    from mamba_ssm.utils.tap import _Stat
    out = []
    for key, t in tensors.items():
        flat = t.detach().float().reshape(-1, 1).to(DEV)
        st = _Stat(t, 1, flat.device)
        st.update(flat)
        st = st.finalize()
        if st["count"] == st["n_zero"]:
            continue
        sub = sub_intervals(st)
        x = flat.double().flatten()
        for b in BITS:
            clip, db = best_clip(st, sub, b)
            m = 2 ** (b - 1) - 1
            step = clip / m
            q = torch.clamp(torch.round(x / step), -m, m) * step
            exact = 10 * math.log10(float((x * x).sum()) / float(((x - q) ** 2).sum()))
            out.append((key, b, db, exact))
    worst = max(abs(h - e) for _, _, h, e in out)
    return out, worst


def compare(pt_a, pt_b):
    """Shared taps of two .pt files: counts equal, |d mean| and |d std| <= 1 % of std,
    |d absmax| <= 2 % of absmax, p99.9 within one histogram bin. Returns the number of failures."""
    A = torch.load(pt_a, weights_only=False)["stats"]
    B = torch.load(pt_b, weights_only=False)["stats"]
    shared = sorted(set(A) & set(B), key=lambda k: (_rank(D.parse_key(k)[1]), k))
    print(f"{len(shared)} shared keys; only in {os.path.basename(pt_a)}: "
          f"{sorted({D.parse_key(k)[1] for k in set(A) - set(B)})}; only in {os.path.basename(pt_b)}: "
          f"{sorted({D.parse_key(k)[1] for k in set(B) - set(A)})}")
    one_bin = 2.0 ** ((A[shared[0]]["hist_hi"] - A[shared[0]]["hist_lo"]) / A[shared[0]]["hist_bins"])
    fails, worst = [], {}
    for k in shared:
        a, b = A[k], B[k]
        sd = a["std"] if a["std"] > 0 else 1.0
        d = {"mean": abs(a["mean"] - b["mean"]) / sd, "std": abs(a["std"] - b["std"]) / sd,
             "absmax": abs(a["absmax"] - b["absmax"]) / max(a["absmax"], 1e-30)}
        pa, pb = D.hist_quantile(a, 0.999), D.hist_quantile(b, 0.999)
        d["p999_bins"] = abs(math.log(pa / pb) / math.log(one_bin)) if pa > 0 and pb > 0 else 0.0
        for n, v in d.items():
            if v >= worst.get(n, (-1.0, ""))[0]:
                worst[n] = (v, k)
        bad = [n for n, lim in (("mean", .01), ("std", .01), ("absmax", .02), ("p999_bins", 1.001))
               if d[n] > lim]
        if a["count"] != b["count"]:
            bad.append(f"count {a['count']} != {b['count']}")
        if bad:
            fails.append((k, bad, d))
    for n, (v, k) in worst.items():
        print(f"  worst {n:<10} {v:9.4f}  at {k}")
    for k, bad, d in fails:
        print(f"FAIL {k:<28} {', '.join(bad):<40} " + "  ".join(f"{n} {v:.4f}" for n, v in d.items()))
    print(f"{len(shared) - len(fails)}/{len(shared)} shared keys within tolerance")
    return len(fails)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pt", nargs="+")
    ap.add_argument("--compare", action="store_true", help="compare the two .pt files given")
    args = ap.parse_args()
    if args.compare:
        sys.exit(1 if compare(*args.pt) else 0)
    for pt in args.pt:
        print("\n".join(write_csvs(pt)))


if __name__ == "__main__":
    main()
