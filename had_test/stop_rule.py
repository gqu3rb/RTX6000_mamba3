"""Stopping rule of the "Model Training for Model B" slide (Activation Quantization Specification
and Model Training.pdf, P.4), evaluated on one checkpoint. Run through run_stop_rule.sh:

    python stop_rule.py --reference --ref logs/stop_rule_reference.json     # once: open weights = 100B
    python stop_rule.py --model <hf folder of tokens-<N>B.ckpt> --tokens <N> \
                        --ref logs/stop_rule_reference.json --state logs/stop_rule_<run>.json

Taps: the 19 taps that need an online transform (SPEC_HAD). Statistics on FineWeb-Edu validation
tokens (mamba3_training/data/valid.bin), BF16 model without quantizer or transform:
    M = raw kurtosis mu4 / sigma^4, H = had_bit_save (as distribution.py), each averaged over layers.
Rule 1, per tap: r(N) = M(N) / M(N/2). Checked only if r(N) < r(N/2), then r(N)^log2(100/N) <= 1.10;
        skipped (counted as fulfilled) if r(N) >= r(N/2).
Rule 2, per tap with H(100B) > 0: H(N) >= 0.9 H(100B).
Rule 3, only if rules 1 and 2 hold: ppl_improve(N) > 0.9 ppl_improve(100B) on FineWeb-Edu,
        ppl_improve = ppl_fused / ppl_fused+online - 1 (variants "fused" and "had" of had_quant).
Stop training at N when all three hold. Results per N go to --state, so r(N/2) can use earlier
checkpoints; N = 0.5B and 1B cannot be decided (r(N/2) needs the N/4 checkpoint).
"""
import argparse
import json
import math
import os

import torch

from fineweb_gap import SEQ, seq_nll, sequences
from had_quant import MODEL, SPEC_HAD, SPEC_NOH, Online, build_model, make_hads

R_MAX, H_FRAC, PPL_FRAC = 1.10, 0.9, 0.9     # thresholds of the slide


class TapStats(Online):
    """Identity hook (no transform, no quantizer) that adds one layer's taps to `acc`:
    count, sum x, sum x^2, sum x^3, sum x^4 (float64) and max |x| per (layer, tap)."""

    def __init__(self, hads, layer, acc):
        super().__init__(SPEC_NOH, hads, quant=False)
        self.layer, self.acc = layer, acc

    def __call__(self, name, t):
        if name in SPEC_HAD:
            x = t.detach().float()
            x2 = x * x
            s = torch.stack([x.sum(), x2.sum(), (x2 * x).sum(), (x2 * x2).sum()]).double()
            a = self.acc.setdefault((self.layer, name), {"n": 0, "s": torch.zeros_like(s), "absmax": 0.0})
            a["n"] += x.numel()
            a["s"] += s
            a["absmax"] = max(a["absmax"], float(x.abs().max()))
        return t


def tap_stats(model_path, seqs, batch):
    """Per tap: raw kurtosis and had_bit_save of every layer, and their means over the layers."""
    model = build_model("noh", quant=False, model=model_path)    # BF16, identity hooks
    hads, acc = make_hads("cuda"), {}
    bb = model.backbone
    for i, layer in enumerate(bb.layers):
        layer.mixer.online = layer.mlp.online = TapStats(hads, i, acc)
    bb.norm_f.online = TapStats(hads, None, acc)                 # resid_final, norm_f_out
    for s in range(0, len(seqs), batch):
        model(torch.stack(seqs[s:s + batch])[:, :SEQ].cuda())
    del model
    torch.cuda.empty_cache()
    per_tap = {}
    for (layer, name), a in sorted(acc.items(), key=lambda kv: (kv[0][1], kv[0][0] or 0)):
        n = a["n"]
        m, e2, e3, e4 = (float(v) / n for v in a["s"])
        var = e2 - m * m
        mu4 = e4 - 4 * m * e3 + 6 * m * m * e2 - 3 * m ** 4
        h = math.log2(a["absmax"] / math.sqrt(e2) / math.sqrt(2 * math.log(n)))
        per_tap.setdefault(name, {"kurt_layers": [], "hbs_layers": []})
        per_tap[name]["kurt_layers"].append(mu4 / var ** 2)
        per_tap[name]["hbs_layers"].append(h)
    for v in per_tap.values():
        v["kurt"] = sum(v["kurt_layers"]) / len(v["kurt_layers"])
        v["had_bit_save"] = sum(v["hbs_layers"]) / len(v["hbs_layers"])
    return per_tap


def ppl_improve(model_path, seqs, batch):
    nll = {}
    for v in ("fused", "had"):
        model = build_model(v, model=model_path)
        nll[v] = seq_nll(model, seqs, batch)
        del model
        torch.cuda.empty_cache()
    d = nll["fused"] - nll["had"]
    return {"ppl_fused": math.exp(float(nll["fused"].mean())), "ppl_had": math.exp(float(nll["had"].mean())),
            "ppl_improve": math.exp(float(d.mean())) - 1, "se_paired": float(d.std() / math.sqrt(len(seqs)))}


def key(tokens_b):
    return f"{tokens_b:g}"


def rule_1(state, n_b, kurt_now):
    """Per tap: (r(N), r(N/2), checked, r(N)^d, fulfilled). None when N/2 or N/4 is missing."""
    prev, prev2 = state.get(key(n_b / 2)), state.get(key(n_b / 4))
    if prev is None or prev2 is None:
        return None
    d = math.log2(100 / n_b)
    out = {}
    for tap, k in kurt_now.items():
        r = k / prev["taps"][tap]["kurt"]
        r_half = prev["taps"][tap]["kurt"] / prev2["taps"][tap]["kurt"]
        checked = r < r_half
        out[tap] = {"r": r, "r_half": r_half, "checked": checked, "r_pow_d": r ** d,
                    "fulfilled": (r ** d <= R_MAX) if checked else True}
    return out


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", action="store_true", help="evaluate the open weights as the 100B point")
    p.add_argument("--model", default=MODEL, help="HF name or exported folder of the checkpoint")
    p.add_argument("--tokens", type=float, help="tokens seen by the checkpoint, in B (0.5, 1, 2, ...)")
    p.add_argument("--ref", default=os.path.join(os.path.dirname(__file__), "logs", "stop_rule_reference.json"))
    p.add_argument("--state", help="JSON with the results of this run's earlier checkpoints")
    p.add_argument("--n_seq", type=int, default=2047, help="sequences for rule 3 (perplexity)")
    p.add_argument("--n_seq_stats", type=int, default=512, help="sequences for rules 1 and 2 (statistics)")
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    if not args.reference and (args.tokens is None or args.state is None):
        p.error("a checkpoint needs --tokens and --state (or use --reference)")
    torch.manual_seed(0)
    seqs = sequences(args.n_seq)
    settings = {"n_seq": len(seqs), "n_seq_stats": min(args.n_seq_stats, len(seqs))}

    if args.reference:
        res = {"model": args.model, **settings,
               "taps": tap_stats(args.model, seqs[:args.n_seq_stats], args.batch),
               "gap": ppl_improve(args.model, seqs, args.batch)}
        json.dump(res, open(args.ref, "w"), indent=2)
        print(json.dumps({"gap": res["gap"], **{t: [round(v["kurt"], 3), round(v["had_bit_save"], 3)]
                                                for t, v in res["taps"].items()}}, indent=2))
        return

    ref = json.load(open(args.ref))
    assert {k: ref[k] for k in settings} == settings, f"reference was made with {ref}, not {settings}"
    state = json.load(open(args.state)) if os.path.exists(args.state) else {}
    taps = tap_stats(args.model, seqs[:args.n_seq_stats], args.batch)
    entry = {"model": args.model, "taps": taps}

    r1 = rule_1(state, args.tokens, {t: v["kurt"] for t, v in taps.items()})
    entry["rule_1"] = r1
    ok1 = r1 is not None and all(v["fulfilled"] for v in r1.values())
    r2 = {t: {"H": taps[t]["had_bit_save"], "H_100B": v["had_bit_save"],
              "fulfilled": taps[t]["had_bit_save"] >= H_FRAC * v["had_bit_save"]}
          for t, v in ref["taps"].items() if v["had_bit_save"] > 0}
    entry["rule_2"] = r2
    ok2 = all(v["fulfilled"] for v in r2.values())
    entry["rule_3"] = None
    if ok1 and ok2:                       # rule 3 is only evaluated when rules 1 and 2 hold
        gap = ppl_improve(args.model, seqs, args.batch)
        gap["threshold"] = PPL_FRAC * ref["gap"]["ppl_improve"]
        gap["fulfilled"] = gap["ppl_improve"] > gap["threshold"]
        entry["rule_3"] = gap
    entry["stop"] = bool(ok1 and ok2 and entry["rule_3"]["fulfilled"]) if entry["rule_3"] else False
    state[key(args.tokens)] = entry
    json.dump(state, open(args.state, "w"), indent=2)

    print(f"N = {args.tokens:g}B")
    print("rule 1:", "undecidable (needs the N/2 and N/4 checkpoints)" if r1 is None else
          f"{'fulfilled' if ok1 else 'NOT fulfilled'}; failing taps: "
          f"{[t for t, v in r1.items() if not v['fulfilled']]}")
    print(f"rule 2: {'fulfilled' if ok2 else 'NOT fulfilled'}; failing taps: "
          f"{[t for t, v in r2.items() if not v['fulfilled']]}")
    print("rule 3:", "not evaluated" if entry["rule_3"] is None else
          f"ppl_improve {entry['rule_3']['ppl_improve']:.4f} vs threshold {entry['rule_3']['threshold']:.4f}")
    print("STOP TRAINING" if entry["stop"] else "continue training")


if __name__ == "__main__":
    main()
