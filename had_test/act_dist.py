"""Activation distribution of Mamba-3 MIMO 187M + SwiGLU with GPTQ weights, to choose static
quantization scales (ASIC) and to decide which online Hadamard transforms are worth applying.
Run through run_act_dist.sh:

    PYTHONPATH=<RTX6000_had_test>:<had_test> python act_dist.py --variant had [--off ssm]
    PYTHONPATH=<RTX6000_mamba3 (nano)>:<had_test> python act_dist.py --impl nano --weights bf16

Model (--impl torch, the PyTorch MIMO of this branch): had_quant.build_model(variant, quant=False,
off=...) in fp32, so the transforms are fused/online as in had_quant and every activation
quantizer is off. Variants: noh (no transform), fused (only the residual rotation Q), had (all
16 groups of had_quant.GROUPS); --off removes groups, both halves.
Weights (--weights gptq): the kept configuration of "Criterion: both, GPTQ, rule step"
(logs/wq_sweep_gptq_step_both.json = Table 4 of note_tex/mamba3_weight_quant_sweep, Section 4.1),
re-applied on the fp32 weights after the rotations are folded: GPTQ for the slices of in_proj,
out_proj, fc1 and fc2, with Hessians of this model's own layer inputs (rotated where a group is
on) on the sweep's calibration text (FineWeb-Edu sample/10BT shard 000, 128 x 2048 tokens); RTN for
the element-wise rows. With Q on, the pre-norm gammas are folded into in_proj / fc1 and quantized
with them, so the two pre-norm rows have nothing left. The embedding / lm_head and norm_f are
outside the combo and stay BF16, as in the sweep. --weights bf16: no weight quantization.

Data: FineWeb-Edu sample/10BT shard 012 (GPTQ calibrates on 000; the held-out perplexities and
mamba3_training/data/valid.bin come from 013), BOS + document, packed into 2048-token windows,
so there is no padding.

Taps (tap.py keys L{i:02d}/<tap>; resid_final and norm_f_out have no layer):
  1. the input of every quantizer of had_quant.Online (after its pre-transform): x, z, B_raw, C_raw,
     ADT, C_normed, B_rope, C_rope, x_post_mimo, ssm_mimo_ver_out, z_post_silu,
     y_mimo_ver_ew_mult, y_pre_outproj, mlp_up, mlp_gate, mlp_silu, mlp_act, resid_final, norm_f_out
  2. the other taps of mamba3_distribution: u, dd_dt, dd_A, trap_raw, angles_raw, A, DT, B_normed,
     out (mamba3.py) and resid_in, resid_mid, mlp_in, mlp_out (block hooks below)
  3. angles_cumsum = (angle_state + cumsum(inc)) mod 2 pi
  4. ssm_state (h), ssm_u_gamma (sum_r gamma X B^T, the state update's input term) and
     ssm_u (= ssm_u_gamma / gamma): every --state_every-th token, all positions pooled; gamma, beta, angles_inc,
     z_post_mimo, dt_biased, B_biased, C_biased, alpha
Output, in logs/act_dist/: <tag>.pt (tap.py schema, read by mamba3_distribution/distribution.py),
<tag>.csv (per layer), <tag>_pooled.csv (act_metrics.py), <tag>_checks.json.
Checks (torch): logits with the taps on == without (bitwise; exit 1 if not); histogram SQNR at
the chosen clip vs exact fake quantization on one window's tensors (0.1 dB; misses reported, not
fatal); metrics after half the data vs all of it. The nano comparison: act_metrics.py --compare
on a nano and a torch noh bf16 run.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time

import torch

import act_metrics
from check import LOGS, TOKENIZER
from wq_sweep import fineweb_tokens

MODEL = "state-spaces/mamba3-mimo-187m"
SEQ = 2048
FINEWEB_ROOT = "/work/m314510193/hf_fineweb_edu"
SHARD = "012"
KEPT = os.path.join(LOGS, "wq_sweep_gptq_step_both.json")
OUTDIR = os.path.join(LOGS, "act_dist")
MAMBA3_DIST = "/home/m314510193/GithubMamba3Train/mamba3_distribution"
PRE_NORM_ROWS = ("Pre-norm Mamba", "Pre-norm SwiGLU")
# taps whose histogram SQNR is checked against exact fake quantization (one per kind of shape/range)
CHECK_TAPS = ("u", "x", "dt_biased", "ADT", "alpha", "angles_cumsum", "B_rope", "ssm_mimo_ver_out",
              "y_pre_outproj", "mlp_silu", "mlp_act", "resid_mid")
SQNR_TOL_DB = 0.1


def parse_label(s):
    """Inverse of wq_sweep.label(): 'INT4 group asym' -> (4, 'group', True), 'BF16' -> None."""
    if s == "BF16":
        return None
    p = s.split()
    return int(p[0][3:]), p[1], p[-1] == "asym"


def gptq_weights(model, master, tok, q_on):
    """Write the kept GPTQ configuration into the BF16 model, quantizing the fp32 `master` weights."""
    import wq_sweep as wq
    t0 = time.time()
    H, src = wq.hessians(model, tok)       # this model's layer inputs: rotated where a group is on
    sweep = wq.Sweep(model, "gptq", H)
    sweep.orig = master                     # the fp32 (fused) weights, not their BF16 copies
    res = json.load(open(KEPT))
    assert (res["method"], res["rule"], res["criterion"]) == ("gptq", "step", "both"), KEPT
    kept = {k["row"]: k["kept"] for k in res["kept"]}
    info = {"config": KEPT, "calibration": src, "self_check_proxy_loss_x_L0_int4": wq.self_check(sweep),
            "rows": {}}
    for row in wq.ROWS:
        if q_on and row[0] in PRE_NORM_ROWS:
            info["rows"][row[0]] = "gamma folded into in_proj/fc1 (Q on), quantized with them"
            continue
        sweep.set_row(row, parse_label(kept[row[0]]))
        info["rows"][row[0]] = kept[row[0]]
    info["seconds"] = time.time() - t0
    return info


def build_torch(args, tok):
    import had_quant as hq
    groups = hq.variant_groups(args.variant, args.off)
    model = hq.build_model(args.variant, dtype=torch.float32, quant=False, off=args.off)
    master = ({n: p.detach().clone() for n, p in model.named_parameters()}
              if args.weights == "gptq" else None)
    hq._to_dtype(model, torch.bfloat16)
    info = {"groups_on": sorted(groups), "groups_off": sorted(args.off)}
    if master is not None:
        info["gptq"] = gptq_weights(model, master, tok, "Q" in groups)
    del master
    return model, info


def register_block_taps(model, tap):
    """resid_in, resid_mid, mlp_in, mlp_out, as in mamba3_distribution/block_taps.py. The other
    block-level taps there (mlp_*, resid_final, norm_f_out) are quantizer inputs, tapped by Online."""
    def pre(name, i):
        def hook(module, args):
            tap.tap(name, args[0], i)
        return hook

    def post(name, i):
        def hook(module, args, out):
            tap.tap(name, out, i)
        return hook

    for i, blk in enumerate(model.backbone.layers):
        blk.norm.register_forward_pre_hook(pre("resid_in", i))
        blk.norm2.register_forward_pre_hook(pre("resid_mid", i))
        blk.norm2.register_forward_hook(post("mlp_in", i))
        blk.mlp.fc2.register_forward_hook(post("mlp_out", i))


def check_observe_only(model, x, tap, strides):
    ref = model(x).logits
    with tap.accumulate(strides=strides):
        on = model(x).logits
    again = model(x).logits
    return {"deterministic": torch.equal(ref, again), "identical_with_taps": torch.equal(ref, on),
            "max_abs_diff": float((ref.float() - on.float()).abs().max())}


def convergence(half, full):
    """Largest and median change of a few metrics from half the data to all of it."""
    H = {(r["layer"], r["tap"]): r for r in half}
    out = {}
    for col, kind in (("best_clip_sqnr_int4", "dB"), ("best_clip_sqnr_int8", "dB"),
                      ("best_clip_int8", "rel"), ("p9999_abs", "rel"), ("p99999_abs", "rel"),
                      ("absmax", "rel")):
        d = []
        for r in full:
            a, b = H[(r["layer"], r["tap"])][col], r[col]
            if math.isfinite(a) and math.isfinite(b) and b != 0:
                d.append((abs(a - b) if kind == "dB" else abs(a - b) / abs(b), f"L{r['layer']}/{r['tap']}"))
        worst = max(d)
        out[col] = {"unit": kind, "max": worst[0], "at": worst[1],
                    "median": statistics.median(v for v, _ in d)}
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", choices=["torch", "nano"], default="torch",
                    help="torch: PyTorch MIMO of this branch (PYTHONPATH RTX6000_had_test); "
                         "nano: nano's kernels, BF16 weights, for the comparison check")
    ap.add_argument("--variant", choices=["noh", "fused", "had"], default="had")
    ap.add_argument("--off", default="", help="comma-separated had_quant.GROUPS to turn off")
    ap.add_argument("--weights", choices=["gptq", "bf16"], default="gptq")
    ap.add_argument("--n_seq", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--state_every", type=int, default=8, help="tap ssm_state, ssm_u_gamma and ssm_u every k-th token")
    ap.add_argument("--shard", default=SHARD)
    args = ap.parse_args()
    args.off = [g for g in args.off.split(",") if g]
    from mamba_ssm.utils import tap
    from transformers import AutoTokenizer
    tap.expect_impl("nano" if args.impl == "nano" else "rtx6000-adapt")
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    if args.impl == "nano":
        from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
        sys.path.insert(0, MAMBA3_DIST)
        import block_taps
        model = MambaLMHeadModel.from_pretrained(MODEL, device="cuda", dtype=torch.bfloat16).eval()
        block_taps.register(model)
        tag, info, acc_kw = f"nano_{args.weights}", {}, {}
        assert args.weights == "bf16", "the nano run is the BF16 reference"
    else:
        model, info = build_torch(args, tok)
        register_block_taps(model, tap)
        off = f"-off_{'+'.join(args.off)}" if args.off else ""
        tag, acc_kw = f"torch_{args.variant}{off}_{args.weights}", {"strides": {k: args.state_every for k in ("ssm_state", "ssm_u_gamma", "ssm_u")}}
    os.makedirs(OUTDIR, exist_ok=True)
    base = os.path.join(OUTDIR, f"act_dist_{tag}")
    ids, src = fineweb_tokens(tok, args.shard, args.n_seq * SEQ, root=FINEWEB_ROOT)
    assert len(ids) == args.n_seq * SEQ, f"shard {args.shard} has only {len(ids)} tokens"
    data = torch.tensor(ids).view(args.n_seq, SEQ)
    print(f"{tag}: {args.n_seq} x {SEQ} tokens of {src}, batch {args.batch}, "
          f"{torch.cuda.get_device_name()}", flush=True)
    checks = {"args": vars(args), "data": src, "model": info, "job": os.environ.get("SLURM_JOB_ID")}

    fail = False
    if args.impl == "torch":
        x = data[:2, :512].cuda()
        checks["observe_only"] = c = check_observe_only(model, x, tap, acc_kw["strides"])
        print("observe only:", c, flush=True)
        fail |= c["deterministic"] and not c["identical_with_taps"]
        with tap.capture(names=CHECK_TAPS) as cap:
            model.backbone(data[:1, :1024].cuda())
        cap = {k: v for k, v in cap.items() if k.split("/")[0] in ("L00", "L06", "L11") or "/" not in k}
        res, worst = act_metrics.check_sqnr(cap)
        over = sorted(((h - e, k, b) for k, b, h, e in res if abs(h - e) > SQNR_TOL_DB),
                      key=lambda x: -abs(x[0]))
        checks["sqnr_check"] = {"worst_abs_diff_db": worst, "tolerance_db": SQNR_TOL_DB,
                                "n_over_tolerance": len(over),
                                "rows": [{"key": k, "bits": b, "hist_db": h, "exact_db": e}
                                         for k, b, h, e in res]}
        # reported, not fatal: the known misses are a histogram's limits (a peak inside one bin,
        # INT16 on BF16-valued tensors), see act_metrics.py
        print(f"histogram vs exact SQNR at the chosen clip: {len(over)} of {len(res)} (tap, bits) over "
              f"{SQNR_TOL_DB} dB: " + ", ".join(f"{k} int{b} {d:+.2f}" for d, k, b in over), flush=True)
        del cap

    t0, half, n = time.time(), None, args.n_seq
    with tap.accumulate(**acc_kw) as acc:
        for s in range(0, n, args.batch):
            model.backbone(data[s:s + args.batch].cuda())
            done = min(s + args.batch, n)
            if half is None and done >= n // 2:
                half = acc.finalize()
            if (s // args.batch) % 16 == 0 or done == n:
                el = time.time() - t0
                print(f"  {done}/{n} sequences, {done * SEQ / el:,.0f} tok/s, {el / 60:.1f} min", flush=True)
        meta = {"tag": tag, **checks}             # distribution.py prints this: SQNR rows stay in _checks.json
        if "sqnr_check" in meta:
            meta["sqnr_check"] = {k: v for k, v in meta["sqnr_check"].items() if k != "rows"}
        tap.save(acc, base + ".pt", meta=meta)
    checks["collect_seconds"] = time.time() - t0
    print(f"wrote {base}.pt ({len(acc.stats)} keys)", flush=True)

    stats = torch.load(base + ".pt", weights_only=False)["stats"]
    rows, pooled = act_metrics.table(stats)
    act_metrics.write_csv(rows, base + ".csv")
    act_metrics.write_csv(pooled, base + "_pooled.csv")
    checks["convergence_half_vs_all"] = conv = convergence(act_metrics.table(half, warn=False)[0], rows)
    for col, v in conv.items():
        print(f"  half -> all  {col:<22} max {v['max']:.4g} {v['unit']} at {v['at']:<24} median {v['median']:.3g}")
    with open(base + "_checks.json", "w") as f:
        json.dump(checks, f, indent=2, default=str)
    print(f"wrote {base}.csv, {base}_pooled.csv, {base}_checks.json", flush=True)
    if fail:
        print("FAIL: the taps changed the model output (observe_only above)", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
