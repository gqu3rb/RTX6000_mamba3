"""Cumulative weight-quantization sweep over the rows of the "Weights Quantization Specification"
slide (slide 13 of the 2026-11-25 presentation), measured with LAMBADA (lm-eval lambada_openai).

Rows are tried top to bottom. A row's options are tried in the slide's order (INT8, then INT4);
the lowest bit width that passes is kept, and a row whose first option fails stays FP16
(BF16 here). Weights only: activations stay BF16, and each quantized weight is written back
into the BF16 model as s * q (fake quantization).

    --method rtn   round to nearest
    --method gptq  GPTQ for the rows that are slices of a dense layer (in_proj, out_proj, fc1, fc2),
                   with Hessians from FineWeb-Edu text through the BF16 model (not sequential);
                   the element-wise rows (norms, biases, D, MIMO weights) have no Hessian and use RTN.
    --rule base    pass: ppl <= 1.10 * ppl(BF16)
    --rule step    pass: ppl <= 1.10 * ppl(configuration kept before this row)
    --criterion lambada  only the LAMBADA perplexity decides (as asked)
    --criterion both     the perplexity of held-out FineWeb-Edu text must pass the same test too;
                         it is recorded in every run, because some rows lower the LAMBADA
                         perplexity while raising the FineWeb-Edu one (wq_diag.py)

Results: logs/wq_sweep_<method>_<rule>_<criterion>.json, rewritten after every evaluation.
"""
import argparse
import glob
import json
import math
import os
import time

import torch

from check import LOGS, TOKENIZER, lambada, lambada_docs

MODEL = "state-spaces/mamba3-mimo-187m"
N_LAYER, GROUP, THRESH = 12, 128, 1.10

# in_proj output rows, in the order of Mamba3.forward: [z, x, B, C, dd_dt, dd_A, trap, angles]
_sizes = [("z", 1536), ("x", 1536), ("B", 512), ("C", 512),
          ("dd_dt", 24), ("dd_A", 24), ("trap", 24), ("angles", 32)]
IN_ROWS, _o = {}, 0
for _n, _s in _sizes:
    IN_ROWS[_n] = slice(_o, _o + _s)
    _o += _s
assert _o == 4200

# fc1 output rows: GatedMLP does `y, gate = fc1(x).chunk(2)`, so the first half is "up"
FC1_ROWS = {"up": slice(0, 1280), "gate": slice(1280, 2560)}

# A target is (parameter name inside a layer, row slice or None). Option = (bits, granularity, asym).
G4, G8 = (4, "group", False), (8, "group", False)
ROWS = [
    ("Pre-norm Mamba",       [("norm.weight", None)],                    [(4, "group", True)]),
    ("A input project",      [("mixer.in_proj.weight", IN_ROWS["dd_A"])], [G4]),
    ("X input project",      [("mixer.in_proj.weight", IN_ROWS["x"])],    [G4]),
    ("B/C input project",    [("mixer.in_proj.weight", IN_ROWS["B"]),
                              ("mixer.in_proj.weight", IN_ROWS["C"])],    [G4]),
    ("Dt input project",     [("mixer.in_proj.weight", IN_ROWS["dd_dt"])], [G8, G4]),
    ("lambda/theta input project", [("mixer.in_proj.weight", IN_ROWS["trap"]),
                              ("mixer.in_proj.weight", IN_ROWS["angles"])], [G8, G4]),
    ("z input project",      [("mixer.in_proj.weight", IN_ROWS["z"])],    [G4]),
    ("X/Z MIMO project",     [("mixer.mimo_x", None), ("mixer.mimo_z", None)],
                                                    [(8, "head", False), (4, "head", False)]),
    ("B/C normalization",    [("mixer.B_norm.weight", None), ("mixer.C_norm.weight", None)],
                                                    [(8, "tensor", False), (4, "tensor", False)]),
    ("B/C bias",             [("mixer.B_bias", None), ("mixer.C_bias", None)],
                                                    [(8, "tensor", False), (4, "tensor", False)]),
    ("Dt bias",              [("mixer.dt_bias", None)],
                                                    [(8, "tensor", False), (4, "tensor", False)]),
    ("D",                    [("mixer.D", None)],   [(8, "tensor", True), (4, "tensor", True)]),
    ("Output MIMO project",  [("mixer.mimo_o", None)],
                                                    [(8, "head", False), (4, "head", False)]),
    ("Output project",       [("mixer.out_proj.weight", None)],          [G4]),
    ("Gate project",         [("mlp.fc1.weight", FC1_ROWS["gate"])],     [G8, G4]),
    ("Up project",           [("mlp.fc1.weight", FC1_ROWS["up"])],       [G8, G4]),
    ("Down project",         [("mlp.fc2.weight", None)],                 [G8, G4]),
    ("Pre-norm SwiGLU",      [("norm2.weight", None)],  [(8, "tensor", True), (4, "tensor", True)]),
]
DENSE = ("mixer.in_proj.weight", "mixer.out_proj.weight", "mlp.fc1.weight", "mlp.fc2.weight")


def fake_quant(w, bits, gran, asym):
    """RTN. One scale (and zero point if asym) per group of 128 consecutive values along the
    last axis (group), per head (axis 0, head), or for the whole tensor (tensor)."""
    shape = {"group": (-1, GROUP), "head": (w.shape[0], -1), "tensor": (1, -1)}[gran]
    v = w.float().reshape(shape)
    if asym:
        lo, hi = v.amin(-1, keepdim=True), v.amax(-1, keepdim=True)
        s = ((hi - lo) / (2 ** bits - 1)).clamp_min(1e-12)
        z = torch.round(-lo / s)
        out = (torch.clamp(torch.round(v / s) + z, 0, 2 ** bits - 1) - z) * s
    else:
        m = 2 ** (bits - 1) - 1                  # symmetric: -m..m, as in had_quant.quant_int8
        s = (v.abs().amax(-1, keepdim=True) / m).clamp_min(1e-12)
        out = torch.clamp(torch.round(v / s), -m, m) * s
    return out.reshape(w.shape)


def gptq(w, H, bits, percdamp=0.01):
    """GPTQ (Frantar et al., 2023) with symmetric groups of 128 along the input axis, columns in
    their natural order (no act-order); a group's scale is set from the already updated weights
    when its first column is reached. w: (rows, K), H: (K, K) = mean of x x^T."""
    W = w.float().clone()
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += percdamp * torch.mean(torch.diag(H)) * torch.eye(H.shape[0], device=H.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    m = 2 ** (bits - 1) - 1
    Q = torch.zeros_like(W)
    K = W.shape[1]
    for i1 in range(0, K, GROUP):               # one block = one group
        i2 = i1 + GROUP
        W1, Hinv1 = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)
        s = (W1.abs().amax(1) / m).clamp_min(1e-12)
        for i in range(GROUP):
            q = torch.clamp(torch.round(W1[:, i] / s), -m, m) * s
            Q[:, i1 + i] = q
            err = (W1[:, i] - q) / Hinv1[i, i]
            W1[:, i:] -= err[:, None] * Hinv1[i, i:][None, :]
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q


def fineweb_tokens(tok, shard, n_tok, root=None):
    """BOS + document, documents concatenated, from one FineWeb-Edu shard of the HF cache
    (or of another HF-style download folder `root`, e.g. /work/m314510193/hf_fineweb_edu)."""
    import pyarrow.parquet as pq
    root = root or os.path.join(os.environ["HF_HOME"], "hub")
    f = sorted(glob.glob(os.path.join(root, "datasets--HuggingFaceFW--fineweb-edu",
                                      f"snapshots/*/sample/10BT/{shard}_00000.parquet")))[0]
    ids = []
    for b in pq.ParquetFile(f).iter_batches(batch_size=256, columns=["text"]):
        for t in b.column(0).to_pylist():
            ids += tok(t).input_ids
        if len(ids) >= n_tok:
            break
    return ids[:n_tok], f


@torch.no_grad()
def fineweb_ppl(model, data, batch=8):
    """Token-level perplexity on held-out text (data: (n_seq, seqlen) token ids)."""
    nll, n = 0.0, 0
    for s in range(0, data.shape[0], batch):
        x = data[s:s + batch]
        logp = torch.log_softmax(model(x).logits.float(), -1)
        nll -= float(logp[:, :-1].gather(-1, x[:, 1:, None]).sum())
        n += x[:, 1:].numel()
    return math.exp(nll / n)


def proxy_loss(w, wq, H):                       # tr((W - Q) H (W - Q)^T): the loss GPTQ minimizes
    d = (w.float() - wq)
    return float(((d @ H) * d).sum())


@torch.no_grad()
def hessians(model, tok, n_seq=128, seqlen=2048, batch=8):
    """mean x x^T of the inputs of every in_proj / out_proj / fc1 / fc2, on FineWeb-Edu text
    (shard 000; the held-out perplexity uses shard 013)."""
    ids, f = fineweb_tokens(tok, "000", n_seq * seqlen)
    data = torch.tensor(ids, device="cuda").view(n_seq, seqlen)
    H, cnt, hooks = {}, {}, []
    for l, layer in enumerate(model.backbone.layers):
        for name in DENSE:
            mod = layer.get_submodule(name.rsplit(".", 1)[0])
            key = (l, name)

            def hook(m, inp, out, key=key):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                H[key] = H.get(key, 0) + x.T @ x
                cnt[key] = cnt.get(key, 0) + x.shape[0]
            hooks.append(mod.register_forward_hook(hook))
    for b in range(0, n_seq, batch):
        model(data[b:b + batch])
    for h in hooks:
        h.remove()
    return {k: H[k] / cnt[k] for k in H}, f


class Sweep:
    def __init__(self, model, method, H):
        self.model, self.method, self.H = model, method, H
        self.orig = {n: p.detach().float().clone() for n, p in model.named_parameters()}
        self.cache = {}

    def quantized(self, l, name, rows, opt):
        """Quantized FP32 values of one target of layer l (cached)."""
        key = (l, name, None if rows is None else (rows.start, rows.stop), opt)
        if key not in self.cache:
            w = self.orig[f"backbone.layers.{l}.{name}"]
            w = w if rows is None else w[rows]
            if self.method == "gptq" and name in DENSE:
                self.cache[key] = gptq(w, self.H[(l, name)], opt[0])
            else:
                self.cache[key] = fake_quant(w, *opt)
        return self.cache[key]

    def set_row(self, row, opt):
        """Write option `opt` (None = original BF16) of one slide row into every layer."""
        _, targets, _ = row
        for l in range(N_LAYER):
            for name, rows in targets:
                p = self.model.get_parameter(f"backbone.layers.{l}.{name}")
                src = self.orig[f"backbone.layers.{l}.{name}"]
                val = (src if rows is None else src[rows]) if opt is None else self.quantized(l, name, rows, opt)
                (p.data if rows is None else p.data[rows]).copy_(val.to(p.dtype))


def self_check(sweep):
    """GPTQ must beat RTN on the loss it minimizes and use at most 15 levels per group."""
    l, name, rows = 0, "mixer.in_proj.weight", IN_ROWS["x"]
    w, H = sweep.orig[f"backbone.layers.{l}.{name}"][rows], sweep.H[(l, name)]
    rtn, gq = fake_quant(w, *G4), gptq(w, H, 4)
    assert proxy_loss(w, gq, H) < proxy_loss(w, rtn, H), "GPTQ is not better than RTN"
    g = gq.reshape(-1, GROUP)
    assert max(len(torch.unique(r)) for r in g[:64]) <= 15, "GPTQ group has more than 15 levels"
    return {"rtn": proxy_loss(w, rtn, H), "gptq": proxy_loss(w, gq, H)}


def label(opt):
    return "BF16" if opt is None else f"INT{opt[0]} {opt[1]}{' asym' if opt[2] else ''}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["rtn", "gptq"], required=True)
    ap.add_argument("--rule", choices=["base", "step"], required=True)
    ap.add_argument("--criterion", choices=["lambada", "both"], default="lambada",
                    help="both: the held-out FineWeb-Edu perplexity must pass the same 10 %% test")
    ap.add_argument("--n_docs", type=int, default=5153)
    args = ap.parse_args()
    from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
    from transformers import AutoTokenizer
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    docs = lambada_docs(tok, args.n_docs)
    model = MambaLMHeadModel.from_pretrained(MODEL, device="cuda", dtype=torch.bfloat16).eval()
    out = os.path.join(LOGS, f"wq_sweep_{args.method}_{args.rule}_{args.criterion}.json")
    res = {"method": args.method, "rule": args.rule, "criterion": args.criterion,
           "n_docs": len(docs), "threshold": THRESH,
           "gpu": torch.cuda.get_device_name(), "job": os.environ.get("SLURM_JOB_ID"), "evals": []}

    H = None
    if args.method == "gptq":
        t0 = time.time()
        H, src = hessians(model, tok)
        res["calibration"] = {"file": src, "n_seq": 128, "seqlen": 2048, "seconds": time.time() - t0}
    sweep = Sweep(model, args.method, H)
    if H is not None:
        res["self_check_proxy_loss_x_L0_int4"] = self_check(sweep)

    ids, src = fineweb_tokens(tok, "013", 64 * 2048)   # held out: recorded, not used for decisions
    held_out = torch.tensor(ids, device="cuda").view(64, 2048)
    res["held_out"] = {"file": src, "n_seq": 64, "seqlen": 2048}

    def evaluate(row_name, opt):
        t0 = time.time()
        lam = lambada(model, docs)
        fw = fineweb_ppl(model, held_out)
        e = {"row": row_name, "option": label(opt), "ppl": lam["ppl"], "acc": lam["acc"],
             "fineweb_ppl": fw, "seconds": time.time() - t0}
        res["evals"].append(e)
        with open(out, "w") as f:
            json.dump(res, f, indent=2)
        print(f"{row_name:<28}{label(opt):<22}ppl {lam['ppl']:8.3f}  acc {100 * lam['acc']:6.2f} %"
              f"  fineweb ppl {fw:7.3f}", flush=True)
        return lam["ppl"], fw

    base = evaluate("(none)", None)              # (LAMBADA ppl, held-out FineWeb-Edu ppl)
    res["ppl_bf16"], res["fineweb_ppl_bf16"] = base
    prev, kept = base, []
    for row in ROWS:
        ref = base if args.rule == "base" else prev
        choice, choice_ppl = None, prev
        for opt in row[2]:                       # INT8 first, then INT4; stop at the first failure
            sweep.set_row(row, opt)
            ppl = evaluate(row[0], opt)
            ok = ppl[0] <= THRESH * ref[0] and (args.criterion == "lambada" or ppl[1] <= THRESH * ref[1])
            if not ok:
                break
            choice, choice_ppl = opt, ppl
        sweep.set_row(row, choice)
        kept.append({"row": row[0], "kept": label(choice),
                     "ppl_after": choice_ppl[0], "fineweb_ppl_after": choice_ppl[1]})
        prev = choice_ppl
        res["kept"] = kept
    res["ppl_final"], res["fineweb_ppl_final"] = prev
    # the kept configuration once more: must equal ppl_final if set_row restored rejected rows
    res["ppl_final_recheck"] = lambada(model, docs)["ppl"]
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(kept, indent=2))


if __name__ == "__main__":
    main()
