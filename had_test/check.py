"""Correctness checks for the had_test experiment. Run twice in one job (see run_check.sh):

    PYTHONPATH=<nano tree>            python check.py --impl nano         # fused prefill kernel
    PYTHONPATH=<tvm-ffi 0.1.10>:<nano> python check.py --impl nano_decode  # fused decode kernel
    PYTHONPATH=<this tree>            python check.py --impl torch        # PyTorch MIMO variants

nano writes logs/nano_ref.pt; nano_decode and torch read it. Results: logs/check_<impl>.json.
  1. Had self-check (torch): orthogonality, kernel vs dense matrix, inv(fwd(x)) = x, Kronecker form.
  2. Decode vs prefill on the same tokens (nano: decode from a zero state; torch: prefill + decode).
  3. PyTorch MIMO (BF16) vs nano (BF16) logits on the same tokens.
  4. Rotation equivalence (torch, fp32, quantizers off): "had" vs "noh" logits.
  5. LAMBADA (lm-eval lambada_openai style: last-word accuracy, perplexity) for every variant.
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
TOKENIZER = "meta-llama/Llama-3.1-8B"


def lambada_docs(tok, n_docs):
    """lm-eval lambada_openai: context = text without its last word, target = ' ' + last word.
    The continuation tokens are whole[len(context):] of tok(context + target), BOS included."""
    from datasets import load_dataset
    ds = load_dataset("EleutherAI/lambada_openai", "default", split="test")
    docs = []
    for row in ds.select(range(min(n_docs, len(ds)))):
        ctx, last = row["text"].rsplit(" ", 1)
        c = tok(ctx).input_ids
        w = tok(ctx + " " + last).input_ids
        docs.append((w, len(c)))
    return docs


@torch.no_grad()
def lambada(model, docs, max_batch=64, bucket=64):
    """Right-pads each doc to a multiple of `bucket` tokens and batches docs of the same padded
    length. Exact for a causal model (the pads come after every scored position), and it keeps
    the number of distinct shapes small: nano's TileLang prefill compiles once per shape.
    Returns accuracy, perplexity and the per-doc continuation log-likelihood."""
    by_len = {}
    for i, (w, nc) in enumerate(docs):
        by_len.setdefault(-(-len(w) // bucket) * bucket, []).append(i)
    ll, ok = [0.0] * len(docs), [False] * len(docs)
    for Lp, idx in sorted(by_len.items()):
        for s in range(0, len(idx), max_batch):
            ids = idx[s:s + max_batch]
            x = torch.zeros(len(ids), Lp, dtype=torch.long, device="cuda")
            for row, i in enumerate(ids):
                x[row, :len(docs[i][0])] = torch.tensor(docs[i][0], device="cuda")
            logp = F.log_softmax(model(x).logits.float(), dim=-1)
            for row, i in enumerate(ids):
                w, nc = docs[i]
                tgt = x[row, nc:len(w)]
                lp = logp[row, nc - 1:len(w) - 1]
                ll[i] = float(lp.gather(-1, tgt[:, None]).sum())
                ok[i] = bool((lp.argmax(-1) == tgt).all())
            del logp
    return {"acc": sum(ok) / len(ok), "ppl": math.exp(-sum(ll) / len(ll)), "ll": ll}


@torch.no_grad()
def prefill_vs_decode(model, ids, n_decode=8):
    """Logits of the last n_decode positions: one forward over all tokens vs a prefill of the
    first L - n_decode tokens followed by n_decode single-token steps through the cache."""
    from mamba_ssm.utils.generation import InferenceParams
    full = model(ids).logits.float()[:, -n_decode:]
    L = ids.shape[1]
    ip = InferenceParams(max_seqlen=L, max_batch_size=ids.shape[0])
    model(ids[:, :L - n_decode], inference_params=ip)
    ip.seqlen_offset = L - n_decode
    steps = []
    for t in range(L - n_decode, L):
        steps.append(model(ids[:, t:t + 1], inference_params=ip).logits.float()[:, -1])
        ip.seqlen_offset += 1
    # step t's logits predict token t + 1, the same as position t of the full forward
    return compare(full, torch.stack(steps, 1))


def compare(a, b):
    d = (a - b).abs()
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "ref_std": float(a.std()),
            "top1_agree": float((a.argmax(-1) == b.argmax(-1)).float().mean())}


def had_selfcheck():
    from had_quant import make_hads
    out = {}
    for d, h in make_hads("cuda").items():
        x = torch.randn(4, 3, d, device="cuda")
        M = h.M
        r = {"symmetric": h.symmetric, "dense": h.dense,
             "orth_err": float((M @ M.T - torch.eye(d, device="cuda")).abs().max()),
             "fwd_err": float((h.fwd(x) - x @ M.T).abs().max()),
             "inv_err": float((h.inv(x) - x @ M).abs().max()),
             "roundtrip_err": float((h.inv(h.fwd(x)) - x).abs().max())}
        if h.m > 1 and not h.dense:
            from had_quant import _base, _sylvester
            r["kron_err"] = float((torch.kron(_base(h.m, "cuda"), _sylvester(h.n, "cuda")) - M).abs().max())
        out[d] = r
        assert max(v for k, v in r.items() if k.endswith("err")) < 1e-4, (d, r)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impl", choices=["nano", "nano_decode", "torch"], required=True)
    p.add_argument("--n_docs", type=int, default=5153)
    args = p.parse_args()
    import mamba_ssm
    from transformers import AutoTokenizer
    from had_quant import build_model
    torch.manual_seed(0)
    res = {"impl": args.impl, "mamba_ssm": os.path.dirname(mamba_ssm.__file__),
           "gpu": torch.cuda.get_device_name()}
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    docs = lambada_docs(tok, args.n_docs)
    # a fixed (8, 64) token batch from the first documents with at least 64 tokens
    probe = torch.tensor([w[:64] for w, _ in docs if len(w) >= 64][:8], device="cuda")

    if args.impl == "nano_decode":
        # nano's decode kernel needs a newer apache-tvm-ffi than its TileLang prefill kernel
        # (see run_check.sh), so decode runs in its own process: every token goes through the
        # step kernel from a zero state, and the logits are compared with the saved prefill.
        from had_quant import patch_nano_step
        from mamba_ssm.utils.generation import InferenceParams
        patch_nano_step()
        model = build_model("bf16")
        ref = torch.load(os.path.join(LOGS, "nano_ref.pt"))
        assert torch.equal(ref["probe"], probe.cpu()), "token batch differs from the nano run"
        ip = InferenceParams(max_seqlen=probe.shape[1] + 1, max_batch_size=probe.shape[0])
        ip.seqlen_offset = 1                     # > 0 selects step(); the states start at zero
        with torch.no_grad():
            dec = torch.stack([model(probe[:, t:t + 1], inference_params=ip).logits.float()[:, -1]
                               for t in range(probe.shape[1])], 1)
        res["decode_vs_prefill"] = compare(ref["logits"].cuda(), dec)
    elif args.impl == "nano":
        model = build_model("bf16")
        logits = model(probe).logits.float()
        t0 = time.time()
        lam = lambada(model, docs)
        res["lambada"] = {"bf16": {k: lam[k] for k in ("acc", "ppl")}, "seconds": time.time() - t0}
        torch.save({"logits": logits.cpu(), "ll": lam["ll"], "probe": probe.cpu()},
                   os.path.join(LOGS, "nano_ref.pt"))
    else:
        res["had_selfcheck"] = had_selfcheck()
        ref = torch.load(os.path.join(LOGS, "nano_ref.pt"))
        assert torch.equal(ref["probe"], probe.cpu()), "token batch differs from the nano run"

        m32 = {v: build_model(v, dtype=torch.float32, quant=False) for v in ("noh", "had")}
        res["rotation_equivalence_fp32"] = compare(m32["noh"](probe).logits.float(),
                                                   m32["had"](probe).logits.float())
        res["prefill_vs_decode_fp32_had"] = prefill_vs_decode(m32["had"], probe)
        del m32

        res["lambada"] = {}
        for v in ("bf16", "noh", "had"):
            model = build_model(v)
            if v == "bf16":
                res["torch_vs_nano_logits"] = compare(ref["logits"].cuda(), model(probe).logits.float())
                res["prefill_vs_decode"] = prefill_vs_decode(model, probe)
            t0 = time.time()
            lam = lambada(model, docs)
            res["lambada"][v] = {"acc": lam["acc"], "ppl": lam["ppl"], "seconds": time.time() - t0}
            if v == "bf16":
                dll = torch.tensor(lam["ll"]) - torch.tensor(ref["ll"])
                res["torch_vs_nano_lambada_ll"] = {"max_abs": float(dll.abs().max()),
                                                   "mean_abs": float(dll.abs().mean())}
            del model
            torch.cuda.empty_cache()
    path = os.path.join(LOGS, f"check_{args.impl}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
