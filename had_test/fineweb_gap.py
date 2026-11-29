"""Perplexity gap of the online Hadamard transforms on FineWeb-Edu held-out data, and how noisy
it is (rule 3 of the "Model Training for Model B" slide). Run through run_fineweb_gap.sh:

    PYTHONPATH=<this tree>:<had_test> python fineweb_gap.py [--n_seq 2047] [--batch 32]

Variants (had_quant.build_model), all with the quantization of note_tex/mamba3_had_latency
(INT8 weights per output row, INT8 activations per token at the 19 taps):
    "noh"  : no transform at all
    "fused": only the fused residual rotation Q (Model A's setting)
    "had"  : fused + online transforms (Model B's setting)
Data: mamba3_training/data/valid.bin, cut exactly like PackedTokenDataset in train.py
(non-overlapping 2048 + 1 token windows of FineWeb-Edu, documents joined by EOS).

For base in {fused, noh}: d_s = NLL_base,s - NLL_had,s per sequence s (paired: same tokens).
    ppl_improve = ppl_base / ppl_had - 1 = exp(mean d) - 1
    se_paired   = std(d) / sqrt(S)            (standard error of mean d, i.e. of log(1 + ppl_improve))
    se_unpaired = sqrt(var(NLL_base) / S + var(NLL_had) / S)   (as if the two were independent)
Results: logs/fineweb_gap.json, per-sequence NLLs in logs/fineweb_gap_nll.pt.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
VALID = "/home/m314510193/GithubMamba3Train/mamba3_training/data/valid.bin"
SEQ = 2048


def sequences(n_seq):
    """The validation windows of train.py's PackedTokenDataset: tokens [i*SEQ, i*SEQ + SEQ]."""
    tok = np.memmap(VALID, dtype=np.uint32, mode="r")
    n = min(n_seq, (len(tok) - 1) // SEQ)
    return [torch.from_numpy(tok[i * SEQ:i * SEQ + SEQ + 1].astype(np.int64)) for i in range(n)]


def seq_nll(model, seqs, batch, chunk=256):
    """Mean next-token NLL of each sequence (fp32 cross-entropy over chunks of positions,
    so the fp32 copy of the (batch, SEQ, vocab) logits never exists at once)."""
    out = []
    for s in range(0, len(seqs), batch):
        x = torch.stack(seqs[s:s + batch]).cuda()
        logits = model(x[:, :-1]).logits                        # (b, SEQ, vocab), bf16
        tot = torch.zeros(x.shape[0], device="cuda")
        for c in range(0, SEQ, chunk):
            lg = logits[:, c:c + chunk].float().transpose(1, 2)  # (b, vocab, chunk)
            tot += F.cross_entropy(lg, x[:, 1 + c:1 + c + chunk], reduction="none").sum(1)
        out.append(tot / SEQ)
        del logits
    return torch.cat(out).cpu().double()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_seq", type=int, default=2047)
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    from had_quant import build_model
    torch.manual_seed(0)
    seqs = sequences(args.n_seq)
    S = len(seqs)
    res = {"gpu": torch.cuda.get_device_name(), "n_seq": S, "tokens_scored": S * SEQ}

    # Self-check: without quantizers, "fused" must compute the same function as "noh" (fp32).
    probe = torch.stack(seqs[:4])[:, :64].cuda()
    a, b = (build_model(v, dtype=torch.float32, quant=False) for v in ("noh", "fused"))
    res["fused_vs_noh_fp32_max_abs_logit"] = float((a(probe).logits - b(probe).logits).abs().max())
    del a, b
    torch.cuda.empty_cache()
    print("self-check", res["fused_vs_noh_fp32_max_abs_logit"], flush=True)

    nll = {}
    for v in ("had", "fused", "noh"):
        model = build_model(v)
        t0 = time.time()
        nll[v] = seq_nll(model, seqs, args.batch)
        m = float(nll[v].mean())
        res[v] = {"ppl": math.exp(m),
                  "rel_se_ppl": float(nll[v].std() / math.sqrt(S)),   # like lm-eval's stderr / ppl
                  "seconds": time.time() - t0}
        print(v, res[v], flush=True)
        del model
        torch.cuda.empty_cache()

    for base in ("fused", "noh"):
        d = nll[base] - nll["had"]
        mean_d, se_p = float(d.mean()), float(d.std() / math.sqrt(S))
        se_u = math.sqrt(float(nll[base].var() + nll["had"].var()) / S)
        res[f"{base}_vs_had"] = {"ppl_improve": math.exp(mean_d) - 1,
                                 "mean_dnll": mean_d, "se_paired": se_p, "se_unpaired": se_u,
                                 "z_paired": mean_d / se_p, "z_unpaired": mean_d / se_u,
                                 "frac_seqs_had_better": float((d > 0).double().mean())}
    torch.save({k: v.float() for k, v in nll.items()}, os.path.join(LOGS, "fineweb_gap_nll.pt"))
    with open(os.path.join(LOGS, "fineweb_gap.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
