"""Is the weight sweep's "held-out" FineWeb-Edu perplexity optimistic because the same 64 windows
decided which rows were kept (wq_sweep.py --criterion both)? Run through run_overlap_check.sh:

    PYTHONPATH=<this tree>:<had_test> python overlap_check.py

Model and weights exactly as wq_sweep.py builds them: the BF16 checkpoint, GPTQ Hessians from
128 x 2048 tokens of shard 000, the kept configuration of logs/wq_sweep_gptq_step_both.json.
Data, all FineWeb-Edu sample/10BT shard 013:
    A "decision": the sweep's 64 x 2048 tokens (fineweb_tokens(tok, "013", 64 * 2048)),
                  which accepted or rejected every row;
    B "unseen":   valid.bin windows SKIP..2046 (valid.bin starts with the same documents as A).
Per window d = NLL(kept) - NLL(BF16). If the selection fitted A, mean d on A is below mean d on B
by more than chance; the chance level is the spread of mean d over random 64-window subsets of B.
Results: logs/overlap_check.json.
"""
import json
import math
import os

import torch
from transformers import AutoTokenizer

import wq_sweep as wq
from act_dist import KEPT, parse_label
from check import LOGS, TOKENIZER
from fineweb_gap import seq_nll, sequences
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

SKIP = 80          # valid.bin windows left out after A's 64: margin for the documents A shares


@torch.no_grad()
def window_nll(model, data, batch=8):
    """Mean next-token NLL of each row of data (n, L), as wq_sweep.fineweb_ppl scores it."""
    out = []
    for s in range(0, data.shape[0], batch):
        x = data[s:s + batch]
        logp = torch.log_softmax(model(x).logits.float(), -1)
        out.append(-logp[:, :-1].gather(-1, x[:, 1:, None])[..., 0].mean(1))
    return torch.cat(out).cpu().double()


@torch.no_grad()
def main():
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    model = MambaLMHeadModel.from_pretrained(wq.MODEL, device="cuda", dtype=torch.bfloat16).eval()
    H, calib = wq.hessians(model, tok)
    sweep = wq.Sweep(model, "gptq", H)
    ids, src = wq.fineweb_tokens(tok, "013", 64 * 2048)
    A = torch.tensor(ids, device="cuda").view(64, 2048)
    B = sequences(2047)[SKIP:]
    res = {"gpu": torch.cuda.get_device_name(), "calibration": calib, "A": src, "n_A": 64,
           "B": f"valid.bin windows {SKIP}..2046", "n_B": len(B)}
    sweep_res = json.load(open(KEPT))
    kept = {k["row"]: parse_label(k["kept"]) for k in sweep_res["kept"]}

    nll = {}
    for name in ("bf16", "kept"):
        if name == "kept":
            for row in wq.ROWS:
                sweep.set_row(row, kept[row[0]])
        nll[name] = {"A": window_nll(model, A), "B": seq_nll(model, B, 32)}
        res[name] = {k: math.exp(float(v.mean())) for k, v in nll[name].items()}
        print(name, res[name], flush=True)

    # the setup must reproduce the sweep's own numbers on A (same tokens, same weights)
    res["reproduces_sweep"] = {"bf16": [res["bf16"]["A"], sweep_res["fineweb_ppl_bf16"]],
                               "kept": [res["kept"]["A"], sweep_res["fineweb_ppl_final"]]}
    for k, (mine, theirs) in res["reproduces_sweep"].items():
        assert abs(mine / theirs - 1) < 2e-3, f"{k}: {mine} vs sweep {theirs}"

    dA, dB = (nll["kept"][s] - nll["bf16"][s] for s in ("A", "B"))
    seA, seB = float(dA.std() / math.sqrt(len(dA))), float(dB.std() / math.sqrt(len(dB)))
    g = torch.Generator().manual_seed(0)
    subsets = torch.stack([dB[torch.randperm(len(dB), generator=g)[:64]].mean() for _ in range(20000)])
    res["ratio_kept_over_bf16"] = {"A_decision": math.exp(float(dA.mean())),
                                   "B_unseen": math.exp(float(dB.mean()))}
    res["mean_dnll"] = {"A": float(dA.mean()), "se_A": seA, "B": float(dB.mean()), "se_B": seB,
                        "A_minus_B": float(dA.mean() - dB.mean()),
                        "z": float(dA.mean() - dB.mean()) / math.sqrt(seA ** 2 + seB ** 2),
                        "frac_random_64_subsets_of_B_at_or_below_A": float((subsets <= dA.mean()).double().mean())}
    with open(os.path.join(LOGS, "overlap_check.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
