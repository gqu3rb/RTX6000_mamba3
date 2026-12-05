"""Turning off one had_quant transform group must keep the model equivalent to "noh" (fp32,
quantizers off), as "had" itself is (check.py test 4: max |logit diff| 1.6e-4, std 4.7): the fused
and the online half of a group go together. A half left behind changes the logits by O(std).

    PYTHONPATH=<RTX6000_had_test>:<had_test> python check_groups.py      (inside an sbatch job)
Result: logs/check_groups.json; exits 1 if any variant is off by more than TOL.
"""
import json
import os
import sys

import torch

from check import LOGS, compare
from had_quant import GROUPS, build_model

TOL = 1e-3          # max |logit difference|, against a logit std of ~4.7


@torch.no_grad()
def main():
    torch.manual_seed(0)
    probe = torch.randint(0, 128000, (2, 256), device="cuda")
    ref = build_model("noh", dtype=torch.float32, quant=False)(probe).logits.float()
    variants = [("had", "had", ()), ("fused", "fused", ())] + [(f"had-off_{g}", "had", (g,)) for g in GROUPS]
    res = {}
    for name, variant, off in variants:
        model = build_model(variant, dtype=torch.float32, quant=False, off=off)
        res[name] = compare(ref, model(probe).logits.float())
        del model
        print(f"{name:<26} max_abs {res[name]['max_abs']:.3g}  top1 {res[name]['top1_agree']:.4f}", flush=True)
    with open(os.path.join(LOGS, "check_groups.json"), "w") as f:
        json.dump({"tol_max_abs": TOL, "variants": res}, f, indent=2)
    bad = [n for n, r in res.items() if r["max_abs"] > TOL]
    print("FAIL: " + ", ".join(bad) if bad else f"all {len(res)} variants within {TOL} of noh", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
