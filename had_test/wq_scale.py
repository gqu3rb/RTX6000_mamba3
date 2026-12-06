"""Does the weight spec kept on the 187M model (logs/wq_sweep_gptq_step_both.json: GPTQ, INT4 groups of
128 everywhere except X/Z MIMO project and B/C bias at INT8) stay within +10 % FineWeb-Edu perplexity
on the larger Mamba-3 MIMO checkpoints? Run through run_wq_scale.sh:

    PYTHONPATH=<nano tree>:<had_test> python wq_scale.py --model <HF name or local folder>

Same pipeline as wq_sweep.py (GPTQ Hessians from 128 x 2048 tokens of shard 000, held-out perplexity on
64 x 2048 tokens of shard 013), with the row slices taken from the model's own sizes. The kept rows are
applied cumulatively in the slide's order, and the perplexity is recorded after each row.
Results: logs/wq_scale_<model>.json.
"""
import argparse
import json
import os

import torch
from transformers import AutoTokenizer

import wq_sweep as wq
from act_dist import KEPT, parse_label
from check import LOGS, TOKENIZER
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


def row_slices(model):
    """in_proj and fc1 output rows of this model, keyed like wq.IN_ROWS and wq.FC1_ROWS."""
    m, fc1 = model.backbone.layers[0].mixer, model.backbone.layers[0].mlp.fc1
    bc = m.d_state * m.num_bc_heads * m.mimo_rank
    sizes = [("z", m.d_inner), ("x", m.d_inner), ("B", bc), ("C", bc), ("dd_dt", m.nheads),
             ("dd_A", m.nheads), ("trap", m.nheads), ("angles", m.num_rope_angles)]
    in_rows, o = {}, 0
    for n, s in sizes:
        in_rows[n] = slice(o, o + s)
        o += s
    assert o == m.in_proj.weight.shape[0], (o, m.in_proj.weight.shape)
    F = fc1.weight.shape[0] // 2                 # GatedMLP: y, gate = fc1(x).chunk(2)
    return in_rows, {"up": slice(0, F), "gate": slice(F, 2 * F)}


def remap(rows, in_rows, fc1_rows):
    """wq.ROWS for another model size: the same targets with that model's row slices."""
    def sl(name, s):
        if s is None:
            return None
        table, new = (wq.IN_ROWS, in_rows) if name == "mixer.in_proj.weight" else (wq.FC1_ROWS, fc1_rows)
        return new[next(k for k, v in table.items() if v == s)]
    return [(r[0], [(n, sl(n, s)) for n, s in r[1]], r[2]) for r in rows]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    model = MambaLMHeadModel.from_pretrained(args.model, device="cuda", dtype=torch.bfloat16).eval()
    wq.N_LAYER = len(model.backbone.layers)      # Sweep.set_row loops over wq.N_LAYER layers
    rows = remap(wq.ROWS, *row_slices(model))
    H, calib = wq.hessians(model, tok)
    sweep = wq.Sweep(model, "gptq", H)
    ids, src = wq.fineweb_tokens(tok, "013", 64 * 2048)
    held_out = torch.tensor(ids, device="cuda").view(64, 2048)
    kept = {k["row"]: parse_label(k["kept"]) for k in json.load(open(KEPT))["kept"]}

    name = os.path.basename(args.model.rstrip("/"))
    res = {"model": args.model, "spec": KEPT, "gpu": torch.cuda.get_device_name(),
           "job": os.environ.get("SLURM_JOB_ID"), "calibration": calib, "held_out": src,
           "n_layer": wq.N_LAYER, "n_params": sum(p.numel() for p in model.parameters())}
    res["fineweb_ppl_bf16"] = wq.fineweb_ppl(model, held_out)
    print(f"{'(none)':<28}{'BF16':<20}{res['fineweb_ppl_bf16']:8.3f}", flush=True)
    res["after_row"] = []
    for row in rows:
        sweep.set_row(row, kept[row[0]])
        ppl = wq.fineweb_ppl(model, held_out)
        res["after_row"].append({"row": row[0], "option": wq.label(kept[row[0]]), "fineweb_ppl": ppl})
        print(f"{row[0]:<28}{wq.label(kept[row[0]]):<20}{ppl:8.3f}", flush=True)
    res["fineweb_ppl_final"] = ppl
    res["ratio"] = ppl / res["fineweb_ppl_bf16"]
    res["within_10pct"] = res["ratio"] <= 1.10
    with open(os.path.join(LOGS, f"wq_scale_{name}.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: res[k] for k in ("fineweb_ppl_bf16", "fineweb_ppl_final", "ratio")}, indent=2))
    if name.endswith("mamba3-mimo-187m"):        # must reproduce the sweep's own numbers
        ref = json.load(open(KEPT))
        for k in ("fineweb_ppl_bf16", "fineweb_ppl_final"):
            assert abs(res[k] / ref[k] - 1) < 2e-3, f"{k}: {res[k]} vs sweep {ref[k]}"


if __name__ == "__main__":
    main()
