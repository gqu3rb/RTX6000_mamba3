"""The SSM state h quantized as LightMamba does it, on the BF16 mamba3-mimo-187m (PyTorch MIMO path).
Run through run_ssm_state_q.sh:

    PYTHONPATH=<this tree>:<had_test> python ssm_state_q.py

LightMamba (LightMamba/mamba_cpp/layers.h) keeps two INT8 copies of h, both quantized from the same
h after each token's update (lines 787-789, 1059-1079): groups of 8 along the channel axis P for the
copy the next token's recurrence reads (type 1), groups of 8 along N for the copy C h reads (type 2).
Quantizer (Quant::forward, lines 60-123): s = ceil(log2 max|x|) - 7 per group, q = round-half-up(x / 2^s)
clamped to [-128, 127]. Not modelled: its floor s >= 0, i.e. the LSB of its fixed-point h.
In mamba3.py the hooks are "ssm_state" (type 1, carried to t+1) and "ssm_state_out" (type 2).
Everything else, including alpha, stays as in the BF16 model; h is quantized at every token,
i.e. the whole sequence is run as decode steps, as on LightMamba (T = 1).

Configurations: bf16, both copies (LightMamba), carried copy only, output copy only.
Measured: FineWeb-Edu ppl on wq_sweep's 64 x 2048 tokens of shard 013, NLL change per position
bucket, LAMBADA, and the per-step SQNR of the carried copy. Results: logs/ssm_state_q.json.
"""
import json
import math
import os

import torch
from transformers import AutoTokenizer

import wq_sweep as wq
from check import LOGS, TOKENIZER, lambada, lambada_docs
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

MODEL = "state-spaces/mamba3-mimo-187m"
BUCKET = 256


def lm_quant(x, dim):
    """LightMamba Quant (INT8, groups of 8 along `dim`, power-of-two step), returned dequantized."""
    xt = x.movedim(dim, -1)
    g = xt.reshape(*xt.shape[:-1], -1, 8)
    m = g.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    step = torch.exp2(torch.ceil(torch.log2(m)) - 7)
    q = torch.clamp(torch.floor(g / step + 0.5), -128, 127) * step
    return q.reshape(xt.shape).movedim(-1, dim)


def self_check():
    """lm_quant must equal LightMamba's integer code on integer groups with max > 128; below that
    LightMamba's s >= 0 floor keeps x exact, which lm_quant does not model."""
    gen = torch.Generator().manual_seed(0)
    x = torch.randint(-2 ** 20, 2 ** 20, (4000, 8), generator=gen) >> torch.randint(0, 20, (4000, 1), generator=gen)
    ref = torch.empty_like(x)
    for i, row in enumerate(x.tolist()):
        mx = max(abs(v) for v in row)
        mx = mx - 1 if mx >= 1 else mx
        s = min(max(mx.bit_length() - 7, 0), 15)
        ref[i] = torch.tensor([max(-128, min(127, ((v >> (s - 1)) + 1) >> 1 if s else v)) << s for v in row])
    big = x.abs().amax(1) > 128
    assert big.sum() > 2000 and torch.equal(lm_quant(x[big].double(), -1), ref[big].double()), \
        "lm_quant differs from LightMamba"


class Hook:
    """mixer.online: quantize the selected copies of h; record the carried copy's per-step error."""

    def __init__(self, names):
        self.names, self.err, self.sig = names, {}, {}

    def __call__(self, name, t, layer=None):
        if name not in self.names:
            return t
        q = lm_quant(t, -2 if name == "ssm_state" else -1)   # type 1: along P; type 2: along N
        if name == "ssm_state":
            self.err[layer] = self.err.get(layer, 0.0) + float((q - t).pow(2).sum())
            self.sig[layer] = self.sig.get(layer, 0.0) + float(t.pow(2).sum())
        return q


@torch.no_grad()
def token_nll(model, data, batch=8):
    out = []
    for s in range(0, data.shape[0], batch):
        x = data[s:s + batch]
        logp = torch.log_softmax(model(x).logits.float(), -1)
        out.append(-logp[:, :-1].gather(-1, x[:, 1:, None])[..., 0])
    return torch.cat(out).double().cpu()                      # (n_seq, L - 1)


@torch.no_grad()
def main():
    self_check()
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    docs = lambada_docs(tok, 5153)
    model = MambaLMHeadModel.from_pretrained(MODEL, device="cuda", dtype=torch.bfloat16).eval()
    ids, src = wq.fineweb_tokens(tok, "013", 64 * 2048)
    data = torch.tensor(ids, device="cuda").view(64, 2048)
    res = {"model": MODEL, "gpu": torch.cuda.get_device_name(), "job": os.environ.get("SLURM_JOB_ID"),
           "held_out": src, "quantizer": "LightMamba Quant: INT8, groups of 8, step 2^(ceil(log2 max)-7)"}
    configs = {"bf16": (), "both": ("ssm_state", "ssm_state_out"),
               "carried_only": ("ssm_state",), "output_only": ("ssm_state_out",)}
    nll = {}
    for name, names in configs.items():
        hook = Hook(set(names)) if names else None
        for layer in model.backbone.layers:
            layer.mixer.online = hook
        nll[name] = token_nll(model, data)
        lam = lambada(model, docs)
        r = {"fineweb_ppl": math.exp(float(nll[name].mean())), "lambada_ppl": lam["ppl"], "lambada_acc": lam["acc"]}
        if hook is not None and hook.err:
            r["carried_sqnr_db_per_layer"] = [10 * math.log10(hook.sig[l] / hook.err[l]) for l in sorted(hook.err)]
        if name != "bf16":
            d = nll[name] - nll["bf16"]
            r["fineweb_ppl_change_pct"] = 100 * (r["fineweb_ppl"] / res["bf16"]["fineweb_ppl"] - 1)
            r["se_mean_dnll"] = float(d.mean(1).std() / math.sqrt(d.shape[0]))
            r["dnll_by_position"] = {f"{s}-{min(s + BUCKET, d.shape[1]) - 1}": float(d[:, s:s + BUCKET].mean())
                                     for s in range(0, d.shape[1], BUCKET)}
        res[name] = r
        print(name, json.dumps(r), flush=True)
        with open(os.path.join(LOGS, "ssm_state_q.json"), "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
