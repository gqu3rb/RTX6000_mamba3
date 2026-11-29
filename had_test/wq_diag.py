"""Diagnostic for wq_sweep: single-row changes from BF16, measured with LAMBADA and with the
perplexity of held-out FineWeb-Edu text (shard 013, not the GPTQ calibration shard 000).
Runs on whichever mamba_ssm is first on PYTHONPATH (nano: fused kernels; had_test: PyTorch MIMO).
"""
import glob
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

from check import LOGS, TOKENIZER, lambada, lambada_docs
from wq_sweep import MODEL, N_LAYER, fake_quant

EDITS = {   # name -> list of (parameter inside a layer, function of the original FP32 value)
    "bf16": [],
    "BC_bias_int4": [(p, lambda w: fake_quant(w, 4, "tensor", False)) for p in ("mixer.B_bias", "mixer.C_bias")],
    "BC_bias_int8": [(p, lambda w: fake_quant(w, 8, "tensor", False)) for p in ("mixer.B_bias", "mixer.C_bias")],
    "BC_bias_zero": [(p, torch.zeros_like) for p in ("mixer.B_bias", "mixer.C_bias")],
    "BC_norm_int4": [(p, lambda w: fake_quant(w, 4, "tensor", False))
                     for p in ("mixer.B_norm.weight", "mixer.C_norm.weight")],
    "mimo_xz_int4": [(p, lambda w: fake_quant(w, 4, "head", False)) for p in ("mixer.mimo_x", "mixer.mimo_z")],
}


@torch.no_grad()
def fineweb_ppl(model, tok, n_seq=64, seqlen=2048, batch=8):
    import pyarrow.parquet as pq
    f = sorted(glob.glob(os.path.join(os.environ["HF_HOME"], "hub/datasets--HuggingFaceFW--fineweb-edu",
                                      "snapshots/*/sample/10BT/013_00000.parquet")))[0]
    ids = []
    for b in pq.ParquetFile(f).iter_batches(batch_size=256, columns=["text"]):
        for t in b.column(0).to_pylist():
            ids += tok(t).input_ids
        if len(ids) >= n_seq * seqlen:
            break
    data = torch.tensor(ids[:n_seq * seqlen], device="cuda").view(n_seq, seqlen)
    nll, n = 0.0, 0
    for s in range(0, n_seq, batch):
        x = data[s:s + batch]
        logp = F.log_softmax(model(x).logits.float(), -1)
        nll -= float(logp[:, :-1].gather(-1, x[:, 1:, None]).sum())
        n += x[:, 1:].numel()
    return math.exp(nll / n)


def main():
    impl = sys.argv[1]
    from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
    from transformers import AutoTokenizer
    import mamba_ssm
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    docs = lambada_docs(tok, 5153)
    model = MambaLMHeadModel.from_pretrained(MODEL, device="cuda", dtype=torch.bfloat16).eval()
    orig = {n: p.detach().float().clone() for n, p in model.named_parameters()}
    res = {"impl": impl, "mamba_ssm": os.path.dirname(mamba_ssm.__file__)}
    for name, edits in EDITS.items():
        for n, p in model.named_parameters():
            p.data.copy_(orig[n].to(p.dtype))        # back to BF16
        for l in range(N_LAYER):
            for pn, fn in edits:
                p = model.get_parameter(f"backbone.layers.{l}.{pn}")
                p.data.copy_(fn(orig[f"backbone.layers.{l}.{pn}"]).to(p.dtype))
        lam = lambada(model, docs)
        res[name] = {"lambada_ppl": lam["ppl"], "lambada_acc": lam["acc"], "fineweb_ppl": fineweb_ppl(model, tok)}
        print(f"{impl:<6}{name:<16}{json.dumps(res[name])}", flush=True)
    with open(os.path.join(LOGS, f"wq_diag_{impl}.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
