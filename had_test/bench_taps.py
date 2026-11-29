"""Cost of each tap inside the `had` variant: its online transforms and its INT8 quantizer.

    sbatch had_test/run_bench_taps.sh                     # writes logs/bench_taps_<job>.json
    python bench_taps.py --show logs/bench_taps_<job>.json

In-model, with the method of bench.py (one CUDA graph per variant and batch, warm-up, trials of
`iters` back-to-back replays in a shuffled order, medians of paired differences). All variants
share one `had` model and differ only in the hook, so the rest of the step is the same work:
    w8        INT8 weights only: no activation quantizer, no online transform
    noh, had  as in bench.py
    q:<tap>   w8 + the quantizer at <tap>              quantizer cost of <tap> = q:<tap> - w8
    h:<tap>   noh + the online transforms at <tap>     transform cost of <tap> = h:<tap> - noh
Kernels per step of every variant: torch.profiler, eager, B = 1 (bench.profile_kernels), run
last because a graph captured after the profiler segfaults.
Isolated: per tap, a CUDA graph of 100 calls of the tap's transforms (or of its quantizer) on a
tensor of the tap's decode shape at each B, and on a single row of d values (the smallest call).
"""
import argparse
import json
import os
import random
import time

import torch

from bench import LOGS, capture, profile_kernels, stats, time_graph
from had_quant import SPEC_HAD, SPEC_NOH, Online, build_model, quant_int8

TAPS = list(SPEC_HAD)


def set_online(model, online):
    """Point every hook that build_model installed at `online`."""
    bb = model.backbone
    for layer in bb.layers:
        layer.mixer.online = layer.mlp.online = online
    bb.norm_f.online = online


def make_variants(hads):
    v = {"w8": Online(SPEC_NOH, hads, quant=False), "noh": Online(SPEC_NOH, hads),
         "had": Online(SPEC_HAD, hads)}
    for tap in TAPS:
        v[f"q:{tap}"] = Online(SPEC_NOH, hads, quant={tap})
        v[f"h:{tap}"] = Online(SPEC_NOH | {tap: SPEC_HAD[tap]}, hads)
    return v


class Recorder(Online):
    """Identity hook that records the shape, dtype and calls per step of every tap."""

    def __init__(self, hads):
        super().__init__(SPEC_NOH, hads, quant=False)
        self.seen = {}

    def __call__(self, name, t):
        shape, dtype, n = self.seen.get(name, (list(t.shape), str(t.dtype).replace("torch.", ""), 0))
        self.seen[name] = (shape, dtype, n + 1)
        return t


def tap_shapes(model, hads, B, vocab, gen):
    from mamba_ssm.utils.generation import InferenceParams
    rec = Recorder(hads)
    set_online(model, rec)
    ip = InferenceParams(max_seqlen=2, max_batch_size=B)
    ip.seqlen_offset = 1
    model(torch.randint(0, vocab, (B, 1), device="cuda", generator=gen), inference_params=ip,
          num_last_tokens=1)
    return rec.seen


def time_calls(fn, x, calls=100, reps=10):
    """ms per call of fn(x): CUDA graph of `calls` back-to-back calls; median of 5 timings."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn(x)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(calls):
            fn(x)
    for _ in range(3):
        g.replay()
    return stats([time_graph(g, reps) / calls for _ in range(5)])["median"]


def diff(samples, a, b):
    return stats([x - y for x, y in zip(samples[a], samples[b])])


# no_grad: with grad on, the in-place state updates keep every eager forward's autograd graph
# alive, and 41 variants run out of GPU memory at B = 32.
@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batches", default="1,8,32")
    p.add_argument("--trials", type=int, default=15)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--warm_seconds", type=float, default=30.0)
    p.add_argument("--tag", default=os.environ.get("SLURM_JOB_ID", "local"))
    p.add_argument("--show", help="print the tables of a bench_taps JSON and exit")
    args = p.parse_args()
    if args.show:
        return show(json.load(open(args.show)))
    batches = [int(b) for b in args.batches.split(",")]
    model = build_model("had")
    hads = model.backbone.layers[0].mixer.online.hads
    vocab = model.config.vocab_size
    gen = torch.Generator(device="cuda").manual_seed(0)
    rng = random.Random(0)
    onl = make_variants(hads)
    res = {"gpu": torch.cuda.get_device_name(), "node": os.environ.get("SLURMD_NODENAME", ""),
           "args": vars(args), "taps": TAPS,
           "shapes": {B: tap_shapes(model, hads, B, vocab, gen) for B in batches}}

    # time-based warm-up (bench.py): replay the B=1 graphs of noh and had
    warm = {}
    for name in ("noh", "had"):
        set_online(model, onl[name])
        warm[name] = capture(model, 1, 0, vocab, gen)
    t0 = time.time()
    while time.time() - t0 < args.warm_seconds:
        for g in warm.values():
            time_graph(g, args.iters)
    del warm

    res["batches"] = {}
    for B in batches:
        graphs = {}
        for name, o in onl.items():
            set_online(model, o)
            graphs[name] = capture(model, B, 0, vocab, gen)
        for g in graphs.values():
            for _ in range(args.warmup):
                g.replay()
        torch.cuda.synchronize()
        order = list(graphs)
        samples, gpu = {n: [] for n in order}, []
        for _ in range(args.trials):
            rng.shuffle(order)
            for n in order:
                samples[n].append(time_graph(graphs[n], args.iters, gpu if n == "noh" else None))
        res["batches"][B] = {
            "T": {n: stats(s) for n, s in samples.items()}, "gpu_noh": gpu,
            "delta": diff(samples, "had", "noh"), "quant": diff(samples, "noh", "w8"),
            "h": {t: diff(samples, f"h:{t}", "noh") for t in TAPS},
            "q": {t: diff(samples, f"q:{t}", "w8") for t in TAPS}}
        print(B, "delta", round(res["batches"][B]["delta"]["median"], 4),
              "quant", round(res["batches"][B]["quant"]["median"], 4), flush=True)
        del graphs
        torch.cuda.empty_cache()

    res["isolated"] = {}
    for tap in TAPS:
        o = Online({tap: SPEC_HAD[tap]}, hads, quant=False)
        shape, dtype, _ = res["shapes"][batches[0]][tap]
        dt = getattr(torch, dtype)
        row = torch.randn(1, 1, shape[-1], device="cuda", dtype=dt)
        r = {"transform": {"row": time_calls(lambda t: o(tap, t), row)},
             "quant": {"row": time_calls(quant_int8, row)}}
        for B in batches:
            x = torch.randn(res["shapes"][B][tap][0], device="cuda", dtype=dt)
            r["transform"][B] = time_calls(lambda t: o(tap, t), x)
            r["quant"][B] = time_calls(quant_int8, x)
        res["isolated"][tap] = r
    res["isolated"]["empty_kernel"] = time_calls(lambda t: t.add_(0), torch.zeros(1, device="cuda"))

    # last: a CUDA graph captured after torch.profiler has run segfaults (job 853241)
    res["kernels_b1"] = {}
    for name, o in onl.items():
        set_online(model, o)
        res["kernels_b1"][name] = profile_kernels(model, 1, 0, vocab, gen, steps=3)

    path = os.path.join(LOGS, f"bench_taps_{args.tag}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=2)
    show(json.load(open(path)))


def show(res):
    """Per-tap tables. Costs in microseconds per decode step; shares of the measured totals."""
    bs = list(res["batches"])
    k = res["kernels_b1"]
    kern = lambda v: k[v]["kernels_per_step"]
    iso = res["isolated"]
    print(f"{res['gpu']} node {res['node']}  empty kernel (isolated): {1e3 * iso['empty_kernel']:.2f} us")
    for B in bs:
        b = res["batches"][B]
        T = b["T"]
        print(f"B={B}: w8 {T['w8']['median']:.3f}  noh {T['noh']['median']:.3f}  had {T['had']['median']:.3f} ms;"
              f"  Delta {1e3 * b['delta']['median']:.1f} us (sum of taps {1e3 * sum(b['h'][t]['median'] for t in res['taps']):.1f}),"
              f"  Q {1e3 * b['quant']['median']:.1f} us (sum of taps {1e3 * sum(b['q'][t]['median'] for t in res['taps']):.1f})")
    print(f"\nkernels per step (B=1): w8 {kern('w8'):.0f}, noh {kern('noh'):.0f}, had {kern('had'):.0f}")
    hdr = "".join(f"  B={B}:us   %   " for B in bs)
    for kind, base, tot in (("h", "noh", "delta"), ("q", "w8", "quant")):
        print(f"\n{'transforms' if kind == 'h' else 'quantizers'} (in-model cost per step, share of the total)")
        print(f"{'tap':20} {'shape B=1':18} {'dtype':8} n  kern{hdr} us/kern  iso us/call: row " + " ".join(f"B={B}" for B in bs))
        for t in res["taps"]:
            shape, dtype, n = res["shapes"][bs[0]][t]
            nk = kern(f"{kind}:{t}") - kern(base)
            cells = "".join(f"  {1e3 * res['batches'][B][kind][t]['median']:6.1f} {100 * res['batches'][B][kind][t]['median'] / res['batches'][B][tot]['median']:5.1f}"
                            for B in bs)
            c1 = 1e3 * res["batches"][bs[0]][kind][t]["median"]
            ii = iso[t]["transform" if kind == "h" else "quant"]
            print(f"{t:20} {str(shape):18} {dtype:8} {n:2} {nk:4.0f}{cells}   {c1 / nk if nk else float('nan'):5.2f}"
                  f"      {1e3 * ii['row']:5.2f} " + " ".join(f"{1e3 * ii[B]:5.2f}" for B in bs))


if __name__ == "__main__":
    main()
