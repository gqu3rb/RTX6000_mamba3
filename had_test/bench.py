"""Per-token decode latency with CUDA graphs. Run under either tree (see run_bench.sh):

    PYTHONPATH=<nano tree>  python bench.py --impl nano    # variant bf16 = fused kernels
    PYTHONPATH=<this tree>  python bench.py --impl torch   # variants bf16, noh, had

Noise control: one CUDA graph per (variant, batch) so CPU launch jitter is out of the loop;
a time-based warm-up (--warm_seconds) before the first measurement plus per-batch warm-up
replays; every trial times `iters` back-to-back replays; the variants are timed in a shuffled
order inside each trial, so slow drift (clocks, neighbours on the node) hits all of them alike
and the per-trial difference had - noh cancels most of it. The GPU state (SM clock, power,
temperature, clock-event reasons) is sampled by nvidia-smi during every timed trial.
"""
import argparse
import json
import os
import random
import subprocess
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")


def capture(model, batch, prompt_len, vocab, gen):
    """Optionally prefill a random prompt, then capture one decode step (num_last_tokens=1).
    prompt_len = 0 (default) skips the prefill: the states start at zero and seqlen_offset = 1
    selects the decode path. The decode kernels do the same work whatever the state values, and
    nano's prefill kernel cannot share a process with its decode kernel (see run_check.sh)."""
    from mamba_ssm.utils.generation import InferenceParams
    ip = InferenceParams(max_seqlen=prompt_len + 2, max_batch_size=batch)
    if prompt_len > 0:
        prompt = torch.randint(0, vocab, (batch, prompt_len), device="cuda", generator=gen)
        model(prompt, inference_params=ip)
    ip.seqlen_offset = max(prompt_len, 1)
    tok = torch.randint(0, vocab, (batch, 1), device="cuda", generator=gen)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            model(tok, inference_params=ip, num_last_tokens=1)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        model(tok, inference_params=ip, num_last_tokens=1)
    g.inference_params = ip      # the graph updates these states in place: keep them alive with it
    return g


_QUERY = "clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active"


def _smi():
    """Start an nvidia-smi query of this job's GPU; read it with _smi_result()."""
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    return subprocess.Popen(["nvidia-smi", "-i", dev, f"--query-gpu={_QUERY}",
                             "--format=csv,noheader,nounits"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _smi_result(proc):
    try:
        out, err = proc.communicate(timeout=20)
        sm, pw, temp, reasons = [x.strip() for x in out.strip().split(",")]
        return {"sm_mhz": float(sm), "power_w": float(pw), "temp_c": float(temp), "reasons": reasons}
    except Exception as e:                       # the timing does not depend on this
        return {"error": repr(e)}


def time_graph(g, iters, gpu_log=None):
    """ms per replay over `iters` back-to-back replays. nvidia-smi samples the GPU meanwhile."""
    proc = _smi() if gpu_log is not None else None
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    end.synchronize()
    if proc is not None:
        gpu_log.append(_smi_result(proc))
    return start.elapsed_time(end) / iters          # ms per token step


def stats(xs):
    t = torch.tensor(xs, dtype=torch.float64)
    q = torch.quantile(t, torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64))
    return {"median": float(q[1]), "q1": float(q[0]), "q3": float(q[2]),
            "min": float(t.min()), "samples": xs}


@torch.no_grad()
def profile_kernels(model, batch, prompt_len, vocab, gen, steps=20):
    """Eager decode under torch.profiler: summed GPU kernel time per step, and the part spent
    in Hadamard kernels (fast_hadamard_transform)."""
    from torch.profiler import profile, ProfilerActivity
    from mamba_ssm.utils.generation import InferenceParams
    ip = InferenceParams(max_seqlen=prompt_len + steps + 2, max_batch_size=batch)
    if prompt_len > 0:
        model(torch.randint(0, vocab, (batch, prompt_len), device="cuda", generator=gen), inference_params=ip)
    ip.seqlen_offset = max(prompt_len, 1)
    tok = torch.randint(0, vocab, (batch, 1), device="cuda", generator=gen)
    model(tok, inference_params=ip, num_last_tokens=1)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            model(tok, inference_params=ip, num_last_tokens=1)
        torch.cuda.synchronize()
    total, had, n_kernels, n_had = 0.0, 0.0, 0, 0
    for e in prof.key_averages():
        t = e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
        if t <= 0:
            continue
        total += t
        n_kernels += e.count
        if "hadamard" in e.key.lower():
            had += t
            n_had += e.count
    return {"gpu_ms_per_step": total / 1e3 / steps, "hadamard_kernel_ms_per_step": had / 1e3 / steps,
            "kernels_per_step": n_kernels / steps, "hadamard_kernels_per_step": n_had / steps}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impl", choices=["nano", "torch"], required=True)
    p.add_argument("--batches", default="1,2,4,8,16,32")
    p.add_argument("--trials", type=int, default=15)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--prompt", type=int, default=0)
    p.add_argument("--warm_seconds", type=float, default=30.0)
    p.add_argument("--tag", default=os.environ.get("SLURM_JOB_ID", "local"))
    args = p.parse_args()
    import mamba_ssm
    from had_quant import build_model, patch_nano_step
    if args.impl == "nano":
        patch_nano_step()
    variants = ["bf16"] if args.impl == "nano" else ["bf16", "noh", "had"]
    models = {v: build_model(v) for v in variants}
    vocab = models[variants[0]].config.vocab_size
    gen = torch.Generator(device="cuda").manual_seed(0)
    rng = random.Random(0)
    res = {"impl": args.impl, "mamba_ssm": os.path.dirname(mamba_ssm.__file__),
           "gpu": torch.cuda.get_device_name(), "node": os.environ.get("SLURMD_NODENAME", ""),
           "args": vars(args), "batches": {}}
    # time-based warm-up: replay every variant's B=1 graph until warm_seconds have passed,
    # so the first measured trials are not taken while the GPU is still changing state
    warm = {v: capture(models[v], 1, args.prompt, vocab, gen) for v in variants}
    t0, warm_log = time.time(), []
    while time.time() - t0 < args.warm_seconds:
        for v in variants:
            time_graph(warm[v], args.iters, warm_log)
    res["warmup_gpu"] = warm_log[-len(variants):]
    del warm
    for B in [int(b) for b in args.batches.split(",")]:
        graphs = {v: capture(models[v], B, args.prompt, vocab, gen) for v in variants}
        for v in variants:
            for _ in range(args.warmup):
                graphs[v].replay()
        torch.cuda.synchronize()
        samples = {v: [] for v in variants}
        gpu = {v: [] for v in variants}
        for _ in range(args.trials):
            order = variants[:]
            rng.shuffle(order)
            for v in order:
                samples[v].append(time_graph(graphs[v], args.iters, gpu[v]))
        out = {v: stats(samples[v]) | {"gpu": gpu[v]} for v in variants}
        if args.impl == "torch":
            out["had_minus_noh"] = stats([h - n for h, n in zip(samples["had"], samples["noh"])])
        res["batches"][B] = out
        print(B, {k: round(v["median"], 4) for k, v in out.items()}, flush=True)
        del graphs
        torch.cuda.empty_cache()
    if args.impl == "torch":
        res["profile_b1"] = {v: profile_kernels(models[v], 1, args.prompt, vocab, gen) for v in ("noh", "had")}
        print(res["profile_b1"], flush=True)
    path = os.path.join(LOGS, f"bench_{args.impl}_{args.tag}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
