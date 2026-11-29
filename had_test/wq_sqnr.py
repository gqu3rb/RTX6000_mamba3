"""Weight-only fake-quant SQNR of each row of slide 13, per layer, on the 187M checkpoint, with and
without a Hadamard of the sizes used in had_quant.py. SQNR = 10 log10(|W|^2 / |W - Q(W)|^2). CPU only.
    python wq_sqnr.py <path to pytorch_model.bin>   (output: logs/wq_sqnr.txt)"""
import math, sys, torch
import torch.nn.functional as F

CKPT = sys.argv[1]
sd = torch.load(CKPT, map_location="cpu")
sd = {k: v.float() for k, v in sd.items()}
L, D_MODEL, D_IN, H, R, N, P, FF = 12, 768, 1536, 24, 4, 128, 64, 1280


def q(w, bits, axis_shape, asym=False):
    """Fake-quant w reshaped to (-1, n): one scale (and zero point) per row of that view."""
    v = w.reshape(axis_shape)
    if asym:
        lo, hi = v.amin(-1, keepdim=True), v.amax(-1, keepdim=True)
        s = ((hi - lo) / (2 ** bits - 1)).clamp_min(1e-12)
        z = torch.round(-lo / s)
        out = (torch.clamp(torch.round(v / s) + z, 0, 2 ** bits - 1) - z) * s
    else:
        m = 2 ** (bits - 1) - 1
        s = (v.abs().amax(-1, keepdim=True) / m).clamp_min(1e-12)
        out = torch.clamp(torch.round(v / s), -m, m) * s
    return out.reshape(w.shape)


def sqnr(w, wq):
    return 10 * math.log10(float((w ** 2).sum()) / max(float(((w - wq) ** 2).sum()), 1e-30))


# --- Hadamard matrices of the sizes used in had_quant (same sizes, not bit-identical) ---
def sylvester(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


def paley(qq):  # Paley I, qq prime, qq % 4 == 3 -> order qq + 1
    chi = lambda a: 0 if a % qq == 0 else (1 if pow(a, (qq - 1) // 2, qq) == 1 else -1)
    S = torch.zeros(qq + 1, qq + 1)
    S[0, 1:] = 1
    S[1:, 0] = -1
    for i in range(qq):
        for j in range(qq):
            S[i + 1, j + 1] = chi(j - i)
    return torch.eye(qq + 1) + S


def M(d):
    for a, base in ((12, paley(11)), (20, paley(19)), (24, torch.kron(paley(11), sylvester(2)))):
        if d % a == 0 and (d // a) & (d // a - 1) == 0 and d // a > 1:
            h = torch.kron(base, sylvester(d // a))
            break
    else:
        h = sylvester(d)
    h = h / math.sqrt(d)
    assert torch.allclose(h @ h.T, torch.eye(d), atol=1e-5), d
    return h


Q, M64, M128, M1536, M1280 = M(768), M(64), M(128), M(1536), M(1280)

# in_proj row slices: [z, x, B, C, dd_dt, dd_A, trap, angles]
sizes = [("z", D_IN), ("x", D_IN), ("B", N * R), ("C", N * R), ("dd_dt", H), ("dd_A", H),
         ("trap", H), ("angles", 32)]
off, slc = 0, {}
for n, s in sizes:
    slc[n] = slice(off, off + s)
    off += s
assert off == sd["backbone.layers.0.mixer.in_proj.weight"].shape[0]


def blockrot(w, Mb):  # rotate consecutive row blocks of size Mb.shape[0]
    b = Mb.shape[0]
    return (Mb @ w.reshape(-1, b, w.shape[1])).reshape(w.shape)


res = {}  # (name, scheme) -> list over layers


def add(name, scheme, v):
    res.setdefault((name, scheme), []).append(v)


for l in range(L):
    p = f"backbone.layers.{l}."
    Win = sd[p + "mixer.in_proj.weight"]
    g1, g2 = sd[p + "norm.weight"], sd[p + "norm2.weight"]
    Wout, W1, W2 = sd[p + "mixer.out_proj.weight"], sd[p + "mlp.fc1.weight"], sd[p + "mlp.fc2.weight"]
    # fused-Hadamard versions (gamma folded, K-axis Q / M, row rotations of Table 2)
    WinF = Win * g1 @ Q.T
    for n, Mb in (("z", M64), ("x", M64), ("B", M128), ("C", M128)):
        WinF[slc[n]] = blockrot(WinF[slc[n]], Mb)
    W1F = blockrot(W1 * g2 @ Q.T, M1280.T)
    mats = {f"in.{n}": (Win[s], WinF[s]) for n, s in slc.items()}
    mats["out_proj"] = (Wout, Q @ Wout @ M1536.T)
    mats["fc1"] = (W1, W1F)
    mats["fc2"] = (W2, Q @ W2 @ M1280.T)
    for n, (w, wf) in mats.items():
        for tag, ww in (("raw", w), ("FH", wf)):
            for bits in (4, 8):
                add(n, f"{tag} INT{bits} g128", sqnr(ww, q(ww, bits, (-1, 128))))
                add(n, f"{tag} INT{bits} row", sqnr(ww, q(ww, bits, (ww.shape[0], -1))))
                add(n, f"{tag} INT{bits} tensor", sqnr(ww, q(ww, bits, (1, -1))))
    # element-wise parameters
    for n in ("mimo_x", "mimo_z", "mimo_o"):
        w = sd[p + "mixer." + n]                       # (H, R, P)
        for bits in (4, 8):
            add(n, f"INT{bits} per-head", sqnr(w, q(w, bits, (H, -1))))
            add(n, f"INT{bits} per-tensor", sqnr(w, q(w, bits, (1, -1))))
    for n in ("B_bias", "C_bias"):
        w = sd[p + "mixer." + n]                       # (H, R, N)
        for bits in (4, 8):
            add(n, f"INT{bits} asym tensor", sqnr(w, q(w, bits, (1, -1), asym=True)))
            add(n, f"INT{bits} sym per-head", sqnr(w, q(w, bits, (H, -1))))
    for n, key in (("B_norm", "mixer.B_norm.weight"), ("C_norm", "mixer.C_norm.weight"),
                   ("D", "mixer.D"), ("norm", "norm.weight"), ("norm2", "norm2.weight")):
        w = sd[p + key]
        for bits in (4, 8):
            add(n, f"INT{bits} asym tensor", sqnr(w, q(w, bits, (1, -1), asym=True)))
    b = sd[p + "mixer.dt_bias"]
    for bits in (4, 8):
        bq = q(b, bits, (1, -1))
        add("dt_bias", f"INT{bits} sym tensor", sqnr(b, bq))
        add("dt_bias", f"INT{bits} sym tensor: max |dt_q/dt - 1| %",
            100 * float((F.softplus(bq) / F.softplus(b) - 1).abs().max()))
        bq = q(b, bits, (1, -1), asym=True)
        add("dt_bias", f"INT{bits} asym tensor: max |dt_q/dt - 1| %",
            100 * float((F.softplus(bq) / F.softplus(b) - 1).abs().max()))

print(f"{'param':<12}{'scheme':<44}{'min':>8}{'mean':>8}{'max':>8}   (SQNR dB over 12 layers)")
for (n, s), v in res.items():
    print(f"{n:<12}{s:<44}{min(v):8.1f}{sum(v)/len(v):8.1f}{max(v):8.1f}")
