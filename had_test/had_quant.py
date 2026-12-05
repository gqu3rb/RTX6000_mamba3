"""Fused/online Hadamard transforms and INT8 quantization for state-spaces/mamba3-mimo-187m.

Used by check.py (correctness) and bench.py (decode latency). Tap names and which side of
each tap gets a fused (offline, in the weights) or an online (runtime) transform follow the
summary table of note_tex/mamba3_hadamard_fusion (25 taps of taps_need_insert_hadamard.csv).

Variants of build_model():
    "bf16": the PyTorch MIMO model as loaded. No quantization, no transforms.
    "noh" : INT8 weights, and INT8 activations at the 19 taps that need an online unit.
    "fused": "noh" plus only the residual rotation Q (folded into the weights). The tied
            embedding/lm_head table still needs Q undone and redone after the last combo, so the
            two model-level online transforms (resid_final, norm_f_out) stay; no per-combo one does.
    "had" : "noh" plus the fused rotations (folded into the weights) and the online transforms.
The 6 taps whose transforms are all fused (resid_in, u, out, resid_mid, mlp_in, mlp_out)
keep BF16 activations; in "had" they still carry the residual rotation Q.
build_model(..., off=GROUPS keys) removes whole transform groups (both halves) from "had"/"fused".
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from fast_hadamard_transform.fast_hadamard_transform_interface import (
    hadamard_transform, hadamard_transform_12N, hadamard_transform_20N)
from mamba_ssm.utils.tap import tap

MODEL = "state-spaces/mamba3-mimo-187m"
_KERNEL = {1: hadamard_transform, 12: hadamard_transform_12N, 20: hadamard_transform_20N}


def _split(d):
    """d = m * 2^k with m in (1, 12, 20)."""
    for m in (1, 12, 20):
        n = d // m
        if d % m == 0 and n & (n - 1) == 0:
            return m, n
    raise ValueError(f"no Hadamard of size {d} available")


class Had:
    """Orthonormal Hadamard matrix M of size d = m * 2^k. fwd(x) applies M, inv(x) applies M^T
    (x is a row vector on the last axis, so fwd(x) = x @ M.T and inv(x) = x @ M).

    d >= 64: one fast_hadamard_transform kernel for fwd. For m = 1 (Sylvester) M is symmetric
    and inv = fwd. For m = 12/20, M = kron(H_m, H_{2^k}) (asserted in check.py); if H_m is not
    symmetric, inv runs the FWHT over the 2^k axis and then a small H_m multiply over the m
    axis (two kernels). d < 64 (only 24, for ADT): a dense d x d multiply.
    """

    def __init__(self, d, device):
        self.d, (self.m, self.n) = d, _split(d)
        self.scale = d ** -0.5
        self.dense = d < 64
        if self.dense:
            Hm = _base(self.m, device)
            Hn = _sylvester(self.n, device)
            self.M = torch.kron(Hm, Hn)
        else:
            eye = torch.eye(d, device=device, dtype=torch.float32)
            self.M = _KERNEL[self.m](eye, self.scale).T.contiguous()   # kernel(x) = x @ M.T
        self.symmetric = bool(torch.allclose(self.M, self.M.T, atol=1e-6))
        if not self.dense and not self.symmetric:
            # H_m[c', c] = M[c' n, c n] / H_n[0, 0]
            self.Hm = (self.M[::self.n, ::self.n] * self.n ** 0.5).contiguous()

    def fwd(self, x):
        if self.dense:
            return x @ self.M.T.to(x.dtype)
        return _KERNEL[self.m](x.contiguous(), self.scale)

    def inv(self, x):
        if self.dense:
            return x @ self.M.to(x.dtype)
        if self.symmetric:
            return self.fwd(x)
        t = hadamard_transform(x.reshape(*x.shape[:-1], self.m, self.n).contiguous(), self.n ** -0.5)
        return torch.einsum("...cj,cd->...dj", t, self.Hm.to(x.dtype)).reshape(x.shape)


def _sylvester(n, device):
    H = torch.ones(1, 1, device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / n ** 0.5


def _base(m, device):
    """The normalized H_m used by the m-kernel, read off M of size 64 m."""
    if m == 1:
        return torch.ones(1, 1, device=device)
    M = _KERNEL[m](torch.eye(64 * m, device=device), (64 * m) ** -0.5).T
    return (M[::64, ::64] * 8.0).contiguous()


SIZES = (24, 64, 128, 768, 1280, 1536)


def make_hads(device):
    return {d: Had(d, device) for d in SIZES}


def quant_int8(t):
    """Symmetric INT8 with one scale per token: absmax over every axis after (batch, seq)."""
    tf = t.float()
    s = tf.flatten(2).abs().amax(-1).clamp_min(1e-8) / 127.0          # (b, l)
    s = s.reshape(*s.shape, *([1] * (t.dim() - 2)))
    q = torch.round(tf / s).clamp(-127, 127).to(torch.int8)           # the INT8 tensor
    return (q.float() * s).to(t.dtype)


# name -> (online transform before the quantizer, online transform after it).
# ("fwd", d) applies M_d, ("inv", d) applies M_d^T. The matching fused halves are in fuse_rotations().
SPEC_HAD = {
    # Mamba-3 mixer
    "x": (None, ("inv", 64)),                   # H fused (in_proj rows), online H^T
    "z": (None, ("inv", 64)),
    "B_raw": (None, ("inv", 128)),
    "C_raw": (None, ("inv", 128)),
    "ADT": (("fwd", 24), ("inv", 24)),          # both online
    "C_normed": (("fwd", 128), ("inv", 128)),
    "B_rope": (("fwd", 128), None),             # online H, H^T cancels in C^T B
    "C_rope": (("fwd", 128), None),
    "x_post_mimo": (("fwd", 64), None),         # one pair shared with ssm_mimo_ver_out:
    "ssm_mimo_ver_out": (None, ("inv", 64)),    # the SSM commutes with a per-head H_64
    "z_post_silu": (("fwd", 64), ("inv", 64)),
    "y_mimo_ver_ew_mult": (("fwd", 64), ("inv", 64)),
    "y_pre_outproj": (("fwd", 1536), None),     # online H, H^T fused into out_proj
    # SwiGLU
    "mlp_up": (None, ("fwd", 1280)),            # rows of fc1 get M^T, so the online undo is M
    "mlp_gate": (None, ("fwd", 1280)),
    "mlp_silu": (("fwd", 1280), ("inv", 1280)),
    "mlp_act": (("fwd", 1280), None),           # H^T fused into fc2
    # after the last combo (lm_head stays tied to the embedding)
    "resid_final": (None, ("inv", 768)),        # Q fused upstream, online Q^T before gamma_f
    "norm_f_out": (("fwd", 768), None),         # online Q, Q^T is in the tied table E Q^T
}
# Transform groups: the online taps of one transform, together with its fused half in
# fuse_rotations(). Turning a group off removes both halves, so the model stays equivalent.
GROUPS = {
    "Q": ("resid_final", "norm_f_out"),        # residual rotation: embedding, in_proj/fc1 columns,
                                               # out_proj/fc2 rows, and the RMSNorm gammas folded
    "x": ("x",), "z": ("z",),                  # fused: in_proj z/x rows
    "B_raw": ("B_raw",), "C_raw": ("C_raw",),  # fused: in_proj B/C rows
    "ADT": ("ADT",), "C_normed": ("C_normed",),
    "BC_rope": ("B_rope", "C_rope"),           # cancel each other in C^T B
    "ssm": ("x_post_mimo", "ssm_mimo_ver_out"),  # one pair around the SSM
    "z_post_silu": ("z_post_silu",), "y_mimo_ver_ew_mult": ("y_mimo_ver_ew_mult",),
    "y_pre_outproj": ("y_pre_outproj",),       # fused: out_proj columns
    "mlp_up": ("mlp_up",), "mlp_gate": ("mlp_gate",),   # fused: fc1 rows
    "mlp_silu": ("mlp_silu",),
    "mlp_act": ("mlp_act",),                   # fused: fc2 columns
}
GROUP_OF = {name: g for g, names in GROUPS.items() for name in names}
assert set(GROUP_OF) == set(SPEC_HAD)


def variant_groups(variant, off=()):
    """The transform groups a build_model() variant applies, minus `off`."""
    if set(off) - set(GROUPS):
        raise ValueError(f"unknown transform groups {sorted(set(off) - set(GROUPS))}")
    return {"had": set(GROUPS), "fused": {"Q"}}.get(variant, set()) - set(off)


def spec_for(groups):
    """SPEC_HAD with the online transforms of the groups not in `groups` removed."""
    return {k: SPEC_HAD[k] if GROUP_OF[k] in groups else (None, None) for k in SPEC_HAD}


SPEC_NOH = spec_for(set())
SPEC_FUSED = spec_for({"Q"})


class Online:
    """Hook called at each tap: pre-transform, INT8 quantize (if the tap is in quant), post-transform.
    quant: True (every tap of spec), False (none), or a set of tap names (bench_taps.py).
    The tensor entering the quantizer (after the pre-transform) is passed to tap() under the tap
    name, whether or not this tap quantizes: activation statistics for had_test/act_dist.py."""

    def __init__(self, spec, hads, quant=True):
        self.spec, self.hads = spec, hads
        self.quant = set(spec) if quant is True else set(quant or ())

    def __call__(self, name, t, layer=None):
        if name not in self.spec:
            return t
        pre, post = self.spec[name]
        if pre is not None:
            t = self._apply(pre, t)
        tap(name, t, layer)
        if name in self.quant:
            t = quant_int8(t)
        if post is not None:
            t = self._apply(post, t)
        return t

    def _apply(self, op, t):
        kind, d = op
        return self.hads[d].fwd(t) if kind == "fwd" else self.hads[d].inv(t)


class HookedGatedMLP(nn.Module):
    """mamba_ssm.modules.mlp.GatedMLP with the four SwiGLU taps."""

    def __init__(self, mlp, online, layer=None):
        super().__init__()
        self.fc1, self.fc2, self.activation, self.online = mlp.fc1, mlp.fc2, mlp.activation, online
        self.layer = layer

    def forward(self, x):
        up, gate = self.fc1(x).chunk(2, dim=-1)
        up = self.online("mlp_up", up, self.layer)
        gate = self.online("mlp_gate", gate, self.layer)
        s = self.online("mlp_silu", self.activation(gate), self.layer)
        return self.fc2(self.online("mlp_act", up * s, self.layer))


class HookedFinalNorm(nn.Module):
    """norm_f with the resid_final (input) and norm_f_out (output) taps."""

    def __init__(self, norm, online):
        super().__init__()
        self.norm, self.online = norm, online

    @property
    def weight(self):  # MixerModel.forward reads norm_f.weight.dtype
        return self.norm.weight

    def forward(self, residual):
        r = self.online("resid_final", residual)          # model-level taps: no layer index
        return self.online("norm_f_out", self.norm(r.to(self.norm.weight.dtype)))


class Int8Linear(nn.Module):
    """W8A16: int8 weight + one scale per output row, dequantized at every call."""

    def __init__(self, weight, qweight=None, scale=None):
        super().__init__()
        if qweight is None:
            w = weight.detach().float()
            scale = w.abs().amax(1).clamp_min(1e-8) / 127.0
            qweight = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale.float())

    def dequant(self, dtype):
        return self.qweight.to(dtype) * self.scale.to(dtype)[:, None]

    def forward(self, x):
        return F.linear(x, self.dequant(x.dtype))


class Int8Embedding(nn.Module):
    """Embedding lookup on the same int8 table as the tied lm_head."""

    def __init__(self, table: Int8Linear, dtype):
        super().__init__()
        self.table, self.dtype = table, dtype

    def forward(self, ids):
        return self.table.qweight[ids].to(self.dtype) * self.table.scale[ids].to(self.dtype)[..., None]


@torch.no_grad()
def fuse_rotations(model, hads, per_site=True, groups=None):
    """Fold the offline halves of the transforms of `groups` (GROUPS keys) into the weights
    (fp32, before quantizing). groups=None: every group, or with per_site=False only the residual
    rotation Q and the RMSNorm gammas ("fused" variant)."""
    if groups is None:
        groups = set(GROUPS) if per_site else {"Q"}
    on = groups.__contains__
    Q = hads[768].M                              # residual stream r -> Q r
    H64, H128, H1280, H1536 = (hads[d].M for d in (64, 128, 1280, 1536))
    bb = model.backbone
    E = bb.embedding.weight                      # tied with lm_head: logits = (E Q^T)(Q z)
    if on("Q"):
        E.copy_(E @ Q.T)
    for layer in bb.layers:
        mx, mlp = layer.mixer, layer.mlp
        di, ng = mx.d_inner, mx.d_state * mx.num_bc_heads * mx.mimo_rank
        W = mx.in_proj.weight                    # fold gamma of the pre-norm, undo Q
        if on("Q"):
            W.copy_((W * layer.norm.weight.float()[None, :]) @ Q.T)
            layer.norm.weight.fill_(1.0)
        for g, lo in (("z", 0), ("x", di)):      # z, x rows: per-head H_64
            if on(g):
                blk = W[lo:lo + di].view(mx.nheads, mx.headdim, -1)
                blk.copy_(torch.einsum("pq,hqd->hpd", H64, blk))
        for g, lo in (("B_raw", 2 * di), ("C_raw", 2 * di + ng)):   # B, C rows: per-rank H_128
            if on(g):
                blk = W[lo:lo + ng].view(-1, mx.d_state, W.shape[1])
                blk.copy_(torch.einsum("pq,gqd->gpd", H128, blk))
        Wo = mx.out_proj.weight                  # output side: Q; y_pre_outproj: online H_1536
        if on("Q"):
            Wo.copy_(Q @ Wo)
        if on("y_pre_outproj"):
            Wo.copy_(Wo @ H1536.T)
        W1 = mlp.fc1.weight                      # fold gamma of norm2, undo Q
        if on("Q"):
            W1.copy_((W1 * layer.norm2.weight.float()[None, :]) @ Q.T)
            layer.norm2.weight.fill_(1.0)
        hid = W1.shape[0] // 2
        for g, lo in (("mlp_up", 0), ("mlp_gate", hid)):   # up, gate rows: M^T (online undo applies M)
            if on(g):
                W1[lo:lo + hid].copy_(H1280.T @ W1[lo:lo + hid])
        W2 = mlp.fc2.weight                      # output side: Q; mlp_act: online H_1280
        if on("Q"):
            W2.copy_(Q @ W2)
        if on("mlp_act"):
            W2.copy_(W2 @ H1280.T)


@torch.no_grad()
def quantize_weights(model, dtype):
    """INT8 (per output row) for every dense layer: in_proj, out_proj, fc1, fc2, and the tied
    embedding/lm_head table. Element-wise parameters (mimo_*, norms, biases, D) stay as they are."""
    for layer in model.backbone.layers:
        mx, mlp = layer.mixer, layer.mlp
        mx.in_proj, mx.out_proj = Int8Linear(mx.in_proj.weight), Int8Linear(mx.out_proj.weight)
        mlp.fc1, mlp.fc2 = Int8Linear(mlp.fc1.weight), Int8Linear(mlp.fc2.weight)
    table = Int8Linear(model.backbone.embedding.weight)
    model.lm_head = table
    model.backbone.embedding = Int8Embedding(table, dtype)


def install_hooks(model, online):
    bb = model.backbone
    for i, layer in enumerate(bb.layers):
        layer.mixer.online = online
        layer.mlp = HookedGatedMLP(layer.mlp, online, layer=i)
    bb.norm_f = HookedFinalNorm(bb.norm_f, online)


def patch_nano_step():
    """nano's Mamba3.step() expects u of shape (b, d_model), but Block passes (b, 1, d_model)
    during decode. Squeeze/unsqueeze around it; a no-op for the PyTorch MIMO, which takes both."""
    from mamba_ssm.modules.mamba3 import Mamba3
    if getattr(Mamba3, "_had_test_patched", False):
        return
    orig = Mamba3.step

    def step(self, u, *states, **kwargs):
        if u.dim() == 3:
            out, *rest = orig(self, u.squeeze(1), *states, **kwargs)
            return (out.unsqueeze(1), *rest)
        return orig(self, u, *states, **kwargs)

    Mamba3.step, Mamba3._had_test_patched = step, True


# Mixer parameters that Mamba3.__init__ creates in fp32 whatever the factory dtype, so
# from_pretrained(dtype=bf16) keeps them fp32 (nano's MIMO kernel requires fp32 biases).
_FP32_PARAMS = {"dt_bias", "B_bias", "C_bias", "mimo_x", "mimo_z", "mimo_o", "D",
                "B_norm.weight", "C_norm.weight"}


def _to_dtype(model, dtype):
    """model.to(dtype), except the parameters above, which stay fp32 as in from_pretrained."""
    keep = {n: p.detach().clone() for n, p in model.named_parameters()
            if ".mixer." in n and n.split(".mixer.")[-1] in _FP32_PARAMS}
    model.to(dtype)
    for n, p in model.named_parameters():
        if n in keep:
            p.data = keep[n]
    return model


def build_model(variant, device="cuda", dtype=torch.bfloat16, quant=True, model=MODEL, off=()):
    """variant in ("bf16", "noh", "fused", "had"). quant=False keeps fp weights and activations
    (only the transforms remain), which check.py uses for the equivalence test.
    model: HF name or a local folder (e.g. mamba3_training/export_hf.py output).
    off: GROUPS keys whose transforms (fused and online halves) are left out of "had"/"fused"."""
    from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
    groups = variant_groups(variant, off)
    if variant == "bf16":                        # exactly how lm-eval / generation load it
        return MambaLMHeadModel.from_pretrained(model, device=device, dtype=dtype).eval()
    model = MambaLMHeadModel.from_pretrained(model, device=device, dtype=torch.float32).eval()
    hads = make_hads(device)
    if groups:                                   # in fp32, before any rounding
        fuse_rotations(model, hads, groups=groups)
    install_hooks(model, Online(spec_for(groups), hads, quant))
    if quant:
        quantize_weights(model, dtype)           # after install_hooks: swaps fc1/fc2 of the hooked MLP
    return _to_dtype(model, dtype)
