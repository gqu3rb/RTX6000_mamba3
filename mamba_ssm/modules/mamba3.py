# # Copyright (c) 2026, Dao AI Lab, Goombalab.

# import math
# from einops import rearrange, repeat

# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated

# try:
#     from mamba_ssm.ops.tilelang.mamba3.mamba3_mimo import mamba3_mimo as mamba3_mimo_combined
# except ImportError:
#     mamba3_mimo_combined = None

# from mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import mamba3_siso_combined

# from mamba_ssm.ops.triton.mamba3.mamba3_mimo_rotary_step import apply_rotary_qk_inference_fwd

# try:
#     from mamba_ssm.ops.cute.mamba3.mamba3_step_fn import mamba3_step_fn
# except ImportError:    
#     mamba3_step_fn = None

# class Mamba3(nn.Module):
#     def __init__(
#         self,
#         d_model,
#         d_state=128,
#         expand=2,
#         headdim=64,
#         ngroups=1,
#         # ----------------------------------------
#         # Mamba-3 configs
#         rope_fraction=0.5,
#         dt_min=0.001,
#         dt_max=0.1,
#         dt_init_floor=1e-4,
#         A_floor=1e-4,
#         is_outproj_norm=False,
#         is_mimo=False,
#         mimo_rank=4,
#         #-------------------------------------------
#         # Fused kernel and sharding options
#         chunk_size=64, # Recommended: 64 for SISO, 64/mimo_rank for MIMO
#         dropout=0.0,  # Just to absorb the kwarg
#         layer_idx=None,  # Absorb kwarg for general module
#         n_layer=None,  # Absorb kwarg for general module
#         device=None,
#         dtype=None,
#         **kwargs,
#     ):
#         factory_kwargs = {"device": device, "dtype": dtype}
#         super().__init__()
#         self.d_model = d_model
#         self.d_state = d_state
#         self.expand = expand
#         self.headdim = headdim
#         self.chunk_size = chunk_size
#         self.layer_idx = layer_idx
#         self.A_floor = A_floor
#         self.is_outproj_norm=is_outproj_norm
#         self.is_mimo = is_mimo
#         self.mimo_rank = mimo_rank
#         if not self.is_mimo:
#             self.mimo_rank = 1
#         else:
#             assert mamba3_mimo_combined is not None, "Fails to import Mamba-3 MIMO kernels. Please ensure you installed the necessary dependencies, such as TileLang."

#         self.d_inner = int(self.expand * self.d_model)
#         assert self.d_inner % self.headdim == 0
#         self.nheads = self.d_inner // self.headdim
#         self.num_bc_heads = ngroups
        
#         # RoPE flags
#         assert rope_fraction in [0.5, 1.0]
#         self.rotary_dim_divisor = int(2/rope_fraction)
#         self.split_tensor_size = int(d_state * rope_fraction)
#         if self.split_tensor_size % 2 != 0:
#             self.split_tensor_size -= 1
#         self.num_rope_angles = self.split_tensor_size // 2
#         assert self.num_rope_angles > 0

#         # Order: [z, x, B, C, dd_dt, dd_A, trap, angle]
#         d_in_proj = 2 * self.d_inner + 2 * self.d_state * self.num_bc_heads * self.mimo_rank + 3 * self.nheads + self.num_rope_angles
#         self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=False, **factory_kwargs)

#         # dt_bias parameterization        
#         _dt = torch.exp(
#             torch.rand(self.nheads, device=device, dtype=torch.float32) * (math.log(dt_max) - math.log(dt_min))
#             + math.log(dt_min)
#         )
#         _dt = torch.clamp(_dt, min=dt_init_floor)
#         _dt_bias = _dt + torch.log(-torch.expm1(-_dt))
#         self.dt_bias = nn.Parameter(_dt_bias, requires_grad=True)
#         self.dt_bias._no_weight_decay = True
        
#         # B and C biases
#         self.B_bias = nn.Parameter(1+torch.zeros((self.nheads, self.mimo_rank, self.d_state), dtype=torch.float32, device=device), requires_grad=True)
#         self.C_bias = nn.Parameter(1+torch.zeros((self.nheads, self.mimo_rank, self.d_state), dtype=torch.float32, device=device), requires_grad=True)
                                                       
#         # RMS Norm for B and C
#         assert RMSNormGated is not None
#         self.B_norm = RMSNormGated(self.d_state, eps=1e-5, **factory_kwargs)
#         self.C_norm = RMSNormGated(self.d_state, eps=1e-5, **factory_kwargs)

#         if self.is_mimo:
#             # Initialize up/down MIMO projection (for x and z)
#             mimo_x_init_weights = torch.ones(self.nheads, self.mimo_rank, self.headdim, device=device) / self.mimo_rank
#             mimo_z_init_weights = torch.ones(self.nheads, self.mimo_rank, self.headdim, device=device)
#             mimo_o_init_weights = torch.ones(self.nheads, self.mimo_rank, self.headdim, device=device) / self.mimo_rank

#             self.mimo_x = nn.Parameter(mimo_x_init_weights, requires_grad=True)
#             self.mimo_z = nn.Parameter(mimo_z_init_weights, requires_grad=True)
#             self.mimo_o = nn.Parameter(mimo_o_init_weights, requires_grad=True)
    
#         # D "skip" parameter
#         self.D = nn.Parameter(torch.ones(self.nheads, device=device))
#         self.D._no_weight_decay = True

#         if self.is_outproj_norm:
#             self.norm = RMSNormGated(
#                 self.d_inner,
#                 eps=1e-5,
#                 norm_before_gate=True,
#                 group_size=self.headdim,
#                 **factory_kwargs
#             )

#         # Output projection
#         self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False, **factory_kwargs)


#     def forward(self, u, seq_idx=None, cu_seqlens=None, inference_params=None):
#         """
#         u: (batch, seqlen, hidden_dim)
#         Returns: same shape as u
#         """
#         batch, seqlen, dim = u.shape

#         angle_dt_state, ssm_state, k_state, v_state  = None, None, None, None
#         if inference_params is not None:
#             inference_batch = cu_seqlens.shape[0] - 1 if cu_seqlens is not None else batch
#             angle_dt_state, ssm_state, k_state, v_state = self._get_states_from_cache(inference_params, inference_batch)
#             if inference_params.seqlen_offset > 0:
#                 out, _, _, _, _ = self.step(u, angle_dt_state, ssm_state, k_state, v_state)
#                 return out

#         # Apply in_proj
#         zxBCdtAtrap = self.in_proj(u)
#         z, x, B, C, dd_dt, dd_A, trap, angles = torch.split(
#             zxBCdtAtrap,
#             [
#                 self.d_inner, self.d_inner, 
#                 self.d_state * self.num_bc_heads * self.mimo_rank,
#                 self.d_state * self.num_bc_heads * self.mimo_rank,
#                 self.nheads, self.nheads, self.nheads, 
#                 self.num_rope_angles
#             ],
#             dim=-1)
#         z = rearrange(z, "b l (h p) -> b l h p", p=self.headdim)
#         x = rearrange(x, "b l (h p) -> b l h p", p=self.headdim)
#         B = rearrange(B, "b l (r g n) -> b l r g n", r=self.mimo_rank, g=self.num_bc_heads)
#         C = rearrange(C, "b l (r g n) -> b l r g n", r=self.mimo_rank, g=self.num_bc_heads)
#         trap = rearrange(trap, "b l h -> b h l")

#         # Compute ADT, DT
#         _A = -F.softplus(dd_A.to(torch.float32)) # (B, L, N)
#         _A = torch.clamp(_A, max=-self.A_floor)            
#         DT = F.softplus(dd_dt + self.dt_bias) # (B, L, N)
#         ADT = _A * DT
#         DT = rearrange(DT, "b l n -> b n l")
#         ADT = rearrange(ADT, "b l n -> b n l")

#         # Compute angle — cast to float32 as required by the MIMO/SISO kernels
#         angles = angles.unsqueeze(-2).expand(-1, -1, self.nheads, -1).to(torch.float32) # (B, L, N, S)

#         # Apply RMS Norm on B and C
#         B = self.B_norm(B)
#         C = self.C_norm(C)
        
#         # Apply Mamba-3 kernel
#         if self.is_mimo:
#             y = mamba3_mimo_combined(
#                 Q=C,
#                 K=B,
#                 V=x,
#                 ADT=ADT,
#                 DT=DT,
#                 Trap=trap,
#                 Q_bias=self.C_bias,
#                 K_bias=self.B_bias,
#                 MIMO_V=self.mimo_x,
#                 MIMO_Z=self.mimo_z,
#                 MIMO_Out=self.mimo_o if not self.is_outproj_norm else None,
#                 Angles=angles,
#                 D=self.D,
#                 Z=z if not self.is_outproj_norm else None,
#                 chunk_size=self.chunk_size,
#                 rotary_dim_divisor=self.rotary_dim_divisor,
#                 dtype=x.dtype,
#                 return_state=ssm_state is not None,
#                 cu_seqlens=cu_seqlens,
#             )
#             if ssm_state is not None:
#                 y, last_angle, last_state, last_k, last_v, *rest = y
#                 angle_dt_state.copy_(last_angle)
#                 ssm_state.copy_(last_state)
#                 k_state.copy_(last_k)
#                 v_state.copy_(last_v)
#             if self.is_outproj_norm:
#                 z = torch.einsum("blhp,hrp->blrhp", z.float(), self.mimo_z)
#                 z = rearrange(z, "b l r h p -> b l r (h p)")
#                 y = rearrange(y, "b l r h p -> b l r (h p)").float()
#                 y = self.norm(y, z)
#                 y = rearrange(y, "b l r (h p) -> b l r h p", p=self.headdim)
#                 y = torch.einsum("blrhp,hrp->blhp", y, self.mimo_o)
#             y = rearrange(y, "b l h p -> b l (h p)")
#         else:
#             y = mamba3_siso_combined(
#                 Q=C.squeeze(2),
#                 K=B.squeeze(2),
#                 V=x,
#                 ADT=ADT,
#                 DT=DT,
#                 Trap=trap,
#                 Q_bias=self.C_bias.squeeze(1),
#                 K_bias=self.B_bias.squeeze(1),
#                 Angles=angles,
#                 D=self.D,
#                 Z=z if not self.is_outproj_norm else None,
#                 chunk_size=self.chunk_size,
#                 Input_States=None,
#                 return_final_states=ssm_state is not None,
#                 cu_seqlens=cu_seqlens,
#             )
#             if ssm_state is not None:
#                 y, last_angle, last_state, last_k, last_v, *rest = y
#                 angle_dt_state.copy_(last_angle)
#                 ssm_state.copy_(last_state)
#                 k_state.copy_(last_k.unsqueeze(1))
#                 v_state.copy_(last_v)
#             y = rearrange(y, "b l h p -> b l (h p)")
#             if self.is_outproj_norm:
#                 z = rearrange(z, "b l h p -> b l (h p)")
#                 y = self.norm(y, z)
        
#         out = self.out_proj(y.to(x.dtype))
#         return out
    

#     def _preprocess(self, A_proj, dd_dt, B, C, x, z, trap_proj, angle_proj):
#         _A = -F.softplus(A_proj.to(torch.float32))
#         _A = torch.clamp(_A, max=-self.A_floor)
#         DT = F.softplus(dd_dt + self.dt_bias)
#         trap = torch.sigmoid(trap_proj)

#         rank = self.mimo_rank if self.is_mimo else 1
#         B = rearrange(B, "b (r g s) -> b r g s", g=self.num_bc_heads, r=rank)
#         C = rearrange(C, "b (r g s) -> b r g s", g=self.num_bc_heads, r=rank)

#         B = self.B_norm(B)
#         C = self.C_norm(C)

#         B = B.expand(-1, -1, self.nheads, -1) # (B, R, N, S)
#         C = C.expand(-1, -1, self.nheads, -1) # (B, R, N, S)
    
#         x = rearrange(x, "b (h p) -> b h p", p=self.headdim)
#         z = rearrange(z, "b (h p) -> b h p", p=self.headdim)

#         angles = angle_proj.unsqueeze(-2).expand(-1, self.nheads, -1)

#         return DT, B, C, x, z, trap, _A, angles

#     def _postprocess(self, y, outpj, z, zpj, headdim):
#         # y: (batch, R, H, D) — apply mimo_z to z, then norm, then mimo_o
#         z_r = torch.einsum("bhp,rhp->brhp", z.float(), zpj)  # (batch, R, H, D)
#         z_r = rearrange(z_r, "b r h p -> b r (h p)")
#         y = rearrange(y, "b r h p -> b r (h p)").float()
#         y = self.norm(y, z_r)
#         y = rearrange(y, "b r (h p) -> b r h p", p=headdim)
#         y = torch.einsum("brhp,rhp->bhp", y, outpj)  # (batch, H, D)
#         return y

#     def step(self, u, angle_state, ssm_state, k_state, v_state, **kwargs):
#         """
#         Decode function using CuteDSL kernel from mamba3_step_fn.py.
#         Also modify the state vars in-place for the next step.

#         NOTE: Only tested on H100. Compatibility with other hardware
#         will be made available in the future.

#         Args:
#             u: (batch, d_model)
#             angle_state: (batch, nheads, num_rope_angles)
#             ssm_state: (batch, nheads, headdim, d_state)
#             k_state: (batch, R, nheads, d_state), where R = mimo_rank (R=1 if not MIMO)
#             v_state: (batch, nheads, headdim)
#             **kwargs: ignored
#         Returns:
#             out: (batch, d_model)
#             nxt_angle_state: (batch, nheads, num_rope_angles)
#             state_out: (batch, nheads, headdim, d_state)
#             nxt_k_state: (batch, R, nheads, d_state), where R = mimo_rank (R=1 if not MIMO)
#             nxt_v_state: (batch, nheads, headdim)
#         """
#         assert mamba3_step_fn is not None, "Cute Mamba-3 step function is not available. Please ensure you installed the necessary dependencies, such as nvidia-cutlass-dsl and quack-kernels."

#         # in_proj
#         zxBCdt = self.in_proj(u)
#         z, x, B, C, dd_dt, dd_A, trap, angles = torch.split(
#             zxBCdt,
#             [
#                 self.d_inner,
#                 self.d_inner,
#                 self.d_state * self.num_bc_heads * self.mimo_rank,
#                 self.d_state * self.num_bc_heads * self.mimo_rank,
#                 self.nheads,
#                 self.nheads,
#                 self.nheads,
#                 self.num_rope_angles,
#             ],
#             dim=-1)

#         DT, B, C, x, z, trap, A, angles = self._preprocess(
#             dd_A, dd_dt, B, C, x, z, trap, angles)

#         bias_q = rearrange(self.C_bias, "h r n -> r h n")
#         bias_k = rearrange(self.B_bias, "h r n -> r h n")

#         # NOTE: MIMO calls the Tilelang kernel, 
#         # which permute the blockwise rotation matrix so that
#         # the i-th entry is paired with the i+N//2-th entry:
#         rotate_pairwise = not self.is_mimo
#         C, B, nxt_angle_state = apply_rotary_qk_inference_fwd(
#             q=C, k=B, angle_state=angle_state, 
#             angle_proj=angles, dt=DT, bias_q=bias_q, bias_k=bias_k, 
#             conjugate=False, inplace=False, # NOTE: inplace is incompatible with self.nheads != self.num_bc_heads
#             rotate_pairwise=rotate_pairwise)

#         nxt_v_state = x
#         nxt_k_state = B

#         if self.is_mimo:
#             xpj = rearrange(self.mimo_x, "h r p -> r h p", p=self.headdim).contiguous()
#             zpj = rearrange(self.mimo_z, "h r p -> r h p", p=self.headdim).contiguous()
#             outpj = rearrange(self.mimo_o, "h r p -> r h p", p=self.headdim).contiguous()
#         else:
#             xpj = torch.ones(self.mimo_rank, self.nheads, self.headdim, device=x.device, dtype=x.dtype)
#             zpj = torch.ones(self.mimo_rank, self.nheads, self.headdim, device=z.device, dtype=z.dtype)
#             outpj = torch.ones(self.mimo_rank, self.nheads, self.headdim, device=x.device, dtype=x.dtype)

#         if self.is_outproj_norm:
#             batch = x.shape[0]
#             y = torch.empty(batch, self.mimo_rank, self.nheads, self.headdim, device=x.device, dtype=x.dtype)
#             mamba3_step_fn(
#                 ssm_state,
#                 k_state,
#                 v_state,
#                 A,
#                 B,
#                 C,
#                 self.D,
#                 x,
#                 DT,
#                 trap,
#                 xpj,
#                 outproj=None,
#                 state_out=None, # can be not in place if pass in state_out
#                 out=y,
#                 z=None,
#                 zproj=None,
#                 tile_D=64,
#                 num_warps=4,
#             )
#             y = self._postprocess(y, outpj, z, zpj, self.headdim)
#         else:
#             y = torch.empty_like(x)
#             mamba3_step_fn(
#                 ssm_state,
#                 k_state,
#                 v_state,
#                 A,
#                 B,
#                 C,
#                 self.D,
#                 x,
#                 DT,
#                 trap,
#                 xpj,
#                 outproj=outpj,
#                 state_out=None, # can be not in place if pass in state_out
#                 out=y,
#                 z=z,
#                 zproj=zpj,
#                 tile_D=64,
#                 num_warps=4,
#             )

#         # out_proj
#         out = rearrange(y, "b h p -> b (h p)")
#         out = self.out_proj(out.to(x.dtype))

#         angle_state.copy_(nxt_angle_state)
#         # Uncomment the following if mamba3_step_fn is not in place:
#         # state_out = torch.empty_like(ssm_state)
#         # ssm_state.copy_(state_out) 
#         k_state.copy_(nxt_k_state)
#         v_state.copy_(nxt_v_state)

#         return out, nxt_angle_state, ssm_state, nxt_k_state, nxt_v_state
    
#     def allocate_inference_cache(self, batch_size, max_seqlen, device=None, dtype=None, inplace_state=None, **kwargs):
#         device = self.in_proj.weight.device if device is None else device
#         dtype = self.in_proj.weight.dtype if dtype is None else dtype

#         # RoPE State
#         angle_dt_state = torch.zeros(
#             (batch_size, self.nheads, self.num_rope_angles),
#             device=device,
#             dtype=torch.float32,
#         )

#         # Mamba-3 Combined Kernel States
#         # SSM State
#         ssm_state = torch.zeros(
#             (batch_size, self.nheads, self.headdim, self.d_state),
#             device=device,
#             dtype=torch.float32,
#         )

#         # K (=B) State
#         if self.is_mimo:
#             k_state = torch.zeros(
#                 (batch_size, self.mimo_rank, self.nheads, self.d_state),
#                 device=device,
#                 dtype=dtype,
#             )
#         else:
#             k_state = torch.zeros(
#                 (batch_size, 1, self.nheads, self.d_state),
#                 device=device,
#                 dtype=dtype,
#             )

#         # V (=x) State
#         v_state = torch.zeros(
#             (batch_size, self.nheads, self.headdim),
#             device=device,
#             dtype=dtype,
#         )

#         return (angle_dt_state, ssm_state, k_state, v_state)
    
#     def _get_states_from_cache(self, inference_params, batch_size, initialize_states=False):
#         assert self.layer_idx is not None
#         device = self.in_proj.weight.device
#         dtype = self.in_proj.weight.dtype

#         if self.layer_idx not in inference_params.key_value_memory_dict:
#             angle_dt_state = torch.zeros(
#                 (batch_size, self.nheads, self.num_rope_angles),
#                 device=device,
#                 dtype=torch.float32,
#             )
#             ssm_state = torch.zeros(
#                 (batch_size, self.nheads, self.headdim, self.d_state),
#                 device=device,
#                 dtype=torch.float32,
#             )
#             if self.is_mimo:
#                 k_state = torch.zeros(
#                     (batch_size, self.mimo_rank, self.nheads, self.d_state),
#                     device=device,
#                     dtype=dtype,
#                 )
#             else:
#                 k_state = torch.zeros(
#                     (batch_size, 1, self.nheads, self.d_state),
#                     device=device,
#                     dtype=dtype,
#                 )
#             v_state = torch.zeros(
#                 (batch_size, self.nheads, self.headdim),
#                 device=device,
#                 dtype=dtype,
#             )
#             inference_params.key_value_memory_dict[self.layer_idx] = (angle_dt_state, ssm_state, k_state, v_state)
#         else:
#             angle_dt_state, ssm_state, k_state, v_state = inference_params.key_value_memory_dict[self.layer_idx]
#             # TODO: What if batch size changes between generation, and we reuse the same states?
#             if initialize_states:
#                 angle_dt_state.zero_()
#                 ssm_state.zero_()
#                 k_state.zero_()
#                 v_state.zero_()
#         return angle_dt_state, ssm_state, k_state, v_state
# Copyright (c) 2026, Dao AI Lab, Goombalab.
# Pure PyTorch Version (Triton-Free Golden Model for Hardware Verification)
# Copyright (c) 2026, Dao AI Lab, Goombalab.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from mamba_ssm.utils.tap import tap, is_active as tap_is_active


def heavy_tail_activation(x: torch.Tensor) -> torch.Tensor:
    """Same as `nano`: f(x) = 1 + x for x >= 0, 1 / (1 - x) for x < 0 (data-dependent A)."""
    return x.clamp_min(0) + torch.reciprocal(1 - x.clamp_max(0))


class RMSNormPyTorch(nn.Module):
    def __init__(self, d_model, eps=1e-5, device=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device))

    def forward(self, x, z=None):
        norm_x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        out = norm_x * self.weight
        if z is not None:
            out = out * F.silu(z)
        return out

class Mamba3(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=128,
        expand=2,
        headdim=64,
        ngroups=1,
        rope_fraction=0.5,
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        A_floor=1e-4,
        is_outproj_norm=False,
        is_mimo=False,
        mimo_rank=4,
        layer_idx=None,
        device=None,
        dtype=None,
        **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.layer_idx = layer_idx  # key of this layer's states in inference_params
        # Hook for the Hadamard/quantization experiment (had_test/): a callable
        # (name, tensor) -> tensor applied at each tap of the MIMO path. None = identity.
        self.online = None
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.headdim = headdim
        self.A_floor = A_floor
        self.is_outproj_norm = is_outproj_norm
        self.is_mimo = is_mimo
        self.mimo_rank = mimo_rank if is_mimo else 1

        self.d_inner = int(self.expand * self.d_model)
        assert self.d_inner % self.headdim == 0
        self.nheads = self.d_inner // self.headdim
        self.num_bc_heads = ngroups
        
        assert rope_fraction in [0.5, 1.0]
        self.split_tensor_size = int(d_state * rope_fraction)
        if self.split_tensor_size % 2 != 0:
            self.split_tensor_size -= 1
        self.num_rope_angles = self.split_tensor_size // 2

        d_in_proj = 2 * self.d_inner + 2 * self.d_state * self.num_bc_heads * self.mimo_rank + 3 * self.nheads + self.num_rope_angles
        self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=False, **factory_kwargs)

        _dt = torch.exp(
            torch.rand(self.nheads, device=device, dtype=torch.float32) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        _dt = torch.clamp(_dt, min=dt_init_floor)
        _dt_bias = _dt + torch.log(-torch.expm1(-_dt))
        self.dt_bias = nn.Parameter(_dt_bias, requires_grad=True)
        
        self.B_bias = nn.Parameter(1 + torch.zeros((self.nheads, self.mimo_rank, self.d_state), dtype=torch.float32, device=device))
        self.C_bias = nn.Parameter(1 + torch.zeros((self.nheads, self.mimo_rank, self.d_state), dtype=torch.float32, device=device))
                                                       
        self.B_norm = RMSNormPyTorch(self.d_state, eps=1e-5, device=device)
        self.C_norm = RMSNormPyTorch(self.d_state, eps=1e-5, device=device)

        if self.is_mimo:
            self.mimo_x = nn.Parameter(torch.ones(self.nheads, self.mimo_rank, self.headdim, device=device) / self.mimo_rank)
            self.mimo_z = nn.Parameter(torch.ones(self.nheads, self.mimo_rank, self.headdim, device=device))
            self.mimo_o = nn.Parameter(torch.ones(self.nheads, self.mimo_rank, self.headdim, device=device) / self.mimo_rank)
    
        self.D = nn.Parameter(torch.ones(self.nheads, device=device))

        if self.is_outproj_norm:
            self.norm = RMSNormPyTorch(self.d_inner, eps=1e-5, device=device)

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False, **factory_kwargs)

    def _apply_rope_pytorch(self, x, angles):
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        
        x_rot = x[..., :self.split_tensor_size]
        x_pass = x[..., self.split_tensor_size:]
        
        x1 = x_rot[..., 0::2]
        x2 = x_rot[..., 1::2]
        
        y1 = x1 * cos - x2 * sin
        y2 = x1 * sin + x2 * cos
        
        x_rotated = torch.zeros_like(x_rot)
        x_rotated[..., 0::2] = y1
        x_rotated[..., 1::2] = y2
        
        return torch.cat([x_rotated, x_pass], dim=-1)

    def forward(self, u, seq_idx=None, cu_seqlens=None, inference_params=None, **kwargs):
        if self.is_mimo:
            # One code path for prefill (L tokens) and decode (L = 1): see _mimo().
            if inference_params is not None:
                states = self._get_states_from_cache(inference_params, u.shape[0])
            else:
                states = self.allocate_inference_cache(u.shape[0], 0, device=u.device)
            return self._mimo(u, *states)

        batch, seqlen, dim = u.shape

        zxBCdtAtrap = self.in_proj(u)
        z, x, B, C, dd_dt, dd_A, trap, angles = torch.split(
            zxBCdtAtrap,
            [
                self.d_inner, self.d_inner, 
                self.d_state * self.num_bc_heads * self.mimo_rank,
                self.d_state * self.num_bc_heads * self.mimo_rank,
                self.nheads, self.nheads, self.nheads, 
                self.num_rope_angles
            ],
            dim=-1
        )
        
        # Tapped before the rearranges below: nano transposes trap/angles at this point,
        # so tapping here keeps both branches on the same (b, l, h) layout.
        tap("dd_dt", dd_dt)
        tap("dd_A", dd_A)
        tap("trap_raw", trap)
        tap("angles_raw", angles)

        z = rearrange(z, "b l (h p) -> b l h p", p=self.headdim)
        x = rearrange(x, "b l (h p) -> b l h p", p=self.headdim)
        B = rearrange(B, "b l (r g n) -> b l r g n", r=self.mimo_rank, g=self.num_bc_heads)
        C = rearrange(C, "b l (r g n) -> b l r g n", r=self.mimo_rank, g=self.num_bc_heads)
        tap("z", z)
        tap("x", x)
        tap("B_raw", B)
        tap("C_raw", C)
        trap = rearrange(trap, "b l h -> b l h")

        _A = -F.softplus(dd_A.to(torch.float32))
        _A = torch.clamp(_A, max=-self.A_floor)
        tap("A", _A)
        DT = F.softplus(dd_dt + self.dt_bias)
        tap("DT", DT)   # nano taps DT here too, before it transposes to (b, n, l)

        # nano's trapezoidal discretization (mamba3_siso_fwd.py:274-289). `trap` was split
        # out of in_proj and then never used; it is the raw logit, sigmoided in the kernel.
        #   gamma = dt * sigmoid(trap)                          -> weights the DIAGONAL (s == t)
        #   scale = gamma + dt[t+1] * (1 - sigmoid(trap[t+1]))  -> weights the STATE  (s <  t)
        # dt_shifted is masked to 0 at the last position (:277), so shifted_gamma vanishes there.
        trap_sig  = torch.sigmoid(trap.float())                  # (b, l, h)
        gamma_all = DT * trap_sig                                # (b, l, h)
        shifted   = torch.zeros_like(gamma_all)
        shifted[:, :-1] = DT[:, 1:] * (1.0 - trap_sig[:, 1:])
        scale_all = gamma_all + shifted                          # (b, l, h)

        angles = angles.unsqueeze(-2).expand(-1, -1, self.nheads, -1).to(torch.float32)
        tap("angles_exp", angles)

        B = self.B_norm(B)
        C = self.C_norm(C)
        tap("B_normed", B)
        tap("C_normed", C)

        y_out = torch.zeros(batch, seqlen, self.mimo_rank, self.nheads, self.headdim, device=x.device, dtype=x.dtype) if self.is_mimo else torch.zeros(batch, seqlen, self.nheads, self.headdim, device=x.device, dtype=x.dtype)
        
        h_state = torch.zeros(batch, self.nheads, self.headdim, self.d_state, device=u.device, dtype=torch.float32)

        # nano accumulates the RoPE phase inside its kernel as
        # cumsum(tanh(angles) * pi * DT) mod 2*pi -- see angle_dt.py:94-108 on `nano` branch.
        # angle_state is the carried phase; angles_cumsum records it for compare.py.
        TWO_PI = 2.0 * math.pi
        angle_state = torch.zeros(
            batch, self.nheads, self.num_rope_angles, device=u.device, dtype=torch.float32
        )
        angles_cumsum = torch.zeros(
            batch, seqlen, self.nheads, self.num_rope_angles,
            device=u.device, dtype=torch.float32,
        )

        for t in range(seqlen):
            x_t = x[:, t]
            dt_t = DT[:, t]
            A_t = _A[:, t]
            B_t = B[:, t]
            C_t = C[:, t]
            angles_t = angles[:, t]
            
            # Accumulate the angle first, then rotate
            # cumsum
            # Related to:
            # angle_dt.py:104 on `nano`
            angle_state = angle_state + torch.tanh(angles_t) * math.pi * dt_t.unsqueeze(-1)
            # Related to:
            # angle_dt.py:108 on `nano`
            angle_state = angle_state - TWO_PI * torch.floor(angle_state / TWO_PI)

            angles_cumsum[:, t] = angle_state

            # broadcast B_t from (b, r, g, n) to (b, r, h, n) and assign it to B_t_aligned
            heads_per_group = self.nheads // self.num_bc_heads
            B_t[:, 0].shape # (b, g, n)
            B_t_aligned = (B_t[:, 0].repeat_interleave(heads_per_group, dim=1) if not self.is_mimo else B_t[:, :, 0, :])
            C_t_aligned = C_t[:, 0].repeat_interleave(heads_per_group, dim=1)

            # add the bias after BC norm (refer to: section 3.4, [Published Version] Mamba3.pdf)
            # and before RoPE (refer to: mamba3_siso_fwd.py:295, 297, 313, 328 of `nano` branch)
            """
            the shape of self.B_bias is (h, r=1, n)
            the shape of self.B_bias.squeeze(1) is (h, n)
            self.B_bias.squeeze(1) is brocasted to (b, 1, r=1, h, n) automatically by PyTorch, 
            and is added to B_t_aligned
            """
            B_t_aligned = B_t_aligned + self.B_bias.squeeze(1)
            C_t_aligned = C_t_aligned + self.C_bias.squeeze(1)

            B_t_aligned = self._apply_rope_pytorch(B_t_aligned, angle_state)
            C_t_aligned = self._apply_rope_pytorch(C_t_aligned, angle_state)
            
            dt_t_exp = dt_t.unsqueeze(-1).unsqueeze(-1)
            A_t_exp = A_t.unsqueeze(-1).unsqueeze(-1)
            A_bar = torch.exp(A_t_exp * dt_t_exp)
            
            if not self.is_mimo:
                gamma_exp = gamma_all[:, t].unsqueeze(-1).unsqueeze(-1)   # (b, h, 1, 1)
                scale_exp = scale_all[:, t].unsqueeze(-1).unsqueeze(-1)

                h_decayed = h_state * A_bar
                cur = x_t.unsqueeze(-1) * B_t_aligned.unsqueeze(2)        # (b,h,p,n), unweighted
                # y_t sees only gamma of the current step (nano's qk_dot * gamma),
                # but the state carries scale forward (nano's k_pre_block *= scale).
                y_t = torch.sum((h_decayed + cur * gamma_exp) * C_t_aligned.unsqueeze(2), dim=-1)
                y_t = y_t + x_t * self.D.unsqueeze(0).unsqueeze(-1)
                y_out[:, t, :, :] = y_t

                h_state = h_decayed + cur * scale_exp
            else:
                # MIMO logic expansion for golden model
                # Simplification: processing first rank for hardware verification reference
                update = (x_t.unsqueeze(-1) * dt_t_exp) * B_t[:, 0, 0, :].view(batch, self.nheads, 1, -1)
                h_state = h_state * A_bar + update
                y_t = torch.sum(h_state * C_t[:, 0, 0, :].view(batch, self.nheads, 1, -1), dim=-1)
                y_t = y_t + x_t * self.D.unsqueeze(0).unsqueeze(-1)
                y_out[:, t, 0, :, :] = y_t

        tap("angles_cumsum", angles_cumsum)

        if self.is_mimo:
            if self.is_outproj_norm:
                z_r = torch.einsum("blhp,hrp->blrhp", z.float(), self.mimo_z)
                z_r = rearrange(z_r, "b l r h p -> b l r (h p)")
                y_out = rearrange(y_out, "b l r h p -> b l r (h p)").float()
                y_out = self.norm(y_out, z_r)
                y_out = rearrange(y_out, "b l r (h p) -> b l r h p", p=self.headdim)
                y_out = torch.einsum("blrhp,hrp->blhp", y_out, self.mimo_o)
            y_out = rearrange(y_out, "b l h p -> b l (h p)")
        else:
            # nano passes Z=z into the SISO kernel (mamba3.py:249 on `nano`), and the kernel
            # applies acc_o = acc_o * silu(z) in fp32 AFTER the D-skip is added
            # (mamba3_siso_fwd.py:403 adds D, then :411-412 gates)
            if not self.is_outproj_norm:
                y_out = y_out * F.silu(z.float())
            y_out = rearrange(y_out, "b l h p -> b l (h p)")
            if self.is_outproj_norm:
                z = rearrange(z, "b l h p -> b l (h p)")
                y_out = self.norm(y_out, z)
        
        tap("y_pre_outproj", y_out)
        out = self.out_proj(y_out.to(u.dtype))
        tap("out", out)
        return out

    # ------------------------------------------------------------------------------
    # MIMO path (pure PyTorch). The math follows nano's kernels:
    #   recurrence: selective_state_update_fused_ref_v2() in ops/cute/mamba3/mamba3_step_fn.py
    #   RoPE: apply_rotary_qk_inference_reference(rotate_pairwise=False) in
    #         ops/triton/mamba3/mamba3_mimo_rotary_step.py (pairs (i, i + N/2), i < S)
    # Prefill runs the same per-token recurrence in a Python loop: slow, but one code path.
    # ------------------------------------------------------------------------------
    def _q(self, name, t):
        """Apply the experiment hook at tap `name` (identity when self.online is None)."""
        return t if self.online is None else self.online(name, t, layer=self.layer_idx)

    def _rope_halved(self, v, theta):
        """v: (b, l, r, h, N); theta: (b, l, h, S). Rotate pairs (i, i + N/2) for i < S."""
        S, half = self.num_rope_angles, self.d_state // 2
        cos, sin = torch.cos(theta).unsqueeze(2), torch.sin(theta).unsqueeze(2)
        lo, hi = v[..., :S], v[..., half:half + S]
        return torch.cat([lo * cos - hi * sin, v[..., S:half],
                          lo * sin + hi * cos, v[..., half + S:]], dim=-1)

    def _mimo(self, u, angle_state, ssm_state, k_state, v_state):
        """u: (b, l, d_model). Updates the four states in place; returns (b, l, d_model).

        Per head, with alpha = exp(A dt), beta = (1 - lam) dt alpha, gamma = lam dt:
            h_t    = alpha h_{t-1} + sum_r gamma X_t[r] B_t[r]^T + sum_r beta X_{t-1}[r] B_{t-1}[r]^T
            Y_t[r] = h_t C_t[r] + D X_t[r]
        where X[r] = x * mimo_x[r] (x_post_mimo); k_state/v_state carry B_{t-1}, X_{t-1}.
        """
        R, H, P, G = self.mimo_rank, self.nheads, self.headdim, self.num_bc_heads
        L, lyr = u.shape[1], self.layer_idx
        # tap(name, t, layer) only observes (had_test/act_dist.py) and returns t unchanged, so
        # every value below is computed exactly as without it.
        tap("u", u, lyr)
        z, x, B, C, dd_dt, dd_A, trap, ang = torch.split(
            self.in_proj(u),
            [self.d_inner, self.d_inner, self.d_state * G * R, self.d_state * G * R,
             H, H, H, self.num_rope_angles],
            dim=-1)
        tap("dd_dt", dd_dt, lyr)
        tap("dd_A", dd_A, lyr)
        tap("trap_raw", trap, lyr)
        tap("angles_raw", ang, lyr)
        z = self._q("z", rearrange(z, "b l (h p) -> b l h p", p=P).float())
        x = self._q("x", rearrange(x, "b l (h p) -> b l h p", p=P).float())
        B = self._q("B_raw", rearrange(B, "b l (r g n) -> b l r g n", r=R, g=G).float())
        C = self._q("C_raw", rearrange(C, "b l (r g n) -> b l r g n", r=R, g=G).float())

        A = tap("A", torch.clamp(-heavy_tail_activation(dd_A.float()), max=-self.A_floor), lyr)
        dt_biased = tap("dt_biased", dd_dt.float() + self.dt_bias.float(), lyr)   # softplus input
        DT = tap("DT", F.softplus(dt_biased), lyr)                         # (b, l, h)
        alpha = tap("alpha", torch.exp(self._q("ADT", A * DT)), lyr)
        lam = torch.sigmoid(trap.float())
        beta, gamma = (1 - lam) * DT * alpha, lam * DT
        tap("beta", beta, lyr)
        tap("gamma", gamma, lyr)

        B = tap("B_normed", self.B_norm(B), lyr)
        C = self._q("C_normed", self.C_norm(C))
        # groups -> heads, then the per-(head, rank) bias, which comes before RoPE
        B = tap("B_biased", B.repeat_interleave(H // G, dim=3) + self.B_bias.float().permute(1, 0, 2), lyr)
        C = tap("C_biased", C.repeat_interleave(H // G, dim=3) + self.C_bias.float().permute(1, 0, 2), lyr)
        # cumulative RoPE angle, continuing from angle_state: theta_t += tanh(ang_t) * pi * dt_t
        inc = tap("angles_inc", torch.tanh(ang.float()).unsqueeze(2) * math.pi * DT.unsqueeze(-1), lyr)
        theta = angle_state.unsqueeze(1) + torch.cumsum(inc, dim=1)       # (b, l, h, S)
        if tap_is_active():   # recorded mod 2*pi like nano's angle kernel; theta itself is not reduced
            tap("angles_cumsum", torch.remainder(theta, 2 * math.pi), lyr)
        B = self._q("B_rope", self._rope_halved(B, theta))                 # (b, l, r, h, N)
        C = self._q("C_rope", self._rope_halved(C, theta))

        X = self._q("x_post_mimo", x.unsqueeze(2) * self.mimo_x.float().permute(1, 0, 2))
        z_post_mimo = tap("z_post_mimo", z.unsqueeze(2) * self.mimo_z.float().permute(1, 0, 2), lyr)
        Zs = self._q("z_post_silu", F.silu(z_post_mimo))
        D = self.D.float()[:, None]                                        # (h, 1)

        h, B_prev, X_prev, ys = ssm_state, k_state, v_state, []
        for t in range(L):
            u_gamma = torch.einsum("brhp,brhn->bhpn", X[:, t] * gamma[:, t, None, :, None], B[:, t])
            tap("ssm_u_gamma", u_gamma, lyr)                                # (b, h, p, n)
            if tap_is_active():   # ssm_u = sum_r X[r] B[r]^T; recorded only, not used below
                tap("ssm_u", u_gamma / gamma[:, t, :, None, None], lyr)    # (b, h, p, n)
            h = (alpha[:, t, :, None, None] * h
                 + u_gamma
                 + torch.einsum("brhp,brhn->bhpn", X_prev * beta[:, t, None, :, None], B_prev))
            tap("ssm_state", h, lyr)                                       # (b, h, p, n)
            # two hooks, as LightMamba keeps two copies of h: one read by C h now, one carried to t+1
            h_out = self._q("ssm_state_out", h)
            h = self._q("ssm_state", h)
            ys.append(torch.einsum("bhpn,brhn->brhp", h_out, C[:, t]) + D * X[:, t])
            B_prev, X_prev = B[:, t], X[:, t]
        angle_state.copy_(theta[:, -1])
        ssm_state.copy_(h)
        k_state.copy_(B_prev)
        v_state.copy_(X_prev)

        y = self._q("ssm_mimo_ver_out", torch.stack(ys, dim=1))            # (b, l, r, h, p)
        y = self._q("y_mimo_ver_ew_mult", y * Zs)
        y = torch.einsum("blrhp,hrp->blhp", y, self.mimo_o.float())
        y = self._q("y_pre_outproj", rearrange(y, "b l h p -> b l (h p)"))
        return tap("out", self.out_proj(y.to(u.dtype)), lyr)

    def step(self, u, angle_state, ssm_state, k_state, v_state, **kwargs):
        """One decode token. u: (b, d_model) or (b, 1, d_model). States are updated in place."""
        squeeze = u.dim() == 2
        out = self._mimo(u.unsqueeze(1) if squeeze else u, angle_state, ssm_state, k_state, v_state)
        return (out.squeeze(1) if squeeze else out), angle_state, ssm_state, k_state, v_state

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, device=None, **kwargs):
        """(angle, ssm, k, v) states, all fp32. Unlike nano, v holds X = x * mimo_x per rank,
        so the next token's beta term sees the same (quantized) x_post_mimo as this token."""
        assert self.is_mimo, "the PyTorch inference cache is only implemented for MIMO"
        device = self.D.device if device is None else device   # in_proj may be swapped (had_test)
        R, H, P, N = self.mimo_rank, self.nheads, self.headdim, self.d_state
        zeros = lambda *s: torch.zeros(*s, device=device, dtype=torch.float32)
        return (zeros(batch_size, H, self.num_rope_angles), zeros(batch_size, H, P, N),
                zeros(batch_size, R, H, N), zeros(batch_size, R, H, P))

    def _get_states_from_cache(self, inference_params, batch_size, initialize_states=False):
        assert self.layer_idx is not None
        cache = inference_params.key_value_memory_dict
        if self.layer_idx not in cache:
            cache[self.layer_idx] = self.allocate_inference_cache(batch_size, 0)
        elif initialize_states:
            for s in cache[self.layer_idx]:
                s.zero_()
        return cache[self.layer_idx]
