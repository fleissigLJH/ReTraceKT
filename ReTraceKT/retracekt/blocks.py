"""
Core building blocks of the ReTraceKT model:

    RMSNorm        : RMS normalisation layer
    MambaBlock     : selective state-space (Mamba) block
    ResidualBlock  : MambaBlock + residual connection + local similarity attention
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pscan import pscan


# ---------------------------------------------------------------------------
# RMS normalisation layer
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, use_mup: bool = False):
        super().__init__()
        self.use_mup = use_mup
        self.eps = eps
        if not use_mup:
            self.weight = nn.Parameter(torch.ones(d_model))  # trainable scale

    def forward(self, x):
        # Compute in float32 for numerical stability.
        x = x.float()
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        output = x * rms
        if not self.use_mup:
            output = output * self.weight
        return output


# ---------------------------------------------------------------------------
# Core Mamba block (selective state-space model)
# ---------------------------------------------------------------------------
class MambaBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        # Projects the block input from D to 2*ED (two branches: x and z).
        self.in_proj = nn.Linear(config.d_model, 2 * config.d_inner, bias=config.bias)

        # 1D depthwise convolution over the sequence.
        self.conv1d = nn.Conv1d(in_channels=config.d_inner, out_channels=config.d_inner,
                                kernel_size=config.d_conv, bias=config.conv_bias,
                                groups=config.d_inner,
                                padding=config.d_conv - 1)

        # Projects x to the input-dependent delta, B and C.
        self.x_proj = nn.Linear(config.d_inner, config.dt_rank + 2 * config.d_state, bias=False)

        # Projects delta from dt_rank to d_inner.
        self.dt_proj = nn.Linear(config.dt_rank, config.d_inner, bias=True)

        # delta (dt) weight initialisation.
        dt_init_std = config.dt_rank**-0.5 * config.dt_scale
        if config.dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif config.dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # delta bias initialisation (inverse softplus).
        dt = torch.exp(
            torch.rand(config.d_inner) * (math.log(config.dt_max) - math.log(config.dt_min)) + math.log(config.dt_min)
        ).clamp(min=config.dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        # S4D-style initialisation of A.
        A = torch.arange(1, config.d_state + 1, dtype=torch.float32).repeat(config.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True

        # D parameter initialisation.
        self.D = nn.Parameter(torch.ones(config.d_inner))
        self.D._no_weight_decay = True

        # Output projection.
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=config.bias)

        # Optional inner layer norms (used by the Jamba variant).
        if self.config.inner_layernorms:
            self.dt_layernorm = RMSNorm(self.config.dt_rank, config.rms_norm_eps, config.mup)
            self.B_layernorm = RMSNorm(self.config.d_state, config.rms_norm_eps, config.mup)
            self.C_layernorm = RMSNorm(self.config.d_state, config.rms_norm_eps, config.mup)
        else:
            self.dt_layernorm = None
            self.B_layernorm = None
            self.C_layernorm = None

        # Official CUDA selective-scan kernel, if available.
        if self.config.use_cuda:
            try:
                from triton.selective_scan_interface import selective_scan_fn
                self.selective_scan_cuda = selective_scan_fn
            except ImportError:
                print("Failed to import the CUDA selective scan. Falling back to the PyTorch implementation.")
                self.config.use_cuda = False

    def _apply_layernorms(self, dt, B, C):
        if self.dt_layernorm is not None:
            dt = self.dt_layernorm(dt)
        if self.B_layernorm is not None:
            B = self.B_layernorm(B)
        if self.C_layernorm is not None:
            C = self.C_layernorm(C)
        return dt, B, C

    def forward(self, x):
        # x : (B, L, D)
        _, L, _ = x.shape

        # Input projection, then split into the x and z branches.
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)

        # x branch: depthwise conv + SiLU activation.
        x = x.transpose(1, 2)
        x = self.conv1d(x)[:, :, :L]  # crop back to the original length
        x = x.transpose(1, 2)
        x = F.silu(x)

        # Selective state-space forward pass.
        y = self.ssm(x, z)

        # CUDA path (fused operations, z gating handled by the kernel).
        if self.config.use_cuda:
            output = self.out_proj(y)
            return output

        # PyTorch path: z branch + gating merge.
        z = F.silu(z)
        output = y * z
        output = self.out_proj(output)
        return output

    def ssm(self, x, z):
        # x : (B, L, ED)
        A = -torch.exp(self.A_log.float())  # (ED, N)
        D = self.D.float()

        # Project x to delta, B and C.
        deltaBC = self.x_proj(x)
        delta, B, C = torch.split(deltaBC, [self.config.dt_rank, self.config.d_state, self.config.d_state], dim=-1)
        delta, B, C = self._apply_layernorms(delta, B, C)
        delta = self.dt_proj.weight @ delta.transpose(1, 2)  # (ED, dt_rank) @ (B, L, dt_rank) -> (B, ED, L)

        if self.config.use_cuda:
            # CUDA selective scan.
            x = x.transpose(1, 2)
            B = B.transpose(1, 2)
            C = C.transpose(1, 2)
            z = z.transpose(1, 2)
            y = self.selective_scan_cuda(x, delta, A, B, C, D, z=z, delta_softplus=True, delta_bias=self.dt_proj.bias.float())
            y = y.transpose(1, 2)
        else:
            # PyTorch selective scan.
            delta = delta.transpose(1, 2)
            delta = F.softplus(delta + self.dt_proj.bias)
            if self.config.pscan:
                y = self.selective_scan(x, delta, A, B, C, D)
            else:
                y = self.selective_scan_seq(x, delta, A, B, C, D)

        return y

    def selective_scan(self, x, delta, A, B, C, D):
        """Parallel selective scan (Blelloch / PSCAN)."""
        deltaA = torch.exp(delta.unsqueeze(-1) * A)              # (B, L, ED, N)
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2)            # (B, L, ED, N)
        BX = deltaB * (x.unsqueeze(-1))                          # (B, L, ED, N)

        hs = pscan(deltaA, BX)
        y = (hs @ C.unsqueeze(-1)).squeeze(3)                    # (B, L, ED)
        y = y + D * x
        return y

    def selective_scan_seq(self, x, delta, A, B, C, D):
        """Sequential selective scan (reference implementation)."""
        _, L, _ = x.shape
        deltaA = torch.exp(delta.unsqueeze(-1) * A)              # (B, L, ED, N)
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2)            # (B, L, ED, N)
        BX = deltaB * (x.unsqueeze(-1))                          # (B, L, ED, N)

        h = torch.zeros(x.size(0), self.config.d_inner, self.config.d_state, device=deltaA.device)
        hs = []
        for t in range(L):
            h = deltaA[:, t] * h + BX[:, t]
            hs.append(h)
        hs = torch.stack(hs, dim=1)                              # (B, L, ED, N)

        y = (hs @ C.unsqueeze(-1)).squeeze(3)                    # (B, L, ED)
        y = y + D * x
        return y

    def step(self, x, cache):
        """Auto-regressive single step (used for inference)."""
        h, inputs = cache

        # Input projection + split.
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=1)

        # Conv branch (uses the cached inputs).
        x_cache = x.unsqueeze(2)
        x = self.conv1d(torch.cat([inputs, x_cache], dim=2))[:, :, self.config.d_conv - 1]
        x = F.silu(x)

        # SSM step.
        y, h = self.ssm_step(x, h)

        # Merge with the z branch.
        z = F.silu(z)
        output = y * z
        output = self.out_proj(output)

        # Update the cache.
        inputs = torch.cat([inputs[:, :, 1:], x_cache], dim=2)
        cache = (h, inputs)
        return output, cache

    def ssm_step(self, x, h):
        """Auto-regressive SSM step."""
        A = -torch.exp(self.A_log.float())
        D = self.D.float()

        deltaBC = self.x_proj(x)
        delta, B, C = torch.split(deltaBC, [self.config.dt_rank, self.config.d_state, self.config.d_state], dim=-1)
        delta, B, C = self._apply_layernorms(delta, B, C)
        delta = F.softplus(self.dt_proj(delta))

        deltaA = torch.exp(delta.unsqueeze(-1) * A)
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(1)
        BX = deltaB * (x.unsqueeze(-1))

        if h is None:
            h = torch.zeros(x.size(0), self.config.d_inner, self.config.d_state, device=deltaA.device)
        h = deltaA * h + BX

        y = (h @ C.unsqueeze(-1)).squeeze(2)
        y = y + D * x
        return y, h


# ---------------------------------------------------------------------------
# Residual block: Mamba mixer + local similarity attention
# ---------------------------------------------------------------------------
class ResidualBlock(nn.Module):
    def __init__(self, config, similarity_attention):
        super().__init__()
        self.config = config
        self.mixer = MambaBlock(config)
        self.norm = RMSNorm(config.d_model, config.rms_norm_eps, config.mup)
        # Layer-internal similarity attention (shared instance).
        self.similarity_attention = similarity_attention

    def forward(self, x, exercise, sim_map):
        # x : (B, L, D)
        # Mamba SSM with a residual connection.
        mamba_output = self.mixer(self.norm(x))
        x = mamba_output + x

        # Layer-internal similarity attention.
        x = self.similarity_attention(x, exercise, sim_map)

        return x

    def step(self, x, cache):
        """Single-step inference."""
        output, cache = self.mixer.step(self.norm(x), cache)
        output = output + x
        return output, cache
