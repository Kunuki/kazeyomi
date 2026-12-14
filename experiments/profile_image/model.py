"""A small pixel-space diffusion U-Net (plain PyTorch, no pre-trained weights) and the rectified-flow objective.

Formulation: rectified flow / flow matching. x_t = (1 - t) x_0 + t e with e ~ N(0, I) and t in [0, 1]; the network predicts the
velocity v = e - x_0; t is drawn from a logit-normal distribution (more weight on the middle of the path, where the picture is
decided); sampling integrates dx/dt = v from t = 1 (noise) to t = 0 with an Euler / Heun solver. Chosen because it is the simplest
current objective that trains robustly at small scale (one loss, no noise-schedule tuning, few sampling steps) and supports
classifier-free guidance unchanged.

Conditioning: one global vector per picture (the character's 26 signed facet values, presentation, picture kind) through an MLP
into the time embedding; every residual block reads it as a scale and shift of its normalised activations (adaptive group norm).
The profile can be dropped (a learned "no profile" flag) for classifier-free guidance.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# the 26 facets of the conditioning: all 28 locked facets except lewdness and flirtation (the plan's limit); never the loli result
EXCLUDED_FACETS = ("lewdness", "flirtation")


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = (t.float()[:, None] * 1000.0) * freqs[None]
    return torch.cat([torch.cos(a), torch.sin(a)], dim=1)


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, emb: int, dropout: float = 0.0):
        super().__init__()
        self.n1 = nn.GroupNorm(32, c_in)
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(emb, 2 * c_out)
        self.n2 = nn.GroupNorm(32, c_out)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.emb(F.silu(e))[:, :, None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + scale) + shift
        h = self.c2(self.drop(F.silu(h)))
        return self.skip(x) + h


class Attention(nn.Module):
    def __init__(self, c: int, heads: int = 4):
        super().__init__()
        self.n = nn.GroupNorm(32, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.out = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.heads = heads

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(b, 3, self.heads, c // self.heads, h * w).permute(1, 0, 2, 4, 3).unbind(0)
        o = F.scaled_dot_product_attention(q, k, v)
        return x + self.out(o.permute(0, 1, 3, 2).reshape(b, c, h, w))


class UNet(nn.Module):
    """64 x 64 RGB in [-1, 1]. ch_mult per resolution 64 / 32 / 16 / 8; attention at 16 and 8."""

    def __init__(self, cond_dim: int, ch: int = 128, ch_mult=(1, 2, 2, 3), blocks: int = 2, attn_res=(16, 8), dropout: float = 0.1,
                 size: int = 64):
        super().__init__()
        emb = ch * 4
        self.ch = ch
        self.time = nn.Sequential(nn.Linear(ch, emb), nn.SiLU(), nn.Linear(emb, emb))
        # profile: values + a flag that says the profile is present (0 = dropped for guidance)
        self.cond = nn.Sequential(nn.Linear(cond_dim + 1, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.inp = nn.Conv2d(3, ch, 3, padding=1)
        self.down = nn.ModuleList()
        chans = [ch]
        c, res = ch, size
        for i, m in enumerate(ch_mult):
            for _ in range(blocks):
                layer = nn.ModuleList([ResBlock(c, ch * m, emb, dropout)])
                c = ch * m
                if res in attn_res:
                    layer.append(Attention(c))
                self.down.append(layer)
                chans.append(c)
            if i < len(ch_mult) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, stride=2, padding=1)]))
                chans.append(c)
                res //= 2
        self.mid = nn.ModuleList([ResBlock(c, c, emb, dropout), Attention(c), ResBlock(c, c, emb, dropout)])
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(ch_mult))):
            for _ in range(blocks + 1):
                layer = nn.ModuleList([ResBlock(c + chans.pop(), ch * m, emb, dropout)])
                c = ch * m
                if res in attn_res:
                    layer.append(Attention(c))
                self.up.append(layer)
            if i > 0:
                self.up.append(nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, c, 3, padding=1)]))
                res *= 2
        self.out = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t, cond, has_profile):
        e = self.time(timestep_embedding(t, self.ch)) + self.cond(torch.cat([cond, has_profile[:, None].to(cond.dtype)], 1))
        h = self.inp(x)
        hs = [h]
        for layer in self.down:
            if isinstance(layer[0], ResBlock):
                h = layer[0](h, e)
                for extra in layer[1:]:
                    h = extra(h)
            else:
                h = layer[0](h)
            hs.append(h)
        h = self.mid[2](self.mid[1](self.mid[0](h, e)), e)
        for layer in self.up:
            if isinstance(layer[0], ResBlock):
                h = layer[0](torch.cat([h, hs.pop()], 1), e)
                for extra in layer[1:]:
                    h = extra(h)
            else:
                h = layer[1](layer[0](h))
        return self.out(h)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ----------------------------------------------------------------------------- rectified flow


def sample_t(n: int, device, generator=None) -> torch.Tensor:
    """Logit-normal(0, 1) times in (0, 1)."""
    return torch.sigmoid(torch.randn(n, device=device, generator=generator))


def flow_loss(net: nn.Module, x0: torch.Tensor, cond: torch.Tensor, has_profile: torch.Tensor, generator=None) -> torch.Tensor:
    e = torch.randn(x0.shape, device=x0.device, generator=generator)
    t = sample_t(x0.shape[0], x0.device, generator)
    xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * e
    v = net(xt, t, cond, has_profile)
    return F.mse_loss(v.float(), (e - x0).float())


@torch.no_grad()
def sample(net: nn.Module, cond: torch.Tensor, guidance: float = 1.0, steps: int = 40, generator=None, noise: torch.Tensor | None = None,
           heun: bool = True, guidance_pres: float = 0.0) -> torch.Tensor:
    """Integrate from noise (t = 1) to a picture (t = 0). guidance w: v = v_uncond + w (v_cond - v_uncond); the unconditional pass
    drops only the profile (presentation and kind stay), so guidance amplifies personality, not the nuisance controls. cond: the
    full conditioning vectors (profile part zero where dropped is handled by the flag)."""
    n = cond.shape[0]
    dev = cond.device
    x = noise if noise is not None else torch.randn((n, 3, 64, 64), device=dev, generator=generator)
    on = torch.ones(n, device=dev)
    off = torch.zeros(n, device=dev)
    cond_off = cond.clone()
    cond_off[:, : cond.shape[1] - 4] = 0  # the profile part; the last 4 entries are presentation and kind

    cond_nopres = cond.clone()
    cond_nopres[:, -4:] = 0  # presentation and kind dropped together, as in training (p_drop_nuisance)

    def vel(x, t):
        tt = torch.full((n,), float(t), device=dev)
        if guidance_pres:
            # a second guidance term for female / male (and picture kind): v + (w - 1)(v - v_no_profile) + w_p (v - v_no_presentation)
            vc = net(torch.cat([x, x, x]), torch.cat([tt, tt, tt]), torch.cat([cond, cond_off, cond_nopres]), torch.cat([on, off, on]))
            c, u, q = vc.chunk(3)
            return c + (guidance - 1.0) * (c - u) + guidance_pres * (c - q)
        if guidance == 1.0:
            return net(x, tt, cond, on)
        vc = net(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([cond, cond_off]), torch.cat([on, off]))
        c, u = vc.chunk(2)
        return u + guidance * (c - u)

    ts = torch.linspace(1.0, 0.0, steps + 1)
    for i in range(steps):
        t0, t1 = float(ts[i]), float(ts[i + 1])
        v = vel(x, t0)
        x1 = x + (t1 - t0) * v
        if heun and t1 > 0:
            x1 = x + (t1 - t0) * 0.5 * (v + vel(x1, t1))
        x = x1
    return x.clamp(-1, 1)
