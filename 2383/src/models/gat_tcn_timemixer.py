from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def segment_softmax(scores: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    """Softmax over incoming edges for every destination node."""
    maxv = scores.new_full((n,), -torch.inf)
    maxv.scatter_reduce_(0, index, scores, reduce="amax", include_self=True)
    ex = torch.exp(scores - maxv[index])
    den = scores.new_zeros((n,))
    den.index_add_(0, index, ex)
    return ex / (den[index] + 1e-9)


class EdgeGATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, edge_dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.heads, self.out_dim = heads, out_dim
        self.node_proj = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.edge_proj = nn.Linear(edge_dim, heads * out_dim, bias=False)
        self.attn = nn.Parameter(torch.empty(heads, 2 * out_dim + out_dim))
        nn.init.xavier_uniform_(self.attn)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(heads * out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        # x: [B, N, F], edge_index: [2, E], edge_attr: [E, Fe]
        b, n, _ = x.shape
        src, dst = edge_index
        h = self.node_proj(x).view(b, n, self.heads, self.out_dim)
        e = self.edge_proj(edge_attr).view(-1, self.heads, self.out_dim)
        hs, hd = h[:, src], h[:, dst]
        score_input = torch.cat([hs, hd, e.unsqueeze(0).expand(b, -1, -1, -1)], dim=-1)
        scores = F.leaky_relu((score_input * self.attn).sum(-1), 0.2)
        # Vectorize destination-wise softmax across batch and attention heads.
        flat_scores = scores.permute(0, 2, 1).reshape(-1)
        offsets = (torch.arange(b * self.heads, device=x.device) * n).view(-1, 1)
        flat_dst = (dst.view(1, -1) + offsets).reshape(-1)
        alpha = segment_softmax(flat_scores, flat_dst, b * self.heads * n)
        alpha = alpha.view(b, self.heads, -1).permute(0, 2, 1)
        msg = (hs + e.unsqueeze(0)) * self.dropout(alpha.unsqueeze(-1))
        out = x.new_zeros((b, n, self.heads, self.out_dim))
        out.index_add_(1, dst, msg)
        out = out.reshape(b, n, self.heads * self.out_dim)
        return self.norm(F.elu(out) + self.node_proj(x))


class WindowTCN(nn.Module):
    """Causal TCN with a 24-step receptive field and one output per time step.

    Applying convolutions directly to the sequence is mathematically equivalent to
    evaluating every overlapping causal window, without materializing the enormous
    [batch, node, time, feature, window] tensor.
    """
    def __init__(self, dim: int, hidden: int, window: int, dropout: float):
        super().__init__()
        self.window = window
        # RF = 10 + 2*(1 + 2 + 4) = 24 samples.
        self.convs = nn.ModuleList([
            nn.Conv1d(dim, hidden, kernel_size=10),
            nn.Conv1d(hidden, hidden, kernel_size=3, dilation=1),
            nn.Conv1d(hidden, hidden, kernel_size=3, dilation=2),
            nn.Conv1d(hidden, hidden, kernel_size=3, dilation=4),
        ])
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N_devices, T, D], output [B, N_devices, T, D]
        b, n, t, d = x.shape
        z = x.reshape(b * n, t, d).transpose(1, 2)
        for conv in self.convs:
            left = conv.dilation[0] * (conv.kernel_size[0] - 1)
            z = F.pad(z, (left, 0), mode="replicate")
            z = self.dropout(F.gelu(conv(z)))
        return self.proj(z.transpose(1, 2)).view(b, n, t, d)


class TimeMixer(nn.Module):
    """Small multiscale mixer for the complete 72-step day."""
    def __init__(self, dim: int, scales: Iterable[int] = (1, 2, 4)):
        super().__init__()
        self.scales = tuple(scales)
        self.mix = nn.ModuleList([nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)) for _ in self.scales])
        self.gate = nn.Linear(dim * len(self.scales), dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, t, d = x.shape
        z = x.reshape(b * n, t, d)
        outputs = []
        for scale, layer in zip(self.scales, self.mix):
            if scale == 1:
                pooled = z
            else:
                pooled = F.avg_pool1d(z.transpose(1, 2), scale, scale, ceil_mode=True).transpose(1, 2)
            mixed = layer(pooled)
            mixed = F.interpolate(mixed.transpose(1, 2), size=t, mode="linear", align_corners=False).transpose(1, 2)
            outputs.append(mixed)
        return self.gate(torch.cat(outputs, dim=-1)).view(b, n, t, d)


class MambaBranch(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        try:
            from mamba_ssm import Mamba
        except ImportError as exc:
            raise ImportError("Install the official mamba-ssm package to select long_backbone=mamba") from exc
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)

    def forward(self, x):
        b, n, t, d = x.shape
        z = x.reshape(b * n, t, d)
        return (z + self.mamba(self.norm(z))).view(b, n, t, d)


class GATTCNTimeMixer(nn.Module):
    def __init__(self, dynamic_dim: int, bus_static_dim: int, gen_static_dim: int, edge_dim: int,
                 gen_count: int, hidden_dim: int = 64, gat_layers: int = 2, gat_heads: int = 4,
                 tcn_window: int = 24, scales=(1, 2, 4), long_backbone: str = "timemixer", dropout: float = 0.1,
                 nodal_inputs: bool = False):
        super().__init__()
        self.gen_count = gen_count
        self.nodal_inputs = nodal_inputs
        dynamic_input_dim = dynamic_dim * (2 if nodal_inputs else 1)
        self.bus_embed = nn.Linear(dynamic_input_dim + bus_static_dim, hidden_dim)
        self.gat = nn.ModuleList([EdgeGATLayer(hidden_dim, hidden_dim // gat_heads, edge_dim, gat_heads, dropout) for _ in range(gat_layers)])
        self.tcn = WindowTCN(hidden_dim, hidden_dim, tcn_window, dropout)
        if long_backbone.lower() == "timemixer":
            self.long_branch = TimeMixer(hidden_dim, scales)
        elif long_backbone.lower() == "mamba":
            self.long_branch = MambaBranch(hidden_dim)
        else:
            raise ValueError("long_backbone must be 'timemixer' or 'mamba'")
        self.fuse = nn.Sequential(nn.Linear(hidden_dim * 2 + 1, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.gate = nn.Linear(hidden_dim * 2 + 1, hidden_dim)
        self.gen_embed = nn.Linear(gen_static_dim, hidden_dim)
        self.status_head = nn.Linear(hidden_dim * 2, 1)
        self.power_head = nn.Linear(hidden_dim * 2, 1)
        self.ren_head = nn.Linear(hidden_dim, 2)

    def forward(self, dynamic, bus_static, gen_static, gen_bus_index, edge_index, edge_attr,
                carbon_condition=None, gen_pmin=None, gen_pmax=None):
        # dynamic [B,T,3] is broadcast to every bus because the supplied renewable data are system totals.
        if bus_static.dim() == 3:
            bus_static = bus_static[0]
        if gen_static.dim() == 3:
            gen_static = gen_static[0]
        if gen_bus_index.dim() == 2:
            gen_bus_index = gen_bus_index[0]
        b, t, _ = dynamic.shape
        n = bus_static.shape[0]
        if self.nodal_inputs:
            injection_weights = bus_static[:, -3:].clamp_min(0.0)
            global_dynamic = dynamic[:, :, None, :].expand(-1, -1, n, -1)
            local_dynamic = global_dynamic * injection_weights[None, None, :, :]
            dynamic_by_bus = torch.cat([global_dynamic, local_dynamic], dim=-1)
        else:
            dynamic_by_bus = dynamic[:, :, None, :].expand(-1, -1, n, -1)
        # Process a few time slices per graph pass to bound attention activation
        # memory on 2,383-bus cases while retaining gradients across the full day.
        temporal_chunk = 8
        spatial_outputs = []
        for start in range(0, t, temporal_chunk):
            stop = min(start + temporal_chunk, t)
            chunk_t = stop - start
            x = dynamic_by_bus[:, start:stop]
            s = bus_static[None, None].expand(b, chunk_t, -1, -1)
            h = self.bus_embed(torch.cat([x, s], dim=-1)).reshape(b * chunk_t, n, -1)
            for layer in self.gat:
                if self.training and torch.is_grad_enabled():
                    h = checkpoint(layer, h, edge_index, edge_attr, use_reentrant=False)
                else:
                    h = layer(h, edge_index, edge_attr)
            spatial_outputs.append(h.view(b, chunk_t, n, -1))
        h = torch.cat(spatial_outputs, dim=1).permute(0, 2, 1, 3)
        short = self.tcn(h)
        long = self.long_branch(h)
        cond = dynamic.new_zeros((b, 1)) if carbon_condition is None else carbon_condition.view(b, 1)
        cond = cond[:, None, :, None].expand(b, n, t, 1)
        gate_in = torch.cat([short, long, cond], dim=-1)
        gate = torch.sigmoid(self.gate(gate_in))
        fused = gate * short + (1.0 - gate) * long
        gi = gen_bus_index.to(dynamic.device)
        gen_h = fused[:, gi]  # [B,G,T,D]
        gen_s = self.gen_embed(gen_static.to(dynamic.device))[None, :, None].expand(b, -1, t, -1)
        gen_z = torch.cat([gen_h, gen_s], dim=-1)
        status = self.status_head(gen_z).squeeze(-1)
        status_prob = torch.sigmoid(status)
        power_raw = self.power_head(gen_z).squeeze(-1)
        if gen_pmin is None:
            pmin = gen_static.to(dynamic.device)[:, 0]
        else:
            pmin = gen_pmin.to(dynamic.device)
        if gen_pmax is None:
            pmax = gen_static.to(dynamic.device)[:, 1]
        else:
            pmax = gen_pmax.to(dynamic.device)
        pmin = pmin[None, :, None]
        pmax = pmax.clamp_min(1e-6)[None, :, None]
        power_if_on = pmin + torch.sigmoid(power_raw) * (pmax - pmin)
        power_mw = status_prob * power_if_on
        if self.nodal_inputs:
            node_ren_ratio = torch.sigmoid(self.ren_head(fused))
            resource_weights = injection_weights[:, 1:3]
            ren_ratio = (node_ren_ratio * resource_weights[None, :, None, :]).sum(dim=1)
            ren_ratio = ren_ratio / resource_weights.sum(dim=0).clamp_min(1e-8)[None, None, :]
        else:
            ren_ratio = torch.sigmoid(self.ren_head(fused.mean(1)))
        return {"status_logit": status, "power_mw": power_mw, "power_if_on_mw": power_if_on,
                "power_norm": power_mw / pmax,
                "renewable_ratio": ren_ratio, "gate": gate}
