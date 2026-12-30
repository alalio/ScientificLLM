"""MaxViT for small images, adapted from torchvision. Agent-editable.

Paper: MaxViT: Multi-Axis Vision Transformer (https://arxiv.org/abs/2204.01697)

MBConv and PartitionAttentionLayer (REPORTS_STATS = True) record a few activation statistics
when the harness sets stats_enabled (one eval forward pass per epoch). Keep that working if you
change them.
"""
import math
from functools import partial
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.ops.stochastic_depth import StochasticDepth

import config


def MBConvNorm(channels: int) -> nn.BatchNorm2d:
    """BatchNorm inside MBConv (the stem and head keep PyTorch's default momentum)."""
    return nn.BatchNorm2d(channels, eps=1e-3, momentum=config.BN_MOMENTUM)


def _conv_output_shape(input_size, kernel_size, stride, padding):
    return (
        (input_size[0] - kernel_size + 2 * padding) // stride + 1,
        (input_size[1] - kernel_size + 2 * padding) // stride + 1,
    )


def _relative_position_index(height: int, width: int) -> Tensor:
    coords = torch.stack(torch.meshgrid([torch.arange(height), torch.arange(width)], indexing="ij"))
    coords_flat = torch.flatten(coords, 1)
    relative_coords = coords_flat[:, :, None] - coords_flat[:, None, :]
    relative_coords = relative_coords.permute(1, 2, 0).contiguous()
    relative_coords[:, :, 0] += height - 1
    relative_coords[:, :, 1] += width - 1
    relative_coords[:, :, 0] *= 2 * width - 1
    return relative_coords.sum(-1)


def _ratio(a: Tensor, b: Tensor) -> Tensor:
    return a.float().norm() / b.float().norm().clamp(min=1e-12)


class ConvBlock(nn.Sequential):
    """Convolution -> norm -> GELU."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, groups=1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                      padding=(kernel_size - 1) // 2, groups=groups),
            MBConvNorm(out_channels),
            nn.GELU(),
        )


class SqueezeExciteBlock(nn.Module):
    def __init__(self, channels: int, reduced_channels: int):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced_channels, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(reduced_channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.se(x)


class MBConv(nn.Module):
    """Mobile inverted residual bottleneck, [B, C, H, W] -> [B, C', H / stride, W / stride]."""
    REPORTS_STATS = True

    def __init__(self, in_channels, out_channels, expansion_ratio, squeeze_ratio, stride, p_stochastic_dropout):
        super().__init__()
        if stride != 1 or in_channels != out_channels:
            proj = [nn.Conv2d(in_channels, out_channels, kernel_size=1)]
            if stride == 2:
                proj = [nn.AvgPool2d(kernel_size=3, stride=stride, padding=1)] + proj
            self.proj = nn.Sequential(*proj)
        else:
            self.proj = nn.Identity()

        mid_channels = int(out_channels * expansion_ratio)
        sqz_channels = int(out_channels * squeeze_ratio)
        self.stochastic_depth = (StochasticDepth(p_stochastic_dropout, mode="row")
                                 if p_stochastic_dropout else nn.Identity())
        self.layers = nn.Sequential(
            MBConvNorm(in_channels),
            ConvBlock(in_channels, mid_channels, 1),
            ConvBlock(mid_channels, mid_channels, 3, stride=stride, groups=mid_channels),
            SqueezeExciteBlock(mid_channels, sqz_channels),
            nn.Conv2d(mid_channels, out_channels, 1),
        )
        self.stats_enabled, self.stats = False, {}

    def forward(self, x):
        skip = self.proj(x)
        if not self.stats_enabled:
            return skip + self.stochastic_depth(self.layers(x))
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i == 2:  # depthwise conv output, after GELU
                ch_std = h.float().std(dim=(0, 2, 3))
        self.stats = {
            "branch_ratio": _ratio(h, skip),
            "dead_frac": (ch_std < 1e-2 * ch_std.median().clamp(min=1e-12)).float().mean(),
        }
        return skip + self.stochastic_depth(h)


class RelativePositionalMultiHeadAttention(nn.Module):
    """Multi-head attention with a learned relative position bias, over [B, G, P, D]."""

    def __init__(self, feat_dim: int, head_dim: int, max_seq_len: int):
        super().__init__()
        if feat_dim % head_dim != 0:
            raise ValueError(f"feat_dim: {feat_dim} must be divisible by head_dim: {head_dim}")
        self.n_heads = feat_dim // head_dim
        self.head_dim = head_dim
        self.size = int(math.sqrt(max_seq_len))
        self.max_seq_len = max_seq_len

        self.to_qkv = nn.Linear(feat_dim, self.n_heads * self.head_dim * 3)
        self.scale_factor = (head_dim if config.ATTN_SCALE_BY_HEAD_DIM else feat_dim) ** -0.5
        self.merge = nn.Linear(self.head_dim * self.n_heads, feat_dim)
        self.relative_position_bias_table = nn.Parameter(
            torch.empty(((2 * self.size - 1) * (2 * self.size - 1), self.n_heads), dtype=torch.float32))
        self.register_buffer("relative_position_index", _relative_position_index(self.size, self.size))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.stats_enabled, self.stats = False, {}

    def get_relative_positional_bias(self):
        bias_index = self.relative_position_index.view(-1)
        relative_bias = self.relative_position_bias_table[bias_index].view(self.max_seq_len, self.max_seq_len, -1)
        return relative_bias.permute(2, 0, 1).contiguous().unsqueeze(0)

    def forward(self, x):
        B, G, P, D = x.shape
        H, DH = self.n_heads, self.head_dim
        q, k, v = torch.chunk(self.to_qkv(x), 3, dim=-1)
        q = q.reshape(B, G, P, H, DH).permute(0, 1, 3, 2, 4)
        k = k.reshape(B, G, P, H, DH).permute(0, 1, 3, 2, 4) * self.scale_factor
        v = v.reshape(B, G, P, H, DH).permute(0, 1, 3, 2, 4)

        dot_prod = torch.einsum("B G H I D, B G H J D -> B G H I J", q, k)
        attn = F.softmax(dot_prod + self.get_relative_positional_bias(), dim=-1)
        if self.stats_enabled:
            p = attn.float()
            self.stats = {
                "logit_std": dot_prod.float().std(),
                "entropy": -(p * p.clamp(min=1e-9).log()).sum(-1).mean() / math.log(P),  # 1 = uniform
            }
        out = torch.einsum("B G H I J, B G H J D -> B G H I D", attn, v)
        out = out.permute(0, 1, 3, 2, 4).reshape(B, G, P, D)
        return self.merge(out)


class SwapAxes(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b

    def forward(self, x):
        return torch.swapaxes(x, self.a, self.b)


class WindowPartition(nn.Module):
    """[B, C, H, W] -> [B, (H/P) * (W/P), P * P, C]."""

    def forward(self, x, p):
        B, C, H, W = x.shape
        x = x.reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 3, 5, 1)
        return x.reshape(B, (H // p) * (W // p), p * p, C)


class WindowDepartition(nn.Module):
    """[B, (H/P) * (W/P), P * P, C] -> [B, C, H, W]."""

    def forward(self, x, p, h_partitions, w_partitions):
        B, _, _, C = x.shape
        x = x.reshape(B, h_partitions, w_partitions, p, p, C).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(B, C, h_partitions * p, w_partitions * p)


class PartitionAttentionLayer(nn.Module):
    """Attention + MLP over non-overlapping "window" or "grid" partitions of a [B, C, H, W] map."""
    REPORTS_STATS = True

    def __init__(self, in_channels, head_dim, partition_size, partition_type, grid_size,
                 mlp_ratio, attention_dropout, mlp_dropout, p_stochastic_dropout):
        super().__init__()
        if partition_type not in ["grid", "window"]:
            raise ValueError("partition_type must be either 'grid' or 'window'")
        self.grid_size = grid_size
        n_partitions = grid_size[0] // partition_size
        self.p = partition_size if partition_type == "window" else n_partitions

        self.partition_op = WindowPartition()
        self.departition_op = WindowDepartition()
        self.partition_swap = SwapAxes(-2, -3) if partition_type == "grid" else nn.Identity()
        self.departition_swap = SwapAxes(-2, -3) if partition_type == "grid" else nn.Identity()

        self.attn_layer_1 = nn.LayerNorm(in_channels)
        self.attn_layer_2 = RelativePositionalMultiHeadAttention(in_channels, head_dim, partition_size ** 2)
        self.attn_layer_3 = nn.Dropout(attention_dropout)
        self.mlp_layer = nn.Sequential(
            nn.LayerNorm(in_channels),
            nn.Linear(in_channels, in_channels * mlp_ratio),
            nn.GELU(),
            nn.Linear(in_channels * mlp_ratio, in_channels),
            nn.Dropout(mlp_dropout),
        )
        self.stochastic_dropout = StochasticDepth(p_stochastic_dropout, mode="row")
        self.stats_enabled, self.stats = False, {}

    def forward(self, x):
        torch._assert(
            self.grid_size[0] % self.p == 0 and self.grid_size[1] % self.p == 0,
            f"Grid size {self.grid_size} must be divisible by partition size {self.p}",
        )
        gh, gw = self.grid_size[0] // self.p, self.grid_size[1] // self.p
        self.attn_layer_2.stats_enabled = self.stats_enabled

        x = self.partition_swap(self.partition_op(x, self.p))
        a = self.attn_layer_3(self.attn_layer_2(self.attn_layer_1(x)))
        if self.stats_enabled:
            attn_ratio = _ratio(a, x)
        x = x + self.stochastic_dropout(a)
        m = self.mlp_layer(x)
        if self.stats_enabled:
            self.stats = {"attn_branch_ratio": attn_ratio, "mlp_branch_ratio": _ratio(m, x),
                          **self.attn_layer_2.stats}
        x = x + self.stochastic_dropout(m)
        x = self.departition_swap(x)
        return self.departition_op(x, self.p, gh, gw)


class MaxVitLayer(nn.Module):
    """MBConv, then window attention, then grid attention (only when out_channels <= 128)."""

    def __init__(self, in_channels, out_channels, stride, partition_size, grid_size, p_stochastic_dropout):
        super().__init__()
        self.l1 = MBConv(in_channels=in_channels, out_channels=out_channels,
                         expansion_ratio=config.EXPANSION_RATIO, squeeze_ratio=config.SQUEEZE_RATIO,
                         stride=stride, p_stochastic_dropout=p_stochastic_dropout)
        attention = partial(
            PartitionAttentionLayer, in_channels=out_channels, head_dim=config.HEAD_DIM,
            partition_size=partition_size, grid_size=grid_size, mlp_ratio=config.MLP_RATIO,
            attention_dropout=config.ATTENTION_DROPOUT, mlp_dropout=config.MLP_DROPOUT,
            p_stochastic_dropout=p_stochastic_dropout,
        )
        self.l2 = attention(partition_type="window")
        self.l3 = attention(partition_type="grid")  

    def forward(self, x):
        x = self.l2(self.l1(x))
        x = self.l3(x)
        return x


class MaxVitBlock(nn.Module):
    """A stage of MaxVit layers; only the first layer applies `stride`."""

    def __init__(self, in_channels, out_channels, stride, partition_size, input_grid_size, p_stochastic):
        super().__init__()
        self.grid_size = _conv_output_shape(input_grid_size, kernel_size=3, stride=stride, padding=1)
        self.layers = nn.ModuleList(
            MaxVitLayer(in_channels=in_channels if idx == 0 else out_channels, out_channels=out_channels,
                        stride=stride if idx == 0 else 1, partition_size=partition_size,
                        grid_size=self.grid_size, p_stochastic_dropout=p)
            for idx, p in enumerate(p_stochastic)
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class MaxVit(nn.Module):
    """Stem -> MaxVit stages -> pooled classifier head. Configured by config.py."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, config.STEM_CHANNELS, 3, padding=1),
            nn.BatchNorm2d(config.STEM_CHANNELS, eps=1e-3),
            nn.GELU(),
            nn.Conv2d(config.STEM_CHANNELS, config.STEM_CHANNELS, 3, stride=2, padding=1),
        )
        image_size = (config.IMAGE_SIZE, config.IMAGE_SIZE)
        grid_size = _conv_output_shape(image_size, kernel_size=3, stride=2, padding=1)
        p_stochastic = np.linspace(0, config.STOCHASTIC_DEPTH, sum(config.BLOCK_LAYERS)).tolist()

        self.blocks = nn.ModuleList()
        in_channels = [config.STEM_CHANNELS] + config.BLOCK_CHANNELS[:-1]
        layer_idx = 0
        for in_ch, out_ch, n_layers, part, stride in zip(
                in_channels, config.BLOCK_CHANNELS, config.BLOCK_LAYERS, config.PARTITION_SIZES, config.STRIDES):
            block = MaxVitBlock(in_channels=in_ch, out_channels=out_ch, stride=stride, partition_size=part,
                                input_grid_size=grid_size,
                                p_stochastic=p_stochastic[layer_idx: layer_idx + n_layers])
            self.blocks.append(block)
            grid_size = block.grid_size
            layer_idx += n_layers

        self.pre_cl = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.BatchNorm1d(config.BLOCK_CHANNELS[-1], momentum=0.01),
            nn.Linear(config.BLOCK_CHANNELS[-1], config.NUM_CLASSES),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        return self.pre_cl(x)
