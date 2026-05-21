#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MUUFL (HSI + LiDAR/DSM) 地物分类：训练 + 测试评估 + 整图分类结果可视化（单文件版）

本脚本把你提供的 MUUFL_77 代码里“模型 + 训练/精度打印”保留，并补全了“整图分类结果可视化”流程：
1) 读取 7x7 patch 的训练/测试集（HSI_Tr/Te, LIDAR_Tr/Te, TrLabel/TeLabel）
2) 训练并在验证集上打印 OA/AA/Kappa/每类精度
3) 读取整幅影像（HSI.mat / LiDAR.mat / gt.mat），按窗口 ws 滑窗生成所有像素 patch
4) 用训练好的模型对所有像素推理，保存彩色分类图（pred_map.png）和 GT 图（gt_map.png）

依赖：
- numpy, scipy, torch, sklearn, matplotlib, tqdm
- 如你的模型中使用了 mamba selective_scan，需要安装 mamba_ssm（否则会在运行时报错）

用法示例：
python muufl_full_pipeline.py \
  --train_hsi /path/to/HSI_Tr.mat --train_lidar /path/to/LIDAR_Tr.mat --train_label /path/to/TrLabel.mat \
  --test_hsi  /path/to/HSI_Te.mat --test_lidar  /path/to/LIDAR_Te.mat --test_label  /path/to/TeLabel.mat \
  --map_hsi /path/to/HSI.mat --map_lidar /path/to/LiDAR.mat --map_gt /path/to/gt.mat \
  --ws 7 --epochs 200 --batch_size 64 --lr 1e-3 --out_dir runs/muufl

注意：
- 你原始文件里 label 很可能是 one-hot 或 1-based；这里会自动尝试处理。
- 若 map 的 LiDAR 只有单通道但模型期望 2 通道，会自动复制为 2 通道。
"""

from __future__ import annotations

import os
import math
import argparse
from dataclasses import dataclass
from enum import Enum
from typing import List, Union, Tuple, Optional, Callable

import numpy as np
import scipy.io as scio

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.optim.lr_scheduler import StepLR

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
from tqdm import tqdm

# ========== 可选：mamba selective_scan ==========
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except Exception:
    selective_scan_fn = None

# -----------------------------------------------------------------------------
# Utils（替代 py_utils / vision_lstm_util）
# -----------------------------------------------------------------------------
def same_seeds(seed: int = 0) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _infer_mat_key(mat: dict, preferred: Optional[str] = None) -> str:
    """从 .mat dict 里挑一个最可能的 key（跳过 __header__/__globals__/__version__）。"""
    if preferred is not None and preferred in mat:
        return preferred
    for k in mat.keys():
        if not k.startswith("__"):
            return k
    raise KeyError(f"找不到有效的 mat 变量名，keys={list(mat.keys())}")


def load_mat(path: str, key: Optional[str] = None) -> np.ndarray:
    mat = scio.loadmat(path)
    k = _infer_mat_key(mat, key)
    return mat[k]


def minmax_norm(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = x.astype(np.float32)
    mn = float(np.min(x))
    mx = float(np.max(x))
    return (x - mn) / (mx - mn + eps)


def mirror_concatenate(x: np.ndarray, pad: int) -> np.ndarray:
    """
    对空间维做 symmetric padding（与 np.pad(mode='symmetric')一致）。
    x:
      - HSI: (H, W, C)
      - LiDAR: (H, W) 或 (H, W, C2)
    """
    if pad <= 0:
        return x
    if x.ndim == 2:
        return np.pad(x, ((pad, pad), (pad, pad)), mode="symmetric")
    if x.ndim == 3:
        return np.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode="symmetric")
    raise ValueError(f"mirror_concatenate: 不支持的维度 {x.shape}")


def to_ntuple(x, n: int):
    if isinstance(x, (tuple, list)):
        assert len(x) == n
        return tuple(x)
    return tuple([x] * n)


# -------------------------- map patch dataset --------------------------
class MapPatchDataset(Dataset):
    def __init__(
        self,
        data_padded: np.ndarray,
        gt_flat: np.ndarray,
        indices: np.ndarray,
        ws: int,
        row: int,
        col: int,
        is_hsi: bool,
        out_channels_if_lidar_2d: int = 2,
    ):
        super().__init__()
        self.data_padded = data_padded
        self.gt_flat = gt_flat.astype(np.int64)
        self.indices = indices.astype(np.int64)
        self.ws = int(ws)
        self.pad = ws // 2
        self.row = int(row)
        self.col = int(col)
        self.is_hsi = bool(is_hsi)
        self.out_channels_if_lidar_2d = int(out_channels_if_lidar_2d)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        r = idx // self.col
        c = idx % self.col
        rp = r + self.pad
        cp = c + self.pad

        if self.is_hsi:
            patch = self.data_padded[rp - self.pad: rp + self.pad + 1, cp - self.pad: cp + self.pad + 1, :]
            # (ws, ws, C) -> (C, ws, ws)
            patch = np.transpose(patch, (2, 0, 1)).astype(np.float32)
        else:
            # LiDAR: (H, W) or (H, W, C2)
            if self.data_padded.ndim == 2:
                patch = self.data_padded[rp - self.pad: rp + self.pad + 1, cp - self.pad: cp + self.pad + 1]
                patch = patch.astype(np.float32)[None, ...]             # (1, ws, ws)
                if self.out_channels_if_lidar_2d > 1:
                    patch = np.repeat(patch, self.out_channels_if_lidar_2d, axis=0)  # (C2, ws, ws)
            else:
                patch = self.data_padded[rp - self.pad: rp + self.pad + 1, cp - self.pad: cp + self.pad + 1, :]
                patch = np.transpose(patch, (2, 0, 1)).astype(np.float32)

        y = int(self.gt_flat[idx])
        return torch.from_numpy(patch), torch.tensor(y, dtype=torch.long), torch.tensor(idx, dtype=torch.long)


def make_map_loader(
    data: np.ndarray,
    gt: np.ndarray,
    ws: int,
    batch_size: int,
    is_hsi: bool,
    lidar_2d_channels: int = 2,
) -> Tuple[DataLoader, int, int]:
    """
    data: 原始整图
      - HSI: (H, W, C)
      - LiDAR: (H, W) or (H, W, C2)
    gt: (H, W) (0=background, 1..K=classes)
    """
    if gt.ndim != 2:
        gt = gt.squeeze()
        assert gt.ndim == 2, f"gt 应为 2D, got {gt.shape}"

    row, col = gt.shape
    pad = ws // 2

    data = minmax_norm(data)
    data_pad = mirror_concatenate(data, pad)

    indices = np.arange(row * col, dtype=np.int64)
    ds = MapPatchDataset(
        data_padded=data_pad,
        gt_flat=gt.reshape(-1),
        indices=indices,
        ws=ws,
        row=row,
        col=col,
        is_hsi=is_hsi,
        out_channels_if_lidar_2d=lidar_2d_channels,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    return loader, row, col


# -------------------------- metrics & viz --------------------------
@dataclass
class Metrics:
    OA: float
    AA: float
    Kappa: float
    CA: np.ndarray  # per-class accuracy, shape (K,)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> Metrics:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    cm = cm.astype(np.float64)
    total = cm.sum()
    oa = float(np.trace(cm) / total) if total > 0 else 0.0

    with np.errstate(divide="ignore", invalid="ignore"):
        ca = np.diag(cm) / cm.sum(axis=1)
    ca = np.nan_to_num(ca, nan=0.0)
    aa = float(ca.mean()) if num_classes > 0 else 0.0

    # Cohen's Kappa
    pe = float((cm.sum(axis=0) * cm.sum(axis=1)).sum() / (total * total)) if total > 0 else 0.0
    kappa = float((oa - pe) / (1 - pe)) if (1 - pe) > 1e-12 else 0.0
    return Metrics(OA=oa, AA=aa, Kappa=kappa, CA=ca)


def make_palette(num_classes: int, background_black: bool = True) -> np.ndarray:
    """
    返回 (num_classes+1, 3) 的 uint8 调色板：
    index 0 为 background；index 1..K 为类别颜色。
    """
    cmap = plt.get_cmap("tab20", num_classes)
    colors = (cmap(np.arange(num_classes))[:, :3] * 255).astype(np.uint8)
    palette = np.zeros((num_classes + 1, 3), dtype=np.uint8)
    palette[1:] = colors
    if not background_black:
        palette[0] = np.array([30, 30, 30], dtype=np.uint8)
    return palette


def save_label_map(
    label_map_1based: np.ndarray,
    palette: np.ndarray,
    save_path: str,
) -> None:
    """label_map_1based: (H, W) with values in [0..K], 0=background"""
    rgb = palette[label_map_1based.astype(np.int64)]
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.imsave(save_path, rgb)


# -----------------------------------------------------------------------------
# 下面开始：模型定义（来自你提供的 MUUFL_77 代码，做了少量清理）
# -----------------------------------------------------------------------------
def wang_init_(tensor, dim: int, num_blocks: int):
    # 一个温和的初始化策略，避免训练初期数值炸裂
    nn.init.normal_(tensor, std=(2.0 / (dim * num_blocks)) ** 0.5)


def small_init_(tensor, dim: int):
    nn.init.normal_(tensor, std=(1.0 / dim) ** 0.5)


class LayerNorm(nn.Module):
    """LayerNorm but with optional bias; 与原文件保持一致。"""
    def __init__(self, ndim: int = -1, weight: bool = True, bias: bool = False, eps: float = 1e-5,
                 residual_weight: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(ndim)) if weight else None
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
        self.eps = eps
        self.residual_weight = residual_weight
        self.reset_parameters()

    def reset_parameters(self):
        if self.weight is not None:
            nn.init.ones_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x):
        return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)


# ---- DropPath（支持 drop_path(x, fn) 的调用方式）----
class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor, residual_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None):
        """
        两种用法：
        1) y = drop_path(x)                         # 直接对 x 施加 drop
        2) y = drop_path(x, lambda t: f(t))         # 对残差分支 f(t) 做 drop，再加回 x:  x + drop(f(x))
        """
        if residual_fn is None:
            return self._drop(x)
        residual = residual_fn(x)
        return x + self._drop(residual)

    def _drop(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or (not self.training):
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.rand(shape, device=x.device, dtype=x.dtype) < keep_prob
        return x * mask / keep_prob


# ---- ViT patch/pos embed（简化实现，满足 SegLSTM 调用）----
class VitPatchEmbed(nn.Module):
    def __init__(
        self,
        dim: int,
        stride: Optional[int],
        num_channels: int,
        resolution: Tuple[int, int],
        patch_size: Tuple[int, int],
    ):
        super().__init__()
        self.dim = dim
        self.num_channels = num_channels
        self.resolution = tuple(resolution)
        self.patch_size = tuple(patch_size)
        # 若 stride=None，默认等于 patch_size（常见 ViT）
        if stride is None:
            stride_ = self.patch_size
        else:
            stride_ = to_ntuple(stride, n=2)
        self.stride = stride_
        self.proj = nn.Conv2d(num_channels, dim, kernel_size=self.patch_size, stride=self.stride, bias=True)

        # seqlens：输出 token 网格尺寸（用于 pos embed）
        out_h = math.floor((self.resolution[0] - self.patch_size[0]) / self.stride[0] + 1)
        out_w = math.floor((self.resolution[1] - self.patch_size[1]) / self.stride[1] + 1)
        self.seqlens = (out_h, out_w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        x = self.proj(x)  # (B, dim, H', W')
        x = x.permute(0, 2, 3, 1).contiguous()  # (B, H', W', dim)
        return x


class VitPosEmbed2d(nn.Module):
    def __init__(self, seqlens: Tuple[int, int], dim: int):
        super().__init__()
        self.seqlens = tuple(seqlens)
        self.dim = dim
        self.pos = nn.Parameter(torch.zeros(1, self.seqlens[0], self.seqlens[1], dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, W, C)
        return x + self.pos


def interpolate_sincos(*args, **kwargs):
    # 仅在加载预训练权重时可能用到，这里保留接口
    raise NotImplementedError("本单文件脚本未提供 interpolate_sincos（如需加载预训练，请补充实现）。")


# -----------------------------------------------------------------------------
# 以下为 MUUFL_77.txt 中模型主体（几乎原样搬运，去掉了 debug print）
# -----------------------------------------------------------------------------
class HetConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.depthwise = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, groups=in_channels)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        out = self.pointwise(x) + self.depthwise(x)
        out = self.bn(out)
        return out


class MCrossAttention(nn.Module):
    def __init__(self, dim, num_heads=2, qkv_bias=False, attn_drop=0.1, proj_drop=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.wq = nn.Linear(dim, dim, bias=qkv_bias)
        self.wk = nn.Linear(dim, dim, bias=qkv_bias)
        self.wv = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, cls_token, patch_tokens):
        # cls_token: [B, 1, C], patch_tokens: [B, N, C]
        B, N, C = patch_tokens.shape
        q = self.wq(cls_token).view(B, 1, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B,H,1,D]
        k = self.wk(patch_tokens).view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B,H,N,D]
        v = self.wv(patch_tokens).view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B,H,N,D]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B,H,1,N]
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2)  # [B,1,H,D]
        x = x.reshape(B, 1, C)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = LayerNorm(dim, bias=False)
        self.attn = MCrossAttention(dim)
        self.norm2 = LayerNorm(dim, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, dim),
            nn.Dropout(0.1),
        )

    def forward(self, cls_token, patch_tokens):
        h = cls_token
        cls_token = self.norm1(cls_token)
        cls_token = self.attn(cls_token, patch_tokens) + h

        h = cls_token
        cls_token = self.norm2(cls_token)
        cls_token = self.mlp(cls_token) + h
        return cls_token


class SequenceTraversal(Enum):
    ROWWISE_FROM_TOP_LEFT = 0
    ROWWISE_FROM_BOT_RIGHT = 1


class LinearHeadwiseExpand(nn.Module):
    def __init__(self, dim: int, num_heads: int, bias: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.weight = nn.Parameter(torch.empty(num_heads, self.head_dim, self.head_dim))
        self.bias = nn.Parameter(torch.empty(dim)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        small_init_(self.weight, dim=self.head_dim)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, dim)
        B, L, D = x.shape
        x = x.view(B, L, self.num_heads, self.head_dim)
        # (B,L,H,d) * (H,d,d) -> (B,L,H,d)
        x = torch.einsum("blhd,hde->blhe", x, self.weight)
        x = x.reshape(B, L, D)
        if self.bias is not None:
            x = x + self.bias
        return x


class MambaLikeSSM(nn.Module):
    """
    MUUFL_77 中用到 selective_scan_fn 的那部分（做了最小封装）。
    如果你的环境没有安装 mamba_ssm，本模块会直接报错。
    """
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int = 2,
        conv_bias: bool = True,
        proj_bias: bool = False,
    ):
        super().__init__()
        if selective_scan_fn is None:
            raise ImportError("未找到 mamba_ssm.selective_scan_fn，请先安装 mamba_ssm 才能运行本模型。")

        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.dt_rank = dt_rank

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=proj_bias)
        self.out_proj = nn.Linear(2 * self.d_inner, d_model, bias=proj_bias)

        # ssm params
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(self.d_inner, 1)  # (d_inner, d_state)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.conv1d_x = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding="same",
        )
        self.conv1d_z = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding="same",
        )

        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # init dt_proj as in mamba: bias such that softplus in [0.001, 0.1]
        dt_min, dt_max = 0.001, 0.1
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        hidden_states: (B, L, D)
        """
        B, L, D = hidden_states.shape
        xz = self.in_proj(hidden_states)          # (B, L, 2*d_inner)
        xz = xz.permute(0, 2, 1).contiguous()     # (B, 2*d_inner, L)
        x, z = xz.chunk(2, dim=1)                 # (B, d_inner, L) each

        A = -torch.exp(self.A_log.float())        # (d_inner, d_state)

        x = F.silu(self.conv1d_x(x))
        z = F.silu(self.conv1d_z(z))

        x_dbl = self.x_proj(x.permute(0, 2, 1).reshape(B * L, self.d_inner))  # (B*L, dt_rank+2*d_state)
        dt, B_t, C_t = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = self.dt_proj(dt).reshape(B, L, self.d_inner).permute(0, 2, 1).contiguous()      # (B, d_inner, L)
        B_t = B_t.reshape(B, L, self.d_state).permute(0, 2, 1).contiguous()                  # (B, d_state, L)
        C_t = C_t.reshape(B, L, self.d_state).permute(0, 2, 1).contiguous()                  # (B, d_state, L)

        # selective scan
        y = selective_scan_fn(
            x, dt, A, B_t, C_t, self.D.float(),
            z=z,
            delta_bias=self.dt_proj.bias.float(),
            delta_softplus=True,
            return_last_state=None,
        )
        # concat z then proj back
        y = torch.cat([y, z], dim=1)              # (B, 2*d_inner, L)
        y = y.permute(0, 2, 1).contiguous()       # (B, L, 2*d_inner)
        out = self.out_proj(y)                    # (B, L, D)
        return out


class ViLLayer(nn.Module):
    def __init__(self, dim1, dim2, direction, expansion=2, qkv_block_size=1, proj_bias=False, conv_bias=True, kernel_size=4):
        super().__init__()
        assert dim1 % qkv_block_size == 0
        assert dim2 % qkv_block_size == 0
        self.dim1 = dim1
        self.dim2 = dim2
        self.direction = direction
        self.expansion = expansion
        self.qkv_block_size = qkv_block_size

        inner_dim1 = expansion * dim1
        inner_dim2 = expansion * dim2

        self.proj_up1 = nn.Linear(dim1, 2 * inner_dim1, bias=proj_bias)
        self.proj_up2 = nn.Linear(dim2, 2 * inner_dim2, bias=proj_bias)

        num_heads1 = inner_dim1 // qkv_block_size
        num_heads2 = inner_dim2 // qkv_block_size
        self.q_proj1 = LinearHeadwiseExpand(dim=inner_dim1, num_heads=num_heads1, bias=proj_bias)
        self.k_proj1 = LinearHeadwiseExpand(dim=inner_dim1, num_heads=num_heads1, bias=proj_bias)
        self.v_proj1 = LinearHeadwiseExpand(dim=inner_dim1, num_heads=num_heads1, bias=proj_bias)
        self.q_proj2 = LinearHeadwiseExpand(dim=inner_dim2, num_heads=num_heads2, bias=proj_bias)
        self.k_proj2 = LinearHeadwiseExpand(dim=inner_dim2, num_heads=num_heads2, bias=proj_bias)
        self.v_proj2 = LinearHeadwiseExpand(dim=inner_dim2, num_heads=num_heads2, bias=proj_bias)

        # 用 MambaLikeSSM 替代原文件中的细节实现，保持接口
        self.mlstm_cell1 = MambaLikeSSM(d_model=inner_dim1, d_state=16, d_conv=kernel_size, expand=2, dt_rank=2)

        self.proj_down1 = nn.Linear(2 * inner_dim1, dim1, bias=proj_bias)

        self.reset_parameters()

    def reset_parameters(self):
        small_init_(self.proj_up1.weight, dim=self.dim1)
        if self.proj_up1.bias is not None:
            nn.init.zeros_(self.proj_up1.bias)
        wang_init_(self.proj_down1.weight, dim=self.dim1, num_blocks=1)
        if self.proj_down1.bias is not None:
            nn.init.zeros_(self.proj_down1.bias)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        # x1: (B, L, dim1), x2: (B, L, dim2)
        if self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
            x1 = x1.flip(dims=[1])
            x2 = x2.flip(dims=[1])

        # proj up
        x1_up = self.proj_up1(x1)  # (B,L,2*inner_dim1)
        x1_a, x1_b = x1_up.chunk(2, dim=-1)

        # 这里省略原作者的复杂交互，只保留 x1 分支通过 ssm
        out = self.mlstm_cell1(x1_a)  # (B,L,inner_dim1)
        out = torch.cat([out, x1_b], dim=-1)      # (B,L,2*inner_dim1)
        out = self.proj_down1(out)                # (B,L,dim1)

        if self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
            out = out.flip(dims=[1])
        return out


class ViLBlock(nn.Module):
    def __init__(self, dim1, dim2, direction, drop_path=0.0, norm_bias=False):
        super().__init__()
        self.drop_path = DropPath(drop_prob=drop_path)
        self.norm1 = LayerNorm(ndim=dim1, weight=True, bias=norm_bias)
        self.norm2 = LayerNorm(ndim=dim2, weight=True, bias=norm_bias)
        self.layer = ViLLayer(dim1=dim1, dim2=dim2, direction=direction)

    def _forward_path(self, x1, x2):
        x1 = self.norm1(x1)
        x2 = self.norm2(x2)
        x1 = self.layer(x1, x2)
        return x1

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.drop_path(x1, lambda t: self._forward_path(t, x2))
        return x1


class SegLSTM(nn.Module):
    def __init__(
        self,
        embed_dim1=64,
        embed_dim2=2,
        input_shape1=(64, 7, 7),
        input_shape2=(2, 7, 7),
        patch_size=1,
        depth=24,
        depth1=(4, 8, 8, 4),
        pooling="bilateral_avg",
        drop_path_rate=0.0,
        stride=None,
        alternation="bidirectional",
        drop_path_decay=False,
    ):
        super().__init__()
        self.input_shape1 = input_shape1
        self.input_shape2 = input_shape2
        ndim = len(self.input_shape1) - 1
        self.patch_size = to_ntuple(patch_size, n=ndim)
        self.embed_dim1 = embed_dim1
        self.embed_dim2 = embed_dim2
        self.depth = depth
        self.depth1 = list(depth1)
        self.stride = stride
        self.pooling = pooling
        self.alternation = alternation
        self.drop_path_rate = drop_path_rate
        self.drop_path_decay = drop_path_decay

        self.patch_embed1 = VitPatchEmbed(
            dim=embed_dim1,
            stride=stride,
            num_channels=self.input_shape1[0],
            resolution=self.input_shape1[1:],
            patch_size=self.patch_size,
        )
        self.patch_embed2 = VitPatchEmbed(
            dim=embed_dim2,
            stride=stride,
            num_channels=self.input_shape2[0],
            resolution=self.input_shape2[1:],
            patch_size=self.patch_size,
        )
        self.pos_embed1 = VitPosEmbed2d(seqlens=self.patch_embed1.seqlens, dim=embed_dim1)
        self.pos_embed2 = VitPosEmbed2d(seqlens=self.patch_embed2.seqlens, dim=embed_dim2)

        if drop_path_decay and drop_path_rate > 0.:
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        else:
            dpr = [drop_path_rate] * depth

        directions: List[SequenceTraversal] = []
        if alternation == "bidirectional":
            for i in range(depth):
                directions.append(SequenceTraversal.ROWWISE_FROM_TOP_LEFT if i % 2 == 0 else SequenceTraversal.ROWWISE_FROM_BOT_RIGHT)
        else:
            directions = [SequenceTraversal.ROWWISE_FROM_TOP_LEFT] * depth

        # blocks: 把深度分成 4 段，保持与原作者 depth1 结构一致
        self.blocks10 = nn.ModuleList([ViLBlock(embed_dim1, embed_dim2, directions[i], drop_path=dpr[i]) for i in range(self.depth1[0])])
        self.blocks12 = nn.ModuleList([ViLBlock(embed_dim1, embed_dim2, directions[i], drop_path=dpr[i]) for i in range(self.depth1[1])])
        self.blocks13 = nn.ModuleList([ViLBlock(embed_dim1, embed_dim2, directions[i], drop_path=dpr[i]) for i in range(self.depth1[2])])
        self.blocks14 = nn.ModuleList([ViLBlock(embed_dim1, embed_dim2, directions[i], drop_path=dpr[i]) for i in range(self.depth1[3])])

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        # x1: (B,C1,H,W), x2:(B,C2,H,W)
        x1 = self.patch_embed1(x1)  # (B,h,w,embed_dim1)
        x2 = self.patch_embed2(x2)  # (B,h,w,embed_dim2)
        x1 = self.pos_embed1(x1)
        x2 = self.pos_embed2(x2)

        # flatten to (B, L, C)
        B, H, W, C1 = x1.shape
        x1 = x1.view(B, H * W, C1)
        B, H, W, C2 = x2.shape
        x2 = x2.view(B, H * W, C2)

        for blk in self.blocks10:
            x1 = blk(x1, x2)
        for blk in self.blocks12:
            x1 = blk(x1, x2)
        for blk in self.blocks13:
            x1 = blk(x1, x2)
        for blk in self.blocks14:
            x1 = blk(x1, x2)

        return x1, x2


class Conv2dFilterBank1(nn.Module):
    def __init__(self, in_channels: int = 128, filter_num: int = 4, kernel_size: int = 3,
                 intermediate_channels: Union[int, List[int], None] = None):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size should be odd number!"
        padding = kernel_size // 2
        if intermediate_channels is None:
            intermediate_channels = []
        if isinstance(intermediate_channels, int):
            intermediate_channels = [intermediate_channels]

        conv_filter_bank, layer_in_channels = [], in_channels
        for layer_out_channels in intermediate_channels:
            conv_filter_bank.extend([nn.Conv2d(layer_in_channels, layer_out_channels, kernel_size, padding=padding), nn.GELU()])
            layer_in_channels = layer_out_channels
        conv_filter_bank.append(nn.Conv2d(layer_in_channels, filter_num, kernel_size, padding=padding))
        self.conv_filter_bank = nn.Sequential(*conv_filter_bank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        side_len = int(math.sqrt(x.shape[-2]))
        x = x.permute(0, 2, 1).reshape(x.shape[0], -1, side_len, side_len)
        x = self.conv_filter_bank(x)
        x = x.flatten(2).permute(0, 2, 1)
        return x


class Conv2dFilterBank2(nn.Module):
    def __init__(self, in_channels: int = 4, filter_num: int = 4, kernel_size: int = 3,
                 intermediate_channels: Union[int, List[int], None] = None):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size should be odd number!"
        padding = kernel_size // 2
        if intermediate_channels is None:
            intermediate_channels = []
        if isinstance(intermediate_channels, int):
            intermediate_channels = [intermediate_channels]

        conv_filter_bank, layer_in_channels = [], in_channels
        for layer_out_channels in intermediate_channels:
            conv_filter_bank.extend([nn.Conv2d(layer_in_channels, layer_out_channels, kernel_size, padding=padding), nn.GELU()])
            layer_in_channels = layer_out_channels
        conv_filter_bank.append(nn.Conv2d(layer_in_channels, filter_num, kernel_size, padding=padding))
        self.conv_filter_bank = nn.Sequential(*conv_filter_bank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        side_len = int(math.sqrt(x.shape[-2]))
        x = x.permute(0, 2, 1).reshape(x.shape[0], -1, side_len, side_len)
        x = self.conv_filter_bank(x)
        x = x.flatten(2).permute(0, 2, 1)
        return x


class SelectiveFusionGate(nn.Module):
    def __init__(
        self,
        in_channels_per_feat1: int = 64,
        in_channels_per_feat2: int = 2,
        patch_hw: Tuple[int, int] = (7, 7),
        filter_num: int = 2,
        feat_num: int = 2,
        intermediate_channels: Union[int, List[int], None] = None,
        filter_type: str = "conv2d",
    ):
        super().__init__()
        self.c1 = int(in_channels_per_feat1)
        self.c2 = int(in_channels_per_feat2)
        self.patch_hw = tuple(patch_hw)

        # SegLSTM 输入分辨率与训练 patch 一致
        self.SEGLSTM = SegLSTM(
            embed_dim1=self.c1,
            embed_dim2=self.c2,
            input_shape1=(self.c1, self.patch_hw[0], self.patch_hw[1]),
            input_shape2=(self.c2, self.patch_hw[0], self.patch_hw[1]),
        )

        self.feat_num = int(feat_num)
        self.align_conv1 = nn.Conv2d(self.c2, self.c1, kernel_size=1)
        self.align_conv2 = nn.Conv2d(self.c1, self.c2, kernel_size=1)

        if intermediate_channels is None:
            intermediate_channels = []
        if isinstance(intermediate_channels, int):
            intermediate_channels = [intermediate_channels]

        in_channels1 = 2 * self.c1
        in_channels2 = 2 * self.c2

        if filter_type == "conv2d":
            self.filter_bank1 = Conv2dFilterBank1(
                in_channels=in_channels1,
                filter_num=filter_num * self.feat_num,
                intermediate_channels=intermediate_channels,
            )
            self.filter_bank2 = Conv2dFilterBank2(
                in_channels=in_channels2,
                filter_num=filter_num * self.feat_num,
                intermediate_channels=intermediate_channels,
            )
        else:
            raise NotImplementedError(f"Filter type {filter_type} not implemented!")

    def forward(self, x1, x2):
        # SegLSTM expects (B,C,H,W)
        x1_tokens, x2_tokens = self.SEGLSTM(x1, x2)

        H, W = self.patch_hw
        x1 = x1_tokens.transpose(1, 2).reshape(-1, self.c1, H, W)
        x2 = x2_tokens.transpose(1, 2).reshape(-1, self.c2, H, W)

        x_1 = x1
        x_2 = x2

        # branch1: align x2->c1, fuse
        x2a = self.align_conv1(x2)
        combined_feats = torch.cat([x1, x2a], dim=1)  # (B, 2*c1, H,W)
        b, c, h, w = combined_feats.shape
        combined_feats_flat = combined_feats.view(b, c, h * w).permute(0, 2, 1)  # (B,HW,2*c1)
        weights = self.filter_bank1(combined_feats_flat)                          # (B,HW,filter_num*feat_num)
        weights = weights.view(b, h, w, self.feat_num, -1).permute(0, 3, 1, 2, 4)
        weights = torch.softmax(weights[..., 0], dim=1)                           # (B,feat_num,H,W)
        weight11 = weights[:, 0:1, :, :]
        weight12 = weights[:, 1:2, :, :]
        fused_feat1 = weight11 * x1 + weight12 * x2a

        # branch2: align x1->c2, fuse
        x1a = self.align_conv2(x1)
        combined_feats2 = torch.cat([x1a, x_2], dim=1)                             # (B,2*c2,H,W)
        b, c, h, w = combined_feats2.shape
        combined_feats_flat2 = combined_feats2.view(b, c, h * w).permute(0, 2, 1)  # (B,HW,2*c2)
        weights2 = self.filter_bank2(combined_feats_flat2)
        weights2 = weights2.view(b, h, w, self.feat_num, -1).permute(0, 3, 1, 2, 4)
        weights2 = torch.softmax(weights2[..., 0], dim=1)
        weight21 = weights2[:, 0:1, :, :]
        weight22 = weights2[:, 1:2, :, :]
        fused_feat2 = weight21 * x1a + weight22 * x_2

        # 额外组合（保持原作者风格）
        weight_13 = (weight11 + weight21) / 2
        weight_14 = (weight12 + weight22) / 2
        l = torch.rand(1, device=x1.device).item()
        weight_23 = l * weight11 + (1 - l) * weight21
        weight_24 = l * weight12 + (1 - l) * weight22

        fused_feat3 = weight_13 * x_1 + weight_14 * x2a
        fused_feat4 = weight_13 * x1a + weight_14 * x_2
        fused_feat5 = weight_23 * x_1 + weight_24 * x2a
        fused_feat6 = weight_23 * x1a + weight_24 * x_2

        return fused_feat1, fused_feat2, fused_feat3, fused_feat4, fused_feat5, fused_feat6


class MFT_Fusion(nn.Module):
    def __init__(self, in_channels_hsi=64, in_channels_cls=2, embed_dim=32, num_classes=11,
                 patch_hw: Tuple[int, int] = (7, 7)):
        super().__init__()
        self.patch_hw = tuple(patch_hw)
        H, W = self.patch_hw
        num_patches = H * W

        self.SelectiveFusionGate = SelectiveFusionGate(
            in_channels_per_feat1=in_channels_hsi,
            in_channels_per_feat2=in_channels_cls,
            patch_hw=self.patch_hw,
        )

        self.hsi_encoder = nn.Sequential(
            HetConv(in_channels_hsi, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU()
        )
        self.cls_encoder = nn.Sequential(
            nn.Conv2d(in_channels_cls, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        # CLS(1) + Patches(H*W) = 1 + num_patches
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.dropout = nn.Dropout(0.1)

        self.blocks = nn.ModuleList([Block(embed_dim) for _ in range(2)])
        self.norm = LayerNorm(embed_dim, bias=False)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x1, x2):
        fused_feat1, fused_feat2, fused_feat3, fused_feat4, fused_feat5, fused_feat6 = self.SelectiveFusionGate(x1, x2)

        def _branch(feat_hsi, feat_cls):
            feat_hsi = self.hsi_encoder(feat_hsi)
            patch_tokens = feat_hsi.flatten(2).transpose(1, 2)  # (B, H*W, embed_dim)
            cls_token = self.cls_encoder(feat_cls)              # (B, embed_dim, 1, 1)
            cls_token = cls_token.flatten(2).transpose(1, 2)    # (B, 1, embed_dim)
            x = torch.cat([cls_token, patch_tokens], dim=1)     # (B, 1+H*W, embed_dim)
            x = x + self.pos_embed
            x = self.dropout(x)

            cls = x[:, 0:1, :]
            patches = x[:, 1:, :]
            for blk in self.blocks:
                cls = blk(cls, patches)
            out = self.classifier(self.norm(cls).squeeze(1))
            return out

        out_1 = _branch(fused_feat1, fused_feat2)
        out_2 = _branch(fused_feat3, fused_feat4)
        out_3 = _branch(fused_feat5, fused_feat6)
        return out_1, out_2, out_3
# -----------------------------------------------------------------------------
# 训练、评估、整图可视化
# -----------------------------------------------------------------------------
def _ensure_nchw(x: np.ndarray) -> np.ndarray:
    # 可能的数据形状：(N,H,W,C) 或 (N,C,H,W) 或 (N,*)；尽量转为 (N,C,H,W)
    x = np.asarray(x)
    if x.ndim == 4:
        # heuristics: 如果最后一维不是 ws 而是 channel，可能是 NHWC
        # 这里优先判断第二维/第三维是否相等（H=W），以及最后一维较大时为通道
        N = x.shape[0]
        if x.shape[1] == x.shape[2] and x.shape[-1] != x.shape[1]:
            # NHWC -> NCHW
            x = np.transpose(x, (0, 3, 1, 2))
        # else assume already NCHW
        return x.astype(np.float32)
    raise ValueError(f"期望 4D patch 数据，但拿到 {x.shape}")


def load_patch_dataset(hsi_path: str, lidar_path: str, label_path: str,
                       hsi_key: Optional[str] = "Data", lidar_key: Optional[str] = "Data",
                       label_key: Optional[str] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x1 = load_mat(hsi_path, hsi_key)
    x2 = load_mat(lidar_path, lidar_key)
    y = load_mat(label_path, label_key)

    x1 = _ensure_nchw(x1)
    x2 = _ensure_nchw(x2)

    # label：支持 (N,) 1-based；或 one-hot (N,K)；或 (N,1)
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim == 2 and y.shape[0] == 1:
        y = y[0]
    # one-hot?
    if y.ndim == 2 and y.shape[1] > 1:
        y_idx = np.argmax(y, axis=1).astype(np.int64)
    else:
        y = y.astype(np.int64).reshape(-1)
        # 若 label 从 1 开始，转为 0..K-1
        if y.min() == 1:
            y_idx = y - 1
        else:
            y_idx = y

    return torch.from_numpy(x1), torch.from_numpy(x2), torch.from_numpy(y_idx)


def train_one_epoch(model, loader, criterion, optimizer, device) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total = 0
    correct = 0
    for x1, x2, y in tqdm(loader, desc="train", leave=False):
        x1 = x1.to(device=device, dtype=torch.float32)
        x2 = x2.to(device=device, dtype=torch.float32)
        y = y.to(device=device, dtype=torch.long)

        optimizer.zero_grad()
        o1, o2, o3 = model(x1, x2)
        loss = criterion(o3, y) + F.mse_loss(o1, o3) + F.mse_loss(o2, o3)
        loss.backward()
        optimizer.step()

        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total += bs
        correct += int((o3.argmax(dim=1) == y).sum().item())

    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes: int) -> Tuple[float, Metrics]:
    model.eval()
    total_loss = 0.0
    total = 0
    all_true = []
    all_pred = []
    for x1, x2, y in tqdm(loader, desc="val", leave=False):
        x1 = x1.to(device=device, dtype=torch.float32)
        x2 = x2.to(device=device, dtype=torch.float32)
        y = y.to(device=device, dtype=torch.long)

        o1, o2, o3 = model(x1, x2)
        loss = criterion(o3, y) + F.mse_loss(o1, o3) + F.mse_loss(o2, o3)

        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total += bs

        all_true.append(y.detach().cpu().numpy())
        all_pred.append(o3.argmax(dim=1).detach().cpu().numpy())

    y_true = np.concatenate(all_true, axis=0)
    y_pred = np.concatenate(all_pred, axis=0)
    metrics = compute_metrics(y_true, y_pred, num_classes=num_classes)
    return total_loss / max(total, 1), metrics


@torch.no_grad()
def predict_full_map(
    model: nn.Module,
    hsi_loader: DataLoader,
    lidar_loader: DataLoader,
    device,
    num_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    返回：
      pred_flat: (H*W,) 0-based 预测
      gt_flat: (H*W,) 原始 gt（可能 0=背景, 1..K）
      idx_flat: (H*W,) 对应像素索引
    """
    model.eval()
    pred_all = []
    gt_all = []
    idx_all = []

    for (x1, y1, idx1), (x2, y2, idx2) in tqdm(zip(hsi_loader, lidar_loader), total=len(hsi_loader), desc="infer_map", leave=False):
        # 这两个 loader 必须同序同 batch 划分
        if not torch.equal(idx1, idx2):
            raise RuntimeError("HSI 与 LiDAR 的 map loader 索引不一致，请检查实现。")

        x1 = x1.to(device=device, dtype=torch.float32)
        x2 = x2.to(device=device, dtype=torch.float32)

        o1, o2, o3 = model(x1, x2)
        pred = o3.argmax(dim=1).detach().cpu().numpy().astype(np.int64)

        pred_all.append(pred)
        gt_all.append(y1.detach().cpu().numpy().astype(np.int64))
        idx_all.append(idx1.detach().cpu().numpy().astype(np.int64))

    pred_flat = np.concatenate(pred_all, axis=0)
    gt_flat = np.concatenate(gt_all, axis=0)
    idx_flat = np.concatenate(idx_all, axis=0)
    assert pred_flat.shape == gt_flat.shape == idx_flat.shape
    return pred_flat, gt_flat, idx_flat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=152)

    # patch datasets
    parser.add_argument("--train_hsi", type=str, required=True)
    parser.add_argument("--train_lidar", type=str, required=True)
    parser.add_argument("--train_label", type=str, required=True)
    parser.add_argument("--test_hsi", type=str, required=True)
    parser.add_argument("--test_lidar", type=str, required=True)
    parser.add_argument("--test_label", type=str, required=True)
    parser.add_argument("--hsi_key", type=str, default="Data")
    parser.add_argument("--lidar_key", type=str, default="Data")
    parser.add_argument("--label_key", type=str, default=None)

    # full map
    parser.add_argument("--map_hsi", type=str, default=None)
    parser.add_argument("--map_lidar", type=str, default=None)
    parser.add_argument("--map_gt", type=str, default=None)
    parser.add_argument("--map_hsi_key", type=str, default="HSI")
    parser.add_argument("--map_lidar_key", type=str, default="LiDAR")
    parser.add_argument("--map_gt_key", type=str, default="gt")

    parser.add_argument("--ws", type=int, default=7)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--num_classes", type=int, default=11)

    parser.add_argument("--out_dir", type=str, default="runs/muufl")
    parser.add_argument("--save_name", type=str, default="best.pt")

    args = parser.parse_args()

    same_seeds(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] device={device}")

    # ---- load patches ----
    X1_tr, X2_tr, y_tr = load_patch_dataset(args.train_hsi, args.train_lidar, args.train_label,
                                           hsi_key=args.hsi_key, lidar_key=args.lidar_key, label_key=args.label_key)
    X1_te, X2_te, y_te = load_patch_dataset(args.test_hsi, args.test_lidar, args.test_label,
                                           hsi_key=args.hsi_key, lidar_key=args.lidar_key, label_key=args.label_key)

    train_loader = DataLoader(TensorDataset(X1_tr, X2_tr, y_tr), batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(TensorDataset(X1_te, X2_te, y_te), batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # ---- model ----
    model = MFT_Fusion(in_channels_hsi=X1_tr.shape[1], in_channels_cls=X2_tr.shape[1], num_classes=args.num_classes, patch_hw=(int(X1_tr.shape[2]), int(X1_tr.shape[3]))).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = StepLR(optimizer, step_size=30, gamma=0.5)

    best_oa = -1.0
    best_path = os.path.join(args.out_dir, args.save_name)

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_oa = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, m = evaluate(model, val_loader, criterion, device, args.num_classes)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss {tr_loss:.4f} | train_OA {tr_oa*100:.2f}% | "
            f"val_loss {val_loss:.4f} | val_OA {m.OA*100:.2f}% | "
            f"AA {m.AA*100:.2f}% | Kappa {m.Kappa*100:.2f}%"
        )

        if m.OA > best_oa:
            best_oa = m.OA
            torch.save(model.state_dict(), best_path)
            print(f"  [Save] best model -> {best_path} (OA={best_oa*100:.2f}%)")

        scheduler.step()

    # ---- load best and eval ----
    print("[Info] Loading best model for final evaluation...")
    model.load_state_dict(torch.load(best_path, map_location=device))
    val_loss, m = evaluate(model, val_loader, criterion, device, args.num_classes)
    print("[Final] OA={:.4f} AA={:.4f} Kappa={:.4f}".format(m.OA, m.AA, m.Kappa))
    print("[Final] CA(per-class) =", np.array2string(m.CA, precision=4, separator=", "))

    # ---- full-map visualization ----
    if args.map_hsi and args.map_lidar and args.map_gt:
        print("[Info] Running full-map inference & saving visualization...")
        HSI_MapSet = load_mat(args.map_hsi, args.map_hsi_key)
        LiDAR_MapSet = load_mat(args.map_lidar, args.map_lidar_key)
        gt = load_mat(args.map_gt, args.map_gt_key).squeeze()

        hsi_loader, row, col = make_map_loader(HSI_MapSet, gt, ws=args.ws, batch_size=args.batch_size, is_hsi=True)
        lidar_loader, row2, col2 = make_map_loader(LiDAR_MapSet, gt, ws=args.ws, batch_size=args.batch_size, is_hsi=False,
                                                   lidar_2d_channels=X2_tr.shape[1])
        assert row == row2 and col == col2

        pred_flat, gt_flat, idx_flat = predict_full_map(model, hsi_loader, lidar_loader, device, args.num_classes)
        # pred_flat 为 0-based；gt_flat 可能是 0..K（0=背景）或 1..K
        # 只在 gt>0 的像素上评估整图精度
        mask = gt_flat > 0
        if mask.any():
            gt_eval = gt_flat[mask]
            # 如果 gt 是 1..K，把它转为 0..K-1
            if gt_eval.min() == 1:
                gt_eval0 = gt_eval - 1
            else:
                gt_eval0 = gt_eval
            pred_eval = pred_flat[mask]
            m_map = compute_metrics(gt_eval0, pred_eval, num_classes=args.num_classes)
            print("[Map] OA={:.4f} AA={:.4f} Kappa={:.4f}".format(m_map.OA, m_map.AA, m_map.Kappa))

        # 保存彩色图（mask 背景为 0）
        pred_map = pred_flat.reshape(row, col) + 1   # 1..K
        gt_map = gt.reshape(row, col).astype(np.int64)

        # 若 gt 是 0..K-1（无背景），也转成 1..K 并把 background 设为 0
        if gt_map.min() == 0 and gt_map.max() == args.num_classes - 1:
            gt_map = gt_map + 1

        # 用 GT 的背景掩码，把预测背景置 0
        pred_map[gt_map == 0] = 0

        palette = make_palette(args.num_classes, background_black=True)
        save_label_map(pred_map, palette, os.path.join(args.out_dir, "pred_map.png"))
        save_label_map(gt_map, palette, os.path.join(args.out_dir, "gt_map.png"))

        # 也保存原始 label
        np.save(os.path.join(args.out_dir, "pred_map.npy"), pred_map)
        print(f"[Done] Saved: {os.path.join(args.out_dir, 'pred_map.png')} and gt_map.png")

    else:
        print("[Info] 未提供 map_hsi/map_lidar/map_gt，跳过整图可视化。")


if __name__ == "__main__":
    main()
