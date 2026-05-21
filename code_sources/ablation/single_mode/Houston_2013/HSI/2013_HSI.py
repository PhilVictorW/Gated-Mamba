# -*- coding: utf-8 -*-
"""
Houston_2013 HSI-only classification (7x7 patches, 144 channels) with ViL + Mamba + SFG head.
Includes numerous stability & training improvements:
- Robust MAT loading for Houston2013 HSI-only
- Fixed metrics computed over all classes (default 15)
- Validation distribution & confusion-matrix printing
- Removed accidental @torch.no_grad() on _seq2map (restores gradients)
- Fixed causal mask cache key in MatrixLSTMCell
- Mamba mixer dtype alignment (AMP-friendly)
- Channel-wise standardization (z-score) from training set
- Optional class imbalance handling (WeightedRandomSampler or class-weight CE)
- AdamW with parameter groups, cosine LR with warmup, AMP + grad clipping
- Save best checkpoint + richer markdown logging

NOTE: Requires your project utilities: vision_lstm_util (VitPatchEmbed, VitPosEmbed2d, DropPath)
and mamba_ssm (selective_scan_fn).

Author: integrated by ChatGPT (GPT-5 Thinking)
"""

import os
import math
from typing import Tuple, Optional
import numpy as np
import scipy.io as scio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

# Project-specific utilities
from vision_lstm_util import VitPatchEmbed, VitPosEmbed2d, DropPath
from einops import rearrange, repeat
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

# ========= Global =========
def same_seeds(seed=3):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

same_seeds(3)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 15  # Houston2013 uses 15 classes in common splits

# ========= Data (Houston_2013, HSI-only, 144ch, 7x7) =========
HOUSTON_DIR = "/home/wcy/CODE/gra_design/likyou_data"
HSI_TR_PATH = os.path.join(HOUSTON_DIR, "HSI_TrSet_reshaped.mat")
HSI_TE_PATH = os.path.join(HOUSTON_DIR, "HSI_TeSet_reshaped.mat")
Y_TR_PATH   = os.path.join(HOUSTON_DIR, "Y_train_reshaped.mat")
Y_TE_PATH   = os.path.join(HOUSTON_DIR, "Y_test_reshaped.mat")

def _safe_load_mat(path: str, key: Optional[str] = "Data"):
    """Load MATLAB .mat and fetch dataset by key. Print keys if missing."""
    md = scio.loadmat(path)
    keys = [k for k in md.keys() if not k.startswith("__")]
    if key not in md:
        print(f"[WARN] Key '{key}' not found in {os.path.basename(path)}. Available keys: {keys}")
        # fall back to first non-metadata key
        if keys:
            print(f"[INFO] Falling back to '{keys[0]}'")
            return md[keys[0]]
        raise KeyError(f"{path} has no data key '{key}'.")
    return md[key]

def _to_chw_numpy(x: np.ndarray, win: int = 7) -> np.ndarray:
    """Convert various saved layouts to (N,C,win,win) float32."""
    assert x.ndim in (2, 3, 4), f"Unsupported ndim={x.ndim}"
    if x.ndim == 4:
        # (N, C, H, W) or (N, H, W, C)
        if x.shape[1] == win and x.shape[2] == win:
            x = np.transpose(x, (0, 3, 1, 2))  # (N,7,7,C) -> (N,C,7,7)
        return x.astype(np.float32)
    if x.ndim == 3:
        # (N, win*win, C) or (N, C, win*win)
        if x.shape[1] == win * win:   # (N,49,C) -> (N,C,49)
            x = np.transpose(x, (0, 2, 1))
        N, C, P = x.shape
        assert P == win * win, f"bad P={P}, expected {win*win}"
        return x.reshape(N, C, win, win).astype(np.float32)
    # (N, C*win*win)
    N, D = x.shape
    assert D % (win * win) == 0, "cannot infer channels"
    C = D // (win * win)
    return x.reshape(N, C, win, win).astype(np.float32)

class HSIDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, win: int = 7, transform: Optional[nn.Module] = None):
        X = _to_chw_numpy(X, win=win)  # (N,C,7,7)
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y.astype(np.int64))
        self.transform = transform
        assert self.X.ndim == 4 and self.X.shape[-2:] == (win, win)

    def __len__(self): return self.X.shape[0]
    def __getitem__(self, idx):
        x = self.X[idx]
        if self.transform is not None:
            x = self.transform(x)
        return x, self.y[idx]

def load_houston_hsi():
    X_tr = _safe_load_mat(HSI_TR_PATH, key="Data")
    print("X_tr shape:", X_tr.shape)
    X_te = _safe_load_mat(HSI_TE_PATH, key="Data")
    print("X_te shape:", X_te.shape)
    y_tr = _safe_load_mat(Y_TR_PATH, key="Data").reshape(-1).astype(np.int64)
    print("y_tr shape:", y_tr.shape)
    y_te = _safe_load_mat(Y_TE_PATH, key="Data").reshape(-1).astype(np.int64)
    print("y_te shape:", y_te.shape)
    # Convert 1-based labels to 0-based if needed
    if y_tr.min() == 1 and y_te.min() == 1:
        y_tr -= 1
        y_te -= 1
    return X_tr, y_tr, X_te, y_te

# ========= Model (7x7 fixed) =========
class LayerNorm(nn.Module):
    def __init__(self, ndim: int, weight: bool = True, bias: bool = False, eps: float = 1e-5, residual_weight: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(ndim)) if weight else None
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
        self.eps = eps
        self.residual_weight = residual_weight
        self.ndim = ndim
        self.reset_parameters()

    @property
    def weight_proxy(self):
        if self.weight is None:
            return None
        return 1.0 + self.weight if self.residual_weight else self.weight

    def reset_parameters(self):
        if self.weight is not None:
            if self.residual_weight: nn.init.zeros_(self.weight)
            else: nn.init.ones_(self.weight)
        if self.bias is not None: nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self.ndim,), weight=self.weight_proxy, bias=self.bias, eps=self.eps)

def small_init_(param: torch.Tensor, dim: int) -> torch.Tensor:
    std = math.sqrt(2 / (5 * dim))
    torch.nn.init.normal_(param, mean=0.0, std=std)
    return param

def wang_init_(param: torch.Tensor, dim: int, num_blocks: int):
    std = 2 / num_blocks / math.sqrt(dim)
    torch.nn.init.normal_(param, mean=0.0, std=std)
    return param

class LinearHeadwiseExpand(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        dim_per_head = dim // num_heads
        self.weight = nn.Parameter(torch.empty(num_heads, dim_per_head, dim_per_head))
        self.bias = nn.Parameter(torch.empty(dim)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.weight.data, mean=0.0, std=math.sqrt(2 / 5 / self.weight.shape[-1]))
        if self.bias is not None: nn.init.zeros_(self.bias.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = rearrange(x, "... (h i) -> ... h i", h=self.num_heads)
        x = torch.einsum("... h i, h i o -> ... h o", x, self.weight)
        x = rearrange(x, "... h o -> ... (h o)")
        if self.bias is not None: x = x + self.bias
        return x

class MultiHeadLayerNorm(LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 4, "expect (B, NH, S, DH)"
        B, NH, S, DH = x.shape
        gn_in = x.transpose(1, 2).reshape(B * S, NH * DH)
        out = F.group_norm(gn_in, num_groups=NH, weight=self.weight_proxy, bias=self.bias, eps=self.eps)
        return out.view(B, S, NH, DH).transpose(1, 2)

def parallel_stabilized_simple(q, k, v, igate_preact, fgate_preact, lower_triangular_matrix=None, stabilize_rowwise=True, eps=1e-6):
    B, NH, S, DH = q.shape
    _dtype, _device = q.dtype, q.device
    log_fgates = F.logsigmoid(fgate_preact)
    if lower_triangular_matrix is None or S < lower_triangular_matrix.size(-1):
        ltr = torch.tril(torch.ones((S, S), dtype=torch.bool, device=_device))
    else:
        ltr = lower_triangular_matrix
    log_fgates_cumsum = torch.cat([torch.zeros((B, NH, 1, 1), dtype=_dtype, device=_device),
                                   torch.cumsum(log_fgates, dim=-2)], dim=-2)
    rep = log_fgates_cumsum.repeat(1, 1, 1, S + 1)
    _log_fg_matrix = rep - rep.transpose(-2, -1)
    log_fg_matrix = torch.where(ltr, _log_fg_matrix[:, :, 1:, 1:], -float("inf"))
    log_D_matrix = log_fg_matrix + igate_preact.transpose(-1, -2)
    if stabilize_rowwise:
        max_log_D, _ = torch.max(log_D_matrix, dim=-1, keepdim=True)
    else:
        max_log_D = torch.max(log_D_matrix.view(B, NH, -1), dim=-1, keepdim=True)[0].unsqueeze(-1)
    log_D_matrix_stabilized = log_D_matrix - max_log_D
    D_matrix = torch.exp(log_D_matrix_stabilized)
    k_scaled = k / math.sqrt(DH)
    qk = q @ k_scaled.transpose(-2, -1)
    C = qk * D_matrix
    normalizer = torch.maximum(C.sum(dim=-1, keepdim=True).abs(), torch.exp(-max_log_D))
    Cn = C / (normalizer + eps)
    return Cn @ v

class MatrixLSTMCell(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.igate = nn.Linear(3 * dim, num_heads)
        self.fgate = nn.Linear(3 * dim, num_heads)
        self.outnorm = MultiHeadLayerNorm(ndim=dim, weight=True, bias=False)
        self.causal_mask_cache = {}

    def reset_parameters(self):
        self.outnorm.reset_parameters()
        torch.nn.init.zeros_(self.fgate.weight)
        torch.nn.init.zeros_(self.igate.weight)
        torch.nn.init.normal_(self.igate.bias, mean=0.0, std=0.1)
        with torch.no_grad():
            self.fgate.bias.copy_(torch.linspace(3.0, 6.0, self.fgate.bias.shape[0]))

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        B, S, _ = q.shape
        if_input = torch.cat([q, k, v], dim=-1)
        q = q.view(B, S, self.num_heads, -1).transpose(1, 2)
        k = k.view(B, S, self.num_heads, -1).transpose(1, 2)
        v = v.view(B, S, self.num_heads, -1).transpose(1, 2)
        igate_preact = self.igate(if_input).transpose(-1, -2).unsqueeze(-1)
        fgate_preact = self.fgate(if_input).transpose(-1, -2).unsqueeze(-1)
        key = (S, str(q.device))
        if key in self.causal_mask_cache:
            causal = self.causal_mask_cache[key]
        else:
            causal = torch.tril(torch.ones(S, S, dtype=torch.bool, device=q.device))
            self.causal_mask_cache[key] = causal
        h = parallel_stabilized_simple(q, k, v, igate_preact, fgate_preact, causal)
        h = self.outnorm(h).transpose(1, 2).reshape(B, S, -1)
        return h

class MambaVisionMixer(nn.Module):
    # Keeps sequence length (L=49). Conv1d uses same padding (k=3,p=1).
    def __init__(self, d_model, d_state=16, d_conv=3, expand=2, dt_rank="auto",
                 dt_min=0.001, dt_max=0.1, dt_scale=1.0, dt_init_floor=1e-4,
                 conv_bias=True, bias=False, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.in_proj = nn.Linear(d_model, self.d_inner, bias=bias, **factory_kwargs)
        self.x_proj = nn.Linear(self.d_inner//2, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner//2, bias=True, **factory_kwargs)
        dt_init_std = self.dt_rank**-0.5 * dt_scale
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(torch.rand(self.d_inner//2, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        A = repeat(torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device), "n -> d n", d=self.d_inner//2).contiguous()
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner//2, device=device))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias, **factory_kwargs)
        self.conv1d_x = nn.Conv1d(self.d_inner//2, self.d_inner//2, kernel_size=d_conv, padding=1, groups=self.d_inner//2, bias=bool(conv_bias))
        self.conv1d_z = nn.Conv1d(self.d_inner//2, self.d_inner//2, kernel_size=d_conv, padding=1, groups=self.d_inner//2, bias=bool(conv_bias))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, L, _ = hidden_states.shape
        xz = self.in_proj(hidden_states)               # (B,L,d_inner)
        xz = rearrange(xz, "b l d -> b d l")
        x, z = xz.chunk(2, dim=1)
        A = -torch.exp(self.A_log.to(dtype=hidden_states.dtype))
        x = F.silu(self.conv1d_x(x))                   # (B,d_inner/2,L)
        z = F.silu(self.conv1d_z(z))
        x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
        dt, Bp, Cp = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = rearrange(self.dt_proj(dt), "(b l) d -> b d l", l=L)
        Bp = rearrange(Bp, "(b l) dstate -> b dstate l", l=L).contiguous()
        Cp = rearrange(Cp, "(b l) dstate -> b dstate l", l=L).contiguous()
        y = selective_scan_fn(x, dt, A, Bp, Cp, self.D.to(dtype=hidden_states.dtype), z=None,
                              delta_bias=self.dt_proj.bias.to(dtype=hidden_states.dtype),
                              delta_softplus=True, return_last_state=None)
        y = torch.cat([y, z], dim=1)
        y = rearrange(y, "b d l -> b l d")
        return self.out_proj(y)

class SequenceTraversal:
    ROWWISE_FROM_TOP_LEFT = "rowwise_from_top_left"
    ROWWISE_FROM_BOT_RIGHT = "rowwise_from_bot_right"

class ViLLayer(nn.Module):
    def __init__(self, dim, direction, expansion=2, qkv_block_size=4, proj_bias=False, conv_bias=True, kernel_size=4):
        super().__init__()
        assert dim % qkv_block_size == 0
        self.dim = dim
        self.direction = direction
        inner_dim = expansion * dim
        num_heads = inner_dim // qkv_block_size
        self.proj_up = nn.Linear(dim, 2 * inner_dim, bias=proj_bias)
        self.q_proj = LinearHeadwiseExpand(inner_dim, num_heads, bias=proj_bias)
        self.k_proj = LinearHeadwiseExpand(inner_dim, num_heads, bias=proj_bias)
        self.v_proj = LinearHeadwiseExpand(inner_dim, num_heads, bias=proj_bias)
        self.mamba = MambaVisionMixer(d_model=inner_dim)
        self.mlstm = MatrixLSTMCell(dim=inner_dim, num_heads=num_heads)
        self.learnable_skip = nn.Parameter(torch.ones(inner_dim))
        self.proj_down = nn.Linear(inner_dim, dim, bias=proj_bias)
        self.reset_parameters()

    def reset_parameters(self):
        small_init_(self.proj_up.weight, dim=self.dim)
        if self.proj_up.bias is not None: nn.init.zeros_(self.proj_up.bias)
        wang_init_(self.proj_down.weight, dim=self.dim, num_blocks=1)
        if self.proj_down.bias is not None: nn.init.zeros_(self.proj_down.bias)
        nn.init.ones_(self.learnable_skip)
        # Optional: initialize mlstm/mamba submodules if desired
        # self.mlstm.reset_parameters()  # only if you add such method

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
            x = x.flip(dims=[1])
        x_inner = self.proj_up(x)
        x_mlstm, z = torch.chunk(x_inner, chunks=2, dim=-1)
        x_mlstm_conv_act = self.mamba(x_mlstm)
        q = self.q_proj(x_mlstm_conv_act)
        k = self.k_proj(x_mlstm_conv_act)
        v = self.v_proj(x_mlstm)
        h_tilde = self.mlstm(q, k, v)
        h_tilde_skip = h_tilde + (self.learnable_skip * x_mlstm_conv_act)
        h = h_tilde_skip * F.silu(z)
        x = self.proj_down(h)
        if self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
            x = x.flip(dims=[1])
        return x

class ViLBlock(nn.Module):
    def __init__(self, dim, direction, drop_path=0.0, norm_bias=False):
        super().__init__()
        self.drop_path = DropPath(drop_prob=drop_path)
        self.norm = LayerNorm(ndim=dim, weight=True, bias=norm_bias)
        self.layer = ViLLayer(dim=dim, direction=direction)

    def _forward(self, x): return self.layer(self.norm(x))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # NOTE: DropPath here assumes project-specific API of (x, fn). Keep as-is.
        return self.drop_path(x, self._forward)

class SegLSTM(nn.Module):
    def __init__(self, embed_dim1: int, input_shape1: Tuple[int, int, int] = (144, 7, 7),
                 patch_size: int = 1, depth: int = 24, depth1: Tuple[int, int, int, int] = (4, 8, 8, 4),
                 drop_path_rate: float = 0.0, drop_path_decay: bool = False):
        super().__init__()
        assert sum(depth1) == depth
        self.embed_dim1 = embed_dim1
        self.input_shape1 = input_shape1
        self.patch_size = patch_size
        self.patch_embed1 = VitPatchEmbed(dim=embed_dim1, stride=None, num_channels=input_shape1[0], resolution=input_shape1[1:], patch_size=patch_size)
        self.pos_embed1 = VitPosEmbed2d(seqlens=self.patch_embed1.seqlens, dim=embed_dim1)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)] if (drop_path_decay and drop_path_rate>0) else [drop_path_rate]*depth
        directions = [SequenceTraversal.ROWWISE_FROM_TOP_LEFT if i % 2 == 0 else SequenceTraversal.ROWWISE_FROM_BOT_RIGHT for i in range(depth)]
        off = 0
        self.blocks11 = nn.ModuleList([ViLBlock(embed_dim1, directions[off+i], dpr[off+i]) for i in range(depth1[0])])
        off += depth1[0]
        self.blocks12 = nn.ModuleList([ViLBlock(embed_dim1, directions[off+i], dpr[off+i]) for i in range(depth1[1])])
        off += depth1[1]
        self.blocks13 = nn.ModuleList([ViLBlock(embed_dim1, directions[off+i], dpr[off+i]) for i in range(depth1[2])])
        off += depth1[2]
        self.blocks14 = nn.ModuleList([ViLBlock(embed_dim1, directions[off+i], dpr[off+i]) for i in range(depth1[3])])

    def forward(self, x1: torch.Tensor):
        B, C, H, W = x1.shape
        assert (C, H, W) == (self.embed_dim1, 7, 7), f"expect (B,{self.embed_dim1},7,7) got {x1.shape}"
        x1 = self.patch_embed1(x1)     # -> add token dim
        x1 = self.pos_embed1(x1)
        # Normalize to (B,49,C)
        if x1.dim() == 4 and x1.shape[1] == self.embed_dim1:
            x1 = x1.permute(0, 2, 3, 1)  # BHWC
        b, h, w, d = x1.shape
        x1 = x1.view(b, h * w, d)       # (B,49,C)
        for blk in self.blocks11: x1 = blk(x1)
        for blk in self.blocks12: x1 = blk(x1)
        for blk in self.blocks13: x1 = blk(x1)
        for blk in self.blocks14: x1 = blk(x1)
        return x1

class SelectiveFusionGateSingle(nn.Module):
    # Single-modality gated fusion: original x vs SegLSTM(x)
    def __init__(self, in_channels: int, size1: Tuple[int, int, int] = (144, 7, 7), inter_channels=(288,)):
        super().__init__()
        assert size1[0] == in_channels and size1[1:] == (7, 7)
        self.seglstm = SegLSTM(embed_dim1=in_channels, input_shape1=size1)
        layers, last = [], 2 * in_channels
        for ch in inter_channels:
            layers += [nn.Conv2d(last, ch, kernel_size=3, padding=1, bias=False),
                       nn.BatchNorm2d(ch),
                       nn.ReLU(inplace=True)]
            last = ch
        layers += [nn.Conv2d(last, 2, kernel_size=1, bias=True)]
        self.gate = nn.Sequential(*layers)

    # NOTE: keep gradients enabled (no @torch.no_grad!)
    def _seq2map(self, x_seq: torch.Tensor, target_hw=(7, 7)) -> torch.Tensor:
        B, N, C = x_seq.shape     # (B,49,C)
        side = int(math.sqrt(N))
        x_map = x_seq.permute(0, 2, 1).reshape(B, C, side, side)  # (B,C,7,7)
        if (side, side) != target_hw:
            x_map = F.interpolate(x_map, size=target_hw, mode='bilinear', align_corners=False)
        return x_map

    def forward(self, x: torch.Tensor):
        assert x.ndim == 4 and x.shape[-2:] == (7, 7), f"x must be (B,C,7,7), got {x.shape}"
        x_seq = self.seglstm(x)                 # (B,49,C)
        x_refined = self._seq2map(x_seq, (7, 7))# (B,C,7,7)
        gates = self.gate(torch.cat([x, x_refined], dim=1))  # (B,2,7,7)
        weights = torch.softmax(gates, dim=1)
        a, b = weights[:, 0:1], weights[:, 1:2]
        fused = a * x + b * x_refined
        return fused, weights, x_refined

class MFT_Fusion_HSI(nn.Module):
    # HSI-only head:
    # - SFG (x vs SegLSTM(x)) -> 1x1 reduce -> 1x1 classifier -> GAP
    def __init__(self, in_dim: int, out_dim: int, input_shape1=(144, 7, 7), embed_dim=36):
        super().__init__()
        self.sfg = SelectiveFusionGateSingle(in_channels=in_dim, size1=tuple(input_shape1),
                                             inter_channels=(max(32, in_dim // 2),))
        self.reduce_conv = nn.Sequential(
            nn.Conv2d(in_dim, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(embed_dim, out_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fused, _, _ = self.sfg(x)                 # (B,C,7,7)
        z = self.reduce_conv(fused)               # (B,embed,7,7)
        out_map = self.classifier(z)              # (B,num_classes,7,7)
        logits = F.adaptive_avg_pool2d(out_map, (1, 1)).flatten(1)  # (B,num_classes)
        return logits

# ========= Metrics =========
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 15):
    labels = np.arange(num_classes)
    cm = confusion_matrix(y_true, y_pred, labels=labels).astype(np.int64)
    overall_acc = (np.trace(cm) / max(cm.sum(), 1))
    row_sum = cm.sum(axis=1)
    per_class_acc = np.divide(np.diag(cm), np.maximum(row_sum, 1), where=(row_sum>=0))
    aa = float(np.nanmean(per_class_acc))
    true_total = cm.sum(axis=1)
    pred_total = cm.sum(axis=0)
    sample_total = cm.sum()
    pe = np.sum(true_total * pred_total) / (sample_total * sample_total + 1e-12) if sample_total > 0 else 0.0
    kappa = (overall_acc - pe) / (1 - pe + 1e-12) if sample_total > 0 else 0.0
    return overall_acc, aa, kappa, per_class_acc, cm

# ========= Normalization =========
class Standardize(nn.Module):
    def __init__(self, mean: torch.Tensor, std: torch.Tensor, eps=1e-6):
        super().__init__()
        self.register_buffer("mean", mean.view(1, -1, 1, 1))
        self.register_buffer("std",  std.view(1, -1, 1, 1))
        self.eps = eps
    def forward(self, x):  # x: (B,C,H,W)
        return (x - self.mean) / (self.std + self.eps)

# ========= Optimizer helpers =========
def add_wd(module: nn.Module, wd: float, skip=('bias','norm','bn','layernorm','batchnorm')):
    decayed, no_decay = [], []
    for n,p in module.named_parameters():
        if not p.requires_grad: continue
        if (p.ndim == 1) or any(s in n.lower() for s in skip):
            no_decay.append(p)
        else:
            decayed.append(p)
    return [{'params': decayed, 'weight_decay': wd}, {'params': no_decay, 'weight_decay': 0.0}]

# ========= Train =========
def train(model, train_loader, criterion, optimizer, val_loader, epochs, md_path, lr_scheduler=None, use_amp=True):
    os.makedirs(os.path.dirname(md_path), exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("| Epoch | Train Loss | Val Loss | Train OA (%) | Val OA (%) | AA (%) | Kappa (%) |\n")
        f.write("|------:|-----------:|---------:|-------------:|-----------:|-------:|----------:|\n")

    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and torch.cuda.is_available()))
    best_oa = 0.0
    best_path = md_path.replace(".md", "_best.pt")

    for epoch in range(1, epochs + 1):
        # ---- Train ----
        model.train()
        total_loss, total_correct, total_num = 0.0, 0, 0
        for xb, yb in tqdm(train_loader, total=len(train_loader), leave=False, desc=f"Train {epoch}"):
            xb = xb.to(device, non_blocking=True).float()
            yb = yb.to(device, non_blocking=True).long()
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(use_amp and torch.cuda.is_available())):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * yb.size(0)
            total_correct += (logits.argmax(1) == yb).sum().item()
            total_num += yb.size(0)

        if lr_scheduler is not None:
            lr_scheduler.step()

        train_loss = total_loss / max(total_num, 1)
        train_oa = total_correct / max(total_num, 1)

        # ---- Val ----
        model.eval()
        val_total_loss, y_true_all, y_pred_all = 0.0, [], []
        with torch.no_grad():
            for xb, yb in tqdm(val_loader, total=len(val_loader), leave=False, desc=f"Val {epoch}"):
                xb = xb.to(device, non_blocking=True).float()
                yb = yb.to(device, non_blocking=True).long()
                logits = model(xb)
                val_total_loss += criterion(logits, yb).item() * yb.size(0)
                y_true_all.append(yb.cpu().numpy())
                y_pred_all.append(logits.argmax(1).cpu().numpy())
        val_loss = val_total_loss / len(val_loader.dataset)
        y_true = np.concatenate(y_true_all, axis=0)
        y_pred = np.concatenate(y_pred_all, axis=0)
        oa, aa, kappa, per_cls, cm = compute_metrics(y_true, y_pred, num_classes=num_classes)

        # Debug: distributions
        vals, cnts = np.unique(y_true, return_counts=True)
        print("[VAL] label distribution:", dict(zip(vals.tolist(), cnts.tolist())))
        vals, cnts = np.unique(y_pred, return_counts=True)
        print("[VAL] pred  distribution:", dict(zip(vals.tolist(), cnts.tolist())))
        print("[VAL] confusion matrix:\n", cm)

        # ---- Log ----
        with open(md_path, "a", encoding="utf-8") as f:
            f.write(f"| {epoch} | {train_loss:.4f} | {val_loss:.4f} | {train_oa*100:.2f} | {oa*100:.2f} | {aa*100:.2f} | {kappa*100:.2f} |\n")
            f.write(f"\nPer-class Acc: {np.array2string(per_cls, precision=3)}\n")
            f.write(f"Confusion Matrix:\n{cm}\n")

        print(f"Epoch {epoch:03d} | TrainLoss {train_loss:.4f} | ValLoss {val_loss:.4f} | "
              f"TrainOA {train_oa*100:.2f}% | ValOA {oa*100:.2f}% | AA {aa*100:.2f}% | Kappa {kappa*100:.2f}%")

        # Save best
        if oa > best_oa:
            best_oa = oa
            torch.save({"epoch": epoch, "model": model.state_dict()}, best_path)

    print(f"[Done] Best Val OA = {best_oa*100:.2f}% | saved: {best_path}")

# ========= Main =========
if __name__ == "__main__":
    # Load data
    X_tr, y_tr, X_te, y_te = load_houston_hsi()

    # Compute per-channel mean/std on training set for standardization
    Xtr_chw = torch.from_numpy(_to_chw_numpy(X_tr)).float()  # (N,C,7,7)
    mean = Xtr_chw.mean(dim=(0,2,3))
    std  = Xtr_chw.std(dim=(0,2,3))
    norm = Standardize(mean, std)

    # Datasets/loaders
    tr_ds = HSIDataset(X_tr, y_tr, win=7, transform=norm)
    te_ds = HSIDataset(X_te, y_te, win=7, transform=norm)

    # Optional: class imbalance handling. Choose one of the following:
    USE_WEIGHTED_SAMPLER = True     # (a) weighted sampler (recommended when imbalance is high)
    USE_WEIGHTED_CE      = False    # (b) class-weighted CE (set True to enable)

    if USE_WEIGHTED_SAMPLER:
        cls_vals, cls_cnts = np.unique(y_tr, return_counts=True)
        w_per_cls = {c: 1.0/max(n,1) for c,n in zip(cls_vals, cls_cnts)}
        sample_weights = np.array([w_per_cls.get(int(yi), 0.0) for yi in y_tr], dtype=np.float32)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(tr_ds, batch_size=32, sampler=sampler, drop_last=False,
                                  num_workers=4, pin_memory=True, persistent_workers=True)
    else:
        train_loader = DataLoader(tr_ds, batch_size=32, shuffle=True, drop_last=False,
                                  num_workers=4, pin_memory=True, persistent_workers=True)

    val_loader   = DataLoader(te_ds, batch_size=64, shuffle=False, drop_last=False,
                              num_workers=4, pin_memory=True, persistent_workers=True)

    # Model (input channels=144, output classes=15, patch=7x7, embed_dim=36)
    in_dim = tr_ds[0][0].shape[0]
    assert in_dim == 144, f"expected 144-channel HSI, but got {in_dim}"
    model = MFT_Fusion_HSI(in_dim=in_dim, out_dim=num_classes, input_shape1=(in_dim, 7, 7), embed_dim=36).to(device)

    # Loss
    if USE_WEIGHTED_CE:
        cls_vals, cls_cnts = np.unique(y_tr, return_counts=True)
        weights = np.zeros(num_classes, dtype=np.float32)
        weights[cls_vals] = 1.0/np.maximum(cls_cnts, 1)
        weights = weights/weights.sum()*len(weights)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    else:
        criterion = nn.CrossEntropyLoss()

    # Optimizer (AdamW with parameter groups), Scheduler (warmup + cosine), AMP
    optimizer = torch.optim.AdamW(add_wd(model, wd=5e-4), lr=1e-3, betas=(0.9, 0.999))
    epochs = 200
    warmup_epochs = 5
    main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-2, total_steps=warmup_epochs)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, main_scheduler], milestones=[warmup_epochs])

    # Train & evaluate
    md_path = "/home/wcy/CODE/tcsvt/code_sources/single_mode/Houston_2013/HSI/Houston_2013_HSI_only.md"
    train(model, train_loader, criterion.to(device), optimizer, val_loader, epochs=epochs, md_path=md_path, lr_scheduler=scheduler, use_amp=True)
