import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2" 
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.io as scio
import matplotlib.pyplot as plt
from tqdm import tqdm
import einops
from einops import rearrange, repeat

# -----------------------------------------------------------------------
# [IMPORTANT] ��������
# ��ȷ����Ļ����а�װ�� mamba_ssm, timm �� einops
# ���� vision_lstm_util.py �ڵ�ǰĿ¼�»� PYTHONPATH ��
# -----------------------------------------------------------------------
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from vision_lstm_util import interpolate_sincos, to_ntuple, VitPatchEmbed, VitPosEmbed2d, DropPath

# =======================================================================
# Part 1: ģ�Ͷ��� (�� Houston_2013_77.txt ��ȡ)
# =======================================================================

class HetConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None):
        super(HetConv, self).__init__()
        self.gwc = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, groups=out_channels, padding=kernel_size//2, stride=stride)
        self.pwc = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
    def forward(self, x):
        return self.gwc(x) + self.pwc(x)

class MCrossAttention(nn.Module):
    def __init__(self, dim, num_heads=6, qkv_bias=False, qk_scale=None, attn_drop=0.1, proj_drop=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // self.num_heads
        self.scale =  self.head_dim ** -0.5
        self.wq = nn.Linear(dim, dim, bias=qkv_bias)
        self.wk = nn.Linear(dim, dim, bias=qkv_bias)
        self.wv = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, cls_token, patch_tokens):
        B, N, C = patch_tokens.shape
        q = self.wq(cls_token).view(B, 1, self.num_heads, C // self.num_heads).transpose(1, 2)
        k = self.wk(patch_tokens).view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)
        v = self.wv(patch_tokens).view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2)
        x=einops.rearrange(x, 'b c h w -> b c (h w) ')
        x = self.proj_drop(x)
        return x

class Block(nn.Module):
    def __init__(self, dim):
        super(Block, self).__init__()
        self.norm1 = LayerNorm(dim)
        self.attn = MCrossAttention(dim)
        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, dim),
            nn.Dropout(0.1)
        )
    def forward(self, cls_token, patch_tokens):
        h = cls_token
        cls_token = self.norm1(cls_token)
        cls_token = self.attn(cls_token, patch_tokens) + h
        h = cls_token
        cls_token = self.norm2(cls_token)
        cls_token = self.mlp(cls_token) + h
        return cls_token

from enum import Enum
class SequenceTraversal(Enum):
    ROWWISE_FROM_TOP_LEFT = "rowwise_from_top_left"
    ROWWISE_FROM_BOT_RIGHT = "rowwise_from_bot_right"

def bias_linspace_init_(param: torch.Tensor, start: float = 3.4, end: float = 6.0) -> torch.Tensor:
    assert param.dim() == 1
    n_dims = param.shape[0]
    init_vals = torch.linspace(start, end, n_dims)
    with torch.no_grad():
        param.copy_(init_vals)
    return param

def small_init_(param: torch.Tensor, dim: int) -> torch.Tensor:
    std = math.sqrt(2 / (5 * dim))
    torch.nn.init.normal_(param, mean=0.0, std=std)
    return param

def wang_init_(param: torch.Tensor, dim: int, num_blocks: int):
    std = 2 / num_blocks / math.sqrt(dim)
    torch.nn.init.normal_(param, mean=0.0, std=std)
    return param

def parallel_stabilized_simple(queries, keys, values, igate_preact, fgate_preact, lower_triangular_matrix=None, stabilize_rowwise=True, eps=1e-6):
    B, NH, S, DH = queries.shape
    _dtype, _device = queries.dtype, queries.device
    log_fgates = torch.nn.functional.logsigmoid(fgate_preact)
    if lower_triangular_matrix is None or S < lower_triangular_matrix.size(-1):
        ltr = torch.tril(torch.ones((S, S), dtype=torch.bool, device=_device))
    else:
        ltr = lower_triangular_matrix
    log_fgates_cumsum = torch.cat([torch.zeros((B, NH, 1, 1), dtype=_dtype, device=_device), torch.cumsum(log_fgates, dim=-2)], dim=-2)
    rep_log_fgates_cumsum = log_fgates_cumsum.repeat(1, 1, 1, S + 1)
    _log_fg_matrix = rep_log_fgates_cumsum - rep_log_fgates_cumsum.transpose(-2, -1)
    log_fg_matrix = torch.where(ltr, _log_fg_matrix[:, :, 1:, 1:], -float("inf"))
    log_D_matrix = log_fg_matrix + igate_preact.transpose(-2, -1)
    if stabilize_rowwise:
        max_log_D, _ = torch.max(log_D_matrix, dim=-1, keepdim=True)
    else:
        max_log_D = torch.max(log_D_matrix.view(B, NH, -1), dim=-1, keepdim=True)[0].unsqueeze(-1)
    log_D_matrix_stabilized = log_D_matrix - max_log_D
    D_matrix = torch.exp(log_D_matrix_stabilized)
    keys_scaled = keys / math.sqrt(DH)
    qk_matrix = queries @ keys_scaled.transpose(-2, -1)
    C_matrix = qk_matrix * D_matrix
    normalizer = torch.maximum(C_matrix.sum(dim=-1, keepdim=True).abs(), torch.exp(-max_log_D))
    C_matrix_normalized = C_matrix / (normalizer + eps)
    h_tilde_state = C_matrix_normalized @ values
    return h_tilde_state

class LinearHeadwiseExpand(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        dim_per_head = dim // num_heads
        self.weight = nn.Parameter(torch.empty(num_heads, dim_per_head, dim_per_head))
        if bias:
            self.bias = nn.Parameter(torch.empty(dim))
        else:
            self.bias = None
        self.reset_parameters()
    def reset_parameters(self):
        nn.init.normal_(self.weight.data, mean=0.0, std=math.sqrt(2 / 5 / self.weight.shape[-1]))
        if self.bias is not None:
            nn.init.zeros_(self.bias.data)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = einops.rearrange(x, "... (nh d) -> ... nh d", nh=self.num_heads)
        x = einops.einsum(x, self.weight, "... nh d, nh out_d d -> ... nh out_d")
        x = einops.rearrange(x, "... nh out_d -> ... (nh out_d)")
        if self.bias is not None:
            x = x + self.bias
        return x

class CausalConv1d(nn.Module):
    def __init__(self, dim, kernel_size=3, bias=True):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.bias = bias
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(in_channels=dim, out_channels=dim, kernel_size=kernel_size, padding=self.pad, groups=dim, bias=bias)
        self.reset_parameters()
    def reset_parameters(self):
        self.conv.reset_parameters()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x=x.transpose(1,2)
        x = self.conv(x)
        x = x[:, :, :-self.pad]
        x=x.transpose(1,2)
        return x

class LayerNorm(nn.Module):
    def __init__(self, ndim=-1, weight=True, bias=False, eps=1e-5, residual_weight=True):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(ndim)) if weight else None
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
        self.eps = eps
        self.residual_weight = residual_weight
        self.ndim = ndim
        self.reset_parameters()
    @property
    def weight_proxy(self):
        if self.weight is None: return None
        if self.residual_weight: return 1.0 + self.weight
        else: return self.weight
    def forward(self, x):
        return F.layer_norm(x, normalized_shape=(self.ndim,), weight=self.weight_proxy, bias=self.bias, eps=self.eps)
    def reset_parameters(self):
        if self.weight_proxy is not None:
            if self.residual_weight: nn.init.zeros_(self.weight)
            else: nn.init.ones_(self.weight)
        if self.bias is not None: nn.init.zeros_(self.bias)

class MultiHeadLayerNorm(LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, NH, S, DH = x.shape
        gn_in_1 = x.transpose(1, 2)
        gn_in_2 = gn_in_1.reshape(B * S, NH * DH)
        out = F.group_norm(gn_in_2, num_groups=NH, weight=self.weight_proxy, bias=self.bias, eps=self.eps)
        out = out.view(B, S, NH, DH).transpose(1, 2)
        return out

class MatrixLSTMCell(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.igate = nn.Linear(3 * dim, num_heads)
        self.fgate = nn.Linear(3 * dim, num_heads)
        self.outnorm = MultiHeadLayerNorm(ndim=dim, weight=True, bias=False)
        self.causal_mask_cache = {}
        self.reset_parameters()
    def forward(self, q, k, v):
        B, S, _ = q.shape
        if_gate_input = torch.cat([q, k, v], dim=-1)
        q = q.view(B, S, self.num_heads, -1).transpose(1, 2)
        k = k.view(B, S, self.num_heads, -1).transpose(1, 2)
        v = v.view(B, S, self.num_heads, -1).transpose(1, 2)
        igate_preact = self.igate(if_gate_input).transpose(-1, -2).unsqueeze(-1)
        fgate_preact = self.fgate(if_gate_input).transpose(-1, -2).unsqueeze(-1)
        if S in self.causal_mask_cache:
            causal_mask = self.causal_mask_cache[(S, str(q.device))]
        else:
            causal_mask = torch.tril(torch.ones(S, S, dtype=torch.bool, device=q.device))
            self.causal_mask_cache[(S, str(q.device))] = causal_mask
        h_state = parallel_stabilized_simple(queries=q, keys=k, values=v, igate_preact=igate_preact, fgate_preact=fgate_preact, lower_triangular_matrix=causal_mask)
        h_state_norm = self.outnorm(h_state)
        h_state_norm = h_state_norm.transpose(1, 2).reshape(B, S, -1)
        return h_state_norm
    def reset_parameters(self):
        self.outnorm.reset_parameters()
        torch.nn.init.zeros_(self.fgate.weight)
        bias_linspace_init_(self.fgate.bias, start=3.0, end=6.0)
        torch.nn.init.zeros_(self.igate.weight)
        torch.nn.init.normal_(self.igate.bias, mean=0.0, std=0.1)

class MambaVisionMixer(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank="auto", dt_min=0.001, dt_max=0.1, dt_init="random", dt_scale=1.0, dt_init_floor=1e-4, conv_bias=True, bias=False, use_fast_path=True, layer_idx=None, device=None, dtype=None):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.use_fast_path = use_fast_path
        self.layer_idx = layer_idx
        self.in_proj = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)    
        self.x_proj = nn.Linear(self.d_inner//2, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner//2, bias=True, **factory_kwargs)
        dt_init_std = self.dt_rank**-0.5 * dt_scale
        if dt_init == "constant": nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random": nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else: raise NotImplementedError
        dt = torch.exp(torch.rand(self.d_inner//2, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad(): self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True
        A = repeat(torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device), "n -> d n", d=self.d_inner//2).contiguous()
        A_log = torch.log(A)
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.conv1d_x = nn.Conv1d(in_channels=self.d_inner//2, out_channels=self.d_inner//2, bias=conv_bias//2, kernel_size=d_conv, groups=self.d_inner//2, **factory_kwargs)
        self.conv1d_z = nn.Conv1d(in_channels=self.d_inner//2, out_channels=self.d_inner//2, bias=conv_bias//2, kernel_size=d_conv, groups=self.d_inner//2, **factory_kwargs)
    def forward(self, hidden_states,D):
        _, seqlen, _ = hidden_states.shape
        xz = self.in_proj(hidden_states)
        xz = rearrange(xz, "b l d -> b d l")
        x, z = xz.chunk(2, dim=1)
        A = -torch.exp(self.A_log.float())
        x = F.silu(F.conv1d(input=x, weight=self.conv1d_x.weight, bias=self.conv1d_x.bias, padding='same', groups=self.d_inner//2))
        z = F.silu(F.conv1d(input=z, weight=self.conv1d_z.weight, bias=self.conv1d_z.bias, padding='same', groups=self.d_inner//2))
        x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = rearrange(self.dt_proj(dt), "(b l) d -> b d l", l=seqlen)
        B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        y = selective_scan_fn(x, dt, A, B, C, D.float(), z, delta_bias=self.dt_proj.bias.float(), delta_softplus=True, return_last_state=None)
        y = torch.cat([y, z], dim=1)
        y = rearrange(y, "b d l -> b l d")
        out = self.out_proj(y)
        return out

class ViLLayer(nn.Module):
    def __init__(self, dim1, dim2, direction, expansion=2, qkv_block_size=1, proj_bias=False, conv_bias=True, kernel_size=4):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.direction = direction
        inner_dim1 = expansion * dim1
        inner_dim2 = expansion * dim2
        self.conv1 = nn.Linear(inner_dim1,inner_dim2)
        self.conv2 = nn.Linear(inner_dim2,inner_dim1)
        num_heads1 = inner_dim1 // qkv_block_size
        num_heads2 = inner_dim2 // qkv_block_size
        self.GAP=nn.AdaptiveAvgPool1d(1)
        self.proj_up1 = nn.Linear(in_features=dim1, out_features=2 * inner_dim1, bias=proj_bias)
        self.proj_up2 = nn.Linear(in_features=dim2, out_features=2 * inner_dim2, bias=proj_bias)
        self.q_proj1 = LinearHeadwiseExpand(dim=inner_dim1, num_heads=num_heads1, bias=proj_bias)
        self.k_proj1 = LinearHeadwiseExpand(dim=inner_dim1, num_heads=num_heads1, bias=proj_bias)
        self.v_proj1 = LinearHeadwiseExpand(dim=inner_dim1, num_heads=num_heads1, bias=proj_bias)
        self.q_proj2 = LinearHeadwiseExpand(dim=inner_dim2, num_heads=num_heads2, bias=proj_bias)
        self.k_proj2 = LinearHeadwiseExpand(dim=inner_dim2, num_heads=num_heads2, bias=proj_bias)
        self.v_proj2 = LinearHeadwiseExpand(dim=inner_dim2, num_heads=num_heads2, bias=proj_bias)
        self.mlstm_cell1 = MatrixLSTMCell(dim=inner_dim1, num_heads=inner_dim1 // qkv_block_size)
        self.mlstm_cell2 = MatrixLSTMCell(dim=inner_dim2, num_heads=inner_dim2 // qkv_block_size)
        self.Mamba1 = MambaVisionMixer(d_model=inner_dim1)
        self.proj_down1 = nn.Linear(in_features=inner_dim1, out_features=dim1, bias=proj_bias)

    def forward(self, x1: torch.Tensor,x2: torch.Tensor) -> torch.Tensor:
        if self.direction == SequenceTraversal.ROWWISE_FROM_TOP_LEFT: pass
        elif self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
            x1 = x1.flip(dims=[1])
            x2 = x2.flip(dims=[1])
        x_inner1 = self.proj_up1(x1)
        x_mlstm1, z1 = torch.chunk(x_inner1, chunks=2, dim=-1)
        x_inner2 = self.proj_up2(x2)
        x_mlstm2, z2 = torch.chunk(x_inner2, chunks=2, dim=-1)
        q1 = self.q_proj1(x_mlstm1)
        q1_conv=self.conv1(q1)
        k1 = self.k_proj1(x_mlstm1)
        v1 = self.v_proj1(x_mlstm1)
        q2 = self.q_proj2(x_mlstm2)
        q2_conv=self.conv2(q2)
        k2 = self.k_proj2(x_mlstm2)
        v2 = self.v_proj2(x_mlstm2)
        h_state1 = self.mlstm_cell1(q=q2_conv, k=k1, v=v1)* F.silu(z1)
        D1= torch.mean((self.GAP(h_state1.permute(0, 2, 1))).squeeze(2), dim=0) 
        x=self.proj_down1(self.Mamba1(x_mlstm1,D1))
        if self.direction == SequenceTraversal.ROWWISE_FROM_TOP_LEFT: pass
        elif self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT: x = x.flip(dims=[1])
        return x
    
    def reset_parameters(self):
        small_init_(self.proj_up1.weight, dim=self.dim1)
        if self.proj_up1.bias is not None: nn.init.zeros_(self.proj_up1.bias)
        wang_init_(self.proj_down1.weight, dim=self.dim1, num_blocks=1)
        if self.proj_down1.bias is not None: nn.init.zeros_(self.proj_down1.bias)
        self.mlstm_cell1.reset_parameters()

class ViLBlock(nn.Module):
    def __init__(self, dim1,dim2, direction, drop_path=0.0, norm_bias=False):
        super().__init__()
        self.drop_path = DropPath(drop_prob=drop_path)
        self.norm1 = LayerNorm(ndim=dim1, weight=True, bias=norm_bias)
        self.norm2 = LayerNorm(ndim=dim2, weight=True, bias=norm_bias)
        self.layer = ViLLayer(dim1=dim1, dim2=dim2,direction=direction)
        self.reset_parameters()
    def _forward_path(self, x1,x2):
        x1 = self.norm1(x1)
        x2= self.norm2(x2)
        x1= self.layer(x1,x2)
        return x1
    def forward(self, x1:torch.Tensor,x2:torch.Tensor) -> torch.Tensor:
        x1 = self.drop_path(x1, lambda x: self._forward_path(x, x2))
        return x1
    def reset_parameters(self):
        self.layer.reset_parameters()
        self.norm1.reset_parameters()
        self.norm2.reset_parameters()

class SegLSTM(nn.Module):
    def __init__(self, embed_dim1=144, embed_dim2=21, input_shape1=(144, 7, 7), input_shape2=(21, 7, 7), patch_size=1, depth=24, depth1=[4,8,8,4], mode=None, pooling="bilateral_avg", drop_path_rate=0.0, stride=None, alternation="bidirectional", drop_path_decay=False):
        super().__init__()
        self.input_shape1 = input_shape1
        self.input_shape2 = input_shape2
        ndim = len(self.input_shape1) - 1
        self.patch_size = to_ntuple(patch_size, n=ndim)
        self.embed_dim1 = embed_dim1
        self.embed_dim2 = embed_dim2
        self.depth = depth
        self.patch_embed1 = VitPatchEmbed(dim=embed_dim1, stride=stride, num_channels=self.input_shape1[0], resolution=self.input_shape1[1:], patch_size=self.patch_size)
        self.patch_embed2 = VitPatchEmbed(dim=embed_dim2, stride=stride, num_channels=self.input_shape2[0], resolution=self.input_shape2[1:], patch_size=self.patch_size)
        self.pos_embed1 = VitPosEmbed2d(seqlens=self.patch_embed1.seqlens, dim=embed_dim1)
        self.pos_embed2 = VitPosEmbed2d(seqlens=self.patch_embed2.seqlens, dim=embed_dim2)
        if drop_path_decay and drop_path_rate > 0.: dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        else: dpr = [drop_path_rate] * depth
        directions = []
        for i in range(depth):
            if i % 2 == 0: directions.append(SequenceTraversal.ROWWISE_FROM_TOP_LEFT)
            else: directions.append(SequenceTraversal.ROWWISE_FROM_BOT_RIGHT)
        self.blocks11 = nn.ModuleList([ViLBlock(dim1=embed_dim1, dim2=embed_dim2, drop_path=dpr[i], direction=directions[i]) for i in range(depth1[0])])
        self.blocks12 = nn.ModuleList([ViLBlock(dim1=embed_dim1, dim2=embed_dim2, drop_path=dpr[i], direction=directions[i]) for i in range(depth1[1])])
        self.blocks13 = nn.ModuleList([ViLBlock(dim1=embed_dim1, dim2=embed_dim2, drop_path=dpr[i], direction=directions[i]) for i in range(depth1[2])])
        self.blocks14 = nn.ModuleList([ViLBlock(dim1=embed_dim1, dim2=embed_dim2, drop_path=dpr[i], direction=directions[i]) for i in range(depth1[3])])
        self.blocks21 = nn.ModuleList([ViLBlock(dim1=embed_dim2, dim2=embed_dim1, drop_path=dpr[i], direction=directions[i]) for i in range(depth1[0])])
        self.blocks22 = nn.ModuleList([ViLBlock(dim1=embed_dim2, dim2=embed_dim1, drop_path=dpr[i], direction=directions[i]) for i in range(depth1[1])])
        self.blocks23 = nn.ModuleList([ViLBlock(dim1=embed_dim2, dim2=embed_dim1, drop_path=dpr[i], direction=directions[i]) for i in range(depth1[2])])
        self.blocks24 = nn.ModuleList([ViLBlock(dim1=embed_dim2, dim2=embed_dim1, drop_path=dpr[i], direction=directions[i]) for i in range(depth1[3])])

    def forward(self, x1,x2):
        x1=x1.reshape(-1,144,7,7)
        x2=x2.reshape(-1,21,7,7)
        x1 = self.pos_embed1(self.patch_embed1(x1))
        x2 = self.pos_embed2(self.patch_embed2(x2))
        b, d = x1.shape[0], x1.shape[-1]
        x1 = torch.flatten(x1, start_dim=1, end_dim=-2).view(b, -1, d)
        b, d = x2.shape[0], x2.shape[-1]
        x2 = torch.flatten(x2, start_dim=1, end_dim=-2).view(b, -1, d)
        for block in self.blocks11: x1 = block(x1,x2)
        for block in self.blocks21: x2 = block(x2,x1)
        for block in self.blocks12: x1 = block(x1,x2)
        for block in self.blocks22: x2 = block(x2,x1)
        for block in self.blocks13: x1 = block(x1,x2)
        for block in self.blocks23: x2 = block(x2,x1)
        for block in self.blocks14: x1 = block(x1,x2)  
        for block in self.blocks24: x2 = block(x2,x1) 
        return x1,x2

class Conv2dFilterBank1(nn.Module):
    def __init__(self, in_channels: int = 288, filter_num: int = 4, kernel_size: int = 3, intermediate_channels=None):
        super().__init__()
        padding = kernel_size // 2
        conv_filter_bank, layer_in_channels = [], in_channels
        if intermediate_channels:
            for layer_out_channels in intermediate_channels:
                conv_filter_bank.extend([nn.Conv2d(in_channels=layer_in_channels, out_channels=layer_out_channels, kernel_size=kernel_size, padding=padding), nn.GELU()])
                layer_in_channels = layer_out_channels
        conv_filter_bank.append(nn.Conv2d(in_channels=layer_in_channels, out_channels=filter_num, kernel_size=kernel_size, padding=padding))
        self.conv_filter_bank = nn.Sequential(*conv_filter_bank)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        side_len = int(math.sqrt(x.shape[-2]))
        x = x.permute(0, 2, 1).reshape(x.shape[0], -1, side_len, side_len)
        x = self.conv_filter_bank(x)
        x = x.flatten(2).permute(0, 2, 1)
        return x

class Conv2dFilterBank2(nn.Module):
    def __init__(self, in_channels: int = 42, filter_num: int = 4, kernel_size: int = 3, intermediate_channels=None):
        super().__init__()
        padding = kernel_size // 2
        conv_filter_bank, layer_in_channels = [], in_channels
        if intermediate_channels:
            for layer_out_channels in intermediate_channels:
                conv_filter_bank.extend([nn.Conv2d(in_channels=layer_in_channels, out_channels=layer_out_channels, kernel_size=kernel_size, padding=padding), nn.GELU()])
                layer_in_channels = layer_out_channels
        conv_filter_bank.append(nn.Conv2d(in_channels=layer_in_channels, out_channels=filter_num, kernel_size=kernel_size, padding=padding))
        self.conv_filter_bank = nn.Sequential(*conv_filter_bank)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        side_len = int(math.sqrt(x.shape[-2]))
        x = x.permute(0, 2, 1).reshape(x.shape[0], -1, side_len, side_len)
        x = self.conv_filter_bank(x)
        x = x.flatten(2).permute(0, 2, 1)
        return x

class SelectiveFusionGate(nn.Module):
    def __init__(self, in_channels_per_feat1=144, in_channels_per_feat2=21, filter_num=2,feat_num: int = 2, intermediate_channels=None, filter_type= 'conv2d',n_classes=15):
        super(SelectiveFusionGate, self).__init__()
        self.SEGLSTM=SegLSTM()
        self.feat_num = feat_num
        self.align_conv1 = nn.Conv2d(in_channels_per_feat2, in_channels_per_feat1, kernel_size=1)
        self.align_conv2 = nn.Conv2d(in_channels_per_feat1, in_channels_per_feat2, kernel_size=1)
        if intermediate_channels is None: intermediate_channels = []
        if isinstance(intermediate_channels, int): intermediate_channels = [intermediate_channels]
        in_channels1=2*in_channels_per_feat1
        in_channels2=2*in_channels_per_feat2
        if filter_type == 'conv2d':
            self.filter_bank1 = Conv2dFilterBank1(in_channels=in_channels1, filter_num=filter_num * feat_num, intermediate_channels=intermediate_channels)
            self.filter_bank2 = Conv2dFilterBank2(in_channels=in_channels2, filter_num=filter_num * feat_num, intermediate_channels=intermediate_channels)
        else: raise NotImplementedError

    def forward(self, x1, x2):
        x1,x2=self.SEGLSTM(x1,x2)
        x1 = x1.transpose(1,2).reshape(-1, 144, 7, 7)
        x2 = x2.transpose(1,2).reshape(-1, 21, 7, 7)
        x_1=x1
        x_2=x2
        x2 = self.align_conv1(x2)
        combined_feats = torch.cat([x1, x2], dim=1)
        b, c, h, w = combined_feats.shape
        n_patch = h * w
        combined_feats_flat = combined_feats.view(b, c, n_patch).permute(0, 2, 1)
        weights = self.filter_bank1(combined_feats_flat)
        weights = weights.view(b, h, w, self.feat_num, -1).permute(0, 3, 1, 2, 4)
        weights = torch.softmax(weights[..., 0], dim=1)
        weight11 = weights[:, 0:1, :, :]
        weight12 = weights[:, 1:2, :, :]
        fused_feat1 = weight11 * x1 + weight12 * x2

        x1 = self.align_conv2(x1)
        combined_feats2 = torch.cat([x1, x_2], dim=1)
        b, c, h, w = combined_feats2.shape
        n_patch = h * w
        combined_feats_flat2 = combined_feats2.view(b, c, n_patch).permute(0, 2, 1)
        weights = self.filter_bank2(combined_feats_flat2)
        weights = weights.view(b, h, w, self.feat_num, -1).permute(0, 3, 1, 2, 4)
        weights = torch.softmax(weights[...,0], dim=1)  
        weight21 = weights[:, 0:1, :, :]
        weight22 = weights[:, 1:2, :, :]
        
        l=np.random.rand()
        fused_feat2 = weight21 * x1 + weight22 * x_2
        weight_13=(weight11+weight21)/2
        weight_14=(weight12+weight22)/2
        weight_23=l*weight11+(1-l)*weight21
        weight_24=l*weight12+(1-l)*weight22
        fused_feat3=weight_13*x_1+weight_14*x2
        fused_feat4=weight_13*x1+weight_14*x_2
        fused_feat5=weight_23*x_1+weight_24*x2
        fused_feat6=weight_23*x1+weight_24*x_2   
        return fused_feat1,fused_feat2,fused_feat3,fused_feat4,fused_feat5,fused_feat6

class MFT_Fusion(nn.Module):
    def __init__(self, in_channels_hsi=144, in_channels_cls=21, embed_dim=36, num_classes=15, patch_size=1,stride=1):
        super(MFT_Fusion, self).__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.SelectiveFusionGate=SelectiveFusionGate()
        self.hsi_encoder = nn.Sequential(HetConv(in_channels_hsi, embed_dim, kernel_size=3,padding=1), nn.BatchNorm2d(embed_dim), nn.ReLU())
        self.cls_encoder = nn.Sequential(nn.Conv2d(in_channels_cls, embed_dim, kernel_size=3, padding=1), nn.BatchNorm2d(embed_dim), nn.GELU(), nn.AdaptiveAvgPool2d((1, 1)))
        self.pos_embed = nn.Parameter(torch.randn(1, 50, embed_dim))
        self.dropout = nn.Dropout(0.1)
        self.blocks = nn.ModuleList([Block(embed_dim) for _ in range(2)])
        self.norm = LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x1, x2):
        fused_feat1,fused_feat2,fused_feat3,fused_feat4,fused_feat5,fused_feat6=self.SelectiveFusionGate(x1,x2)
        
        fused_feat1 = self.hsi_encoder(fused_feat1)
        patch_tokens_1 = einops.rearrange(fused_feat1, 'b c h w -> b (h w) c')
        fused_feat2= self.cls_encoder(fused_feat2)
        cls_token_1 = einops.rearrange(fused_feat2, 'b c h w -> b (h w) c')
        tokens_1 = torch.cat([cls_token_1, patch_tokens_1], dim=1)
        tokens_1 = self.dropout(tokens_1 + self.pos_embed[:, :tokens_1.shape[1]] )
        cls_token_1, patch_tokens_1 = tokens_1[:, 0:1], tokens_1[:, 1:]
        for block in self.blocks: cls_token_1 = block(cls_token_1, patch_tokens_1)

        fused_feat3 = self.hsi_encoder(fused_feat3)
        patch_tokens_2 = einops.rearrange(fused_feat3, 'b c h w -> b (h w) c')
        fused_feat4= self.cls_encoder(fused_feat4)
        cls_token_2 = einops.rearrange(fused_feat4, 'b c h w -> b (h w) c')
        tokens_2 = torch.cat([cls_token_2, patch_tokens_2], dim=1)
        tokens_2 = self.dropout(tokens_2 + self.pos_embed[:, :tokens_2.shape[1]] )
        cls_token_2, patch_tokens_2 = tokens_2[:, 0:1], tokens_2[:, 1:]
        for block in self.blocks: cls_token_2 = block(cls_token_2, patch_tokens_2)

        fused_feat5 = self.hsi_encoder(fused_feat5)
        patch_tokens_3 = einops.rearrange(fused_feat5, 'b c h w -> b (h w) c')
        fused_feat6= self.cls_encoder(fused_feat6)
        cls_token_3 = einops.rearrange(fused_feat6, 'b c h w -> b (h w) c')
        tokens_3 = torch.cat([cls_token_3, patch_tokens_3], dim=1)
        tokens_3 = self.dropout(tokens_3 + self.pos_embed[:, :tokens_3.shape[1]] )
        cls_token_3, patch_tokens_3 = tokens_3[:, 0:1], tokens_3[:, 1:]
        for block in self.blocks: cls_token_3 = block(cls_token_3, patch_tokens_3)

        out_1 = self.classifier(self.norm(cls_token_1).squeeze(1))
        out_2 = self.classifier(self.norm(cls_token_2).squeeze(1))
        out_3 = self.classifier(self.norm(cls_token_3).squeeze(1))
        return out_1,out_2,out_3

# =======================================================================
# Part 2: ���ӻ����������������� (��� py_utils)
# =======================================================================

HOUSTON_COLORMAP = (np.array([
    [0,   0,   205], [0,   8,   255], [0,   77,  255], [0,   145, 255],
    [0,   212, 255], [41,  255, 206], [96,  255, 151], [151, 255, 96 ],
    [206, 255, 41 ], [255, 230, 0  ], [255, 167, 0  ], [255, 104, 0  ],
    [255, 41,  0  ], [205, 0,   0  ], [128, 0,   0  ],
], dtype=np.float32) / 255.0)

def mirror_concatenate(x, ws=7):
    """
    ��ͬ�� py_utils.mirror_concatenate
    �� HSI/LiDAR ���ݽ��� Padding��ʹ�� reflect ģʽ
    """
    pad = ws // 2
    # x shape: (H, W, C) -> Pad H, W
    return np.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode='reflect')

def generate_full_map_batches(data_hsi, data_lidar, batch_size=64, ws=7):
    """
    ������������ȫͼ�������أ���ȡ patch
    data_hsi/data_lidar: �Ѿ��� mirror_concatenate �������� numpy ���� (Pad��Ĵ�С)
    Returns: (batch_hsi, batch_lidar)
    """
    pad = ws // 2
    height, width, _ = data_hsi.shape
    # ʵ����Ч����
    real_h = height - 2 * pad
    real_w = width - 2 * pad
    
    patches_hsi = []
    patches_lidar = []
    
    # ����ɨ��
    for r in range(pad, height - pad):
        for c in range(pad, width - pad):
            # ��ȡ patch
            p_hsi = data_hsi[r-pad : r+pad+1, c-pad : c+pad+1, :]
            p_lidar = data_lidar[r-pad : r+pad+1, c-pad : c+pad+1, :]
            
            patches_hsi.append(p_hsi)
            patches_lidar.append(p_lidar)
            
            if len(patches_hsi) == batch_size:
                # �ѵ� (B, 7, 7, C)
                batch_x1 = np.stack(patches_hsi)
                batch_x2 = np.stack(patches_lidar)
                
                # Flatten for model (B, 7*7*C) like in training script?
                # ѵ���ű��� generate_batch ���ص��� flattened��Ȼ���� predict_full_map �� reshape
                # ����Ϊ�˼򵥣�ֱ�ӷ��� (B, 7, 7, C) ��ԭʼ���ݣ������������� reshape
                yield batch_x1, batch_x2
                patches_hsi = []
                patches_lidar = []

    # ����ʣ���
    if len(patches_hsi) > 0:
        yield np.stack(patches_hsi), np.stack(patches_lidar)

def _colorize(label_flat, row, col, colormap, mask0=None):
    lab = label_flat.reshape(row, col).astype(np.int64)
    # ȷ�������� 0-14 ֮��
    lab = np.clip(lab, 0, colormap.shape[0]-1)
    rgb = colormap[lab] 
    if mask0 is not None:
        rgb = rgb.copy()
        rgb[mask0 == 0] = 0
    return rgb

# =======================================================================
# Part 3: �������߼�
# =======================================================================

def run_visualization():
    # -------------------------------------------------------------------
    # 1. ����·�� (���޸Ĵ˴�)
    # -------------------------------------------------------------------
    hsi_path = '/home/data/shared_datasets/data7_7/Houston 2013mat/hsi.mat'
    lidar_path = '/home/data/shared_datasets/data7_7/Houston 2013mat/lidar.mat'
    gt_path = '/home/wcy/CODE/gra_design/likyou_data/gt.mat'
    checkpoint_path = '/home/data/wangchaoyang/checkpoint7*7/Houston_2013_detailed.pt'
    save_dir = '/home/wcy/CODE/tcsvt/code_sources/vision_result/vision_of_Houston'
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    os.makedirs(save_dir, exist_ok=True)

    # -------------------------------------------------------------------
    # 2. ����������Ԥ����
    # -------------------------------------------------------------------
    print("Loading Data...")
    HSI_MapSet = scio.loadmat(hsi_path)['HSI']
    LiDAR_MapSet = scio.loadmat(lidar_path)['LiDAR']
    ground_truth = scio.loadmat(gt_path)['gt']
    
    [row, col, n_feature_hsi] = HSI_MapSet.shape
    [_, _, n_feature_lidar] = LiDAR_MapSet.shape
    
    # HSI Normalization
    HSI_MapSet = HSI_MapSet.reshape(row * col, n_feature_hsi)
    HSI_MapSet = np.asarray(HSI_MapSet, dtype=np.float32)
    HSI_MapSet = (HSI_MapSet - np.min(HSI_MapSet)) / (np.max(HSI_MapSet) - np.min(HSI_MapSet))
    HSI_MapSet = HSI_MapSet.reshape(row, col, n_feature_hsi)
    
    # LiDAR Normalization
    LiDAR_MapSet = LiDAR_MapSet.reshape(row * col, n_feature_lidar)
    LiDAR_MapSet = np.asarray(LiDAR_MapSet, dtype=np.float32)
    LiDAR_MapSet = (LiDAR_MapSet - np.min(LiDAR_MapSet)) / (np.max(LiDAR_MapSet) - np.min(LiDAR_MapSet))
    LiDAR_MapSet = LiDAR_MapSet.reshape(row, col, n_feature_lidar)
    
    # Mirror Padding (7x7 patch needs padding of 3)
    ws = 7
    HSI_MapSet = mirror_concatenate(HSI_MapSet, ws=ws)
    LiDAR_MapSet = mirror_concatenate(LiDAR_MapSet, ws=ws)
    
    print(f"Data Loaded. Padded shapes: HSI {HSI_MapSet.shape}, LiDAR {LiDAR_MapSet.shape}")

    # -------------------------------------------------------------------
    # 3. ��ʼ��ģ�Ͳ�����Ȩ��
    # -------------------------------------------------------------------
    print("Initializing Model...")
    model = MFT_Fusion(in_channels_hsi=144, in_channels_cls=21).to(device)
    
    print(f"Loading weights from {checkpoint_path}...")
    state_dict = torch.load(checkpoint_path, map_location=device)
    
    # ���� DataParallel �������µ� 'module.' ǰ׺
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    
    model.load_state_dict(new_state_dict, strict=False) # strict=False �Ա��ⲿ�ֲ�ƥ�䱨��
    model.eval()

    # -------------------------------------------------------------------
    # 4. ȫͼ����
    # -------------------------------------------------------------------
    preds = []
    batch_size = 1024 # �ɸ����Դ����
    total_pixels = row * col
    
    # ��������������
    data_gen = generate_full_map_batches(HSI_MapSet, LiDAR_MapSet, batch_size=batch_size, ws=ws)
    
    # ���� batch �������� tqdm
    total_batches = math.ceil(total_pixels / batch_size)
    
    print("Starting Inference...")
    with torch.no_grad():
        for x1, x2 in tqdm(data_gen, total=total_batches, desc="Inference"):
            # x1 shape: (B, 7, 7, 144) -> ��Ҫת��Ϊ (B, 144, 7, 7) �� Flatten?
            # �����ģ�� SegLSTM forward ��ͷд��: x1=x1.reshape(-1,144,7,7)
            # ����������Ҫ���������� reshape ֮ǰ�����룬����ֱ�Ӹ� (B, 144*7*7)
            # ԭ�����߼���Data loader���� (B, 7*7*C), Ȼ�� model forward �� reshape
            # ���ǵ� generator ���ɵ��� (B, 7, 7, C)��
            
            # תΪ Tensor
            x1 = torch.from_numpy(x1).float().to(device)
            x2 = torch.from_numpy(x2).float().to(device)
            
            # Permute to (B, C, H, W)
            x1 = x1.permute(0, 3, 1, 2).contiguous() # (B, 144, 7, 7)
            x2 = x2.permute(0, 3, 1, 2).contiguous() # (B, 21, 7, 7)
            
            # ���� SegLSTM forward ��һ���� reshape(-1, C, 7, 7)
            # ����ֱ�Ӵ��� (B, C, 7, 7) ���ɣ�����Ҫ flatten��reshape ���Զ�����
            
            out = model(x1, x2)
            # out �� (out_1, out_2, out_3)������ȡ out_3 (Fusion result)
            logits = out[2]
            
            pred_batch = torch.argmax(logits, dim=1).cpu().numpy()
            preds.append(pred_batch)

    # ƴ�ӽ��
    pred_flat = np.concatenate(preds, axis=0)
    # ��ȡ��Ч���� (��ֹ���һ��batch����)
    pred_flat = pred_flat[: row * col]
    
    # -------------------------------------------------------------------
    # 5. ��ɫ�뱣��
    # -------------------------------------------------------------------
    print("Colorizing and Saving...")
    
    # ȫͼԤ���� (�� Mask)
    rgb_pred_full = _colorize(pred_flat, row, col, HOUSTON_COLORMAP, mask0=None)
    
    # Ԥ���� (Masked by GT != 0)
    gt2d = ground_truth.reshape(row, col)
    rgb_pred_masked = _colorize(pred_flat, row, col, HOUSTON_COLORMAP, mask0=gt2d)
    
    # GT ��ɫ
    gt_idx = gt2d.astype(np.int64) - 1 # ��� 1-15 -> 0-14
    gt_idx[gt2d == 0] = 0 # ����� 0 ֻ��ռλ���ᱻ mask ��
    rgb_gt = _colorize(gt_idx.reshape(-1), row, col, HOUSTON_COLORMAP, mask0=gt2d)
    
    # ����ͼƬ
    plt.imsave(os.path.join(save_dir, "MFT_Fusion_pred_full.png"), rgb_pred_full)
    plt.imsave(os.path.join(save_dir, "MFT_Fusion_pred_masked.png"), rgb_pred_masked)
    plt.imsave(os.path.join(save_dir, "MFT_Fusion_gt.png"), rgb_gt)
    
    # ���� .mat ����
    scio.savemat(os.path.join(save_dir, "MFT_Fusion_pred_labels.mat"), {"pred": pred_flat.reshape(row, col) + 1}) # �ָ��� 1-15
    
    print(f"Done! Results saved to {save_dir}")

if __name__ == "__main__":
    run_visualization()