# -*- coding: utf-8 -*-
import os
from typing import List, Union
import numpy as np
import torch.nn.functional as F
import scipy.io as scio
import torch
from openpyxl import load_workbook, Workbook
from sklearn.metrics import confusion_matrix
from torch import nn, optim, rand
from torch.optim.lr_scheduler import ExponentialLR, StepLR, LambdaLR
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm
from py_utils import mirror_concatenate,same_seeds,generate_batch,generate_batch1,sampling,generate_cube,random_mini_batches_standardtwoModality
import math
from enum import Enum
import einops
from einops import rearrange, repeat
from vision_lstm_util import interpolate_sincos, to_ntuple, VitPatchEmbed, VitPosEmbed2d, DropPath
#from mmseg.registry import MODELS
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from timm.scheduler import CosineLRScheduler
torch.cuda.empty_cache()
from pathlib import Path
same_seeds(3)
device = torch.device("cuda")  # GPU    
num_classes=6
MODEL ='MML'
Train = True

HSI_TrSet = scio.loadmat('/home/data/shared_datasets/data7_7/Trento(crop)/HSI_TrSet.mat')['Data']
print(HSI_TrSet.shape)
HSI_TeSet = scio.loadmat('/home/data/shared_datasets/data7_7/Trento(crop)/HSI_TeSet.mat')['Data']
print(HSI_TeSet.shape)
LiDAR_TrSet = scio.loadmat('/home/data/shared_datasets/data7_7/Trento(crop)/LiDAR_TrSet.mat')['Data']
print(LiDAR_TrSet.shape)
LiDAR_TeSet = scio.loadmat('/home/data/shared_datasets/data7_7/Trento(crop)/LiDAR_TeSet.mat')['Data']
print(LiDAR_TeSet.shape)
Y_train = scio.loadmat('/home/data/shared_datasets/data7_7/Trento(crop)/Y_train.mat')['Data']
print(Y_train.shape)
Y_test = scio.loadmat('/home/data/shared_datasets/data7_7/Trento(crop)/Y_test.mat')['Data']
print(Y_test.shape)




HSI_MapSet = scio.loadmat('/home/data/shared_datasets/data7_7/Trento(crop)/HSI.mat')['HSI']
print(f"HSI_MapSet shape:{HSI_MapSet.shape}")
ground_truth=scio.loadmat('/home/data/shared_datasets/data7_7/Trento(crop)/gt.mat')['gt']
print(f"ground_truth shape:{ground_truth.shape}")

[row, col, n_feature] = HSI_MapSet.shape
# -------------- LiDAR 整图部分：改成 3D -------------- #
LiDAR_MapSet = scio.loadmat('/home/data/shared_datasets/data7_7/Trento(crop)/LiDAR.mat')['LiDAR']
print(f"LiDAR_MapSet raw shape:{LiDAR_MapSet.shape}")   # (166, 600)

# 扩一维，变成 (H, W, 1)
if LiDAR_MapSet.ndim == 2:
    LiDAR_MapSet = LiDAR_MapSet[..., np.newaxis]       # (166, 600, 1)

print(f"LiDAR_MapSet after expand shape:{LiDAR_MapSet.shape}")

row, col, n_feature_lidar = LiDAR_MapSet.shape

LiDAR_MapSet = LiDAR_MapSet.reshape(row * col, n_feature_lidar).astype(np.float32)
LiDAR_MapSet = (LiDAR_MapSet - LiDAR_MapSet.min()) / (LiDAR_MapSet.max() - LiDAR_MapSet.min())
LiDAR_MapSet = LiDAR_MapSet.reshape(row, col, n_feature_lidar)
LiDAR_MapSet = mirror_concatenate(LiDAR_MapSet)


 
HSI_MapSet = HSI_MapSet.reshape(row * col, n_feature)
HSI_MapSet = np.asarray(HSI_MapSet, dtype=np.float32)
HSI_MapSet=(HSI_MapSet-np.min(HSI_MapSet))/(np.max(HSI_MapSet)-np.min(HSI_MapSet))
HSI_MapSet = HSI_MapSet.reshape(row, col, n_feature)
HSI_MapSet = mirror_concatenate(HSI_MapSet)






ws=7   
drawall_idx = np.array([j for j, x in enumerate(ground_truth.reshape(row * col).ravel().tolist())])
drawmap_loder1 = generate_batch(drawall_idx, HSI_MapSet, ground_truth.reshape(row * col), 64, ws,row,col,shuffle=False)


#lidar  ?    
drawall_idx = np.array([j for j, x in enumerate(ground_truth.reshape(row * col).ravel().tolist())])
drawmap_loder2 = generate_batch1(drawall_idx,LiDAR_MapSet, ground_truth.reshape(row * col), 64, ws,row,col,shuffle=False)



if MODEL.strip() == 'MML':
    trainset1=HSI_TrSet
    trainset2 = LiDAR_TrSet
    valset1=HSI_TeSet
    valset2 = LiDAR_TeSet
    Train = False

if MODEL.strip() ==  'CML-LiDAR':
    trainset1=HSI_TrSet
    trainset2 = LiDAR_TrSet
    valset1=np.zeros_like(HSI_TeSet)
    valset2 = LiDAR_TeSet
    Train = True

if MODEL.strip() == 'CML-HSI':
    trainset1=HSI_TrSet
    trainset2 = LiDAR_TrSet
    valset1=HSI_TeSet
    valset2 = np.zeros_like(LiDAR_TeSet)
    Train = True

  
X1_train = torch.tensor(trainset1)
X2_train = torch.tensor(trainset2)
X1_test = torch.tensor(valset1)
X2_test = torch.tensor(valset2)

 
train_dataset = random_mini_batches_standardtwoModality(X1_train, X2_train, Y_train)
val_dataset = random_mini_batches_standardtwoModality(X1_test, X2_test, Y_test)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=True)


class HetConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None):
        super(HetConv, self).__init__()
        self.gwc = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, groups=out_channels, padding=kernel_size//2, stride=stride)
        self.pwc = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
    def forward(self, x):
        return self.gwc(x) + self.pwc(x)

class MCrossAttention(nn.Module):
    def __init__(self, dim, num_heads=3, qkv_bias=False, qk_scale=None, attn_drop=0.1, proj_drop=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // self.num_heads
        print(f"toudeweidushushi{self.head_dim}")
        self.scale =  self.head_dim ** -0.5
        self.wq = nn.Linear(dim, dim, bias=qkv_bias)
        self.wk = nn.Linear(dim, dim, bias=qkv_bias)
        self.wv = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        #self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, cls_token, patch_tokens):
        B, N, C = patch_tokens.shape  # patch_tokens: [B, num_patches, dim]
        q = self.wq(cls_token).view(B, 1, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B, H, 1, D]2,6,1,6
        k = self.wk(patch_tokens).view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B, H, N, D]2,6,49,6
        v = self.wv(patch_tokens).view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B, H, N, D]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, 1, N]
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        x = (attn @ v).transpose(1, 2)  # [B, 1, N, D] -> [B, 1, H, D] -> [B, 1, C]
        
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
        # Cross-Attention
        h = cls_token
        cls_token = self.norm1(cls_token)
        cls_token = self.attn(cls_token, patch_tokens) + h
        
        # MLP
        h = cls_token
        cls_token = self.norm2(cls_token)
        cls_token = self.mlp(cls_token) + h
        return cls_token

class SequenceTraversal(Enum):
    ROWWISE_FROM_TOP_LEFT = "rowwise_from_top_left"
    ROWWISE_FROM_BOT_RIGHT = "rowwise_from_bot_right"


def bias_linspace_init_(param: torch.Tensor, start: float = 3.4, end: float = 6.0) -> torch.Tensor:
    """Linearly spaced bias init across dimensions."""
    assert param.dim() == 1, f"param must be 1-dimensional (typically a bias), got {param.dim()}"
    n_dims = param.shape[0]
    init_vals = torch.linspace(start, end, n_dims)
    with torch.no_grad():
        param.copy_(init_vals)
    return param


def small_init_(param: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Fills the input Tensor with values according to the method described in Transformers without Tears: Improving
    the Normalization of Self-Attention - Nguyen, T. & Salazar, J. (2019), using a normal distribution.
    Adopted from https://github.com/EleutherAI/gpt-neox/blob/main/megatron/model/init_functions.py.
    """
    std = math.sqrt(2 / (5 * dim))
    torch.nn.init.normal_(param, mean=0.0, std=std)
    return param


def wang_init_(param: torch.Tensor, dim: int, num_blocks: int):
    """ Adopted from https://github.com/EleutherAI/gpt-neox/blob/main/megatron/model/init_functions.py. """
    std = 2 / num_blocks / math.sqrt(dim)
    torch.nn.init.normal_(param, mean=0.0, std=std)
    return param


class Permute(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.args = args

    def forward(self, x: torch.Tensor):
        return x.permute(*self.args)

def parallel_stabilized_simple(
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        igate_preact: torch.Tensor,
        fgate_preact: torch.Tensor,
        lower_triangular_matrix: torch.Tensor = None,
        stabilize_rowwise: bool = True,
        eps: float = 1e-6,
) -> torch.Tensor:
    """
    This is the mLSTM cell in parallel form.
    This version is stabilized. We control the range of exp() arguments by
    ensuring that they are always smaller than 0.0 by subtracting the maximum.

    Args:
        :param queries: (torch.Tensor) (B, NH, S, DH)
        :param keys: (torch.Tensor) (B, NH, S, DH)
        :param values: (torch.Tensor) (B, NH, S, DH)
        :param igate_preact: (torch.Tensor) (B, NH, S, 1)
        :param fgate_preact: (torch.Tensor) (B, NH, S, 1)
        :param lower_triangular_matrix: (torch.Tensor) (S,S). Defaults to None.
        :param stabilize_rowwise: (bool) Wether to stabilize the combination matrix C rowwise (take maximum per row).
            Alternative: Subtract the maximum over all rows. Defaults to True.
        :param eps: (float) small constant to avoid division by 0. Defaults to 1e-6.

    Returns:
        torch.Tensor: (B, NH, S, DH), h_tilde_state
    """

    B, NH, S, DH = queries.shape
    _dtype, _device = queries.dtype, queries.device

    # forget gate matrix
    log_fgates = torch.nn.functional.logsigmoid(fgate_preact)  # (B, NH, S, 1)
    if lower_triangular_matrix is None or S < lower_triangular_matrix.size(-1):
        ltr = torch.tril(torch.ones((S, S), dtype=torch.bool, device=_device))
    else:
        ltr = lower_triangular_matrix
    assert ltr.dtype == torch.bool, f"lower_triangular_matrix must be of dtype bool, got {ltr.dtype}"

    log_fgates_cumsum = torch.cat(
        [
            torch.zeros((B, NH, 1, 1), dtype=_dtype, device=_device),
            torch.cumsum(log_fgates, dim=-2),
        ],
        dim=-2,
    )  # (B, NH, S+1, 1)
    # for each batch/head this is a matrix of shape (S+1, S+1) containing the cumsum of the log forget gate values
    # in the second dimension (colum dimension). Each row has the same is a copy of the first row.
    # First entry of each row is zero.
    rep_log_fgates_cumsum = log_fgates_cumsum.repeat(1, 1, 1, S + 1)  # (B, NH, S+1, S+1)
    # Now in each row cut off / subtract the forgetgate values of the later timesteps
    # where col j > row i
    _log_fg_matrix = rep_log_fgates_cumsum - rep_log_fgates_cumsum.transpose(-2, -1)  # (B, NH, S+1, S+1)
    # Causal masking & selection of the correct submatrix, such that forgetgate at timestep t is not applied
    # to the input at timestep t
    log_fg_matrix = torch.where(ltr, _log_fg_matrix[:, :, 1:, 1:], -float("inf"))  # (B, NH, S, S)

    # gate decay matrix D (combination of forget gate and input gate)
    log_D_matrix = log_fg_matrix + igate_preact.transpose(-2, -1)  # (B, NH, S, S)
    # D matrix stabilization
    if stabilize_rowwise:
        max_log_D, _ = torch.max(log_D_matrix, dim=-1, keepdim=True)  # (B, NH, S, 1)
    else:
        max_log_D = torch.max(log_D_matrix.view(B, NH, -1), dim=-1, keepdim=True)[0].unsqueeze(-1)
        # (B, NH, 1, 1)
    log_D_matrix_stabilized = log_D_matrix - max_log_D  # (B, NH, S, S)
    D_matrix = torch.exp(log_D_matrix_stabilized)  # (B, NH, S, S)

    keys_scaled = keys / math.sqrt(DH)

    # combination matrix C
    qk_matrix = queries @ keys_scaled.transpose(-2, -1)  # (B, NH, S, S)
    C_matrix = qk_matrix * D_matrix  # (B, NH, S, S)
    normalizer = torch.maximum(C_matrix.sum(dim=-1, keepdim=True).abs(), torch.exp(-max_log_D))  # (B, NH, S, 1)
    # (B, NH, S, S)
    C_matrix_normalized = C_matrix / (normalizer + eps)

    # retrieved values
    h_tilde_state = C_matrix_normalized @ values  # (B, NH, S, DH)

    return h_tilde_state


class LinearHeadwiseExpand(nn.Module):
    """
    This is a structured projection layer that projects the input to a higher dimension.
    It only allows integer up-projection factors, i.e. the output dimension is a multiple of the input dimension.
    """

    def __init__(self, dim, num_heads, bias=False):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads

        dim_per_head = dim // num_heads
        self.weight = nn.Parameter(torch.empty(num_heads, dim_per_head, dim_per_head))#96,3,3
        #print(self.weight.shape)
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
        x = einops.rearrange(x, "... (nh d) -> ... nh d", nh=self.num_heads)#64,49,96,3
     
        # B,N,C=x.shape
        # demention=C//self.num_heads
        # x=x.reshape(B,N,self.num_heads,demention)
        #print(f"    ?      ?   ? x?    {x.shape}")
        # x = einops.einsum(
        #     x,
        #     self.weight,#96,3,3
        #     "... nh d, nh out_d d -> ... nh out_d",
        # )
        #x = torch.einsum('...nhd,nhdo->...nho', x, self.weight.permute(0, 2, 1))
        #x = torch.einsum('... nh d,nh o d->... nh o', x, self.weight)

        # x = custom_einsum(x, self.weight)
        # B,N,nh,out=x.shape
        # ch=nh*out
        # x = x.reshape(B,N,ch)
        x = einops.einsum(
            x,
            self.weight,
            "... nh d, nh out_d d -> ... nh out_d",
        )
        x = einops.rearrange(x, "... nh out_d -> ... (nh out_d)")
        if self.bias is not None:
            x = x + self.bias
         
        return x

    def extra_repr(self):
        return (
            f"dim={self.dim}, "
            f"num_heads={self.num_heads}, "
            f"bias={self.bias is not None}, "
        )


class CausalConv1d(nn.Module):
    """
    Implements causal depthwise convolution of a time series tensor.
    Input:  Tensor of shape (B,T,F), i.e. (batch, time, feature)
    Output: Tensor of shape (B,T,F)

    Args:
        feature_dim: number of features in the input tensor
        kernel_size: size of the kernel for the depthwise convolution
        causal_conv_bias: whether to use bias in the depthwise convolution
        channel_mixing: whether to use channel mixing (i.e. groups=1) or not (i.e. groups=feature_dim)
                        If True, it mixes the convolved features across channels.
                        If False, all the features are convolved independently.
    """

    def __init__(self, dim, kernel_size=3, bias=True):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.bias = bias
        # padding of this size assures temporal causality.
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=kernel_size,
            padding=self.pad,
            groups=dim,
            bias=bias,
        )
        self.reset_parameters()

    def reset_parameters(self):
        self.conv.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x=x.transpose(1,2)
        # causal conv1d
        x = self.conv(x)
        x = x[:, :, :-self.pad]
        # back to dim last
        x=x.transpose(1,2)
        return x


class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False. """

    def __init__(
            self,
            ndim: int = -1,
            weight: bool = True,
            bias: bool = False,
            eps: float = 1e-5,
            residual_weight: bool = True,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(ndim)) if weight else None
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
        self.eps = eps
        self.residual_weight = residual_weight
        self.ndim = ndim
        self.reset_parameters()

    @property
    def weight_proxy(self) -> torch.Tensor:
        if self.weight is None:
            return None
        if self.residual_weight:
            return 1.0 + self.weight
        else:
            return self.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            x,
            normalized_shape=(self.ndim,),
            weight=self.weight_proxy,
            bias=self.bias,
            eps=self.eps,
        )

    def reset_parameters(self):
        if self.weight_proxy is not None:
            if self.residual_weight:
                nn.init.zeros_(self.weight)
            else:
                nn.init.ones_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class MultiHeadLayerNorm(LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 4, "Input must be 4D tensor (B, NH, S, DH)"
        B, NH, S, DH = x.shape

        gn_in_1 = x.transpose(1, 2)  # (B, S, NH, DH)
        gn_in_2 = gn_in_1.reshape(B * S, NH * DH)  # (B * S, NH * DH)
        out = F.group_norm(
            gn_in_2,
            num_groups=NH,
            weight=self.weight_proxy,
            bias=self.bias,
            eps=self.eps,
        )  # .to(x.dtype)
        # (B * S), (NH * DH) -> (B, S, NH, DH) -> (B, NH, S, DH)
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

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        B, S, _ = q.shape  # (B, S, H) ? qkv  size  ?64,49,288
        if_gate_input = torch.cat([q, k, v], dim=-1)#64,49,864
        q = q.view(B, S, self.num_heads, -1)  # (B, S, NH, DH)
        k = k.view(B, S, self.num_heads, -1)  # (B, S, NH, DH)
        v = v.view(B, S, self.num_heads, -1)  # (B, S, NH, DH)

        q = q.transpose(1, 2)  # (B, NH, S, DH)         
        k = k.transpose(1, 2)  # (B, NH, S, DH)
        v = v.transpose(1, 2)  # (B, NH, S, DH)

        # compute input and forget gate pre-activations
        igate_preact = self.igate(if_gate_input)  # (B, S, NH)
        igate_preact = igate_preact.transpose(-1, -2).unsqueeze(-1)  # (B, NH, S, 1)
        fgate_preact = self.fgate(if_gate_input)  # (B, S, NH)
        fgate_preact = fgate_preact.transpose(-1, -2).unsqueeze(-1)  # (B, NH, S, 1)#

        # cache causal mask to avoid memory allocation in every iteration
        if S in self.causal_mask_cache:
            causal_mask = self.causal_mask_cache[(S, str(q.device))]
        else:
            causal_mask = torch.tril(torch.ones(S, S, dtype=torch.bool, device=q.device))
            self.causal_mask_cache[(S, str(q.device))] = causal_mask

        h_state = parallel_stabilized_simple(
            queries=q,
            keys=k,
            values=v,
            igate_preact=igate_preact,
            fgate_preact=fgate_preact,
            lower_triangular_matrix=causal_mask,
        )  # (B, NH, S, DH)

        h_state_norm = self.outnorm(h_state)  # (B, NH, S, DH)
        h_state_norm = h_state_norm.transpose(1, 2).reshape(B, S, -1)  # (B, NH, S, DH) -> (B, S, NH, DH) -> (B, S, H)

        return h_state_norm

    def reset_parameters(self):
        self.outnorm.reset_parameters()
        # forget gate initialization
        torch.nn.init.zeros_(self.fgate.weight)
        bias_linspace_init_(self.fgate.bias, start=3.0, end=6.0)
        # input gate initialization
        torch.nn.init.zeros_(self.igate.weight)
        torch.nn.init.normal_(self.igate.bias, mean=0.0, std=0.1)

class MambaVisionMixer(nn.Module):
    def __init__(
        self,
        d_model,
        #D,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        conv_bias=True,
        bias=False,
        use_fast_path=True, 
        layer_idx=None,
        device=None,
        dtype=None,
    ):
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
        self.x_proj = nn.Linear(
            self.d_inner//2, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner//2, bias=True, **factory_kwargs)
        dt_init_std = self.dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(
            torch.rand(self.d_inner//2, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True
        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner//2,
        ).contiguous()
        A_log = torch.log(A)
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True
        # self.D = D#nn.Parameter(torch.ones(self.d_inner//2, device=device))
        # self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.conv1d_x = nn.Conv1d(
            in_channels=self.d_inner//2,
            out_channels=self.d_inner//2,
            bias=conv_bias//2,
            kernel_size=d_conv,
            groups=self.d_inner//2,
            **factory_kwargs,
        )
        self.conv1d_z = nn.Conv1d(
            in_channels=self.d_inner//2,
            out_channels=self.d_inner//2,
            bias=conv_bias//2,
            kernel_size=d_conv,
            groups=self.d_inner//2,
            **factory_kwargs,
        )

    def forward(self, hidden_states,D):
        """
        hidden_states: (B, L, D)
        Returns: same shape as hidden_states
        """
        _, seqlen, _ = hidden_states.shape#64  49  144*2
        xz = self.in_proj(hidden_states)#64  49  144*4
        xz = rearrange(xz, "b l d -> b d l")
        x, z = xz.chunk(2, dim=1)
        A = -torch.exp(self.A_log.float())#288  16
        x = F.silu(F.conv1d(input=x, weight=self.conv1d_x.weight, bias=self.conv1d_x.bias, padding='same', groups=self.d_inner//2))#64  288  49
        z = F.silu(F.conv1d(input=z, weight=self.conv1d_z.weight, bias=self.conv1d_z.bias, padding='same', groups=self.d_inner//2))
        x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = rearrange(self.dt_proj(dt), "(b l) d -> b d l", l=seqlen)#64  288  49
        B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()#64  16  49
        C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()#64  16  49
        y = selective_scan_fn(x, 
                              dt, 
                              A, 
                              B, 
                              C, 
                              D.float(), 
                              z, 
                              delta_bias=self.dt_proj.bias.float(), 
                              delta_softplus=True, 
                              return_last_state=None)
        
        y = torch.cat([y, z], dim=1)
        y = rearrange(y, "b d l -> b l d")
        out = self.out_proj(y)
        return out
class ViLLayer(nn.Module):
    def __init__(
            self,
            dim1,
            dim2,
            direction,
            expansion=2,
            qkv_block_size=1,
            proj_bias=False,
            conv_bias=True,
            kernel_size=4,
    ):
        super().__init__()
        assert dim1 % qkv_block_size == 0
        assert dim2 % qkv_block_size == 0
        self.dim1 = dim1
        self.dim2 = dim2
        self.direction = direction
        self.expansion = expansion
        self.qkv_block_size = qkv_block_size#3
        self.proj_bias = proj_bias
        self.conv_bias = conv_bias
        self.kernel_size = kernel_size

        inner_dim1 = expansion * dim1
        inner_dim2 = expansion * dim2
        self.conv1 = nn.Linear(inner_dim1,inner_dim2)
        self.conv2 = nn.Linear(inner_dim2,inner_dim1)
        num_heads1 = inner_dim1 // qkv_block_size#96/14
        num_heads2 = inner_dim2 // qkv_block_size#96/14
        self.GAP=nn.AdaptiveAvgPool1d(1)
        self.proj_up1 = nn.Linear(
            in_features=dim1,
            out_features=2 * inner_dim1,#144/21*2*2
            bias=proj_bias,
        )
        self.proj_up2 = nn.Linear(
            in_features=dim2,
            out_features=2 * inner_dim2,#144/21*2*2
            bias=proj_bias,
        )
        self.q_proj1 = LinearHeadwiseExpand(
            dim=inner_dim1,
            num_heads=num_heads1,
            bias=proj_bias,
        )
        self.k_proj1 = LinearHeadwiseExpand(
            dim=inner_dim1,
            num_heads=num_heads1,
            bias=proj_bias,
        )
        self.v_proj1 = LinearHeadwiseExpand(
            dim=inner_dim1,
            num_heads=num_heads1,
            bias=proj_bias,
        )
        self.q_proj2 = LinearHeadwiseExpand(
            dim=inner_dim2,
            num_heads=num_heads2,
            bias=proj_bias,
        )
        self.k_proj2 = LinearHeadwiseExpand(
            dim=inner_dim2,
            num_heads=num_heads2,
            bias=proj_bias,
        )
        self.v_proj2 = LinearHeadwiseExpand(
            dim=inner_dim2,
            num_heads=num_heads2,
            bias=proj_bias,
        )
        # ; self.conv1d = CausalConv1d(
        # ;     dim=inner_dim,
        # ;     kernel_size=kernel_size,
        # ;     bias=conv_bias,
        # ; )
        self.mlstm_cell1 = MatrixLSTMCell(
            dim=inner_dim1,
            num_heads=inner_dim1 // qkv_block_size,
        )
        self.mlstm_cell2 = MatrixLSTMCell(
            dim=inner_dim2,
            num_heads=inner_dim2 // qkv_block_size,
        )
        #self.learnable_skip = nn.Parameter(torch.ones(inner_dim))
        self.Mamba1 = MambaVisionMixer(d_model=inner_dim1)
        #self.Mamba2 = MambaVisionMixer(d_model=inner_dim2,D=D2)

        self.proj_down1 = nn.Linear(
            in_features=inner_dim1,
            out_features=dim1,
            bias=proj_bias,
        )
    # ;     self.proj_down2 = nn.Linear(
    # ;         in_features=inner_dim2,
    # ;         out_features=dim2,
    # ;         bias=proj_bias,
    # ; )
    #     self.reset_parameters()

    def forward(self, x1: torch.Tensor,x2: torch.Tensor) -> torch.Tensor:
        if self.direction == SequenceTraversal.ROWWISE_FROM_TOP_LEFT:
            pass
        elif self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
            x1 = x1.flip(dims=[1])
            x2 = x2.flip(dims=[1])
        else:
            raise NotImplementedError
        # up-projection
        x_inner1 = self.proj_up1(x1)#64,49,144*4
        x_mlstm1, z1 = torch.chunk(x_inner1, chunks=2, dim=-1)#64,49,144*2
        x_inner2 = self.proj_up2(x2)#64,49,21*4
        x_mlstm2, z2 = torch.chunk(x_inner2, chunks=2, dim=-1)#64,49,21*2
        q1 = self.q_proj1(x_mlstm1)#64  49  288
        q1_conv=self.conv1(q1)#64  49  42
        k1 = self.k_proj1(x_mlstm1)
        v1 = self.v_proj1(x_mlstm1)
        q2 = self.q_proj2(x_mlstm2)#64  49  42
        q2_conv=self.conv2(q2)#64  49  288
        k2 = self.k_proj2(x_mlstm2)
        v2 = self.v_proj2(x_mlstm2)#(64,49,42)
        h_state1 = self.mlstm_cell1(q=q2_conv, k=k1, v=v1)* F.silu(z1)#64,49,288
        #h_state2 = self.mlstm_cell2(q=q1_conv, k=k2, v=v2)* F.silu(z2)
        
        D1= torch.mean((self.GAP(h_state1.permute(0, 2, 1))).squeeze(2), dim=0)  #288  1
        #D2= torch.mean(h_state2.permute(0,2,1).nn.AdaptiveAvgPool1d(1).squeeze(2), dim=0).unsqueeze(1)#42,1
        x=self.proj_down1(self.Mamba1(x_mlstm1,D1))


        
        if self.direction == SequenceTraversal.ROWWISE_FROM_TOP_LEFT:
            pass
        elif self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
            x = x.flip(dims=[1])
        else:
            raise NotImplementedError
        return x

    def reset_parameters(self):
        # init inproj
        small_init_(self.proj_up1.weight, dim=self.dim1)
        if self.proj_up1.bias is not None:
            nn.init.zeros_(self.proj_up1.bias)
        # init outproj (original mLSTM uses num_blocks=1)
        wang_init_(self.proj_down1.weight, dim=self.dim1, num_blocks=1)
        if self.proj_down1.bias is not None:
            nn.init.zeros_(self.proj_down1.bias)

        #nn.init.ones_(self.learnable_skip)

        def _init_qkv_proj(qkv_proj: LinearHeadwiseExpand):
            # use the embedding dim instead of the inner embedding dim
            small_init_(qkv_proj.weight, dim=self.dim1)
            small_init_(qkv_proj.weight, dim=self.dim2)
            if qkv_proj.bias is not None:
                nn.init.zeros_(qkv_proj.bias)

        _init_qkv_proj(self.q_proj1)
        _init_qkv_proj(self.k_proj1)
        _init_qkv_proj(self.v_proj1)
        _init_qkv_proj(self.q_proj2)
        _init_qkv_proj(self.k_proj2)
        _init_qkv_proj(self.v_proj2)

        self.mlstm_cell1.reset_parameters()


class ViLBlock(nn.Module):
    def __init__(self, dim1,dim2, direction, drop_path=0.0, norm_bias=False):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.direction = direction
        self.drop_path = drop_path
        self.norm_bias = norm_bias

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
        # x1 = self.drop_path(x1,self._forward_path)
        # return x1
        x1 = self.drop_path(x1, lambda x: self._forward_path(x, x2))
        return x1
    
    def reset_parameters(self):
        self.layer.reset_parameters()
        self.norm1.reset_parameters()
        self.norm2.reset_parameters()



#@MODELS.register_module()
class SegLSTM(nn.Module):
    def __init__(
            self,
            embed_dim1=63,
            embed_dim2=1,
            # dim1=[96,192,384,768],
            input_shape1=(63, 7, 7),
            input_shape2=(1, 7, 7),
            patch_size=1,
            depth=24,
            depth1=[4,8,8,4],
            #output_shape=(1000,),
            mode=None,
            pooling="bilateral_avg",
            drop_path_rate=0.0,
            stride=None,
            alternation="bidirectional",
            drop_path_decay=False,
            legacy_norm=False,
    ):
        super().__init__()
        self.input_shape1 = input_shape1
        self.input_shape2 = input_shape2
        #self.output_shape = output_shape
        ndim = len(self.input_shape1) - 1
        self.patch_size = to_ntuple(patch_size, n=ndim)
        self.embed_dim1 = embed_dim1
        self.embed_dim2 = embed_dim2
        # self.dim1 = dim1
        self.depth = depth
        self.depth1 = depth1
        self.stride = stride
        self.mode = mode
        self.pooling = pooling
        self.alternation = alternation
        self.drop_path_rate = drop_path_rate
        self.drop_path_decay = drop_path_decay

        # initialize patch_embed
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
        # pos embed
        self.pos_embed1 = VitPosEmbed2d(seqlens=self.patch_embed1.seqlens, dim=embed_dim1)
        self.pos_embed2 = VitPosEmbed2d(seqlens=self.patch_embed2.seqlens, dim=embed_dim2)
        # calculate stochastic depth per block
        if drop_path_decay and drop_path_rate > 0.:
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        else:
            dpr = [drop_path_rate] * depth

        # directions
        directions = []
        if alternation == "bidirectional":
            for i in range(depth):
                if i % 2 == 0:
                    directions.append(SequenceTraversal.ROWWISE_FROM_TOP_LEFT)
                else:
                    directions.append(SequenceTraversal.ROWWISE_FROM_BOT_RIGHT)
        else:
            raise NotImplementedError(f"invalid alternation '{alternation}'")

        # blocks
        self.blocks11 = nn.ModuleList(
            [
                ViLBlock(
                    dim1=embed_dim1,
                    dim2=embed_dim2,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth1[0])
            ]
        )

        self.blocks12 = nn.ModuleList(
            [
                ViLBlock(
                    dim1=embed_dim1,
                    dim2=embed_dim2,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth1[1])
            ]
        )
        self.blocks13 = nn.ModuleList(
            [
                ViLBlock(
                    dim1=embed_dim1,
                    dim2=embed_dim2,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth1[2])
            ]
        )
        self.blocks14 = nn.ModuleList(
            [
                ViLBlock(
                    dim1=embed_dim1,
                    dim2=embed_dim2,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth1[3])
            ]
        )

        self.blocks21 = nn.ModuleList(
            [
                ViLBlock(
                    dim1=embed_dim2,
                    dim2=embed_dim1,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth1[0])
            ]
        )

        self.blocks22 = nn.ModuleList(
            [
                ViLBlock(
                    dim1=embed_dim2,
                    dim2=embed_dim1,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth1[1])
            ]
        )
        self.blocks23 = nn.ModuleList(
            [
                ViLBlock(
                    dim1=embed_dim2,
                    dim2=embed_dim1,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth1[2])
            ]
        )
        self.blocks24 = nn.ModuleList(
            [
                ViLBlock(
                    dim1=embed_dim2,
                    dim2=embed_dim1,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth1[3])
            ]
        )


    def load_state_dict(self, state_dict, strict=True):
        # interpolate pos_embed for different resolution (e.g. for fine-tuning on higher-resolution)
        old_pos_embed = state_dict["pos_embed.embed"]
        if old_pos_embed.shape != self.pos_embed.embed.shape:
            state_dict["pos_embed.embed"] = interpolate_sincos(embed=old_pos_embed, seqlens=self.pos_embed.seqlens)
        return super().load_state_dict(state_dict=state_dict, strict=strict)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed.embed"}

    def forward(self, x1,x2):
        x1=x1.reshape(-1,63,7,7)
        x2=x2.reshape(-1,1,7,7)
        #outs = []
        # embed patches
        # add pos_embed
        x1 = self.pos_embed1(self.patch_embed1(x1))
        x2 = self.pos_embed2(self.patch_embed2(x2))
        # flatten to 1d
        b = x1.shape[0]
        d = x1.shape[-1]
        x1 = torch.flatten(x1, start_dim=1, end_dim=-2).view(b, -1, d)#x1 = einops.rearrange(x1, "b ... d -> b (...) d")
        b = x2.shape[0]
        d = x2.shape[-1]
        x2 = torch.flatten(x2, start_dim=1, end_dim=-2).view(b, -1, d)
        #x2 = einops.rearrange(x2, "b ... d -> b (...) d")
        # apply blocks1

        for block in self.blocks11:
            x1 = block(x1,x2)
        for block in self.blocks21:
            x2 = block(x2,x1)
        for block in self.blocks12:
            x1 = block(x1,x2)
        for block in self.blocks22:
            x2 = block(x2,x1)
        for block in self.blocks13:
            x1 = block(x1,x2)
        for block in self.blocks23:
            x2 = block(x2,x1)
        for block in self.blocks14:
            x1 = block(x1,x2)  
        for block in self.blocks24:
            x2 = block(x2,x1) 
        # ;     #print("-------------------------------------------------------------------")
        # ; # convert 1d shape back to 2d
        # ;     B, N, C = x1.shape
        # ; # H, W = int(math.sqrt(N)), int(math.sqrt(N))
        # ; # x1 = einops.rearrange(x1, "b (h w) c -> b c h w", h=H, w=W)
        # ; # # x = self.downsample1(x)
        # ; # #outs.append(x)
        # ; #print(f"    blocks11??   x1?    {x1.shape}")
        # ; # apply blocks2
        # ; #x1 = einops.rearrange(x1, "b c h w -> b (h w) c")
        # ; for block in self.blocks12:
        # ;     x1 = block(x1)
        # ;     #print("-------------------------------------------------------------------")
        # ; # convert 1d shape back to 2d
        # ; B, N, C = x1.shape
        # ; # H, W = int(math.sqrt(N)), int(math.sqrt(N))
        # ; # x1 = einops.rearrange(x1, "b (h w) c -> b c h w", h=H, w=W)
        # ; # # x = self.downsample2(x)
        # ; # #outs.append(x)
        # ; #print(f"    blocks12??   x1?    {x1.shape}")
        # ; # apply blocks3
        # ; #x1 = einops.rearrange(x1, "b c h w -> b (h w) c")
        # ; for block in self.blocks13:
        # ;     x1 = block(x1)
        # ;     #print("-------------------------------------------------------------------")
        # ; # convert 1d shape back to 2d
        # ; B, N, C = x1.shape
        # ; # H, W = int(math.sqrt(N)), int(math.sqrt(N))
        # ; # x1 = einops.rearrange(x1, "b (h w) c -> b c h w", h=H, w=W)
        # ; # # x = self.downsample3(x)
        # ; # #outs.append(x)
        # ; #print(f"    blocks13??   x1?    {x1.shape}")
        # ; # apply blocks4
        # ; #x1 = einops.rearrange(x1, "b c h w -> b (h w) c")
        # ; for block in self.blocks14:
        # ;     x1= block(x1)
        # ;     #print("-------------------------------------------------------------------")
        # ; # convert 1d shape back to 2d
        # ; B, N, C = x1.shape
        # ; # H, W = int(math.sqrt(N)), int(math.sqrt(N))
        # ; # x1 = einops.rearrange(x1, "b (h w) c -> b c h w", h=H, w=W)
        # ; # # x = self.downsample4(x)
        # ; # # print("x.shape:",x.size())
        # ; # #outs.append(x)
        # ; #print(f"    blocks14??   x1?    {x1.shape}")
        

        # for i in range(1,5):
        #     for block in self.blocks2i:
        #         x2 = block(x2,x1)
 # apply blocks1
        # ; for block in self.blocks21:
        # ;     x2 = block(x2)
        # ;     #print("-------------------------------------------------------------------")
        # ; # convert 1d shape back to 2d
        # ; B, N, C = x2.shape
        # ; # H, W = int(math.sqrt(N)), int(math.sqrt(N))
        # ; # x2 = einops.rearrange(x2, "b (h w) c -> b c h w", h=H, w=W)
        # ; # # x = self.downsample1(x)
        # ; # #outs.append(x)
        # ; #print(f"    blocks21??   x2?    {x2.shape}")
        # ; # # apply blocks2
        # ; # x2 = einops.rearrange(x2, "b c h w -> b (h w) c")
        # ; for block in self.blocks22:
        # ;     x2 = block(x2)
        # ;     #print("-------------------------------------------------------------------")
        # ; # convert 1d shape back to 2d
        # ; B, N, C = x2.shape
        # ; # H, W = int(math.sqrt(N)), int(math.sqrt(N))
        # ; # x2 = einops.rearrange(x2, "b (h w) c -> b c h w", h=H, w=W)
        # ; # # x = self.downsample2(x)
        # ; # #outs.append(x)
        # ; #print(f"    blocks22??   x2?    {x2.shape}")
        # ; # # apply blocks3
        # ; # x2 = einops.rearrange(x2, "b c h w -> b (h w) c")
        # ; for block in self.blocks23:
        # ;     x2 = block(x2)
        # ;     #print("-------------------------------------------------------------------")
        # ; # convert 1d shape back to 2d
        # ; B, N, C = x2.shape
        # ; # H, W = int(math.sqrt(N)), int(math.sqrt(N))
        # ; # x2 = einops.rearrange(x2, "b (h w) c -> b c h w", h=H, w=W)
        # ; # # x = self.downsample3(x)
        # ; # #outs.append(x)
        # ; #print(f"    blocks23??   x2?    {x2.shape}")
        # ; # # apply blocks4
        # ; # x2 = einops.rearrange(x2, "b c h w -> b (h w) c")
        # ; for block in self.blocks24:
        # ;     x2= block(x2)
        # ; # convert 1d shape back to 2d
        # ; B, N, C = x2.shape
        # ; #print(f"    blocks24??   x2?    {x2.shape}")
        # ; # H, W = int(math.sqrt(N)), int(math.sqrt(N))
        # ; # x2 = einops.rearrange(x2, "b (h w) c -> b c h w", h=H, w=W)
        # ; # # x = self.downsample4(x)
        # ; # # print("x.shape:",x.size())
        # ; # #outs.append(x)
        return x1,x2


class Conv2dFilterBank1(nn.Module):
    def __init__(self, in_channels: int = 288, filter_num: int = 4, kernel_size: int = 3,
                 intermediate_channels: Union[int, List[int], None] = None):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size should be odd number!"
        padding = kernel_size // 2

        conv_filter_bank, layer_in_channels = [], in_channels
        for layer_out_channels in intermediate_channels:
            conv_filter_bank.extend(
                [nn.Conv2d(
                    in_channels=layer_in_channels, out_channels=layer_out_channels,
                    kernel_size=kernel_size, padding=padding
                ), nn.GELU()]
            )
            layer_in_channels = layer_out_channels
        conv_filter_bank.append(
            nn.Conv2d(in_channels=layer_in_channels, out_channels=filter_num, kernel_size=kernel_size, padding=padding)
        )
        self.conv_filter_bank = nn.Sequential(*conv_filter_bank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # get the height and width for reshaping
        side_len = int(math.sqrt(x.shape[-2]))
        # (B, N_patch, C) -> (B, C, N_patch) -> (B, C, H, W)
        x = x.permute(0, 2, 1).reshape(x.shape[0], -1, side_len, side_len)
        # (B, C, H, W) -> (B, N_filter, H, W)
        x = self.conv_filter_bank(x)
        # (B, N_filter, H, W) -> (B, N_filter, N_patch) -> (B, N_patch, N_filter)
        x = x.flatten(2).permute(0, 2, 1)
        return x
class Conv2dFilterBank2(nn.Module):
    def __init__(self, in_channels: int = 42, filter_num: int = 4, kernel_size: int = 3,
                 intermediate_channels: Union[int, List[int], None] = None):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size should be odd number!"
        padding = kernel_size // 2

        conv_filter_bank, layer_in_channels = [], in_channels
        for layer_out_channels in intermediate_channels:
            conv_filter_bank.extend(
                [nn.Conv2d(
                    in_channels=layer_in_channels, out_channels=layer_out_channels,
                    kernel_size=kernel_size, padding=padding
                ), nn.GELU()]
            )
            layer_in_channels = layer_out_channels
        conv_filter_bank.append(
            nn.Conv2d(in_channels=layer_in_channels, out_channels=filter_num, kernel_size=kernel_size, padding=padding)
        )
        self.conv_filter_bank = nn.Sequential(*conv_filter_bank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # get the height and width for reshaping
        side_len = int(math.sqrt(x.shape[-2]))
        # (B, N_patch, C) -> (B, C, N_patch) -> (B, C, H, W)
        x = x.permute(0, 2, 1).reshape(x.shape[0], -1, side_len, side_len)
        # (B, C, H, W) -> (B, N_filter, H, W)
        x = self.conv_filter_bank(x)
        # (B, N_filter, H, W) -> (B, N_filter, N_patch) -> (B, N_patch, N_filter)
        x = x.flatten(2).permute(0, 2, 1)
        return x

class SelectiveFusionGate(nn.Module):
    def __init__(self, in_channels_per_feat1=63, in_channels_per_feat2=1, filter_num=2,feat_num: int = 2,
                 intermediate_channels: Union[int, List[int], None] = None, filter_type= 'conv2d',n_classes=6):
        super(SelectiveFusionGate, self).__init__()
        self.SEGLSTM=SegLSTM()
        self.feat_num = feat_num
        self.in_channels_per_feat1 = in_channels_per_feat1
        self.in_channels_per_feat2 = in_channels_per_feat2
        self.align_conv1 = nn.Conv2d(in_channels_per_feat2, in_channels_per_feat1, kernel_size=1)
        self.align_conv2 = nn.Conv2d(in_channels_per_feat1, in_channels_per_feat2, kernel_size=1)
        if intermediate_channels is None:
            intermediate_channels = []
        if isinstance(intermediate_channels, int):
            intermediate_channels = [intermediate_channels]

        #in_channels = in_channels_per_feat1 + in_channels_per_feat2
        in_channels1=2*in_channels_per_feat1
        in_channels2=2*in_channels_per_feat2
        # if filter_type == 'linear':
        #     filter_bank, layer_in_features = [], in_channels
        #     for layer_out_features in intermediate_channels:
        #         filter_bank.extend(
        #             [nn.Linear(in_features=layer_in_features, out_features=layer_out_features), nn.GELU()]
        #         )
        #         layer_in_features = layer_out_features
        #     filter_bank.append(nn.Linear(in_features=layer_in_features, out_features=filter_num * feat_num))
        #     self.filter_bank = nn.Sequential(*filter_bank)

        if filter_type == 'conv2d':
            self.filter_bank1 = Conv2dFilterBank1(
                in_channels=in_channels1, filter_num=filter_num * feat_num, intermediate_channels=intermediate_channels
            )
            self.filter_bank2 = Conv2dFilterBank2(
                in_channels=in_channels2, filter_num=filter_num * feat_num, intermediate_channels=intermediate_channels
            )
        else:
            raise NotImplementedError(f"Filter type {filter_type} not implemented!")

    def forward(self, x1, x2):
        x1,x2=self.SEGLSTM(x1,x2)
        x1 = x1.transpose(1,2).reshape(-1,63, 7, 7)
        x2 = x2.transpose(1,2).reshape(-1,1, 7, 7)
        x_1=x1
        x_2=x2
        x2 = self.align_conv1(x2)
        combined_feats = torch.cat([x1, x2], dim=1)
        b, c, h, w = combined_feats.shape
        n_patch = h * w
        combined_feats_flat = combined_feats.view(b, c, n_patch).permute(0, 2, 1)  # (B, N_patch, C)16,49,288
        weights = self.filter_bank1(combined_feats_flat)  # (B, N_patch, filter_num*feat_num)
        weights = weights.view(b, h, w, self.feat_num, -1).permute(0, 3, 1, 2, 4)  # (B, feat_num, H, W)
        weights = torch.softmax(weights[..., 0], dim=1)  #   ??? ? ?  
       
        weight11 = weights[:, 0:1, :, :]  # (B, 1, H, W)
        weight12 = weights[:, 1:2, :, :]  # (B, 1, H, W)
       
        fused_feat1 = weight11 * x1 + weight12 * x2  # (B, 144, H, W)



        x1 = self.align_conv2(x1)
      
        combined_feats2 = torch.cat([x1, x_2], dim=1)
       
        b, c, h, w = combined_feats2.shape#16,42,7,7
        n_patch = h * w
        combined_feats_flat2 = combined_feats2.view(b, c, n_patch).permute(0, 2, 1)  # (B, N_patch, C)
        weights = self.filter_bank2(combined_feats_flat2)  # (B, N_patch, filter_num*feat_num)
        weights = weights.view(b, h, w, self.feat_num, -1).permute(0, 3, 1, 2, 4)  # (B, feat_num, H, W)
        weights = torch.softmax(weights[...,0], dim=1)  
        weight21 = weights[:, 0:1, :, :]  # (B, 1, H, W)
        weight22 = weights[:, 1:2, :, :]  # (B, 1, H, W)

       
        l=np.random.rand()
     
        fused_feat2 = weight21 * x1 + weight22 * x_2  # (B, 21, H, W)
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
    def __init__(self, in_channels_hsi=63, in_channels_cls=1, embed_dim=9, num_classes=6, patch_size=1,stride=1):
        super(MFT_Fusion, self).__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.SelectiveFusionGate=SelectiveFusionGate()

        self.hsi_encoder = nn.Sequential(
            HetConv(in_channels_hsi, embed_dim, kernel_size=3,padding=1),  #   ?  embed_dim
            nn.BatchNorm2d(embed_dim),
            nn.ReLU()
        )#16,embed_dim,7,7
        
       
        self.cls_encoder = nn.Sequential(
            nn.Conv2d(in_channels_cls, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1))  # ?  ?1x1   ? CLS Token
        )#16,embed_dim,1,1
        
        
        self.pos_embed = nn.Parameter(torch.randn(1, 50, embed_dim))  # CLS(1) + Patches(N) 1 + (patch_size**2),
        self.dropout = nn.Dropout(0.1)
        
        # Transformer Encoder
        self.blocks = nn.ModuleList([Block(embed_dim) for _ in range(2)])
        self.norm = LayerNorm(embed_dim)
        
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x1, x2):
        fused_feat1,fused_feat2,fused_feat3,fused_feat4,fused_feat5,fused_feat6=self.SelectiveFusionGate(x1,x2)
        fused_feat1 = self.hsi_encoder(fused_feat1)  # [B, embed_dim, H, W]
        patch_tokens_1 = einops.rearrange(fused_feat1, 'b c h w -> b (h w) c')  # [B, N, embed_dim], N=H*W=49
        
       
        fused_feat2= self.cls_encoder(fused_feat2)  # [B, embed_dim, 1, 1]
        cls_token_1 = einops.rearrange(fused_feat2, 'b c h w -> b (h w) c')  # [B, 1, embed_dim]
        
       
        tokens_1 = torch.cat([cls_token_1, patch_tokens_1], dim=1)  # [B, 1+N, embed_dim]
        tokens_1 = self.dropout(tokens_1 + self.pos_embed[:, :tokens_1.shape[1]] )
        
        
        cls_token_1, patch_tokens_1 = tokens_1[:, 0:1], tokens_1[:, 1:]  # [B,1,D]    [B,N,D]
        for block in self.blocks:
            cls_token_1 = block(cls_token_1, patch_tokens_1)  #       CLS Token
        

 
        fused_feat3 = self.hsi_encoder(fused_feat3)  # [B, embed_dim, H, W]
        patch_tokens_2 = einops.rearrange(fused_feat3, 'b c h w -> b (h w) c')  # [B, N, embed_dim], N=H*W=49
        fused_feat4= self.cls_encoder(fused_feat4)  # [B, embed_dim, 1, 1]
        cls_token_2 = einops.rearrange(fused_feat4, 'b c h w -> b (h w) c')  # [B, 1, embed_dim]
        
       
        tokens_2 = torch.cat([cls_token_2, patch_tokens_2], dim=1)  # [B, 1+N, embed_dim]
        tokens_2 = self.dropout(tokens_2 + self.pos_embed[:, :tokens_2.shape[1]] ) 
        
       
        cls_token_2, patch_tokens_2 = tokens_2[:, 0:1], tokens_2[:, 1:]  # [B,1,D]    [B,N,D]
        
        for block in self.blocks:
            cls_token_2 = block(cls_token_2, patch_tokens_2)  #       CLS Token

       
        fused_feat5 = self.hsi_encoder(fused_feat5)  # [B, embed_dim, H, W]
        patch_tokens_3 = einops.rearrange(fused_feat5, 'b c h w -> b (h w) c')  # [B, N, embed_dim], N=H*W=49
        
       
        fused_feat6= self.cls_encoder(fused_feat6)  # [B, embed_dim, 1, 1]
        cls_token_3 = einops.rearrange(fused_feat6, 'b c h w -> b (h w) c')  # [B, 1, embed_dim]
        
       
        tokens_3 = torch.cat([cls_token_3, patch_tokens_3], dim=1)  # [B, 1+N, embed_dim]
        tokens_3 = self.dropout(tokens_1 + self.pos_embed[:, :tokens_3.shape[1]] ) 
        
       
        cls_token_3, patch_tokens_3 = tokens_3[:, 0:1], tokens_3[:, 1:]  # [B,1,D]    [B,N,D]
        
        # Transformer Encoder
        for block in self.blocks:
            cls_token_3 = block(cls_token_3, patch_tokens_3)  #       CLS Token
        out_1 = self.classifier(self.norm(cls_token_1).squeeze(1))  # [B, num_classes]
        out_2 = self.classifier(self.norm(cls_token_2).squeeze(1))
        out_3 = self.classifier(self.norm(cls_token_3).squeeze(1))
        #print(f"?  batch-size   out123size?{out_1.shape,out_2.shape,out_3.shape}")
        return out_1,out_2,out_3



model = MFT_Fusion().to(device)#144,21,36,15,1,1
loss_function = nn.CrossEntropyLoss().to(device)


epochs = 200
base_lr =0.001
max_iter = 30  # Update learning rate every 30 epochs
power = 0.5
optimizer = optim.Adam(model.parameters(), lr=base_lr,weight_decay=0.001)
#scheduler = optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: (1 - epoch/max_iter)**power if epoch < max_iter else 0)
scheduler = StepLR(optimizer, step_size=30, gamma=0.5)
md_path = "/home/wcy/CODE/tcsvt/code_sources/Trento_7*7_draw.md"
checkpoint= "/home/data/wangchaoyang/checkpoint7*7/Trento_77.pt"
os.makedirs(os.path.dirname(md_path), exist_ok=True)


with open(md_path, "w", encoding="utf-8") as f:
    f.write("| Epoch | Train Loss | Val Loss | Train OA (%) | Val OA (%) | AA (%) | Kappa (%) |\n")
    f.write("|------:|-----------:|---------:|-------------:|-----------:|-------:|----------:|\n")
print(torch.cuda.memory_summary())

def train(model, train_loader, criterion, optimizer,test_loader, epochs):
    best_acc = 0.0
    best_model = None
    for epoch in range(epochs+1):
        num_correct = 0
        num_total = 0
        model.train()


        log_step = 50
        loop=tqdm(enumerate(train_loader),total = len(train_loader),leave=False)
        for batch_idx, (x1,x2, target) in loop:
            optimizer.zero_grad()
            x1 = x1.to(torch.float32).to(device)
            x2 = x2.to(torch.float32).to(device)
            #target = target.to(device).long()
            target=target.to(device)
            output1,output2,output3 = model(x1,x2)
            print(f"the out put shape is resprctively{output1.shape,output2.shape,output3.shape}")
            output1, output2, output3 = output1.to(device),output2.to(device),output3.to(device)
            loss = criterion(output3, target)+F.mse_loss(output1,output3).to(device)+F.mse_loss(output2,output3).to(device)
            loss.backward()
            optimizer.step()
            pred_classes = torch.argmax(output3, dim=1)
            target = torch.argmax(target, dim=1)
            num_correct += torch.sum(pred_classes == target)
            num_total += target.size(0)
        scheduler.step()

        train_acc = num_correct.item() / num_total


    

        test_loss = 0
        num_correct = 0
        num_total = 0
        if Train == False:
            model.eval()
        class_correct = torch.zeros(num_classes).to(device)
        class_total = torch.zeros(num_classes).to(device)

        with torch.no_grad():
            loop=tqdm(enumerate(test_loader),total = len(test_loader),leave=False)

            for batch_idx,(x1,x2, target) in loop:
                x1 = x1.to(torch.float32).to(device)
                x2 = x2.to(torch.float32).to(device)
                target=target.to(device)

                p1,p2,predictions = model(x1,x2)
                predictions, p1, p2=predictions.to(device),p1.to(device),p2.to(device)
                target_size = target.size(0)
                test_loss += (criterion(predictions, target)+F.mse_loss(p1,predictions).to(device)+F.mse_loss(p2,predictions).to(device)).item()*target_size

                pred_classes = torch.argmax(predictions, dim=1).cpu()
                target = torch.argmax(target, dim=1).cpu()
                #target = target.detach().cpu() 
                c = confusion_matrix(target, pred_classes) 
                c = torch.from_numpy(c)

                overall_acc = torch.sum(torch.diag(c)) / torch.sum(c)
                per_class_acc = torch.diag(c) / torch.sum(c, axis=1)
                true_total = torch.sum(c, axis=1)
                pre_toral = torch.sum(c, axis=0)
                sample_total = torch.sum(c)
                change_agreement = torch.sum(true_total * pre_toral) / (sample_total * sample_total)
                k = (overall_acc - change_agreement) / (1 - change_agreement)



            if epoch % 1 == 0: 
                data = []
                test_loss /= len(test_loader.dataset)


                count = 0
                sum = 0
                for number in per_class_acc:

                    count += 1
                    sum = sum + number
                    data.append(number * 100)
                sum = sum / count
                print("epoch %i: Train_loss: %f, Val_loss: %f, Train_OA: %f, Val_OA: %f, Kappa: %.4f" % (
                    epoch, loss.item(), test_loss, train_acc, overall_acc, k))
                print("AA:{0:.4f}".format(sum))
            log_line = (
                f"| {epoch} | {loss.item():.4f} | {test_loss:.4f} | "
                f"{train_acc*100:.2f} | {overall_acc*100:.2f} |  {float(sum)*100:.2f}  | {k*100:.2f} |\n"
            )
            with open(md_path, "a", encoding="utf-8") as f:
                f.write(log_line)
            if isinstance(model,torch.nn.DataParallel):
                torch.save(model.module.state_dict(),checkpoint)
            else :
                torch.save(model.state_dict(),checkpoint)
                data.append(overall_acc * 100)
                data.append(sum * 100)
                data.append(k*100)

        # checkpoint_path = "/home/data/wangchaoyang/checkpoint/mLSTM_d_Houston2013(qkv=1).pt"
        # Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

        # # 保存模型权重
        # if isinstance(model, torch.nn.DataParallel):
        #     torch.save(model.module.state_dict(), checkpoint_path)
        # else:
        #     torch.save(model.state_dict(), checkpoint_path)
        # #if epoch == cfg.model.training_settings.early_stop:
        #     #break
        # print(f"模型权重已保存至: {checkpoint_path}")

                # new_row = worksheet.max_row + 1
                # for i in range(0, 18):
                #     worksheet.cell(row=new_row, column=i + 1).value = "{:.2f}".format(data[i])

                # workbook.save('cross_output.xlsx')

    # #画图
    # print('drawimg map')
    # pred_test = []
    # for one, two in zip(drawmap_loder1, drawmap_loder2):


    #     data1 = one[0]
    #     data2 = two[0]
    #     label = two[1]
    #     data1 = torch.tensor(data1)
    #     data2 = torch.tensor(data2)

    #     x1 = data1.to(torch.float32).to(device)
    #     x2 = data2.to(torch.float32).to(device)


    #     predictions, p1, p2 = model(x1, x2)
    #     predictions, p1, p2 = predictions.to(device), p1.to(device), p2.to(device)
    #     pred_classes = torch.argmax(predictions, dim=1).cpu()
    #     pred_test.extend(pred_classes)
    # pred_test = np.array(pred_test)
    # print(pred_test.shape)


    # # 15个类别每种用一个颜色代表
    # colormap = np.array([[76, 176, 58],
    #                      [124, 193, 46],
    #                      [63, 132, 87],
    #                      [57, 132, 63],
    #                      [139, 71, 46],
    #                      [111, 195, 199],
    #                      [255, 255, 255],
    #                      [201, 169, 206],
    #                      [219, 39, 40],
    #                      [116, 32, 36],
    #                      [60, 94, 171],
    #                      [217, 225, 57],
    #                      [215, 132, 36],
    #                      [76, 43, 126],
    #                      [228, 97, 77]])
    # num_class = 15
    # colormap = colormap * 1.0 / 255
    # X_result = np.zeros((664845, 3))  # 创建一个RGB的houston图像

    # for i in range(0, num_class):
    #     index = np.where(pred_test == i)[0]  # 取出所有值等于i的元素在X_result数组中的下标
    #     X_result[index, 0] = colormap[i, 0]  # 将这些元素的第0列赋值为colormap中第i个元素的第0列 R
    #     X_result[index, 1] = colormap[i, 1]  # 将这些元素的第1列赋值为colormap中第i个元素的第1列 G
    #     X_result[index, 2] = colormap[i, 2]  # 将这些元素的第2列赋值为colormap中第i个元素的第2列 B

    # X_result = np.reshape(X_result, (349, 1905, 3))
    # plt.imsave('map(cross2).png', X_result)

DO_TRAIN = False
DO_WHOLE_MAP_VIZ = True  # set False if you only want training/eval

# Houston 2013 (15 classes) palette used in yangdanian.md
HOUSTON_COLORMAP = (np.array([
    [0,   0,   205],
    [0,   8,   255],
    [0,   77,  255],
    [0,   145, 255],
    [0,   212, 255],
    [41,  255, 206],
    [96,  255, 151],
    [151, 255, 96 ],
    [206, 255, 41 ],
    [255, 230, 0  ],
    [255, 167, 0  ],
    [255, 104, 0  ],
    [255, 41,  0  ],
    [205, 0,   0  ],
    [128, 0,   0  ],
], dtype=np.float32) / 255.0)

def _take_x(batch):
    """Support DataLoader that yields (x, y) or (x, y, idx) etc."""
    if isinstance(batch, (tuple, list)):
        return batch[0]
    return batch
@torch.no_grad()
def predict_full_map(model, hsi_loader, lidar_loader, device):
    """
    Run inference on every pixel (patch-wise) and return a flat label vector of length row*col.
    We assume hsi_loader and lidar_loader are aligned (same order, shuffle=False).
    """
    model.eval()
    preds = []
    # hsi_loader / lidar_loader 可能是 DataLoader 也可能是 generator
    try:
        total = min(len(hsi_loader), len(lidar_loader))
    except TypeError:
        total = None  # generator 没有 __len__，tqdm 不用 total 也能跑

    ws = 7          # patch size
    C_hsi = 63     # HSI 通道数
    C_lidar = 1    # LiDAR 通道数

    for b1, b2 in tqdm(zip(hsi_loader, lidar_loader),
                       total=total,
                       desc="Full-map inference",
                       leave=False):
        # 1) 取出 batch 里的 x（可能是 (x,y) 或 (x,y,idx)）
        x1_raw = _take_x(b1)

        x2_raw = _take_x(b2)

        # 2) numpy -> torch（如果已经是 torch.Tensor 就直接用）
        if isinstance(x1_raw, np.ndarray):
            x1 = torch.from_numpy(x1_raw)
        else:
            x1 = x1_raw

        if isinstance(x2_raw, np.ndarray):
            x2 = torch.from_numpy(x2_raw)
        else:
            x2 = x2_raw

        x1 = x1.to(torch.float32).to(device)
        x2 = x2.to(torch.float32).to(device)

        # 3) 从扁平向量还原成 (B, C, H, W)
        # 目前 generate_batch / generate_batch1 输出形状：
        #   x1: (B, 7*7*144)  -> 先还原成 (B, 7, 7, 144) 再转成 (B, 144, 7, 7)
        #   x2: (B, 7*7*21)   -> 先还原成 (B, 7, 7, 21)  再转成 (B, 21, 7, 7)
        B1, D1 = x1.shape
        B2, D2 = x2.shape
        assert B1 == B2, "HSI / LiDAR batch size mismatch"
        assert D1 == ws * ws * C_hsi, f"HSI flat dim {D1} != {ws*ws*C_hsi}"
        assert D2 == ws * ws * C_lidar, f"LiDAR flat dim {D2} != {ws*ws*C_lidar}"

        # 还原为 HWC，然后转成 CHW
        x1 = x1.view(B1, ws, ws, C_hsi).permute(0, 3, 1, 2).contiguous().view(B1, C_hsi * ws * ws)      # (B,7056) CHW-flat
        x2 = x2.view(B2, ws, ws, C_lidar).permute(0, 3, 1, 2).contiguous().view(B2, C_lidar * ws * ws)   # (B,1029) CHW-flat


        # 4) 前向推理
        out = model(x1, x2)
        # model returns (out_1, out_2, out_3); use fusion logits out_3 for visualization
        logits = out[2] if isinstance(out, (tuple, list)) and len(out) >= 3 else out

        # 5) 取每个样本的预测类别
        preds.append(torch.argmax(logits, dim=1).detach().cpu().numpy())

    # 拼成一个长度约 row*col 的一维向量
    return np.concatenate(preds, axis=0)


def _colorize(label_flat, row, col, colormap, mask0=None):
    """label_flat: [row*col] with values in [0, num_classes-1]. mask0: gt==0 -> black."""
    lab = label_flat.reshape(row, col).astype(np.int64)
    lab = np.clip(lab, 0, colormap.shape[0]-1)
    rgb = colormap[lab]  # [row, col, 3]
    if mask0 is not None:
        rgb = rgb.copy()
        rgb[mask0 == 0] = 0
    return rgb

def run_whole_map_viz(model, checkpoint_path, drawmap_loder1, drawmap_loder2, ground_truth, row, col, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    # Load trained weights (if checkpoint exists)
    if checkpoint_path and os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device)
        if isinstance(model, torch.nn.DataParallel):
            model.module.load_state_dict(state_dict)
        else:
            model.load_state_dict(state_dict)

    pred_flat = predict_full_map(model, drawmap_loder1, drawmap_loder2, device)  # 5个batch*64=320像素


    pred_flat = pred_flat[: row * col]  # safety

    gt2d = ground_truth.reshape(row, col)
    rgb_pred_full = _colorize(pred_flat, row, col, HOUSTON_COLORMAP, mask0=None)
    rgb_pred_masked = _colorize(pred_flat, row, col, HOUSTON_COLORMAP, mask0=gt2d)

    # optional: ground-truth colored map (mask zeros)
    gt_idx = gt2d.astype(np.int64) - 1  # 1..15 -> 0..14
    gt_idx[gt2d == 0] = 0  # placeholder; will be masked to black
    rgb_gt = _colorize(gt_idx.reshape(-1), row, col, HOUSTON_COLORMAP, mask0=gt2d)

    # Save
    plt.imsave(os.path.join(save_dir, f"{MODEL}_pred_full.png"), rgb_pred_full)
    plt.imsave(os.path.join(save_dir, f"{MODEL}_pred_masked.png"), rgb_pred_masked)
    plt.imsave(os.path.join(save_dir, f"{MODEL}_gt.png"), rgb_gt)

    # Save label map (back to 1..15 if you want to match original gt convention)
    scio.savemat(os.path.join(save_dir, f"{MODEL}_pred_labels.mat"),
                {"pred": pred_flat.reshape(row, col) + 1})

if DO_TRAIN:
    train(model, train_loader, loss_function, optimizer, val_loader, epochs)
if DO_WHOLE_MAP_VIZ:
    run_whole_map_viz(model, checkpoint, drawmap_loder1, drawmap_loder2, ground_truth, row, col,save_dir="/home/wcy/CODE/tcsvt/code_sources/cls_map_Trento")

