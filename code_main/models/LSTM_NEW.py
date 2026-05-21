# from typing import List, Union
# import numpy as np
# import torch.nn.functional as F
# import scipy.io as scio
# import torch
# from openpyxl import load_workbook, Workbook
# from sklearn.metrics import confusion_matrix
# from torch import nn, optim, rand
# from torch.optim.lr_scheduler import ExponentialLR, StepLR, LambdaLR
# from torch.utils.data import TensorDataset, DataLoader
# import matplotlib.pyplot as plt
# from tqdm import tqdm
# from models.py_utils import mirror_concatenate,same_seeds,generate_batch,generate_batch1,sampling,generate_cube,random_mini_batches_standardtwoModality
# import math
# from enum import Enum
# import einops
# from einops import rearrange, repeat
# from models.vision_lstm_util import interpolate_sincos, to_ntuple, VitPatchEmbed, VitPosEmbed2d, DropPath
# #from mmseg.registry import MODELS
# from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
# torch.cuda.empty_cache()


# class HetConv(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None):
#         super(HetConv, self).__init__()
#         self.gwc = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, groups=out_channels, padding=kernel_size//2, stride=stride)
#         self.pwc = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
#     def forward(self, x):
#         return self.gwc(x) + self.pwc(x)

# class MCrossAttention(nn.Module):
#     def __init__(self, dim, num_heads=2, qkv_bias=False, qk_scale=None, attn_drop=0.1, proj_drop=0.1):
#         super().__init__()
#         self.num_heads = num_heads
#         self.head_dim = dim // self.num_heads
#         print(f"toudeweidushushi{self.head_dim}")
#         self.scale =  self.head_dim ** -0.5
#         self.wq = nn.Linear(dim, dim, bias=qkv_bias)
#         self.wk = nn.Linear(dim, dim, bias=qkv_bias)
#         self.wv = nn.Linear(dim, dim, bias=qkv_bias)
#         self.attn_drop = nn.Dropout(attn_drop)
#         #self.proj = nn.Linear(dim, dim)
#         self.proj_drop = nn.Dropout(proj_drop)

#     def forward(self, cls_token, patch_tokens):
#         B, N, C = patch_tokens.shape  # patch_tokens: [B, num_patches, dim]
#         q = self.wq(cls_token).view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B, H, 1, D]2,6,1,6
#         k = self.wk(patch_tokens).view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B, H, N, D]2,6,49,6
#         v = self.wv(patch_tokens).view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B, H, N, D]
        
#         attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, 1, N]
#         attn = attn.softmax(dim=-1)
#         attn = self.attn_drop(attn)
        
#         x = (attn @ v).transpose(1, 2)  # [B, 1, N, D] -> [B, 1, H, D] -> [B, 1, C]
#         #print(f"经过多头注意力机制之后x的维度是{x.shape}")
#         x=einops.rearrange(x, 'b c h w -> b c (h w) ')
#         #print(f"经过多头注意力机制之后x的维度是{x.shape}")
#         #x = self.proj(x.squeeze(1))  # [B, 1,C].squeeze(1)
#         x = self.proj_drop(x)
#         return x

# class Block(nn.Module):
#     def __init__(self, dim):
#         super(Block, self).__init__()
#         self.norm1 = LayerNorm(dim)
#         self.attn = MCrossAttention(dim)
#         self.norm2 = LayerNorm(dim)
#         self.mlp = nn.Sequential(
#             nn.Linear(dim, 512),
#             nn.GELU(),
#            nn.Dropout(0.1),
#            nn.Linear(512, dim),
#             nn.Dropout(0.1)
#         )
    
#     def forward(self, cls_token, patch_tokens):
#         # Cross-Attention
#         h = cls_token
#         cls_token = self.norm1(cls_token)
#         cls_token = self.attn(cls_token, patch_tokens) + h
        
#         # MLP
#         h = cls_token
#         cls_token = self.norm2(cls_token)
#         cls_token = self.mlp(cls_token) + h
#         return cls_token

# class SequenceTraversal(Enum):
#     ROWWISE_FROM_TOP_LEFT = "rowwise_from_top_left"
#     ROWWISE_FROM_BOT_RIGHT = "rowwise_from_bot_right"


# def bias_linspace_init_(param: torch.Tensor, start: float = 3.4, end: float = 6.0) -> torch.Tensor:
#     """Linearly spaced bias init across dimensions."""
#     assert param.dim() == 1, f"param must be 1-dimensional (typically a bias), got {param.dim()}"
#     n_dims = param.shape[0]
#     init_vals = torch.linspace(start, end, n_dims)
#     with torch.no_grad():
#         param.copy_(init_vals)
#     return param


# def small_init_(param: torch.Tensor, dim: int) -> torch.Tensor:
#     """
#     Fills the input Tensor with values according to the method described in Transformers without Tears: Improving
#     the Normalization of Self-Attention - Nguyen, T. & Salazar, J. (2019), using a normal distribution.
#     Adopted from https://github.com/EleutherAI/gpt-neox/blob/main/megatron/model/init_functions.py.
#     """
#     std = math.sqrt(2 / (5 * dim))
#     torch.nn.init.normal_(param, mean=0.0, std=std)
#     return param


# def wang_init_(param: torch.Tensor, dim: int, num_blocks: int):
#     """ Adopted from https://github.com/EleutherAI/gpt-neox/blob/main/megatron/model/init_functions.py. """
#     std = 2 / num_blocks / math.sqrt(dim)
#     torch.nn.init.normal_(param, mean=0.0, std=std)
#     return param


# class Permute(nn.Module):
#     def __init__(self, *args):
#         super().__init__()
#         self.args = args

#     def forward(self, x: torch.Tensor):
#         return x.permute(*self.args)

# def parallel_stabilized_simple(
#         queries: torch.Tensor,
#         keys: torch.Tensor,
#         values: torch.Tensor,
#         igate_preact: torch.Tensor,
#         fgate_preact: torch.Tensor,
#         lower_triangular_matrix: torch.Tensor = None,
#         stabilize_rowwise: bool = True,
#         eps: float = 1e-6,
# ) -> torch.Tensor:
#     """
#     This is the mLSTM cell in parallel form.
#     This version is stabilized. We control the range of exp() arguments by
#     ensuring that they are always smaller than 0.0 by subtracting the maximum.

#     Args:
#         :param queries: (torch.Tensor) (B, NH, S, DH)
#         :param keys: (torch.Tensor) (B, NH, S, DH)
#         :param values: (torch.Tensor) (B, NH, S, DH)
#         :param igate_preact: (torch.Tensor) (B, NH, S, 1)
#         :param fgate_preact: (torch.Tensor) (B, NH, S, 1)
#         :param lower_triangular_matrix: (torch.Tensor) (S,S). Defaults to None.
#         :param stabilize_rowwise: (bool) Wether to stabilize the combination matrix C rowwise (take maximum per row).
#             Alternative: Subtract the maximum over all rows. Defaults to True.
#         :param eps: (float) small constant to avoid division by 0. Defaults to 1e-6.

#     Returns:
#         torch.Tensor: (B, NH, S, DH), h_tilde_state
#     """

#     B, NH, S, DH = queries.shape
#     _dtype, _device = queries.dtype, queries.device

#     # forget gate matrix
#     log_fgates = torch.nn.functional.logsigmoid(fgate_preact)  # (B, NH, S, 1)
#     if lower_triangular_matrix is None or S < lower_triangular_matrix.size(-1):
#         ltr = torch.tril(torch.ones((S, S), dtype=torch.bool, device=_device))
#     else:
#         ltr = lower_triangular_matrix
#     assert ltr.dtype == torch.bool, f"lower_triangular_matrix must be of dtype bool, got {ltr.dtype}"

#     log_fgates_cumsum = torch.cat(
#         [
#             torch.zeros((B, NH, 1, 1), dtype=_dtype, device=_device),
#             torch.cumsum(log_fgates, dim=-2),
#         ],
#         dim=-2,
#     )  # (B, NH, S+1, 1)
#     # for each batch/head this is a matrix of shape (S+1, S+1) containing the cumsum of the log forget gate values
#     # in the second dimension (colum dimension). Each row has the same is a copy of the first row.
#     # First entry of each row is zero.
#     rep_log_fgates_cumsum = log_fgates_cumsum.repeat(1, 1, 1, S + 1)  # (B, NH, S+1, S+1)
#     # Now in each row cut off / subtract the forgetgate values of the later timesteps
#     # where col j > row i
#     _log_fg_matrix = rep_log_fgates_cumsum - rep_log_fgates_cumsum.transpose(-2, -1)  # (B, NH, S+1, S+1)
#     # Causal masking & selection of the correct submatrix, such that forgetgate at timestep t is not applied
#     # to the input at timestep t
#     log_fg_matrix = torch.where(ltr, _log_fg_matrix[:, :, 1:, 1:], -float("inf"))  # (B, NH, S, S)

#     # gate decay matrix D (combination of forget gate and input gate)
#     log_D_matrix = log_fg_matrix + igate_preact.transpose(-2, -1)  # (B, NH, S, S)
#     # D matrix stabilization
#     if stabilize_rowwise:
#         max_log_D, _ = torch.max(log_D_matrix, dim=-1, keepdim=True)  # (B, NH, S, 1)
#     else:
#         max_log_D = torch.max(log_D_matrix.view(B, NH, -1), dim=-1, keepdim=True)[0].unsqueeze(-1)
#         # (B, NH, 1, 1)
#     log_D_matrix_stabilized = log_D_matrix - max_log_D  # (B, NH, S, S)
#     D_matrix = torch.exp(log_D_matrix_stabilized)  # (B, NH, S, S)

#     keys_scaled = keys / math.sqrt(DH)

#     # combination matrix C
#     qk_matrix = queries @ keys_scaled.transpose(-2, -1)  # (B, NH, S, S)
#     C_matrix = qk_matrix * D_matrix  # (B, NH, S, S)
#     normalizer = torch.maximum(C_matrix.sum(dim=-1, keepdim=True).abs(), torch.exp(-max_log_D))  # (B, NH, S, 1)
#     # (B, NH, S, S)
#     C_matrix_normalized = C_matrix / (normalizer + eps)

#     # retrieved values
#     h_tilde_state = C_matrix_normalized @ values  # (B, NH, S, DH)

#     return h_tilde_state


# class LinearHeadwiseExpand(nn.Module):
#     """
#     This is a structured projection layer that projects the input to a higher dimension.
#     It only allows integer up-projection factors, i.e. the output dimension is a multiple of the input dimension.
#     """

#     def __init__(self, dim, num_heads, bias=False):
#         super().__init__()
#         assert dim % num_heads == 0
#         self.dim = dim
#         self.num_heads = num_heads

#         dim_per_head = dim // num_heads
#         self.weight = nn.Parameter(torch.empty(num_heads, dim_per_head, dim_per_head))#96,3,3
#         #print(self.weight.shape)
#         if bias:
#             self.bias = nn.Parameter(torch.empty(dim))
#         else:
#             self.bias = None
#         self.reset_parameters()

#     def reset_parameters(self):
#         nn.init.normal_(self.weight.data, mean=0.0, std=math.sqrt(2 / 5 / self.weight.shape[-1]))
#         if self.bias is not None:
#             nn.init.zeros_(self.bias.data)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         x = einops.rearrange(x, "... (nh d) -> ... nh d", nh=self.num_heads)#64,49,96,3
    
#         x = einops.einsum(
#             x,
#             self.weight,
#             "... nh d, nh out_d d -> ... nh out_d",
#         )
#         x = einops.rearrange(x, "... nh out_d -> ... (nh out_d)")
#         if self.bias is not None:
#             x = x + self.bias
#             #print(f"输出线性维度扩增的x维度是{x.shape}")
#         return x

#     def extra_repr(self):
#         return (
#             f"dim={self.dim}, "
#             f"num_heads={self.num_heads}, "
#             f"bias={self.bias is not None}, "
#         )


# class CausalConv1d(nn.Module):
#     """
#     Implements causal depthwise convolution of a time series tensor.
#     Input:  Tensor of shape (B,T,F), i.e. (batch, time, feature)
#     Output: Tensor of shape (B,T,F)

#     Args:
#         feature_dim: number of features in the input tensor
#         kernel_size: size of the kernel for the depthwise convolution
#         causal_conv_bias: whether to use bias in the depthwise convolution
#         channel_mixing: whether to use channel mixing (i.e. groups=1) or not (i.e. groups=feature_dim)
#                         If True, it mixes the convolved features across channels.
#                         If False, all the features are convolved independently.
#     """

#     def __init__(self, dim, kernel_size=3, bias=True):
#         super().__init__()
#         self.dim = dim
#         self.kernel_size = kernel_size
#         self.bias = bias
#         # padding of this size assures temporal causality.
#         self.pad = kernel_size - 1
#         self.conv = nn.Conv1d(
#             in_channels=dim,
#             out_channels=dim,
#             kernel_size=kernel_size,
#             padding=self.pad,
#             groups=dim,
#             bias=bias,
#         )
#         self.reset_parameters()

#     def reset_parameters(self):
#         self.conv.reset_parameters()

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         # conv requires dim first
#         #x = einops.rearrange(x, "b l d -> b d l")
#         #print(f"输入一维时序卷积的x维度大小为{x.shape}")
#         x=x.transpose(1,2)
#         # causal conv1d
#         x = self.conv(x)
#         x = x[:, :, :-self.pad]
#         # back to dim last
#         x=x.transpose(1,2)
#         #x = einops.rearrange(x, "b d l -> b l d")
#         #print(f"输出一维时序卷积的x维度大小为{x.shape}")
#         return x


# class LayerNorm(nn.Module):
#     """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False. """

#     def __init__(
#             self,
#             ndim: int = -1,
#             weight: bool = True,
#             bias: bool = False,
#             eps: float = 1e-5,
#             residual_weight: bool = True,
#     ):
#         super().__init__()
#         self.weight = nn.Parameter(torch.zeros(ndim)) if weight else None
#         self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
#         self.eps = eps
#         self.residual_weight = residual_weight
#         self.ndim = ndim
#         self.reset_parameters()

#     @property
#     def weight_proxy(self) -> torch.Tensor:
#         if self.weight is None:
#             return None
#         if self.residual_weight:
#             return 1.0 + self.weight
#         else:
#             return self.weight

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         return F.layer_norm(
#             x,
#             normalized_shape=(self.ndim,),
#             weight=self.weight_proxy,
#             bias=self.bias,
#             eps=self.eps,
#         )

#     def reset_parameters(self):
#         if self.weight_proxy is not None:
#             if self.residual_weight:
#                 nn.init.zeros_(self.weight)
#             else:
#                 nn.init.ones_(self.weight)
#         if self.bias is not None:
#             nn.init.zeros_(self.bias)


# class MultiHeadLayerNorm(LayerNorm):
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         assert x.ndim == 4, "Input must be 4D tensor (B, NH, S, DH)"
#         B, NH, S, DH = x.shape

#         gn_in_1 = x.transpose(1, 2)  # (B, S, NH, DH)
#         gn_in_2 = gn_in_1.reshape(B * S, NH * DH)  # (B * S, NH * DH)
#         out = F.group_norm(
#             gn_in_2,
#             num_groups=NH,
#             weight=self.weight_proxy,
#             bias=self.bias,
#             eps=self.eps,
#         )  # .to(x.dtype)
#         # (B * S), (NH * DH) -> (B, S, NH, DH) -> (B, NH, S, DH)
#         out = out.view(B, S, NH, DH).transpose(1, 2)
#         return out


# class MatrixLSTMCell(nn.Module):
#     def __init__(self, dim, num_heads):
#         super().__init__()
#         self.dim = dim
#         self.num_heads = num_heads

#         self.igate = nn.Linear(3 * dim, num_heads)
#         self.fgate = nn.Linear(3 * dim, num_heads)
#         self.outnorm = MultiHeadLayerNorm(ndim=dim, weight=True, bias=False)
#         self.causal_mask_cache = {}
#         self.reset_parameters()

#     def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
#         B, S, _ = q.shape  # (B, S, H)此处qkv的size均为64,49,288
#         if_gate_input = torch.cat([q, k, v], dim=-1)#64,49,864
#         q = q.view(B, S, self.num_heads, -1)  # (B, S, NH, DH)
#         k = k.view(B, S, self.num_heads, -1)  # (B, S, NH, DH)
#         v = v.view(B, S, self.num_heads, -1)  # (B, S, NH, DH)

#         q = q.transpose(1, 2)  # (B, NH, S, DH)         
#         k = k.transpose(1, 2)  # (B, NH, S, DH)
#         v = v.transpose(1, 2)  # (B, NH, S, DH)

#         # compute input and forget gate pre-activations
#         igate_preact = self.igate(if_gate_input)  # (B, S, NH)
#         igate_preact = igate_preact.transpose(-1, -2).unsqueeze(-1)  # (B, NH, S, 1)
#         fgate_preact = self.fgate(if_gate_input)  # (B, S, NH)
#         fgate_preact = fgate_preact.transpose(-1, -2).unsqueeze(-1)  # (B, NH, S, 1)#

#         # cache causal mask to avoid memory allocation in every iteration
#         if S in self.causal_mask_cache:
#             causal_mask = self.causal_mask_cache[(S, str(q.device))]
#         else:
#             causal_mask = torch.tril(torch.ones(S, S, dtype=torch.bool, device=q.device))
#             self.causal_mask_cache[(S, str(q.device))] = causal_mask

#         h_state = parallel_stabilized_simple(
#             queries=q,
#             keys=k,
#             values=v,
#             igate_preact=igate_preact,
#             fgate_preact=fgate_preact,
#             lower_triangular_matrix=causal_mask,
#         )  # (B, NH, S, DH)

#         h_state_norm = self.outnorm(h_state)  # (B, NH, S, DH)
#         h_state_norm = h_state_norm.transpose(1, 2).reshape(B, S, -1)  # (B, NH, S, DH) -> (B, S, NH, DH) -> (B, S, H)

#         return h_state_norm

#     def reset_parameters(self):
#         self.outnorm.reset_parameters()
#         # forget gate initialization
#         torch.nn.init.zeros_(self.fgate.weight)
#         bias_linspace_init_(self.fgate.bias, start=3.0, end=6.0)
#         # input gate initialization
#         torch.nn.init.zeros_(self.igate.weight)
#         torch.nn.init.normal_(self.igate.bias, mean=0.0, std=0.1)

# class MambaVisionMixer(nn.Module):
#     def __init__(
#         self,
#         d_model,
#         d_state=16,
#         d_conv=4,
#         expand=2,
#         dt_rank="auto",
#         dt_min=0.001,
#         dt_max=0.1,
#         dt_init="random",
#         dt_scale=1.0,
#         dt_init_floor=1e-4,
#         conv_bias=True,
#         bias=False,
#         use_fast_path=True, 
#         layer_idx=None,
#         device=None,
#         dtype=None,
#     ):
#         factory_kwargs = {"device": device, "dtype": dtype}
#         super().__init__()
#         self.d_model = d_model
#         self.d_state = d_state
#         self.d_conv = d_conv
#         self.expand = expand
#         self.d_inner = int(self.expand * self.d_model)
#         self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
#         self.use_fast_path = use_fast_path
#         self.layer_idx = layer_idx
#         self.in_proj = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)    
#         self.x_proj = nn.Linear(
#             self.d_inner//2, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
#         )
#         self.dt_proj = nn.Linear(self.dt_rank, self.d_inner//2, bias=True, **factory_kwargs)
#         dt_init_std = self.dt_rank**-0.5 * dt_scale
#         if dt_init == "constant":
#             nn.init.constant_(self.dt_proj.weight, dt_init_std)
#         elif dt_init == "random":
#             nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
#         else:
#             raise NotImplementedError
#         dt = torch.exp(
#             torch.rand(self.d_inner//2, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
#             + math.log(dt_min)
#         ).clamp(min=dt_init_floor)
#         inv_dt = dt + torch.log(-torch.expm1(-dt))
#         with torch.no_grad():
#             self.dt_proj.bias.copy_(inv_dt)
#         self.dt_proj.bias._no_reinit = True
#         A = repeat(
#             torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
#             "n -> d n",
#             d=self.d_inner//2,
#         ).contiguous()
#         A_log = torch.log(A)
#         self.A_log = nn.Parameter(A_log)
#         self.A_log._no_weight_decay = True
#         self.D = nn.Parameter(torch.ones(self.d_inner//2, device=device))
#         self.D._no_weight_decay = True
#         self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
#         self.conv1d_x = nn.Conv1d(
#             in_channels=self.d_inner//2,
#             out_channels=self.d_inner//2,
#             bias=conv_bias//2,
#             kernel_size=d_conv,
#             groups=self.d_inner//2,
#             **factory_kwargs,
#         )
#         self.conv1d_z = nn.Conv1d(
#             in_channels=self.d_inner//2,
#             out_channels=self.d_inner//2,
#             bias=conv_bias//2,
#             kernel_size=d_conv,
#             groups=self.d_inner//2,
#             **factory_kwargs,
#         )

#     def forward(self, hidden_states):
#         """
#         hidden_states: (B, L, D)
#         Returns: same shape as hidden_states
#         """
#         _, seqlen, _ = hidden_states.shape#64，49，144*2
#         xz = self.in_proj(hidden_states)#64，49，144*4
#         xz = rearrange(xz, "b l d -> b d l")
#         x, z = xz.chunk(2, dim=1)
#         A = -torch.exp(self.A_log.float())#288，16
#         x = F.silu(F.conv1d(input=x, weight=self.conv1d_x.weight, bias=self.conv1d_x.bias, padding='same', groups=self.d_inner//2))#64，288，49
#         z = F.silu(F.conv1d(input=z, weight=self.conv1d_z.weight, bias=self.conv1d_z.bias, padding='same', groups=self.d_inner//2))
#         x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
#         dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
#         dt = rearrange(self.dt_proj(dt), "(b l) d -> b d l", l=seqlen)#64，288，49
#         B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()#64，16，49
#         C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()#64，16，49
#         y = selective_scan_fn(x, 
#                               dt, 
#                               A, 
#                               B, 
#                               C, 
#                               self.D.float(), 
#                               z=None, 
#                               delta_bias=self.dt_proj.bias.float(), 
#                               delta_softplus=True, 
#                               return_last_state=None)
        
#         y = torch.cat([y, z], dim=1)
#         y = rearrange(y, "b d l -> b l d")
#         out = self.out_proj(y)
#         return out
# class ViLLayer(nn.Module):
#     def __init__(
#             self,
#             dim,
#             direction,
#             expansion=2,
#             qkv_block_size=4,
#             proj_bias=False,
#             conv_bias=True,
#             kernel_size=4,
#     ):
#         super().__init__()
#         assert dim % qkv_block_size == 0
#         self.dim = dim
#         self.direction = direction
#         self.expansion = expansion
#         self.qkv_block_size = qkv_block_size#3
#         self.proj_bias = proj_bias
#         self.conv_bias = conv_bias
#         self.kernel_size = kernel_size

#         inner_dim = expansion * dim
#         num_heads = inner_dim // qkv_block_size#96/14
#         self.proj_up = nn.Linear(
#             in_features=dim,
#             out_features=2 * inner_dim,#144/21*2*2
#             bias=proj_bias,
#         )
#         self.q_proj = LinearHeadwiseExpand(
#             dim=inner_dim,
#             num_heads=num_heads,
#             bias=proj_bias,
#         )
#         self.k_proj = LinearHeadwiseExpand(
#             dim=inner_dim,
#             num_heads=num_heads,
#             bias=proj_bias,
#         )
#         self.v_proj = LinearHeadwiseExpand(
#             dim=inner_dim,
#             num_heads=num_heads,
#             bias=proj_bias,
#         )

#         self.conv1d = CausalConv1d(
#             dim=inner_dim,
#             kernel_size=kernel_size,
#             bias=conv_bias,
#         )
#         self.Mamba = MambaVisionMixer(d_model=inner_dim)
#         self.mlstm_cell = MatrixLSTMCell(
#             dim=inner_dim,
#             num_heads=inner_dim // qkv_block_size,
#         )
#         self.learnable_skip = nn.Parameter(torch.ones(inner_dim))

#         self.proj_down = nn.Linear(
#             in_features=inner_dim,
#             out_features=dim,
#             bias=proj_bias,
#         )
#         self.reset_parameters()

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         B, S, _ = x.shape
#         #print(f"ViLLayer输入x维度是{x.shape}")#64,49,144
#         # alternate direction in successive layers
#         if self.direction == SequenceTraversal.ROWWISE_FROM_TOP_LEFT:
#             pass
#         elif self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
#             x = x.flip(dims=[1])
#         else:
#             raise NotImplementedError

#         # up-projection
#         x_inner = self.proj_up(x)#64,49,144/21*4
#         x_mlstm, z = torch.chunk(x_inner, chunks=2, dim=-1)#64,49,144/21*2

#         # mlstm branch
#         # x_mlstm_conv = self.conv1d(x_mlstm)
#         # x_mlstm_conv_act = F.silu(x_mlstm_conv)

#         x_mlstm_conv_act=self.Mamba(x_mlstm)
#         #print(f"经过一维时序卷积和激活后x_mlstm_conv_act的维度是{x_mlstm_conv_act.shape}")#64,49,288
#         #print(x_mlstm_conv_act.shape)
#         q = self.q_proj(x_mlstm_conv_act)
#         k = self.k_proj(x_mlstm_conv_act)
#         v = self.v_proj(x_mlstm)
#         #print(f"经过线性扩增函数后q的维度是{q.shape}")#64,49,288
#         h_tilde_state = self.mlstm_cell(q=q, k=k, v=v)
#         #print(f"经过mLSTM并行处理函数后h_tilde_state的维度是{h_tilde_state.shape}")#64,49,288
#         h_tilde_state_skip = h_tilde_state + (self.learnable_skip * x_mlstm_conv_act)
#         # output / z branch
#         h_state = h_tilde_state_skip * F.silu(z)
#         #print(f"经过残差链接和非线性相乘激活后h_state的维度是{h_state.shape}")#64,49,288
#         # down-projection
#         x = self.proj_down(h_state)#64,49,144/21
#         #print(f"ViLLayer最终输出x维度是{x.shape}")#64,49,144/21
#         # reverse alternating flip
#         if self.direction == SequenceTraversal.ROWWISE_FROM_TOP_LEFT:
#             pass
#         elif self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
#             x = x.flip(dims=[1])
#         else:
#             raise NotImplementedError

#         return x

#     def reset_parameters(self):
#         # init inproj
#         small_init_(self.proj_up.weight, dim=self.dim)
#         if self.proj_up.bias is not None:
#             nn.init.zeros_(self.proj_up.bias)
#         # init outproj (original mLSTM uses num_blocks=1)
#         wang_init_(self.proj_down.weight, dim=self.dim, num_blocks=1)
#         if self.proj_down.bias is not None:
#             nn.init.zeros_(self.proj_down.bias)

#         nn.init.ones_(self.learnable_skip)

#         def _init_qkv_proj(qkv_proj: LinearHeadwiseExpand):
#             # use the embedding dim instead of the inner embedding dim
#             small_init_(qkv_proj.weight, dim=self.dim)
#             if qkv_proj.bias is not None:
#                 nn.init.zeros_(qkv_proj.bias)

#         _init_qkv_proj(self.q_proj)
#         _init_qkv_proj(self.k_proj)
#         _init_qkv_proj(self.v_proj)

#         self.mlstm_cell.reset_parameters()


# class ViLBlock(nn.Module):
#     def __init__(self, dim, direction, drop_path=0.0, norm_bias=False):
#         super().__init__()
#         self.dim = dim
#         self.direction = direction
#         self.drop_path = drop_path
#         self.norm_bias = norm_bias

#         self.drop_path = DropPath(drop_prob=drop_path)
#         self.norm = LayerNorm(ndim=dim, weight=True, bias=norm_bias)
#         self.layer = ViLLayer(dim=dim, direction=direction)

#         self.reset_parameters()

#     def _forward_path(self, x):
#         x = self.norm(x)
#         x = self.layer(x)
#         return x

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         x = self.drop_path(x, self._forward_path)
#         #print(f"ViLBlock内最终输出的维度是{x.shape}")
#         return x
    
#     def reset_parameters(self):
#         self.layer.reset_parameters()
#         self.norm.reset_parameters()


# class SegLSTM(nn.Module):
#     def __init__(
#         self,
#         embed_dim1: int,                 # 例如 180
#         input_shape1: tuple,             # (C=180, 32, 32)
#         patch_size: int = 4,             # 32/4=8 -> 8x8=64 tokens
#         depth: int = 24,
#         depth1: list[int] = (4, 8, 8, 4),
#         pooling: str = "bilateral_avg",
#         drop_path_rate: float = 0.0,
#         stride=None,
#         alternation: str = "bidirectional",
#         drop_path_decay: bool = False,
#     ):
#         super().__init__()
#         assert sum(depth1) == depth, f"sum(depth1)={sum(depth1)} 必须等于 depth={depth}"
#         self.embed_dim1 = embed_dim1
#         self.input_shape1 = input_shape1
#         self.patch_size = patch_size

#         # patch + pos
#         self.patch_embed1 = VitPatchEmbed(
#             dim=embed_dim1,
#             stride=stride,
#             num_channels=input_shape1[0],
#             resolution=input_shape1[1:],
#             patch_size=patch_size,
#         )
#         self.pos_embed1 = VitPosEmbed2d(seqlens=self.patch_embed1.seqlens, dim=embed_dim1)

#         # drop-path 配置
#         if drop_path_decay and drop_path_rate > 0.0:
#             dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
#         else:
#             dpr = [drop_path_rate] * depth

#         # 方向交替
#         directions = []
#         if alternation == "bidirectional":
#             for i in range(depth):
#                 directions.append(SequenceTraversal.ROWWISE_FROM_TOP_LEFT if i % 2 == 0
#                                   else SequenceTraversal.ROWWISE_FROM_BOT_RIGHT)
#         else:
#             raise NotImplementedError(f"invalid alternation '{alternation}'")

#         # 分 stage 构建 block（带偏移量）
#         off = 0
#         self.blocks11 = nn.ModuleList([
#             ViLBlock(dim=embed_dim1, drop_path=dpr[off+i], direction=directions[off+i])
#             for i in range(depth1[0])
#         ])
#         off += depth1[0]
#         self.blocks12 = nn.ModuleList([
#             ViLBlock(dim=embed_dim1, drop_path=dpr[off+i], direction=directions[off+i])
#             for i in range(depth1[1])
#         ])
#         off += depth1[1]
#         self.blocks13 = nn.ModuleList([
#             ViLBlock(dim=embed_dim1, drop_path=dpr[off+i], direction=directions[off+i])
#             for i in range(depth1[2])
#         ])
#         off += depth1[2]
#         self.blocks14 = nn.ModuleList([
#             ViLBlock(dim=embed_dim1, drop_path=dpr[off+i], direction=directions[off+i])
#             for i in range(depth1[3])
#         ])

#     def forward(self, x1: torch.Tensor):
#         # 断言而不是 reshape
#         B, C, H, W = x1.shape
#         assert (C, H, W) == (self.embed_dim1, 32, 32), f"expect (B,{self.embed_dim1},32,32) got {x1.shape}"

#         # patch + pos
#         x1 = self.patch_embed1(x1)              # 期望 BHWC（取决于实现）
#         x1 = self.pos_embed1(x1)

#         # 若为 BCHW，需要先转为 BHWC；若已是 BHWC 可删掉下面两行
#         if x1.dim() == 4 and x1.shape[1] == self.embed_dim1:
#             x1 = x1.permute(0, 2, 3, 1)

#         b, h, w, d = x1.shape
#         x1 = x1.view(b, h * w, d)               # (B, N=64, D=embed_dim1)

#         # 四个 stage 串行
#         for blk in self.blocks11: x1 = blk(x1)
#         for blk in self.blocks12: x1 = blk(x1)
#         for blk in self.blocks13: x1 = blk(x1)
#         for blk in self.blocks14: x1 = blk(x1)

#         return x1                                # (B, N=64, D)


# class Conv2dFilterBank1(nn.Module):
#     def __init__(self, in_channels: int = 288, filter_num: int = 4, kernel_size: int = 3,
#                  intermediate_channels: Union[int, List[int], None] = None):
#         super().__init__()
#         assert kernel_size % 2 == 1, "kernel_size should be odd number!"
#         padding = kernel_size // 2

#         conv_filter_bank, layer_in_channels = [], in_channels
#         for layer_out_channels in intermediate_channels:
#             conv_filter_bank.extend(
#                 [nn.Conv2d(
#                     in_channels=layer_in_channels, out_channels=layer_out_channels,
#                     kernel_size=kernel_size, padding=padding
#                 ), nn.GELU()]
#             )
#             layer_in_channels = layer_out_channels
#         conv_filter_bank.append(
#             nn.Conv2d(in_channels=layer_in_channels, out_channels=filter_num, kernel_size=kernel_size, padding=padding)
#         )
#         self.conv_filter_bank = nn.Sequential(*conv_filter_bank)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         # get the height and width for reshaping
#         side_len = int(math.sqrt(x.shape[-2]))
#         # (B, N_patch, C) -> (B, C, N_patch) -> (B, C, H, W)
#         x = x.permute(0, 2, 1).reshape(x.shape[0], -1, side_len, side_len)
#         # (B, C, H, W) -> (B, N_filter, H, W)
#         x = self.conv_filter_bank(x)
#         # (B, N_filter, H, W) -> (B, N_filter, N_patch) -> (B, N_patch, N_filter)
#         x = x.flatten(2).permute(0, 2, 1)
#         return x


# class SelectiveFusionGateSingle(nn.Module):
#     """
#     # 单模态选择性融合：
#     # - 分支 A原始 x1  (B, C, 32, 32)
#     # - 分支 BSegLSTM(x1) 的输出 (B, C, 32, 32)
#     # - 门控用一个2D卷积网络从 [A||B] 产生 (B, 2, H, W) 权重softmax 后逐像素融合。
#     # """
#     def __init__(self, in_channels: int, size1=(64, 32, 32),
#                  inter_channels=(128,)):
#         super().__init__()
#         assert size1[0] == in_channels and size1[1] == 32 and size1[2] == 32, \
#             f"size1 应为 (C= {in_channels}, 32, 32)，但得到 {size1}"

#         # 直接复用你文件中的 SegLSTM：embed_dim 与输入通道对齐
#         self.seglstm = SegLSTM(embed_dim1=in_channels, input_shape1=size1)

#         # 门控子网：输入通道 = A||B = 2*C，输出 2 个通道（两个分支的权重图）
#         layers = []
#         last = 2 * in_channels
#         for ch in inter_channels:
#             layers += [
#                 nn.Conv2d(last, ch, kernel_size=3, padding=1, bias=False),
#                 nn.BatchNorm2d(ch),
#                 nn.ReLU(inplace=True)
#             ]
#             last = ch
#         layers += [nn.Conv2d(last, 2, kernel_size=1, bias=True)]
#         self.gate = nn.Sequential(*layers)

#     @torch.no_grad()
#     def _seq2map(self, x_seq: torch.Tensor, target_hw=(32, 32)) -> torch.Tensor:
#         """
#         将 SegLSTM 的 (B, N, C) 结果还原为 (B, C, H, W)，再上采样到 target_hw
#         """
#         B, N, C = x_seq.shape     # e.g. (B, 64, 180)
#         side = int(math.sqrt(N))  # 64 -> 8
#         assert side * side == N, f"N={N} 不能整平方，无法重排为方阵"
#         x_map = x_seq.permute(0, 2, 1).reshape(B, C, side, side)  # (B,C,8,8)
#         if (side, side) != target_hw:
#             x_map = F.interpolate(x_map, size=target_hw, mode='bilinear', align_corners=False)
#         return x_map

#     def forward(self, x1: torch.Tensor):
#         """
#         x1: (B, C=180, 32, 32) 单模态特征
#         return:
#           fused: (B, C, 32, 32)
#           weights: (B, 2, 32, 32)  两个分支的权重图（已 softmax）
#           x1_refined: (B, C, 32, 32)  供上游/可视化用
#         """
#         assert x1.dim() == 4, f"x1 应为 (B,C,H,W)，但得到 {x1.shape}"
#         B, C, H, W = x1.shape
#         assert C == self.seglstm.embed_dim1 and (H, W) == (32, 32), \
#             f"x1 形状应为 (B,{self.seglstm.embed_dim1},32,32)，但得到 {x1.shape}"

#         # 分支 B：SegLSTM 后的特征 (B,N,C) -> (B,C,8,8) -> 上采样回 (B,C,32,32)
#         x1_seq = self.seglstm(x1)                  # (B, N, C)
#         x1_refined = self._seq2map(x1_seq, (H, W)) # (B, C, 32, 32)

#         # 门控权重 (B,2,H,W) -> softmax
#         gates = self.gate(torch.cat([x1, x1_refined], dim=1))  # (B,2,32,32)
#         weights = torch.softmax(gates, dim=1)

#         # 逐像素融合
#         a = weights[:, 0:1, :, :]
#         b = weights[:, 1:2, :, :]
#         fused = a * x1 + b * x1_refined

#         return fused, weights, x1_refined


# # ========== 单模态版本的 MFT_Fusion ==========
# class MFT_Fusion(nn.Module):
#     """
#     简化后的单模态融合+分类头：
#     - 先用 SelectiveFusionGateSingle 融合原始与 SegLSTM 特征
#     - 再用 1x1 降维 + 分类头
#     """
#     def __init__(self, in_dim, out_dim, input_shape1=(64, 32, 32), embed_dim=32, patch_size=1,stride=1):
#         super().__init__()
#         self.sfg = SelectiveFusionGateSingle(
#             in_channels=in_dim,
#             size1=tuple(input_shape1),
#             inter_channels=(max(32, in_dim // 2),)
#         )
#         self.reduce_conv = nn.Sequential(
#             nn.Conv2d(in_dim, embed_dim, kernel_size=1, bias=False),
#             nn.BatchNorm2d(embed_dim),
#             nn.ReLU(inplace=True),
#         )
#         self.classifier = nn.Conv2d(embed_dim, out_dim, kernel_size=1)

#     def forward(self, x1: torch.Tensor):
#         # x1: (B, in_dim, 32, 32)
#         fused, weights, x1_refined = self.sfg(x1)     # (B,C,32,32), (B,2,32,32)
#         z = self.reduce_conv(fused)                   # (B,embed_dim,32,32)
#         out = self.classifier(z)                      # (B,out_dim,32,32)
#         return out

# from typing import List, Union
# import numpy as np
# import torch.nn.functional as F
# import scipy.io as scio
# import torch
# from openpyxl import load_workbook, Workbook
# from sklearn.metrics import confusion_matrix
# from torch import nn, optim, rand
# from torch.optim.lr_scheduler import ExponentialLR, StepLR, LambdaLR
# from torch.utils.data import TensorDataset, DataLoader
# import matplotlib.pyplot as plt
# from models.py_utils import mirror_concatenate,same_seeds,generate_batch,generate_batch1,sampling,generate_cube,random_mini_batches_standardtwoModality
# #from py_utils import mirror_concatenate,same_seeds,generate_batch,generate_batch1,sampling,generate_cube,random_mini_batches_standardtwoModality
# import math
# from enum import Enum
# import einops
# from einops import rearrange, repeat
# from models.vision_lstm_util import interpolate_sincos, to_ntuple, VitPatchEmbed, VitPosEmbed2d, DropPath
# #from vision_lstm_util import interpolate_sincos, to_ntuple, VitPatchEmbed, VitPosEmbed2d, DropPath
# #from mmseg.registry import MODELS
# from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
# torch.cuda.empty_cache()


# class HetConv(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None):
#         super(HetConv, self).__init__()
#         # 确保 in_channels 能被 groups 整除，这里 groups 默认等于 out_channels
#         # 修改为使用最小的能整除 in_channels 的 groups 数
#         groups = min(in_channels, out_channels)
#         # 确保 groups 是 in_channels 和 out_channels 的公约数
#         while in_channels % groups != 0 or out_channels % groups != 0:
#             groups -= 1
            
#         self.gwc = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, groups=groups, padding=kernel_size//2, stride=stride)
#         self.pwc = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
        
#     def forward(self, x):
#         return self.gwc(x) + self.pwc(x)

# class MCrossAttention(nn.Module):
#     def __init__(self, dim, num_heads=6, qkv_bias=False, qk_scale=None, attn_drop=0.1, proj_drop=0.1):
#         super().__init__()
#         self.num_heads = num_heads
#         self.head_dim = dim // self.num_heads
#         #print(f"toudeweidushushi{self.head_dim}")
#         self.scale =  self.head_dim ** -0.5
#         self.wq = nn.Linear(dim, dim, bias=qkv_bias)
#         self.wk = nn.Linear(dim, dim, bias=qkv_bias)
#         self.wv = nn.Linear(dim, dim, bias=qkv_bias)
#         self.attn_drop = nn.Dropout(attn_drop)
#         #self.proj = nn.Linear(dim, dim)
#         self.proj_drop = nn.Dropout(proj_drop)

#     def forward(self, cls_token, patch_tokens):
#         B, N, C = patch_tokens.shape  # patch_tokens: [B, num_patches, dim]
#        # print(B,N,C)
#         q = self.wq(cls_token).view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B, H, 1, D]32,6,1,6
#         k = self.wk(patch_tokens).view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B, H, N, D]32,6,1024,6
#         v = self.wv(patch_tokens).view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B, H, N, D]
        
#         attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, 1, N]32 6 1 1024
#         attn = attn.softmax(dim=-1)
#         attn = self.attn_drop(attn)
        
#         x = (attn @ v).transpose(1, 2)  # [B, 1, N, D] -> [B, 1, H, D] -> [B, 1, C]
        
#         x=einops.rearrange(x, 'b c h w -> b c (h w) ')
       
#         x = self.proj_drop(x)
#         return x

# class Block(nn.Module):
#     def __init__(self, dim):
#         super(Block, self).__init__()
#         self.norm1 = LayerNorm(dim)
#         self.attn = MCrossAttention(dim)
#         self.norm2 = LayerNorm(dim)
#         self.mlp = nn.Sequential(
#             nn.Linear(dim, 512),
#             nn.GELU(),
#            nn.Dropout(0.1),
#            nn.Linear(512, dim),
#             nn.Dropout(0.1)
#         )
    
#     def forward(self, cls_token, patch_tokens):#32,1024,36*2
#         # Cross-Attention
#         h = cls_token
#         cls_token = self.norm1(cls_token)
#         cls_token = self.attn(cls_token, patch_tokens) + h
        
#         # MLP
#         h = cls_token
#         cls_token = self.norm2(cls_token)
#         cls_token = self.mlp(cls_token) + h
#         return cls_token

# class SequenceTraversal(Enum):
#     ROWWISE_FROM_TOP_LEFT = "rowwise_from_top_left"
#     ROWWISE_FROM_BOT_RIGHT = "rowwise_from_bot_right"


# def bias_linspace_init_(param: torch.Tensor, start: float = 3.4, end: float = 6.0) -> torch.Tensor:
#     """Linearly spaced bias init across dimensions."""
#     assert param.dim() == 1, f"param must be 1-dimensional (typically a bias), got {param.dim()}"
#     n_dims = param.shape[0]
#     init_vals = torch.linspace(start, end, n_dims)
#     with torch.no_grad():
#         param.copy_(init_vals)
#     return param


# def small_init_(param: torch.Tensor, dim: int) -> torch.Tensor:
#     """
#     Fills the input Tensor with values according to the method described in Transformers without Tears: Improving
#     the Normalization of Self-Attention - Nguyen, T. & Salazar, J. (2019), using a normal distribution.
#     Adopted from https://github.com/EleutherAI/gpt-neox/blob/main/megatron/model/init_functions.py.
#     """
#     std = math.sqrt(2 / (5 * dim))
#     torch.nn.init.normal_(param, mean=0.0, std=std)
#     return param


# def wang_init_(param: torch.Tensor, dim: int, num_blocks: int):
#     """ Adopted from https://github.com/EleutherAI/gpt-neox/blob/main/megatron/model/init_functions.py. """
#     std = 2 / num_blocks / math.sqrt(dim)
#     torch.nn.init.normal_(param, mean=0.0, std=std)
#     return param


# class Permute(nn.Module):
#     def __init__(self, *args):
#         super().__init__()
#         self.args = args

#     def forward(self, x: torch.Tensor):
#         return x.permute(*self.args)

# def parallel_stabilized_simple(
#         queries: torch.Tensor,
#         keys: torch.Tensor,
#         values: torch.Tensor,
#         igate_preact: torch.Tensor,
#         fgate_preact: torch.Tensor,
#         lower_triangular_matrix: torch.Tensor = None,
#         stabilize_rowwise: bool = True,
#         eps: float = 1e-6,
# ) -> torch.Tensor:
#     """
#     This is the mLSTM cell in parallel form.
#     This version is stabilized. We control the range of exp() arguments by
#     ensuring that they are always smaller than 0.0 by subtracting the maximum.

#     Args:
#         :param queries: (torch.Tensor) (B, NH, S, DH)
#         :param keys: (torch.Tensor) (B, NH, S, DH)
#         :param values: (torch.Tensor) (B, NH, S, DH)
#         :param igate_preact: (torch.Tensor) (B, NH, S, 1)
#         :param fgate_preact: (torch.Tensor) (B, NH, S, 1)
#         :param lower_triangular_matrix: (torch.Tensor) (S,S). Defaults to None.
#         :param stabilize_rowwise: (bool) Wether to stabilize the combination matrix C rowwise (take maximum per row).
#             Alternative: Subtract the maximum over all rows. Defaults to True.
#         :param eps: (float) small constant to avoid division by 0. Defaults to 1e-6.

#     Returns:
#         torch.Tensor: (B, NH, S, DH), h_tilde_state
#     """

#     B, NH, S, DH = queries.shape
#     _dtype, _device = queries.dtype, queries.device

#     # forget gate matrix
#     log_fgates = torch.nn.functional.logsigmoid(fgate_preact)  # (B, NH, S, 1)
#     if lower_triangular_matrix is None or S < lower_triangular_matrix.size(-1):
#         ltr = torch.tril(torch.ones((S, S), dtype=torch.bool, device=_device))
#     else:
#         ltr = lower_triangular_matrix
#     assert ltr.dtype == torch.bool, f"lower_triangular_matrix must be of dtype bool, got {ltr.dtype}"

#     log_fgates_cumsum = torch.cat(
#         [
#             torch.zeros((B, NH, 1, 1), dtype=_dtype, device=_device),
#             torch.cumsum(log_fgates, dim=-2),
#         ],
#         dim=-2,
#     )  # (B, NH, S+1, 1)
#     # for each batch/head this is a matrix of shape (S+1, S+1) containing the cumsum of the log forget gate values
#     # in the second dimension (colum dimension). Each row has the same is a copy of the first row.
#     # First entry of each row is zero.
#     rep_log_fgates_cumsum = log_fgates_cumsum.repeat(1, 1, 1, S + 1)  # (B, NH, S+1, S+1)
#     # Now in each row cut off / subtract the forgetgate values of the later timesteps
#     # where col j > row i
#     _log_fg_matrix = rep_log_fgates_cumsum - rep_log_fgates_cumsum.transpose(-2, -1)  # (B, NH, S+1, S+1)
#     # Causal masking & selection of the correct submatrix, such that forgetgate at timestep t is not applied
#     # to the input at timestep t
#     log_fg_matrix = torch.where(ltr, _log_fg_matrix[:, :, 1:, 1:], -float("inf"))  # (B, NH, S, S)

#     # gate decay matrix D (combination of forget gate and input gate)
#     log_D_matrix = log_fg_matrix + igate_preact.transpose(-2, -1)  # (B, NH, S, S)
#     # D matrix stabilization
#     if stabilize_rowwise:
#         max_log_D, _ = torch.max(log_D_matrix, dim=-1, keepdim=True)  # (B, NH, S, 1)
#     else:
#         max_log_D = torch.max(log_D_matrix.view(B, NH, -1), dim=-1, keepdim=True)[0].unsqueeze(-1)
#         # (B, NH, 1, 1)
#     log_D_matrix_stabilized = log_D_matrix - max_log_D  # (B, NH, S, S)
#     D_matrix = torch.exp(log_D_matrix_stabilized)  # (B, NH, S, S)

#     keys_scaled = keys / math.sqrt(DH)

#     # combination matrix C
#     qk_matrix = queries @ keys_scaled.transpose(-2, -1)  # (B, NH, S, S)
#     C_matrix = qk_matrix * D_matrix  # (B, NH, S, S)
#     normalizer = torch.maximum(C_matrix.sum(dim=-1, keepdim=True).abs(), torch.exp(-max_log_D))  # (B, NH, S, 1)
#     # (B, NH, S, S)
#     C_matrix_normalized = C_matrix / (normalizer + eps)

#     # retrieved values
#     h_tilde_state = C_matrix_normalized @ values  # (B, NH, S, DH)

#     return h_tilde_state


# class LinearHeadwiseExpand(nn.Module):
#     """
#     This is a structured projection layer that projects the input to a higher dimension.
#     It only allows integer up-projection factors, i.e. the output dimension is a multiple of the input dimension.
#     """

#     def __init__(self, dim, num_heads, bias=False):
#         super().__init__()
#         assert dim % num_heads == 0
#         self.dim = dim
#         self.num_heads = num_heads

#         dim_per_head = dim // num_heads
#         self.weight = nn.Parameter(torch.empty(num_heads, dim_per_head, dim_per_head))#96,3,3
#         #print(self.weight.shape)
#         if bias:
#             self.bias = nn.Parameter(torch.empty(dim))
#         else:
#             self.bias = None
#         self.reset_parameters()

#     def reset_parameters(self):
#         nn.init.normal_(self.weight.data, mean=0.0, std=math.sqrt(2 / 5 / self.weight.shape[-1]))
#         if self.bias is not None:
#             nn.init.zeros_(self.bias.data)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         x = einops.rearrange(x, "... (nh d) -> ... nh d", nh=self.num_heads)#64,49,96,3
     
#         # B,N,C=x.shape
#         # demention=C//self.num_heads
#         # x=x.reshape(B,N,self.num_heads,demention)
#         #print(f"    ά      ģ   ڵ xά    {x.shape}")
#         # x = einops.einsum(
#         #     x,
#         #     self.weight,#96,3,3
#         #     "... nh d, nh out_d d -> ... nh out_d",
#         # )
#         #x = torch.einsum('...nhd,nhdo->...nho', x, self.weight.permute(0, 2, 1))
#         #x = torch.einsum('... nh d,nh o d->... nh o', x, self.weight)

#         # x = custom_einsum(x, self.weight)
#         # B,N,nh,out=x.shape
#         # ch=nh*out
#         # x = x.reshape(B,N,ch)
#         x = einops.einsum(
#             x,
#             self.weight,
#             "... nh d, nh out_d d -> ... nh out_d",
#         )
#         x = einops.rearrange(x, "... nh out_d -> ... (nh out_d)")
#         if self.bias is not None:
#             x = x + self.bias
         
#         return x

#     def extra_repr(self):
#         return (
#             f"dim={self.dim}, "
#             f"num_heads={self.num_heads}, "
#             f"bias={self.bias is not None}, "
#         )


# class CausalConv1d(nn.Module):
#     """
#     Implements causal depthwise convolution of a time series tensor.
#     Input:  Tensor of shape (B,T,F), i.e. (batch, time, feature)
#     Output: Tensor of shape (B,T,F)

#     Args:
#         feature_dim: number of features in the input tensor
#         kernel_size: size of the kernel for the depthwise convolution
#         causal_conv_bias: whether to use bias in the depthwise convolution
#         channel_mixing: whether to use channel mixing (i.e. groups=1) or not (i.e. groups=feature_dim)
#                         If True, it mixes the convolved features across channels.
#                         If False, all the features are convolved independently.
#     """

#     def __init__(self, dim, kernel_size=3, bias=True):
#         super().__init__()
#         self.dim = dim
#         self.kernel_size = kernel_size
#         self.bias = bias
#         # padding of this size assures temporal causality.
#         self.pad = kernel_size - 1
#         self.conv = nn.Conv1d(
#             in_channels=dim,
#             out_channels=dim,
#             kernel_size=kernel_size,
#             padding=self.pad,
#             groups=dim,
#             bias=bias,
#         )
#         self.reset_parameters()

#     def reset_parameters(self):
#         self.conv.reset_parameters()

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         # conv requires dim first
#         #x = einops.rearrange(x, "b l d -> b d l")
#         #print(f"    һάʱ       xά ȴ СΪ{x.shape}")
#         x=x.transpose(1,2)
#         # causal conv1d
#         x = self.conv(x)
#         x = x[:, :, :-self.pad]
#         # back to dim last
#         x=x.transpose(1,2)
#         #x = einops.rearrange(x, "b d l -> b l d")
#         #print(f"   һάʱ       xά ȴ СΪ{x.shape}")
#         return x


# class LayerNorm(nn.Module):
#     """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False. """

#     def __init__(
#             self,
#             ndim: int = -1,
#             weight: bool = True,
#             bias: bool = False,
#             eps: float = 1e-5,
#             residual_weight: bool = True,
#     ):
#         super().__init__()
#         self.weight = nn.Parameter(torch.zeros(ndim)) if weight else None
#         self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
#         self.eps = eps
#         self.residual_weight = residual_weight
#         self.ndim = ndim
#         self.reset_parameters()

#     @property
#     def weight_proxy(self) -> torch.Tensor:
#         if self.weight is None:
#             return None
#         if self.residual_weight:
#             return 1.0 + self.weight
#         else:
#             return self.weight

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         return F.layer_norm(
#             x,
#             normalized_shape=(self.ndim,),
#             weight=self.weight_proxy,
#             bias=self.bias,
#             eps=self.eps,
#         )

#     def reset_parameters(self):
#         if self.weight_proxy is not None:
#             if self.residual_weight:
#                 nn.init.zeros_(self.weight)
#             else:
#                 nn.init.ones_(self.weight)
#         if self.bias is not None:
#             nn.init.zeros_(self.bias)


# class MultiHeadLayerNorm(LayerNorm):
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         assert x.ndim == 4, "Input must be 4D tensor (B, NH, S, DH)"
#         B, NH, S, DH = x.shape

#         gn_in_1 = x.transpose(1, 2)  # (B, S, NH, DH)
#         gn_in_2 = gn_in_1.reshape(B * S, NH * DH)  # (B * S, NH * DH)
#         out = F.group_norm(
#             gn_in_2,
#             num_groups=NH,
#             weight=self.weight_proxy,
#             bias=self.bias,
#             eps=self.eps,
#         )  # .to(x.dtype)
#         # (B * S), (NH * DH) -> (B, S, NH, DH) -> (B, NH, S, DH)
#         out = out.view(B, S, NH, DH).transpose(1, 2)
#         return out


# class MatrixLSTMCell(nn.Module):
#     def __init__(self, dim, num_heads):
#         super().__init__()
#         self.dim = dim
#         self.num_heads = num_heads

#         self.igate = nn.Linear(3 * dim, num_heads)
#         self.fgate = nn.Linear(3 * dim, num_heads)
#         self.outnorm = MultiHeadLayerNorm(ndim=dim, weight=True, bias=False)
#         self.causal_mask_cache = {}
#         self.reset_parameters()

#     def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
#         B, S, _ = q.shape  # (B, S, H) ˴ qkv  size  Ϊ64,49,288
#         if_gate_input = torch.cat([q, k, v], dim=-1)#64,49,864
#         q = q.view(B, S, self.num_heads, -1)  # (B, S, NH, DH)
#         k = k.view(B, S, self.num_heads, -1)  # (B, S, NH, DH)
#         v = v.view(B, S, self.num_heads, -1)  # (B, S, NH, DH)

#         q = q.transpose(1, 2)  # (B, NH, S, DH)         
#         k = k.transpose(1, 2)  # (B, NH, S, DH)
#         v = v.transpose(1, 2)  # (B, NH, S, DH)

#         # compute input and forget gate pre-activations
#         igate_preact = self.igate(if_gate_input)  # (B, S, NH)
#         igate_preact = igate_preact.transpose(-1, -2).unsqueeze(-1)  # (B, NH, S, 1)
#         fgate_preact = self.fgate(if_gate_input)  # (B, S, NH)
#         fgate_preact = fgate_preact.transpose(-1, -2).unsqueeze(-1)  # (B, NH, S, 1)#

#         # cache causal mask to avoid memory allocation in every iteration
#         if S in self.causal_mask_cache:
#             causal_mask = self.causal_mask_cache[(S, str(q.device))]
#         else:
#             causal_mask = torch.tril(torch.ones(S, S, dtype=torch.bool, device=q.device))
#             self.causal_mask_cache[(S, str(q.device))] = causal_mask

#         h_state = parallel_stabilized_simple(
#             queries=q,
#             keys=k,
#             values=v,
#             igate_preact=igate_preact,
#             fgate_preact=fgate_preact,
#             lower_triangular_matrix=causal_mask,
#         )  # (B, NH, S, DH)

#         h_state_norm = self.outnorm(h_state)  # (B, NH, S, DH)
#         h_state_norm = h_state_norm.transpose(1, 2).reshape(B, S, -1)  # (B, NH, S, DH) -> (B, S, NH, DH) -> (B, S, H)

#         return h_state_norm

#     def reset_parameters(self):
#         self.outnorm.reset_parameters()
#         # forget gate initialization
#         torch.nn.init.zeros_(self.fgate.weight)
#         bias_linspace_init_(self.fgate.bias, start=3.0, end=6.0)
#         # input gate initialization
#         torch.nn.init.zeros_(self.igate.weight)
#         torch.nn.init.normal_(self.igate.bias, mean=0.0, std=0.1)

# class MambaVisionMixer(nn.Module):
#     def __init__(
#         self,
#         d_model,
#         #D,
#         d_state=16,
#         d_conv=4,
#         expand=2,
#         dt_rank="auto",
#         dt_min=0.001,
#         dt_max=0.1,
#         dt_init="random",
#         dt_scale=1.0,
#         dt_init_floor=1e-4,
#         conv_bias=True,
#         bias=False,
#         use_fast_path=True, 
#         layer_idx=None,
#         device=None,
#         dtype=None,
#     ):
#         factory_kwargs = {"device": device, "dtype": dtype}
#         super().__init__()
#         self.d_model = d_model
#         self.d_state = d_state
#         self.d_conv = d_conv
#         self.expand = expand
#         self.d_inner = int(self.expand * self.d_model)
#         self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
#         self.use_fast_path = use_fast_path
#         self.layer_idx = layer_idx
#         self.in_proj = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)    
#         self.x_proj = nn.Linear(
#             self.d_inner//2, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
#         )
#         self.dt_proj = nn.Linear(self.dt_rank, self.d_inner//2, bias=True, **factory_kwargs)
#         dt_init_std = self.dt_rank**-0.5 * dt_scale
#         if dt_init == "constant":
#             nn.init.constant_(self.dt_proj.weight, dt_init_std)
#         elif dt_init == "random":
#             nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
#         else:
#             raise NotImplementedError
#         dt = torch.exp(
#             torch.rand(self.d_inner//2, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
#             + math.log(dt_min)
#         ).clamp(min=dt_init_floor)
#         inv_dt = dt + torch.log(-torch.expm1(-dt))
#         with torch.no_grad():
#             self.dt_proj.bias.copy_(inv_dt)
#         self.dt_proj.bias._no_reinit = True
#         A = repeat(
#             torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
#             "n -> d n",
#             d=self.d_inner//2,
#         ).contiguous()
#         A_log = torch.log(A)
#         self.A_log = nn.Parameter(A_log)
#         self.A_log._no_weight_decay = True
#         # self.D = D#nn.Parameter(torch.ones(self.d_inner//2, device=device))
#         # self.D._no_weight_decay = True
#         self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
#         self.conv1d_x = nn.Conv1d(
#             in_channels=self.d_inner//2,
#             out_channels=self.d_inner//2,
#             bias=conv_bias//2,
#             kernel_size=d_conv,
#             groups=self.d_inner//2,
#             **factory_kwargs,
#         )
#         self.conv1d_z = nn.Conv1d(
#             in_channels=self.d_inner//2,
#             out_channels=self.d_inner//2,
#             bias=conv_bias//2,
#             kernel_size=d_conv,
#             groups=self.d_inner//2,
#             **factory_kwargs,
#         )

#     def forward(self, hidden_states,D):
#         """
#         hidden_states: (B, L, D)
#         Returns: same shape as hidden_states
#         """
#         _, seqlen, _ = hidden_states.shape#64  49  144*2
#         xz = self.in_proj(hidden_states)#64  49  144*4
#         xz = rearrange(xz, "b l d -> b d l")
#         x, z = xz.chunk(2, dim=1)
#         A = -torch.exp(self.A_log.float())#288  16
#         x = F.silu(F.conv1d(input=x, weight=self.conv1d_x.weight, bias=self.conv1d_x.bias, padding='same', groups=self.d_inner//2))#64  288  49
#         z = F.silu(F.conv1d(input=z, weight=self.conv1d_z.weight, bias=self.conv1d_z.bias, padding='same', groups=self.d_inner//2))
#         x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
#         dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
#         dt = rearrange(self.dt_proj(dt), "(b l) d -> b d l", l=seqlen)#64  288  49
#         B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()#64  16  49
#         C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()#64  16  49
#         y = selective_scan_fn(x, 
#                               dt, 
#                               A, 
#                               B, 
#                               C, 
#                               D.float(), 
#                               z, 
#                               delta_bias=self.dt_proj.bias.float(), 
#                               delta_softplus=True, 
#                               return_last_state=None)
        
#         y = torch.cat([y, z], dim=1)
#         y = rearrange(y, "b d l -> b l d")
#         out = self.out_proj(y)
#         return out
# class ViLLayer(nn.Module):
#     def __init__(
#             self,
#             dim1,
#             dim2,
#             direction,
#             expansion=2,
#             qkv_block_size=1,
#             proj_bias=False,
#             conv_bias=True,
#             kernel_size=4,
#     ):
#         super().__init__()
#         assert dim1 % qkv_block_size == 0
#         assert dim2 % qkv_block_size == 0
#         self.dim1 = dim1
#         self.dim2 = dim2
#         self.direction = direction
#         self.expansion = expansion
#         self.qkv_block_size = qkv_block_size#3
#         self.proj_bias = proj_bias
#         self.conv_bias = conv_bias
#         self.kernel_size = kernel_size

#         inner_dim1 = expansion * dim1
#         inner_dim2 = expansion * dim2
#         self.conv1 = nn.Linear(inner_dim1,inner_dim2)
#         self.conv2 = nn.Linear(inner_dim2,inner_dim1)
#         num_heads1 = inner_dim1 // qkv_block_size#96/14
#         num_heads2 = inner_dim2 // qkv_block_size#96/14
#         self.GAP=nn.AdaptiveAvgPool1d(1)
#         self.proj_up1 = nn.Linear(
#             in_features=dim1,
#             out_features=2 * inner_dim1,#144/21*2*2
#             bias=proj_bias,
#         )
#         self.proj_up2 = nn.Linear(
#             in_features=dim2,
#             out_features=2 * inner_dim2,#144/21*2*2
#             bias=proj_bias,
#         )
#         self.q_proj1 = LinearHeadwiseExpand(
#             dim=inner_dim1,
#             num_heads=num_heads1,
#             bias=proj_bias,
#         )
#         self.k_proj1 = LinearHeadwiseExpand(
#             dim=inner_dim1,
#             num_heads=num_heads1,
#             bias=proj_bias,
#         )
#         self.v_proj1 = LinearHeadwiseExpand(
#             dim=inner_dim1,
#             num_heads=num_heads1,
#             bias=proj_bias,
#         )
#         self.q_proj2 = LinearHeadwiseExpand(
#             dim=inner_dim2,
#             num_heads=num_heads2,
#             bias=proj_bias,
#         )
#         self.k_proj2 = LinearHeadwiseExpand(
#             dim=inner_dim2,
#             num_heads=num_heads2,
#             bias=proj_bias,
#         )
#         self.v_proj2 = LinearHeadwiseExpand(
#             dim=inner_dim2,
#             num_heads=num_heads2,
#             bias=proj_bias,
#         )
#         # ; self.conv1d = CausalConv1d(
#         # ;     dim=inner_dim,
#         # ;     kernel_size=kernel_size,
#         # ;     bias=conv_bias,
#         # ; )
#         self.mlstm_cell1 = MatrixLSTMCell(
#             dim=inner_dim1,
#             num_heads=inner_dim1 // qkv_block_size,
#         )
#         self.mlstm_cell2 = MatrixLSTMCell(
#             dim=inner_dim2,
#             num_heads=inner_dim2 // qkv_block_size,
#         )
#         #self.learnable_skip = nn.Parameter(torch.ones(inner_dim))
#         self.Mamba1 = MambaVisionMixer(d_model=inner_dim1)
#         #self.Mamba2 = MambaVisionMixer(d_model=inner_dim2,D=D2)

#         self.proj_down1 = nn.Linear(
#             in_features=inner_dim1,
#             out_features=dim1,
#             bias=proj_bias,
#         )
#     # ;     self.proj_down2 = nn.Linear(
#     # ;         in_features=inner_dim2,
#     # ;         out_features=dim2,
#     # ;         bias=proj_bias,
#     # ; )
#     #     self.reset_parameters()

#     def forward(self, x1: torch.Tensor,x2: torch.Tensor) -> torch.Tensor:
#         if self.direction == SequenceTraversal.ROWWISE_FROM_TOP_LEFT:
#             pass
#         elif self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
#             x1 = x1.flip(dims=[1])
#             x2 = x2.flip(dims=[1])
#         else:
#             raise NotImplementedError
#         # up-projection
#         x_inner1 = self.proj_up1(x1)#64,49,144*4
#         x_mlstm1, z1 = torch.chunk(x_inner1, chunks=2, dim=-1)#64,49,144*2
#         x_inner2 = self.proj_up2(x2)#64,49,21*4
#         x_mlstm2, z2 = torch.chunk(x_inner2, chunks=2, dim=-1)#64,49,21*2
#         q1 = self.q_proj1(x_mlstm1)#64  49  288
#         q1_conv=self.conv1(q1)#64  49  42
#         k1 = self.k_proj1(x_mlstm1)
#         v1 = self.v_proj1(x_mlstm1)
#         q2 = self.q_proj2(x_mlstm2)#64  49  42
#         q2_conv=self.conv2(q2)#64  49  288
#         k2 = self.k_proj2(x_mlstm2)
#         v2 = self.v_proj2(x_mlstm2)#(64,49,42)
#         h_state1 = self.mlstm_cell1(q=q2_conv, k=k1, v=v1)* F.silu(z1)#64,49,288
#         #h_state2 = self.mlstm_cell2(q=q1_conv, k=k2, v=v2)* F.silu(z2)
        
#         D1= torch.mean((self.GAP(h_state1.permute(0, 2, 1))).squeeze(2), dim=0)  #288  1
#         #D2= torch.mean(h_state2.permute(0,2,1).nn.AdaptiveAvgPool1d(1).squeeze(2), dim=0).unsqueeze(1)#42,1
#         x=self.proj_down1(self.Mamba1(x_mlstm1,D1))


        
#         if self.direction == SequenceTraversal.ROWWISE_FROM_TOP_LEFT:
#             pass
#         elif self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
#             x = x.flip(dims=[1])
#         else:
#             raise NotImplementedError
#         return x

#     def reset_parameters(self):
#         # init inproj
#         small_init_(self.proj_up1.weight, dim=self.dim1)
#         if self.proj_up1.bias is not None:
#             nn.init.zeros_(self.proj_up1.bias)
#         # init outproj (original mLSTM uses num_blocks=1)
#         wang_init_(self.proj_down1.weight, dim=self.dim1, num_blocks=1)
#         if self.proj_down1.bias is not None:
#             nn.init.zeros_(self.proj_down1.bias)

#         #nn.init.ones_(self.learnable_skip)

#         def _init_qkv_proj(qkv_proj: LinearHeadwiseExpand):
#             # use the embedding dim instead of the inner embedding dim
#             small_init_(qkv_proj.weight, dim=self.dim1)
#             small_init_(qkv_proj.weight, dim=self.dim2)
#             if qkv_proj.bias is not None:
#                 nn.init.zeros_(qkv_proj.bias)

#         _init_qkv_proj(self.q_proj1)
#         _init_qkv_proj(self.k_proj1)
#         _init_qkv_proj(self.v_proj1)
#         _init_qkv_proj(self.q_proj2)
#         _init_qkv_proj(self.k_proj2)
#         _init_qkv_proj(self.v_proj2)

#         self.mlstm_cell1.reset_parameters()


# class ViLBlock(nn.Module):
#     def __init__(self, dim1,dim2, direction, drop_path=0.0, norm_bias=False):
#         super().__init__()
#         self.dim1 = dim1
#         self.dim2 = dim2
#         self.direction = direction
#         self.drop_path = drop_path
#         self.norm_bias = norm_bias

#         self.drop_path = DropPath(drop_prob=drop_path)
#         self.norm1 = LayerNorm(ndim=dim1, weight=True, bias=norm_bias)
#         self.norm2 = LayerNorm(ndim=dim2, weight=True, bias=norm_bias)
#         self.layer = ViLLayer(dim1=dim1, dim2=dim2,direction=direction)

#         self.reset_parameters()

#     def _forward_path(self, x1,x2):
#         #print(f"此时x1,x2的维度是{x1.shape,x2.shape}")
#         x1 = self.norm1(x1)
#         x2= self.norm2(x2)
#         x1= self.layer(x1,x2)
#         return x1

#     def forward(self, x1:torch.Tensor,x2:torch.Tensor) -> torch.Tensor:
#         # x1 = self.drop_path(x1,self._forward_path)
#         # return x1
#         x1 = self.drop_path(x1, lambda x: self._forward_path(x, x2))
#         return x1
    
#     def reset_parameters(self):
#         self.layer.reset_parameters()
#         self.norm1.reset_parameters()
#         self.norm2.reset_parameters()



# #@MODELS.register_module()
# class SegLSTM(nn.Module):
#     def __init__(
#             self,
#             embed_dim1,
#             embed_dim2,
#             # dim1=[96,192,384,768],
#             input_shape1,
#             input_shape2,
#             patch_size=4,
#             depth=24,
#             depth1=[4,8,8,4],
#             #output_shape=(1000,),
#             mode=None,
#             pooling="bilateral_avg",
#             drop_path_rate=0.0,
#             stride=None,
#             alternation="bidirectional",
#             drop_path_decay=False,
#             legacy_norm=False,
#     ):
#         super().__init__()
#         self.input_shape1 = input_shape1
#         self.input_shape2 = input_shape2
#         #self.output_shape = output_shape
#         ndim = len(self.input_shape1) - 1
#         self.patch_size = to_ntuple(patch_size, n=ndim)
#         self.embed_dim1 = embed_dim1
#         self.embed_dim2 = embed_dim2
#         # self.dim1 = dim1
#         self.depth = depth
#         self.depth1 = depth1
#         self.stride = stride
#         self.mode = mode
#         self.pooling = pooling
#         self.alternation = alternation
#         self.drop_path_rate = drop_path_rate
#         self.drop_path_decay = drop_path_decay

#         # initialize patch_embed
#         self.patch_embed1 = VitPatchEmbed(
#             dim=embed_dim1,
#             stride=stride,
#             num_channels=self.input_shape1[0],
#             resolution=self.input_shape1[1:],
#             patch_size=self.patch_size,
#         )
#         self.patch_embed2 = VitPatchEmbed(
#             dim=embed_dim2,
#             stride=stride,
#             num_channels=self.input_shape2[0],
#             resolution=self.input_shape2[1:],
#             patch_size=self.patch_size,
#         )
#         # pos embed
#         self.pos_embed1 = VitPosEmbed2d(seqlens=self.patch_embed1.seqlens, dim=embed_dim1)
#         self.pos_embed2 = VitPosEmbed2d(seqlens=self.patch_embed2.seqlens, dim=embed_dim2)
#         # calculate stochastic depth per block
#         if drop_path_decay and drop_path_rate > 0.:
#             dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
#         else:
#             dpr = [drop_path_rate] * depth

#         # directions
#         directions = []
#         if alternation == "bidirectional":
#             for i in range(depth):
#                 if i % 2 == 0:
#                     directions.append(SequenceTraversal.ROWWISE_FROM_TOP_LEFT)
#                 else:
#                     directions.append(SequenceTraversal.ROWWISE_FROM_BOT_RIGHT)
#         else:
#             raise NotImplementedError(f"invalid alternation '{alternation}'")

#         # blocks
#         self.blocks11 = nn.ModuleList(
#             [
#                 ViLBlock(
#                     dim1=embed_dim1,
#                     dim2=embed_dim2,
#                     drop_path=dpr[i],
#                     direction=directions[i],
#                 )
#                 for i in range(depth1[0])
#             ]
#         )

#         self.blocks12 = nn.ModuleList(
#             [
#                 ViLBlock(
#                     dim1=embed_dim1,
#                     dim2=embed_dim2,
#                     drop_path=dpr[i],
#                     direction=directions[i],
#                 )
#                 for i in range(depth1[1])
#             ]
#         )
#         self.blocks13 = nn.ModuleList(
#             [
#                 ViLBlock(
#                     dim1=embed_dim1,
#                     dim2=embed_dim2,
#                     drop_path=dpr[i],
#                     direction=directions[i],
#                 )
#                 for i in range(depth1[2])
#             ]
#         )
#         self.blocks14 = nn.ModuleList(
#             [
#                 ViLBlock(
#                     dim1=embed_dim1,
#                     dim2=embed_dim2,
#                     drop_path=dpr[i],
#                     direction=directions[i],
#                 )
#                 for i in range(depth1[3])
#             ]
#         )

#         self.blocks21 = nn.ModuleList(
#             [
#                 ViLBlock(
#                     dim1=embed_dim2,
#                     dim2=embed_dim1,
#                     drop_path=dpr[i],
#                     direction=directions[i],
#                 )
#                 for i in range(depth1[0])
#             ]
#         )

#         self.blocks22 = nn.ModuleList(
#             [
#                 ViLBlock(
#                     dim1=embed_dim2,
#                     dim2=embed_dim1,
#                     drop_path=dpr[i],
#                     direction=directions[i],
#                 )
#                 for i in range(depth1[1])
#             ]
#         )
#         self.blocks23 = nn.ModuleList(
#             [
#                 ViLBlock(
#                     dim1=embed_dim2,
#                     dim2=embed_dim1,
#                     drop_path=dpr[i],
#                     direction=directions[i],
#                 )
#                 for i in range(depth1[2])
#             ]
#         )
#         self.blocks24 = nn.ModuleList(
#             [
#                 ViLBlock(
#                     dim1=embed_dim2,
#                     dim2=embed_dim1,
#                     drop_path=dpr[i],
#                     direction=directions[i],
#                 )
#                 for i in range(depth1[3])
#             ]
#         )


#     def load_state_dict(self, state_dict, strict=True):
#         # interpolate pos_embed for different resolution (e.g. for fine-tuning on higher-resolution)
#         old_pos_embed = state_dict["pos_embed.embed"]
#         if old_pos_embed.shape != self.pos_embed.embed.shape:
#             state_dict["pos_embed.embed"] = interpolate_sincos(embed=old_pos_embed, seqlens=self.pos_embed.seqlens)
#         return super().load_state_dict(state_dict=state_dict, strict=strict)

#     @torch.jit.ignore
#     def no_weight_decay(self):
#         return {"pos_embed.embed"}

#     def forward(self, x1,x2):
#         x1=x1.reshape(-1,180,32,32)
#         x2=x2.reshape(-1,4,32,32)
#         #outs = []
#         # embed patches
#         # add pos_embed
#         x1 = self.pos_embed1(self.patch_embed1(x1))
#         #print(f"x1 shape after posembed: {x1.shape}")
#         x2 = self.pos_embed2(self.patch_embed2(x2))
#         #print(f"x2 shape after posembed: {x2.shape}")
#         # flatten to 1d
#         b = x1.shape[0]
#         d = x1.shape[-1]
#         x1 = torch.flatten(x1, start_dim=1, end_dim=-2).view(b, -1, d)#x1 = einops.rearrange(x1, "b ... d -> b (...) d")
#         b = x2.shape[0]
#         d = x2.shape[-1]
#         x2 = torch.flatten(x2, start_dim=1, end_dim=-2).view(b, -1, d)
#         #x2 = einops.rearrange(x2, "b ... d -> b (...) d")
#         # apply blocks1
#         # print(f"x1 shape before blocks1: {x1.shape}")
#         # print(f"x2 shape before blocks1: {x2.shape}")

#         for block in self.blocks11:
#             x1 = block(x1,x2)
#             #print(f"x1 shape after blocks11: {x1.shape}")
#         for block in self.blocks12:
#             x1 = block(x1,x2)
#             #print(f"x1 shape after blocks12: {x1.shape}")
#         for block in self.blocks13:
#             x1 = block(x1,x2)
#             #print(f"x1 shape after blocks13: {x1.shape}")
#         for block in self.blocks14:
#             x1 = block(x1,x2)  
#            # print(f"x1 shape after blocks14: {x1.shape}")

#         for block in self.blocks21:
#             x2 = block(x2,x1)
#             #print(f"x2 shape after blocks21: {x2.shape}")
#         for block in self.blocks22:
#             x2 = block(x2,x1)
#             #print(f"x2 shape after blocks22: {x2.shape}")
#         for block in self.blocks23:
#             x2 = block(x2,x1)
#             #print(f"x2 shape after blocks23: {x2.shape}")
#         for block in self.blocks24:
#             x2 = block(x2,x1) 
#             #print(f"x2 shape after blocks24: {x2.shape}")
#         return x1,x2


# class Conv2dFilterBank1(nn.Module):
#     def __init__(self, in_channels: int = 288, filter_num: int = 4, kernel_size: int = 3,
#                  intermediate_channels: Union[int, List[int], None] = None):
#         super().__init__()
#         assert kernel_size % 2 == 1, "kernel_size should be odd number!"
#         padding = kernel_size // 2

#         conv_filter_bank, layer_in_channels = [], in_channels
#         for layer_out_channels in intermediate_channels:
#             conv_filter_bank.extend(
#                 [nn.Conv2d(
#                     in_channels=layer_in_channels, out_channels=layer_out_channels,
#                     kernel_size=kernel_size, padding=padding
#                 ), nn.GELU()]
#             )
#             layer_in_channels = layer_out_channels
#         conv_filter_bank.append(
#             nn.Conv2d(in_channels=layer_in_channels, out_channels=filter_num, kernel_size=kernel_size, padding=padding)
#         )
#         self.conv_filter_bank = nn.Sequential(*conv_filter_bank)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         # get the height and width for reshaping
#         side_len = int(math.sqrt(x.shape[-2]))
#         # (B, N_patch, C) -> (B, C, N_patch) -> (B, C, H, W)
#         x = x.permute(0, 2, 1).reshape(x.shape[0], -1, side_len, side_len)
#         # (B, C, H, W) -> (B, N_filter, H, W)
#         x = self.conv_filter_bank(x)
#         # (B, N_filter, H, W) -> (B, N_filter, N_patch) -> (B, N_patch, N_filter)
#         x = x.flatten(2).permute(0, 2, 1)
#         return x
# class Conv2dFilterBank2(nn.Module):
#     def __init__(self, in_channels: int = 42, filter_num: int = 4, kernel_size: int = 3,
#                  intermediate_channels: Union[int, List[int], None] = None):
#         super().__init__()
#         assert kernel_size % 2 == 1, "kernel_size should be odd number!"
#         padding = kernel_size // 2

#         conv_filter_bank, layer_in_channels = [], in_channels
#         for layer_out_channels in intermediate_channels:
#             conv_filter_bank.extend(
#                 [nn.Conv2d(
#                     in_channels=layer_in_channels, out_channels=layer_out_channels,
#                     kernel_size=kernel_size, padding=padding
#                 ), nn.GELU()]
#             )
#             layer_in_channels = layer_out_channels
#         conv_filter_bank.append(
#             nn.Conv2d(in_channels=layer_in_channels, out_channels=filter_num, kernel_size=kernel_size, padding=padding)
#         )
#         self.conv_filter_bank = nn.Sequential(*conv_filter_bank)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         # get the height and width for reshaping
#         side_len = int(math.sqrt(x.shape[-2]))
#         # (B, N_patch, C) -> (B, C, N_patch) -> (B, C, H, W)
#         x = x.permute(0, 2, 1).reshape(x.shape[0], -1, side_len, side_len)
#         # (B, C, H, W) -> (B, N_filter, H, W)
#         x = self.conv_filter_bank(x)
#         # (B, N_filter, H, W) -> (B, N_filter, N_patch) -> (B, N_patch, N_filter)
#         x = x.flatten(2).permute(0, 2, 1)
#         return x

# class SelectiveFusionGate(nn.Module):
#     def __init__(self, in_channels_per_feat1, in_channels_per_feat2, n_classes,size1,size2,filter_num=2,feat_num: int = 2,
#                  intermediate_channels: Union[int, List[int], None] = None, filter_type= 'conv2d'):
#         super(SelectiveFusionGate, self).__init__()
#         self.SEGLSTM=SegLSTM(embed_dim1=in_channels_per_feat1,embed_dim2=in_channels_per_feat2,input_shape1=size1,input_shape2=size2)
#         self.feat_num = feat_num
#         self.in_channels_per_feat1 = in_channels_per_feat1
#         self.in_channels_per_feat2 = in_channels_per_feat2
#         self.align_conv1 = nn.Conv2d(in_channels_per_feat2, in_channels_per_feat1, kernel_size=1)
#         self.align_conv2 = nn.Conv2d(in_channels_per_feat1, in_channels_per_feat2, kernel_size=1)
#         if intermediate_channels is None:
#             intermediate_channels = []
#         if isinstance(intermediate_channels, int):
#             intermediate_channels = [intermediate_channels]

#         #in_channels = in_channels_per_feat1 + in_channels_per_feat2
#         in_channels1=2*in_channels_per_feat1
#         in_channels2=2*in_channels_per_feat2
#         # if filter_type == 'linear':
#         #     filter_bank, layer_in_features = [], in_channels
#         #     for layer_out_features in intermediate_channels:
#         #         filter_bank.extend(
#         #             [nn.Linear(in_features=layer_in_features, out_features=layer_out_features), nn.GELU()]
#         #         )
#         #         layer_in_features = layer_out_features
#         #     filter_bank.append(nn.Linear(in_features=layer_in_features, out_features=filter_num * feat_num))
#         #     self.filter_bank = nn.Sequential(*filter_bank)

#         if filter_type == 'conv2d':
#             self.filter_bank1 = Conv2dFilterBank1(
#                 in_channels=in_channels1, filter_num=filter_num * feat_num, intermediate_channels=intermediate_channels
#             )
#             self.filter_bank2 = Conv2dFilterBank2(
#                 in_channels=in_channels2, filter_num=filter_num * feat_num, intermediate_channels=intermediate_channels
#             )
#         else:
#             raise NotImplementedError(f"Filter type {filter_type} not implemented!")

#     def forward(self, x1, x2):
#         x1,x2=self.SEGLSTM(x1,x2)
#         x1 = x1.transpose(1,2).reshape(-1, 180, 8, 8)
#         x2 = x2.transpose(1,2).reshape(-1, 4, 8, 8)
#         x1 = torch.nn.functional.interpolate(x1, size=(32, 32), mode='bilinear', align_corners=False)
#         x2 = torch.nn.functional.interpolate(x2, size=(32, 32), mode='bilinear', align_corners=False)
#         # print(f"x1.shape after Module SEGLSTM :{x1.shape}")
#         # print(f"x2.shape after Module SEGLSTM :{x2.shape}")
#         x_1=x1
#         x_2=x2
#         x2 = self.align_conv1(x2)
#         combined_feats = torch.cat([x1, x2], dim=1)
#         b, c, h, w = combined_feats.shape
#         n_patch = h * w
#         combined_feats_flat = combined_feats.view(b, c, n_patch).permute(0, 2, 1)  # (B, N_patch, C)16,49,288
#         weights = self.filter_bank1(combined_feats_flat)  # (B, N_patch, filter_num*feat_num)
#         weights = weights.view(b, h, w, self.feat_num, -1).permute(0, 3, 1, 2, 4)  # (B, feat_num, H, W)
#         weights = torch.softmax(weights[..., 0], dim=1)  #   ģ̬ά PropertyParams һ  
       
#         weight11 = weights[:, 0:1, :, :]  # (B, 1, H, W)
#         weight12 = weights[:, 1:2, :, :]  # (B, 1, H, W)
       
#         fused_feat1 = weight11 * x1 + weight12 * x2  # (B, 144, H, W)



#         x1 = self.align_conv2(x1)
      
#         combined_feats2 = torch.cat([x1, x_2], dim=1)
       
#         b, c, h, w = combined_feats2.shape#16,42,7,7
#         n_patch = h * w
#         combined_feats_flat2 = combined_feats2.view(b, c, n_patch).permute(0, 2, 1)  # (B, N_patch, C)
#         weights = self.filter_bank2(combined_feats_flat2)  # (B, N_patch, filter_num*feat_num)
#         weights = weights.view(b, h, w, self.feat_num, -1).permute(0, 3, 1, 2, 4)  # (B, feat_num, H, W)
#         weights = torch.softmax(weights[...,0], dim=1)  
#         weight21 = weights[:, 0:1, :, :]  # (B, 1, H, W)
#         weight22 = weights[:, 1:2, :, :]  # (B, 1, H, W)

       
#         l=np.random.rand()
     
#         fused_feat2 = weight21 * x1 + weight22 * x_2  # (B, 21, H, W)
#         weight_13=(weight11+weight21)/2
#         weight_14=(weight12+weight22)/2
#         weight_23=l*weight11+(1-l)*weight21
#         weight_24=l*weight12+(1-l)*weight22
#         fused_feat3=weight_13*x_1+weight_14*x2
#         fused_feat4=weight_13*x1+weight_14*x_2
#         fused_feat5=weight_23*x_1+weight_24*x2
#         fused_feat6=weight_23*x1+weight_24*x_2   
#         return fused_feat1,fused_feat2,fused_feat3,fused_feat4,fused_feat5,fused_feat6
    

# class MFT_Fusion(nn.Module):
#     def __init__(self, in_dim1, in_dim2, out_dim, input_shape1,input_shape2,embed_dim=36, patch_size=1,stride=1):
#         super(MFT_Fusion, self).__init__()
#         self.patch_size = patch_size
#         self.embed_dim = embed_dim
#         self.SelectiveFusionGate=SelectiveFusionGate(in_channels_per_feat1=in_dim1,in_channels_per_feat2=in_dim2,n_classes=out_dim,size1=input_shape1,size2=input_shape2)

#         self.hsi_encoder = nn.Sequential(
#             HetConv(in_dim1, embed_dim, kernel_size=3,padding=1),  
#             nn.BatchNorm2d(embed_dim),
#             nn.ReLU()
#         )
        
       
#         self.cls_encoder = nn.Sequential(
#             nn.Conv2d(in_dim2, embed_dim, kernel_size=3, padding=1),
#             nn.BatchNorm2d(embed_dim),
#             nn.GELU(),
#             #nn.AdaptiveAvgPool2d((1, 1))  
#         )#16,embed_dim,1,1
        
        
#         self.pos_embed = nn.Parameter(torch.randn(1, 2048, embed_dim))  # CLS(1) + Patches(N) 1 + (patch_size**2),
#         self.dropout = nn.Dropout(0.1)
        
#         # Transformer Encoder
#         self.blocks = nn.ModuleList([Block(embed_dim) for _ in range(2)])
#         self.norm = LayerNorm(embed_dim)
        
#         self.classifier = nn.Conv2d(embed_dim, out_dim, kernel_size=1)

#     def forward(self, x1, x2):
#         print(f"✅ the input demension is: {x1.shape,x2.shape}")

#         fused_feat1,fused_feat2,fused_feat3,fused_feat4,fused_feat5,fused_feat6=self.SelectiveFusionGate(x1,x2)
#         print(f"✅ the fused feature demension is: {fused_feat1.shape,fused_feat2.shape,fused_feat3.shape,fused_feat4.shape,fused_feat5.shape,fused_feat6.shape}")
#         fused_feat1 = self.hsi_encoder(fused_feat1)  # [B, embed_dim, H, W]
#         patch_tokens_1 = einops.rearrange(fused_feat1, 'b c h w -> b (h w) c')  # [B, N, embed_dim], N=H*W=49
#         print(f"✅ the fused feature demension is: {fused_feat1.shape}")
        
        
       
#         fused_feat2= self.cls_encoder(fused_feat2)  # [B, embed_dim, H, W]
#         cls_token_1 = einops.rearrange(fused_feat2, 'b c h w -> b (h w) c')  # [B, \1024, embed_dim]
        
       
#         tokens_1 = torch.cat([cls_token_1, patch_tokens_1], dim=1)  # [B, N+N, embed_dim]
#         #
#         tokens_1 = self.dropout(tokens_1 + self.pos_embed[:, :tokens_1.shape[1]] ) #
#         print(f"✅ the tokens_1 demension is: {tokens_1.shape}")
#         cls_token_1, patch_tokens_1 = tokens_1[:, :1024], tokens_1[:, 1024:]
#         print(f"the shape of cls_token_1, patch_tokens_1 is respectively {cls_token_1.shape, patch_tokens_1.shape}")

#         #cls_token_1, patch_tokens_1 = tokens_1[:, 0:1], tokens_1[:, 1:]  # [B,1,D]    [B,N,D]
#         for block in self.blocks:
#             cls_token_1 = block(cls_token_1, patch_tokens_1)  #       CLS Token
#         #print(f"the shape of cls_token_1 after transformer is{cls_token_1.shape}")
        

 
#         fused_feat3 = self.hsi_encoder(fused_feat3)  # [B, embed_dim, H, W]
#         patch_tokens_2 = einops.rearrange(fused_feat3, 'b c h w -> b (h w) c')  # [B, N, embed_dim], N=H*W=49
#         fused_feat4= self.cls_encoder(fused_feat4)  # [B, embed_dim, 1, 1]
#         cls_token_2 = einops.rearrange(fused_feat4, 'b c h w -> b (h w) c')  # [B, 1, embed_dim]
        
       
#         tokens_2 = torch.cat([cls_token_2, patch_tokens_2], dim=1)  # [B, 1+N, embed_dim]
#         tokens_2 = self.dropout(tokens_2 + self.pos_embed[:, :tokens_2.shape[1]] ) 
        
#         cls_token_2, patch_tokens_2 = tokens_2[:, :1024], tokens_2[:, 1024:]
#         #cls_token_2, patch_tokens_2 = tokens_2[:, 0:1], tokens_2[:, 1:]  # [B,1,D]    [B,N,D]
        
#         for block in self.blocks:
#             cls_token_2 = block(cls_token_2, patch_tokens_2)  #       CLS Token
#         #print(f"the shape of cls_token_2 after transformer is{cls_token_2.shape}")

       
#         fused_feat5 = self.hsi_encoder(fused_feat5)  # [B, embed_dim, H, W]
#         patch_tokens_3 = einops.rearrange(fused_feat5, 'b c h w -> b (h w) c')  # [B, N, embed_dim], N=H*W=49
        
       
#         fused_feat6= self.cls_encoder(fused_feat6)  # [B, embed_dim, 1, 1]
#         cls_token_3 = einops.rearrange(fused_feat6, 'b c h w -> b (h w) c')  # [B, 1, embed_dim]
        
       
#         tokens_3 = torch.cat([cls_token_3, patch_tokens_3], dim=1)  # [B, 1+N, embed_dim]
#         tokens_3 = self.dropout(tokens_1 + self.pos_embed[:, :tokens_3.shape[1]] ) #     λ  Ƕ  ά  
        
#         cls_token_3, patch_tokens_3 = tokens_3[:, :1024], tokens_3[:, 1024:]
#         #cls_token_3, patch_tokens_3 = tokens_3[:, 0:1], tokens_3[:, 1:]  # [B,1,D]    [B,N,D]
        
#         # Transformer Encoder
#         for block in self.blocks:
#             cls_token_3 = block(cls_token_3, patch_tokens_3)  #       CLS Token
#         B,N,C=cls_token_3.shape
#         #print(f"the shape of cls_token_3 after transformer is{cls_token_3.shape}")
#         #print(f"the shape of cls_token123 is respectively{cls_token_1.shape,cls_token_2.shape,cls_token_3.shape}")

#         out_1 = self.classifier(self.norm(cls_token_1).permute(0,2,1).reshape(-1,36,32,32))  
#         out_2 = self.classifier(self.norm(cls_token_2).permute(0,2,1).reshape(-1,36,32,32)) 
#         out_3 = self.classifier(self.norm(cls_token_3).permute(0,2,1).reshape(-1,36,32,32)) # [B, num_classes]
#         #print(f"the shape of out 123 is respectively{out_1.shape,out_2.shape,out_3.shape}")
        
        
#         #print(f"һ  batch-size   out123sizeΪ{out_1.shape,out_2.shape,out_3.shape}")
#         return out_1,out_2,out_3
#         #print("✅  successfully computed")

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
from models.py_utils import mirror_concatenate,same_seeds,generate_batch,generate_batch1,sampling,generate_cube,random_mini_batches_standardtwoModality
import math
from enum import Enum
import einops
from einops import rearrange, repeat
from models.vision_lstm_util import interpolate_sincos, to_ntuple, VitPatchEmbed, VitPosEmbed2d, DropPath
#from mmseg.registry import MODELS
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
torch.cuda.empty_cache()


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
        q = self.wq(cls_token).view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B, H, 1, D]2,6,1,6
        k = self.wk(patch_tokens).view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B, H, N, D]2,6,49,6
        v = self.wv(patch_tokens).view(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)  # [B, H, N, D]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, 1, N]
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        x = (attn @ v).transpose(1, 2)  # [B, 1, N, D] -> [B, 1, H, D] -> [B, 1, C]
        #print(f"经过多头注意力机制之后x的维度是{x.shape}")
        x=einops.rearrange(x, 'b c h w -> b c (h w) ')
        #print(f"经过多头注意力机制之后x的维度是{x.shape}")
        #x = self.proj(x.squeeze(1))  # [B, 1,C].squeeze(1)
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
        #print(f"线性维度扩增模块内的x维度是{x.shape}")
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
            #print(f"输出线性维度扩增的x维度是{x.shape}")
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
        # conv requires dim first
        #x = einops.rearrange(x, "b l d -> b d l")
        #print(f"输入一维时序卷积的x维度大小为{x.shape}")
        x=x.transpose(1,2)
        # causal conv1d
        x = self.conv(x)
        x = x[:, :, :-self.pad]
        # back to dim last
        x=x.transpose(1,2)
        #x = einops.rearrange(x, "b d l -> b l d")
        #print(f"输出一维时序卷积的x维度大小为{x.shape}")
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
        B, S, _ = q.shape  # (B, S, H)此处qkv的size均为64,49,288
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
        self.D = nn.Parameter(torch.ones(self.d_inner//2, device=device))
        self.D._no_weight_decay = True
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

    def forward(self, hidden_states):
        """
        hidden_states: (B, L, D)
        Returns: same shape as hidden_states
        """
        _, seqlen, _ = hidden_states.shape#64，49，144*2
        xz = self.in_proj(hidden_states)#64，49，144*4
        xz = rearrange(xz, "b l d -> b d l")
        x, z = xz.chunk(2, dim=1)
        A = -torch.exp(self.A_log.float())#288，16
        x = F.silu(F.conv1d(input=x, weight=self.conv1d_x.weight, bias=self.conv1d_x.bias, padding='same', groups=self.d_inner//2))#64，288，49
        z = F.silu(F.conv1d(input=z, weight=self.conv1d_z.weight, bias=self.conv1d_z.bias, padding='same', groups=self.d_inner//2))
        x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = rearrange(self.dt_proj(dt), "(b l) d -> b d l", l=seqlen)#64，288，49
        B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()#64，16，49
        C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()#64，16，49
        y = selective_scan_fn(x, 
                              dt, 
                              A, 
                              B, 
                              C, 
                              self.D.float(), 
                              z=None, 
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
            dim,
            direction,
            expansion=2,
            qkv_block_size=1,
            proj_bias=False,
            conv_bias=True,
            kernel_size=4,
    ):
        super().__init__()
        assert dim % qkv_block_size == 0
        self.dim = dim
        self.direction = direction
        self.expansion = expansion
        self.qkv_block_size = qkv_block_size#3
        self.proj_bias = proj_bias
        self.conv_bias = conv_bias
        self.kernel_size = kernel_size

        inner_dim = expansion * dim
        num_heads = inner_dim // qkv_block_size#96/14
        self.proj_up = nn.Linear(
            in_features=dim,
            out_features=2 * inner_dim,#144/21*2*2
            bias=proj_bias,
        )
        self.q_proj = LinearHeadwiseExpand(
            dim=inner_dim,
            num_heads=num_heads,
            bias=proj_bias,
        )
        self.k_proj = LinearHeadwiseExpand(
            dim=inner_dim,
            num_heads=num_heads,
            bias=proj_bias,
        )
        self.v_proj = LinearHeadwiseExpand(
            dim=inner_dim,
            num_heads=num_heads,
            bias=proj_bias,
        )

        self.conv1d = CausalConv1d(
            dim=inner_dim,
            kernel_size=kernel_size,
            bias=conv_bias,
        )
        self.Mamba = MambaVisionMixer(d_model=inner_dim)
        self.mlstm_cell = MatrixLSTMCell(
            dim=inner_dim,
            num_heads=inner_dim // qkv_block_size,
        )
        self.learnable_skip = nn.Parameter(torch.ones(inner_dim))

        self.proj_down = nn.Linear(
            in_features=inner_dim,
            out_features=dim,
            bias=proj_bias,
        )
        self.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        #print(f"ViLLayer输入x维度是{x.shape}")#64,49,144
        # alternate direction in successive layers
        if self.direction == SequenceTraversal.ROWWISE_FROM_TOP_LEFT:
            pass
        elif self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
            x = x.flip(dims=[1])
        else:
            raise NotImplementedError

        # up-projection
        x_inner = self.proj_up(x)#64,49,144/21*4
        x_mlstm, z = torch.chunk(x_inner, chunks=2, dim=-1)#64,49,144/21*2

        # mlstm branch
        # x_mlstm_conv = self.conv1d(x_mlstm)
        # x_mlstm_conv_act = F.silu(x_mlstm_conv)

        x_mlstm_conv_act=self.Mamba(x_mlstm)
        #print(f"经过一维时序卷积和激活后x_mlstm_conv_act的维度是{x_mlstm_conv_act.shape}")#64,49,288
        #print(x_mlstm_conv_act.shape)
        q = self.q_proj(x_mlstm_conv_act)
        k = self.k_proj(x_mlstm_conv_act)
        v = self.v_proj(x_mlstm)
        #print(f"经过线性扩增函数后q的维度是{q.shape}")#64,49,288
        h_tilde_state = self.mlstm_cell(q=q, k=k, v=v)
        #print(f"经过mLSTM并行处理函数后h_tilde_state的维度是{h_tilde_state.shape}")#64,49,288
        h_tilde_state_skip = h_tilde_state + (self.learnable_skip * x_mlstm_conv_act)
        # output / z branch
        h_state = h_tilde_state_skip * F.silu(z)
        #print(f"经过残差链接和非线性相乘激活后h_state的维度是{h_state.shape}")#64,49,288
        # down-projection
        x = self.proj_down(h_state)#64,49,144/21
        #print(f"ViLLayer最终输出x维度是{x.shape}")#64,49,144/21
        # reverse alternating flip
        if self.direction == SequenceTraversal.ROWWISE_FROM_TOP_LEFT:
            pass
        elif self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
            x = x.flip(dims=[1])
        else:
            raise NotImplementedError

        return x

    def reset_parameters(self):
        # init inproj
        small_init_(self.proj_up.weight, dim=self.dim)
        if self.proj_up.bias is not None:
            nn.init.zeros_(self.proj_up.bias)
        # init outproj (original mLSTM uses num_blocks=1)
        wang_init_(self.proj_down.weight, dim=self.dim, num_blocks=1)
        if self.proj_down.bias is not None:
            nn.init.zeros_(self.proj_down.bias)

        nn.init.ones_(self.learnable_skip)

        def _init_qkv_proj(qkv_proj: LinearHeadwiseExpand):
            # use the embedding dim instead of the inner embedding dim
            small_init_(qkv_proj.weight, dim=self.dim)
            if qkv_proj.bias is not None:
                nn.init.zeros_(qkv_proj.bias)

        _init_qkv_proj(self.q_proj)
        _init_qkv_proj(self.k_proj)
        _init_qkv_proj(self.v_proj)

        self.mlstm_cell.reset_parameters()


class ViLBlock(nn.Module):
    def __init__(self, dim, direction, drop_path=0.0, norm_bias=False):
        super().__init__()
        self.dim = dim
        self.direction = direction
        self.drop_path = drop_path
        self.norm_bias = norm_bias

        self.drop_path = DropPath(drop_prob=drop_path)
        self.norm = LayerNorm(ndim=dim, weight=True, bias=norm_bias)
        self.layer = ViLLayer(dim=dim, direction=direction)

        self.reset_parameters()

    def _forward_path(self, x):
        x = self.norm(x)
        x = self.layer(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop_path(x, self._forward_path)
        #print(f"ViLBlock内最终输出的维度是{x.shape}")
        return x
    
    def reset_parameters(self):
        self.layer.reset_parameters()
        self.norm.reset_parameters()

# def _make_downsample_v3(dim=96, out_dim=192, norm_layer=nn.LayerNorm, channel_first=False):
#     # if channel first, then Norm and Output are both channel_first
#     return nn.Sequential(
#         # (nn.Identity() if channel_first else Permute(0, 3, 1, 2)),
#         nn.Conv2d(dim, out_dim, kernel_size=3, stride=2, padding=1),
#         # (nn.Identity() if channel_first else Permute(0, 2, 3, 1)),
#         nn.BatchNorm2d(out_dim),
#         nn.ReLU(inplace=True)
#     )

#@MODELS.register_module()
class SegLSTM(nn.Module):
    def __init__(
            self,
            embed_dim1,
            embed_dim2,
            # dim1=[96,192,384,768],
            input_shape1,
            input_shape2,
            patch_size=4,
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
                    dim=embed_dim1,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth1[0])
            ]
        )

        self.blocks12 = nn.ModuleList(
            [
                ViLBlock(
                    dim=embed_dim1,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth1[1])
            ]
        )
        self.blocks13 = nn.ModuleList(
            [
                ViLBlock(
                    dim=embed_dim1,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth1[2])
            ]
        )
        self.blocks14 = nn.ModuleList(
            [
                ViLBlock(
                    dim=embed_dim1,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth1[3])
            ]
        )

        self.blocks21 = nn.ModuleList(
            [
                ViLBlock(
                    dim=embed_dim2,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth1[0])
            ]
        )

        self.blocks22 = nn.ModuleList(
            [
                ViLBlock(
                    dim=embed_dim2,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth1[1])
            ]
        )
        self.blocks23 = nn.ModuleList(
            [
                ViLBlock(
                    dim=embed_dim2,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth1[2])
            ]
        )
        self.blocks24 = nn.ModuleList(
            [
                ViLBlock(
                    dim=embed_dim2,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth1[3])
            ]
        )

        # # LEGACY: only norm after pooling is needed, norm after blocks is not needed but was used for training
        # if legacy_norm:
        #     self.legacy_norm = LayerNorm(dim, bias=False)
        # else:
        #     self.legacy_norm = nn.Identity()
        # self.norm = nn.LayerNorm(dim, eps=1e-6)

        # # head
        # if mode is None:
        #     # no head -> use as feature extractor
        #     assert self.output_shape is None
        #     assert self.pooling is None
        #     self.head = None
        #     self.output_shape = (self.patch_embed.num_patches, dim)
        # elif mode == "classifier":
        #     # linear classification head
        #     assert self.output_shape is not None and len(self.output_shape) == 1, \
        #         f"define number of classes via output_shape=(num_classes,) (e.g. output_shape=(1000,) for ImageNet-1K"
        #     self.head = nn.Linear(dim, self.output_shape[0])
        #     # following MAE https://github.com/facebookresearch/mae/blob/main/main_finetune.py#L257
        #     nn.init.trunc_normal_(self.head.weight, std=2e-5)
        #     nn.init.zeros_(self.head.bias)
        # else:
        #     raise NotImplementedError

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
        x1=x1.reshape(-1,64,32,32)
        x2=x2.reshape(-1,2,32,32)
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
            x1 = block(x1)
            #print("-------------------------------------------------------------------")
        # convert 1d shape back to 2d
            B, N, C = x1.shape
        # H, W = int(math.sqrt(N)), int(math.sqrt(N))
        # x1 = einops.rearrange(x1, "b (h w) c -> b c h w", h=H, w=W)
        # # x = self.downsample1(x)
        # #outs.append(x)
        #print(f"经过blocks11学习后的x1维度是{x1.shape}")
        # apply blocks2
        #x1 = einops.rearrange(x1, "b c h w -> b (h w) c")
        for block in self.blocks12:
            x1 = block(x1)
            #print("-------------------------------------------------------------------")
        # convert 1d shape back to 2d
        B, N, C = x1.shape
        # H, W = int(math.sqrt(N)), int(math.sqrt(N))
        # x1 = einops.rearrange(x1, "b (h w) c -> b c h w", h=H, w=W)
        # # x = self.downsample2(x)
        # #outs.append(x)
        #print(f"经过blocks12学习后的x1维度是{x1.shape}")
        # apply blocks3
        #x1 = einops.rearrange(x1, "b c h w -> b (h w) c")
        for block in self.blocks13:
            x1 = block(x1)
            #print("-------------------------------------------------------------------")
        # convert 1d shape back to 2d
        B, N, C = x1.shape
        # H, W = int(math.sqrt(N)), int(math.sqrt(N))
        # x1 = einops.rearrange(x1, "b (h w) c -> b c h w", h=H, w=W)
        # # x = self.downsample3(x)
        # #outs.append(x)
        #print(f"经过blocks13学习后的x1维度是{x1.shape}")
        # apply blocks4
        #x1 = einops.rearrange(x1, "b c h w -> b (h w) c")
        for block in self.blocks14:
            x1= block(x1)
            #print("-------------------------------------------------------------------")
        # convert 1d shape back to 2d
        B, N, C = x1.shape
        # H, W = int(math.sqrt(N)), int(math.sqrt(N))
        # x1 = einops.rearrange(x1, "b (h w) c -> b c h w", h=H, w=W)
        # # x = self.downsample4(x)
        # # print("x.shape:",x.size())
        # #outs.append(x)
        #print(f"经过blocks14学习后的x1维度是{x1.shape}")

 # apply blocks1
        for block in self.blocks21:
            x2 = block(x2)
            #print("-------------------------------------------------------------------")
        # convert 1d shape back to 2d
        B, N, C = x2.shape
        # H, W = int(math.sqrt(N)), int(math.sqrt(N))
        # x2 = einops.rearrange(x2, "b (h w) c -> b c h w", h=H, w=W)
        # # x = self.downsample1(x)
        # #outs.append(x)
        #print(f"经过blocks21学习后的x2维度是{x2.shape}")
        # # apply blocks2
        # x2 = einops.rearrange(x2, "b c h w -> b (h w) c")
        for block in self.blocks22:
            x2 = block(x2)
            #print("-------------------------------------------------------------------")
        # convert 1d shape back to 2d
        B, N, C = x2.shape
        # H, W = int(math.sqrt(N)), int(math.sqrt(N))
        # x2 = einops.rearrange(x2, "b (h w) c -> b c h w", h=H, w=W)
        # # x = self.downsample2(x)
        # #outs.append(x)
        #print(f"经过blocks22学习后的x2维度是{x2.shape}")
        # # apply blocks3
        # x2 = einops.rearrange(x2, "b c h w -> b (h w) c")
        for block in self.blocks23:
            x2 = block(x2)
            #print("-------------------------------------------------------------------")
        # convert 1d shape back to 2d
        B, N, C = x2.shape
        # H, W = int(math.sqrt(N)), int(math.sqrt(N))
        # x2 = einops.rearrange(x2, "b (h w) c -> b c h w", h=H, w=W)
        # # x = self.downsample3(x)
        # #outs.append(x)
        #print(f"经过blocks23学习后的x2维度是{x2.shape}")
        # # apply blocks4
        # x2 = einops.rearrange(x2, "b c h w -> b (h w) c")
        for block in self.blocks24:
            x2= block(x2)
        # convert 1d shape back to 2d
        B, N, C = x2.shape
        #print(f"经过blocks24学习后的x2维度是{x2.shape}")
        # H, W = int(math.sqrt(N)), int(math.sqrt(N))
        # x2 = einops.rearrange(x2, "b (h w) c -> b c h w", h=H, w=W)
        # # x = self.downsample4(x)
        # # print("x.shape:",x.size())
        # #outs.append(x)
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
    def __init__(self, in_channels_per_feat1, in_channels_per_feat2, n_classes,size1,size2,filter_num=2,feat_num: int = 2,
                 intermediate_channels: Union[int, List[int], None] = None, filter_type= 'conv2d'):
        super(SelectiveFusionGate, self).__init__()
        self.SEGLSTM=SegLSTM(embed_dim1=in_channels_per_feat1,embed_dim2=in_channels_per_feat2,input_shape1=size1,input_shape2=size2)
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
        # 拼接特征
        x1,x2=self.SEGLSTM(x1,x2)
        x1 = x1.transpose(1,2).reshape(-1, 64, 8, 8)
        x2 = x2.transpose(1,2).reshape(-1, 2, 8, 8)
        x1 = torch.nn.functional.interpolate(x1, size=(32, 32), mode='bilinear', align_corners=False)
        x2 = torch.nn.functional.interpolate(x2, size=(32, 32), mode='bilinear', align_corners=False)
        # print(f"x1.shape after Module SEGLSTM :{x1.shape}")
        # print(f"x2.shape after Module SEGLSTM :{x2.shape}")
        x_1=x1
        x_2=x2
        x2 = self.align_conv1(x2)
        combined_feats = torch.cat([x1, x2], dim=1)
        b, c, h, w = combined_feats.shape
        n_patch = h * w
        combined_feats_flat = combined_feats.view(b, c, n_patch).permute(0, 2, 1)  # (B, N_patch, C)16,49,288
        weights = self.filter_bank1(combined_feats_flat)  # (B, N_patch, filter_num*feat_num)
        weights = weights.view(b, h, w, self.feat_num, -1).permute(0, 3, 1, 2, 4)  # (B, feat_num, H, W)
        weights = torch.softmax(weights[..., 0], dim=1)  #   ģ̬ά PropertyParams һ  
       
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
    def __init__(self, in_dim1, in_dim2, out_dim, input_shape1, input_shape2, embed_dim=32, patch_size=1, stride=1):
        super(MFT_Fusion, self).__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.SelectiveFusionGate = SelectiveFusionGate(
            in_channels_per_feat1=in_dim1,
            in_channels_per_feat2=in_dim2,
            n_classes=out_dim,
            size1=tuple(input_shape1),
            size2=tuple(input_shape2)
        )

        # 线性变换层，用于将特征映射到相同维度以便相加
        self.linear_adjust1 = nn.Conv2d(in_dim1, embed_dim, kernel_size=1)
        self.linear_adjust2 = nn.Conv2d(in_dim2, embed_dim, kernel_size=1)
        
        # 分类器
        self.classifier = nn.Conv2d(embed_dim, out_dim, kernel_size=1)

    def forward(self, x1, x2):
        #print(f"✅ the input dimension is: {x1.shape, x2.shape}")

        # 获取六个融合特征
        fused_feat1, fused_feat2, fused_feat3, fused_feat4, fused_feat5, fused_feat6 = self.SelectiveFusionGate(x1, x2)
        #print(f"✅ the fused feature dimension is: {fused_feat1.shape, fused_feat2.shape, fused_feat3.shape, fused_feat4.shape, fused_feat5.shape, fused_feat6.shape}")

        # 将特征对进行线性调整并相加
        # 第一对: fused_feat1 (in_dim1) 和 fused_feat2 (in_dim2)
        feat_pair1 = self.linear_adjust1(fused_feat1) + self.linear_adjust2(fused_feat2)
        
        # 第二对: fused_feat3 (in_dim1) 和 fused_feat4 (in_dim2)
        feat_pair2 = self.linear_adjust1(fused_feat3) + self.linear_adjust2(fused_feat4)
        
        # 第三对: fused_feat5 (in_dim1) 和 fused_feat6 (in_dim2)
        feat_pair3 = self.linear_adjust1(fused_feat5) + self.linear_adjust2(fused_feat6)
        
        #print(f"✅ the feature pair dimension after linear addition is: {feat_pair1.shape, feat_pair2.shape, feat_pair3.shape}")

        # 通过分类器得到输出
        out_1 = self.classifier(feat_pair1)
        out_2 = self.classifier(feat_pair2)
        out_3 = self.classifier(feat_pair3)
        
        #print(f"✅ the output dimension is: {out_1.shape, out_2.shape, out_3.shape}")
        
        return out_1, out_2, out_3




