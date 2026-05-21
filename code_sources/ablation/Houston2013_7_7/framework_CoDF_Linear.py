from typing import List, Union
import numpy as np
import torch.nn.functional as F
import scipy.io as scio
import torch
from openpyxl import load_workbook, Workbook
from torch import nn, optim, rand
from torch.optim.lr_scheduler import ExponentialLR, StepLR, LambdaLR
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from py_utils import mirror_concatenate,same_seeds,generate_batch,generate_batch1,sampling,generate_cube,random_mini_batches_standardtwoModality
import math
from enum import Enum
import einops
from einops import rearrange, repeat
from vision_lstm_util import interpolate_sincos, to_ntuple, VitPatchEmbed, VitPosEmbed2d, DropPath
#from mmseg.registry import MODELS
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from tqdm import tqdm
from metric import compute_confusion_matrix,calculate_metrics
torch.cuda.empty_cache()

same_seeds(3)
device = torch.device("cuda")  # GPU????
num_classes=15
MODEL ='MML'
Train = True

HSI_TrSet = scio.loadmat('/home/wcy/CODE/gra_design/likyou_data/HSI_TrSet_reshaped.mat')['Data']
print(HSI_TrSet .shape)
HSI_TeSet = scio.loadmat('/home/wcy/CODE/gra_design/likyou_data/HSI_TeSet_reshaped.mat')['Data']
print(HSI_TeSet.shape)
LiDAR_TrSet = scio.loadmat('/home/wcy/CODE/gra_design/likyou_data/Lidar_TrSet_reshaped.mat')['Data']
print(LiDAR_TrSet.shape)
LiDAR_TeSet = scio.loadmat('/home/wcy/CODE/gra_design/likyou_data/Lidar_TeSet_reshaped.mat')['Data']
print(LiDAR_TeSet.shape)
Y_train = scio.loadmat('/home/wcy/CODE/gra_design/likyou_data/Y_train_reshaped.mat')['Data']
print(Y_train.shape)
Y_test = scio.loadmat('/home/wcy/CODE/gra_design/likyou_data/Y_test_reshaped.mat')['Data']
print(Y_test.shape)




HSI_MapSet = scio.loadmat('/home/wcy/CODE/gra_design/likyou_data/HSI.mat')['HSI']# ????HSI???
ground_truth=scio.loadmat('/home/wcy/CODE/gra_design/likyou_data/gt.mat')['gt']# ?????????
LiDAR_MapSet = scio.loadmat('/home/wcy/CODE/gra_design/likyou_data/LiDAR.mat')['LiDAR']
[row, col, n_feature] = HSI_MapSet.shape


#HSI???????????
HSI_MapSet = HSI_MapSet.reshape(row * col, n_feature)
HSI_MapSet = np.asarray(HSI_MapSet, dtype=np.float32)
HSI_MapSet=(HSI_MapSet-np.min(HSI_MapSet))/(np.max(HSI_MapSet)-np.min(HSI_MapSet))
HSI_MapSet = HSI_MapSet.reshape(row, col, n_feature)
HSI_MapSet = mirror_concatenate(HSI_MapSet)

#lidar???????????
[row, col] = LiDAR_MapSet.shape
#LiDAR_MapSet = LiDAR_MapSet.reshape(row * col, n_feature)
LiDAR_MapSet = np.asarray(LiDAR_MapSet, dtype=np.float32)
LiDAR_MapSet=(LiDAR_MapSet-np.min(LiDAR_MapSet))/(np.max(LiDAR_MapSet)-np.min(LiDAR_MapSet))
#LiDAR_MapSet = LiDAR_MapSet.reshape(row, col, n_feature)
LiDAR_MapSet= mirror_concatenate(LiDAR_MapSet)





# ws=7 
# drawall_idx = np.array([j for j, x in enumerate(ground_truth.reshape(row * col).ravel().tolist())])
# drawmap_loder1 = generate_batch(drawall_idx, HSI_MapSet, ground_truth.reshape(row * col), 64, ws,row,col,shuffle=False)


# #lidar???????
# drawall_idx = np.array([j for j, x in enumerate(ground_truth.reshape(row * col).ravel().tolist())])
# drawmap_loder2 = generate_batch1(drawall_idx,LiDAR_MapSet, ground_truth.reshape(row * col), 64, ws,row,col,shuffle=False)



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
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=True)


# try:
#     workbook = load_workbook('cross_output.xlsx')
# except FileNotFoundError:
#     workbook = Workbook()


# if 'Sheet1' not in workbook.sheetnames:
#     worksheet = workbook.create_sheet('Sheet1')
# else:
#     worksheet = workbook['Sheet1']

# for col, header in enumerate(['c1', 'c2', 'c3','c4','c5','c6','c7','c8','c9','c10','c11','c12','c13','c14','c15','OA','AA','K'], start=1):
#     worksheet.cell(row=1, column=col).value = header




# class SequenceTraversal(Enum):
#     ROWWISE_FROM_TOP_LEFT = "rowwise_from_top_left"
#     ROWWISE_FROM_BOT_RIGHT = "rowwise_from_bot_right"
class DualInputSequential(nn.Module):
    def __init__(self, *modules):
        super().__init__()
        self.layers = nn.ModuleList(modules)
    
    def forward(self, x1, x2):
        for layer in self.layers:
            if isinstance(layer, (ViLBlock, PatchEmbed)):
                x1,x2 = layer(x1, x2)
        return x1,x2
    
class PatchEmbed(nn.Module):
    """
    Patch Embedding that is implemented by a layer of conv. 
    Input: tensor in shape [B, C, H, W]
    Output: tensor in shape [B, C, H/stride, W/stride]
    """
    def __init__(self, in_chans1,in_chans2,patch_size=1, stride=1, padding=0, 
                  embed_dim=64, norm_layer=None):
        super().__init__()
        self.embed_dim = embed_dim 

        self.proj1 = nn.Conv2d(in_chans1, embed_dim, kernel_size=patch_size, 
                              stride=stride, padding=padding)
        self.proj2 = nn.Conv2d(in_chans2, embed_dim, kernel_size=patch_size, 
                        stride=stride, padding=padding)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x1,x2):
        x1 = self.norm(self.proj1(x1))
        x2 = self.norm(self.proj2(x2))
        x1 = x1.permute(0,2,3,1).reshape(x1.size(0),-1,self.embed_dim)
        x2 = x2.permute(0,2,3,1).reshape(x2.size(0),-1,self.embed_dim)
        return x1,x2#B,49,64



class Classifier(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=128, drop=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_dim, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(hidden_dim, out_dim)
        
    def forward(self, tensor):
        # ������״: (B, in_dim, 7, 7)
        tensor = self.conv(tensor)    # (B, hidden_dim, 7, 7)
        tensor = self.bn(tensor)
        tensor = self.act(tensor)
        tensor = self.drop(tensor)
        tensor = self.global_avg_pool(tensor)  # (B, hidden_dim, 1, 1)
        tensor = tensor.squeeze(-1).squeeze(-1)  # (B, hidden_dim)
        tensor = self.fc(tensor)      # (B, out_dim)
        return tensor


def bias_linspace_init_(param: torch.Tensor, start: float = 3.4, end: float = 6.0) -> torch.Tensor:
    """Linearly spaced bias init across dimensions."""
    assert param.dim() == 1, f"param must be 1-dimensional (typically a bias), got {param.dim()}"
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
    )  
    rep_log_fgates_cumsum = log_fgates_cumsum.repeat(1, 1, 1, S + 1) 
    _log_fg_matrix = rep_log_fgates_cumsum - rep_log_fgates_cumsum.transpose(-2, -1)
    log_fg_matrix = torch.where(ltr, _log_fg_matrix[:, :, 1:, 1:], -float("inf"))  
    log_D_matrix = log_fg_matrix + igate_preact.transpose(-2, -1) 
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

# class PatchEmbed_1(nn.Module):
#     """
#     Patch Embedding that is implemented by a layer of conv. 
#     Input: tensor in shape [B, C, H, W]
#     Output: tensor in shape [B, C, H/stride, W/stride]
#     """
#     def __init__(self, in_chans, embed_dim,patch_size=1, stride=1, padding=0, 
#                   norm_layer=None):
#         super().__init__()

#         self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, 
#                               stride=stride, padding=padding)
#         self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

#     def forward(self, x):
#         x = self.proj(x)
#         x = self.norm(x)
#         return x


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
        B, S, _ = q.shape  # (B, S, H)???qkv??size???64,49,288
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
        _, seqlen, _ = hidden_states.shape#64??49??144*2
        xz = self.in_proj(hidden_states)#64??49??144*4
        xz = rearrange(xz, "b l d -> b d l")
        x, z = xz.chunk(2, dim=1)
        A = -torch.exp(self.A_log.float())#288??16
        x = F.silu(F.conv1d(input=x, weight=self.conv1d_x.weight, bias=self.conv1d_x.bias, padding='same', groups=self.d_inner//2))#64??288??49
        z = F.silu(F.conv1d(input=z, weight=self.conv1d_z.weight, bias=self.conv1d_z.bias, padding='same', groups=self.d_inner//2))
        x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = rearrange(self.dt_proj(dt), "(b l) d -> b d l", l=seqlen)#64??288??49
        B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()#64??16??49
        C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()#64??16??49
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
            #direction,
            expansion=2,
            qkv_block_size=4,
            proj_bias=False,
            conv_bias=True,
            kernel_size=4,
    ):
        super().__init__()
        assert dim1 % qkv_block_size == 0
        assert dim2 % qkv_block_size == 0
        self.dim1 = dim1
        self.dim2 = dim2
        #self.direction = direction
        self.expansion = expansion
        self.qkv_block_size = qkv_block_size#3
        self.proj_bias = proj_bias
        self.conv_bias = conv_bias
        self.kernel_size = kernel_size

        inner_dim1 = expansion * dim1
        inner_dim2 = expansion * dim2
        # self.conv1 = nn.Linear(inner_dim1,inner_dim2)
        # self.conv2 = nn.Linear(inner_dim2,inner_dim1)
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

    def forward(self, x1: torch.Tensor,x2: torch.Tensor) -> torch.Tensor:#B,49,64
        # if self.direction == SequenceTraversal.ROWWISE_FROM_TOP_LEFT:
        #     pass
        # elif self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
        #     x1 = x1.flip(dims=[1])
        #     x2 = x2.flip(dims=[1])
        # else:
        #     raise NotImplementedError
        # up-projection
        x_inner1 = self.proj_up1(x1)#64,49,64*4
        x_mlstm1, z1 = torch.chunk(x_inner1, chunks=2, dim=-1)#64,49,64*2
        x_inner2 = self.proj_up2(x2)#64,49,64*4
        x_mlstm2, z2 = torch.chunk(x_inner2, chunks=2, dim=-1)#64,49,64*2
        q1 = self.q_proj1(x_mlstm1)#64,49,64*2
        #q1_conv=self.conv1(q1)#64??49??42
        k1 = self.k_proj1(x_mlstm1)
        v1 = self.v_proj1(x_mlstm1)
        q2 = self.q_proj2(x_mlstm2)#64,49,64*2
        h_state1 = self.mlstm_cell1(q=q2, k=k1, v=v1)* F.silu(z1)#64,49,128
        #h_state2 = self.mlstm_cell2(q=q1_conv, k=k2, v=v2)* F.silu(z2)
        
        D1= torch.mean((self.GAP(h_state1.permute(0, 2, 1))).squeeze(2), dim=0)  #128
        #D2= torch.mean(h_state2.permute(0,2,1).nn.AdaptiveAvgPool1d(1).squeeze(2), dim=0).unsqueeze(1)#42,1
        x=self.proj_down1(self.Mamba1(x_mlstm1,D1))#64,49,64



        
        # if self.direction == SequenceTraversal.ROWWISE_FROM_TOP_LEFT:
        #     pass
        # elif self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
        #     x = x.flip(dims=[1])
        # else:
        #     raise NotImplementedError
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
    def __init__(self, dim1,dim2,drop_path=0.0, norm_bias=False):#direction
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        #self.direction = direction
        self.drop_path = drop_path
        self.norm_bias = norm_bias
        self.drop_path = DropPath(drop_prob=drop_path)
        self.norm1 = LayerNorm(ndim=dim1, weight=True, bias=norm_bias)
        self.norm2 = LayerNorm(ndim=dim2, weight=True, bias=norm_bias)
        self.layer = ViLLayer(dim1=dim1, dim2=dim2)#,direction=direction
        self.reset_parameters()

    def forward(self, x1:torch.Tensor,x2:torch.Tensor) -> torch.Tensor:
        #print(x1.shape,x2.shape)
        x1 = self.norm1(x1)
        x2= self.norm2(x2)
        x1= self.layer(x1,x2)
        return x1,x2

    # def forward(self, x1:torch.Tensor,x2:torch.Tensor) -> torch.Tensor:
    #     # x1 = self.drop_path(x1,self._forward_path)
    #     # return x1
    #     x1 = self.drop_path(x1, lambda x: self._forward_path(x, x2))
    #     return x1
    
    def reset_parameters(self):
        self.layer.reset_parameters()
        self.norm1.reset_parameters()
        self.norm2.reset_parameters()


class CoDF(nn.Module):
    def __init__(self,
        in_dim1,
        in_dim2,
        out_dim, 
        layers=[2,6,2],
        embed_dim=[64,128,256],
        hidden_dim=128,
        drop=0.1
    ):
        super().__init__()

        assert layers != None and embed_dim != None , "CoDF : layers or embed_dim should not be None"
        self.layers = layers
        #self.hidden_dim = hidden_dim
        self.drop = drop
        self.hidden_dim = hidden_dim
        self.embed_dim=embed_dim

        #in1------------------------------------------------------------
        list1 = []
        dim1 = [in_dim1]
        dim1.extend(embed_dim)
        #in2------------------------------------------------------------   
        list2 = []
        dim2 = [in_dim2]
        dim2.extend(embed_dim)
        for i in range(len(layers)) :
            list1.append(self._make_layer_1(layers[i],dim1[i],dim2[i],dim1[i+1]))
        self.block_in1 = nn.ModuleList(list1)
        for i in range(len(layers)) :
            list2.append(self._make_layer_2(layers[i],dim2[i+1]))#dim2[i],dim1[i],
        self.block_in2 = nn.ModuleList(list2)


        self.classifier = Classifier(2*embed_dim[-1], out_dim, self.hidden_dim, drop)
    
    def _make_layer_1(self,layer_num,in_dim1,in_dim2,embed_dim):
        layers=[PatchEmbed(in_dim1,in_dim2,1,1,0,embed_dim,nn.BatchNorm2d)]
        for i in range(layer_num):
            layers.append(ViLBlock(dim1=embed_dim,dim2=embed_dim))
        return DualInputSequential(*layers)
    

    def _make_layer_2(self,layer_num,embed_dim):#in_dim1,in_dim2,
        layers=[]
        for i in range(layer_num):
            layers.append(ViLBlock(dim1=embed_dim,dim2=embed_dim))
        return DualInputSequential(*layers)
    

    # def criterion_kl_mse(self,tensor,target):
    #     batch = tensor.shape[0]
    #     tensor = F.sigmoid(tensor.mean(dim=1))
    #     target = F.sigmoid(target.mean(dim=1))

    #     tensor_p = F.softmax(tensor.view(batch,-1),dim=1)
    #     target_p = F.softmax(target.view(batch,-1),dim=1)

    #     kl_loss = F.kl_div(tensor_p.log(),target_p,reduction='batchmean')
    #     mse_loss = F.mse_loss(tensor,target)
    #     loss = kl_loss+0.5*mse_loss
    #     return loss
    
    def forward(self,tensor1,tensor2):
        self.loss = 0
        self.p1 = []
        self.p2 = []
        self.p3 = 0
        tensor1=tensor1.reshape(-1, 144, 7, 7)
        tensor2=tensor2.reshape(-1, 21, 7, 7)

        for i in range(len(self.layers)-1) :
            tensor1,tensor2 = self.block_in1[i](tensor1,tensor2)
            tensor2,tensor1= self.block_in2[i](tensor2,tensor1)#B,49,64
            #tensor1,tensor2 = self.fuse_in12[i](tensor1,tensor2)
            tensor1=tensor1.reshape(-1,7,7,self.embed_dim[i]).permute(0, 3, 1, 2)
            tensor2=tensor2.reshape(-1,7,7,self.embed_dim[i]).permute(0, 3, 1, 2)#B,64,7,7  
            #self.loss += self.criterion_kl_mse(tensor1,tensor2)
            #----------------------
            self.p1.append(tensor1)
            self.p2.append(tensor2)
            #----------------------
            
        tensor1,tensor2 = self.block_in1[-1](tensor1,tensor2)
        tensor2,tensor1= self.block_in2[-1](tensor2,tensor1)#B,49,256
        tensor1=tensor1.reshape(-1,7,7,self.embed_dim[-1]).permute(0, 3, 1, 2)
        tensor2=tensor2.reshape(-1,7,7,self.embed_dim[-1]).permute(0, 3, 1, 2)#B,256,7,7  
        #----------------------
        self.p1.append(tensor1)
        self.p2.append(tensor2)
        #----------------------
        tensor = tensor = torch.cat([tensor1,tensor2],dim=1)#B,49,512
        #----------------------
        self.p3 = tensor
        #----------------------
        tensor = self.classifier(tensor)
        
        return tensor

model = CoDF(144,21,15).to(device)
device_ids=[0,1,2,6]
model = nn.DataParallel(model, device_ids=device_ids).cuda()
criterion  = nn.CrossEntropyLoss().to(device)
epochs = 150
base_lr =0.001
max_iter = 30  # Update learning rate every 30 epochs
power = 0.5
optimizer = optim.AdamW(model.parameters(), lr=base_lr,weight_decay=0.001)
#scheduler = optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: (1 - epoch/max_iter)**power if epoch < max_iter else 0)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,  T_max=40)# gamma=0.5

print(torch.cuda.memory_summary())


def train(model, train_loader,loss_function , optimizer,test_loader, epochs):
    best_acc = 0.0
    best_model = None
    # 将模型设置为训练模式
    for epoch in range(epochs+1):
        num_correct = 0
        num_total = 0
        model.train()

        # 迭代训练数据
        log_step = 50
        loop = tqdm(enumerate(train_loader),total = len(train_loader),leave=False)
        for batch_idx, (x1,x2, target) in loop:
            optimizer.zero_grad()
            x1 = x1.to(torch.float32).to(device)
            x2 = x2.to(torch.float32).to(device)
            target=target.to(device)
            pred= model(x1,x2)
            pred=pred.to(device)
            loss = criterion(pred, target)
            loss.backward()
            optimizer.step()
            pred_classes = torch.argmax(pred, dim=1)# 预测的结果
            target = torch.argmax(target, dim=1)# 标签
            num_correct += torch.sum(pred_classes == target)
            num_total += target.size(0)
        scheduler.step()

        train_acc = num_correct.item() / num_total


            # 打印训练进度

        test_loss = 0
        num_correct = 0
        num_total = 0
        if Train == False:
            model.eval()
        class_correct = torch.zeros(num_classes).to(device)
        class_total = torch.zeros(num_classes).to(device)

        with torch.no_grad():

            for (x1,x2, target) in test_loader:
                x1 = x1.to(torch.float32).to(device)
                x2 = x2.to(torch.float32).to(device)
                target=target.to(device)

                predictions = model(x1,x2)
                predictions=predictions.to(device)
                target_size = target.size(0)
                test_loss += criterion(predictions, target)
                pred_classes = torch.argmax(predictions, dim=1).cpu()
                target = torch.argmax(target, dim=1).cpu()
                c = confusion_matrix(target, pred_classes) # 定义混淆矩阵，用混淆矩阵计算OA,AA和K
                c = torch.from_numpy(c)

                overall_acc = torch.sum(torch.diag(c)) / torch.sum(c)
                per_class_acc = torch.diag(c) / torch.sum(c, axis=1)
                true_total = torch.sum(c, axis=1)
                pre_toral = torch.sum(c, axis=0)
                sample_total = torch.sum(c)
                change_agreement = torch.sum(true_total * pre_toral) / (sample_total * sample_total)
                k = (overall_acc - change_agreement) / (1 - change_agreement)



            if epoch % 5 == 0:
                data = []
                test_loss /= len(test_loader.dataset)
                print("epoch %i: Train_loss: %f, Val_loss: %f, Train_OA: %f, Val_OA: %f,Kappa:%.4f" % (
                    epoch, loss.item(), test_loss, train_acc, overall_acc, k))
                count = 0
                sum = 0
                for number in per_class_acc:
                    #print("这是{0}轮，第{1}类的准确率:{2:.4f}".format(epoch, count + 1, number))
                    count += 1
                    sum = sum + number
                    data.append(number * 100)
                sum = sum / count
                print("AA:{0:.4f}".format(sum))

                data.append(overall_acc * 100)
                data.append(sum * 100)
                data.append(k*100)
train(model,train_loader, criterion, optimizer,val_loader, epochs)



# def main() -> None:

#     for epoch in range (epochs+1):
#             num_correct = 0
#             num_total = 0
#             model.train()
#             loop = tqdm(enumerate(train_loader),total = len(train_loader),leave=False)
#             for batch_idx, (hsi, lidar , label) in loop :
#                 optimizer.zero_grad()
#                 hsi = hsi.to(torch.float32).to(device)
#                 lidar = lidar.to(torch.float32).to(device)
#                 label = (label).to(device)
#                 pred = model(hsi , lidar)
#                 pred=pred.to(device)
#                 loss = criterion(pred, label) #+model.loss
#                 loss.backward()
#                 optimizer.step()
#                 loop.set_description('train')
#                 pred_classes = torch.argmax(pred, dim=1)
#                 target = torch.argmax(label, dim=1)
#                 num_correct += torch.sum(pred_classes == target)
#                 num_total += target.size(0)
#             scheduler.step()
#             train_acc = num_correct.item() / num_total
#             train_loss = loss.item()
            
# #_____________________________________________________________________________________________


#             model.eval()
#             with torch.no_grad():
#                 test_loss = 0
#                 c=0
#                 loop = tqdm(enumerate(val_loader),total =len(val_loader),leave=False)
#                 for batch_idx, (hsi , lidar, label ) in loop:
#                     hsi = hsi.to(torch.float32).to(device)
#                     lidar = lidar.to(torch.float32).to(device)
#                     print(f"the shape of hsi and lidar is{hsi.shape,lidar.shape}")
#                     label = (label).to(device)
#                     pred = model(hsi,lidar)
#                     print(f"val result pred is {pred.shape}")
#                     pred=pred.to(device)
#                     loss = criterion(pred, label) #+model.loss
#                     test_loss += loss.item()
#                     pred = pred.detach().argmax(dim=-1)
#                     print(f"val result pred after detach is {pred.shape}")
#                     label = torch.argmax(label, dim=1)
#                     print(f"val result label  is {label.shape}")
#                     c += compute_confusion_matrix(pred,label,15)
#                     loop.set_description('eval')
            
#             oa,aa,k = calculate_metrics(c)
#             torch.cuda.empty_cache()
#             test_loss = test_loss/(batch_idx+1)
#             if epoch%10==0:

#                 print("[ epoch: {}  ,  train_OA: {:.4f}  ,  train_loss: {:.4f}  ,  test_loss: {:.4f}  ".format(epoch,train_acc,train_loss,test_loss), '//' ,
#                 " OA: {:.2f} %  ,  AA: {:.2f} %  ,  k: {:.2f} %  ]".format( oa*100,aa*100,k*100))




# if __name__ == "__main__" :
#     main()