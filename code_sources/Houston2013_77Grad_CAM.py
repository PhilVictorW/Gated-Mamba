# -*- coding: utf-8 -*-
# # -*- coding: utf-8 -*-
# import os
# import math
# import numpy as np
# import torch
# import matplotlib.pyplot as plt
# import scipy.io as scio

# # Import Grad-CAM
# from pytorch_grad_cam import GradCAM
# from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
# from pytorch_grad_cam.utils.image import show_cam_on_image

# # ==========================================
# # 1. Import Model ONLY
# # ==========================================
# try:
#     # Only import the model class
#     from Houston2013_77 import MFT_Fusion
#     print("[INFO] Successfully imported MFT_Fusion model.")
# except ImportError as e:
#     print(f"[ERROR] Import failed: {e}")
#     print("[TIP] Please ensure 'Houston2013_77.py' is in the current directory.")
#     exit()

# # ==========================================
# # 2. Define Utils (Optimized with py_utils source)
# # ==========================================

# def mirror_concatenate(x, max_hw=3):
#     """
#     Exact implementation from py_utils provided by user.
#     Performs reflection padding manually to match training preprocessing.
    
#     Args:
#         x (np.ndarray): Input array (H, W, C).
#         max_hw (int): Padding size (half width). For ws=7, max_hw=3.
        
#     Returns:
#         np.ndarray: Padded array.
#     """
#     # 获取输入数组的高度和宽度
#     height, width = x.shape[:2]

#     # 顶部反射填充 (倒序取 1 到 max_hw+1 行)
#     top_padding = x[1:max_hw + 1][::-1]

#     # 底部反射填充 (倒序取 倒数第max_hw+1 到 倒数第1 行)
#     bottom_padding = x[height - max_hw - 1:height - 1][::-1]

#     # 左右反射填充（针对已经进行上下填充后的数组）
#     def add_horizontal_padding(arr):
#         # 左侧填充 (倒序取 1 到 max_hw+1 列)
#         left_padding = arr[:, 1:max_hw + 1][:, ::-1]
#         # 右侧填充 (倒序取 倒数第max_hw+1 到 倒数第1 列)
#         # Note: Use 'width' from original shape is risky if arr width changed, 
#         # but here arr is vertically padded x, so width is same.
#         right_padding = arr[:, width - max_hw - 1:width - 1][:, ::-1]
#         return np.hstack((left_padding, arr, right_padding))

#     # 先进行上下填充
#     vertically_padded = np.vstack((top_padding, x, bottom_padding))

#     # 再进行左右填充
#     final_padded = add_horizontal_padding(vertically_padded)

#     return final_padded

# # ==========================================
# # 3. Wrapper Definition
# # ==========================================

# class MultimodalGradCAMWrapper(torch.nn.Module):
#     """
#     Wrapper to trick Grad-CAM into accepting a single input tensor.
#     Internally splits the (B, 165, 7, 7) tensor into HSI and LiDAR.
#     """
#     def __init__(self, model):
#         super().__init__()
#         self.model = model
        
#     def forward(self, input_tensor):
#         # input_tensor: (B, 144+21, 7, 7)
#         x1 = input_tensor[:, :144, :, :] # HSI (first 144 channels)
#         x2 = input_tensor[:, 144:, :, :] # LiDAR (last 21 channels)
        
#         # Call MFT_Fusion, returns (out1, out2, out3)
#         # We only care about the final fused output: out3
#         _, _, out_3 = self.model(x1, x2)
#         return out_3

# def seglstm_reshape_transform(tensor):
#     """
#     Key function: SEGLSTM outputs a sequence (Batch, Sequence, Dim), i.e., (B, 49, 144).
#     Grad-CAM needs (Batch, Dim, Height, Width) to visualize.
#     This function reshapes the sequence back to 7x7 spatial structure.
#     """
#     # Handle tuple output (some blocks return tuples)
#     if isinstance(tensor, tuple):
#         tensor = tensor[0]

#     # If it is a sequence (B, N, D)
#     if len(tensor.shape) == 3:
#         B, N, D = tensor.shape
#         # Calculate spatial size sqrt(49) = 7
#         H = W = int(math.sqrt(N)) 
        
#         # (B, N, D) -> (B, D, N) -> (B, D, H, W)
#         result = tensor.transpose(1, 2).reshape(B, D, H, W)
#         return result
    
#     # If already image format, return as is
#     return tensor

# # ==========================================
# # 4. Data Processing and Execution
# # ==========================================

# def get_patch_data(hsi_data, lidar_data, row, col, max_hw=3):
#     """Extract patch at specific coordinates based on padding size"""
#     # Padding size matches max_hw
#     pad = max_hw
#     r, c = row + pad, col + pad
#     # Extract 2*pad + 1 size patch (e.g., 3*2+1 = 7)
#     patch_hsi = hsi_data[r-pad : r+pad+1, c-pad : c+pad+1, :]
#     patch_lidar = lidar_data[r-pad : r+pad+1, c-pad : c+pad+1, :]
#     return patch_hsi, patch_lidar

# def run_visualization():
#     # --- Configuration ---
#     # Set GPU
#     os.environ["CUDA_VISIBLE_DEVICES"] = "7" 
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
#     # File Paths
#     hsi_path = '/home/data/shared_datasets/data7_7/Houston 2013mat/hsi.mat'
#     lidar_path = '/home/data/shared_datasets/data7_7/Houston 2013mat/lidar.mat'
#     gt_path = '/home/wcy/CODE/gra_design/likyou_data/gt.mat'
#     checkpoint_path = '/home/data/wangchaoyang/checkpoint7*7/Houston_2013_detailed.pt'
    
#     # Target Pixel Coordinates
#     target_row, target_col = 300, 300 

#     # --- 1. Load Data ---
#     print("[INFO] Loading data...")
#     if not os.path.exists(hsi_path):
#         print(f"[ERROR] Data file not found: {hsi_path}")
#         return

#     HSI = scio.loadmat(hsi_path)['HSI'].astype(np.float32)
#     LiDAR = scio.loadmat(lidar_path)['LiDAR'].astype(np.float32)
#     GT = scio.loadmat(gt_path)['gt']
    
#     # Normalization
#     HSI = (HSI - np.min(HSI)) / (np.max(HSI) - np.min(HSI))
#     LiDAR = (LiDAR - np.min(LiDAR)) / (np.max(LiDAR) - np.min(LiDAR))
    
#     # Mirror Padding (Using exact py_utils logic)
#     # ws=7 corresponds to padding size (max_hw) of 3
#     padding_size = 3 
#     HSI = mirror_concatenate(HSI, max_hw=padding_size)
#     LiDAR = mirror_concatenate(LiDAR, max_hw=padding_size)

#     # --- 2. Prepare Model ---
#     print("[INFO] Initializing model...")
#     original_model = MFT_Fusion(in_channels_hsi=144, in_channels_cls=21).to(device)
    
#     # Load Weights
#     if os.path.exists(checkpoint_path):
#         state_dict = torch.load(checkpoint_path, map_location=device)
#         new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
#         original_model.load_state_dict(new_state_dict, strict=False)
#         print("[INFO] Weights loaded successfully.")
#     else:
#         print(f"[WARNING] Checkpoint not found at {checkpoint_path}. Using random weights.")

#     original_model.eval()
    
#     # Wrap model for Grad-CAM
#     model_wrapper = MultimodalGradCAMWrapper(original_model).to(device)
#     model_wrapper.eval()

#     # --- 3. Lock Target Layer (SEGLSTM Output) ---
#     # Target: Last HSI Block in SEGLSTM
#     target_layers = [original_model.SelectiveFusionGate.SEGLSTM.blocks14[-1]]
#     print(f"[INFO] Target layer locked: SEGLSTM.blocks14[-1] (HSI Branch Output)")

#     # --- 4. Prepare Input Tensor ---
#     # Get GT Class
#     gt_class = int(GT[target_row, target_col])
#     if gt_class == 0:
#         print("[INFO] Selected pixel is background (0). Searching for first non-background pixel...")
#         rows, cols = np.where(GT != 0)
#         target_row, target_col = rows[0], cols[0]
#         gt_class = int(GT[target_row, target_col])
    
#     print(f"[INFO] Visualizing Pixel: ({target_row}, {target_col}), GT Class: {gt_class}")

#     # Extract Patch
#     patch_hsi, patch_lidar = get_patch_data(HSI, LiDAR, target_row, target_col, max_hw=padding_size)
    
#     # Convert to Tensor
#     t_hsi = torch.from_numpy(patch_hsi).permute(2, 0, 1).unsqueeze(0).float()   # (1, 144, 7, 7)
#     t_lidar = torch.from_numpy(patch_lidar).permute(2, 0, 1).unsqueeze(0).float() # (1, 21, 7, 7)
    
#     # Concatenate Input (1, 165, 7, 7)
#     input_tensor = torch.cat([t_hsi, t_lidar], dim=1).to(device)

#     # --- 5. Run Grad-CAM ---
#     # Pass reshape_transform to handle SEGLSTM sequence output
#     cam = GradCAM(model=model_wrapper, target_layers=target_layers, reshape_transform=seglstm_reshape_transform)

#     # Target Class (GT Class - 1, because model outputs 0-14)
#     targets = [ClassifierOutputTarget(gt_class - 1)]

#     # Generate Heatmap
#     grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
#     grayscale_cam = grayscale_cam[0, :] # Get first image (7, 7)

#     # --- 6. Plot and Save ---
#     # Create RGB Background (False Color using bands 50, 30, 10)
#     rgb_bg = patch_hsi[:, :, [50, 30, 10]]
#     rgb_bg = (rgb_bg - rgb_bg.min()) / (rgb_bg.max() - rgb_bg.min() + 1e-8)
    
#     # Overlay Heatmap
#     visualization = show_cam_on_image(rgb_bg, grayscale_cam, use_rgb=True)

#     output_dir = '/home/wcy/CODE/tcsvt/code_sources/gradcam_results'
#     if not os.path.exists(output_dir):
#         os.makedirs(output_dir, exist_ok=True) # 如果文件夹不存在，自动创建
#         print(f"[INFO] Created output directory: {output_dir}")

#     save_name = f"SEGLSTM_GradCAM_Class{gt_class}_Row{target_row}_Col{target_col}.png"
#     full_save_path = os.path.join(output_dir, save_name)
#     # ================= 修改结束 =================
    
#     # Plotting using Matplotlib
#     plt.figure(figsize=(15, 5))
    
#     plt.subplot(1, 4, 1)
#     plt.imshow(rgb_bg)
#     plt.title("Original Patch (False Color)")
#     plt.axis('off')

#     plt.subplot(1, 4, 2)
#     plt.imshow(grayscale_cam, cmap='jet')
#     plt.title("SEGLSTM Heatmap (Raw)")
#     plt.axis('off')

#     plt.subplot(1, 4, 3)
#     plt.imshow(visualization)
#     plt.title(f"Overlay (Class {gt_class})")
#     plt.axis('off')

#     # Add Text Info
#     plt.subplot(1, 4, 4)
#     plt.text(0.1, 0.5, f"Class: {gt_class}\nPos: ({target_row}, {target_col})\nLayer: SEGLSTM", fontsize=12)
#     plt.axis('off')

#     plt.tight_layout()
    
#     # 使用绝对路径保存
#     try:
#         plt.savefig(full_save_path, bbox_inches='tight', dpi=300)
#         print(f"[SUCCESS] Result saved to: {full_save_path}")
#     except PermissionError:
#         # 如果还是报错，尝试保存到 /tmp (Linux 系统通常都允许写入这里)
#         tmp_path = os.path.join('/tmp', save_name)
#         plt.savefig(tmp_path, bbox_inches='tight', dpi=300)
#         print(f"[WARNING] Permission denied in project folder. Saved to /tmp instead: {tmp_path}")

# if __name__ == "__main__":
#     run_visualization()


#=========================FULL MAP GRAD-CAM for SEGLSTM Layer in Houston2013_77 Model====================


# -*- coding: utf-8 -*-
import os
# ==========================================
# 0. Critical Configuration for OOM Fix
# ==========================================
# 指定 2号卡（根据你之前的截图，该卡剩余空间充足）
os.environ["CUDA_VISIBLE_DEVICES"] = "2" 
# 开启显存碎片整理功能，防止只有碎片没有大块连续显存导致的报错
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import math
import numpy as np
import torch
import matplotlib.pyplot as plt
import scipy.io as scio
from tqdm import tqdm
import gc # 引入垃圾回收模块

# Grad-CAM library
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# ==========================================
# 1. Import Model Class Only
# ==========================================
try:
    from Houston2013_77 import MFT_Fusion
    print("[INFO] Successfully imported MFT_Fusion model.")
except ImportError as e:
    print(f"[ERROR] Import failed: {e}")
    exit()

# ==========================================
# 2. Local Utils (English Comments)
# ==========================================

def mirror_concatenate(x, max_hw=3):
    """ 
    Local implementation of mirror padding.
    Ensures input matches the training preprocessing.
    """
    height, width = x.shape[:2]
    
    # Top padding
    top_padding = x[1:max_hw + 1][::-1]
    # Bottom padding
    bottom_padding = x[height - max_hw - 1:height - 1][::-1]
    
    def add_horizontal_padding(arr):
        # Left padding
        left_padding = arr[:, 1:max_hw + 1][:, ::-1]
        # Right padding
        right_padding = arr[:, width - max_hw - 1:width - 1][:, ::-1]
        return np.hstack((left_padding, arr, right_padding))

    vertically_padded = np.vstack((top_padding, x, bottom_padding))
    final_padded = add_horizontal_padding(vertically_padded)
    return final_padded

class MultimodalGradCAMWrapper(torch.nn.Module):
    """ 
    Wrapper to handle multi-modal input for Grad-CAM.
    Splits the concatenated tensor back into HSI and LiDAR.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model
        
    def forward(self, input_tensor):
        # Input shape: (B, 165, 7, 7)
        # Split into HSI (144) and LiDAR (21)
        x1 = input_tensor[:, :144, :, :] 
        x2 = input_tensor[:, 144:, :, :] 
        # We only need the final fused output (out3)
        _, _, out_3 = self.model(x1, x2)
        return out_3

def seglstm_reshape_transform(tensor):
    """ 
    Reshapes SEGLSTM sequence output (B, 49, D) back to spatial (B, D, 7, 7).
    Required for visualizing Transformer/LSTM layers in Grad-CAM.
    """
    if isinstance(tensor, tuple): 
        tensor = tensor[0]
        
    # Check if input is sequence (Batch, Sequence, Dim)
    if len(tensor.shape) == 3:
        B, N, D = tensor.shape
        # sqrt(49) = 7
        H = W = int(math.sqrt(N)) 
        # Transpose and Reshape: (B, N, D) -> (B, D, N) -> (B, D, H, W)
        return tensor.transpose(1, 2).reshape(B, D, H, W)
        
    return tensor

def generate_batches(hsi_pad, lidar_pad, batch_size=256, ws=7):
    """ 
    Generator: Sliding window to extract patches for every pixel.
    Yields: 
        batch_data: Numpy array (Batch_Size, 165, 7, 7)
        batch_indices: List of (row, col) coordinates corresponding to the batch.
    """
    # Padding size
    pad = ws // 2
    # Original image dimensions (derived from padded image)
    height = hsi_pad.shape[0]
    width = hsi_pad.shape[1]
    
    # Valid range for center pixels
    orig_h = height - 2 * pad
    orig_w = width - 2 * pad
    
    batch_data = []
    batch_indices = []
    
    # Iterate over every pixel in the original image
    for r in range(orig_h):
        for c in range(orig_w):
            # Slicing from padded image
            # The patch corresponds to window [r : r+ws, c : c+ws]
            # This window is centered at (r, c) relative to original image
            p_hsi = hsi_pad[r : r+ws, c : c+ws, :]
            p_lidar = lidar_pad[r : r+ws, c : c+ws, :]
            
            # Transpose to (C, H, W)
            t_hsi = p_hsi.transpose(2, 0, 1)   # (144, 7, 7)
            t_lidar = p_lidar.transpose(2, 0, 1) # (21, 7, 7)
            
            # Concatenate channels
            t_input = np.concatenate([t_hsi, t_lidar], axis=0) # (165, 7, 7)
            
            batch_data.append(t_input)
            batch_indices.append((r, c))
            
            # Yield batch when full
            if len(batch_data) == batch_size:
                yield np.array(batch_data), batch_indices
                batch_data = []
                batch_indices = []
                
    # Yield remaining data
    if len(batch_data) > 0:
        yield np.array(batch_data), batch_indices

# ==========================================
# 3. Main Execution
# ==========================================

def run_full_map_gradcam():
    # --- Configuration ---
    
    # 自动获取设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running on device: {device}")
    
    # 【核心修改 1】大幅降低 Batch size 以防止显存爆炸
    # 之前是 512，现在改为 32。虽然速度慢一点，但能保证不崩。
    batch_size = 48 
    
    # Paths
    hsi_path = '/home/data/shared_datasets/data7_7/Houston 2013mat/hsi.mat'
    lidar_path = '/home/data/shared_datasets/data7_7/Houston 2013mat/lidar.mat'
    checkpoint_path = '/home/data/wangchaoyang/checkpoint7*7/Houston_2013_detailed.pt'

    # 1. Load and Preprocess Data
    print("[INFO] Loading and preprocessing data...")
    if not os.path.exists(hsi_path):
        print(f"[ERROR] Path not found: {hsi_path}")
        return

    HSI = scio.loadmat(hsi_path)['HSI'].astype(np.float32)
    LiDAR = scio.loadmat(lidar_path)['LiDAR'].astype(np.float32)
    
    # Normalize (Min-Max)
    HSI = (HSI - np.min(HSI)) / (np.max(HSI) - np.min(HSI))
    LiDAR = (LiDAR - np.min(LiDAR)) / (np.max(LiDAR) - np.min(LiDAR))
    
    orig_h, orig_w = HSI.shape[:2]
    
    # Apply Mirror Padding
    ws = 7
    pad_size = 3
    HSI_pad = mirror_concatenate(HSI, max_hw=pad_size)
    LiDAR_pad = mirror_concatenate(LiDAR, max_hw=pad_size)

    # 2. Initialize Model
    print("[INFO] Initializing model...")
    model = MFT_Fusion(in_channels_hsi=144, in_channels_cls=21).to(device)
    
    # Load Weights
    if os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device)
        # Fix for DataParallel 'module.' prefix
        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(new_state_dict, strict=False)
        print("[INFO] Weights loaded.")
    else:
        print("[WARNING] Checkpoint not found, using random weights.")

    model.eval()
    
    # Wrap model
    wrapper = MultimodalGradCAMWrapper(model).to(device)
    wrapper.eval()

    # 3. Lock Target Layer (SEGLSTM Output)
    # Target: Last block of HSI branch in SEGLSTM
    target_layers = [model.SelectiveFusionGate.SEGLSTM.blocks14[-1]]
    
    # Initialize Grad-CAM
    cam = GradCAM(model=wrapper, target_layers=target_layers, reshape_transform=seglstm_reshape_transform)

    # 4. Full Map Loop
    # Initialize empty heatmap container
    full_heatmap = np.zeros((orig_h, orig_w), dtype=np.float32)
    
    total_pixels = orig_h * orig_w
    total_batches = math.ceil(total_pixels / batch_size)
    
    print(f"[INFO] Starting full map Grad-CAM calculation...")
    print(f"[INFO] Image Size: {orig_h}x{orig_w}, Total Batches: {total_batches}")
    print(f"[INFO] Current Batch Size: {batch_size} (Optimized for Stability)")
    
    # Create Generator
    generator = generate_batches(HSI_pad, LiDAR_pad, batch_size=batch_size, ws=ws)
    
    # Process Batches
    for batch_data, indices in tqdm(generator, total=total_batches, unit="batch"):
        # Convert to Tensor
        input_tensor = torch.from_numpy(batch_data).float().to(device)
        
        # Compute Grad-CAM
        # targets=None: visualize the class with the highest score (predicted class)
        grayscale_cam = cam(input_tensor=input_tensor, targets=None) 
        # Output shape: (Batch_Size, 7, 7)
        
        # Aggregation Strategy:
        # Since the model classifies the center pixel based on the 7x7 patch,
        # we take the MEAN activation of the 7x7 heatmap as the intensity for the center pixel.
        batch_activations = grayscale_cam.mean(axis=(1, 2)) # Shape: (Batch_Size, )
        
        # Assign to full heatmap
        for i, (r, c) in enumerate(indices):
            full_heatmap[r, c] = batch_activations[i]

        # 【核心修改 2】强制清理显存，防止 OOM
        # Grad-CAM 计算图非常吃显存，必须手动 delete 并 empty_cache
        del input_tensor
        del grayscale_cam
        del batch_activations
        torch.cuda.empty_cache()
        # gc.collect() # 可选：如果内存（RAM）也紧张可以加上这句

    # 5. Plot and Save
    print("[INFO] Plotting results...")
    
    # Save directory
    save_dir = '/home/wcy/CODE/tcsvt/code_sources/gradcam_results/full_mapp'
    os.makedirs(save_dir, exist_ok=True)
    
    # Plot
    plt.figure(figsize=(12, 6))
    plt.imshow(full_heatmap, cmap='jet')
    plt.colorbar(label='SEGLSTM Activation Intensity')
    plt.title('Whole Image SEGLSTM Grad-CAM')
    plt.axis('off')
    
    png_path = os.path.join(save_dir, 'Houston_FullMap_SEGLSTM_GradCAM.png')
    npy_path = os.path.join(save_dir, 'Houston_FullMap_SEGLSTM_GradCAM.npy')
    
    plt.savefig(png_path, bbox_inches='tight', dpi=300)
    print(f"[SUCCESS] Full map image saved to: {png_path}")
    
    # Save raw data
    np.save(npy_path, full_heatmap)
    print(f"[SUCCESS] Raw heatmap data saved to: {npy_path}")

if __name__ == "__main__":
    run_full_map_gradcam()



#多卡并行
# # -*- coding: utf-8 -*-
# import os
# # 设置所有可见显卡，让子进程能通过编号 0,1,2 访问
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2"
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# import math
# import numpy as np
# import torch
# import matplotlib.pyplot as plt
# import scipy.io as scio
# from tqdm import tqdm
# import torch.multiprocessing as mp  # 引入多进程模块

# # Grad-CAM library
# from pytorch_grad_cam import GradCAM
# from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# # ==========================================
# # 1. Import Model Class Only
# # ==========================================
# try:
#     from Houston2013_77 import MFT_Fusion
#     print("[INFO] Successfully imported MFT_Fusion model.")
# except ImportError as e:
#     print(f"[ERROR] Import failed: {e}")
#     exit()

# # ==========================================
# # 2. Local Utils
# # ==========================================

# def mirror_concatenate(x, max_hw=3):
#     """ Local implementation of mirror padding. """
#     height, width = x.shape[:2]
#     top_padding = x[1:max_hw + 1][::-1]
#     bottom_padding = x[height - max_hw - 1:height - 1][::-1]
    
#     def add_horizontal_padding(arr):
#         left_padding = arr[:, 1:max_hw + 1][:, ::-1]
#         right_padding = arr[:, width - max_hw - 1:width - 1][:, ::-1]
#         return np.hstack((left_padding, arr, right_padding))

#     vertically_padded = np.vstack((top_padding, x, bottom_padding))
#     final_padded = add_horizontal_padding(vertically_padded)
#     return final_padded

# class MultimodalGradCAMWrapper(torch.nn.Module):
#     def __init__(self, model):
#         super().__init__()
#         self.model = model
        
#     def forward(self, input_tensor):
#         x1 = input_tensor[:, :144, :, :] 
#         x2 = input_tensor[:, 144:, :, :] 
#         _, _, out_3 = self.model(x1, x2)
#         return out_3

# def seglstm_reshape_transform(tensor):
#     if isinstance(tensor, tuple): 
#         tensor = tensor[0]
#     if len(tensor.shape) == 3:
#         B, N, D = tensor.shape
#         H = W = int(math.sqrt(N)) 
#         return tensor.transpose(1, 2).reshape(B, D, H, W)
#     return tensor

# # ==========================================
# # 3. Parallel Worker & Generator
# # ==========================================

# # 修改后的生成器：接收指定的坐标列表，而不是自己循环全图
# def generate_batches_from_list(hsi_pad, lidar_pad, pixel_coords, batch_size=48, ws=7):
#     """
#     Generator that yields batches from a specific list of (row, col) coordinates.
#     """
#     pad = ws // 2
#     batch_data = []
#     batch_indices = []
    
#     for (r, c) in pixel_coords:
#         # Patch extraction logic (same as before)
#         # Note: r, c are in original image coordinates
#         # So we slice [r : r+ws] from the padded image
#         p_hsi = hsi_pad[r : r+ws, c : c+ws, :]
#         p_lidar = lidar_pad[r : r+ws, c : c+ws, :]
        
#         t_hsi = p_hsi.transpose(2, 0, 1)
#         t_lidar = p_lidar.transpose(2, 0, 1)
#         t_input = np.concatenate([t_hsi, t_lidar], axis=0)
        
#         batch_data.append(t_input)
#         batch_indices.append((r, c))
        
#         if len(batch_data) == batch_size:
#             yield np.array(batch_data), batch_indices
#             batch_data = []
#             batch_indices = []
            
#     if len(batch_data) > 0:
#         yield np.array(batch_data), batch_indices

# # 子进程执行函数：负责在一个 GPU 上计算分配给它的那部分像素
# def worker_process(gpu_id, subset_coords, hsi_pad, lidar_pad, orig_h, orig_w, checkpoint_path, return_dict):
#     """
#     Worker function to run on a specific GPU.
#     """
#     try:
#         # 1. 设置设备
#         device = torch.device(f"cuda:{gpu_id}")
#         print(f"[Worker {gpu_id}] Initializing on {device}...")

#         # 2. 初始化模型 (每个进程独立一份)
#         model = MFT_Fusion(in_channels_hsi=144, in_channels_cls=21).to(device)
        
#         if os.path.exists(checkpoint_path):
#             state_dict = torch.load(checkpoint_path, map_location=device)
#             new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
#             model.load_state_dict(new_state_dict, strict=False)
#         else:
#             print(f"[Worker {gpu_id}] Checkpoint not found!")
#             return

#         model.eval()
#         wrapper = MultimodalGradCAMWrapper(model).to(device)
#         wrapper.eval()
        
#         target_layers = [model.SelectiveFusionGate.SEGLSTM.blocks14[-1]]
#         cam = GradCAM(model=wrapper, target_layers=target_layers, reshape_transform=seglstm_reshape_transform)

#         # 3. 初始化本地结果热力图 (全零)
#         local_heatmap = np.zeros((orig_h, orig_w), dtype=np.float32)
        
#         # 4. 批处理参数
#         batch_size = 48 # 保持稳定的 Batch Size
#         total_batches = math.ceil(len(subset_coords) / batch_size)
        
#         # 5. 运行推理循环
#         generator = generate_batches_from_list(hsi_pad, lidar_pad, subset_coords, batch_size=batch_size, ws=7)
        
#         # 使用 tqdm 显示该显卡的进度
#         desc = f"GPU {gpu_id}"
#         for batch_data, indices in tqdm(generator, total=total_batches, desc=desc, position=gpu_id):
#             input_tensor = torch.from_numpy(batch_data).float().to(device)
            
#             grayscale_cam = cam(input_tensor=input_tensor, targets=None)
#             batch_activations = grayscale_cam.mean(axis=(1, 2))
            
#             # 填充本地热力图
#             for i, (r, c) in enumerate(indices):
#                 local_heatmap[r, c] = batch_activations[i]

#             # 显存清理
#             del input_tensor, grayscale_cam, batch_activations
#             torch.cuda.empty_cache()
            
#         # 6. 将结果存入共享字典
#         # CPU 内存一般足够存几个 float32 的图，不用担心
#         return_dict[gpu_id] = local_heatmap
#         print(f"[Worker {gpu_id}] Finished.")
        
#     except Exception as e:
#         print(f"[Worker {gpu_id}] Error: {e}")
#         return_dict[gpu_id] = None

# # ==========================================
# # 4. Main Execution
# # ==========================================

# def run_parallel_gradcam():
#     # 必须在 Main 中设置启动方式为 spawn 或 fork (Linux下 fork 是默认且高效的)
#     mp.set_start_method('spawn', force=True) 

#     # Paths
#     hsi_path = '/home/data/shared_datasets/data7_7/Houston 2013mat/hsi.mat'
#     lidar_path = '/home/data/shared_datasets/data7_7/Houston 2013mat/lidar.mat'
#     checkpoint_path = '/home/data/wangchaoyang/checkpoint7*7/Houston_2013_detailed.pt'

#     # 1. Load Data (只在主进程加载一次)
#     print("[INFO] Loading and preprocessing data in Main Process...")
#     if not os.path.exists(hsi_path):
#         print(f"[ERROR] Path not found: {hsi_path}")
#         return

#     HSI = scio.loadmat(hsi_path)['HSI'].astype(np.float32)
#     LiDAR = scio.loadmat(lidar_path)['LiDAR'].astype(np.float32)
    
#     # Normalize
#     HSI = (HSI - np.min(HSI)) / (np.max(HSI) - np.min(HSI))
#     LiDAR = (LiDAR - np.min(LiDAR)) / (np.max(LiDAR) - np.min(LiDAR))
    
#     orig_h, orig_w = HSI.shape[:2]
    
#     # Mirror Padding
#     ws = 7
#     pad_size = 3
#     HSI_pad = mirror_concatenate(HSI, max_hw=pad_size)
#     LiDAR_pad = mirror_concatenate(LiDAR, max_hw=pad_size)

#     # 2. 准备并行任务
#     # 生成所有像素坐标列表
#     all_coords = [(r, c) for r in range(orig_h) for c in range(orig_w)]
#     total_pixels = len(all_coords)
    
#     # 指定使用的 GPU ID
#     gpu_ids = [0, 1, 2] 
#     num_gpus = len(gpu_ids)
    
#     print(f"[INFO] Splitting {total_pixels} pixels across {num_gpus} GPUs: {gpu_ids}")
    
#     # 切分数据：每个 GPU 分一段
#     chunk_size = math.ceil(total_pixels / num_gpus)
#     chunks = [all_coords[i:i + chunk_size] for i in range(0, total_pixels, chunk_size)]
    
#     # 共享字典，用于回收结果
#     manager = mp.Manager()
#     return_dict = manager.dict()
    
#     processes = []
    
#     # 3. 启动多进程
#     for i, gpu_id in enumerate(gpu_ids):
#         # 如果数据不够分（例如测试小图时），跳过
#         if i >= len(chunks): break 
            
#         p = mp.Process(target=worker_process, args=(
#             gpu_id, 
#             chunks[i], 
#             HSI_pad, 
#             LiDAR_pad, 
#             orig_h, 
#             orig_w, 
#             checkpoint_path, 
#             return_dict
#         ))
#         p.start()
#         processes.append(p)
    
#     # 4. 等待所有进程结束
#     for p in processes:
#         p.join()
        
#     # 5. 合并结果
#     print("[INFO] Aggregating results from all GPUs...")
#     final_heatmap = np.zeros((orig_h, orig_w), dtype=np.float32)
    
#     success_count = 0
#     for gpu_id in gpu_ids:
#         if gpu_id in return_dict and return_dict[gpu_id] is not None:
#             # 直接相加 (因为每个进程处理的区域互不重叠，其余区域为0)
#             final_heatmap += return_dict[gpu_id]
#             success_count += 1
#         else:
#             print(f"[ERROR] Worker {gpu_id} failed to return results.")
            
#     if success_count == 0:
#         print("[ERROR] All workers failed.")
#         return

#     # 6. Plot and Save
#     print("[INFO] Plotting results...")
#     save_dir = '/home/wcy/CODE/tcsvt/code_sources/gradcam_results/full_map'
#     os.makedirs(save_dir, exist_ok=True)
    
#     plt.figure(figsize=(12, 6))
#     plt.imshow(final_heatmap, cmap='jet')
#     plt.colorbar(label='SEGLSTM Activation Intensity')
#     plt.title('Whole Image SEGLSTM Grad-CAM (Multi-GPU)')
#     plt.axis('off')
    
#     png_path = os.path.join(save_dir, 'Houston_FullMap_SEGLSTM_GradCAM_MultiGPU.png')
#     npy_path = os.path.join(save_dir, 'Houston_FullMap_SEGLSTM_GradCAM_MultiGPU.npy')
    
#     plt.savefig(png_path, bbox_inches='tight', dpi=300)
#     print(f"[SUCCESS] Image saved to: {png_path}")
    
#     np.save(npy_path, final_heatmap)
#     print(f"[SUCCESS] Raw data saved to: {npy_path}")

# if __name__ == "__main__":
#     # Windows系统需要这行，Linux加上也无妨
#     try:
#         mp.set_start_method('spawn', force=True)
#     except RuntimeError:
#         pass
#     run_parallel_gradcam()