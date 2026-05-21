# -*- coding: utf-8 -*-
import os
# Specify GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import torch.nn.functional as F
import scipy.io as scio
from tqdm import tqdm
import math
import matplotlib.pyplot as plt
from PIL import Image

# Import Grad-CAM
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# Import your model (assuming LSTM_NEW.py is in the same directory or python path)
try:
    from models.LSTM_NEW import MFT_Fusion
    print("[INFO] Successfully imported MFT_Fusion model.")
except ImportError as e:
    print(f"[ERROR] Import failed: {e}")
    exit()

# ==========================================
# 1. Core Utils and Wrapper
# ==========================================

class MultimodalGradCAMWrapper(torch.nn.Module):
    """
    Wrapper: Splits the (B, C1+C2, H, W) input and feeds it to MFT_Fusion,
    and performs average pooling on the output in the spatial dimension so Grad-CAM can treat it as a classification task.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model
        
    def forward(self, input_tensor):
        # input_tensor: (B, 64+2, 32, 32)
        # Split into HSI (64) and LiDAR (2) - MUUFL Dataset
        x1 = input_tensor[:, :64, :, :] 
        x2 = input_tensor[:, 64:, :, :] 
        
        # MFT_Fusion returns out_1, out_2, out_3
        # We only focus on the final fused output out_3: (B, num_classes, 32, 32)
        _, _, out_3 = self.model(x1, x2)
        
        # [Critical Modification]
        # Because Grad-CAM's ClassifierOutputTarget expects an output of (B, num_classes),
        # whereas here it is a segmentation task output (B, num_classes, H, W).
        # We average over the H, W dimensions, meaning we ask: "What features cause this 32x32 patch to be classified as a certain class globally?"
        return out_3.mean(dim=(2, 3))

def seglstm_reshape_transform(tensor):
    """
    Process SegLSTM's Transformer/Mamba output to adapt it for Grad-CAM visualization.
    """
    if isinstance(tensor, tuple): 
        tensor = tensor[0]
        
    # If in (Batch, Sequence, Dim) format
    if len(tensor.shape) == 3:
        B, N, D = tensor.shape
        # For 32x32 input, patch_size=4, Sequence length might differ, calculate H, W dynamically
        H = W = int(math.sqrt(N)) 
        # (B, N, D) -> (B, D, N) -> (B, D, H, W)
        return tensor.transpose(1, 2).reshape(B, D, H, W)
        
    return tensor

def nor(img):
    """
    Simple normalization function, replacing models.crop.nor
    """
    return (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-8)

def get_muufl_data():
    """
    Load and preprocess MUUFL dataset, logic references vision.txt
    """
    print("[INFO] Loading MUUFL dataset...")
    # Please ensure the path is correct
    hsi_path = '/home/data2/cmx/HSI_LIDAR/data_begin/MUFFL/hsi.mat'
    lidar_path = '/home/data2/cmx/HSI_LIDAR/data_begin/MUFFL/lidar.mat'
    
    img1 = scio.loadmat(hsi_path)['HSI']    # (325, 220, 64)
    img2 = scio.loadmat(lidar_path)['lidar'] # (325, 220, 2)
    
    # ================= 添加的打印语句 =================
    print(f"[INFO] Original HSI Shape: {img1.shape}")
    print(f"[INFO] Original LiDAR Shape: {img2.shape}")
    # =================================================
    
    crop_size = 32

    # HSI Normalization and Padding
    if len(img1.shape) == 2:
        img1 = np.pad(nor(img1), (crop_size // 2, crop_size // 2), constant_values=0)[..., None]
    else:
        img1 = np.stack([np.pad(nor(img1[..., i]), (crop_size // 2, crop_size // 2), constant_values=0)
                         for i in range(img1.shape[-1])], axis=-1)
    
    # LiDAR Normalization and Padding
    if len(img2.shape) == 2:
        img2 = np.pad(nor(img2), (crop_size // 2, crop_size // 2), constant_values=0)[..., None]
    else:
        img2 = np.stack([np.pad(nor(img2[..., i]), (crop_size // 2, crop_size // 2), constant_values=0)
                         for i in range(img2.shape[-1])], axis=-1)
                         
    return img1, img2

# ==========================================
# 2. Main Execution Logic
# ==========================================

def run_muufl_gradcam():
    # Configuration Parameters
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    crop_size = 32
    num_classes = 11 # Number of classes in MUUFL
    
    # Model checkpoint path
    checkpoint_path = '/home/data/wangchaoyang/checkpoint32*32/drawing_weight_path/MUUFL.pt'
    
    # 1. Initialize model
    print("[INFO] Initializing model for MUUFL...")
    # Parameters reference vision.txt and TRAIN.py
    model = MFT_Fusion(
        in_dim1=64,             # MUUFL HSI channels
        in_dim2=2,              # MUUFL LiDAR channels
        out_dim=num_classes, 
        input_shape1=(64, 32, 32), 
        input_shape2=(2, 32, 32),
        embed_dim=32, 
        patch_size=4,           # 4 in vision.txt
        stride=1
    ).to(device)

    # 2. Load weights
    if os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device)
        # Handle possible DataParallel prefix
        if 'model_dict' in state_dict: state_dict = state_dict['model_dict'] # Compatible with some save formats
        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(new_state_dict, strict=False)
        print("[INFO] Weights loaded successfully.")
    else:
        print(f"[ERROR] Checkpoint not found: {checkpoint_path}")
        return

    model.eval()
    
    # 3. Wrap model to adapt for Grad-CAM
    wrapper = MultimodalGradCAMWrapper(model).to(device)
    wrapper.eval()
    
    # Lock target layer: The last SEGLSTM Block in the MUUFL model architecture
    target_layers = [model.SelectiveFusionGate.SEGLSTM.blocks14[-1]]
    
    # Initialize Grad-CAM
    cam = GradCAM(model=wrapper, target_layers=target_layers, reshape_transform=seglstm_reshape_transform)

    # 4. Prepare data
    hsi, lidar = get_muufl_data()
    
    # Calculate size after Padding (refer to vision.txt)
    pad_x = crop_size - hsi.shape[0] % crop_size
    pad_y = crop_size - hsi.shape[1] % crop_size
    x_len = hsi.shape[0] + pad_x % crop_size
    y_len = hsi.shape[1] + pad_y % crop_size

    hsi_pad = np.zeros(shape=(x_len, y_len, 64))
    hsi_pad[pad_x % crop_size:, pad_y % crop_size:] = hsi
    
    lidar_pad = np.zeros(shape=(x_len, y_len, 2))
    lidar_pad[pad_x % crop_size:, pad_y % crop_size:] = lidar

    # Initialize full map heatmap container
    # Note: The final heatmap size matches the padded image, cropped at the end
    full_heatmap = np.zeros((x_len, y_len), dtype=np.float32)

    print(f"[INFO] Processing image with sliding window (Size: {crop_size}x{crop_size})...")
    
    # 5. Sliding window processing (logic references vision.txt)
    # Use range step = crop_size, i.e., non-overlapping or only edge overlapping
    steps_x = range(crop_size // 2, x_len - crop_size // 2 + 1, crop_size) # <--- 这里的 crop_size 是横向步长
    steps_y = range(crop_size // 2, y_len - crop_size // 2 + 1, crop_size) # <--- 这里的 crop_size 是纵向步长
    
    total_steps = len(list(steps_x)) * len(list(steps_y))
    pbar = tqdm(total=total_steps)

    for i in range(crop_size // 2, x_len - crop_size // 2 + 1, crop_size):
        for j in range(crop_size // 2, y_len - crop_size // 2 + 1, crop_size):
            # Slice
            c_hsi = hsi_pad[i - crop_size // 2: i + crop_size // 2, j - crop_size // 2: j + crop_size // 2]
            c_lidar = lidar_pad[i - crop_size // 2: i + crop_size // 2, j - crop_size // 2: j + crop_size // 2]

            # Convert to Tensor: (32, 32, C) -> (C, 32, 32)
            t_hsi = torch.from_numpy(c_hsi.transpose(2, 0, 1)).float().unsqueeze(0).to(device)
            t_lidar = torch.from_numpy(c_lidar.transpose(2, 0, 1)).float().unsqueeze(0).to(device)
            
            # Concatenate input (B, 66, 32, 32)
            input_tensor = torch.cat([t_hsi, t_lidar], dim=1)
            
            # Perform inference once to get the predicted class with the highest probability for this Patch, used as the target class for Grad-CAM
            with torch.no_grad():
                out = wrapper(input_tensor) # (B, num_classes)
                pred_class = out.argmax(dim=1).item()
            
            # Set Target
            targets = [ClassifierOutputTarget(pred_class)]
            
            # Compute Grad-CAM
            # Output (1, 32, 32)
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
            
            # Fill the 32x32 heatmap back into the large map
            # vision.txt fills in classification results, here we fill in heatmap intensity
            full_heatmap[i - crop_size // 2: i + crop_size // 2, j - crop_size // 2: j + crop_size // 2] = grayscale_cam[0, :]
            
            pbar.update(1)
            
            # Memory cleanup
            del input_tensor, grayscale_cam, t_hsi, t_lidar
            torch.cuda.empty_cache()

    pbar.close()

    # 6. Post-processing and saving
    # Crop the Padding part
    final_heatmap = full_heatmap[pad_x % crop_size:, pad_y % crop_size:]
    
    # Crop to original data size (vision.txt logic: crop_size // 2 : -crop_size // 2)
    # vision.txt visualization removed edges, we remove them here too for alignment
    start_cut = crop_size // 2
    end_cut = -crop_size // 2 if crop_size // 2 != 0 else None
    if end_cut:
        final_heatmap = final_heatmap[start_cut:end_cut, start_cut:end_cut]
    else:
        final_heatmap = final_heatmap[start_cut:, start_cut:]

    print("[INFO] Saving results...")
    save_dir = '/home/wcy/CODE/tcsvt/code_main/result/vision/Grad-CAM/MUUFL'
    os.makedirs(save_dir, exist_ok=True)
    
    png_path = os.path.join(save_dir, 'GradCAM_MUUFL_FullMap.png')
    npy_path = os.path.join(save_dir, 'GradCAM_MUUFL_FullMap.npy')

    # Plotting
    plt.figure(figsize=(10, 10))
    plt.imshow(final_heatmap, cmap='jet')
    plt.colorbar(label='Activation Intensity')
    plt.title('MUUFL Whole Image Grad-CAM')
    plt.axis('off')
    
    plt.savefig(png_path, bbox_inches='tight', dpi=300)
    np.save(npy_path, final_heatmap)
    
    print(f"[SUCCESS] Image saved to: {png_path}")
    print(f"[SUCCESS] Raw data saved to: {npy_path}")

if __name__ == "__main__":
    run_muufl_gradcam()