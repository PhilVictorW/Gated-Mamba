#-*- coding: utf-8 -*-
# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D
# import numpy as np
# from matplotlib import cm
# import matplotlib.patches as mpatches
# import os  # [Fix 1] Import os to handle paths

# # ==========================================
# # 1. Data Preparation
# # ==========================================
# models_data = {
#     "coupled CNN": [[94.37, 94.99, 93.88], [91.39, 63.61, 87.56], [93.65, 81.22, 91.59]],
#     "CCR-Net":     [[93.15, 93.16, 92.56], [86.47, 59.35, 80.63], [91.50, 78.08, 88.74]],
#     "LSAF":        [[90.51, 92.13, 89.69], [90.13, 54.84, 85.45], [93.70, 83.20, 91.68]],
#     "HCT":         [[91.15, 92.28, 90.40], [90.90, 65.24, 86.83], [92.95, 80.50, 90.69]],
#     "MHST":        [[93.81, 94.19, 93.28], [87.47, 61.66, 82.17], [92.43, 83.17, 89.92]],
#     "SSEFT":       [[86.33, 86.41, 85.18], [84.42, 56.59, 77.74], [91.17, 80.41, 88.32]],
#     "ExViT":       [[91.40, 92.60, 90.66], [88.28, 62.52, 83.28], [94.37, 83.37, 92.54]],
#     "DSHF":        [[89.01, 90.52, 88.06], [89.81, 52.68, 84.93], [88.65, 63.11, 85.15]],
#     "Gated-Mamba": [[97.65, 97.66, 97.48], [97.44, 88.42, 93.42], [95.37, 90.18, 94.87]]
# }

# # ==========================================
# # 2. Plot Setup
# # ==========================================
# fig = plt.figure(figsize=(14, 10), dpi=120)
# ax = fig.add_subplot(111, projection='3d')

# # Set background to white (transparent)
# ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
# ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
# ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))

# # ==========================================
# # 3. Plotting Manifold Surfaces
# # ==========================================
# legend_handles = []

# for name, points in models_data.items():
#     points = np.array(points)
#     X = points[:, 0]
#     Y = points[:, 1]
#     Z = points[:, 2]
    
#     if name == "Gated-Mamba":
#         # Highlight style
#         surf = ax.plot_trisurf(X, Y, Z, color='#FF3333', alpha=0.85, 
#                                edgecolor='#800000', linewidth=1.5, antialiased=True, zorder=10)
#         patch = mpatches.Patch(color='#FF3333', label=f"{name} (Proposed)")
#         legend_handles.append(patch)
        
#         # Highlight annotation
#         max_idx = np.argmax(Z)
#         ax.text(X[max_idx], Y[max_idx], Z[max_idx]+0.5, "Highest Manifold", 
#                 color='red', fontsize=10, weight='bold')
        
#     else:
#         # Contrast style
#         color_val = cm.viridis(np.random.rand() * 0.5) 
#         surf = ax.plot_trisurf(X, Y, Z, color=color_val, alpha=0.2, 
#                                edgecolor='gray', linewidth=0.5, antialiased=True, zorder=1)
#         patch = mpatches.Patch(color=color_val, alpha=0.4, label=name)
#         legend_handles.insert(0, patch)

# # ==========================================
# # 4. Axes & View Adjustment
# # ==========================================
# ax.set_xlabel(r'Overall Accuracy (OA %)', fontsize=12, labelpad=10)
# ax.set_ylabel(r'Average Accuracy (AA %)', fontsize=12, labelpad=10)
# ax.set_zlabel(r'Kappa Coefficient ($\times$100)', fontsize=12, labelpad=10)

# ax.view_init(elev=20, azim=-50)

# plt.title('Performance Manifold Visualization: Gated-Mamba vs. SOTA Methods', 
#           fontsize=16, fontweight='bold', y=0.95)

# plt.legend(handles=legend_handles, loc='upper left', bbox_to_anchor=(0, 0.8), 
#            fontsize=10, title="Methods", frameon=True, shadow=True)

# plt.tight_layout()

# # ==========================================
# # [Fix 2] Robust Save Path Logic
# # ==========================================
# # Determine the directory where this script is located
# script_dir = os.path.dirname(os.path.abspath(__file__))
# # Construct the full path for the output image
# save_path = os.path.join(script_dir, 'manifold_plot.png')

# print(f"Saving plot to: {save_path}")
# plt.savefig(save_path, dpi=300, bbox_inches='tight')
# print("Plot saved successfully.")


# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D
# import numpy as np
# import matplotlib.patches as mpatches
# import os

# # ==========================================
# # 0. Global Font Configuration (新增：全局字体设置)
# # ==========================================
# config = {
#     "font.family": 'serif',
#     "font.serif": ['Times New Roman'],  # 设置为新罗马字体
#     "font.size": 10,                    # 全局基础字体大小设为10号
#     "axes.unicode_minus": False,
#     "mathtext.fontset": "stix"          # 使公式符号（如 Kappa）匹配 Times 风格
# }
# plt.rcParams.update(config)

# # ==========================================
# # 1. Data Preparation
# # ==========================================
# models_data = {
#     "coupled CNN": [[94.37, 94.99, 93.88], [91.39, 63.61, 87.56], [93.65, 81.22, 91.59]],
#     "CCR-Net":     [[93.15, 93.16, 92.56], [86.47, 59.35, 80.63], [91.50, 78.08, 88.74]],
#     "LSAF":        [[90.51, 92.13, 89.69], [90.13, 54.84, 85.45], [93.70, 83.20, 91.68]],
#     "HCT":         [[91.15, 92.28, 90.40], [90.90, 65.24, 86.83], [92.95, 80.50, 90.69]],
#     "MHST":        [[93.81, 94.19, 93.28], [87.47, 61.66, 82.17], [92.43, 83.17, 89.92]],
#     "SSEFT":       [[86.33, 86.41, 85.18], [84.42, 56.59, 77.74], [91.17, 80.41, 88.32]],
#     "ExViT":       [[91.40, 92.60, 90.66], [88.28, 62.52, 83.28], [94.37, 83.37, 92.54]],
#     "DSHF":        [[89.01, 90.52, 88.06], [89.81, 52.68, 84.93], [88.65, 63.11, 85.15]],
#     "Ablation A":  [[94.59, 95.05, 93.98], [92.31, 84.99, 88.89], [90.69, 79.48, 87.29]],
#     "Ablation B":  [[91.89, 90.91, 94.08], [91.40, 84.91, 91.65], [90.42, 75.34, 87.35]],
#     "Ablation C":  [[93.78, 95.83, 93.94], [92.06, 84.48, 91.72], [89.33, 76.95, 85.92]],
#     "Gated-Mamba": [[97.65, 97.66, 97.48], [97.44, 88.42, 93.42], [95.37, 90.18, 94.87]]
# }

# # ==========================================
# # 2. Define Color Palette
# # ==========================================
# color_map = {
#     "coupled CNN": "#6E5B45", 
#     "CCR-Net":     "#443C34", 
#     "LSAF":        "#959595", 
#     "SSEFT":       "#D49348", 
#     "ExViT":       "#E1C761", 
#     "HCT":         "#9467BD", 
#     "MHST":        "#8C564B", 
#     "DSHF":        "#BCBD22", 
#     "Ablation A":  "#DD8452",
#     "Ablation B":  "#C46031",
#     "Ablation C":  "#B7952B",
#     "Gated-Mamba": "#9CC55A"
# }

# # ==========================================
# # 3. Plot Setup
# # ==========================================
# fig = plt.figure(figsize=(20, 8), dpi=150)
# ax1 = fig.add_subplot(1, 2, 1, projection='3d')
# ax2 = fig.add_subplot(1, 2, 2, projection='3d')
# axes_list = [ax1, ax2]

# for ax in axes_list:
#     ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
#     ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
#     ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))

# # ==========================================
# # 4. Plotting Logic
# # ==========================================
# legend_handles = []

# for name, points in models_data.items():
#     points = np.array(points)
#     X = points[:, 0]
#     Y = points[:, 1]
#     Z = points[:, 2]
    
#     current_color = color_map.get(name, "#333333") 
    
#     for ax in axes_list:
#         if name == "Gated-Mamba":
#             # Highlight Gated-Mamba
#             ax.plot_trisurf(X, Y, Z, color=current_color, alpha=0.9, 
#                             edgecolor='#3D5216', linewidth=1.5, antialiased=True, zorder=10)
#         else:
#             # Standard style for others
#             ax.plot_trisurf(X, Y, Z, color=current_color, alpha=0.4, 
#                             edgecolor=current_color, linewidth=0.5, antialiased=True, zorder=1)

#     patch = mpatches.Patch(color=current_color, label=name if name != "Gated-Mamba" else "Gated-Mamba (Proposed)")
#     legend_handles.append(patch)

# # ==========================================
# # 5. Adjust Legend Order
# # ==========================================
# gm_handle = next((h for h in legend_handles if "Gated-Mamba" in h.get_label()), None)
# if gm_handle:
#     legend_handles.remove(gm_handle)
#     legend_handles.append(gm_handle)

# # ==========================================
# # 6. View & Annotation 
# # ==========================================
# gm_data = np.array(models_data["Gated-Mamba"])
# max_idx = np.argmax(gm_data[:, 2]) 
# # 将此处的文本也调整为 10 号
# ax2.text(gm_data[max_idx, 0], gm_data[max_idx, 1], gm_data[max_idx, 2]+1.5, 
#          "Highest Manifold\n(Gated-Mamba)", color=color_map["Gated-Mamba"], 
#          fontsize=10, weight='bold')

# for ax in axes_list:
#     # 坐标轴标签，已调整为 10 号 (默认即为 rcParams 的设置，这里显式强调)
#     ax.set_xlabel('OA (%)', fontsize=10, labelpad=10)
#     ax.set_ylabel('AA (%)', fontsize=10, labelpad=10)
#     ax.set_zlabel(r'Kappa ($\times$100)', fontsize=10, labelpad=10)

# ax1.view_init(elev=20, azim=-45)  
# ax2.view_init(elev=20, azim=-120) 

# # 主标题通常需要大一点以示区分，如果论文不需要标题可以直接注释掉
# plt.suptitle("Multi-Model Manifold Comparison: Visualizing Gated-Mamba's Dominance", 
#              fontsize=14, fontweight='bold', y=0.95)

# # 图例字体调整为 10 号
# plt.legend(handles=legend_handles, loc='center left', bbox_to_anchor=(1.05, 0.5), 
#            fontsize=10, title_fontsize=10, title="Methods & Ablation", frameon=True, shadow=True)

# plt.tight_layout()

# # ==========================================
# # 7. Save Image
# # ==========================================
# script_dir = os.path.dirname(os.path.abspath(__file__))
# save_path = os.path.join(script_dir, 'manifold_finally_ablation_times10.png')

# print(f"Saving plot to: {save_path}")
# plt.savefig(save_path, dpi=300, bbox_inches='tight')
# print("Plot saved successfully.")

# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D
# import numpy as np
# import matplotlib.patches as mpatches
# import os

# # ==========================================
# # 1. Data Preparation (保持不变)
# # ==========================================
# models_data = {
#     "coupled CNN": [[94.37, 94.99, 93.88], [91.39, 63.61, 87.56], [93.65, 81.22, 91.59]],
#     "CCR-Net":     [[93.15, 93.16, 92.56], [86.47, 59.35, 80.63], [91.50, 78.08, 88.74]],
#     "LSAF":        [[90.51, 92.13, 89.69], [90.13, 54.84, 85.45], [93.70, 83.20, 91.68]],
#     "HCT":         [[91.15, 92.28, 90.40], [90.90, 65.24, 86.83], [92.95, 80.50, 90.69]],
#     "MHST":        [[93.81, 94.19, 93.28], [87.47, 61.66, 82.17], [92.43, 83.17, 89.92]],
#     "SSEFT":       [[86.33, 86.41, 85.18], [84.42, 56.59, 77.74], [91.17, 80.41, 88.32]],
#     "ExViT":       [[91.40, 92.60, 90.66], [88.28, 62.52, 83.28], [94.37, 83.37, 92.54]],
#     "DSHF":        [[89.01, 90.52, 88.06], [89.81, 52.68, 84.93], [88.65, 63.11, 85.15]],
#     "Gated-Mamba": [[97.65, 97.66, 97.48], [97.44, 88.42, 93.42], [95.37, 90.18, 94.87]]
# }

# # ==========================================
# # 2. Define Color Palette (现有模型颜色保持不变)
# # ==========================================
# color_map = {
#     "coupled CNN": "#6E5B45", 
#     "CCR-Net":     "#443C34", 
#     "LSAF":        "#959595", 
#     "SSEFT":       "#D49348", 
#     "ExViT":       "#E1C761", 
#     "Gated-Mamba": "#9CC55A", 
#     "HCT":         "#9467BD", 
#     "MHST":        "#8C564B", 
#     "DSHF":        "#BCBD22", 
# }

# # ==========================================
# # 3. Plot Setup (保持不变)
# # ==========================================
# fig = plt.figure(figsize=(20, 8), dpi=150)
# ax1 = fig.add_subplot(1, 2, 1, projection='3d')
# ax2 = fig.add_subplot(1, 2, 2, projection='3d')
# axes_list = [ax1, ax2]

# for ax in axes_list:
#     ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
#     ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
#     ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))

# # ==========================================
# # 4. Plotting Logic (保持不变)
# # ==========================================
# legend_handles = []

# for name, points in models_data.items():
#     points = np.array(points)
#     X = points[:, 0]
#     Y = points[:, 1]
#     Z = points[:, 2]
    
#     current_color = color_map.get(name, "#333333") 
    
#     for ax in axes_list:
#         if name == "Gated-Mamba":
#             # Highlight Gated-Mamba
#             ax.plot_trisurf(X, Y, Z, color=current_color, alpha=0.9, 
#                             edgecolor='#3D5216', linewidth=1.5, antialiased=True, zorder=10)
#         else:
#             # Standard style for others
#             ax.plot_trisurf(X, Y, Z, color=current_color, alpha=0.4, 
#                             edgecolor=current_color, linewidth=0.5, antialiased=True, zorder=1)

#     patch = mpatches.Patch(color=current_color, label=name if name != "Gated-Mamba" else "Gated-Mamba (Proposed)")
#     legend_handles.append(patch)

# # ==========================================
# # 5. Add Ablation Legend Items (新增部分)
# # ==========================================
# # 根据清晰截图提取的颜色值
# ablation_colors = {
#     "A (ABLATION)": "#DD8452",  # 截图中的橙色
#     "B (ABLATION)": "#C46031",  # 截图中的红褐色
#     "C (ABLATION)": "#B7952B"   # 截图中的土黄/金色
# }

# # 将 Ablation 条目添加到图例列表中
# # 这里我们直接创建 Patch 对象，因为它们没有对应的 3D 数据点
# for label, color in ablation_colors.items():
#     patch = mpatches.Patch(color=color, label=label)
#     legend_handles.append(patch)

# # 调整图例顺序：将 Gated-Mamba 移到列表的最后（或者 Ablation 之后），以突出显示
# gm_handle = next((h for h in legend_handles if "Gated-Mamba" in h.get_label()), None)
# if gm_handle:
#     legend_handles.remove(gm_handle)
#     legend_handles.append(gm_handle)

# # ==========================================
# # 6. View & Annotation (保持不变)
# # ==========================================
# gm_data = np.array(models_data["Gated-Mamba"])
# max_idx = np.argmax(gm_data[:, 2]) 
# ax2.text(gm_data[max_idx, 0], gm_data[max_idx, 1], gm_data[max_idx, 2]+1.5, 
#          "Highest Manifold\n(Gated-Mamba)", color=color_map["Gated-Mamba"], 
#          fontsize=11, weight='bold')

# for ax in axes_list:
#     ax.set_xlabel(r'OA (%)', fontsize=12, labelpad=10)
#     ax.set_ylabel(r'AA (%)', fontsize=12, labelpad=10)
#     ax.set_zlabel(r'Kappa ($\times$100)', fontsize=12, labelpad=10)

# ax1.view_init(elev=20, azim=-45)  
# ax2.view_init(elev=20, azim=-120) 

# plt.suptitle("Multi-Model Manifold Comparison: Visualizing Gated-Mamba's Dominance", 
#              fontsize=18, fontweight='bold', y=0.95)

# # 增加 bbox_to_anchor 的高度，以容纳更多的图例项
# plt.legend(handles=legend_handles, loc='center left', bbox_to_anchor=(1.05, 0.5), 
#            fontsize=12, title="Methods & Ablation", frameon=True, shadow=True)

# plt.tight_layout()

# # ==========================================
# # 7. Save Image
# # ==========================================
# script_dir = os.path.dirname(os.path.abspath(__file__))
# save_path = os.path.join(script_dir, 'manifold_final_ablation.png')

# print(f"Saving plot to: {save_path}")
# plt.savefig(save_path, dpi=300, bbox_inches='tight')
# print("Plot saved successfully.")




# # -*- coding: utf-8 -*-
# import numpy as np
# import matplotlib.pyplot as plt
# import os
# from mpl_toolkits.mplot3d import Axes3D
# from scipy.interpolate import griddata
# import matplotlib.patches as mpatches

# # ==========================================
# # 1. Data Preparation
# # ==========================================
# method_names = [
#     'coupled CNN', 'CCR-Net', 'LSAF', 'HCT', 'MHST', 'SSEFT', 'ExViT', 'DSHF', 'Gated-Mamba'
# ]

# # Performance metrics (OA, AA, Kappa)
# method_data = {
#     'coupled CNN': np.array([[94.37, 94.99, 93.88], [91.39, 63.67, 87.56], [93.65, 81.22, 91.59]]),
#     'CCR-Net':     np.array([[93.15, 93.16, 92.56], [86.47, 59.35, 80.63], [91.50, 78.08, 88.74]]),
#     'LSAF':        np.array([[90.51, 92.13, 89.69], [90.13, 54.84, 85.45], [93.70, 83.20, 91.68]]),
#     'HCT':         np.array([[91.15, 92.28, 90.40], [90.90, 60.54, 86.83], [92.95, 80.50, 90.69]]),
#     'MHST':        np.array([[93.81, 94.19, 93.28], [87.47, 61.66, 82.17], [92.43, 83.17, 89.92]]),
#     'SSEFT':       np.array([[86.33, 86.41, 85.18], [84.42, 56.59, 77.74], [91.17, 80.41, 88.32]]),
#     'ExViT':       np.array([[91.40, 92.60, 90.66], [88.28, 62.52, 83.28], [94.37, 83.37, 92.54]]),
#     'DSHF':        np.array([[89.01, 90.52, 88.06], [89.51, 52.68, 84.93], [88.65, 63.11, 85.15]]),
#     'Gated-Mamba': np.array([[97.65, 97.66, 97.48], [97.44, 88.42, 93.42], [95.37, 90.18, 94.87]])
# }

# # Color mapping
# color_map = {
#     'coupled CNN': 'darkblue',
#     'CCR-Net':     'lightblue',
#     'LSAF':        'turquoise',
#     'HCT':         'lightgreen',
#     'MHST':        'green',
#     'SSEFT':       'yellowgreen',
#     'ExViT':       'khaki',
#     'DSHF':        'lightcoral',
#     'Gated-Mamba': 'red'
# }

# # ==========================================
# # 2. Plot Setup
# # ==========================================
# fig = plt.figure(figsize=(22, 8))

# # --- Subplot 1 ---
# ax1 = fig.add_subplot(121, projection='3d')
# ax1.set_title("Advanced Manifold Visualization of Gated-Mamba's Superiority", fontsize=14, pad=25)
# ax1.set_xlabel('OA (%)', fontsize=12, labelpad=10)
# ax1.set_ylabel('AA (%)', fontsize=12, labelpad=10)
# # [FIX] Use LaTeX for multiplication sign to avoid Unicode error
# ax1.set_zlabel(r'Kappa ($\times$100)', fontsize=12, labelpad=10)

# # Clean up panes
# ax1.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
# ax1.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
# ax1.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))

# # --- Subplot 2 ---
# ax2 = fig.add_subplot(122, projection='3d')
# ax2.set_title('Demonstrating Dominant Performance Across Metric Space', fontsize=14, pad=25)
# ax2.set_xlabel('AA (%)', fontsize=12, labelpad=10)
# # [FIX] Use LaTeX for multiplication sign
# ax2.set_ylabel(r'Kappa ($\times$100)', fontsize=12, labelpad=10)
# ax2.set_zlabel('OA (%)', fontsize=12, labelpad=10)

# # Clean up panes
# ax2.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
# ax2.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
# ax2.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))

# # ==========================================
# # 3. Plotting Logic (Triangular Surface)
# # ==========================================
# # Using plot_trisurf is better than griddata for 3 points (avoids interpolation artifacts)
# legend_handles = []

# for method in method_names:
#     points = method_data[method]
#     oa = points[:, 0]
#     aa = points[:, 1]
#     kappa = points[:, 2]
    
#     c = color_map[method]
    
#     # Logic: Gated-Mamba is opaque and on top; others are transparent
#     if method == 'Gated-Mamba':
#         alpha_val = 0.9
#         z_order_val = 10
#         edge_c = '#800000' # Dark red edge
#     else:
#         alpha_val = 0.4
#         z_order_val = 1
#         edge_c = c

#     # Plot on Subplot 1 (OA, AA, Kappa)
#     ax1.plot_trisurf(oa, aa, kappa, color=c, alpha=alpha_val, 
#                      edgecolor=edge_c, linewidth=0.5, antialiased=True, zorder=z_order_val)
    
#     # Plot on Subplot 2 (AA, Kappa, OA) - Just rotating axes mapping
#     ax2.plot_trisurf(aa, kappa, oa, color=c, alpha=alpha_val, 
#                      edgecolor=edge_c, linewidth=0.5, antialiased=True, zorder=z_order_val)

#     # Create Legend Handle
#     patch = mpatches.Patch(color=c, label=method)
#     legend_handles.append(patch)

# # ==========================================
# # 4. Final Touches
# # ==========================================
# # Adjust view angles
# ax1.view_init(elev=20, azim=-45)
# ax2.view_init(elev=20, azim=-120)

# # Add Legend (One shared legend is often cleaner, but here we put on ax2 as requested)
# ax2.legend(handles=legend_handles, loc='center left', bbox_to_anchor=(1.05, 0.5), 
#            title="Methods", fontsize=10)

# # Add Gated-Mamba Annotation
# gm_pts = method_data['Gated-Mamba']
# # Annotate on Plot 1 (Highest Kappa)
# ax1.text(gm_pts[0,0], gm_pts[0,1], gm_pts[0,2]+1, "Highest Manifold", color='red', fontsize=9, weight='bold')

# plt.tight_layout()

# # ==========================================
# # 5. Save
# # ==========================================
# # Use script directory path to avoid permission errors
# script_dir = os.path.dirname(os.path.abspath(__file__))
# # Or use your specific hardcoded path if you prefer:
# # script_dir = '/home/wcy/CODE/tcsvt/code_sources/vision_result/plot/'

# if not os.path.exists(script_dir):
#     os.makedirs(script_dir)

# save_path = os.path.join(script_dir, '3d_manifold_visualization_fixed.png')
# print(f"Saving to: {save_path}")
# plt.savefig(save_path, dpi=300, bbox_inches='tight')
# print("Done.")


# # -*- coding: utf-8 -*-
# """
# Advanced Visualization Script for Model Comparison (Gated-Mamba vs. SOTA)
# Generates: Radar Facets, Rank Bump Chart, and Parallel Coordinates Plot.
# """
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from math import pi
# import os
# # The following imports are needed for radar charts, even if not explicitly used in function calls
# from matplotlib.path import Path
# from matplotlib.spines import Spine
# from matplotlib.projections.polar import PolarAxes
# from matplotlib.projections import register_projection

# # ==========================================
# # 1. Data Preparation
# # ==========================================
# # Manually entered table data (sourced from provided image tables)
# data_raw = {
#     'Method': ['coupled CNN', 'CCR-Net', 'LSAF', 'HCT', 'MHST', 'SSEFT', 'ExViT', 'DSHF', 'Gated-Mamba'],
#     # Houston2013
#     'Houston_OA': [94.37, 93.15, 90.51, 91.15, 93.81, 86.33, 91.40, 89.01, 97.65],
#     'Houston_AA': [94.99, 93.16, 92.13, 92.28, 94.19, 86.41, 92.60, 90.52, 97.66],
#     'Houston_Kappa': [93.88, 92.56, 89.69, 90.40, 93.28, 85.18, 90.66, 88.06, 97.48],
#     # Augsburg
#     'Augsburg_OA': [91.39, 86.47, 90.13, 90.90, 87.47, 84.42, 88.28, 89.81, 97.44],
#     'Augsburg_AA': [63.61, 59.35, 54.84, 65.24, 61.66, 56.59, 62.52, 52.68, 88.42],
#     'Augsburg_Kappa': [87.56, 80.63, 85.45, 86.83, 82.17, 77.74, 83.28, 84.93, 93.42],
#     # MUUFL
#     'MUUFL_OA': [93.65, 91.50, 93.70, 92.95, 92.43, 91.17, 94.37, 88.65, 95.37],
#     'MUUFL_AA': [81.22, 78.08, 83.20, 80.50, 83.17, 80.41, 83.37, 63.11, 90.18],
#     'MUUFL_Kappa': [91.59, 88.74, 91.68, 90.69, 89.92, 88.32, 92.54, 85.15, 94.87],
# }
# df = pd.DataFrame(data_raw)

# # ==========================================
# # 2. Global Style Settings
# # ==========================================
# # Set English fonts to ensure a professional look
# plt.rcParams['font.family'] = 'sans-serif'
# plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
# plt.rcParams['axes.unicode_minus'] = False # Fix minus sign display issue

# # Define color scheme: Hero (Gated-Mamba) vs. Others
# TARGET_METHOD = 'Gated-Mamba'
# HERO_COLOR = '#D62728'  # Deep crimson, emphasizing authority and SOTA status
# # Assign low-saturation cool or neutral tones to other models as a contrasting background
# OTHER_COLORS = ['#4E79A7', '#F28E2B', '#76B7B2', '#59A14F', '#EDC948', '#B07AA1', '#FF9DA7', '#9C755F', '#BAB0AC']

# method_colors = {}
# method_styles = {}
# for i, method in enumerate(df['Method']):
#     if method == TARGET_METHOD:
#         method_colors[method] = HERO_COLOR
#         # Thick line, opaque, top layer
#         method_styles[method] = {'linewidth': 3.5, 'alpha': 1.0, 'zorder': 10}
#     else:
#         # Cycle through background colors
#         c = OTHER_COLORS[i % len(OTHER_COLORS)]
#         method_colors[method] = c
#         # Thin line, semi-transparent, bottom layer
#         method_styles[method] = {'linewidth': 1.2, 'alpha': 0.4, 'zorder': 1}

# # ==========================================
# # Chart 1: Faceted Radar Charts
# # Function: Demonstrate Gated-Mamba's comprehensive envelopment (Pareto superiority) 
# #           over other models on each dataset.
# # ==========================================
# def plot_radar_facets():
#     # Prepare data structure
#     datasets = ['Houston', 'Augsburg', 'MUUFL']
#     metrics = ['OA', 'AA', 'Kappa']
#     N = len(metrics)
#     # Calculate angles
#     angles = [n / float(N) * 2 * pi for n in range(N)]
#     angles += angles[:1] # Close the loop

#     fig, axes = plt.subplots(1, 3, figsize=(18, 6), subplot_kw={'projection': 'polar'}, dpi=150)
#     plt.subplots_adjust(wspace=0.3)

#     # Get unified Y-axis range. For visual consistency, set a fixed range, e.g., [50, 100]
#     # This dramatically showcases the collapse of certain models on the AA metric
#     ylim_min, ylim_max = 50, 100

#     for ax, dataset in zip(axes.flat, datasets):
#         # Set basic radar chart properties
#         ax.set_theta_offset(pi / 2) # Set start point to top center
#         ax.set_theta_direction(-1)  # Clockwise direction
#         plt.xticks(angles[:-1], metrics, color='black', size=12, weight='bold')
#         ax.set_rlabel_position(0)
#         plt.yticks([60, 70, 80, 90, 100], ["60", "70", "80", "90", "100"], color="grey", size=9)
#         plt.ylim(ylim_min, ylim_max)
#         ax.set_title(f"{dataset} Dataset", weight='bold', size=14, pad=20)

#         # Plot lines for each model
#         for method in df['Method']:
#             cols = [f"{dataset}_{m}" for m in metrics]
#             values = df.loc[df['Method'] == method, cols].values.flatten().tolist()
#             values += values[:1] # Close loop

#             style = method_styles[method]
#             color = method_colors[method]

#             if method == TARGET_METHOD:
#                 # Hero: With fill color, emphasizing envelopment area
#                 ax.plot(angles, values, color=color, linewidth=style['linewidth'], linestyle='-', label=method, zorder=style['zorder'])
#                 ax.fill(angles, values, color=color, alpha=0.3, zorder=style['zorder']-1) # Semi-transparent fill
#             else:
#                 # Supporting roles: Lines only, low opacity
#                 ax.plot(angles, values, color=color, linewidth=style['linewidth'], linestyle='-', alpha=style['alpha'], zorder=style['zorder'])

#         # Remove outer circle for a more modern and clean look
#         ax.spines["polar"].set_visible(False)
#         ax.grid(color='#E6E6E6', linestyle='--')

#     # Global title and legend
#     fig.suptitle("Comprehensive Performance Envelope: Gated-Mamba's dominance across all datasets (Radar View)", fontsize=18, weight='bold', y=1.05)
#     # Create custom legend
#     handles = [plt.Line2D([], [], color=method_colors[m], linewidth=method_styles[m]['linewidth'], label=m) for m in df['Method']]
#     fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, -0.15), ncol=5, frameon=False, fontsize=11)

#     return fig

# # ==========================================
# # Chart 2: Rank Bump Chart
# # Function: Demonstrate ranking stability. Gated-Mamba should be a straight line at the top, 
# #           proving its robustness.
# # ==========================================
# def plot_rank_bump():
#     # 1. Calculate Ranks (Using OA metric as an example; higher values mean better rank)
#     rank_df = pd.DataFrame({'Method': df['Method']})
#     datasets = ['Houston', 'Augsburg', 'MUUFL']
#     for ds in datasets:
#         # ascending=False means higher values get better rank (closer to 1)
#         rank_df[ds] = df[f'{ds}_OA'].rank(ascending=False, method='min')

#     # 2. Plot Preparation
#     fig, ax = plt.subplots(figsize=(12, 8), dpi=150)
    
#     # Set X and Y axes
#     x_ticks = np.arange(len(datasets))
#     ax.set_xticks(x_ticks)
#     ax.set_xticklabels(datasets, fontsize=14, weight='bold')
    
#     num_methods = len(df)
#     ax.set_yticks(np.arange(1, num_methods + 1))
#     ax.set_yticklabels([f"Rank {i}" for i in range(1, num_methods + 1)], fontsize=12)
#     ax.set_ylim(num_methods + 0.5, 0.5) # Invert Y-axis so Rank 1 is at the top

#     # Remove superfluous spines, keeping only necessary ones
#     ax.spines['top'].set_visible(False)
#     ax.spines['right'].set_visible(False)
#     ax.spines['left'].set_visible(False)
#     ax.grid(axis='x', linestyle='--', color='#E6E6E6')

#     # 3. Plot Lines
#     for method in df['Method']:
#         ranks = rank_df.loc[rank_df['Method'] == method, datasets].values.flatten()
#         style = method_styles[method]
#         color = method_colors[method]
        
#         # Plot connecting lines
#         line, = ax.plot(x_ticks, ranks, color=color, linewidth=style['linewidth'], alpha=style['alpha'], zorder=style['zorder'], marker='o', markersize=8)
        
#         # Add special effects for the Hero: Large dots and text annotations at both ends
#         if method == TARGET_METHOD:
#              line.set_markerfacecolor(color)
#              line.set_markeredgecolor('white')
#              line.set_markeredgewidth(1.5)
#              line.set_markersize(12)
#              # Annotate rank at start and end points
#              ax.text(x_ticks[0]-0.1, ranks[0], f"Rank {int(ranks[0])}", ha='right', va='center', color=color, weight='bold', fontsize=12)
#              ax.text(x_ticks[-1]+0.1, ranks[-1], f"Rank {int(ranks[-1])}", ha='left', va='center', color=color, weight='bold', fontsize=12)
#         else:
#              line.set_markerfacecolor('white')
#              line.set_markeredgecolor(color)

#     ax.set_title("Consistent SOTA Ranking: Gated-Mamba achieves Rank 1 across all datasets (OA Metric)", fontsize=18, weight='bold', pad=20)
    
#     # Add method labels on the right side
#     for method in df['Method']:
#         rank_end = rank_df.loc[rank_df['Method'] == method, datasets[-1]].values[0]
#         color = method_colors[method]
#         weight = 'bold' if method == TARGET_METHOD else 'normal'
#         size = 12 if method == TARGET_METHOD else 10
#         ax.text(x_ticks[-1] + 0.4, rank_end, method, ha='left', va='center', color=color, weight=weight, fontsize=size)

#     return fig

# # ==========================================
# # Chart 3: Parallel Coordinates Plot
# # Function: Demonstrate full-dimensional dominance. Gated-Mamba should be a high-level 
# #           horizontal line consistently at the top.
# # ==========================================
# def plot_parallel_coordinates():
#     fig, ax = plt.subplots(figsize=(16, 8), dpi=150)

#     # Prepare data column names
#     cols = [c for c in df.columns if c != 'Method']
#     # For visual effect, adjust column order slightly, e.g., placing AA with large variance in the middle
#     cols_ordered = [
#         'Houston_OA', 'Houston_AA', 'Houston_Kappa',
#         'Augsburg_OA', 'Augsburg_AA', 'Augsburg_Kappa',
#         'MUUFL_OA', 'MUUFL_AA', 'MUUFL_Kappa'
#     ]
    
#     # Create X-axis coordinates
#     x = range(len(cols_ordered))
    
#     # Set unified Y-axis range to emphasize high-end differences and accommodate lowest values
#     # Augsburg AA goes down to 52.68, so starting Y-axis at 50 is appropriate
#     plt.ylim(50, 101)
#     plt.yticks(np.arange(50, 101, 10), [f"{i}%" for i in range(50, 101, 10)], fontsize=10, color='grey')

#     # Draw vertical axis lines
#     for i in x:
#         ax.axvline(i, color='#E6E6E6', linestyle='-', linewidth=1)

#     # Plot data lines
#     # Strategy: Plot all background lines first, then the Hero line last to ensure correct occlusion
#     methods_sorted = [m for m in df['Method'] if m != TARGET_METHOD] + [TARGET_METHOD]
    
#     for method in methods_sorted:
#         values = df.loc[df['Method'] == method, cols_ordered].values.flatten()
#         style = method_styles[method]
#         color = method_colors[method]
        
#         if method == TARGET_METHOD:
#             # Hero line: With shadow effect for emphasis
#             ax.plot(x, values, color=color, linewidth=style['linewidth']+1, alpha=0.3, zorder=style['zorder']-1) # Shadow layer
#             ax.plot(x, values, color=color, linewidth=style['linewidth'], alpha=style['alpha'], zorder=style['zorder'], label=method) # Body layer
#             # Add annotation at the end point
#             ax.text(x[-1]+0.1, values[-1], method, ha='left', va='center', color=color, weight='bold', fontsize=12)
#         else:
#             # Background line
#             ax.plot(x, values, color=color, linewidth=style['linewidth'], alpha=style['alpha'], zorder=style['zorder'])

#     # Beautify X-axis labels
#     # Format "Houston_OA" into two lines: "Houston\nOA"
#     xticklabels = [c.replace('_', '\n') for c in cols_ordered]
#     plt.xticks(x, xticklabels, fontsize=11, weight='bold')
    
#     # Remove superfluous spines
#     ax.spines['top'].set_visible(False)
#     ax.spines['bottom'].set_visible(False)
#     ax.spines['right'].set_visible(False)
#     ax.spines['left'].set_visible(False)
    
#     ax.set_title("Unrivaled Dominance across All Metrics: Gated-Mamba consistently maintains top-tier performance", fontsize=18, weight='bold', pad=30)

#     return fig

# # ==========================================
# # Execute Plotting and Saving
# # ==========================================
# # Define Save Directory
# save_dir = '/home/wcy/CODE/tcsvt/code_sources/vision_result/plot/'

# # Ensure directory exists
# if not os.path.exists(save_dir):
#     os.makedirs(save_dir)
#     print(f"Created directory: {save_dir}")

# print("Plotting Radar Facets...")
# fig_radar = plot_radar_facets()
# # Join full path
# save_path_radar = os.path.join(save_dir, 'advanced_viz_1_radar_facets.png')
# fig_radar.savefig(save_path_radar, bbox_inches='tight', dpi=300)

# print("Plotting Rank Bump Chart...")
# fig_bump = plot_rank_bump()
# save_path_bump = os.path.join(save_dir, 'advanced_viz_2_rank_bump.png')
# fig_bump.savefig(save_path_bump, bbox_inches='tight', dpi=300)

# print("Plotting Parallel Coordinates Plot...")
# fig_parallel = plot_parallel_coordinates()
# save_path_parallel = os.path.join(save_dir, 'advanced_viz_3_parallel_coords.png')
# fig_parallel.savefig(save_path_parallel, bbox_inches='tight', dpi=300)

# print(f"\nAll advanced visualization charts have been plotted and saved to: {save_dir}")
# # plt.show() # Uncomment to display plots interactively if running in a GUI environment

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import matplotlib.patches as mpatches
import os

# ==========================================
# 0. Global Font Configuration (Huge Fonts)
# ==========================================
config = {
    "font.family": 'serif',
    "font.serif": ['Times New Roman', 'Times', 'Liberation Serif', 'DejaVu Serif', 'serif'],
    "font.size": 30,
    "axes.unicode_minus": False,
    "mathtext.fontset": "stix"
}
plt.rcParams.update(config)

# ==========================================
# 1. Data Preparation (Unchanged)
# ==========================================
overall_metrics_data = {
    "coupled CNN": [[94.37, 94.99, 93.88], [91.39, 63.61, 87.56], [93.65, 81.22, 91.59]],
    "CCR-Net":     [[93.15, 93.16, 92.56], [86.47, 59.35, 80.63], [91.50, 78.08, 88.74]],
    "LSAF":        [[90.51, 92.13, 89.69], [90.13, 54.84, 85.45], [93.70, 83.20, 91.68]],
    "HCT":         [[91.15, 92.28, 90.40], [90.90, 65.24, 86.83], [92.95, 80.50, 90.69]],
    "MHST":        [[93.81, 94.19, 93.28], [87.47, 61.66, 82.17], [92.43, 83.17, 89.92]],
    "SSEFT":       [[86.33, 86.41, 85.18], [84.42, 56.59, 77.74], [91.17, 80.41, 88.32]],
    "ExViT":       [[91.40, 92.60, 90.66], [88.28, 62.52, 83.28], [94.37, 83.37, 92.54]],
    "DSHF":        [[89.01, 90.52, 88.06], [89.81, 52.68, 84.93], [88.65, 63.11, 85.15]],
    "Ablation A":  [[94.59, 95.05, 93.98], [92.31, 84.99, 88.89], [90.69, 79.48, 87.29]],
    "Ablation B":  [[91.89, 90.91, 94.08], [91.40, 84.91, 91.65], [90.42, 75.34, 87.35]],
    "Ablation C":  [[93.78, 95.83, 93.94], [92.06, 84.48, 91.72], [89.33, 76.95, 85.92]],
    "Gated-Mamba": [[97.65, 97.66, 97.48], [97.44, 88.42, 93.42], [95.37, 90.18, 94.87]]
}

houston_data = {
    "coupled CNN": [82.81, 99.81, 97.23, 100.00, 100.00, 100.00, 92.35, 94.30, 92.73, 85.14, 98.86, 93.28, 89.47, 100.00, 98.94],
    "CCR-Net":     [88.41, 99.91, 100.00, 99.15, 99.34, 95.80, 94.96, 91.26, 92.63, 79.63, 94.21, 88.38, 77.19, 96.76, 99.79],
    "LSAF":        [83.10, 83.08, 100.00, 89.49, 100.00, 100.00, 92.72, 92.69, 97.07, 68.44, 89.94, 96.25, 89.12, 100.00, 100.00],
    "HCT":         [97.34, 96.62, 84.75, 96.78, 100.00, 96.50, 82.09, 95.54, 90.84, 58.88, 97.53, 90.11, 97.19, 100.00, 100.00],
    "MHST":        [92.18, 96.80, 97.82, 99.81, 100.00, 96.50, 95.52, 96.39, 87.72, 82.24, 98.01, 85.49, 92.98, 94.33, 97.04],
    "SSEFT":       [83.38, 97.09, 97.23, 98.86, 99.72, 91.61, 91.32, 90.03, 80.36, 55.31, 84.82, 77.71, 61.75, 99.76, 92.18],
    "ExViT":       [82.91, 98.68, 99.60, 99.15, 99.91, 99.30, 96.08, 90.03, 86.12, 72.97, 88.99, 90.39, 90.18, 99.60, 95.14],
    "DSHF":        [87.56, 99.34, 98.81, 99.81, 99.91, 93.71, 83.96, 80.63, 64.68, 96.72, 78.75, 86.36, 88.77, 98.79, 100.00],
    "Gated-Mamba": [97.72, 100.00, 99.80, 99.81, 100.00, 93.01, 98.69, 97.06, 96.32, 79.92, 90.32, 85.01, 94.04, 100.00, 100.00]
}

augsburg_data = {
    "coupled CNN": [92.96, 1.77, 97.04, 76.66, 96.10, 50.10, 30.66],
    "CCR-Net":     [92.06, 6.78, 97.13, 62.09, 84.20, 46.27, 26.94],
    "LSAF":        [97.21, 0.31, 98.97, 30.31, 95.97, 49.14, 11.94],
    "HCT":         [94.23, 4.82, 98.54, 43.79, 95.33, 67.88, 52.09],
    "MHST":        [98.92, 1.40, 94.55, 64.33, 86.04, 52.01, 34.37],
    "SSEFT":       [91.83, 9.34, 90.19, 52.22, 88.29, 55.64, 8.63],
    "ExViT":       [93.51, 15.20, 97.31, 64.26, 87.57, 52.77, 27.01],
    "DSHF":        [97.06, 8.91, 96.88, 14.83, 98.01, 5.54, 47.51],
    "Gated-Mamba": [97.66, 99.60, 97.60, 79.81, 92.30, 75.86, 76.10]
}

muufl_data = {
    "coupled CNN": [97.67, 88.09, 88.99, 95.22, 97.32, 99.10, 85.38, 98.08, 51.60, 10.34, 81.64],
    "CCR-Net":     [97.44, 77.93, 82.90, 88.13, 96.49, 94.36, 83.36, 97.93, 52.89, 2.30, 85.16],
    "LSAF":        [97.00, 83.36, 90.79, 94.18, 95.88, 94.58, 87.36, 98.14, 75.91, 13.22, 84.77],
    "HCT":         [97.03, 90.29, 90.07, 94.18, 93.86, 95.71, 87.09, 96.61, 46.35, 18.97, 75.39],
    "MHST":        [98.86, 79.83, 79.63, 93.95, 94.84, 92.78, 87.13, 97.12, 68.77, 28.16, 93.75],
    "SSEFT":       [97.37, 77.76, 83.13, 82.54, 95.17, 92.10, 78.97, 96.78, 63.22, 26.44, 91.02],
    "ExViT":       [98.58, 87.70, 90.96, 90.61, 94.73, 93.68, 90.05, 97.76, 68.54, 23.56, 80.86],
    "DSHF":        [95.06, 92.38, 72.90, 94.87, 90.41, 1.81, 97.97, 92.70, 56.08, 0.00, 0.00],
    "Gated-Mamba": [98.99, 87.89, 91.33, 90.55, 98.36, 99.03, 87.45, 96.12, 92.42, 56.30, 93.54]
}

color_map = {
    "coupled CNN": "#6E5B45", 
    "CCR-Net":     "#443C34", 
    "LSAF":        "#959595", 
    "HCT":         "#9467BD", 
    "MHST":        "#8C564B",
    "SSEFT":       "#D49348", 
    "ExViT":       "#E1C761", 
    "DSHF":        "#BCBD22", 
    "Ablation A":  "#DD8452",
    "Ablation B":  "#C46031",
    "Ablation C":  "#B7952B",
    "Gated-Mamba": "#9CC55A"
}

# ==========================================
# 3. Topology Function Helper
# ==========================================
def get_manifold_layout(num_classes):
    indices = np.arange(num_classes)
    theta = indices * (2 * np.pi / num_classes)
    r = 1.0 
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    x = np.append(x, 0.0)
    y = np.append(y, 0.0)
    return x, y

# ==========================================
# 4. Figure Setup
# ==========================================
fig = plt.figure(figsize=(50, 16), dpi=150)

ax1 = fig.add_subplot(1, 4, 1, projection='3d') 
ax2 = fig.add_subplot(1, 4, 2, projection='3d') 
ax3 = fig.add_subplot(1, 4, 3, projection='3d') 
ax4 = fig.add_subplot(1, 4, 4, projection='3d') 

axes_class_wise = [
    (ax2, "Houston2013\n(15 Classes)", houston_data),
    (ax3, "Augsburg\n(7 Classes)", augsburg_data),
    (ax4, "MUUFL\n(11 Classes)", muufl_data)
]

# Common axis settings
for ax in [ax1, ax2, ax3, ax4]:
    ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.grid(False) 
    ax.tick_params(axis='both', which='major', labelsize=28, pad=20)

# ==========================================
# 5. Plot 1: Overall Metrics
# ==========================================
for name, points in overall_metrics_data.items():
    points = np.array(points)
    X, Y, Z = points[:, 0], points[:, 1], points[:, 2]
    current_color = color_map.get(name, "#333333") 
    
    if name == "Gated-Mamba":
        ax1.plot_trisurf(X, Y, Z, color=current_color, alpha=0.9, 
                         edgecolor='#3D5216', linewidth=3.0, antialiased=True, zorder=10)
    else:
        ax1.plot_trisurf(X, Y, Z, color=current_color, alpha=0.4, 
                         edgecolor=current_color, linewidth=1.0, antialiased=True, zorder=1)

gm_data = np.array(overall_metrics_data["Gated-Mamba"])
max_idx = np.argmax(gm_data[:, 2]) 
ax1.text(gm_data[max_idx, 0], gm_data[max_idx, 1], gm_data[max_idx, 2]+2.0, 
         "Highest Manifold\n(Gated-Mamba)", color=color_map["Gated-Mamba"], 
         fontsize=32, weight='bold')

ax1.set_title("Overall Metrics\n(OA, AA, Kappa)", fontsize=42, weight='bold', pad=20)
ax1.set_xlabel('OA (%)', fontsize=35, labelpad=50)  
ax1.set_ylabel('AA (%)', fontsize=35, labelpad=50)
ax1.set_zlabel(r'Kappa ($\times$100)', fontsize=35, labelpad=50)
ax1.view_init(elev=20, azim=-45)

# ==========================================
# 6. Plot 2, 3, 4: Class-wise
# ==========================================
for ax, dataset_name, data in axes_class_wise:
    N = len(next(iter(data.values())))
    X_base, Y_base = get_manifold_layout(N)
    
    for model_name, acc_list in data.items():
        Z_acc = np.array(acc_list)
        Z_acc = np.append(Z_acc, np.mean(Z_acc)) 
        
        current_color = color_map.get(model_name, "#333333") 
        
        if model_name == "Gated-Mamba":
            ax.plot_trisurf(X_base, Y_base, Z_acc, color=current_color, alpha=0.85, 
                            edgecolor='#3D5216', linewidth=3.0, antialiased=True, zorder=10)
        else:
            ax.plot_trisurf(X_base, Y_base, Z_acc, color=current_color, alpha=0.25, 
                            edgecolor=current_color, linewidth=1.0, antialiased=True, zorder=1)

    ax.set_title(dataset_name, fontsize=42, weight='bold', pad=20)
    ax.set_zlabel('Accuracy (%)', fontsize=35, labelpad=40)
    ax.set_zlim(0, 105)
    
    # [Fix] Explicitly set Z-ticks to ensure they appear
    ax.set_zticks(np.arange(0, 101, 20))
    
    ax.set_xticks([])
    ax.set_yticks([])
    
    ax.set_xlabel('Topology X', fontsize=35, labelpad=40)
    ax.set_ylabel('Topology Y', fontsize=35, labelpad=40)
    ax.view_init(elev=20, azim=-45)

# ==========================================
# 7. Global Legend & Layout
# ==========================================
legend_handles = []
for name, color in color_map.items():
    patch = mpatches.Patch(color=color, label=name if name != "Gated-Mamba" else "Gated-Mamba (Proposed)")
    legend_handles.append(patch)

gm_handle = next((h for h in legend_handles if "Gated-Mamba" in h.get_label()), None)
if gm_handle:
    legend_handles.remove(gm_handle)
    legend_handles.append(gm_handle)

plt.subplots_adjust(left=0.02, right=0.98, top=0.78, bottom=0.30, wspace=0.15)

leg = fig.legend(
    handles=legend_handles, 
    loc='lower center', 
    bbox_to_anchor=(0.5, 0.05),
    ncol=6, 
    fontsize=40,          
    title_fontsize=45,    
    frameon=True, 
    shadow=True, 
    title="Methods & Ablation Study",
    handlelength=2.5,      
    handleheight=1.5       
)

for t in leg.get_texts():
    t.set_fontsize(40) 
leg.get_title().set_fontsize(45)
leg.get_title().set_fontweight('bold')

plt.suptitle("Comprehensive 3D Manifold Topology Evaluation: Overall & Class-Wise Accuracy", 
             fontsize=60, fontweight='bold', y=0.98)

# ==========================================
# 8. Save Image
# ==========================================
script_dir = os.path.dirname(os.path.abspath(__file__))
save_path = os.path.join(script_dir, 'combined_1x4_manifold_fixed_ticks.png')

print(f"Saving plot to: {save_path}")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print("Plot saved successfully.")