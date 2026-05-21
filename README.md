# Gated-Mamba

Official research code workspace for **Gated-Mamba: A Dynamic Gate-Driven Mamba for Multimodal Remote Sensing Feature Classification**.

Gated-Mamba is a dynamic gate-driven multimodal Mamba framework for remote sensing feature classification. It is designed for heterogeneous multimodal inputs such as HSI-LiDAR and HSI-SAR, where preserving fine-grained texture details and reducing modality dominance are critical for land-cover classification.

## Framework

The framework below is copied from Fig. 2 of `bare_jrnl_new_sample6.pdf`.

![Gated-Mamba framework](assets/framework.png)

Fig. 2 describes the proposed Gated-Mamba architecture with a dynamic gate-aware constraint pathway. The network contains two main components: interactive feature extraction and compact fusion. The extraction stage follows a coarse-grained initial extraction, fine-grained interaction, and coarse-grained reconstruction paradigm. Stacked ViLM modules construct the Mamba gate-aware direct coupling constraint pathway, while the MSWA module amplifies and reconstructs interacted modality features to suppress single-modality dominance and improve land-cover discrimination.

## Method Highlights

- **ViLM: Vision LSTM Mamba block** for long-range visual sequence modeling with gate-driven recurrent interaction.
- **Dynamic gated constraint pathway** to preserve fine-grained texture information during multimodal fusion.
- **Multi-direction scanning** with odd-even cross scanning to improve two-dimensional spatial modeling.
- **MSWA: Multi-Strategy Weighted Amplification** for modality-aware gated reweighting, progressively injected local smoothing, and consistency mean aggregation.
- **Semi-supervised loss mechanism** using reconstruction and anchor-guided supervision to strengthen multimodal representation learning.

## Repository Structure

```text
.
+-- assets/
|   +-- framework.png
+-- code_main/
|   +-- conf/                 # Hydra dataset/model configuration files
|   +-- models/               # Main Gated-Mamba / MFT_Fusion implementation
|   +-- script/               # Training and visualization shell scripts
|   +-- utils/                # Dataset loading, metrics, and helper functions
|   +-- train.py              # Training entry point
|   +-- vision.py             # Visualization/inference script
|   +-- GRAD-CAM.py           # Grad-CAM analysis script
+-- code_sources/             # Dataset-specific experiments, ablations, and records
+-- MambaVision-main/         # MambaVision reference code used by this workspace
```

## Datasets

The paper evaluates Gated-Mamba on multimodal remote sensing benchmarks:

- **Houston2013**: HSI and LiDAR data
- **Augsburg**: HSI and SAR data
- **MUUFL**: HSI and LiDAR data

Before running experiments, update the dataset paths in:

```text
code_main/conf/dataset/Houston2013.yaml
code_main/conf/dataset/Augsburg.yaml
code_main/conf/dataset/MUUFL.yaml
code_main/conf/dataset/Trento.yaml
```

The current configuration files contain absolute paths from the original experiment machine, so they should be changed to local dataset locations.

## Environment

This project is based on PyTorch and Hydra. The model implementation also depends on Mamba-related operators used in the code.

Typical dependencies include:

```text
torch
torchvision
hydra-core
omegaconf
einops
scipy
scikit-learn
matplotlib
tqdm
openpyxl
mamba-ssm
```

## Training

After configuring dataset paths and installing dependencies, run from `code_main`:

```bash
cd code_main
python train.py dataset=Houston2013 model=MFT_Fusion
```

Example shell scripts are provided in:

```text
code_main/script/
```

These scripts may contain machine-specific paths, GPU IDs, and checkpoint directories. Adjust them before use.

## Results Reported in the Paper

According to the paper, Gated-Mamba achieves strong performance across the three benchmark datasets, including:

- Houston2013: highest OA reported as **97.65%**, AA **97.85%**
- Augsburg: OA **97.44%**, AA **88.42%**, Kappa **93.42%**
- MUUFL: OA **95.37%**, AA **90.18%**

The paper attributes these gains to the dynamic gated perception kernel, the ViLM-based direct coupling constraint pathway, and the MSWA compact fusion strategy.

## Citation

If this code is useful for your research, please cite the corresponding paper:

```bibtex
@article{gatedmamba2026,
  title   = {Gated-Mamba: A Dynamic Gate-Driven Mamba for Multimodal Remote Sensing Feature Classification},
  author  = {Wang, Chaoyang and Li, Daixun and Xie, Weiying and He, Sibo and Li, Yunsong and Fang, Leyuan},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  year    = {2026}
}
```
