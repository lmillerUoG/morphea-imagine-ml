# EE5115 Thesis Project
### Automated Classification of Morphea Lesion Activity using Hyperspectral Imaging
- **Author:** Liam Miller
- **Supervisor:** Liam Kilmartin
- **School of Medicine Collaborators:** Dr. Finn Krewer, Dr. Lisa Kiely
- **Institution:** University of Galway
- **Class**: (ME) Electronic & Computer Engineering

---

## Project Overview

This repository contains the code and experiments for my EE5115 Masters Project, which investigates deep learning-based classification of morphea lesion activity using hyperspectral imaging (HSI).

Morphea is a rare inflammatory skin condition where **disease activity is difficult to assess clinically**. The project is conducted as part of the **IMAGINE Study**, which aims to develop **non-invasive, objective measures of disease activity**.

### Task Definition
Binary classification:
- Class 0: Inactive lesion
- Class 1: Active lesion

Each sample consists of **paired hyperspectral input**:
- Morphea lesion region
- Matched healthy control region

### Key Contribution
This project introduces a **Paired Activity Classifier (PAC)**:
- Learns **relative spectral differences** between lesion and healthy tissue
- Uses **shared encoder weights** (Siamese architecture)
- Applies **masked feature pooling** to focus only on valid tissue regions
- Performs **late feature fusion** by concatenating lesion, control and absolute difference feature vectors

This design reduces:
- patient-specific bias
- lighting variation
- absolute reflectance dependence

### Why Hyperspectral Imaging?
Hyperspectral imaging captures reflectance across **204 wavelength bands (~400-1000 nm)**, this enables detection of subtle physiological differences:
- haemoglobin variation
- tissue oxygenation
- fibrosis related changes
Prior work in the IMAGINE study has shown measurable differences in visible spectrum and additional signal in infrared range.

### Baseline Architecture (Reference Only)
A **U-Net** segmentation model *([milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet))* was initially replicated to validate preprocessing pipeline and provide an architectural baseline. This model is not used for final classification, but informed the encoder design.

---

## Paired Activity Classifier (PAC)

<p align="center">
  <img src="assets/pac_architecture.png" width="900"/>
</p>
<p align="center"><em>
Figure: Paired Activity Classifier (PAC). Lesion and control cubes are processed through a shared encoder, followed by late feature fusion and a small MLP classifiction head
</em></p>

### Input Format
Each cube is represented as a tensor:
```
(B, C, H, W)
```
where:
- **B** = batch size
- **C = 204 spectral bands**
- **H, W** = spatial dimensions

### Shared Encoder

Both lesion and control cubes pass through the **same encoder**:
- **Spectral stem layer** first reduces dimensionality
- **1x1 convolution** for spectral channel mixing
- **3x3 convolution** for spatial feature extraction
- **Group Normalisation**
- **ReLU activation**
- **Maxpooling**

### Feature Fusion
After encoding, the final feature maps from both branches are converted to feature vectors using **masked spatial pooling**.
Masked pooling averages only **non-background pixels**, ensuring padded or empty regions do not influence the representation.

For each pair three vectors are computed:
- **vm**: lesion feature vector
- **vc**: control feature vector
- **vd = |vm - vc|**: absolute difference vector

These vectors are concatenated to produce a joint representation:

v_cat = [vm, vc, |vm - vc|]

### Classification Head
The fused feature vector is passed through a small **multi-layer perceptron (MLP)** classifier:

- Linear
- ReLU activation
- Dropout regularisation
- Final linear layer producing logits for two classes:
  - **Class 0**: inactive morphea
  - **Class 1**: active morphea

---

## Training

### Loss
- **Weighted Cross-Entropy** to handle class imbalance

### Optimisation
- AdamW
- Weight decay
- Gradient clipping
- ReduceLROnPlateau (monitoring AUROC)

### Training Pipeline
1. Paired forward pass
2. Masked pooling
3. Feature fusion
4. Classification
5. Backpropagation

### Dataset & Pairing Strategy
- Each lesion paired with matched healthy skin
- Controls anatomically matched
- Reduces inter-patient variability

Supports:
- **K-Fold cross-validation**
- **Leave-One-Patient-Out (LOPO)**

---

## Repository Structure

```
morphea-imaging-ml/
|   README.md
|   requirements.txt
|
+---checkpoints
|
+---configs/
|       twin_unet.yaml
|
+---outputs/
|   +---preds
|   +---runs
|   \---visuals
|     
+---scripts/
|   |---pac_train.py
|   |---pac_evaluate.py
|   |---pac_spectral_ablation.py
|   \---utils/
|           debug_viz.py
|
+---src/
|   |
|   +---data/
|   |       imagine_export_pairs.py
|   |       paired_transforms.py
|   |
|   +---models/
|           pac_model.py
|           pac_parts.py
|
\---third_party/
        milesial-UNet-LICENSE.txt
```

---

## Installation and Setup

### 1. Clone this repository
```bash
git clone https://github.com/lmillerUoG/morphea-imagine-ml
cd morphea-imagine-ml
```

### 2. Create virtual environment
```bash
python -m venv unet-env
unet-env\Scripts\activate       # (Windows)
source unet-env/bin/activate    # (Mac/Linux)
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Dataset Setup

The Paired Activity Classifier operates on pre-exported hyperspectral lesion-control cube pairs in ENVI format (.dat/.hdr).
These cubes are generated during a processing stage using dermatologist provided mask to extract lesion and control regions. During training, paired preprocessing automatically crops lesion and control regions to their non-zero regions of interest (ROI) and rescales them to a consistent spatial resolution.

---

## Training the Model

### Standard Training (K-Fold)
```bash
python scripts/pac_train.py \
    --epochs 20 \
    --batch-size 1 \
    --learning-rate 1e-4 \
    --dir-export data/export_filename \
    --csv-name morphea_image_metadata.csv \
    --split_mode kfold \
    --kfold-k 5 
```

### Leave-One-Patient-Out (LOPO)
```bash
python scripts/pac_train.py \
    --epochs 20 \
    --batch-size 1 \
    --learning-rate 1e-4 \
    --dir-export data/export_filename \
    --csv-name morphea_image_metadata.csv \
    --split_mode lopo \
    --test-patients **PATIENT ID(S)** \
    --val-size 0.15 \
    --n-splits-per-patient 5
```

### Final Training Run
```bash
python scripts/pac_train.py \
    --epochs 20 \
    --batch-size 1 \
    --learning-rate 1e-4 \
    --dir-export data/export_filename \
    --csv-name morphea_image_metadata.csv \
    --split_mode final \
    --val-size 0.15 
```

### Arguments
- `--epochs`: number of training epochs
- `--batch-size`: mini-batch size
- `--learning-rate`: optimiser learning rate
- `--dir-export`: directory containing exported lesion-control hyperspectral cubes
- `--csv-name`: metadata CSV linking lesion and control cubes with activity labels
- `--split_mode`: data splitting mode
- `--kfold-k`: Number of folds used for cross-validation
- `--test-patients`: held-out patient IDs for LOPO mode
- `--n-splits-per-patient`: number of repeated validation splits per held-out patient in LOPO mode 
- `--split_seed:`: seed for deterministic dataset splitting
- `--train_seed`: seed for training randomness
- `--band-mode`: spectral subset to use
- `--amp`: enable mixed precision (recommended for GPU)
- `--weight-decay`: AdamW weight decay
- `--grad-clip`: gradient clipping max norm
- `--out-root`: root directory for training outputs




---

## Evaluation

Model performance is evaluated using classification metrics, computed on the validation or test split:
- Accuracy
- Balanced Accuracy
- AUROC
- Recall (Sensitivity)
- Precision
- Specificity
- F1-score
- Confusion matrix counts (TP, TN, FP, FN)

### Standard evaluation
```bash
python scripts/pac_evaluate.py \
    --ckpt outputs/runs/<run_id>/fold_<fold-idx>/checkpoints/best.pth \
    --dir-export data/export_filename \
    --csv-name morphea_image_metadata.csv \
    --split_mode kfold \
    --fold-idx 0 \
    --kfold-k 5 \
    --batch-size 1 \
    --subset test
```

### LOPO Test EVALUATION
```bash
python scripts/pac_evaluate.py \
 --ckpt outputs/runs/<run_id>/test_gp003__splitseed_2025/checkpoints/best.pth \
    --dir-export data/export_filename \
    --csv-name EXTERNAL_morphea_image_metadata.csv \
    --split_mode lopo \
    --test-patients **PATIENT ID(S) \
    --val-size 0.15 \
    --batch-size 1 \
    --subset test
```

### EXTERNAL EVALUATION
```bash
python scripts/pac_evaluate.py \
    --ckpt outputs/runs/<run_id>/fold_<fold-idx>/checkpoints/best.pth \
    --dir-export data/export_filename \
    --csv-name EXTERNAL_morphea_image_metadata.csv \
    --batch-size 1 \
    --subset external
```

## Spectral Ablation
Inference-time spectral ablation experiments
```bash
python scripts/pac_spectral_ablation.py \
    --ckpt outputs/runs/<run_id>/fold_<fold-idx>/checkpoints/best.pth \
    --dir-export data/export_filename \
    --csv-name morphea_image_metadata.csv \
    --fold-idx 0 \
    --kfold-k 5 \
    --batch-size 1 \
    --subset test
```

## Visualisation
Debug RGB projections of encoder feature maps and transformations:
```bash
python scripts/debugging/debug_viz.py \
    --ckpt outputs/runs/<run_id>/fold_<fold-idx>/checkpoints/best.pth \
    --dir-export data/export_filename \
    --csv-name EXTERNAL_morphea_image_metadata.csv \
    --n-samples 10 \
    --out-root outputs/visuals \
    --use-transform \
    --use-model

```
---

## Outputs

### Training
```bash
outputs/runs/<run_id>/
```

### Predictions
```bash
outputs/preds/
```

### Visualisations
```bash
outputs/visuals/
```

## Dependencies

Core libraries:
- torch >= 1.13
- torchvision
- numpy
- scikit-learn
- matplotlib


---

## License and Attribution

The codebase was initially adapted from
https://github.com/milesial/Pytorch-UNet
which is released under **MIT License**.

All modifications, dataset integrations and experimental components were developed by **Liam Miller (2025/26)** as part of EE5115 Masters Project.

---

## References
- Bennett M. et al. (2024). *The IMAGINE Study: Imaging Morphea -Advancements for DiaGnosis and INtensive Evaluation*. Study Protocol, University College Cork.
- Ronneberger O., Fisher P. & Brox T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
- Milesial (2019). *Pytorch-UNet*. GitHub Repository.
