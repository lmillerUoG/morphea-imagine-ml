# EE5115 Thesis Project
### Automated Classification of Dermatological Scars using Machine Learning
- **Author:** Liam Miller
- **Supervisor:** Liam Kilmartin
- **School of Medicine Collaborators:** Dr. Finn Krewer, Dr. Lisa Kiely
- **Institution:** University of Galway
- **Class**: (ME) Electronic & Computer Engineering

---

## Project Overview

This repository contains the code and experiments for my EE5115 Masters Project, which investigates deep learning-based classification of morphea lesion activity using hyperspectral imaging (HSI).
The primary task of this project is binary classification:
- **Active vs inactive morphea lesions**, using paired hyperspectral lesion control data.
A conventional U-Net segmentation model is included only as an initial architectural and downsampling baseline, replicated to validate preprocessing, optimisation and training stability. Segmentation is not the focus of this work and the baseline model will be removed eventually.

Hyperspectral imaging provides detailed spectral reflectance information across **204 wavelength bands** which allows analysis of subtle tissue differences that are not visible in standard RGB imaging. For the classification task, each morphea lesion is paired with a matched healthy region to allow the model to learn relative spectral differences between diseased and healthy tissue.

The project began by replicating a working U-Net segmentation baseline model from an open-source implementation ([milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet)). Building on this foundation, the project introduces a **Paired Activity Classifier** that:
- operates on paired lesion-control hyperspectral cubes.
- uses shared encoder weights.
- performs late feature fusion.
- outputs global lesion activity prediction.

---

## Baseline Architecture (Segmentation - Reference Only)

The baseline model was a **U-Net** architecture *(Ronneberger et al., 2015)*, consisting of:
- **Encoder (Downsampling path)**: series of convolutional and pooling layers that capture semantic features
- **Decoder (Upsampling path)**: mirror structure with skip connections that restore spatial detail
- **Output layer**: 1x1 convolution that outputs a per-pixel class probability map

---

## Paired Activity Classifier Architecture
The Paired Activity Classifier (PAC) is the core model of this project designed for binary classification of morphea lesion activity using paired hyperspectral inputs.

**Forward Pass**:
### Input Structure
Each training sample consists of a **paired hyperspectral input**:
- **Lesion cube**: morphea lesion region
- **Control cube**: matched healthy skin region

Using lesion-control pairs allows the model to focus on **relavtive spectral differences** between diseased and healthy tissue rather than absolute spectral values.

Each cube is represented as a tensor:
```
(B, C, H, W)
```
where:
- **B** = batch size
- **C = 204 spectral bands**
- **H, W** = spatial dimensions

### Shared Encoder
Lesion and control cubes are processed using **two branches of the same encoder network with shared weights**.
The encoder is inspired by the U-Net contracting path but redesigned to better handle hyperspectral data.

Each encoder stage consists of:
- **1x1 convolution** for spectral channel mixing
- **3x3 convolution** for spatial feature extraction
- **Group Normalisation**
- **ReLU activation**
- **Maxpool2d downsampling**

An additional **spectral stem layer (1x1 conv)** first reduces dimensionality of the 204 spectral bands.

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

1. Fully connected layer
2. ReLU activation
3. Dropout regularisation
4. Final linear layer producing logits for two classes

- **Class 0**: inactive morphea
- **Class 1**: active morphea


Unlike U-Net segmentation models, PAC **does not contain a decoder or pixel-wise output**.
The model performs **global classification of the lesion-control pair**.

---

## Training Objective and Backpropagation
The model is trained using **weighted cross-entropy loss** to account for class imbalance.
Training steps:
1. Paired forward pass through shared encoder
2. Masked spatial pooling of encoded lesion and control features
3. Feature fusion using concatenation of lesion, control and difference vectors
4. Classification using an MLP head
5. Loss computation
6. Backpropagation through:
   - classification head
   - fusion layer
   - shared encoder
7. Gradient clipping for stability
8. Optimiser update

Optimiser details:
- **AdamW optimiser**
- Weight decay regularisation
- **ReduceLROnPlateau scheduler** monitoring validation AUROC
  - (fallback to balanced accuracy if AUROC is undefined)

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

To train the Paired Activity Classifier for morphea activity classification:
```bash
python scripts/pac_train.py \
    --epochs 20 \
    --batch-size 1 \
    --learning-rate 1e-4 \
    --in-channels 204 \
    --classes 2 \
    --dir-export data/export_miller \
    --csv-name morphea_image_metadata_anon.csv \
    --kfold-k 5 \
    --seed 2025
```

Arguments
- `--epochs`: Number of training epochs
- `--batch-size`: Mini-batch size
- `--learning-rate`: Optimiser learning rate
- `--in-channels`: Number of hyperspectral bands (default:204)
- `--classes`: Output classes (2=active/inactive)
- `--dir-export`: Directory containing exported lesion-control hyperspectral cubes
- `--csv-name`: Metadata CSV linking lesion and control cubes with activity labels
- `--amp`: Enable mixed precision (recommended for GPU)
- `--kfold-k`: Number of folds used for cross-validation
- `--seed:`Random seed for deterministic fold splitting

During training, the model learns a **shared-weight encoder** for lesion and control cubes, performs **vector feature fusion using lesion, control and absolute difference representations**, followed by a **small MLP classification head**.
Model checkpoints are saved after each epoch to:
```bash
outputs/runs/<run_id>/fold_<idx>/checkpoints/
```

---

## Evaluation Metrics

Model performance is evaluated using classification metrics, computed on the validation or test split:
- Accuracy
- Balanced Accuracy
- AUROC
- Recall (Sensitivity)
- Precision
- Specificity
- F1-score
- Confusion matrix counts (TP, TN, FP, FN)
- 
Evaluation is performed using:
```bash
python scripts/pac_evaluate.py \
    --ckpt outputs/runs/<run_id>/fold_<fold-idx>/checkpoints/best.pth \
    --dir-export data/export_miller \
    --csv-name morphea_image_metadata_anon.csv \
    --in-channels 204 \
    --classes 2 \
    --batch-size 1
```
Metrics are reported to the console and are designed to account for **class imbalance**, which is common in small medical datasets.


**Output**:
Predictions are written to:
```bash
outputs/preds/fold_<fold-idx>_predictions_val.csv
```
Each row corresponds to one lesion–control pair and contains:
- **pair_id**: Anonymised lesion identifier
- **y_true**: ground truth activity label
- **prob_class0**: Predicted probability for inactive class
- **prob_class1**: Predicted probability for active class
- **pred_class**: Final predicted class label (0 or 1)

---

## Dependencies

Core libraries:
- torch >= 1.13
- torchvision
- numpy
- Pillow
- tqdm
- matplotlib


---

## License and Attribution

The codebase was initially adapted from
https://github.com/milesial/Pytorch-UNet
which is released under **MIT License**.

All modifications, dataset integrations and experimental components were developed by **Liam Miller (2025/26)** as part of EE5115 Masters Project.

---

## References
- Ronneberger O., Fisher P. & Brox T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
- Milesial (2019). *Pytorch-UNet*. GitHub Repository.
