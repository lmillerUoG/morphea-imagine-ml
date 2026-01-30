# EE5115 Thesis Project
### Automated Classification of Dermatological Scars using Machine Learning
- **Author:** Liam Miller
- **Supervisor:** Liam Kilmartin
- **School of Medicine Collaborators:** Dr. Finn Krewer, Dr. Lisa Kiely
- **Institution:** University of Galway
- **Class**: (ME) Electronic & Computer Engineering

---

## Project Overview

This repository contains the code and experiments for my EE5115 Masters Project, which investigates deep learning-based classification of morphea lesion activity using hyperspectal imaging (HSI).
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

The baseline model is a **U-Net** architecture *(Ronneberger et al., 2015)*, consisting of:
- **Encoder (Downsampling path)**: series of convolutional and pooling layers that capture semantic features
- **Decoder (Upsampling path)**: mirror structure with skip connections that restore spatial detail
- **Output layer**: 1x1 convolution that outputs a per-pixel class probability map

---

## Paired Activity Classifier Architecture
The paired Activity classifier is the core model of this project designed for binary classification.

The Twin U-Net extends the standard U-Net design to enable paired-input learning for lesion activity classification.

**Forward Pass**:
### Input Structure
Each sample consists of a paired hyperspectral input:
- Lesion cube: morphea region
- Control cube: matched healthy skin region
Both inputs have shape: *(B, C, H, W)*    where C = 204 spectral bands

### Shared Encoder (Downsampling)
Both lesion and control inputs are passed through the **same encoder network with shared weights**.
This encoder is structurally inspired by U-Net's contracting path but **changes at the bottleneck**.

Each encoder stage consists of:
- Two 3x3 convolutions
- Group Normalisation
- ReLU activation
- Maxpooling for spatial downsampling

### Late Feature Fusion
Feature fusion is used only at the bottleneck, where spatial resolution is lowest and semantic abstraction is highest.
Fusion is performed via: *fd = |fm - fc|*
The absoulte difference models how lesion features differ from healthy tissue.

A 1x1 convolution is then applied to mix channels while preseving spatial structure.

### Classification Head
The fused represtation is converted into global prediction using:
- Adaptive global average pooling
- Flattening
- Fully connected layer
  
This produces logits for:
- Class 0: inactive morphea
- Class 1: active morphea

There is no decoder (upsampling path) or pixel-wise output.

---

## Training Objective and Backpropagation
The model is trained using **weighted cross-entropy loss** to account for class imbalance.
Training steps:
1. Paired forward pass through shared encoder
2. Bottlneck fusion using absolute difference
3. Global pooling and classification
4. Loss computation
5. Backpropagation through:
   - classification head
   - fusion layer
   - shared encoder
6. Gradient clipping for stability
7. Optimiser update

Optimiser details:
- RMSProp optimiser with momentum
- Weight decay regularisation
- Learning rate scheduling driven by **balanced accuracy**

---

## Repository Structure

```
morphea-imaging-ml/
|   README.md
|   requirements.txt
|
+---checkpoints
|   +---unet
|   |   \---checkpoints
|   |
|   \---twin_unet
|
+---configs
|       twin_unet.yaml
|
+---data
|   +---imgs
|   |       .gitkeep
|   |
|   \---masks
|           .gitkeep
|
+---notebooks
+---outputs
|   +---logs
|   |   \---unet
|   |   
|   |
|   \---preds
|       \---unet
|           \---masks
+---scripts
|   |
|   +---baseline_unet
|   |       train_unet.py
|   |       evaluate_unet.py
|   |       predict_unet.py
|   |
|   \---twin_unet
|           train_twin_unet.py
|           evaluate_twin_unet.py
|
+---src
|   |
|   +---data
|   |       baseline_dataloading.py
|   |       imagine_export_pairs.py
|   |       paired_transforms.py
|   |
|   +---models
|   |   |
|   |   +---baseline_unet
|   |   |       unet_model.py
|   |   |       unet_parts.py
|   |   |
|   |   \---twin_unet
|   |           twin_unet_model.py
|   |           twin_unet_parts.py
|   |
|   \---utils
|           metrics_unet.py
|           visualise.py
|
\---third_party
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
These cubes are generated during a processing stage using dermatologist provided mask to extract lesion and control regions. Preprocessing scripts are not run as part of model training.

---

## Training the Model

To train the Twin U-Net model for morphea activity classification (active vs inactive) using paired hyperspectral lesion–control data:
```bash
python scripts/twin_unet/train_twin_unet.py \
    --epochs 20 \
    --batch-size 1 \
    --learning-rate 1e-4 \
    --in-channels 204 \
    --classes 2 \
    --dir-export data/export_miller \
    --csv-name morphea_image_metadata_anon.csv \
    --kfold-k 5 \
    --kfold-idx 0 \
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
- `--fold-idx`: Index of the fold used for validation *(0 ... kfold-k - 1)*
- `--seed:`Random seed for deterministic fold splitting

During training, the model learns a **shared-weight encoder** for lesion and control cubes, performs **late feature fusion via absolute difference**, and applies a **top-k spatial pooling classification head**.
Model checkpoints are saved after each epoch to:
```bash
checkpoints/twin_unet/fold_<fold-idx>/
```

---

## Evaluation Metrics

Model performance is evaluated using classification metrics, computed on the validation or test split:
- Accuracy
- Balanced Accuracy
- Recall (Sensitivity)
- Precision
- Specificity
- F1-score
- Confusion matrix counts (TP, TN, FP, FN)
- 
Evaluation is performed using:
```bash
python scripts/twin_unet/evaluate_twin_unet.py \
    --ckpt checkpoints/twin_unet/checkpoint_epoch10.pth \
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
outputs/preds/twin_unet/predictions_<fold-idx>_predictions_val.csv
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

## Future Work
- Scale images in setup
- Scale variation for augmentation
- Reintroduce a separate test set
- Output visuals for monitoring

## License and Attribution

The codebase was initially adapted from
https://github.com/milesial/Pytorch-UNet
which is released under **MIT License**.

All modifications, dataset integrations and experimental components were developed by **Liam Miller (2025/26)** as part of EE5115 Masters Project.

---

## References
- Ronneberger O., Fisher P. & Brox T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
- Milesial (2019). *Pytorch-UNet*. GitHub Repository.
