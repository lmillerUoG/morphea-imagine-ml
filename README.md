# EE5115 Thesis Project
### Automated Classification of Dermatological Scars using Machine Learning
- **Author:** Liam Miller
- **Supervisor:** Liam Kilmartin
- **School of Medicine Collaborators:** Dr. Finn Krewer, Dr. Lisa Kiely
- **Institution:** University of Galway
- **Class**: (ME) Electronic & Computer Engineering

---

## Project Overview

This repository contains the code and experiments for my EE5115 Masters Project, which investigates deep learning methods for morphea lesion analysis using **U-Net** and **Twin U-Net** architectures.
The project addresses two related but distinct tasks:
1. **Lesion segmentation**, using an adapted baseline U-Net architecture applied to RGB dermoscopic imagery.
2. **Lesion activity classification (active vs inactive morphea)**, using a Twin U-Net–based model operating on paired hyperspectral (HSI) lesion–control image data.
Hyperspectral imaging provides detailed spectral reflectance information across **204 wavelength bands** which allows analysis of subtle tissue differences that are not visible in standard RGB imaging. For the classification task, each morphea lesion is paired with a matched healthy region to allow the model to learn relative spectral differences between diseased and healthy tissue.

The project began by replicating a working U-Net segmentation baseline model from an open-source implementation ([milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet)). Building on this foundation, the work was extended to include:
- Development of a **Twin U-Net classifier** with shared encoder weights to process **paired lesion-control hyperspectral cubes**.
- Implementation of **deterministic, stratified splitting** suitable for small medical datasets.
- Evaluation using class-sensitive metrics such as recall, precision, balanced accuracy and F1-score.
Ground-truth lesion masks are used during preprocessing to extract lesion and control regions from hyperspectral images, but not provided as inputs to the classification  model to ensure that predictions are based solely on spectral information.

---

## Baseline Architecture

The baseline model is a **U-Net** architecture *(Ronneberger et al., 2015)*, consisting of:
- **Encoder (Downsampling path)**: series of convolutional and pooling layers that capture semantic features
- **Decoder (Upsampling path)**: mirror structure with skip connections that restore spatial detail
- **Output layer**: 1x1 convolution that outputs a per-pixel class probability map

---

## Twin U-Net Architecture

The Twin U-Net extends the standard U-Net design to enable paired-input learning for lesion activity classification.

Key characteristics of the Twin U-Net include:
- **Two parallel input branches**, receiving:
  - a morphea lesion hyperspectral cube
  - a matched healthy control hyperspectral cube
- **Shared encoder weights** across both branches to make sure a common feature representation and encouraging the network to on **relative spectral differences** rather than absolute intensity values.
- **Feature fusion** at the bottleneck, combining information from lesion and control pathways.
- A **classification head** that outputs a binary prediction indicating whether the lesion is **active or inactive**.
The architecture is designed to utilise paired medical data while controlling model complexity in a small sample setting.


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
|       unet_baseline.yaml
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
|           predict_twin_unet.py
|
+---src
|   |
|   +---data
|   |       baseline_dataloading.py
|   |       imagine_export_pairs.py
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
git clone https://github.com/lmillerUoG/morphea-imaging-ml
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

#### Baseline (Segmentation)
Can begin testing using publicly available datasets: 
**ISIC 2016 Task 1** or **ISIC 2018 Task 1**

Organise files as:
```
data/
|- imgs/
\- masks/

```
#### Twin U-Net (Classification)
The Twin U-Net operates on pre-exported hyperspectral lesion-control cube pairs in ENVI format (.dat/.hdr).
These cubes are generated during a processing stage using dermatologist provided mask to extract lesion and control regions. Preprocessing scripts are not run as part of model training.

---

## Training the Model

To train the Twin U-Net model for morphea activity classification (active vs inactive) using paired hyperspectral lesion–control data:
```bash
python scripts/twin_unet/train_twin_unet.py \
    --epochs 10 \
    --batch-size 1 \
    --learning-rate 1e-3 \
    --in-channels 204 \
    --classes 2 \
    --dir-export data/export_miller \
    --csv-name morphea_image_metadata_anon.csv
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

During training, the model learns a **shared-weight encoder** for lesion and control cubes, performs **late feature fusion via absolute difference**, and applies a **top-k spatial pooling classification head**.
Model checkpoints are saved after each epoch to:
```bash
checkpoints/twin_unet/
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
---

## Prediction

After training, predictions can be generated for any dataset split (train, val, or test) and exported to CSV:
```bash
python scripts/twin_unet/predict_twin_unet.py \
    --model checkpoints/twin_unet/checkpoint_epoch10.pth \
    --dir-export data/export_miller \
    --csv-name morphea_image_metadata_anon.csv \
    --subset test \
    --in-channels 204 \
    --classes 2 \
    --batch-size 1
```
**Output**:
Predictions are written to:
```bash
outputs/preds/twin_unet/predictions_<subset>.csv
```
Each row corresponds to one lesion–control pair and contains:
- **pair_id**: Anonymised lesion identifier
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
- Dataset augmentation
- Combine predict and evaluate scripts

## License and Attribution

The codebase was initially adapted from
https://github.com/milesial/Pytorch-UNet
which is released under **MIT License**.

All modifications, dataset integrations and experimental components were developed by **Liam Miller (2025)** as part of EE5115 Masters Project.

---

## References
- Ronneberger O., Fisher P. & Brox T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
- Milesial (2019). *Pytorch-UNet*. GitHub Repository.
- ISIC Archive: *International Skin Imaging Collaboration* - https://isic-archive.com
