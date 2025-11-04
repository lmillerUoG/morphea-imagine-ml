# EE5115 Thesis Project
### Deep Learning for Skin Lesion Segmentation using U-Net and Twin U-Net Architectures
- **Author:** Liam Miller
- **Supervisor:** Liam Kilmartin
- **School of Medicine Collaborators:** Dr. Finn Krewer, Dr. Lisa Kiely
- **Institution:** University of Galway
- **Class**: (ME) Electronic & Computer Engineering

---

## Project Overview

This repository contains the code and experiments for my EE5115 Masters Project, which investigates **deep learning methods for skin segmentation** using **U-Net** and **Twin U-Net** architectures.
The work focuses on using dermoscopic and hyperspectral (HSI) image data to accurately segment morphea lesions, leveraging supervised learning with dermatologist-annotated ground truth masks.

The project began by replicating a working U-Net model from an open-source baseline ([milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet)), followed by extensions including:
- Adaption for **supervised training** using ground-truth lesion masks.
- Development of a **Twin U-Net** model to process paired healthy control and lesion images.
- Performance evaluation using the **Dice Coeffincent** and **Intersection-over-Union (IoU)** metrics.

---

## Baseline Architecture

The baseline model is a **U-Net** architecture *(Ronneberger et al., 2015)*, consisting of:
- **Encoder (Downsampling path)**: series of convolutional and pooling layers that capture semantic features
- **Decoder (Upsampling path)**: mirror structure with skip connections that restore spatial detail
- **Output layer**: 1x1 convolution that outputs a per-pixel class probability map

---

## Repository Structure

```
morphea-imaging-ml/
|   .gitignore
|   README.md
|   requirements.txt
|
+---checkpoints
|   \---unet
|       \---checkpoints
+---configs
|       unet_baseline.yaml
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
|   |           .gitkeep
|   |
|   \---preds
|       \---unet
|           |   .gitkeep
|           |
|           \---masks
+---scripts
|       evaluate_unet.py
|       predict_unet.py
|       train_unet.py
|
+---src
|   |   __init__.py
|   |
|   +---data
|   |       baseline_dataloading.py
|   |       __init__.py
|   |
|   +---models
|   |   |   __init__.py
|   |   |
|   |   \---baseline_unet
|   |           unet_model.py
|   |           unet_parts.py
|   |           __init__.py
|   |
|   \---utils
|           metrics_unet.py
|           visualise.py
|           __init__.py
|
\---third_party
        milesial-UNet-LICENSE.txt
```

---

## Installation and Setup

### 1. Clone this repository
```bash
git clone https://github.com/lmillerUoG/morphea-imaging-ml
cd morphea-imaging-ml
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

### 4. Setup dataset
Can begin testing using publicly available datasets: 
**ISIC 2016 Task 1** or **ISIC 2018 Task 1**

Organise files as:
```
data/
|- imgs/
\- masks/
```

---

## Training the Model

To train the baseline U-Net
```bash
python scripts/train_unet.py --epochs 5 --batch-size 2 --scale 0.5 --classes 1
```

Arguments
- `--epochs`: Number of training epochs
- `--batch-size`: Mini-batch size
- `--scale`: Downscale factor (0.5 halves image resolution)
- `--classes`: Output classes (1 for binary segmentation)
- `--amp`: Enable mixed precision (recommended for GPU)

---

## Prediction

After training completes:
```bash
python scripts/predict_unet.py \
    -m checkpoints/unet/checkpoint_epoch5.pth \
    -i data/imgs/ISIC_0000000.jpg \
    -o outputs/preds/unet/masks/output_mask.png
```
This loads the trained model and outputs a segmentation mask.

---

## Evaluation Metrics

Model performance is tracked using:
- Dice Coefficient (F1 score for segmentation)
- Intersection-over-Union (IoU)
Evaluation is performed automatically during validation in `scripts\evaluate_unet.py`.

---

## Dependencies

Core libraries:
- torch >= 1.13
- torchvision
- numpy
- Pillow
- tqdm
- matplotlib

For logging and experiments:
- wandb

---

## Future Work
- Implement and train the **Twin U-Net** architecture using paired healthy and lesion images
- Use hyperspectral modality for HSE dataset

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
