# Real-World Digit Recognition System

A deep learning project that trains a custom CNN on 290K+ images using MNIST, random color augmentation, and a custom handwritten digit dataset. Achieves 98.56% test accuracy and generalizes to real-world images. Deployed as an interactive web app using Gradio.

## Project Structure

| File | Description |
|---|---|
| `own_model_v2.py` | Train the model from scratch |
| `training_best_model_v2.py` | Retrain the best model on the full dataset |
| `final_model_v2.py` | Run inference on images |
| `app.py` | Gradio web app for real-time predictions |
| `best_model_v2.pt` | Saved model weights |
| `own_dataset/` | Custom handwritten digit images |

## Dataset

- **MNIST** — 60,000 grayscale training images (0-9)
- **Colorized MNIST** — 3 random color augmented copies of MNIST (180,000 images)
- **Custom dataset** — 52,000 augmented images from 50+ handwritten digit photos

**Total training data: 292,000 images**

## Model Architecture

Custom CNN with:
- 8 convolutional layers
- 3 MaxPool layers
- AdaptiveAvgPool2d
- 2 fully connected layers (4096 units each)
- Input: 3-channel RGB, 28x28

## Results

| Metric | Value |
|---|---|
| Validation Accuracy | 97.68% |
| Test Accuracy | 98.56% |
| Real-world images (4 test images) | 4/4 correct |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision albumentations opencv-python gradio
```

## Training

```bash
# Train from scratch
python3 own_model_v2.py

# Retrain best model on full dataset
python3 training_best_model_v2.py
```

## Inference

```bash
# Run on test images
python3 final_model_v2.py

# Launch web app
python3 app.py
```

## Augmentation Pipeline

- Random colorization (random digit and background colors)
- Affine transforms (translation, rotation)
- Color jitter, sharpening, Gaussian blur, motion blur, Gaussian noise
- Horizontal/vertical flips
