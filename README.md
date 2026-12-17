# Handwritten digits recognition (ResNet-12 on MNIST)

A modern deep learning revisit to a classic computer vision problem, replacing an early KNN baseline with a custom 12-layer Residual Network (ResNet) built in TensorFlow/Keras, achieving **99.51% test accuracy** on the MNIST dataset.

---

## Project story

A year ago, during the *Introduction to Information Technology* course at HCMUS, my team worked on a handwritten digit recognition project. Without prior knowledge of Machine Learning, we implemented a basic model using K-Nearest Neighbors (KNN) algorithm. The outcome was extremely disappointing, where both training and inference times were painfully slow, and prediction accuracy fell well below expectations.

One year later, I armed with foundational knowledge in Machine Learning and Deep Learning, then I returned to this problem with a modern approach. While I also experimented with a Vision Transformer (ViT) architecture, it did not outperform a convolutional approach on a dataset of this scale. Consequently, this repository showcases a custom **12-layer ResNet-style CNN** that delivers both fast convergence and high accuracy.

---

## Dataset

- Source: [MNIST Dataset (Kaggle)](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) / loaded directly via `tf.keras.datasets.mnist`
- Data split:
  - Training set: 54,000 images `28 x 28 x 1`
  - Validation set: 6,000 images `28 x 28 x 1`, 10% split from original train set
  - Test set: 10,000 images `28 x 28 x 1`
- Preprocessing: Pixel values normalized to $[0, 1]$ and reshaped to include a single grayscale channel.

---

## Model architecture

The model `12_Layer_ResNet` is inspired by ResNet and consists of:
- Initial block: `Conv2D(32, 3 x 3)` -> `BatchNormalization` -> `ReLU`
- 5 Residual Blocks (with L2 regularization `1e-4` and `1 x 1` projection shortcuts where dimensions change):
  - 1 block with 32 filters `28 x 28`
  - 2 blocks with 64 filters downsampled to `14 x 14`
  - 2 blocks with 128 filters downsampled to `7 x 7`
- Classification Head: `GlobalAveragePooling2D` -> `Dense(10, activation='softmax')`
- Parameters: `680,650` total (`678,538` trainable, `2,112` non-trainable)

---

## Training and Results

- Optimizer: Adam (initial learning rate `lr = 0.001`)
- Loss function: Sparse categorical cross-entropy
- Batch size / epochs: `128` / `15`
- Callbacks:
  - `EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)`
  - `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2)`

| Metric | Value |
| :--- | :--- |
| Best Validation Accuracy | **99.48%** (Epoch 14) |
| Best Validation Loss | **0.0394** (Epoch 14) |
| Test Accuracy | **99.51%** |
| Test Loss | **0.0386** |

The notebook also includes:

- Training and validation accuracy/loss curves.
- Intermediate feature map visualizations (up to 8 channels per layer) across convolutional and residual layers to interpret what the network learns.

---

## Technology stack

- Python 3
- TensorFlow / Keras
- NumPy
- Matplotlib

---

## How to run

1. Clone the repository:

  ```bash
   git clone https://github.com/LeatuyrBertyk/Handwritten-Digits-Recognition
   cd https://github.com/LeatuyrBertyk/Handwritten-Digits-Recognition
   ```

2. Open and run the Jupyter Notebook (locally or on [Google Colab](https://colab.research.google.com/)) to reproduce preprocessing, training, evaluation, and feature map visualizations.
