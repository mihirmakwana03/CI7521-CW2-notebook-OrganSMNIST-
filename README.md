# Medical Image Classification — OrganSMNIST+ (224×224)

**Kingston University · CI7521 Machine Learning & Deep Learning · Coursework 2**

Deep-learning system for multi-class classification of abdominal CT organ images from the MedMNIST+ OrganSMNIST dataset at 224×224 resolution. Compares 13 experiments across dense neural networks, CNNs, and transfer-learning backbones.

## Problem

Classify abdominal CT organ images into their organ class using the larger MedMNIST+ variant (`organsmnist_224`, ~783MB). 11 organ classes, grayscale 224×224, with moderate class imbalance.

## Approach

The notebook covers 7 investigation stages, mirroring the CW2 brief:

| Stage | Architecture | Purpose |
|-------|--------------|---------|
| **Q1** | Baseline NN — 1 hidden layer, 100 neurons | Floor-level reference |
| **Q2** | 5 improved MLPs | Depth/width, Dropout, BatchNorm, SGD+momentum, L2 with AdamW |
| **Q3** | Baseline CNN — 1 Conv block | Fair CNN floor |
| **Q4** | 5 improved CNNs | Deeper feature extractor, Dropout, BatchNorm, SGD-momentum, AdamW + wider filters |
| **Q5** | Transfer learning | MobileNetV2 and ResNet50 (ImageNet weights) |
| **Q6** | Comparative test-set evaluation | Best 6 models: accuracy, F1, precision, recall, confusion matrices |
| **Q7** | Data augmentation | Applied to best CNN, before/after comparison |

## Training decisions

- **EarlyStopping** on validation loss with `patience=5`, `restore_best_weights=True` — stopped runs reverting to the best epoch rather than the last
- **Normalisation** — pixel values scaled to [0,1]; for transfer learning, grayscale converted to 3-channel RGB to match ImageNet-pretrained inputs
- **Optimiser comparison** — Adam default for most runs; SGD+momentum and AdamW explored in targeted trials
- **Regularisation ablation** — isolated Dropout, BatchNorm, and L2 weight decay to see which actually helped on this dataset

## Key findings

- **Transfer learning dominated.** ResNet50 and MobileNetV2 both outperformed every model trained from scratch — the benefit of ImageNet features transferred well even to grayscale medical imagery (after conversion to 3 channels)
- **MobileNetV2 was the most stable learner** across epochs; ResNet50 achieved the strongest final test generalisation
- **MLPs plateaued quickly** — they can't capture spatial structure in images, so adding width/depth gave diminishing returns
- **CNN improvements were real but modest** — moving from baseline to deeper CNN + BatchNorm + Dropout added meaningful accuracy, but the gap to transfer learning stayed large
- **Data augmentation** on the best CNN closed part of the gap to transfer learning by reducing overfitting — augmented CNN generalised noticeably better on held-out test data

## Tech

```
Python · TensorFlow / Keras · MedMNIST · NumPy · Matplotlib · Seaborn · scikit-learn (metrics)
```

Pretrained models: `MobileNetV2`, `ResNet50` from `tensorflow.keras.applications` with ImageNet weights.

## Run

```bash
pip install tensorflow medmnist numpy pandas matplotlib seaborn scikit-learn
jupyter notebook CW2Group12.ipynb
```

The dataset is loaded via the official `medmnist` Python API — `OrganSMNIST(split=..., download=True, size=224)` handles the download automatically.

## Team

Group 12 · 4-person team · Individual contribution: model training, transfer learning implementation, test-set evaluation

## References

- [MedMNIST+ dataset (Zenodo)](https://zenodo.org/records/10519652)
- Yang et al., *MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification*

## Context

Coursework for CI7521 Machine Learning & Deep Learning at Kingston University, taught by Dr Jad Abbass. Part of the MSc Artificial Intelligence programme.
