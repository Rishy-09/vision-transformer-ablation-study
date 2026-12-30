# Vision Transformer Ablation Study

[![Kaggle](https://img.shields.io/badge/Kaggle-Executed%20Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/namanchanana/patchwise-transformer-vision-ablation-study)
![PyTorch](https://img.shields.io/badge/PyTorch-Vision-EE4C2C?logo=pytorch&logoColor=white)
![CIFAR-10](https://img.shields.io/badge/Dataset-CIFAR--10-6C63FF)
![Best Accuracy](https://img.shields.io/badge/Best%20Accuracy-73.77%25-success)
![License](https://img.shields.io/github/license/Rishy-09/vision-transformer-ablation-study)
![Last Commit](https://img.shields.io/github/last-commit/Rishy-09/vision-transformer-ablation-study)

A controlled ablation study of positional encoding, pooling strategy, and encoder depth in a compact Vision Transformer trained on CIFAR-10.

The project implements a patchwise Transformer encoder from scratch in PyTorch and evaluates how individual architectural choices affect classification performance, training efficiency, and learned attention.

> **Best result:** the 2-layer shallow Transformer achieved **73.77% test accuracy**, outperforming the 4-layer baseline by **3.98 percentage points** while reducing training time.

[Run on Kaggle](https://www.kaggle.com/code/namanchanana/patchwise-transformer-vision-ablation-study) · [Research Report](docs/research-report.md) · [Experiment Results](results/)

---

## Research Question

How do specific structural choices affect a compact Vision Transformer for image classification?

The study isolates three architectural variables:

- 2D positional encoding
- pooling strategy
- Transformer encoder depth

Each experiment changes one structural component relative to the baseline.

---

## Architecture

```text
CIFAR-10 Image
     |
     v
Resize to 224 x 224
     |
     v
16 x 16 Non-overlapping Patches
     |
     v
196 Patch Tokens
     |
     v
256-D Patch Embeddings
     |
     v
2D Positional Information
     |
     v
Transformer Encoder
8 Attention Heads
MLP Ratio = 4
     |
     v
Learned Attention Pooling
     |
     v
10-Class Classifier
```

The implementation is available as both a standalone Python experiment runner and an executed Kaggle notebook.

---

## Ablation Experiments

| ID     | Experiment                | Structural Change                                   |
| ------ | ------------------------- | --------------------------------------------------- |
| **A0** | Full Model                | Baseline architecture                               |
| **A1** | No 2D Positional Encoding | Removes positional information                      |
| **A2** | CLS Token Pooling         | Replaces learned attention pooling with CLS pooling |
| **A3** | Shallow Transformer       | Reduces encoder depth from 4 layers to 2            |

All other experimental settings are held as consistent as possible to isolate the effect of each change.

---

## Results

| Experiment                   | Test Accuracy |   F1 Score |    ROC-AUC | Training Time |
| ---------------------------- | ------------: | ---------: | ---------: | ------------: |
| **A3 - Shallow Transformer** |    **73.77%** | **0.7378** | **0.9621** | **~24.2 min** |
| A0 - Full Model              |        69.79% |     0.6955 |     0.9557 |     ~34.0 min |
| A1 - No 2D Position          |        63.74% |     0.6353 |     0.9393 |     ~33.7 min |
| A2 - CLS Token Pooling       |        10.00% |     0.0182 |     0.5002 |     ~17.1 min |

### Main observations

**Shallower performed better.**  
Reducing encoder depth from four layers to two improved test accuracy from 69.79% to 73.77% while also reducing training time.

**Positional information mattered.**  
Removing 2D positional encoding reduced accuracy to 63.74%, indicating that spatial location information contributed meaningfully to classification.

**The CLS-pooling variant failed in this configuration.**  
A2 remained near random CIFAR-10 performance. This result reflects the specific implementation and training configuration used here and should not be interpreted as evidence that CLS-token pooling is generally ineffective.

---

## Training & Evaluation

The experiment pipeline includes:

- deterministic seeding
- CIFAR-10 preprocessing
- train/validation/test splits
- custom patch embedding
- multi-head Transformer encoder
- learned attention pooling
- early stopping
- classification metrics
- confusion matrices
- multiclass ROC curves
- training curves
- attention visualization
- experiment-specific configuration and artifact saving

Metrics include:

- accuracy
- precision
- recall
- F1 score
- ROC-AUC
- training time

---

## Experiment Artifacts

Every ablation has its own reproducible result directory:

```text
results/
├── A0_full_model/
├── A1_no_2d_positional/
├── A2_cls_token_pooling/
├── A3_shallow_transformer/
└── ablation_summary.csv
```

Experiment directories contain artifacts such as:

```text
config.json
metrics.json
history.csv
classification_report.txt
accuracy_curve.png
loss_curve.png
confusion_matrix.png
roc_curves.png
attention_examples.png
```

This preserves both the aggregate comparison and the evidence behind each result.

---

## Visual Results

### Baseline Confusion Matrix

![Baseline confusion matrix](results/A0_full_model/confusion_matrix.png)

### Shallow Transformer Training

![Shallow Transformer accuracy](results/A3_shallow_transformer/accuracy_curve.png)

### Shallow Transformer ROC Curves

![Shallow Transformer ROC curves](results/A3_shallow_transformer/roc_curves.png)

### Attention Examples

![Attention examples](results/A3_shallow_transformer/attention_examples.png)

---

## Project Structure

```text
vision-transformer-ablation-study/
|
+-- src/
|   +-- train_ablation.py
|
+-- notebooks/
|   +-- patchwise-transformer-vision-ablation-study.ipynb
|
+-- results/
|   +-- A0_full_model/
|   +-- A1_no_2d_positional/
|   +-- A2_cls_token_pooling/
|   +-- A3_shallow_transformer/
|   +-- ablation_summary.csv
|
+-- docs/
|   +-- figures/
|   +-- research-report.md
|
+-- requirements.txt
+-- .gitignore
+-- README.md
```

---

## Getting Started

### Install

```bash
git clone https://github.com/<your-username>/vision-transformer-ablation-study.git
cd vision-transformer-ablation-study

python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Run the Experiment

The standalone implementation is:

```text
src/train_ablation.py
```

View its CLI options with:

```bash
python src/train_ablation.py --help
```

The script downloads CIFAR-10 through `torchvision`, so the dataset is intentionally not committed to the repository.

You can also inspect or reproduce the complete study through the executed Kaggle notebook:

**[Patchwise Transformer Vision Ablation Study on Kaggle](https://www.kaggle.com/code/namanchanana/patchwise-transformer-vision-ablation-study)**

---

## Tech Stack

| Component              | Technology           |
| ---------------------- | -------------------- |
| Deep Learning          | PyTorch              |
| Vision Data            | torchvision          |
| Dataset                | CIFAR-10             |
| Metrics                | scikit-learn         |
| Numerical Computing    | NumPy                |
| Experiment Analysis    | pandas               |
| Visualization          | Matplotlib / Seaborn |
| Interactive Experiment | Kaggle / Jupyter     |

---

## Interpretation

The experiments suggest that increased architectural complexity did not automatically improve performance for this compact CIFAR-10 setting.

The strongest configuration used fewer Transformer layers than the baseline, suggesting that the deeper baseline may have been unnecessarily complex for the available task and training regime.

The positional-encoding ablation also demonstrates that spatial information remains important when an image is represented as an unordered sequence of patches.

These findings are specific to the dataset, architecture, optimization settings, and experimental budget used in this study.

---

## Limitations

- Experiments use CIFAR-10 only.
- Images are resized substantially above their native resolution.
- The study evaluates a limited set of architectural ablations.
- Hyperparameter tuning was intentionally limited.
- The CLS-token result may reflect implementation or optimization sensitivity.
- Results should not be generalized to larger Vision Transformer architectures without additional experiments.

---

## Future Work

- Evaluate on CIFAR-100 or Tiny ImageNet
- Compare additional positional-encoding strategies
- Test multiple embedding dimensions and attention-head counts
- Benchmark against CNN and standard ViT baselines
- Run multiple random seeds and report confidence intervals
- Investigate the CLS-token failure mode
- Profile parameter count, FLOPs, and inference latency
- Explore hybrid convolutional patch embeddings

---

## Documentation

For the longer project discussion and research interpretation:

**[Read the Research Report](docs/research-report.md)**

For the fully executed experiment:

**[Open the Kaggle Notebook](https://www.kaggle.com/code/namanchanana/patchwise-transformer-vision-ablation-study)**

---

## Author

**Naman Chanana**

Ablation study exploring architectural tradeoffs in compact Vision Transformers for image classification.

---

## License

This project is released under the [MIT License](LICENSE).
