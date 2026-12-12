# FER-2013: Practical Customization in Deep Learning
**Author:** Erin Whiting  
**Project:** TensorFlow/Keras facial-expression classification with custom activations, layers, losses, and metrics.

## Overview
This project compares a baseline CNN, an augmented CNN, frozen and fine-tuned EfficientNetB0 transfer learning, and a CustomNet on FER-2013. It evaluates classification performance and investigates custom Swish/HardSwish activations, ResidualConv and squeeze-and-excitation layers, label smoothing, focal loss, and macro F1. The use case is exploratory assistive HCI and kiosk analytics, not definitive emotion inference.

## Dataset
Download the [FER-2013 folderized dataset](https://www.kaggle.com/datasets/msambare/fer2013). It contains 48×48 grayscale facial images across seven expression classes. Extract the provided `train/` and `test/` directories into `data/` without merging the partitions. The notebook creates an 80/20 train/validation split from `data/train` with seed 42 and reserves `data/test` for final evaluation. Folder names determine the class-index order.

## Repository Layout
- `notebooks/FER2013_Final_Project.ipynb` — data loading, training, ablations, evaluation, and export.
- `src/custom_components.py` — reusable Keras custom components.
- `tests/test_custom_components.py` — shape, numerical, metric, and gradient tests.
- `.github/workflows/tests.yml` — automated unit tests.
- `artifacts/results/` — model comparison, ablation, and efficiency CSV tables.
- `artifacts/plots/` — confusion matrix and other saved plots.
- `checkpoints/` — local model checkpoints and exports (may be Git-ignored).
- `logs/` — local TensorBoard training logs (may be Git-ignored).
- `report.md` — concise final report.

## Environment Setup
Use a compatible Python installation (the project was developed in a Windows VS Code virtual environment). From the repository root:

1. Create the environment: `python -m venv venv`
2. Activate in Windows Command Prompt: `venv\Scripts\activate` (PowerShell: `.\venv\Scripts\Activate.ps1`)
3. Install dependencies: `python -m pip install -r requirements.txt`
4. Install the test runner if not listed: `python -m pip install pytest`
5. Place the extracted dataset in `data/train/` and `data/test/`.
6. Open `notebooks/FER2013_Final_Project.ipynb` in VS Code and select the `venv` Python kernel.

## Run Commands
Run from the repository root unless noted:

- Run automated tests: `python -m pytest tests/ -v`
- Open the notebook in VS Code: `code notebooks/FER2013_Final_Project.ipynb`
- Start TensorBoard (when logs exist): `tensorboard --logdir logs`

## Reproducibility and Preprocessing
- Seed: 42 for Python/NumPy/TensorFlow.
- Batch size: 64; CNN input: 48×48×1.
- Normalize to [0,1], then standardize using the training-set mean and standard deviation.
- EfficientNetB0 input: 224×224×3, grayscale converted to RGB and pixels restored to [0,255] (its preprocessing is built into the model).
- Optimizer: Adam; main CNN initial learning rate 0.001 with cosine decay; fine-tuning learning rate 0.00001.
- Ablation settings: 5-epoch limit, Adam learning rate 0.001, same split and seed.
- Early stopping and best-validation checkpoints were used for main models. Actual epoch counts can be checked in notebook history.

## Model Comparison (Test Set)
| Model | Accuracy | Macro F1 | Top-5 accuracy |
|---|---:|---:|---:|
| Baseline CNN | **0.5389** | **0.4489** | **0.9748** |
| Augmented CNN | 0.3026 | 0.2075 | 0.9283 |
| Transfer Frozen | 0.5113 | 0.4223 | 0.9681 |
| Transfer Fine-Tuned | 0.1585 | 0.0884 | 0.7288 |
| CustomNet | 0.4019 | 0.2847 | 0.9478 |

## Required Ablations (Best Validation Accuracy)
### Activation
| ReLU | Swish | HardSwish |
|---:|---:|---:|
| **0.2729** | 0.2641 | 0.2581 |

### Loss
| Cross-Entropy | Label Smoothing (ε=0.1) | Focal (γ=2) |
|---:|---:|---:|
| 0.5036 | **0.5097** | 0.4814 |

### Layer
| Architecture | Validation accuracy | Parameters |
|---|---:|---:|
| CNN | 0.3114 | 28,647 |
| CNN + Residual | **0.3161** | 28,648 |
| CNN + Residual + SE | 0.2959 | 28,810 |

The experiments are single-seed runs; small differences should not be interpreted as statistically significant. The activation/layer ablation architectures differ from the main baseline.

## Evaluation and Artifacts
- `artifacts/results/model_comparison.csv`
- `artifacts/results/activation_ablation.csv`
- `artifacts/results/loss_ablation.csv`
- `artifacts/results/layer_ablation.csv`
- `artifacts/results/efficiency_comparison.csv` (accuracy, F1, top-5, parameters, saved-file size, latency)
- `artifacts/plots/confusion_matrix.png` (if saved)
- `checkpoints/best_model.keras` and optional SavedModel export
- `logs/` for TensorBoard runs


## Findings and Recommendation
The baseline CNN was the best observed model by test accuracy (53.89%) and macro F1 (0.4489). Label smoothing slightly improved validation accuracy in its ablation; adding SE did not help in the tested configuration. The sharp fine-tuning performance decline needs investigation. Use the baseline as the provisional deployment candidate, subject to measured size and latency. The notebook includes a classification report and confusion matrix; the report discusses limitations and error analysis.

## Tests and Continuous Integration
Run `python -m pytest tests/ -v`. Tests cover custom activation/layer shapes, numerical outputs, loss behavior, macro F1, and gradient flow. `.github/workflows/tests.yml` should execute the same suite on push and pull request. 
## Report
See [Final report](report.md).

## Submission
- Repository: [erinwhiting/fer2013-tf-customization-final](https://github.com/erinwhiting/fer2013-tf-customization-final)
- Grading commit: b9a680f361bd8917018711a548b5aa0a690d8edb
- Submission tag/release: `v1.0-submission` 
- Repository visibility: Public
