# Final Report: Practical Customization in Deep Learning on FER-2013
**Erin Whiting | TensorFlow/Keras Final Project**

## Project Overview and Methods
This project investigated facial-expression classification for assistive human-computer interaction and kiosk analytics using FER-2013, a dataset of 48×48 grayscale face images labeled with seven expressions: angry, disgust, fear, happy, neutral, sad, and surprise. The original train/test partition was preserved, with 20% of the training partition reserved for validation using seed 42. Images for CNN models were normalized to [0,1] and standardized using statistics from the training subset. For EfficientNetB0, grayscale images were converted to RGB, resized to 224×224, and provided in its expected [0,255] range.

The experiments compared a baseline CNN, an augmented CNN, ImageNet-pretrained EfficientNetB0 (frozen and fine-tuned), and CustomNet. CustomNet incorporated Swish and HardSwish activations, ResidualConv, and squeeze-and-excitation (SE) layers. Additional custom components included label-smoothed cross-entropy, focal loss, and streaming macro F1. Augmentation used random horizontal flips, rotation, zoom, and contrast. Training used Adam, batch size 64, seed 42, and validation monitoring with early stopping and checkpointing for the main models. The CNN training configuration used an initial learning rate of 0.001 with cosine decay; transfer fine-tuning used 0.00001. Ablations used Adam at 0.001 with a five-epoch limit, holding seed, data splits, and training settings consistent within each experiment.

## Main Model Results
| Model | Test accuracy | Macro F1 | Top-5 accuracy |
|---|---:|---:|---:|
| **Baseline CNN** | **53.89%** | **0.4489** | **97.48%** |
| Augmented CNN | 30.26% | 0.2075 | 92.83% |
| EfficientNetB0, frozen | 51.13% | 0.4223 | 96.81% |
| EfficientNetB0, fine-tuned | 15.85% | 0.0884 | 72.88% |
| CustomNet | 40.19% | 0.2847 | 94.78% |

The baseline CNN achieved the highest observed test accuracy and macro F1, while the frozen EfficientNetB0 was competitive. Fine-tuning sharply reduced performance in this run, suggesting a training or configuration issue worth investigating. Augmentation and CustomNet also underperformed the baseline in the tested configurations.

## Ablation Results and Takeaways
**Activation (best validation accuracy)**

| ReLU | Swish | HardSwish |
|---:|---:|---:|
| **27.29%** | 26.41% | 25.81% |

**Loss (best validation accuracy)**

| Cross-entropy | Label smoothing (ε=0.1) | Focal (γ=2) |
|---:|---:|---:|
| 50.36% | **50.97%** | 48.14% |

**Layer configuration (best validation accuracy)**

| Architecture | Accuracy | Parameters |
|---|---:|---:|
| CNN | 31.14% | 28,647 |
| CNN + ResidualConv | **31.61%** | 28,648 |
| CNN + ResidualConv + SE | 29.59% | 28,810 |

ReLU performed best in the activation comparison. Label smoothing improved validation accuracy by 0.61 percentage points over cross-entropy, possibly by reducing overly confident predictions. ResidualConv improved accuracy by 0.47 points over the comparable CNN, but adding SE reduced accuracy by 2.02 points relative to ResidualConv alone. The ablation models were smaller than the main baseline, so their absolute scores are not directly comparable with the main-model scores. These single-seed results establish observed differences, not statistical significance.

## Error Analysis, Efficiency, and Recommendation
The baseline's macro F1 (0.4489) was lower than its overall accuracy (0.5389), indicating that accuracy alone does not capture performance across all seven classes. The notebook's classification report and confusion matrix provide per-class precision, recall, F1, and classification-error patterns. Uneven class performance is a concern for practical use, particularly when expressions are visually similar or less represented. Parameter counts, saved-model sizes, and single-image inference latency are recorded in `artifacts/results/efficiency_comparison.csv` for evaluating accuracy-versus-efficiency tradeoffs.

**Recommendation:** The baseline CNN is the preferred candidate based on the observed test accuracy and macro F1. Its deployment suitability should also be judged against the measured latency and file size, rather than accuracy alone. Future improvements should investigate the fine-tuning performance drop, class imbalance, augmentation strength, and repeated-seed experiments. Predicted facial expressions should not be treated as definitive evidence of a person's internal emotional state.

**Dataset:** [FER-2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)  
**Supporting materials:** `notebooks/FER2013_Final_Project.ipynb`, `artifacts/results/`, and `artifacts/plots/`.