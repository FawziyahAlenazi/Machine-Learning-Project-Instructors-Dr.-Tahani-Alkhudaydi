# CSC 603 EuroSAT Land-Cover Classification

**University of Tabuk · CSC 603 Machine Learning · Artificial Intelligence track · Fall 2026**

This project compares classical image features with frozen CLIP and DINOv2 embeddings on four EuroSAT land-cover classes. It evaluates one-vs-rest L2 logistic regression across feature representations, compares logistic regression with K-nearest neighbours (K-NN) on the validation-selected embedding, and examines where the two pretrained encoders disagree.

## Team

- Fawziyah Zaid Alenazi
- Raghad Hamoud Alanazi
- Shatha Abdulkarim Alderaan
- Wahaj Khaled alanazi

## Dataset and split

Section 3 downloads the RGB EuroSAT dataset automatically through `torchvision.datasets.EuroSAT` into `./data/`. The experiment uses 10,500 RGB Sentinel-2 image patches from four classes. The stratified split uses seed 42.

| Land-cover class | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| AnnualCrop | 2,100 | 450 | 450 |
| HerbaceousVegetation | 2,100 | 450 | 450 |
| PermanentCrop | 1,750 | 375 | 375 |
| Pasture | 1,400 | 300 | 300 |
| **Total** | **7,350** | **1,575** | **1,575** |

Dataset source and manual download instructions are available from the [official EuroSAT repository](https://github.com/phelber/EuroSAT).

## Run on Google Colab

1. Open the repository notebook `CSC603_EuroSAT_Full_Project.ipynb` in [Google Colab](https://colab.research.google.com/) and select a GPU runtime. A free T4 is suitable for feature extraction when available. The classifier sweeps still run on the CPU.
2. Run the Drive-mount cell if you plan to read or back up files in Drive. Derived files are written to local `./cache/` and `./outputs/` unless you change the paths. A mount alone leaves these paths local to the runtime.
3. Run Section 0 to set up dependencies, then run Sections 1–23 in order. See `requirements.txt` for recorded package versions. Verify that the configuration uses real data (`EUROSAT_SMOKE_TEST=0` or unset). Leave `EUROSAT_RUN_BONUS` unset or set it to `1` to reproduce the optional LBP result.
4. Sections 19–21 freeze the validation-selected settings, evaluate the models on the held-out test set, and export the metrics and confusion matrices. Section 22 exports the labelled errors and disagreement figures. Section 23 prints the results summary.
5. Save the notebook with its outputs visible. Download or back up `./outputs/` before ending the session. If all predictions and confusion matrices are still in memory, rerun Section 22 alone to regenerate the error figures.

The saved run reported Python 3.13.18, NumPy 2.4.6, scikit-learn 1.6.1, scikit-image 0.25.2, and PyTorch 2.14.1+cu130. Cached features can be reused when the dataset fingerprint and feature-extraction settings match the run.

## Results

Scaling statistics are fitted on training data only. Regularisation strength, K-NN neighbour count, and the M5 embedding are selected on validation macro-F1. The saved run selected CLIP for M5 with `K=9`.

| Model | Validation macro-F1 | Test macro-F1 | Test accuracy |
| --- | ---: | ---: | ---: |
| M1 — raw pixels + logistic regression | 0.5081 | 0.5479 | 0.5441 |
| M2 — HOG + RGB histogram + logistic regression | 0.7604 | 0.7467 | 0.7530 |
| M3 — CLIP + NumPy logistic regression | 0.9506 | 0.9521 | 0.9530 |
| M3 — CLIP + scikit-learn logistic regression | 0.9576 | 0.9591 | 0.9600 |
| M4 — DINOv2 + logistic regression | 0.9548 | **0.9613** | **0.9619** |
| M5 — K-NN on CLIP | 0.9371 | 0.9315 | 0.9340 |
| Bonus — M2 + local binary patterns | 0.8511 | 0.8606 | 0.8610 |

## Generated outputs

| Files in `./outputs/` | Contents |
| --- | --- |
| `split_counts.csv`, `split_indices.npz` | Class counts and exact split indices |
| `validation_sweeps.csv`, `frozen_config.json` | Validation scores and selected settings |
| `test_results.csv` | Test macro-F1, accuracy, and recall by class |
| `confusion_*.csv`, `confusion_matrices.png` | Individual and combined test confusion matrices |
| `misclassified_M1.*` through `misclassified_M5.*` | Five test errors per required model, with image IDs and true and predicted classes in PNG and CSV form |
| `m3_m4_disagreements.csv`, `m3_m4_per_class.csv`, `disagreements_M3_M4.png` | CLIP and DINOv2 disagreements, class-level comparison, and example images |

For submission, include the notebook with saved outputs, this README, and `requirements.txt` in the private course repository. Grant both instructors collaborator access. Keep downloaded data, cached features, and model weights out of Git. The report PDF is submitted on Blackboard and includes the repository link and AI-use statement.
