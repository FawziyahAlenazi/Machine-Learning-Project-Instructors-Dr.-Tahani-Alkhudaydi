# Frozen Pretrained Embeddings versus Classical Descriptors for Linear-Probe Land-Cover Classification

**CSC 603 — Machine Learning | Fall 2026 | Artificial Intelligence Programme**

## 1. Project description

This project evaluates the discriminative value of frozen pretrained visual representations for land-cover classification using a four-class subset of the EuroSAT RGB benchmark. It compares raw-pixel and hand-crafted descriptors with image embeddings extracted from CLIP and DINOv2. The extracted representations are evaluated using classical machine-learning classifiers; the pretrained encoders are not fine-tuned.

The study is designed around three research questions:

1. **Feature representation:** Under a common logistic-regression classifier, how do raw pixels, HOG with RGB colour histograms, CLIP embeddings and DINOv2 embeddings compare?
2. **Classifier:** For the selected pretrained representation, how does logistic regression compare with k-nearest neighbours (K-NN)?
3. **Pretrained encoder:** Under the same logistic-regression evaluation protocol, how do CLIP and DINOv2 compare in aggregate and at the class level?

The project includes an additional NumPy implementation of one-vs-rest logistic regression, evaluated against the scikit-learn implementation, and an optional Local Binary Patterns (LBP) extension to the hand-crafted feature set.

## 2. Dataset

The experiments use the RGB variant of **[EuroSAT](https://github.com/phelber/EuroSAT)**, a benchmark containing 27,000 Sentinel-2 image patches of size 64 × 64 pixels across ten land-use and land-cover categories.

Four categories are retained for this study:

- `AnnualCrop`
- `HerbaceousVegetation`
- `PermanentCrop`
- `Pasture`

The resulting experimental dataset contains 10,500 images. The class distribution is:

| Class | Number of images |
|---|---:|
| AnnualCrop | 3,000 |
| HerbaceousVegetation | 3,000 |
| PermanentCrop | 2,500 |
| Pasture | 2,000 |
| **Total** | **10,500** |

### Dataset acquisition

The notebook retrieves the dataset programmatically through `torchvision.datasets.EuroSAT`. Therefore, manual dataset downloading or uploading to Google Colab is not required.

The dataset is downloaded to the notebook's local `./data/` directory when the dataset-loading cell is executed. The original EuroSAT dataset and its documentation are available from the [EuroSAT project repository](https://github.com/phelber/EuroSAT).

**Scope note:** The reported results concern only the four selected categories and must not be interpreted as results on the complete ten-class EuroSAT benchmark.

## 3. Experimental design

### 3.1 Data partitioning

The dataset is divided into mutually exclusive, class-stratified training, validation and test partitions using random seed `42`.

| Partition | Proportion | Number of images |
|---|---:|---:|
| Training | 70% | 7,350 |
| Validation | 15% | 1,575 |
| Test | 15% | 1,575 |
| **Total** | **100%** | **10,500** |

Feature standardisation parameters are estimated using the training partition only and then applied unchanged to the validation and test partitions. Hyperparameters are selected using validation macro-F1. The selected configurations are fixed before the final test evaluation; the test set is not used for model selection.

### 3.2 Models and feature representations

| Model | Representation | Classifier |
|---|---|---|
| **M1** | Raw RGB pixels resized to 32 × 32 (3,072 dimensions) | One-vs-rest L2-regularised logistic regression |
| **M2** | HOG descriptor (1,764 dimensions) concatenated with RGB colour histograms (48 dimensions; 1,812 total) | One-vs-rest L2-regularised logistic regression |
| **M3** | Frozen CLIP ViT-B/32 visual embedding (512 dimensions) | NumPy logistic-regression implementation and scikit-learn logistic regression |
| **M4** | Frozen DINOv2-small CLS embedding (384 dimensions) | One-vs-rest L2-regularised logistic regression |
| **M5** | CLIP or DINOv2 embedding selected using validation macro-F1 | Euclidean K-NN with uniform weights |
| **Optional extension** | M2 representation augmented with multiscale LBP texture histograms (1,840 dimensions) | One-vs-rest L2-regularised logistic regression |

The pretrained encoders are used exclusively for feature extraction; their parameters remain frozen throughout the experiments. The CLIP encoder is `openai/clip-vit-base-patch32`, and the DINOv2 encoder is `facebook/dinov2-small`.

For M1–M4, the logistic-regression regularisation parameter is selected from:

`C ∈ {0.0001, 0.001, 0.01, 0.1, 1, 10, 100}`

For M5, the number of neighbours is selected from:

`K ∈ {1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51}`

The primary evaluation metric is macro-averaged F1. Accuracy, class-wise recall and confusion matrices are also reported. The notebook additionally analyses misclassified examples and prediction disagreements between CLIP and DINOv2.

## 4. Repository structure

```text
.
├── CSC603_EuroSAT_Full_Project.ipynb
├── README.md
└── requirements.txt
```

`CSC603_EuroSAT_Full_Project.ipynb` is the principal executable artefact and contains the complete experimental workflow, code, explanatory text, visualisations and saved cell outputs.

The notebook generates an `outputs/` directory during execution. The downloaded dataset, intermediate feature cache and pretrained model weights are runtime artefacts and are not required to be committed to the source repository.

## 5. Execution using Google Colab

A GPU-enabled runtime is recommended for extracting the CLIP and DINOv2 embeddings. The notebook was recorded running with a CUDA-enabled device.

1. Open [Google Colab](https://colab.research.google.com/).
2. Select **File → Upload notebook** and upload `CSC603_EuroSAT_Full_Project.ipynb` from this repository. Alternatively, open the notebook from its GitHub repository.
3. Select **Runtime → Change runtime type**.
4. Select **T4 GPU** as the hardware accelerator, if available, and apply the setting.
5. Execute the notebook sequentially using **Runtime → Run all**.
6. Allow the environment setup, dataset acquisition, pretrained-weight downloads and feature-extraction procedures to complete.
7. Inspect the generated metrics, tables and figures in the notebook and in the `outputs/` directory.

### Runtime and execution considerations

- Execute notebook cells in their existing order because subsequent experiments depend on objects and results defined in preceding cells.
- On the first execution, the notebook downloads EuroSAT and the pretrained CLIP and DINOv2 model weights. This may increase execution time and storage requirements.
- Feature caching is enabled by default. Cached feature representations are stored under `./cache/` and can be reused in subsequent executions.
- The notebook uses the actual EuroSAT dataset and pretrained encoders for the reported experiments.
- **Do not enable smoke-test mode when reproducing or reporting experimental results.** Setting `EUROSAT_SMOKE_TEST=1` substitutes synthetic data and random-projection embeddings for the real pipeline; such outputs are intended only for software-path debugging and have no experimental validity.
- The optional LBP experiment is enabled by default. It can be disabled by setting `EUROSAT_RUN_BONUS=0`.
- Feature caching can be bypassed by setting `EUROSAT_USE_CACHE=0`.

### Downloading generated results from Colab

The notebook writes generated artefacts to `./outputs/`. To download the complete directory as a ZIP archive, execute:

```python
!zip -r outputs.zip outputs/
```

Then open the Colab **Files** panel, locate `outputs.zip`, use its context menu and select **Download**.

## 6. Generated artefacts

The following files are produced by the notebook after the corresponding stages complete:

| Artefact | Description |
|---|---|
| `split_counts.csv` | Per-class counts for the training, validation and test partitions |
| `split_indices.npz` | Indices defining the exact data partitions |
| `validation_sweeps.csv` | Validation metrics for the evaluated hyperparameter configurations |
| `frozen_config.json` | Selected configurations fixed before test evaluation |
| `test_results.csv` | Test macro-F1, accuracy and class-wise recall |
| `confusion_*.csv` | Model-specific confusion matrices |
| `confusion_matrices.png` | Combined visualisation of the confusion matrices |
| `misclassified_M3.*`, `misclassified_M4.*` | Selected misclassified examples and associated trace information |
| `m3_m4_disagreements.csv` | Prediction-disagreement records for CLIP and DINOv2 |
| `disagreements_M3_M4.png` | Visualisation of CLIP/DINOv2 prediction disagreements |
| `m3_m4_per_class.csv` | Class-wise disagreement analysis |

The exact set of generated files depends on successful execution of the relevant notebook sections and whether the optional LBP experiment is enabled.

## 7. Software environment

The implementation uses Python and the scientific Python ecosystem, including NumPy, pandas, SciPy, scikit-learn, scikit-image, Matplotlib, Pillow and PyTorch. The pretrained vision encoders are loaded through Hugging Face Transformers.

The notebook's saved runtime log records the following environment versions:

| Component | Recorded version |
|---|---|
| Python | 3.13.16 |
| NumPy | 2.4.6 |
| scikit-learn | 1.6.1 |
| scikit-image | 0.25.2 |
| PyTorch | 2.14.1+cu130 |

The `requirements.txt` file lists the dependencies needed by the notebook. Versions not recorded in the notebook's runtime log are intentionally left unpinned rather than assigned unverified version numbers. In Google Colab, the installed PyTorch and torchvision builds should be mutually compatible with the selected runtime.

## 8. Reproducibility and repository scope

The notebook sets random seeds for Python, NumPy and PyTorch using seed `42`. Where CUDA is available, CUDA random seeds are also set and deterministic cuDNN behaviour is requested.

The experimental protocol separates model selection from final evaluation: feature scalers are fitted on training data, hyperparameters are selected on validation data, and the test partition is reserved for final evaluation.

The following runtime-generated directories should generally be excluded from version control:

- `data/` — downloaded EuroSAT images;
- `cache/` — cached feature representations;
- downloaded pretrained model weights and framework caches;
- temporary archives of generated outputs, unless required by the submission specification.

The required repository deliverables are the completed notebook (`.ipynb`) with saved outputs, this `README.md`, and `requirements.txt`.

## 9. Team and institutional information

**Course:** CSC 603 — Machine Learning  
**Term:** Fall 2026  
**Programme:** Artificial Intelligence  
**Faculty:** Faculty of Computers and Information Technology  
**Institution:** University of Tabuk, Tabuk, Saudi Arabia

| No. | Team member | Student ID |
|---:|---|---|
| 1 | [Student 1 full name] | [Student ID] |
| 2 | [Student 2 full name] | [Student ID] |
| 3 | [Student 3 full name] | [Student ID] |
| 4 | [Student 4 full name] | [Student ID] |

*Replace the bracketed entries with the final team information before submission.*
