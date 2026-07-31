# Code for “Latent Variable Inference for Open-Set Heterogeneous Domain Adaptation with Evolving Features”

This repository contains the code for the paper:

**Latent Variable Inference for Open-Set Heterogeneous Domain Adaptation with Evolving Features**



## 1\. Overview

This supplementary package provides the implementation of the proposed method for **Open-set Heterogeneous Domain Adaptation with Evolving Features (OSHDAEF)**. Specifically, it includes the main experimental code for **LVIPA (Latent Variable Inference and Prototype Alignment)**.

The released code covers the core training and evaluation pipeline used in the main experiments of the paper, including:

* multi-view data loading from `.mat` files,
* source/target construction under the OSHDAEF setting,
* source-only normalization,
* model training based on the MVIB-PoE framework,
* prototype alignment in the latent space,
* open-set unknown-sample selection with quota-based rules,
* repeated runs and final reporting with OS, UNK, and HOS metrics.

This supplementary release is intended to facilitate understanding of the proposed method and reproduction of the **main experimental results** reported in the paper.

\---

## 2\. Environment Requirements

The code is implemented in **Python** and uses **PyTorch** as the primary deep learning framework.

Recommended software environment:

* Python == 3.12
* PyTorch == 2.5.1+cu121
* NumPy == 2.2.1
* SciPy == 1.14.1

Other required or commonly used packages include:

* `argparse`
* `dataclasses`
* `typing`
* `torch`
* `numpy`
* `scipy`

\---

## 3\. File Structure

The supplementary package mainly includes the following files:

```text
.
├── train.py
├── model.py
├── utils.py
├── README.md
└── data/
    ├── Handwritten.mat
    └── Scene15.mat
```

### File description

* **`train.py`**  
Main script for model training, validation, testing, and multi-run result reporting.
* **`model.py`**  
Definition of the MVIB-PoE-based model, including view-specific encoders/decoders, PoE posterior fusion, and the classifier.
* **`utils.py`**  
Utilities for dataset loading, normalization, domain split construction, target train/validation/test splitting, and dataset wrappers.
* **`data/`**  
Directory for example datasets included in the supplementary material.

\---

## 4\. Data Preparation

### 4.1 Example datasets provided

To make the supplementary code self-contained and easy to test, **two example datasets** are provided in this package as illustrative cases.

Please place the example datasets under the `data/` directory, for example:

```text
data/
├── Handwritten.mat
└── Scene15.mat
```

### 4.2 Additional datasets

Due to space limitations of the supplementary material, not all datasets used in the paper are included in this package. The remaining datasets can be downloaded from the following website(s):

* MNIST link 1: `https://github.com/ChuanbinZhang/Multi-view-datasets`
* FlickerAnimal13 link 2: `https://anonymous.4open.science/r/multi-view-datasets-6052/`
* LandUse21 link 3: `https://github.com/thomaslin1990/Multi-View-Clustering-Papers/blob/main/data%20loader/data/LandUse-21.mat`
* COIL20 link 4: `https://github.com/jundongl/scikit-feature/blob/master/skfeature/data/COIL20.mat`
* VGGFace link 5: `https://github.com/JethroJames/Awesome-Multi-View-Learning-Datasets`

After downloading, please place the corresponding `.mat` files in an accessible directory and specify the path through the command-line argument `--mat\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\_path`.

### 4.3 Data format

Each dataset is expected to be stored in a `.mat` file containing:

* `X`: a cell array of multiple views,
* `gnd` or `Y`: the label vector.

For each view, the feature matrix should have the shape:

* `X{v} ∈ R^{N × D\\\_v}`

where `N` is the number of samples and `D\\\_v` is the dimensionality of the `v`-th view.

The code automatically converts labels to zero-based indexing if necessary.

### 4.4 Experimental construction

The current implementation follows a three-view setting:

* the **source domain** is constructed from views `(A, B)`,
* the **target domain** is constructed from views `(B, C)`,
* and view `B` serves as the surviving features across domains.

The target domain is further split into:

* training set,
* validation set,
* test set.

The source/target split and the target train/validation/test split are both controlled by fixed random seeds for reproducibility.

\---

## 5\. Running the Code

### 5.1 Basic command

The main experiments can be run using:

```bash
python train.py \\\\

\&#x20; --mat\\\_path "data/Handwritten.mat" \\\\

\&#x20; --views 0 2 1 \\\\

\&#x20; --unk\\\\\\\_th 5 \\\\
  --base\\\_src\\\_frac 0.5 \\\\
  --val\\\_frac 0.1 \\\\
  --test\\\_frac 0.2 \\\\
  --split\\\_seed 42 \\\\
  --seed0 0 \\\\
  --n\\\_runs 10 \\\\
  --device cuda
```

### 5.2 Main arguments

* **`--mat\\\_path`**  
Path to the dataset file in `.mat` format.
* **`--views`**  
Indices of the three selected views.  For example, the parameter setting views 0 2 1 corresponds to view A, view B, and view C.
The script interprets them as:

  * source: `(view\\\_A, view\\\_B)`
  * target: `(view\\\_B, view\\\_C)`
* **`--unk\\\_th`**  
Threshold for defining known classes in the source domain. Classes beyond this threshold are treated as unknown in target-domain evaluation.
* **`--base\\\_src\\\_frac`**  
Fraction of each class used to construct the source-domain subset.
* **`--val\\\_frac`, `--test\\\_frac`**  
Fractions used to split the target domain into validation and test sets.
* **`--split\\\_seed`**  
Random seed for the fixed domain/data split.
* **`--seed0`, `--n\\\_runs`**  
Starting run seed and total number of repeated runs.
* **`--device`**  
Device used for computation, e.g., `cuda` or `cpu`.

### 5.3 Main hyperparameters

Important hyperparameters in the main implementation include:

* `--z\\\_dim`
* `--beta`
* `--lambda\\\_cls`
* `--lambda\\\_proto`
* `--proto\\\_warmup`
* `--proto\\\_ramp`
* `--proto\\\_conf`
* `--proto\\\_min\\\_target`
* `--lambda\\\_open`
* `--open\\\_warmup`
* `--open\\\_ramp`

The default values in `train.py` correspond to the main implementation released in this supplementary package. You may adjust them for your own experiments if needed.

\---

## 6\. Output and Evaluation

The main script reports the following evaluation metrics:

* **OS**: macro-averaged accuracy over known classes,
* **UNK**: accuracy on unknown classes,
* **HOS**: harmonic mean of OS and UNK.

During training:

1. the model is validated on the target validation set,
2. the checkpoint with the best validation HOS is selected,
3. the selected checkpoint is evaluated on the target test set.

For repeated runs, the script reports the final mean and standard deviation across runs.

\---

## 7\. Correspondence to the Paper Results

This supplementary package provides the **main experimental implementation** of the proposed method.

In particular:

* `train.py` corresponds to the **main experiment code** used for the primary quantitative evaluation of LVIPA.
* The results reproduced by this package are intended to correspond to the **main result tables** of the paper.
* Additional analyses such as ablation studies, visualization, or parameter sensitivity experiments are not necessarily included in this concise supplementary release unless otherwise specified.

If desired, you may replace the following sentence with a more explicit statement after finalizing the paper:

\---

## 8\. Reproducibility Notes

* Randomness may still lead to slight numerical differences across different hardware or software environments.
* The data split is controlled by `--split\\\_seed`, while repeated experiments are controlled by `--seed0` and `--n\\\_runs`.
* Before running the code, please verify that the dataset format matches the expected `.mat` structure.
* The current implementation is designed for the three-view setting described in the paper.

\---

## 9\. License and Usage

This code is provided for research purposes only.

\---

