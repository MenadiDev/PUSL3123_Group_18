# PUSL3123 Assessment 1 – Set Exercises (Group 18)

**Module:** PUSL3123 AI and Machine Learning         **Module leader:** Dr Vivek Singh

This submission contains the complete source code for the four set exercises. Each exercise is a separate Jupyter Notebook (`.ipynb`) whose file name starts with its exercise number. All four notebooks classify **CIFAR-10** images with neural networks built in **PyTorch**, and each notebook covers dataset preparation, model implementation, training and evaluation from start to finish.

| Exercise | Notebook | Topic |
| --- | --- | --- |
| 1 | `Exercise_1/Exercise_1_MLP.ipynb` | Three-layer MLP classifier (3072 → 512 → 256 → 10) |
| 2 | `Exercise_2/Exercise2_CNN.ipynb` | CNN compared with the MLP under identical settings |
| 3 | `Exercise_3/Exercise3_Regularisation.ipynb` | Dropout, data augmentation and both combined |
| 4 | `Exercise_4/Exercise4_Width_Depth.ipynb` | Effect of CNN width and depth |

Each notebook is self-contained and runs on its own; none of them depends on another notebook having been run first. All four are submitted **with their outputs saved**, so every printed result, table and figure can be read without re-running anything.

---

## 1. Contents of the ZIP file

```
PUSL3123_Group_18/
├── README.md                          ← this file
├── requirements_Assessment1.txt       ← Python dependencies
└── Group_18_Set_Exercises/
    ├── Exercise_1/
    │   ├── Exercise_1_MLP.ipynb
    │   ├── ex1_results.csv            # train / val / test loss and accuracy, parameters, run time
    │   ├── mlp_loss_curve.png
    │   ├── mlp_accuracy_curve.png
    │   └── mlp_confusion_matrix.png
    ├── Exercise_2/
    │   ├── Exercise2_CNN.ipynb
    │   ├── ex2_results.csv            # MLP vs CNN comparison table
    │   ├── ex2_loss_mlp_vs_cnn.png
    │   ├── ex2_cnn_curves.png
    │   ├── ex2_conf_mlp.png
    │   ├── ex2_conf_cnn.png
    │   └── ex2_filters.png            # learnt first-layer filters
    ├── Exercise_3/
    │   ├── Exercise3_Regularisation.ipynb
    │   ├── ex3_raw_results.csv        # one row per configuration and seed (12 runs)
    │   ├── ex3_summary.csv            # mean ± SD per configuration
    │   ├── ex3_significance.csv       # Welch t-test results
    │   ├── ex3_extended_60ep.csv      # 60-epoch supplementary runs
    │   ├── ex3_checkpoint.json        # saved training progress (see section 5)
    │   ├── ex3_comparison.png
    │   ├── ex3_loss_curves.png
    │   └── ex3_extended_60ep.png
    └── Exercise_4/
        ├── Exercise4_Width_Depth.ipynb
        ├── ex4_raw_results.csv        # one row per variant and seed (18 runs)
        ├── ex4_summary.csv
        ├── ex4_summary_formatted.csv  # mean ± SD table as shown in the report
        ├── ex4_complexity.csv         # parameters, MACs per image, run time
        ├── ex4_significance.csv       # Welch t-test results
        ├── ex4_checkpoint.json        # saved training progress (see section 5)
        ├── ex4_summary.png
        └── ex4_loss_curves.png
```

The CSV and PNG files are the outputs of the submitted runs. They are the exact tables and figures used in the group report (see section 7).

---

## 2. What each notebook contains

Every notebook follows the same four stages the brief asks for. The table shows where each stage is found, using the notebook's own section headings.

| Stage | Exercise 1 | Exercise 2 | Exercise 3 | Exercise 4 |
| --- | --- | --- | --- | --- |
| **Dataset preparation** (download, normalisation, 45k/5k/10k split, DataLoaders) | §1–6 | §1 | §2 | §2 |
| **Model implementation** | §7–9 (MLP, parameter count, output check) | §3 (MLP and CNN builders) | §6 (CNN with optional dropout) | §4 (MLP and configurable CNN) |
| **Training** (Adam, cross-entropy, best-validation checkpointing) | §10–12 | §2, §4 | §4, §7, §12 | §3, §5 |
| **Evaluation** (test accuracy, curves, confusion matrices, statistics) | §13–16 | §5–7 + learnt filters | §8–11 (summary, t-tests, plots) | §6–7 (summary, MACs, t-tests, plots) |

Code is commented throughout, and each results cell is followed by a short markdown interpretation. Each notebook ends with an **Overall Conclusion** cell.

**Experiments in each exercise**

- **Exercise 1:** one MLP (3072 → 512 → 256 → 10, ReLU), 1,707,274 trainable parameters. Loss and accuracy curves, test confusion matrix and per-class accuracy.
- **Exercise 2:** a CNN with two conv layers (`[32, 64]`, 3×3 kernels, max-pooling, 60,362 parameters), compared with the Exercise 1 MLP retrained under identical settings. Parameter counts, confusion matrices and visualised first-layer filters.
- **Exercise 3:** the Exercise 2 CNN under four configurations (baseline, dropout p = 0.5, data augmentation, dropout + augmentation), each run with 3 seeds (12 runs). Welch t-tests on test accuracy and generalisation gap, plus a supplementary 60-epoch run of the two augmented configurations.
- **Exercise 4:** six CNN variants, each run with 3 seeds (18 runs). Width: `[16, 32]`, `[32, 64]`, `[64, 128]`. Depth: 1, 3 and 5 conv layers of 32 channels. Compute cost in MACs per image and Welch t-tests on validation accuracy.

---

## 3. Dependencies

| Package | Version used for the submitted runs | Minimum |
| --- | --- | --- |
| Python | 3.13 | 3.10 |
| PyTorch (`torch`) | 2.14.1 (CUDA 13.0 build) | 2.0 |
| torchvision | 0.29.1 | 0.15 |
| NumPy | – | 1.24 |
| pandas | – | 2.0 |
| Matplotlib | – | 3.7 |
| SciPy (Welch t-tests in Exercises 3–4) | – | 1.10 |
| Jupyter Notebook or JupyterLab (local runs only) | – | 7.0 |

All of these are listed in `requirements_Assessment1.txt`.

**Hardware.** The submitted results were produced on Google Colab with an **NVIDIA Tesla T4 GPU**. A CUDA GPU is strongly recommended. The code automatically falls back to Apple MPS or the CPU, but Exercises 3 and 4 would then take many hours.

**Disk space.** About 200 MB for the CIFAR-10 dataset, which is downloaded automatically on first run.

---

## 4. How to reproduce the results

### Option A – Run locally from this ZIP

1. Unzip the archive and open a terminal in the `PUSL3123_Group_18/` folder.
2. (Recommended) create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements_Assessment1.txt
   ```
   For GPU support, install the PyTorch build that matches your CUDA version from <https://pytorch.org/get-started/locally/> first.
4. Start Jupyter:
   ```bash
   jupyter notebook
   ```
5. Open any notebook inside `Group_18_Set_Exercises/Exercise_N/` and choose **Kernel → Restart & Run All**.

### Option B – Google Colab

1. Go to <https://colab.research.google.com>, choose **File → Upload notebook** and pick one of the four `.ipynb` files.
   (The notebooks are also on GitHub at <https://github.com/MenadiDev/PUSL3123_Group_18> and can be opened from there with **File → Open notebook → GitHub**.)
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Select **Runtime → Run all**.

Colab already has every dependency installed.

### What happens when a notebook runs

- CIFAR-10 is downloaded by `torchvision.datasets.CIFAR10` into a `data/` folder next to the notebook.
- Results CSVs are written next to the notebook.
- Figures are saved next to the notebook in Exercise 1, and into a `figures/` subfolder in Exercises 2–4.
- Exercise 1 also saves the trained model weights as `mlp_baseline.pth`. This file is regenerated on each run, so it is not included in the ZIP.

### Approximate run times (Tesla T4, full retraining)

| Notebook | Training runs | Time |
| --- | --- | --- |
| Exercise 1 | 1 × 30 epochs | ≈ 5 min |
| Exercise 2 | 2 × 30 epochs | ≈ 11 min |
| Exercise 3 | 12 × 30 epochs + 2 × 60 epochs | ≈ 90 min + 35 min |
| Exercise 4 | 18 × 30 epochs | ≈ 100 min |

Downloading CIFAR-10 for the first time adds a few minutes, depending on connection speed.

---

## 5. Reproducibility notes

- **Identical data split in every notebook.** The 50,000 CIFAR-10 training images are split into 45,000 training and 5,000 validation images with a fixed seed (42). Exercise 1 uses `random_split(..., generator=torch.Generator().manual_seed(42))` and Exercises 2–4 use `torch.randperm(50000, generator=torch.Generator().manual_seed(42))`. Both give exactly the same indices. The 10,000-image test set is never used for training, tuning or model selection.
- **Seeds.** Python, NumPy and PyTorch seeds are set with `set_seed`, and each training `DataLoader` has its own seeded generator. Exercises 1–2 use one seed. Exercises 3–4 use seeds 0, 1 and 2 and report mean ± standard deviation.
- **Small run-to-run differences.** GPU convolution kernels are not fully deterministic, so a re-run can differ slightly from the submitted outputs, typically by less than 0.5 percentage points.
- **Checkpoint files (Exercises 3 and 4).** These notebooks save their progress to `ex3_checkpoint.json` / `ex4_checkpoint.json` after every training run, so an interrupted session can resume where it stopped.
  - If you run either notebook **from the unzipped folder**, it finds the included checkpoint and **skips the finished runs**. It then rebuilds the submitted tables, statistics and figures without retraining. Only the CIFAR-10 download, if the dataset is not already present, takes noticeable time. The Exercise 3 60-epoch runs are not checkpointed and always retrain (about 35 min on a T4).
  - **To retrain from scratch, delete the checkpoint file first.**
  - A notebook uploaded to Colab on its own has no checkpoint beside it, so it always retrains everything.

---

## 6. Experimental protocol (identical in every notebook)

| Setting | Value |
| --- | --- |
| Dataset | CIFAR-10: 45,000 train / 5,000 validation / 10,000 test |
| Preprocessing | `ToTensor()` + per-channel normalisation (mean 0.4914, 0.4822, 0.4465; std 0.2470, 0.2435, 0.2616) |
| Augmentation (Exercise 3 only) | `RandomAffine(degrees=10, translate=(0.1, 0.1))` + `RandomHorizontalFlip()`, applied to training images only |
| Loss / optimiser | Cross-entropy / Adam, learning rate 0.001 |
| Batch size / epochs | 128 / 30 (plus a 60-epoch supplementary run in Exercise 3) |
| Activation | ReLU |
| Model selection | Weights from the epoch with the highest **validation** accuracy |
| Test set | Evaluated **once**, on the selected weights only |
| Training accuracy | Re-measured in evaluation mode on un-augmented training images, so dropout and augmentation do not distort the generalisation gap |

---

## 7. Results and consistency with the report

All numbers in the group report come directly from the saved notebook outputs and the CSV files listed below. The submitted code and report therefore match.

### Headline test accuracies

| Model | Test accuracy | Trainable parameters | Source file |
| --- | --- | --- | --- |
| MLP (Ex. 1) | 52.42% | 1,707,274 | `ex1_results.csv` |
| CNN `[32, 64]` (Ex. 2) | 71.90% | 60,362 | `ex2_results.csv` |
| CNN, baseline (Ex. 3) | 71.34 ± 0.49% | 60,362 | `ex3_summary.csv` |
| CNN + dropout (Ex. 3) | 75.65 ± 0.48% | 60,362 | `ex3_summary.csv` |
| CNN + data augmentation (Ex. 3) | **76.56 ± 0.12%** | 60,362 | `ex3_summary.csv` |
| CNN + dropout + augmentation (Ex. 3) | 75.12 ± 0.09% | 60,362 | `ex3_summary.csv` |
| CNN + augmentation, 60 epochs (Ex. 3, seed 0) | 79.07% | 60,362 | `ex3_extended_60ep.csv` |
| CNN, 3 conv layers (Ex. 4, D2) | 73.20 ± 0.75% | 24,522 | `ex4_summary_formatted.csv` |
| CNN, 5 conv layers (Ex. 4, D3) | 73.32 ± 0.48% | 43,018 | `ex4_summary_formatted.csv` |

Mean ± SD values are over seeds 0, 1 and 2. In Exercise 2 the MLP was retrained under the same settings as the CNN and reached 52.15%.

### Where each report table and figure comes from

| Report content | File | Produced by |
| --- | --- | --- |
| MLP results, curves, confusion matrix | `ex1_results.csv`, `mlp_*.png` | Exercise 1, §13–16 |
| MLP vs CNN table, curves, confusion matrices, filters | `ex2_results.csv`, `ex2_*.png` | Exercise 2, §5–7 |
| Regularisation summary and generalisation gaps | `ex3_summary.csv`, `ex3_comparison.png` | Exercise 3, §8, §10 |
| Regularisation significance tests | `ex3_significance.csv` | Exercise 3, §9 |
| Regularisation loss curves | `ex3_loss_curves.png` | Exercise 3, §11 |
| 60-epoch supplementary result | `ex3_extended_60ep.csv`, `ex3_extended_60ep.png` | Exercise 3, §12 |
| Width/depth summary | `ex4_summary_formatted.csv`, `ex4_summary.png` | Exercise 4, §6, §7 |
| Compute cost (parameters, MACs, time) | `ex4_complexity.csv` | Exercise 4, §6.1 |
| Width/depth significance tests | `ex4_significance.csv` | Exercise 4, §6.2 |
| Width/depth loss curves | `ex4_loss_curves.png` | Exercise 4, §7 |

The full analysis and discussion are in the group report (PDF), submitted separately to the DLE.

---

## 8. Authors – Group 18

| Name | Student ID | Exercise |
| --- | --- | --- |
| Gallage Silva | 10967115 | Exercise 1 – MLP classifier |
| Vithanavasam Dewnith | 10967070 | Exercise 2 – CNN vs MLP |
| Pinnagodage Menadi | 10967094 | Exercise 3 – Regularisation |
| Nethumi Naotunna | 10967097 | Exercise 4 – Width and depth |
