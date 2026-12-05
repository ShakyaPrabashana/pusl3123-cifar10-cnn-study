# PUSL3123 AI and Machine Learning: Assessment 1 (Set Exercises)

Image classification on **CIFAR-10** with PyTorch. There is one Jupyter notebook per exercise.

| Notebook | Exercise |
|---|---|
| `Exercise1_MLP.ipynb` | 1: Three-layer MLP classifier |
| `Exercise2_CNN.ipynb` | 2: Three-layer CNN classifier and comparison with the MLP |
| `Exercise3_Regularisation.ipynb` | 3: Dropout and data augmentation (generalisation) |
| `Exercise4_Width_Depth.ipynb` | 4: Effect of CNN width and depth |

## Requirements
Python 3.10 or later. Install the packages with:

```
pip install -r requirements.txt
```

`requirements.txt` lists the exact versions used for the submitted results. The code runs on a CPU. A CUDA GPU is
used automatically if one is available, but GPU results may differ in the last decimal places.

## How to reproduce the results
1. Open a terminal in this folder (the one containing the notebooks).
2. Run the notebooks **in order**: Exercise 1 → 2 → 3 → 4. Exercise 2 loads `results/ex1_mlp.json`, which
   Exercise 1 creates, to build the MLP vs CNN comparison.
   * Interactively: `jupyter notebook`, then *Kernel → Restart & Run All* in each notebook.
   * Or headless:
     ```
     jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Exercise1_MLP.ipynb
     ```
     Repeat for the other notebooks.
3. **The dataset downloads automatically** (about 170 MB) into `data/` on the first run, via `torchvision.datasets.CIFAR10`.

Outputs:
* `results/*.json`: all metrics and per-epoch histories, used to write the report.
* `results/figures/*.png`: every figure in the report.

Run times for the submitted results were measured on a CPU-only laptop (Intel i7-1255U, 8 GB RAM,
`OMP_NUM_THREADS=5`). Run times depend heavily on hardware, memory and the Windows power mode:

| Notebook | Run time |
|---|---|
| Exercise 1 | about 7 min |
| Exercise 2 | about 47 min (slowed by memory swapping) |
| Exercise 3 | about 2.5 h |
| Exercise 4 | about 4.5 h |

A machine with more RAM, or a GPU, is much faster.

Notes:
* With `OMP_NUM_THREADS=5`, the Exercise 3 baseline and the Exercise 4 model *W2* reproduce the Exercise 2 CNN results
  exactly. With a different thread count or on other hardware, results can differ in the last decimal places.
* `Exercise4_Width_Depth.ipynb` stores images as uint8 and normalises them on loading, to save RAM. A cell in the
  notebook verifies that the resulting inputs are bit-for-bit identical to the shared pipeline.

## Experimental protocol (shared by all notebooks)
* The standard CIFAR-10 partitions are used: 50,000 training and 10,000 test images.
* The 50,000 training images are split into 45,000 training and 5,000 validation images with a fixed seed (42).
  The split is identical in every notebook.
* Per-channel normalisation uses statistics computed from the 45,000 training images only.
* The test set is used **only once per model, after training**. It is never used for training, tuning or model selection.
* Every model uses the same settings:
  * cross-entropy loss;
  * SGD with momentum 0.9, learning rate 0.01;
  * batch size 64, 15 epochs;
  * He initialisation;
  * seeded batch order.
* Results are seeded (`SEED = 42`). On the same hardware and thread count, re-running reproduces the numbers. Other
  hardware or library versions may change them slightly, because floating-point summation order differs.

## Folder structure
```
Exercise1_MLP.ipynb ... Exercise4_Width_Depth.ipynb   executed notebooks (outputs included)
requirements.txt
README.md
results/             JSON metrics (ex1_mlp.json ... ex4_width_depth.json) and figures/*.png
data/                CIFAR-10, created automatically on first run (not included in the ZIP)
```
