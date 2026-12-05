# PUSL3123 Assessment 1 - CIFAR-10: MLP, CNN, regularisation, width/depth

## Notebooks (run in this order, same folder / same Google Drive folder)
| Notebook | Creates | Needs |
|---|---|---|
| `Exercise1_MLP.ipynb` | `splits.json`, `results/ex1`, `models/ex1`, `figures/ex1` | - |
| `Exercise2_CNN.ipynb` | `results/ex2`, `models/ex2`, `figures/ex2` | Exercise 1 (MLP runs + splits) |
| `Exercise3_Regularisation.ipynb` | `results/ex3`, `models/ex3`, `figures/ex3` | Exercises 1-2 (baseline CNN runs) |
| `Exercise4_Width_Depth.ipynb` | `results/ex4`, `models/ex4`, `figures/ex4` | Exercise 1 (splits); Exercise 2 optional (reference) |

## How to run
* **Colab:** put the notebooks in the Drive folder `Assignment 1`, open each in Colab, Runtime > T4 GPU > Run all.
  The first cell mounts Drive; `data/`, `splits.json`, `results/`, `models/`, `figures/` are stored there.
* **Local:** set `USE_DRIVE = False` in the first cell (files go to the current folder), `pip install -r requirements.txt`.
* Finished runs are saved; re-running a notebook loads them instead of re-training (set `force=True` in `run_or_load` to retrain).

## Experiment contract (identical in all notebooks)
* Split: 45,000 train / 5,000 validation (500 per class, seed 42, stored in `splits.json`) from the official training set;
  the 10,000 test images are used only for the final evaluation.
* Normalisation: per-channel mean/std of the 45,000 training images.
* Training: cross-entropy, SGD lr 0.01 momentum 0.9, exponential LR decay 0.95, batch 128, max 40 epochs,
  early stopping (patience 5) on validation loss with best weights restored, Xavier initialisation.
* Seeds 42, 43, 44; results reported as mean +/- std.
