# PUSL3123 Assessment 1 - CIFAR-10 MLP/CNN Experiments

## Setup
```
python -m venv .venv
.venv\Scripts\activate.bat
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m ipykernel install --user --name pusl3123 --display-name "PUSL3123 (CUDA)"
```
(No NVIDIA GPU: install torch/torchvision without --index-url; training will be slower.)

## Notebooks
| Notebook | Owner |
|---|---|
| Exercise1_MLP.ipynb | Somidu |
| Exercise2_CNN.ipynb | Amadi,Kaveesha, Nikil |
| Exercise3_Regularisation.ipynb | Somidu & Amadi |
| Exercise4_Width_Depth.ipynb | Somidu, Amadi, Kaveesha & Nikil |

## Experiment contract (do not change)
- Split: 45,000 train / 5,000 val (stratified, random_state=42) from the official train set. The 10,000 test images are used ONLY for final evaluation, never for tuning or checkpoint selection.
- Preprocessing: ToTensor + Normalize, mean (0.4914, 0.4822, 0.4465), std (0.2470, 0.2435, 0.2616)
- Training: CrossEntropyLoss, Adam lr=1e-3, batch 128, 30 epochs, keep the best-val-loss checkpoint
- Seeds: 0, 1, 2 for every experiment; report mean +/- std
- Train accuracy is measured in eval mode on the clean (non-augmented) training set
- MLP: 3072-512-256-10, ReLU
- Baseline CNN: Conv(3,32,3,pad1)-ReLU-MaxPool2 -> Conv(32,64,3,pad1)-ReLU-MaxPool2 -> Flatten -> Linear(4096,10)
- Save each run to results/exN/<name>_seed<k>.json with: train/val loss and accuracy histories, final train/val/test accuracy, n_params, train_time_s

## Git workflow
One branch per exercise (ex2-cnn, ex4-width-depth). Edit only your own notebook and your results/exN folder. Open a Pull Request into main.