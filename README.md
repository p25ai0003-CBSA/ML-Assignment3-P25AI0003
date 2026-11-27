# ML Assignment 3: MLPs, CNNs, Autoencoders, SVMs and Clustering on CIFAR10

Garima, P25AI0003. Split seed 250003 (all digits of the roll number, in order).
Repository: <link>. Final commit: <hash>.

## Setup
    conda env create -f environment.yml
    conda activate ml-a3

Uses the Mac GPU (MPS) automatically, otherwise CUDA or CPU. CIFAR10 downloads into data/ on the first run.

## Reproduce everything
    bash run_all.sh

or step by step:

    python models.py          # parameter counts
    python q1.py --part a     # trains mlp_clean, mlp_reg, mlp_pixperm, cnn_clean
    python q1.py --part b     # memorisation, label noise 0 and 0.4, 80 epochs
    python q2.py              # reuses Q1 models; trains cnn_pixperm, mlp_patch8, cnn_patch8
    python q3.py              # 3 autoencoders, denoising AE, linear probes
    python q4.py              # SVM sweep, hard pairs, clustering
    python plots.py           # figures/*.pdf|png and figures/tables.tex

A model that already has a file in runs/ is loaded, not retrained.
Code check on fake data in about 2 minutes (writes only to quick_test/): QUICK_TEST=1 bash run_all.sh

## Protocol
* splits/split_250003.npz: stratified 45,000 / 5,000 split (StratifiedShuffleSplit, random_state=250003).
* Normalisation mean and std come from the 45k training images only.
* All choices use validation: best epoch, autoencoder size, probe weight decay, SVM kernel and C,
  clustering method and K. The official test set is evaluated only after the choice is fixed.
* No augmentation, no pretrained models, no extra data.
* Classifiers: AdamW, lr 1e-3, cosine schedule, batch 128, 20 epochs, seed 250003.

## Models and where they are reused
| Model | What | Params | First used | Reused in |
|---|---|---|---|---|
| mlp_clean | MLP 3072-512-256-10 | 1.71M | Q1a | Q2a, Q2c |
| mlp_reg | same + dropout 0.5, weight decay 0.05 | 1.71M | Q1a | |
| mlp_pixperm | MLP on pixel-permuted images | 1.71M | Q1a | Q2b |
| cnn_clean | small VGG-style CNN | 1.61M | Q1a | Q2a, Q2c, Q3b (fixed classifier), Q4 (features) |
| cnn_pixperm | CNN on pixel-permuted images | 1.61M | Q2b | |
| mlp_patch8, cnn_patch8 | trained on 8x8-tile-shuffled images | | Q2c | |
| Q1b MLP | 3 x 1024, no regularisation | 5.26M | Q1b | |
| ae_k2, ae_k16, ae_k128 | autoencoders, bottleneck 32 / 256 / 2048 | 0.33-0.36M | Q3a | Q3b, Q3c |
| dae_k* | denoising autoencoder, noise sigma 0.1 | | Q3b | Q3c |

## Files
common.py (seed, split, data, transforms, training) · models.py · q1.py to q4.py · plots.py ·
PREDICTIONS.md (written before running Q2) · runs/ (models + histories) · results/ (all numbers) · figures/
