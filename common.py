# common.py
# Everything that all four questions share:
#   seed, device, loading CIFAR10, the saved 45k/5k split,
#   the image transformations, and the train / evaluate functions.

import os
import json
import copy
import time
import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------
# Seed = all digits of my roll number P25AI0003, in order
# ---------------------------------------------------------------
SEED = 250003

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# QUICK_TEST=1 runs everything on tiny fake data in a few minutes,
# only to check the code has no bugs. Never used for the report.
QUICK_TEST = os.environ.get("QUICK_TEST", "0") == "1"

OUT = "quick_test" if QUICK_TEST else "."
RUNS = f"{OUT}/runs"          # saved models + training history
RESULTS = f"{OUT}/results"    # every number used in the report
FIGS = f"{OUT}/figures"
for folder in [RUNS, RESULTS, FIGS, f"{OUT}/splits"]:
    os.makedirs(folder, exist_ok=True)

# Training budget shared by every classifier comparison (Q1a, Q2)
EPOCHS = 2 if QUICK_TEST else 20
BATCH = 128
LR = 1e-3


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():   # Mac GPU
        return torch.device("mps")
    return torch.device("cpu")


def save_json(obj, path):
    def fix(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=fix)


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------
# Data
# ---------------------------------------------------------------
def load_cifar():
    """Returns train images, train labels, test images, test labels.
    Images are uint8 numpy arrays of shape (N, 32, 32, 3)."""
    if QUICK_TEST:
        # fake images: each class has its own colour pattern + noise
        rng = np.random.default_rng(0)
        pattern = rng.integers(0, 256, size=(10, 8, 8, 3))

        def fake(n):
            y = rng.integers(0, 10, size=n)
            x = pattern[y].repeat(4, axis=1).repeat(4, axis=2)
            x = np.clip(x + rng.normal(0, 60, size=x.shape), 0, 255).astype(np.uint8)
            return x, y
        x_all, y_all = fake(2000)
        x_test, y_test = fake(600)
        return x_all, y_all, x_test, y_test

    from torchvision.datasets import CIFAR10
    train = CIFAR10("data", train=True, download=True)
    test = CIFAR10("data", train=False, download=True)
    return train.data, np.array(train.targets), test.data, np.array(test.targets)


def get_split(y_all):
    """Stratified 45,000 train / 5,000 validation split.
    Made once with my seed, saved, and re-loaded every time after."""
    path = f"{OUT}/splits/split_{SEED}.npz"
    if os.path.exists(path):
        saved = np.load(path)
        return saved["train_idx"], saved["val_idx"]

    from sklearn.model_selection import StratifiedShuffleSplit
    n_val = len(y_all) // 10          # = 5000 for CIFAR10
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=n_val, random_state=SEED)
    train_idx, val_idx = next(splitter.split(np.zeros(len(y_all)), y_all))
    train_idx, val_idx = np.sort(train_idx), np.sort(val_idx)
    np.savez(path, train_idx=train_idx, val_idx=val_idx)
    return train_idx, val_idx


class Data:
    """Holds train / val / test on the device as uint8 tensors (N, 3, 32, 32).
    CIFAR10 is small (~180 MB), so it fits in memory and training is fast."""

    def __init__(self):
        self.device = get_device()
        x_all, y_all, x_test, y_test = load_cifar()
        self.train_idx, self.val_idx = get_split(y_all)

        def to_tensor(x):
            return torch.from_numpy(x.transpose(0, 3, 1, 2).copy()).to(self.device)

        self.x_train = to_tensor(x_all[self.train_idx])
        self.y_train = torch.from_numpy(y_all[self.train_idx]).long().to(self.device)
        self.x_val = to_tensor(x_all[self.val_idx])
        self.y_val = torch.from_numpy(y_all[self.val_idx]).long().to(self.device)
        self.x_test = to_tensor(x_test)
        self.y_test = torch.from_numpy(y_test).long().to(self.device)

        # per-channel mean / std from the TRAINING split only
        x = x_all[self.train_idx] / 255.0
        self.mean = x.mean(axis=(0, 1, 2)).tolist()
        self.std = x.std(axis=(0, 1, 2)).tolist()

        print(f"device={self.device}  train={len(self.y_train)}  "
              f"val={len(self.y_val)}  test={len(self.y_test)}")


def to_float(x_uint8):
    """uint8 0-255  ->  float 0-1"""
    return x_uint8.float() / 255.0


# ---------------------------------------------------------------
# Image transformations ("conditions")
# Every transform takes a float batch (N,3,32,32) in [0,1].
# gen = a seeded random generator, used at val/test time so the
#       transformed test set is exactly the same on every rerun.
# ---------------------------------------------------------------
def make_generator(split_name):
    offset = {"train": 0, "val": 1, "test": 2}[split_name]
    return torch.Generator().manual_seed(SEED + 1000 * offset)


def clean(x, gen=None):
    return x


# One fixed shuffle of the 1024 pixel positions, the same for every image.
# The 3 colour values of a pixel move together, so pixel values are kept;
# only the arrangement is destroyed.
PIXEL_ORDER = torch.randperm(32 * 32, generator=torch.Generator().manual_seed(SEED))


def pixel_permute(x, gen=None):
    n = x.shape[0]
    order = PIXEL_ORDER.to(x.device)
    return x.reshape(n, 3, 1024)[:, :, order].reshape(n, 3, 32, 32)


def patch_shuffle(x, patch=8, gen=None):
    """Cut each image into patch x patch tiles and shuffle the tiles
    (a different order for every image). Texture inside each tile is kept,
    the global layout / shape is destroyed."""
    n, g = x.shape[0], 32 // patch
    tiles = x.reshape(n, 3, g, patch, g, patch).permute(0, 2, 4, 1, 3, 5)
    tiles = tiles.reshape(n, g * g, 3, patch, patch)
    rand = torch.rand(n, g * g, generator=gen) if gen is not None else torch.rand(n, g * g)
    order = rand.argsort(dim=1).to(x.device)
    tiles = tiles[torch.arange(n, device=x.device)[:, None], order]
    tiles = tiles.reshape(n, g, g, 3, patch, patch).permute(0, 3, 1, 4, 2, 5)
    return tiles.reshape(n, 3, 32, 32)


def add_noise(x, sigma=0.1, gen=None):
    """Gaussian noise with std sigma (pixel scale 0-1), clipped back to [0,1]."""
    noise = torch.randn(x.shape, generator=gen) if gen is not None else torch.randn(x.shape)
    return (x + sigma * noise.to(x.device)).clamp(0, 1)


TRANSFORMS = {
    "clean": clean,
    "pixperm": pixel_permute,
    "patch16": lambda x, gen=None: patch_shuffle(x, 16, gen),
    "patch8": lambda x, gen=None: patch_shuffle(x, 8, gen),
    "patch4": lambda x, gen=None: patch_shuffle(x, 4, gen),
    "patch2": lambda x, gen=None: patch_shuffle(x, 2, gen),
}


# ---------------------------------------------------------------
# Training and evaluation of classifiers
# ---------------------------------------------------------------
@torch.no_grad()
def get_logits(model, x_uint8, transform=clean, split="test", batch=1000):
    """Runs the model over a whole split. The transform uses a fixed
    generator, so test-time randomness is identical on every run."""
    model.eval()
    gen = make_generator(split)
    out = []
    for i in range(0, len(x_uint8), batch):
        x = transform(to_float(x_uint8[i:i + batch]), gen=gen)
        out.append(model(x).float().cpu())
    return torch.cat(out)


def evaluate(model, x_uint8, y, transform=clean, split="test"):
    logits = get_logits(model, x_uint8, transform, split)
    y = y.cpu()
    probs = logits.softmax(dim=1)
    return {"acc": float((probs.argmax(1) == y).float().mean()),
            "loss": float(F.cross_entropy(logits, y)),
            "probs": probs.numpy(),
            "y": y.numpy()}


def train_classifier(model, data, transform=clean, epochs=EPOCHS, lr=LR,
                     weight_decay=0.0, labels=None, keep_best=True,
                     cosine=True, every_epoch=None):
    """Trains with AdamW + cross-entropy.
    keep_best=True  -> return the epoch with the best VALIDATION accuracy
    labels          -> optional replacement training labels (Q1b noisy labels)
    every_epoch     -> optional function(model, epoch) -> dict of extra numbers to log
    """
    model = model.to(data.device)
    labels = data.y_train if labels is None else labels
    n = len(labels)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * ((n + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if cosine else None

    history, best_acc, best_weights = [], -1, None
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        order = torch.randperm(n).to(data.device)
        total_loss, correct = 0.0, 0
        for i in range(0, n, BATCH):
            idx = order[i:i + BATCH]
            x = transform(to_float(data.x_train[idx]))
            y = labels[idx]
            out = model(x)
            loss = F.cross_entropy(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched:
                sched.step()
            total_loss += loss.item() * len(idx)
            correct += (out.argmax(1) == y).sum().item()

        val = evaluate(model, data.x_val, data.y_val, transform, split="val")
        row = {"epoch": epoch, "train_loss": total_loss / n, "train_acc": correct / n,
               "val_loss": val["loss"], "val_acc": val["acc"],
               "seconds": round(time.time() - start, 1)}
        if every_epoch is not None:
            row.update(every_epoch(model, epoch))
        history.append(row)
        print(f"  epoch {epoch:3d}  train_acc={row['train_acc']:.3f}  "
              f"val_acc={row['val_acc']:.3f}  ({row['seconds']}s)")

        if keep_best and val["acc"] > best_acc:
            best_acc = val["acc"]
            best_weights = copy.deepcopy(model.state_dict())

    if keep_best:
        model.load_state_dict(best_weights)
    return model, history


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def confidence_stats(probs, y, n_bins=15):
    """Accuracy, confidence and calibration (ECE) of a set of predictions."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    right = pred == y

    # ECE: group predictions by confidence, compare confidence with accuracy in each group
    edges = np.linspace(0, 1, n_bins + 1)
    ece, bins = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (conf > lo) & (conf <= hi)
        if inside.sum() == 0:
            continue
        acc_bin, conf_bin = right[inside].mean(), conf[inside].mean()
        ece += inside.mean() * abs(acc_bin - conf_bin)
        bins.append({"conf": float(conf_bin), "acc": float(acc_bin), "n": int(inside.sum())})

    confusion = np.zeros((10, 10), dtype=int)
    np.add.at(confusion, (y, pred), 1)
    return {
        "acc": float(right.mean()),
        "ece": float(ece),
        "mean_conf_correct": float(conf[right].mean()) if right.any() else None,
        "mean_conf_wrong": float(conf[~right].mean()) if (~right).any() else None,
        "wrong_but_over_90pct_sure": float(((~right) & (conf > 0.9)).sum() / max(1, (~right).sum())),
        "per_class_acc": [float(right[y == c].mean()) for c in range(10)],
        "predicted_class_counts": np.bincount(pred, minlength=10).tolist(),
        "confusion": confusion.tolist(),
        "reliability_bins": bins,
    }


def train_or_load(name, make_model, data, transform_name="clean", introduced_in="", **train_args):
    """Trains a classifier once and saves it as runs/<name>.pt (+ .json).
    Every later question just loads the saved model, so models are
    reused across questions instead of retrained."""
    model = make_model().to(data.device)
    weights, info_file = f"{RUNS}/{name}.pt", f"{RUNS}/{name}.json"
    if os.path.exists(weights):
        model.load_state_dict(torch.load(weights, map_location=data.device))
        return model, load_json(info_file)

    print(f"\n=== training {name} (condition: {transform_name}) ===")
    set_seed()
    model = make_model().to(data.device)
    transform = TRANSFORMS[transform_name]
    model, history = train_classifier(model, data, transform, **train_args)

    val = evaluate(model, data.x_val, data.y_val, transform, split="val")
    test = evaluate(model, data.x_test, data.y_test, transform, split="test")
    best_epoch = max(history, key=lambda r: r["val_acc"])["epoch"]
    info = {"name": name, "condition": transform_name, "introduced_in": introduced_in,
            "params": count_params(model), "train_args": {k: v for k, v in train_args.items()
                                                          if not callable(v)},
            "best_epoch": best_epoch,
            "train_acc_at_best": history[best_epoch - 1]["train_acc"],
            "val_acc": val["acc"], "test_acc": test["acc"],
            "test_confidence": confidence_stats(test["probs"], test["y"]),
            "history": history}
    torch.save(model.state_dict(), weights)
    save_json(info, info_file)
    print(f"{name}: best epoch {best_epoch}, val {val['acc']:.4f}, TEST {test['acc']:.4f}")
    return model, info


if __name__ == "__main__":
    # check the split: python common.py
    x_all, y_all, x_test, y_test = load_cifar()
    tr, va = get_split(y_all)
    print("train:", len(tr), "val:", len(va), "test:", len(y_test))
    print("per class in train:", np.bincount(y_all[tr]))
    print("per class in val:  ", np.bincount(y_all[va]))
    print("overlap:", len(set(tr) & set(va)))
