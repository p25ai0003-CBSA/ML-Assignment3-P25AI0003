# q1.py — Why does an MLP do poorly on CIFAR10?
#
# (a) My chosen reason (H1): the MLP has no spatial prior. It flattens the image,
#     so it does not know which pixels are neighbours.
#     Competing explanation (H2): the MLP simply overfits (too many weights for
#     the data), i.e. the problem is regularisation, not architecture.
#
#     Four models, all ~1.6-1.7M parameters, identical training budget:
#       mlp_clean      plain MLP
#       mlp_reg        same MLP + dropout 0.5 + weight decay 0.05      -> tests H2
#       mlp_pixperm    same MLP on pixel-permuted images               -> does the MLP use layout at all?
#       cnn_clean      CNN with about the same number of parameters    -> tests H1
#     H2 predicts: regularisation closes most of the MLP-CNN gap.
#     H1 predicts: regularisation helps little, permuting changes nothing for the MLP,
#                  and the CNN is far better at the same size.
#
# (b) Memorisation: a big MLP (3 x 1024, 5.3M params, no regularisation) is trained
#     on labels where 40% are deliberately WRONG (and a 0% control).
#     Every epoch I measure on the training set:
#       - fit on correctly-labelled images      (real learning)
#       - fit on wrongly-labelled images, against their wrong label   (memorisation)
#       - how often wrongly-labelled images are still predicted as their TRUE class
#     plus validation accuracy. If validation peaks before memorisation rises,
#     useful structure is learned first.
#
# Run:  python q1.py --part a
#       python q1.py --part b            (optional: --noise 0 0.4 0.8 --epochs 80)

import argparse
import numpy as np
import torch
import torch.nn.functional as F

from common import (Data, RESULTS, QUICK_TEST, SEED, set_seed, train_or_load,
                    train_classifier, evaluate, get_logits, count_params, save_json)
from models import MLP, CNN


def part_a(data):
    m, s = data.mean, data.std
    models = {
        "mlp_clean": train_or_load("mlp_clean", lambda: MLP(m, s), data, "clean", "Q1a"),
        "mlp_reg": train_or_load("mlp_reg", lambda: MLP(m, s, dropout=0.5), data, "clean",
                                 "Q1a", weight_decay=0.05),
        "mlp_pixperm": train_or_load("mlp_pixperm", lambda: MLP(m, s), data, "pixperm", "Q1a"),
        "cnn_clean": train_or_load("cnn_clean", lambda: CNN(m, s), data, "clean", "Q1a"),
    }

    table = []
    print("\nQ1(a) results")
    for name, (model, info) in models.items():
        row = {"model": name, "params": info["params"], "best_epoch": info["best_epoch"],
               "train_acc_at_best": info["train_acc_at_best"], "val_acc": info["val_acc"],
               "test_acc": info["test_acc"],
               "gap_train_minus_val": info["train_acc_at_best"] - info["val_acc"]}
        table.append(row)
        print(f"  {name:12s} params={row['params']:,}  train={row['train_acc_at_best']:.3f}  "
              f"val={row['val_acc']:.3f}  TEST={row['test_acc']:.3f}")

    acc = {r["model"]: r["test_acc"] for r in table}
    gap = acc["cnn_clean"] - acc["mlp_clean"]
    summary = {
        "cnn_minus_mlp": gap,
        "regularisation_gain": acc["mlp_reg"] - acc["mlp_clean"],
        "fraction_of_gap_closed_by_regularisation": (acc["mlp_reg"] - acc["mlp_clean"]) / gap if gap else None,
        "pixperm_minus_clean_for_mlp": acc["mlp_pixperm"] - acc["mlp_clean"],
    }
    print("  summary:", summary)
    save_json({"table": table, "summary": summary}, f"{RESULTS}/q1a.json")


# ----------------------------------------------------------------------
def make_noisy_labels(y, fraction):
    """Change `fraction` of the labels to a random DIFFERENT class."""
    rng = np.random.default_rng(SEED)
    y_noisy = y.copy()
    is_noisy = np.zeros(len(y), dtype=bool)
    chosen = rng.choice(len(y), size=int(round(fraction * len(y))), replace=False)
    is_noisy[chosen] = True
    y_noisy[chosen] = (y[chosen] + rng.integers(1, 10, size=len(chosen))) % 10
    return y_noisy, is_noisy


def part_b(data, noise_levels, epochs):
    y_true = data.y_train.cpu().numpy()
    summary = {}
    for p in noise_levels:
        print(f"\n=== Q1(b) memorisation, label noise {p} ===")
        set_seed()
        y_given, is_noisy = make_noisy_labels(y_true, p)
        clean_part = ~is_noisy
        correct_each_epoch = []          # (epochs x 45000) True/False
        best = {"val": -1, "epoch": 0, "weights": None}

        def measure(model, epoch):
            pred = get_logits(model, data.x_train, split="train").argmax(1).numpy()
            fits_given = pred == y_given
            correct_each_epoch.append(fits_given)
            val_acc = evaluate(model, data.x_val, data.y_val, split="val")["acc"]
            if val_acc > best["val"]:
                best.update(val=val_acc, epoch=epoch,
                            weights={k: v.clone() for k, v in model.state_dict().items()})
            return {
                "fit_clean": float(fits_given[clean_part].mean()),
                "memorised_noisy": float(fits_given[is_noisy].mean()) if p > 0 else None,
                "noisy_still_true_class": float((pred == y_true)[is_noisy].mean()) if p > 0 else None,
            }

        model = MLP(data.mean, data.std, hidden=(1024, 1024, 1024), batchnorm=False)
        model, history = train_classifier(
            model, data, epochs=epochs, labels=torch.from_numpy(y_given).to(data.device),
            keep_best=False, cosine=False, every_epoch=measure)

        test_final = evaluate(model, data.x_test, data.y_test)["acc"]
        model.load_state_dict(best["weights"])
        test_early = evaluate(model, data.x_test, data.y_test)["acc"]

        # first epoch from which each example stays fitted until the end
        C = np.stack(correct_each_epoch)
        stays = np.flip(np.cumprod(np.flip(C, 0), 0), 0).astype(bool)
        first_learned = np.where(stays.any(0), stays.argmax(0) + 1, -1)

        val = np.array([h["val_acc"] for h in history])
        mem = np.array([h["memorised_noisy"] or 0 for h in history])
        peak = int(val.argmax())

        def first_epoch_over(arr, level):
            hits = np.where(arr >= level)[0]
            return int(hits[0] + 1) if len(hits) else None

        result = {
            "noise": p, "n_noisy": int(is_noisy.sum()), "params": count_params(model),
            "epochs": epochs, "optimizer": "AdamW lr 1e-3, constant, no weight decay",
            "peak_val_epoch": peak + 1, "peak_val_acc": float(val[peak]),
            "memorised_at_peak": float(mem[peak]), "final_val_acc": float(val[-1]),
            "final_memorised": float(mem[-1]),
            "epoch_memorised_10pct": first_epoch_over(mem, 0.1),
            "epoch_memorised_50pct": first_epoch_over(mem, 0.5),
            "median_epoch_learned_clean": float(np.median(first_learned[clean_part & (first_learned > 0)])),
            "median_epoch_learned_noisy": float(np.median(first_learned[is_noisy & (first_learned > 0)]))
            if (is_noisy & (first_learned > 0)).any() else None,
            "test_acc_at_best_val_epoch": test_early, "test_acc_final_epoch": test_final,
        }
        summary[f"noise_{p}"] = result
        print("  ", result)
        save_json({**result, "history": history}, f"{RESULTS}/q1b_noise{p}.json")
        np.savez_compressed(f"{RESULTS}/q1b_noise{p}_first_learned.npz",
                            first_learned=first_learned, is_noisy=is_noisy)
    save_json(summary, f"{RESULTS}/q1b_summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", default="all", choices=["a", "b", "all"])
    parser.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.4])
    parser.add_argument("--epochs", type=int, default=3 if QUICK_TEST else 80)
    args = parser.parse_args()
    data = Data()
    if args.part in ("a", "all"):
        part_a(data)
    if args.part in ("b", "all"):
        part_b(data, args.noise, args.epochs)
