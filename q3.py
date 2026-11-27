# q3.py — Convolutional autoencoders
#
# (a) Three autoencoders that differ ONLY in bottleneck size:
#       k = 2, 16, 128 channels at 4x4  ->  32, 256, 2048 numbers (8x apart).
#     Same encoder/decoder, optimiser, epochs, seed. Loss = MSE (pixel scale 0-1).
#     Pick the one with the lowest VALIDATION MSE; report its TEST MSE.
# (b) Corruption: Gaussian noise, sigma = 0.1. Noise is random and high-frequency,
#     real images are smooth, so reconstruction could plausibly remove it.
#     Denoising AE (DAE): same architecture as the selected AE,
#       input = training image + fresh noise every batch, target = clean image, no labels.
#     The fixed CNN classifier (cnn_clean from Q1a, never changed) is tested on:
#       clean, noisy, AE(noisy), DAE(noisy), and as references AE(clean), DAE(clean).
# (c) Frozen encoders (no fine-tuning). Class information in the bottleneck is measured
#     with a linear probe (logistic regression, weight decay chosen on validation)
#     and 20-nearest-neighbour accuracy. Compared with reconstruction error.
#
# Run:  python q3.py --part a / b / c   (or all)

import os
import argparse
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (Data, RUNS, RESULTS, QUICK_TEST, set_seed, to_float, make_generator,
                    add_noise, clean, train_or_load, confidence_stats, count_params,
                    save_json, load_json)
from models import CNN, AutoEncoder

SIZES = [2, 16, 128]
SIGMA = 0.1
AE_EPOCHS = 2 if QUICK_TEST else 20


def noisy(x, gen=None):
    return add_noise(x, SIGMA, gen)


@torch.no_grad()
def reconstruct(ae, x_uint8, corrupt=clean, split="test", batch=1000):
    """Returns (input actually given to the AE, reconstruction), both float [0,1]."""
    ae.eval()
    gen = make_generator(split)
    inputs, outputs = [], []
    for i in range(0, len(x_uint8), batch):
        x = corrupt(to_float(x_uint8[i:i + batch]), gen=gen)
        inputs.append(x)
        outputs.append(ae(x))
    return torch.cat(inputs), torch.cat(outputs)


def mse_to_clean(images, x_uint8):
    return float(((images - to_float(x_uint8)) ** 2).mean())


def train_or_load_ae(name, k, data, corrupt=clean):
    """Trains an autoencoder once (target is always the CLEAN image).
    Keeps the epoch with the lowest validation MSE."""
    ae = AutoEncoder(k).to(data.device)
    path = f"{RUNS}/{name}.pt"
    if os.path.exists(path):
        ae.load_state_dict(torch.load(path, map_location=data.device))
        return ae, load_json(f"{RUNS}/{name}.json")

    print(f"\n=== training {name} (bottleneck {k * 16}) ===")
    set_seed()
    ae = AutoEncoder(k).to(data.device)
    opt = torch.optim.AdamW(ae.parameters(), lr=1e-3)
    n, batch = len(data.y_train), 128
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, AE_EPOCHS * ((n + batch - 1) // batch))
    history, best_mse, best_weights = [], 1e9, None
    for epoch in range(1, AE_EPOCHS + 1):
        ae.train()
        order = torch.randperm(n).to(data.device)
        total = 0.0
        for i in range(0, n, batch):
            target = to_float(data.x_train[order[i:i + batch]])
            loss = F.mse_loss(ae(corrupt(target)), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(target)
        _, rec = reconstruct(ae, data.x_val, corrupt, split="val")
        val_mse = mse_to_clean(rec, data.x_val)
        history.append({"epoch": epoch, "train_mse": total / n, "val_mse": val_mse})
        print(f"  epoch {epoch:3d}  train_mse={total / n:.5f}  val_mse={val_mse:.5f}")
        if val_mse < best_mse:
            best_mse, best_weights = val_mse, copy.deepcopy(ae.state_dict())
    ae.load_state_dict(best_weights)
    info = {"name": name, "k": k, "code_size": k * 16, "params": count_params(ae),
            "input": "noisy (sigma=%g)" % SIGMA if corrupt is not clean else "clean",
            "target": "clean image", "epochs": AE_EPOCHS, "best_val_mse": best_mse,
            "history": history}
    torch.save(ae.state_dict(), path)
    save_json(info, f"{RUNS}/{name}.json")
    return ae, info


# ----------------------------------------------------------------------
def part_a(data):
    rows = []
    for k in SIZES:
        ae, info = train_or_load_ae(f"ae_k{k}", k, data)
        rows.append({"k": k, "code_size": info["code_size"], "params": info["params"],
                     "val_mse": info["best_val_mse"]})
        print(f"  AE k={k}: bottleneck {info['code_size']}, params {info['params']:,}, "
              f"val MSE {info['best_val_mse']:.5f}")
    best = min(rows, key=lambda r: r["val_mse"])
    ae, _ = train_or_load_ae(f"ae_k{best['k']}", best["k"], data)
    _, rec = reconstruct(ae, data.x_test)
    test_mse = mse_to_clean(rec, data.x_test)
    print(f"  selected k={best['k']}  ->  TEST MSE {test_mse:.5f}")
    save_json({"rows": rows, "selected_k": best["k"], "rule": "lowest validation MSE",
               "selected_test_mse": test_mse}, f"{RESULTS}/q3a.json")

    # 8 test images + reconstructions for the figure
    samples = {"original": to_float(data.x_test[:8]).cpu().numpy()}
    for k in SIZES:
        ae_k, _ = train_or_load_ae(f"ae_k{k}", k, data)
        samples[f"k={k}"] = reconstruct(ae_k, data.x_test[:8])[1].cpu().numpy()
    np.savez_compressed(f"{RESULTS}/q3a_samples.npz", **samples)


@torch.no_grad()
def classify(model, images, y, batch=1000):
    model.eval()
    logits = torch.cat([model(images[i:i + batch]).cpu() for i in range(0, len(images), batch)])
    return logits.softmax(1).numpy()


def part_b(data):
    k = load_json(f"{RESULTS}/q3a.json")["selected_k"]
    ae, _ = train_or_load_ae(f"ae_k{k}", k, data)
    dae, _ = train_or_load_ae(f"dae_k{k}", k, data, corrupt=noisy)
    classifier, _ = train_or_load("cnn_clean", lambda: CNN(data.mean, data.std), data, "clean", "Q1a")

    clean_imgs = to_float(data.x_test)
    noisy_imgs, ae_on_noisy = reconstruct(ae, data.x_test, noisy)
    noisy_again, dae_on_noisy = reconstruct(dae, data.x_test, noisy)
    assert torch.equal(noisy_imgs, noisy_again)        # the same fixed test noise for everyone
    _, ae_on_clean = reconstruct(ae, data.x_test)
    _, dae_on_clean = reconstruct(dae, data.x_test)

    inputs = {"clean": clean_imgs, "noisy": noisy_imgs,
              "AE(noisy)": ae_on_noisy, "DAE(noisy)": dae_on_noisy,
              "AE(clean)": ae_on_clean, "DAE(clean)": dae_on_clean}
    rows = {}
    y = data.y_test.cpu().numpy()
    for name, images in inputs.items():
        st = confidence_stats(classify(classifier, images, data.y_test), y)
        rows[name] = {"acc": st["acc"], "ece": st["ece"],
                      "mse_to_clean": mse_to_clean(images, data.x_test),
                      "per_class_acc": st["per_class_acc"]}
        print(f"  classifier on {name:11s}: acc={st['acc']:.4f}  MSE to clean={rows[name]['mse_to_clean']:.5f}")

    lost = rows["clean"]["acc"] - rows["noisy"]["acc"]
    recovered = (rows["DAE(noisy)"]["acc"] - rows["noisy"]["acc"]) / lost if lost > 0 else None
    print(f"  DAE recovers {recovered} of the accuracy lost to noise")
    save_json({"corruption": f"Gaussian noise sigma={SIGMA}, clipped to [0,1]",
               "dae_training": "same architecture as selected AE; input = clean train image + new noise "
                               "each batch; target = clean image; no labels; best val MSE epoch",
               "classifier": "cnn_clean from Q1a (fixed)", "selected_k": k,
               "rows": rows, "fraction_recovered_by_DAE": recovered}, f"{RESULTS}/q3b.json")
    np.savez_compressed(f"{RESULTS}/q3b_samples.npz",
                        **{n: v[:8].cpu().numpy() for n, v in inputs.items()})


# ----------------------------------------------------------------------
@torch.no_grad()
def encode(ae, x_uint8, batch=1000):
    ae.eval()
    return torch.cat([ae.encode(to_float(x_uint8[i:i + batch])) for i in range(0, len(x_uint8), batch)])


def linear_probe(f_train, y_train, f_val, y_val, f_test, y_test, device):
    """Logistic regression on frozen features. Weight decay chosen on validation."""
    mu, sd = f_train.mean(0), f_train.std(0) + 1e-6
    f_train, f_val, f_test = (f_train - mu) / sd, (f_val - mu) / sd, (f_test - mu) / sd
    best = None
    for wd in [0.0, 1e-4, 1e-3, 1e-2]:
        set_seed()
        probe = nn.Linear(f_train.shape[1], 10).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=wd)
        for epoch in range(2 if QUICK_TEST else 20):
            order = torch.randperm(len(f_train)).to(device)
            for i in range(0, len(f_train), 256):
                idx = order[i:i + 256]
                loss = F.cross_entropy(probe(f_train[idx]), y_train[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            val_acc = float((probe(f_val).argmax(1) == y_val).float().mean())
            test_acc = float((probe(f_test).argmax(1) == y_test).float().mean())
        if best is None or val_acc > best["val_acc"]:
            best = {"weight_decay": wd, "val_acc": val_acc, "test_acc": test_acc}
    return best


@torch.no_grad()
def knn_accuracy(f_train, y_train, f_test, y_test, k=20):
    f_train, f_test = F.normalize(f_train, dim=1), F.normalize(f_test, dim=1)
    preds = []
    for i in range(0, len(f_test), 500):
        nearest = (f_test[i:i + 500] @ f_train.T).topk(k, dim=1).indices
        preds.append(F.one_hot(y_train[nearest], 10).sum(1).argmax(1))
    return float((torch.cat(preds) == y_test).float().mean())


def part_c(data):
    k_sel = load_json(f"{RESULTS}/q3a.json")["selected_k"]
    encoders = {f"AE k={k}": train_or_load_ae(f"ae_k{k}", k, data)[0] for k in SIZES}
    encoders[f"DAE k={k_sel}"] = train_or_load_ae(f"dae_k{k_sel}", k_sel, data, corrupt=noisy)[0]

    rows = []
    for name, ae in encoders.items():
        f_tr, f_va, f_te = encode(ae, data.x_train), encode(ae, data.x_val), encode(ae, data.x_test)
        probe = linear_probe(f_tr, data.y_train, f_va, data.y_val, f_te, data.y_test, data.device)
        _, rec = reconstruct(ae, data.x_test)
        rows.append({"encoder": name, "code_size": ae.code_size,
                     "test_mse": mse_to_clean(rec, data.x_test),
                     "probe_test_acc": probe["test_acc"], "probe_val_acc": probe["val_acc"],
                     "probe_weight_decay": probe["weight_decay"],
                     "knn20_test_acc": knn_accuracy(f_tr, data.y_train, f_te, data.y_test)})
        print(f"  {name}: test MSE={rows[-1]['test_mse']:.5f}  probe={probe['test_acc']:.4f}  "
              f"20-NN={rows[-1]['knn20_test_acc']:.4f}")

    # baseline: linear probe directly on raw pixels
    raw = [to_float(x).flatten(1) for x in (data.x_train, data.x_val, data.x_test)]
    probe = linear_probe(raw[0], data.y_train, raw[1], data.y_val, raw[2], data.y_test, data.device)
    rows.append({"encoder": "raw pixels", "code_size": 3072, "test_mse": 0.0,
                 "probe_test_acc": probe["test_acc"], "probe_val_acc": probe["val_acc"],
                 "probe_weight_decay": probe["weight_decay"],
                 "knn20_test_acc": knn_accuracy(raw[0], data.y_train, raw[2], data.y_test)})
    print(f"  raw pixels: probe={probe['test_acc']:.4f}")
    save_json({"rows": rows}, f"{RESULTS}/q3c.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", default="all", choices=["a", "b", "c", "all"])
    args = parser.parse_args()
    data = Data()
    if args.part in ("a", "all"):
        part_a(data)
    if args.part in ("b", "all"):
        part_b(data)
    if args.part in ("c", "all"):
        part_c(data)
