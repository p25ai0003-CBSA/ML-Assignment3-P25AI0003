# plots.py — makes every figure (PDF + PNG) and figures/tables.tex from results/ and runs/.
# Run:  python plots.py      (skips anything that has not been run yet)

import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RUNS, RESULTS, FIGS, CLASSES, load_json

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
GREY = "#6b6a65"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e4e3de", "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.6, "legend.frameon": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
TABLES = []


def save(fig, name):
    fig.savefig(f"{FIGS}/{name}.pdf")
    fig.savefig(f"{FIGS}/{name}.png")
    plt.close(fig)
    print("  wrote", name)


def have(*files):
    return all(os.path.exists(f) for f in files)


def show_images(axes_row, images, titles):
    for ax in axes_row:
        ax.axis("off")
    for ax, img, title in zip(axes_row, images, titles):
        img = np.asarray(img)
        if img.shape[0] == 3:                      # (3,32,32) -> (32,32,3)
            img = img.transpose(1, 2, 0)
        ax.imshow(img if img.dtype == np.uint8 else np.clip(img, 0, 1))
        ax.set_title(title, fontsize=6)


def latex_table(title, header, rows):
    lines = ["\\begin{tabular}{" + "l" + "r" * (len(header) - 1) + "}\\toprule",
             " & ".join(header) + " \\\\\\midrule"]
    lines += [" & ".join(str(c) for c in r) + " \\\\" for r in rows]
    lines.append("\\bottomrule\\end{tabular}")
    TABLES.append((title, lines))


# ------------------------------------------------------------------ Q1
def q1():
    names = ["mlp_clean", "mlp_reg", "mlp_pixperm", "cnn_clean"]
    if have(*[f"{RUNS}/{n}.json" for n in names]):
        fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
        for i, n in enumerate(names):
            h = load_json(f"{RUNS}/{n}.json")["history"]
            ep = [r["epoch"] for r in h]
            ax[0].plot(ep, [r["train_acc"] for r in h], "--", color=COLORS[i], lw=1)
            ax[0].plot(ep, [r["val_acc"] for r in h], color=COLORS[i], label=n)
            ax[1].plot(ep, [r["train_loss"] for r in h], "--", color=COLORS[i], lw=1)
            ax[1].plot(ep, [r["val_loss"] for r in h], color=COLORS[i], label=n)
        ax[0].set(xlabel="epoch", ylabel="accuracy", title="Accuracy (dashed = train)")
        ax[1].set(xlabel="epoch", ylabel="cross-entropy", title="Loss (dashed = train)")
        ax[0].legend()
        save(fig, "q1a_curves")
    if have(f"{RESULTS}/q1a.json"):
        t = load_json(f"{RESULTS}/q1a.json")["table"]
        latex_table("Q1a", ["Model", "Params", "Train", "Val", "Test", "Gap"],
                    [[r["model"].replace("_", "-"), f"{r['params']/1e6:.2f}M",
                      f"{100*r['train_acc_at_best']:.1f}", f"{100*r['val_acc']:.1f}",
                      f"{100*r['test_acc']:.1f}", f"{100*r['gap_train_minus_val']:.1f}"] for r in t])

    files = sorted(glob.glob(f"{RESULTS}/q1b_noise*.json"), key=lambda f: load_json(f)["noise"])
    if files:
        fig, axes = plt.subplots(1, len(files), figsize=(3.4 * len(files), 2.6), squeeze=False)
        for ax, f in zip(axes[0], files):
            r = load_json(f)
            h, ep = r["history"], [x["epoch"] for x in r["history"]]
            ax.plot(ep, [x["val_acc"] for x in h], color=COLORS[0], label="validation acc")
            ax.plot(ep, [x["fit_clean"] for x in h], color=COLORS[2], label="train: correct labels fitted")
            if r["n_noisy"] > 0:
                ax.plot(ep, [x["memorised_noisy"] for x in h], color=COLORS[1],
                        label="train: wrong labels memorised")
                ax.plot(ep, [x["noisy_still_true_class"] for x in h], "--", color=COLORS[3],
                        label="wrong-label images predicted as TRUE class")
            ax.axvline(r["peak_val_epoch"], color=GREY, ls=":", lw=0.8)
            ax.text(r["peak_val_epoch"], 0.02, f" best val ep {r['peak_val_epoch']}", fontsize=6, color=GREY)
            ax.set(title=f"label noise {r['noise']:g}", xlabel="epoch", ylim=(0, 1.02))
        axes[0][0].set_ylabel("fraction")
        h, l = axes[0][-1].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.06))
        save(fig, "q1b_memorisation")
        noisy_files = [f for f in glob.glob(f"{RESULTS}/q1b_noise*_first_learned.npz")
                       if np.load(f)["is_noisy"].any()]
        if noisy_files:
            z = np.load(noisy_files[-1])
            fl, noisy = z["first_learned"], z["is_noisy"]
            fig, ax = plt.subplots(figsize=(3.4, 2.4))
            bins = np.linspace(1, max(2, fl.max()), 40)
            ax.hist(fl[~noisy & (fl > 0)], bins, color=COLORS[2], alpha=0.8, label="correct-label images")
            ax.hist(fl[noisy & (fl > 0)], bins, color=COLORS[1], alpha=0.8, label="wrong-label images")
            ax.set(xlabel="epoch from which the image stays fitted", ylabel="number of images")
            ax.legend()
            save(fig, "q1b_when_learned")
        s = load_json(f"{RESULTS}/q1b_summary.json")
        latex_table("Q1b", ["Noise", "Best-val ep", "Val", "Mem. then", "Ep 50\\% mem", "Final val", "Final mem"],
                    [[f"{r['noise']:g}", r["peak_val_epoch"], f"{100*r['peak_val_acc']:.1f}",
                      f"{100*r['memorised_at_peak']:.1f}", r["epoch_memorised_50pct"],
                      f"{100*r['final_val_acc']:.1f}", f"{100*r['final_memorised']:.1f}"] for r in s.values()])


# ------------------------------------------------------------------ Q2
def q2():
    if not have(f"{RESULTS}/q2.json"):
        return
    r = load_json(f"{RESULTS}/q2.json")
    latex_table("Q2", ["Model", "Condition", "Params", "Val", "Test", "ECE"],
                [[t["model"].split("_")[0].upper(), t["condition"], f"{t['params']/1e6:.2f}M",
                  f"{100*t['val_acc']:.1f}", f"{100*t['test_acc']:.1f}", f"{t['test_ece']:.3f}"]
                 for t in r["table"]])

    acc = {t["model"]: t["test_acc"] for t in r["table"]}
    conds = [("clean", "clean"), ("pixperm", "pixel-permuted"), ("patch8", "8x8 tiles shuffled")]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    x = np.arange(3)
    for i, arch in enumerate(["mlp", "cnn"]):
        vals = [acc[f"{arch}_{c}"] for c, _ in conds]
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.36, color=COLORS[i], label=arch.upper())
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{100*v:.1f}", ha="center", fontsize=6)
    ax.set_xticks(x, [label for _, label in conds])
    ax.set(ylabel="test accuracy (retrained per condition)", ylim=(0, 1))
    ax.legend()
    save(fig, "q2_conditions")

    sweep = r["part_c_testtime_sweep"]
    conds = ["clean", "patch16", "patch8", "patch4", "patch2"]
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.5))
    for i, n in enumerate(["mlp_clean", "cnn_clean"]):
        ax[0].plot(range(5), [sweep[n][c]["acc"] for c in conds], "o-", color=COLORS[i], label=n)
        ax[1].plot(range(5), [sweep[n][c]["mean_conf_correct"] or np.nan for c in conds], "o-",
                   color=COLORS[i], label=f"{n}: right answers")
        ax[1].plot(range(5), [sweep[n][c]["mean_conf_wrong"] or np.nan for c in conds], "o--",
                   color=COLORS[i], label=f"{n}: wrong answers")
    for a in ax:
        a.set_xticks(range(5), ["none", "16px", "8px", "4px", "2px"])
        a.set_xlabel("tile size of test-time shuffle")
    ax[0].set(ylabel="test accuracy", title="Clean-trained models on shuffled tiles")
    ax[1].set(ylabel="mean confidence", title="Confidence when right vs wrong")
    ax[0].legend()
    ax[1].legend(fontsize=6)
    save(fig, "q2c_tile_sweep")

    sets = [("clean", sweep["cnn_clean"]["clean"]), ("8px tiles, test only", sweep["cnn_clean"]["patch8"]),
            ("8px tiles, retrained", r["part_c_retrained"]["cnn_patch8"])]
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.3), sharey=True)
    for ax, (name, st) in zip(axes, sets):
        b = st["reliability_bins"]
        ax.bar([x["conf"] for x in b], [x["acc"] for x in b], width=0.06, color=COLORS[0])
        ax.plot([0, 1], [0, 1], "--", color=GREY, lw=0.8)
        ax.set(title=f"CNN, {name}\nacc {100*st['acc']:.1f}%, ECE {st['ece']:.3f}",
               xlabel="confidence", xlim=(0, 1), ylim=(0, 1))
    axes[0].set_ylabel("accuracy")
    save(fig, "q2c_reliability")

    cm = np.array(sweep["cnn_clean"]["patch8"]["confusion"])
    fig, ax = plt.subplots(figsize=(3.4, 3))
    im = ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10), CLASSES, rotation=60, fontsize=6)
    ax.set_yticks(range(10), CLASSES, fontsize=6)
    ax.grid(False)
    ax.set(xlabel="predicted", ylabel="true", title="Clean CNN on 8px-shuffled test")
    fig.colorbar(im, ax=ax, fraction=0.046)
    save(fig, "q2c_confusion")

    from common import Data, to_float, TRANSFORMS, make_generator
    import torch
    x = to_float(Data().x_test[:6]).cpu()
    rows = [(c, TRANSFORMS[c](x, gen=make_generator("test"))) for c in ["clean", "pixperm", "patch8", "patch4"]]
    fig, axes = plt.subplots(4, 6, figsize=(4.5, 3.2))
    for ar, (name, imgs) in zip(axes, rows):
        show_images(ar, imgs.numpy(), [""] * 6)
        ar[0].set_title(name, fontsize=6, loc="left")
    save(fig, "q2_example_images")


# ------------------------------------------------------------------ Q3
def q3():
    if have(f"{RESULTS}/q3a.json"):
        a = load_json(f"{RESULTS}/q3a.json")
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        for i, r in enumerate(a["rows"]):
            h = load_json(f"{RUNS}/ae_k{r['k']}.json")["history"]
            ax.plot([x["epoch"] for x in h], [x["val_mse"] for x in h], color=COLORS[i],
                    label=f"bottleneck {r['code_size']}")
            ax.plot([x["epoch"] for x in h], [x["train_mse"] for x in h], "--", color=COLORS[i], lw=1)
        ax.set(xlabel="epoch", ylabel="MSE", yscale="log", title="Reconstruction error (dashed = train)")
        ax.legend()
        save(fig, "q3a_curves")
        s = np.load(f"{RESULTS}/q3a_samples.npz")
        fig, axes = plt.subplots(len(s.files), 8, figsize=(5, 0.7 * len(s.files) + 0.3))
        for ar, key in zip(axes, s.files):
            show_images(ar, s[key], [""] * 8)
            ar[0].set_title(key, fontsize=6, loc="left")
        save(fig, "q3a_reconstructions")
        latex_table("Q3a", ["k", "Bottleneck", "Params", "Val MSE"],
                    [[r["k"], r["code_size"], f"{r['params']:,}", f"{r['val_mse']:.5f}"] for r in a["rows"]]
                    + [[f"selected k={a['selected_k']}", "", "test MSE", f"{a['selected_test_mse']:.5f}"]])
    if have(f"{RESULTS}/q3b.json"):
        b = load_json(f"{RESULTS}/q3b.json")
        order = ["clean", "noisy", "AE(noisy)", "DAE(noisy)", "AE(clean)", "DAE(clean)"]
        vals = [b["rows"][k]["acc"] for k in order]
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        bars = ax.bar(range(6), vals, color=[COLORS[0], COLORS[1], COLORS[3], COLORS[2], GREY, GREY])
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 0.01, f"{100*v:.1f}", ha="center", fontsize=6)
        ax.set_xticks(range(6), order, rotation=30, fontsize=6)
        ax.set(ylabel="fixed CNN test accuracy", ylim=(0, 1), title="Gaussian noise, sigma 0.1")
        save(fig, "q3b_classification")
        s = np.load(f"{RESULTS}/q3b_samples.npz")
        fig, axes = plt.subplots(len(s.files), 8, figsize=(5, 0.7 * len(s.files) + 0.3))
        for ar, key in zip(axes, s.files):
            show_images(ar, s[key], [""] * 8)
            ar[0].set_title(key, fontsize=6, loc="left")
        save(fig, "q3b_denoising")
        latex_table("Q3b", ["Classifier input", "Test acc", "MSE to clean", "ECE"],
                    [[k, f"{100*b['rows'][k]['acc']:.1f}", f"{b['rows'][k]['mse_to_clean']:.5f}",
                      f"{b['rows'][k]['ece']:.3f}"] for k in order])
    if have(f"{RESULTS}/q3c.json"):
        rows = load_json(f"{RESULTS}/q3c.json")["rows"]
        raw = [r for r in rows if r["encoder"] == "raw pixels"][0]
        fig, ax = plt.subplots(figsize=(3.4, 2.5))
        for i, r in enumerate([r for r in rows if r["encoder"] != "raw pixels"]):
            ax.scatter(r["test_mse"], r["probe_test_acc"], s=40, color=COLORS[i], label=r["encoder"],
                       edgecolor="white", linewidth=1.5, zorder=3)
        ax.axhline(raw["probe_test_acc"], color=GREY, ls="--", lw=0.8, label="probe on raw pixels")
        ax.set(xscale="log", xlabel="test reconstruction MSE (lower = better copy)",
               ylabel="linear probe test acc", title="Copy quality vs class information")
        ax.legend(fontsize=6)
        save(fig, "q3c_mse_vs_probe")
        latex_table("Q3c", ["Encoder", "Size", "Test MSE", "Probe acc", "20-NN acc"],
                    [[r["encoder"], r["code_size"], f"{r['test_mse']:.5f}", f"{100*r['probe_test_acc']:.1f}",
                      f"{100*r['knn20_test_acc']:.1f}"] for r in rows])


# ------------------------------------------------------------------ Q4
def q4():
    if have(f"{RESULTS}/q4a.json"):
        a = load_json(f"{RESULTS}/q4a.json")
        kernels = sorted({r["kernel"] for r in a["sweep"]}, key=["linear", "poly", "rbf"].index)
        fig, axes = plt.subplots(1, len(kernels), figsize=(7, 2.4), sharey=True)
        for ax, k in zip(axes, kernels):
            rows = [r for r in a["sweep"] if r["kernel"] == k]
            C = [r["C"] for r in rows]
            ax.plot(C, [r["train_acc"] for r in rows], "o--", color=COLORS[0], lw=1, ms=3, label="train acc")
            ax.plot(C, [r["val_acc"] for r in rows], "o-", color=COLORS[0], ms=4, label="val acc")
            ax.plot(C, [r["sv_fraction"] for r in rows], "s-", color=COLORS[1], ms=4, label="support-vector fraction")
            if a["selected"]["kernel"] == k:
                ax.axvline(a["selected"]["C"], color=GREY, ls=":", lw=0.8)
            ax.set(xscale="log", xlabel="C", title=f"{k} kernel", ylim=(0, 1.02))
        axes[0].set_ylabel("fraction")
        axes[-1].legend(loc="center right")
        save(fig, "q4a_sweep")
        latex_table("Q4a", ["Kernel", "C", "Train", "Val", "SV frac"],
                    [[r["kernel"], f"{r['C']:g}", f"{100*r['train_acc']:.1f}", f"{100*r['val_acc']:.1f}",
                      f"{r['sv_fraction']:.3f}"] for r in a["sweep"]]
                    + [[f"selected {a['selected']['kernel']}", f"{a['selected']['C']:g}", "test",
                        f"{100*a['test_acc']:.2f}", ""]])
    if have(f"{RESULTS}/q4b.json", f"{RESULTS}/q4b_images.npz"):
        b = load_json(f"{RESULTS}/q4b.json")
        z = np.load(f"{RESULTS}/q4b_images.npz")
        groups = [("margin_sv", "train SVs on the margin"), ("wrong_side_sv", "train SVs on wrong side"),
                  ("test_near_boundary", "test nearest boundary"), ("test_errors", "test errors")]
        for p in b["pairs"]:
            key = p["pair"]
            fig, axes = plt.subplots(4, 8, figsize=(6.6, 4.2))
            fig.subplots_adjust(left=0.17, hspace=0.45, wspace=0.08)
            for ar, (tag, label) in zip(axes, groups):
                imgs, sc, lab = z[f"{key}|{tag}"], z[f"{key}|{tag}|score"], z[f"{key}|{tag}|label"]
                show_images(ar, imgs, [f"{CLASSES[l][:4]} {s:+.2f}" for l, s in zip(lab, sc)])
                box = ar[0].get_position()
                fig.text(box.x0 - 0.01, (box.y0 + box.y1) / 2, label, ha="right", va="center", fontsize=6)
                if len(imgs) == 0:
                    ar[0].text(0, 0.5, "(none)", transform=ar[0].transAxes, fontsize=6, color=GREY)
            fig.suptitle(f"{key}: score > 0 means {key.split('-')[1]}", fontsize=8)
            save(fig, f"q4b_{key}")
            xy, lab, is_sv = z[f"{key}|pca_xy"], z[f"{key}|pca_label"], z[f"{key}|pca_is_sv"]
            fig, ax = plt.subplots(figsize=(3.2, 2.6))
            for i, c in enumerate(p["class_ids"]):
                m = lab == c
                ax.scatter(*xy[m & ~is_sv].T, s=3, alpha=0.35, color=COLORS[i], label=CLASSES[c])
                ax.scatter(*xy[m & is_sv].T, s=8, facecolor="none", edgecolor=COLORS[i], lw=0.6,
                           label=f"{CLASSES[c]} support vector")
            ax.set(title=f"{key} in 2-D (PCA)", xlabel="PC1", ylabel="PC2")
            ax.legend(fontsize=6, markerscale=2)
            save(fig, f"q4b_{key}_pca")
    if have(f"{RESULTS}/q4c.json"):
        c = load_json(f"{RESULTS}/q4c.json")
        t = np.array(c["test_contingency"])
        fig, ax = plt.subplots(figsize=(0.32 * t.shape[1] + 1.8, 3))
        im = ax.imshow(t, cmap="Blues", aspect="auto")
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                if t[i, j] > 0.15 * t.max():
                    ax.text(j, i, t[i, j], ha="center", va="center", fontsize=5,
                            color="white" if t[i, j] > 0.6 * t.max() else "black")
        ax.set_yticks(range(10), CLASSES, fontsize=6)
        ax.set_xticks(range(t.shape[1]))
        ax.grid(False)
        ax.set(xlabel="cluster", title=f"{c['selected']['method']} K={c['selected']['k']}: "
               f"test ARI {c['test_ari']:.3f}, NMI {c['test_nmi']:.3f}")
        fig.colorbar(im, ax=ax, fraction=0.046)
        save(fig, "q4c_contingency")
        latex_table("Q4c", ["Method", "K", "Val NMI", "Val ARI"],
                    [[r["method"], r["k"], f"{r['val_nmi']:.3f}", f"{r['val_ari']:.3f}"] for r in c["selection"]])


if __name__ == "__main__":
    for part in (q1, q2, q3, q4):
        print(part.__name__)
        part()
    with open(f"{FIGS}/tables.tex", "w") as f:
        for title, lines in TABLES:
            f.write(f"% {title}\n" + "\n".join(lines) + "\n\n")
    print("wrote", f"{FIGS}/tables.tex")
