# q4.py — BONUS: SVMs and clustering on one fixed representation
#
# Fixed representation: the 256 numbers before the last layer of cnn_clean (Q1a),
# standardised with the mean/std of the SVM training subset. Never changed here.
# (Feature dimensions that are always 0 on the subset - dead ReLUs - are dropped.)
#
# Subset: a stratified 10,000-image subset of the 45k training split, drawn with my
# seed BEFORE any model selection, saved to splits/, and used for every SVM and
# for clustering. Validation = the full 5k validation split.
#
# (a) kernels linear / poly (degree 3) / rbf  x  C = 0.001 ... 100 (6 values, 5 orders
#     of magnitude). For each: train acc, val acc, fraction of support vectors.
#     Choose by validation accuracy only, then test once.
# (b) The 3 class pairs the chosen SVM confuses most on test. For each pair a binary SVM
#     with the same kernel / C / gamma is fit on the subset restricted to those two classes
#     (this is exactly the one-vs-one sub-problem inside the multi-class SVM; agreement is
#     reported). Saved: support vectors, test images nearest the boundary, test errors,
#     all with decision scores, plus geometry numbers and a 2-D PCA view.
# (c) K-means and Gaussian mixture, K in {5,10,15,20}, fit WITHOUT labels on the subset.
#     Method and K chosen by validation NMI. Test images assigned to clusters, then
#     test labels used only to score: ARI, NMI, contingency table, and where clustering
#     and the SVM disagree.
#
# Run:  python q4.py --part a / b / c   (or all)

import os
import time
import pickle
import argparse
import warnings
import numpy as np
import torch
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score, confusion_matrix)

from common import (Data, OUT, RUNS, RESULTS, QUICK_TEST, SEED, CLASSES, to_float,
                    train_or_load, save_json, load_json)
from models import CNN

C_VALUES = [0.001, 0.01, 0.1, 1, 10, 100]
KERNELS = ["linear", "poly", "rbf"]


@torch.no_grad()
def cnn_features(model, x_uint8, batch=1000):
    model.eval()
    return torch.cat([model.features(to_float(x_uint8[i:i + batch])).cpu()
                      for i in range(0, len(x_uint8), batch)]).numpy()


def get_representation(data, subset_size):
    y_all = data.y_train.cpu().numpy()
    path = f"{OUT}/splits/q4_subset_{SEED}_{subset_size}.npz"
    if os.path.exists(path):
        subset = np.load(path)["subset"]
    else:
        subset, _ = train_test_split(np.arange(len(y_all)), train_size=subset_size,
                                     stratify=y_all, random_state=SEED)
        subset = np.sort(subset)
        np.savez(path, subset=subset)

    cnn, _ = train_or_load("cnn_clean", lambda: CNN(data.mean, data.std), data, "clean", "Q1a")
    f_train = cnn_features(cnn, data.x_train)[subset]
    f_val, f_test = cnn_features(cnn, data.x_val), cnn_features(cnn, data.x_test)

    keep = f_train.std(0) > 1e-6                # drop dead (always-zero) dimensions
    f_train, f_val, f_test = (f[:, keep].astype(np.float64) for f in (f_train, f_val, f_test))
    scaler = StandardScaler().fit(f_train)
    R = {"X_train": scaler.transform(f_train), "y_train": y_all[subset], "subset": subset,
         "X_val": scaler.transform(f_val), "y_val": data.y_val.cpu().numpy(),
         "X_test": scaler.transform(f_test), "y_test": data.y_test.cpu().numpy(),
         "kept_dims": int(keep.sum())}
    R["gamma"] = 1.0 / (R["X_train"].shape[1] * R["X_train"].var())   # sklearn's "scale" value
    print(f"representation: {R['kept_dims']} dims, subset {len(subset)}, gamma {R['gamma']:.5f}")
    return R


def make_svm(kernel, C, gamma):
    extra = {"degree": 3, "coef0": 1.0} if kernel == "poly" else {}
    if kernel != "linear":
        extra["gamma"] = gamma
    return SVC(kernel=kernel, C=C, decision_function_shape="ovo",
               cache_size=2000, max_iter=5_000_000, **extra)


# ----------------------------------------------------------------------
def part_a(R):
    sweep = []
    for kernel in KERNELS:
        for C in C_VALUES:
            start = time.time()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                svm = make_svm(kernel, C, R["gamma"]).fit(R["X_train"], R["y_train"])
            row = {"kernel": kernel, "C": C,
                   "train_acc": svm.score(R["X_train"], R["y_train"]),
                   "val_acc": svm.score(R["X_val"], R["y_val"]),
                   "sv_fraction": len(svm.support_) / len(R["y_train"]),
                   "seconds": round(time.time() - start, 1),
                   "converged": not any("max_iter" in str(x.message) for x in w)}
            sweep.append(row)
            print(f"  {kernel:6s} C={C:<6g} train={row['train_acc']:.4f}  val={row['val_acc']:.4f}  "
                  f"SV={row['sv_fraction']:.3f}  ({row['seconds']}s)")

    # pick by validation accuracy; on a tie prefer fewer support vectors
    best = max(sweep, key=lambda r: (r["val_acc"], -r["sv_fraction"]))
    svm = make_svm(best["kernel"], best["C"], R["gamma"]).fit(R["X_train"], R["y_train"])
    pred = svm.predict(R["X_test"])
    test_acc = float((pred == R["y_test"]).mean())
    cm = confusion_matrix(R["y_test"], pred, labels=range(10))
    with open(f"{RUNS}/q4_svm.pkl", "wb") as f:
        pickle.dump(svm, f)
    print(f"  selected {best['kernel']} C={best['C']}  ->  TEST {test_acc:.4f}")
    save_json({"representation": "cnn_clean penultimate layer, standardised",
               "kept_dims": R["kept_dims"], "subset_size": len(R["y_train"]), "gamma": R["gamma"],
               "sweep": sweep, "selected": {"kernel": best["kernel"], "C": best["C"],
                                            "val_acc": best["val_acc"]},
               "test_acc": test_acc, "test_confusion": cm.tolist(),
               "test_recall_per_class": (cm.diagonal() / cm.sum(1)).tolist()}, f"{RESULTS}/q4a.json")


# ----------------------------------------------------------------------
def part_b(R, data, n_pairs=3, n_show=8):
    a = load_json(f"{RESULTS}/q4a.json")
    kernel, C = a["selected"]["kernel"], a["selected"]["C"]
    cm = np.array(a["test_confusion"])
    both_ways = cm + cm.T
    np.fill_diagonal(both_ways, 0)
    upper = np.triu_indices(10, 1)
    worst = np.argsort(-both_ways[upper])[:n_pairs]
    pairs = [(int(upper[0][w]), int(upper[1][w])) for w in worst]

    with open(f"{RUNS}/q4_svm.pkl", "rb") as f:
        svm_all = pickle.load(f)
    ovo_column = {pair: i for i, pair in enumerate((i, j) for i in range(10) for j in range(i + 1, 10))}
    multi_scores = svm_all.decision_function(R["X_test"])

    train_imgs = data.x_train.cpu().numpy()[R["subset"]].transpose(0, 2, 3, 1)
    test_imgs = data.x_test.cpu().numpy().transpose(0, 2, 3, 1)
    results, images = [], {}

    for ci, cj in pairs:
        key = f"{CLASSES[ci]}-{CLASSES[cj]}"
        in_tr = np.isin(R["y_train"], [ci, cj])
        in_te = np.isin(R["y_test"], [ci, cj])
        X, y = R["X_train"][in_tr], R["y_train"][in_tr]
        svm = make_svm(kernel, C, R["gamma"]).fit(X, y)          # score > 0 means class cj
        score_tr = svm.decision_function(X)
        score_te = svm.decision_function(R["X_test"][in_te])
        y_te = R["y_test"][in_te]
        pred_te = np.where(score_te > 0, cj, ci)

        # check it matches the pair classifier inside the multi-class SVM
        ovo = multi_scores[in_te, ovo_column[(ci, cj)]]
        agreement = float((np.where(ovo > 0, ci, cj) == pred_te).mean())

        alpha = np.abs(svm.dual_coef_[0])
        sv = svm.support_
        at_bound = np.isclose(alpha, C, rtol=1e-3)               # alpha = C: inside margin / wrong side
        sv_score, sv_label = score_tr[sv], y[sv]
        wrong_side = np.where(sv_label == cj, sv_score < 0, sv_score > 0)
        on_margin = sv[~at_bound][np.argsort(np.abs(sv_score[~at_bound]))][:n_show]
        violators = sv[at_bound & wrong_side][np.argsort(-np.abs(sv_score[at_bound & wrong_side]))][:n_show]
        nearest = np.argsort(np.abs(score_te))[:n_show]
        errors = np.where(pred_te != y_te)[0]
        worst_errors = errors[np.argsort(-np.abs(score_te[errors]))][:n_show]

        Xi, Xj = X[y == ci], X[y == cj]
        spread = 0.5 * (np.linalg.norm(Xi - Xi.mean(0), axis=1).mean() +
                        np.linalg.norm(Xj - Xj.mean(0), axis=1).mean())
        distance = np.linalg.norm(Xi.mean(0) - Xj.mean(0))
        pca = PCA(2, random_state=SEED).fit(X)

        tr_index, te_index = np.where(in_tr)[0], np.where(in_te)[0]
        for tag, idx, scores, labels, pool, where in [
                ("margin_sv", on_margin, score_tr, y, train_imgs, tr_index),
                ("wrong_side_sv", violators, score_tr, y, train_imgs, tr_index),
                ("test_near_boundary", nearest, score_te, y_te, test_imgs, te_index),
                ("test_errors", worst_errors, score_te, y_te, test_imgs, te_index)]:
            images[f"{key}|{tag}"] = pool[where[idx]]
            images[f"{key}|{tag}|score"] = scores[idx]
            images[f"{key}|{tag}|label"] = labels[idx]
        images[f"{key}|pca_xy"] = pca.transform(X)
        images[f"{key}|pca_label"] = y
        images[f"{key}|pca_is_sv"] = np.isin(np.arange(len(y)), sv)

        row = {"pair": key, "class_ids": [ci, cj],
               "test_confusions": {f"{CLASSES[ci]}->{CLASSES[cj]}": int(cm[ci, cj]),
                                   f"{CLASSES[cj]}->{CLASSES[ci]}": int(cm[cj, ci])},
               "binary_test_acc": float((pred_te == y_te).mean()),
               "agreement_with_multiclass_svm": agreement,
               "n_support_vectors": int(len(sv)), "sv_fraction": len(sv) / len(y),
               "fraction_sv_at_bound": float(at_bound.mean()),
               "train_points_on_wrong_side": int((at_bound & wrong_side).sum()),
               "test_inside_margin": float((np.abs(score_te) < 1).mean()),
               "test_errors_inside_margin": float((np.abs(score_te[errors]) < 1).mean()) if len(errors) else None,
               "centroid_distance": float(distance), "mean_class_spread": float(spread),
               "separation_ratio": float(distance / spread)}
        results.append(row)
        print("  ", row)

    # separation ratio for every pair, to relate geometry to difficulty
    all_pairs = {}
    for i in range(10):
        for j in range(i + 1, 10):
            Xi, Xj = R["X_train"][R["y_train"] == i], R["X_train"][R["y_train"] == j]
            spread = 0.5 * (np.linalg.norm(Xi - Xi.mean(0), axis=1).mean() +
                            np.linalg.norm(Xj - Xj.mean(0), axis=1).mean())
            all_pairs[f"{CLASSES[i]}-{CLASSES[j]}"] = {
                "separation_ratio": float(np.linalg.norm(Xi.mean(0) - Xj.mean(0)) / spread),
                "test_confusions": int(both_ways[i, j])}
    save_json({"selected": a["selected"], "pairs": results, "all_pairs": all_pairs}, f"{RESULTS}/q4b.json")
    np.savez_compressed(f"{RESULTS}/q4b_images.npz", **images)


# ----------------------------------------------------------------------
def make_clusterer(method, k):
    if method == "kmeans":
        return KMeans(k, n_init=10, random_state=SEED)
    return GaussianMixture(k, covariance_type="diag", n_init=3, reg_covar=1e-3, random_state=SEED)


def part_c(R, ks):
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(R["y_val"]), size=min(2000, len(R["y_val"])), replace=False)
    selection = []
    for method in ["kmeans", "gmm"]:
        for k in ks:
            model = make_clusterer(method, k).fit(R["X_train"])     # no labels
            c_val = model.predict(R["X_val"])
            row = {"method": method, "k": k,
                   "val_nmi": normalized_mutual_info_score(R["y_val"], c_val),
                   "val_ari": adjusted_rand_score(R["y_val"], c_val),
                   "val_silhouette": silhouette_score(R["X_val"][sample], c_val[sample])
                   if len(set(c_val[sample])) > 1 else None}
            selection.append(row)
            print(f"  {method:6s} K={k:2d}  val NMI={row['val_nmi']:.4f}  ARI={row['val_ari']:.4f}")

    best = max(selection, key=lambda r: r["val_nmi"])
    model = make_clusterer(best["method"], best["k"]).fit(R["X_train"])
    c_train, c_test = model.predict(R["X_train"]), model.predict(R["X_test"])
    y_test, K = R["y_test"], best["k"]          # test labels used only from here on

    table = np.zeros((10, K), dtype=int)         # rows = true class, columns = cluster
    np.add.at(table, (y_test, c_test), 1)
    train_table = np.zeros((10, K), dtype=int)
    np.add.at(train_table, (R["y_train"], c_train), 1)
    cluster_to_class = train_table.argmax(0)     # each cluster's majority class, from TRAIN
    cluster_pred = cluster_to_class[c_test]

    a = load_json(f"{RESULTS}/q4a.json")
    cm = np.array(a["test_confusion"])
    svm_recall = cm.diagonal() / cm.sum(1)
    cluster_recall = np.array([(cluster_pred[y_test == c] == c).mean() for c in range(10)])

    # disagreement per pair: clustering mixes the pair (similar cluster profiles)
    # while the SVM separates it (few confusions)
    P = table / table.sum(1, keepdims=True)
    pairs = []
    for i in range(10):
        for j in range(i + 1, 10):
            overlap = float(P[i] @ P[j] / (np.linalg.norm(P[i]) * np.linalg.norm(P[j]) + 1e-12))
            svm_conf = float((cm[i, j] + cm[j, i]) / (cm[i].sum() + cm[j].sum()))
            pairs.append({"pair": f"{CLASSES[i]}-{CLASSES[j]}", "cluster_overlap": overlap,
                          "svm_confusion_rate": svm_conf, "disagreement": overlap - svm_conf})
    pairs.sort(key=lambda p: -p["disagreement"])
    per_class = [{"class": CLASSES[c], "svm_recall": float(svm_recall[c]),
                  "cluster_recall": float(cluster_recall[c])} for c in range(10)]

    result = {"selection": selection, "selected": best,
              "rule": "highest validation NMI (labels never used for fitting)",
              "test_ari": adjusted_rand_score(y_test, c_test),
              "test_nmi": normalized_mutual_info_score(y_test, c_test),
              "test_contingency": table.tolist(), "cluster_to_class": cluster_to_class.tolist(),
              "cluster_majority_test_acc": float((cluster_pred == y_test).mean()),
              "svm_test_acc": a["test_acc"], "per_class": per_class,
              "top_disagreement_pairs": pairs[:5], "all_pairs": pairs}
    print(f"  selected {best['method']} K={K}: TEST ARI={result['test_ari']:.4f}  NMI={result['test_nmi']:.4f}")
    print("  biggest disagreement:", pairs[0])
    save_json(result, f"{RESULTS}/q4c.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", default="all", choices=["a", "b", "c", "all"])
    parser.add_argument("--subset", type=int, default=1000 if QUICK_TEST else 10000)
    args = parser.parse_args()
    data = Data()
    R = get_representation(data, args.subset)
    if args.part in ("a", "all"):
        part_a(R)
    if args.part in ("b", "all"):
        part_b(R, data)
    if args.part in ("c", "all"):
        part_c(R, ks=(3, 5, 10) if QUICK_TEST else (5, 10, 15, 20))
