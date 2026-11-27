# q2.py — CNN vs MLP
#
# Fairness criterion (fixed BEFORE looking at results; also in PREDICTIONS.md):
#   parameters within 10% (MLP 1.71M vs CNN 1.61M - the MLP gets slightly more),
#   same 45k/5k split, no augmentation, same optimiser (AdamW lr 1e-3, cosine),
#   same batch size, epochs and seed, each model's checkpoint picked by its own
#   best validation accuracy, test set used once.
#
# (a) mlp_clean vs cnn_clean (both reused from Q1a).
#     Proposed reason: the CNN's locality + weight sharing exploit the fact that
#     neighbouring pixels are related.
# (b) Fixed pixel permutation -> same pixel values, spatial structure destroyed.
#     Retrain both, test on images permuted the same way.
#     Expected: MLP unchanged, CNN drops to about MLP level.
# (c) Two explanations of the CNN's behaviour:
#       E1: it relies on LOCAL patterns (texture, colour, small parts)
#       E2: it relies on the GLOBAL layout (object shape)
#     Experiment: shuffle p x p tiles. Tiles keep local texture, lose the layout.
#       - test-time: clean-trained models on tile-shuffled test images, p = 16, 8, 4, 2
#       - retrained: both models trained AND tested on 8x8 tile-shuffled images
#     E1 predicts: gradual drop with tile size, retrained CNN stays well above MLP.
#     E2 predicts: sharp drop once layout breaks, even after retraining.
#     Errors (per-class accuracy, confusion) and confidence (ECE, confidence on
#     right vs wrong answers) are recorded for every condition.
#
# Run:  python q2.py

from common import (Data, RESULTS, CLASSES, TRANSFORMS, train_or_load, evaluate,
                    confidence_stats, save_json)
from models import MLP, CNN


def main():
    data = Data()
    m, s = data.mean, data.std
    models = {
        "mlp_clean": train_or_load("mlp_clean", lambda: MLP(m, s), data, "clean", "Q1a"),
        "cnn_clean": train_or_load("cnn_clean", lambda: CNN(m, s), data, "clean", "Q1a"),
        "mlp_pixperm": train_or_load("mlp_pixperm", lambda: MLP(m, s), data, "pixperm", "Q1a"),
        "cnn_pixperm": train_or_load("cnn_pixperm", lambda: CNN(m, s), data, "pixperm", "Q2b"),
        "mlp_patch8": train_or_load("mlp_patch8", lambda: MLP(m, s), data, "patch8", "Q2c"),
        "cnn_patch8": train_or_load("cnn_patch8", lambda: CNN(m, s), data, "patch8", "Q2c"),
    }

    # ---- the table of all models ----
    table = []
    print("\nQ2 models (each trained and tested under its own condition)")
    for name, (model, info) in models.items():
        table.append({"model": name, "params": info["params"], "condition": info["condition"],
                      "introduced_in": info["introduced_in"], "val_acc": info["val_acc"],
                      "test_acc": info["test_acc"], "test_ece": info["test_confidence"]["ece"]})
        print(f"  {name:12s} params={info['params']:,}  val={info['val_acc']:.3f}  "
              f"TEST={info['test_acc']:.3f}  ECE={info['test_confidence']['ece']:.3f}")
    acc = {r["model"]: r["test_acc"] for r in table}

    part_b = {"mlp_change": acc["mlp_pixperm"] - acc["mlp_clean"],
              "cnn_change": acc["cnn_pixperm"] - acc["cnn_clean"],
              "cnn_lead_clean": acc["cnn_clean"] - acc["mlp_clean"],
              "cnn_lead_pixperm": acc["cnn_pixperm"] - acc["mlp_pixperm"]}
    print("  Q2(b):", part_b)

    # ---- (c) test-time tile-shuffle sweep on the clean-trained models ----
    sweep = {}
    for name in ["mlp_clean", "cnn_clean"]:
        sweep[name] = {}
        for cond in ["clean", "patch16", "patch8", "patch4", "patch2"]:
            r = evaluate(models[name][0], data.x_test, data.y_test, TRANSFORMS[cond])
            sweep[name][cond] = confidence_stats(r["probs"], r["y"])
            st = sweep[name][cond]
            print(f"  Q2(c) {name} tested on {cond:8s}: acc={st['acc']:.3f}  ece={st['ece']:.3f}  "
                  f"conf right={st['mean_conf_correct']}  conf wrong={st['mean_conf_wrong']}")

    # ---- (c) retrained on 8x8 tiles, tested on 8x8 tiles ----
    retrained = {}
    for name in ["mlp_patch8", "cnn_patch8"]:
        r = evaluate(models[name][0], data.x_test, data.y_test, TRANSFORMS["patch8"])
        retrained[name] = confidence_stats(r["probs"], r["y"])
        print(f"  Q2(c) {name}: acc={retrained[name]['acc']:.3f}  ece={retrained[name]['ece']:.3f}")

    per_class = [{"class": CLASSES[c],
                  "cnn_clean": sweep["cnn_clean"]["clean"]["per_class_acc"][c],
                  "cnn_clean_on_patch8": sweep["cnn_clean"]["patch8"]["per_class_acc"][c],
                  "cnn_retrained_patch8": retrained["cnn_patch8"]["per_class_acc"][c]}
                 for c in range(10)]

    save_json({"table": table, "part_b": part_b,
               "clean_confidence": {n: models[n][1]["test_confidence"] for n in ["mlp_clean", "cnn_clean"]},
               "part_c_testtime_sweep": sweep, "part_c_retrained": retrained,
               "part_c_per_class": per_class}, f"{RESULTS}/q2.json")
    print("saved results/q2.json")


if __name__ == "__main__":
    main()
