"""Stage 2: how well does each self-check score detect failed segmentations?

    python -m selfcheck.analyse --config config.toml --cache cache --out results

Reads cache/scores_val.npz and cache/scores_test.npz. The only quantity taken
from validation is the review cut-off of each score (flag_budget). Writes
results/results.json, auroc.png, review_curve.png and scatter.png.
"""
import argparse
import json
import tomllib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import stats as T


def load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["run_names"], d["score_names"] = [str(x) for x in d["run_names"]], [str(x) for x in d["score_names"]]
    d["failure"] = d["dice"] < float(d["failure_dice"])
    return d


def mean_sd(v) -> dict:
    v = np.asarray(v, dtype=np.float64)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    acfg = tomllib.loads(args.config.read_text())["analysis"]

    val, test = load(args.cache / "scores_val.npz"), load(args.cache / "scores_test.npz")
    assert val["run_names"] == test["run_names"] and val["score_names"] == test["score_names"]
    runs, names = test["run_names"], test["score_names"]
    R, n_test = len(runs), test["dice"].shape[1]
    ref = names.index(acfg["reference_score"])
    boot = dict(n_images=n_test, n_boot=acfg["n_bootstrap"], seed=acfg["bootstrap_seed"], level=acfg["ci_level"])
    fractions = np.linspace(0.0, acfg["max_flag_fraction"], acfg["flag_fraction_points"])

    def mean_auroc(split, s, idx=None):
        vals = []
        for r in range(R):
            sc, fl = split["scores"][r, s], split["failure"][r]
            if idx is not None:
                sc, fl = sc[idx], fl[idx]
            vals.append(T.auroc_low_score_detects_failure(sc, fl))
        return float(np.mean(vals))

    results = {
        "n_val": int(val["dice"].shape[1]), "n_test": int(n_test), "models": runs,
        "failure_dice": float(test["failure_dice"]), "flag_budget": acfg["flag_budget"],
        "failures_per_model": {"val": {r: int(val["failure"][i].sum()) for i, r in enumerate(runs)},
                               "test": {r: int(test["failure"][i].sum()) for i, r in enumerate(runs)}},
        "mean_test_dice_all_images": mean_sd(test["dice"].mean(axis=1)),
        "scores": {},
    }
    curves = {}
    for s, name in enumerate(names):
        per_model = {"auroc": [], "spearman": [], "val_auroc": [], "op": []}
        for r in range(R):
            sc, dc, fl = test["scores"][r, s], test["dice"][r], test["failure"][r]
            per_model["auroc"].append(T.auroc_low_score_detects_failure(sc, fl))
            per_model["spearman"].append(T.spearman(sc, dc))
            per_model["val_auroc"].append(T.auroc_low_score_detects_failure(val["scores"][r, s], val["failure"][r]))
            cut = T.flag_cutoff(val["scores"][r, s], acfg["flag_budget"])
            per_model["op"].append(T.operating_point(sc, dc, fl, cut))
        curves[name] = np.mean([T.risk_coverage(test["scores"][r, s], test["dice"][r], fractions) for r in range(R)], axis=0)
        entry = {
            "test_auroc": {**mean_sd(per_model["auroc"]), "per_model": per_model["auroc"],
                           "ci_images": T.bootstrap_mean_over_models(lambda i, s=s: mean_auroc(test, s, i), **boot)},
            "val_auroc": mean_sd(per_model["val_auroc"]),
            "test_spearman_with_dice": mean_sd(per_model["spearman"]),
            "review_at_budget": {k: mean_sd([o[k] for o in per_model["op"]]) for k in per_model["op"][0]},
        }
        if s != ref:
            diff = lambda i, s=s: mean_auroc(test, s, i) - mean_auroc(test, ref, i)
            entry["auroc_minus_reference"] = {"mean": mean_auroc(test, s) - mean_auroc(test, ref),
                                              "ci_images": T.bootstrap_mean_over_models(diff, **boot)}
        results["scores"][name] = entry
    curves["oracle (true Dice)"] = np.mean([T.risk_coverage(test["dice"][r], test["dice"][r], fractions) for r in range(R)], axis=0)
    results["review_curve"] = {"flag_fractions": fractions.tolist(), "mean_dice_unflagged": {k: v.tolist() for k, v in curves.items()}}

    # POST HOC (added after the planned results were seen, to explain them; descriptive only):
    # how much of foreground_confidence's result is the "empty prediction scores 0" rule?
    area, fg = names.index("predicted_area"), names.index("foreground_confidence")
    empty = test["scores"][:, area] == 0                                        # (runs, images): nothing predicted
    results["post_hoc"] = {
        "empty_predictions_per_model": {r: int(empty[i].sum()) for i, r in enumerate(runs)},
        "empty_predictions_that_are_failures": {r: int((empty[i] & test["failure"][i]).sum()) for i, r in enumerate(runs)},
        "foreground_confidence_auroc_excluding_empty": mean_sd([
            T.auroc_low_score_detects_failure(test["scores"][i, fg][~empty[i]], test["failure"][i][~empty[i]]) for i in range(R)]),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2))

    fig, ax = plt.subplots(figsize=(7, 4))
    means = [results["scores"][n]["test_auroc"]["mean"] for n in names]
    lo = [m - results["scores"][n]["test_auroc"]["ci_images"][0] for m, n in zip(means, names)]
    hi = [results["scores"][n]["test_auroc"]["ci_images"][1] - m for m, n in zip(means, names)]
    ax.barh(names[::-1], means[::-1], xerr=[lo[::-1], hi[::-1]], capsize=3, color="C0")
    ax.axvline(0.5, color="k", ls="--", lw=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"AUROC for detecting Dice < {results['failure_dice']}")
    ax.set_title(f"Mean of {R} models; bars: 95% CI over test images", fontsize=9)
    fig.tight_layout(); fig.savefig(args.out / "auroc.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, v in curves.items():
        ax.plot(fractions * 100, v, "k--" if k.startswith("oracle") else "-", label=k)
    ax.axhline(results["mean_test_dice_all_images"]["mean"], color="0.6", lw=1, label="no review (random flagging)")
    ax.set_xlabel("% of test images sent for review (lowest score first)")
    ax.set_ylabel(f"mean Dice of the images NOT reviewed (mean of {R} models)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(args.out / "review_curve.png", dpi=130); plt.close(fig)

    r = runs.index(acfg["example_run"])
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharey=True)
    for ax, (s, name) in zip(axes.ravel(), enumerate(names)):
        fl = test["failure"][r]
        ax.scatter(test["scores"][r, s][~fl], test["dice"][r][~fl], s=10, c="C0", label="Dice >= cut-off")
        ax.scatter(test["scores"][r, s][fl], test["dice"][r][fl], s=14, c="C3", label="failure")
        ax.set_title(f"{name}\nAUROC {results['scores'][name]['test_auroc']['per_model'][r]:.2f}", fontsize=9)
        ax.set_xlabel("score")
    axes[0, 0].set_ylabel("Dice vs reference"); axes[1, 0].set_ylabel("Dice vs reference"); axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Model {acfg['example_run']} (fixed in advance), {n_test} test images")
    fig.tight_layout(); fig.savefig(args.out / "scatter.png", dpi=130); plt.close(fig)

    for name in names:
        e = results["scores"][name]
        op = e["review_at_budget"]
        print(f"{name:22s} AUROC {e['test_auroc']['mean']:.3f} CI {e['test_auroc']['ci_images'][0]:.3f}-{e['test_auroc']['ci_images'][1]:.3f}"
              f" | flagged {op['flagged_fraction']['mean']:.2f} caught {op['failures_caught']['mean']:.2f} kept-Dice {op['mean_dice_unflagged']['mean']:.3f}")


if __name__ == "__main__":
    main()
