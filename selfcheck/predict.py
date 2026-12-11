"""Stage 1: run the six trained polyp models on one split and save, for every
model and image, the Dice against the reference and the self-check scores.

    python -m selfcheck.predict --config config.toml --split val --out cache
    python -m selfcheck.predict --config config.toml --split test --out cache   # once, at the end

Writes cache/scores_{split}.npz. Nothing here is fitted or tuned.
"""
import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import torch

from . import scores as S
from .tta import TRANSFORMS, apply, invert

SCORE_NAMES = ("predicted_area", "mean_confidence", "foreground_confidence", "negative_entropy", "tta_agreement", "ensemble_agreement")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cfg = tomllib.loads(args.config.read_text())
    src = cfg["source"]

    repo = (args.config.parent / src["polyp_repo"]).resolve()
    assert (repo / "polypseg" / "model.py").exists(), f"polyp-segmentation project not found at {repo}"
    sys.path.insert(0, str(repo))
    from polypseg.data import load_splits, to_model_input
    from polypseg.metrics import dice
    from polypseg.model import build_model
    from polypseg.train import get_device, predict_probabilities

    pcfg = tomllib.loads((repo / src["polyp_config"]).read_text())
    threshold = pcfg["eval"]["threshold"]
    data_cfg = {**pcfg["data"], "path": str(repo / pcfg["data"]["path"])}
    run_dirs = sorted(p for p in (repo / src["runs_root"]).iterdir() if (p / "run_info.json").exists())
    assert run_dirs, f"no finished runs under {repo / src['runs_root']}"
    for d in run_dirs:
        run_cfg = tomllib.loads((d / "config.toml").read_text())
        for section in ("data", "model", "train"):
            assert run_cfg[section] == pcfg[section], f"{d.name}: [{section}] differs from the polyp config"

    images, masks = load_splits(data_cfg, splits=(args.split,))[args.split]
    reference = masks.astype(bool)
    device = get_device(cfg["predict"]["device"])

    names, losses, dices, own_masks, per_run = [], [], [], [], []
    for d in run_dirs:
        info = json.loads((d / "run_info.json").read_text())
        ckpt = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
        model = build_model(pcfg["model"])
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        x = to_model_input(images, np.array(ckpt["mean"]), np.array(ckpt["std"]))
        tta_masks, prob = [], None
        for k, flip in TRANSFORMS:
            p_t = predict_probabilities(model, apply(x, k, flip), device, cfg["predict"]["batch_size"])
            p = invert(torch.from_numpy(p_t), k, flip).numpy()        # back in the frame of the original image
            assert p.shape == reference.shape
            if (k, flip) == TRANSFORMS[0]:
                prob = p                                               # the deployed, single-pass prediction
            tta_masks.append(p > threshold)
        mask = tta_masks[0]
        names.append(d.name); losses.append(info["loss"]); own_masks.append(mask)
        dices.append(dice(mask, reference))
        per_run.append({
            "predicted_area": S.predicted_area(mask),
            "mean_confidence": S.mean_confidence(prob),
            "foreground_confidence": S.foreground_confidence(prob, mask),
            "negative_entropy": S.negative_entropy(prob),
            "tta_agreement": S.agreement(mask, np.stack(tta_masks[1:])),
        })
        print(f"{d.name}: mean Dice {dices[-1].mean():.4f} on {args.split}", flush=True)

    # Ensemble agreement: each model against the OTHER seeds trained with the same loss.
    for i, name in enumerate(names):
        peers = [own_masks[j] for j in range(len(names)) if j != i and losses[j] == losses[i]]
        assert len(peers) >= 1, f"{name}: no other seed with loss {losses[i]}"
        per_run[i]["ensemble_agreement"] = S.agreement(own_masks[i], np.stack(peers))

    scores = np.stack([[r[s] for s in SCORE_NAMES] for r in per_run])          # (runs, scores, images)
    assert scores.shape == (len(names), len(SCORE_NAMES), len(images)) and np.isfinite(scores).all()

    if args.split == "test":                                                   # same masks as the published evaluation?
        published = json.loads((repo / src["published_results"]).read_text())["runs"]
        for name, d_ in zip(names, dices):
            gap = abs(float(d_.mean()) - published[name]["dice"])
            assert gap <= src["dice_match_tolerance"], f"{name}: test Dice differs from the published value by {gap:.4f}"

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / f"scores_{args.split}.npz", run_names=np.array(names), losses=np.array(losses),
             score_names=np.array(SCORE_NAMES), dice=np.stack(dices), scores=scores,
             failure_dice=np.float64(pcfg["eval"]["failure_dice"]), threshold=np.float64(threshold))
    print(f"wrote {args.out / f'scores_{args.split}.npz'}")


if __name__ == "__main__":
    main()
