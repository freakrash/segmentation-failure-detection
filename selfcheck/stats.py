"""Statistics for 'does a score detect failed segmentations?'.

A FAILURE is an image whose Dice against the reference is below a fixed
cut-off. Scores are oriented higher = better, so a good score is LOW on failures.
"""
import numpy as np
from scipy.stats import rankdata, spearmanr


def auroc_low_score_detects_failure(score: np.ndarray, failure: np.ndarray) -> float:
    """Probability that a randomly chosen failed image has a LOWER score than a
    randomly chosen successful one (ties count one half). 0.5 = uninformative,
    1.0 = perfect, below 0.5 = the score points the wrong way."""
    assert score.shape == failure.shape and score.ndim == 1 and failure.dtype == bool
    n_fail, n_ok = int(failure.sum()), int((~failure).sum())
    assert n_fail > 0 and n_ok > 0, f"need both classes, got {n_fail} failures and {n_ok} successes"
    ranks = rankdata(-score)                                  # rank 1 = highest score; ties share the mean rank
    u = ranks[failure].sum() - n_fail * (n_fail + 1) / 2      # Mann-Whitney U of the failures
    return float(u / (n_fail * n_ok))


def spearman(score: np.ndarray, dice: np.ndarray) -> float:
    assert score.shape == dice.shape and score.ndim == 1
    return float(spearmanr(score, dice).statistic)


def flag_cutoff(val_score: np.ndarray, budget: float) -> float:
    """Score at or below which an image is sent for review, set so that the
    lowest `budget` fraction of VALIDATION images would be flagged."""
    assert 0 < budget < 1 and val_score.ndim == 1
    return float(np.quantile(val_score, budget))


def operating_point(score: np.ndarray, dice: np.ndarray, failure: np.ndarray, cutoff: float) -> dict:
    """What happens if every image with score <= cutoff goes to a human."""
    assert score.shape == dice.shape == failure.shape
    flagged = score <= cutoff
    kept = ~flagged
    assert failure.any() and kept.any()
    return {
        "flagged_fraction": float(flagged.mean()),
        "failures_caught": float((flagged & failure).sum() / failure.sum()),
        "failure_rate_unflagged": float(failure[kept].mean()),
        "mean_dice_unflagged": float(dice[kept].mean()),
    }


def risk_coverage(score: np.ndarray, dice: np.ndarray, flag_fractions: np.ndarray) -> np.ndarray:
    """Mean Dice of the images that remain after flagging the lowest-scoring
    fraction f, for each f. Ties are broken by original order (stable sort)."""
    assert score.shape == dice.shape and score.ndim == 1
    order = np.argsort(score, kind="stable")                  # lowest score first = flagged first
    n, out = len(score), []
    for f in flag_fractions:
        n_flag = int(round(float(f) * n))
        rest = dice[order[n_flag:]]
        assert len(rest) > 0, f"flag fraction {f} leaves no image"
        out.append(float(rest.mean()))
    return np.array(out)


def bootstrap_mean_over_models(fn, n_images: int, n_boot: int, seed: int, level: float) -> list:
    """Percentile interval for a statistic that is averaged over models, with
    IMAGES resampled (the same resample for every model). `fn(idx)` returns
    the statistic for the image indices `idx`."""
    rng = np.random.default_rng(seed)
    values = np.array([fn(rng.integers(0, n_images, size=n_images)) for _ in range(n_boot)])
    alpha = (1 - level) / 2
    return [float(np.quantile(values, alpha)), float(np.quantile(values, 1 - alpha))]
