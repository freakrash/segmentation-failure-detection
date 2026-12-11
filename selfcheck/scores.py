"""Self-check scores: numbers a segmentation model can compute about its own
output WITHOUT a reference mask. Every score is oriented so that
HIGHER = the model's mask is expected to be better.

Array conventions:
  prob   float (N, H, W)  polyp probability per pixel, 0..1
  mask   bool  (N, H, W)  prob > threshold
All functions return one float64 value per image, shape (N,).
"""
import numpy as np


def _dice(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Dice overlap of two boolean mask stacks; two empty masks agree perfectly (1.0)."""
    assert a.shape == b.shape and a.dtype == bool and b.dtype == bool and a.ndim == 3
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    inter, total = (a & b).sum(axis=1), a.sum(axis=1) + b.sum(axis=1)
    return np.where(total == 0, 1.0, 2 * inter / np.maximum(total, 1))


def predicted_area(mask: np.ndarray) -> np.ndarray:
    """Fraction of the image the model calls polyp. A trivial score: it asks
    only whether 'the model drew very little' already predicts failure."""
    assert mask.dtype == bool and mask.ndim == 3
    return mask.reshape(len(mask), -1).mean(axis=1)


def mean_confidence(prob: np.ndarray) -> np.ndarray:
    """Mean over pixels of max(p, 1-p): how far, on average, the model is from 50/50."""
    assert prob.ndim == 3 and prob.min() >= 0 and prob.max() <= 1
    p = prob.astype(np.float64).reshape(len(prob), -1)
    return np.maximum(p, 1 - p).mean(axis=1)


def foreground_confidence(prob: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean probability inside the predicted polyp. An empty prediction scores
    0.0 (least trustworthy): in this dataset nearly every frame has a polyp."""
    assert prob.shape == mask.shape and mask.dtype == bool
    p, m = prob.astype(np.float64).reshape(len(prob), -1), mask.reshape(len(mask), -1)
    count = m.sum(axis=1)
    return np.where(count == 0, 0.0, (p * m).sum(axis=1) / np.maximum(count, 1))


def negative_entropy(prob: np.ndarray) -> np.ndarray:
    """Minus the mean per-pixel binary entropy, in bits (0 = fully certain, -1 = all pixels at 50/50)."""
    assert prob.ndim == 3 and prob.min() >= 0 and prob.max() <= 1
    p = np.clip(prob.astype(np.float64).reshape(len(prob), -1), 1e-12, 1 - 1e-12)
    return (p * np.log2(p) + (1 - p) * np.log2(1 - p)).mean(axis=1)


def agreement(mask: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Mean Dice between the deployed mask (N,H,W) and K alternative masks
    (K,N,H,W) of the same images: the other orientations of the frame
    (test-time augmentation) or other trained models (ensemble)."""
    assert others.ndim == 4 and others.shape[1:] == mask.shape and len(others) >= 1
    return np.mean([_dice(mask, o) for o in others], axis=0)
