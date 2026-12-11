"""The eight flips / quarter-turns of a square image (the dihedral group).

The polyp models were trained with exactly these augmentations, so a model
that has learned the task should draw the same polyp whichever way up the
frame is. No pixel is interpolated: each transform is an exact permutation.
"""
import torch

TRANSFORMS = [(k, flip) for flip in (False, True) for k in range(4)]   # TRANSFORMS[0] is the identity


def apply(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    """Flip left-right (if asked), then rotate k quarter-turns. Acts on the last two dims."""
    assert x.shape[-1] == x.shape[-2], x.shape
    if flip:
        x = x.flip(-1)
    return torch.rot90(x, k, dims=(-2, -1))


def invert(y: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    """Undo apply(., k, flip): rotate back, then flip back."""
    assert y.shape[-1] == y.shape[-2], y.shape
    x = torch.rot90(y, -k, dims=(-2, -1))
    return x.flip(-1) if flip else x
