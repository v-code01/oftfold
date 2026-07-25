"""The consequence, shown through the real PEFT OFT Conv2d layer.

A zero-initialised OFT adapter has an identity rotation, so it must leave the model output
unchanged. On a kernel_size>1 Conv2d it does not: the forward unfolds and folds the input, and the
fold sums the overlaps, so the adapter changes the output before any training. Once the rotation is
non-trivial, the forward and the merged weight (which rotates the flattened filter) disagree. A 1x1
Conv2d and an nn.Linear are exact, isolating the fault to overlapping-patch fold/unfold. This module
drives the real library so the numbers are its own output.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from peft import OFTConfig, get_peft_model
from peft.tuners.oft.layer import OFTRotationModule

torch.set_default_dtype(torch.float64)


class _ConvModel(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.c = nn.Conv2d(4, 4, kernel_size=k, padding=0, bias=False)

    def forward(self, x):
        return self.c(x)


class _LinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Linear(8, 8, bias=False)

    def forward(self, x):
        return self.c(x)


def fold_unfold_gap(k, h=8, w=8, c=2):
    """The root cause: |fold(unfold(x)) - x| on the real OFTRotationModule helpers."""
    x = torch.randn(1, c, h, w)
    mod = OFTRotationModule.__new__(OFTRotationModule)
    mod.kernel_size = k
    return (mod._fold(mod._unfold(x), x.shape) - x).abs().max().item()


def identity_adapter_noop_gap(k, kind="conv"):
    """A fresh OFT adapter (identity rotation) forward versus the base output; should be 0."""
    torch.manual_seed(0)
    model = _ConvModel(k) if kind == "conv" else _LinearModel()
    x = torch.randn(2, 4, 10, 10) if kind == "conv" else torch.randn(3, 8)
    with torch.no_grad():
        base = model(x).clone()
    peft_model = get_peft_model(model, OFTConfig(target_modules=["c"], r=2, oft_block_size=0))
    peft_model.eval()
    with torch.no_grad():
        adapted = peft_model(x).clone()
    return (adapted - base).abs().max().item()


def merge_vs_forward_gap(k):
    """With a non-trivial rotation, the forward and the merged weight disagree; should be 0."""
    torch.manual_seed(0)
    model = _ConvModel(k)
    x = torch.randn(2, 4, 10, 10)
    peft_model = get_peft_model(model, OFTConfig(target_modules=["c"], r=2, oft_block_size=0))
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if "oft_R" in name and p.requires_grad:
                p.copy_(torch.randn_like(p) * 0.1)
    peft_model.eval()
    with torch.no_grad():
        forward = peft_model(x).clone()
    peft_model.merge_adapter()
    with torch.no_grad():
        merged = peft_model(x).clone()
    return (merged - forward).abs().max().item()


if __name__ == "__main__":
    print("root cause |fold(unfold(x)) - x|:")
    for k in (1, 2, 3):
        print(f"  k={k}: {fold_unfold_gap(k):.3e}")
    print("identity-init OFT adapter forward vs base (should be 0 = no-op):")
    print(f"  Conv2d k=1     : {identity_adapter_noop_gap(1, 'conv'):.3e}")
    print(f"  Conv2d k=3     : {identity_adapter_noop_gap(3, 'conv'):.3e}   <- not a no-op")
    print(f"  Linear control : {identity_adapter_noop_gap(3, 'linear'):.3e}")
    print("merge vs forward (should be 0):")
    print(f"  Conv2d k=1     : {merge_vs_forward_gap(1):.3e}")
    print(f"  Conv2d k=3     : {merge_vs_forward_gap(3):.3e}   <- merge disagrees with forward")
