"""The OFT Conv2d rotation path, quoted from PEFT, with the flags that name the fault.

peft 0.19.1 and current main are byte-identical here:
`src/peft/tuners/oft/layer.py`, `OFTRotationModule` and `Conv2d`.

OFT (orthogonal finetuning) rotates a layer's weight by a learned orthogonal matrix. For a Conv2d
the forward instead rotates the input: it unfolds the input into overlapping patches, rotates each
patch, and folds the patches back with `F.fold`. `F.fold` is the adjoint of the unfold, not its
inverse, so it sums the overlaps; for `kernel_size > 1` the composition `fold(unfold(x))` is not
`x`. The merge path rotates the flattened filter directly, the mathematically correct map, so the
forward and the merged weight disagree. The rotation is the identity at initialisation, yet the
forward already changes the output on a `kernel_size > 1` Conv2d.
"""
from __future__ import annotations

# OFTRotationModule._unfold, layer.py 189-213 (installed) / 190-214 (main): stride=1 overlapping
# patches.
#     stride_h = stride_w = 1
#     x_unfolded = x.unfold(2, kernel_height, stride_h).unfold(3, kernel_width, stride_w)
UNFOLD_USES_STRIDE_ONE_OVERLAPPING_PATCHES = True

# OFTRotationModule._fold, layer.py 215-244 (installed) / 216-245 (main): F.fold sums overlaps.
#     x_folded = F.fold(
#         x_reshaped.view(...),
#         output_size=(in_height, in_width),
#         kernel_size=(kernel_height, kernel_width),
#         stride=(1, 1),
#     )
FOLD_IS_THE_ADJOINT_NOT_THE_INVERSE = True

# OFTRotationModule.forward, layer.py 246-285: unfold, rotate, fold. With the identity rotation
# (oft_R = 0 at init => Cayley(0) = I) this reduces to base_conv(fold(unfold(x))), which is not
# base_conv(x) for kernel_size > 1.
#     if len(orig_shape) == 4:
#         x = self._unfold(x)
#     ... x_rotated_reshaped = einsum("...rk,rkc->...rc", x_reshaped, orth_rotate) ...
#     if len(orig_shape) == 4:
#         x_rotated = self._fold(x_rotated, orig_shape)
FORWARD_ROTATES_THE_INPUT_VIA_FOLD_UNFOLD = True

# Conv2d.merge, layer.py 821-876: rotates the flattened filter (out, in*k*k) directly, the correct
# map, so it disagrees with the forward.
#     oft_mat = self.get_delta_weight(active_adapter)
#     orig_weights = torch.mm(oft_mat, orig_weights.to(oft_mat.dtype))
MERGE_ROTATES_THE_FLATTENED_FILTER_DIRECTLY = True

# Consequence: a zero-initialised OFT-Conv2d adapter (identity rotation) is not a no-op for
# kernel_size > 1, and merge/merge_and_unload diverges from the forward. Both silent. kernel_size=1
# and Linear are exact (no overlap / no unfold). The fix is a true patch inverse, e.g. divide the
# folded result by the per-pixel overlap count (fold of ones), or rotate the weight as merge does.
IDENTITY_ADAPTER_NOT_A_NOOP_FOR_KERNEL_GT_1 = True
