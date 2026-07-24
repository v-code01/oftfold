"""Why fold(unfold(x)) is not the identity, modelled on a 1D signal.

Unfold with a length-k window and stride 1 turns a length-L signal into L-k+1 overlapping windows.
Fold sums the windows back into a length-L signal: it is the adjoint of unfold, so a pixel that k
windows cover is added k times. Folding the unfold therefore multiplies each pixel by the number of
windows that cover it, the overlap count. For k=1 every pixel is covered once and the count is all
ones, so fold(unfold(x)) = x. For k>1 the interior count is k and the composition scales the signal
by the coverage vector, which is not the identity. The OFT Conv2d forward applies this composition
to the input with an identity rotation, so a freshly initialised adapter already changes the output.
"""
from __future__ import annotations


def unfold(x, k):
    """Overlapping length-k windows, stride 1: L-k+1 windows."""
    return [x[i:i + k] for i in range(len(x) - k + 1)]


def fold(windows, length, k):
    """Adjoint of unfold: scatter-add each window back to its positions."""
    out = [0.0] * length
    for i, w in enumerate(windows):
        for j in range(k):
            out[i + j] += w[j]
    return out


def coverage_count(length, k):
    """How many windows cover each pixel: fold(unfold(ones))."""
    return fold(unfold([1.0] * length, k), length, k)


def fold_unfold(x, k):
    """fold(unfold(x)) = x scaled elementwise by the overlap count."""
    return fold(unfold(x, k), len(x), k)


def is_identity(k, length=8):
    """fold(unfold(x)) == x iff every overlap count is 1 iff k == 1."""
    return all(c == 1 for c in coverage_count(length, k))


if __name__ == "__main__":
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    for k in (1, 2, 3):
        fu = fold_unfold(x, k)
        cov = coverage_count(len(x), k)
        gap = max(abs(a - b) for a, b in zip(fu, x))
        print(f"k={k}: coverage {cov}, fold(unfold(x)) {fu}, max|.-x| {gap:.1f}, identity={is_identity(k, len(x))}")
