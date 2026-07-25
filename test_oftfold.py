"""Tests: PEFT OFT Conv2d folds with the adjoint not the inverse, breaking the k>1 forward."""
from fold import fold_unfold, coverage_count, is_identity
from consequence import (fold_unfold_gap, identity_adapter_noop_gap, merge_vs_forward_gap)
from excerpt import (FOLD_IS_THE_ADJOINT_NOT_THE_INVERSE,
                     FORWARD_ROTATES_THE_INPUT_VIA_FOLD_UNFOLD,
                     IDENTITY_ADAPTER_NOT_A_NOOP_FOR_KERNEL_GT_1)

X = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_model_fold_unfold_identity_only_for_k1():
    assert is_identity(1, len(X))
    for k in (2, 3):
        assert not is_identity(k, len(X))


def test_model_fold_unfold_scales_by_coverage():
    for k in (1, 2, 3):
        cov = coverage_count(len(X), k)
        assert fold_unfold(X, k) == [x * c for x, c in zip(X, cov)]   # elementwise overlap scaling


def test_real_fold_unfold_gap_grows_with_kernel():
    assert fold_unfold_gap(1) < 1e-12          # no overlap: exact
    assert fold_unfold_gap(2) > 1.0
    assert fold_unfold_gap(3) > fold_unfold_gap(2)


def test_real_identity_adapter_not_noop_for_conv_k3():
    assert identity_adapter_noop_gap(1, "conv") < 1e-9       # 1x1 conv: exact no-op
    assert identity_adapter_noop_gap(3, "conv") > 1.0        # 3x3 conv: adapter changes output
    assert identity_adapter_noop_gap(3, "linear") < 1e-9     # Linear control: exact no-op


def test_real_merge_disagrees_with_forward_for_k3():
    assert merge_vs_forward_gap(1) < 1e-9       # 1x1: merge == forward
    assert merge_vs_forward_gap(3) > 1.0        # 3x3: merge diverges from forward


def test_excerpt_flags():
    assert FOLD_IS_THE_ADJOINT_NOT_THE_INVERSE is True
    assert FORWARD_ROTATES_THE_INPUT_VIA_FOLD_UNFOLD is True
    assert IDENTITY_ADAPTER_NOT_A_NOOP_FOR_KERNEL_GT_1 is True


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
