"""
Tests for Combinatorial Purged Cross-Validation (CPCV).

López de Prado, M. (2018), *Advances in Financial Machine Learning*, Wiley, Chapter 12.3-12.4 (CPCV, Figure 12.1
and Table 12.1 for N=6, k=2). Purging and embargo follow Chapter 7.4 (Snippets 7.1-7.3).

Ported from the mlfinlab reference suite (``tests/test_combinatorial_cross_validation.py``). Expected values are the
reference test's values; the split boundaries follow from ``numpy.array_split`` of 100 samples into 6 groups
(sizes 17, 17, 17, 17, 16, 16).
"""

import pandas as pd
import pytest

from mlfinpy.cross_validation import CombinatorialPurgedKFold


@pytest.fixture
def info_sets():
    """
    Label spans of 100 samples: start times are daily, end times are one minute apart.
    """
    return pd.Series(
        index=pd.date_range(start="2019-01-01 00:00:00", periods=100, freq="D"),
        data=pd.date_range(start="2019-01-02 00:02:00", periods=100, freq="min"),
    )


def _collect_splits(cv_gen, X):
    train_splits, test_splits = [], []
    for train, test in cv_gen.split(X):
        train_splits.append(train)
        test_splits.append(test)
    return train_splits, test_splits


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="#23: split() cannot concatenate integer train locations on a unique index (combinatorial.py:183-190)",
)
def test_test_times(info_sets):
    """
    CPCV(6, 2) yields C(6, 2) = 15 splits with the test groups of the book example, and phi[6, 2] = 5 backtest paths.
    """
    cv_gen = CombinatorialPurgedKFold(n_splits=6, n_test_splits=2, samples_info_sets=info_sets)
    train_splits, test_splits = _collect_splits(cv_gen, info_sets)

    assert len(test_splits) == 15

    # Test groups (1,2), (1,3), (1,4), (1,5), (1,6) of the book example (Chapter 12.4)
    for test_idx, (start_idx, end_idx) in zip(test_splits[:5], [(0, 33), (0, 50), (0, 67), (0, 83), (0, 99)]):
        assert test_idx[0] == start_idx
        assert test_idx[-1] == end_idx

    # Test groups (3,5), (3,6), (4,5), (4,6), (5,6)
    for test_idx, (start_idx, end_idx) in zip(test_splits[-5:], [(34, 83), (34, 99), (51, 83), (51, 99), (68, 99)]):
        assert test_idx[0] == start_idx
        assert test_idx[-1] == end_idx

    # Backtest paths: phi[N, 2] = N - 1
    assert len(cv_gen.backtest_paths) == cv_gen.n_splits - 1
    assert (cv_gen.backtest_paths[0][0]["train"] == train_splits[0]).all()
    assert (cv_gen.backtest_paths[0][1]["train"] == train_splits[0]).all()
    assert (cv_gen.backtest_paths[1][0]["train"] == train_splits[1]).all()
    assert (cv_gen.backtest_paths[1][2]["train"] == train_splits[5]).all()
    assert (cv_gen.backtest_paths[-1][-1]["train"] == train_splits[-1]).all()
    assert (cv_gen.backtest_paths[-1][-2]["train"] == train_splits[-1]).all()


@pytest.mark.xfail(
    strict=True, raises=TypeError, reason="#23: CombinatorialPurgedKFold does not accept pct_embargo yet"
)
def test_purge_and_embargo(info_sets):
    """
    pct_embargo=0.05 on 100 samples embargoes 5 samples after every test group that is not at the end of the data.
    """
    cv_gen = CombinatorialPurgedKFold(n_splits=6, n_test_splits=2, samples_info_sets=info_sets, pct_embargo=0.05)
    train_splits, _ = _collect_splits(cv_gen, info_sets)

    cv_gen_no_embargo = CombinatorialPurgedKFold(
        n_splits=6, n_test_splits=2, samples_info_sets=info_sets, pct_embargo=0.0
    )
    train_splits_no, _ = _collect_splits(cv_gen_no_embargo, info_sets)

    assert len(train_splits_no[0]) - len(train_splits[0]) == 5  # test groups (1,2): one embargo
    assert len(train_splits_no[1]) - len(train_splits[1]) == 10  # test groups (1,3): two embargoes
    assert len(train_splits_no[-1]) - len(train_splits[-1]) == 0  # test groups (5,6): last group is not embargoed


@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.xfail(
    strict=True,
    raises=FutureWarning,
    reason="#23: positional Series[int] lookups on a DatetimeIndex (combinatorial.py:157,164,166)",
)
def test_split_uses_no_positional_label_lookup(info_sets):
    """
    split must not rely on Series.__getitem__ with integer keys on a DatetimeIndex (deprecated in pandas 2.2,
    label-based in pandas 3).
    """
    cv_gen = CombinatorialPurgedKFold(n_splits=6, n_test_splits=2, samples_info_sets=info_sets)
    train_splits, test_splits = _collect_splits(cv_gen, info_sets)

    assert len(train_splits) == len(test_splits) == 15


def test_errors_raise_invalid_samples_info_sets():
    """
    samples_info_sets must be a pd.Series.
    """
    with pytest.raises(ValueError):
        CombinatorialPurgedKFold(n_splits=6, n_test_splits=3, samples_info_sets=[1, 2, 3, 4])


@pytest.mark.xfail(
    strict=True, raises=TypeError, reason="#23: CombinatorialPurgedKFold does not accept pct_embargo yet"
)
def test_errors_raise_length_mismatch(info_sets):
    """
    split raises ValueError when X and samples_info_sets differ in length.
    """
    cv_gen = CombinatorialPurgedKFold(n_splits=6, n_test_splits=2, samples_info_sets=info_sets, pct_embargo=0.05)

    with pytest.raises(ValueError):
        for _ in cv_gen.split(info_sets.iloc[2:]):
            pass
