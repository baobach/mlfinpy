"""
Tests for Combinatorial Purged Cross-Validation (CPCV).

López de Prado, M. (2018), *Advances in Financial Machine Learning*, Wiley, Chapter 12.4 (CPCV, Figure 12.1 and
Table 12.1 for N=6, k=2). Purging and embargo follow Chapter 7.4 (Snippets 7.1-7.3): each test group covers the
interval from the start time of its first label to the end time of its last label, extended by the embargo when the
group is not at the end of the data, and every training label that overlaps that interval is purged.

Ported from the mlfinlab reference suite (``tests/test_combinatorial_cross_validation.py``). The reference fixture is
replaced with well-formed label spans: 100 daily bars, each label ends two bars after it starts. Expected values:

* Test groups come from ``numpy.array_split`` of 100 samples into 6 groups: positions 0-16, 17-33, 34-50, 51-66,
  67-82, 83-99. CPCV(6, 2) has C(6, 2) = 15 splits and phi[6, 2] = 5 backtest paths (reference test, AFML 12.4).
* Purging removes the 2 labels before a test group (they end inside it) and the 2 labels after it (they start before
  its last label ends).
* ``pct_embargo=0.05`` embargoes ``int(100 * 0.05) = 5`` labels after every test group that is not last (Snippet 7.2).

Open problems in ``CombinatorialPurgedKFold`` are tracked in #23, numbered as in the issue:
1. ``pct_embargo`` is not accepted (parameter is ``embargo``).
2. ``split()`` uses positional ``Series[int]`` lookups on a labelled index.
3. ``split()`` appends integer ``get_loc`` results; ``np.concatenate`` fails on a unique index.
4. ``self.embargo = 0`` inside the loop overwrites the configured embargo.
5. Leftover debug code after the loop raises once the generator is exhausted.
6. ``_fill_backtest_paths`` receives the per-label list before concatenation (ragged ``np.array``).
"""

import numpy as np
import pandas as pd
import pytest

from mlfinpy.cross_validation import CombinatorialPurgedKFold


@pytest.fixture
def info_sets():
    """
    100 labels on daily bars; each label ends two bars after it starts.
    """
    index = pd.date_range(start="2019-01-01", periods=100, freq="D")
    return pd.Series(index + pd.Timedelta("2D"), index=index)


def _two_labels_per_bar(bars, span):
    """
    Two labels start at every bar and end ``span`` later, so ``get_loc`` returns a slice for every label start.
    """
    index = bars.repeat(2)
    return pd.Series(index + span, index=index)


def _assert_disjoint(splits):
    for train, test in splits:
        assert np.intersect1d(train, test).size == 0


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="#23 problems 3, 5 and 6: integer get_loc results cannot be concatenated, the exhausted generator runs "
    "leftover debug code, and backtest paths are filled from the unconcatenated list",
)
def test_test_times(info_sets):
    """
    CPCV(6, 2) yields C(6, 2) = 15 splits with the test groups of the book example, and phi[6, 2] = 5 backtest paths.
    """
    cv_gen = CombinatorialPurgedKFold(n_splits=6, n_test_splits=2, samples_info_sets=info_sets)
    splits = list(cv_gen.split(info_sets))
    train_splits = [train for train, _ in splits]
    test_splits = [test for _, test in splits]

    assert len(splits) == 15
    _assert_disjoint(splits)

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
    np.testing.assert_array_equal(cv_gen.backtest_paths[0][0]["train"], train_splits[0])
    np.testing.assert_array_equal(cv_gen.backtest_paths[0][1]["train"], train_splits[0])
    np.testing.assert_array_equal(cv_gen.backtest_paths[1][0]["train"], train_splits[1])
    np.testing.assert_array_equal(cv_gen.backtest_paths[1][2]["train"], train_splits[5])
    np.testing.assert_array_equal(cv_gen.backtest_paths[-1][-1]["train"], train_splits[-1])
    np.testing.assert_array_equal(cv_gen.backtest_paths[-1][-2]["train"], train_splits[-1])


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="#23 problem 3: split() appends integer get_loc results, np.concatenate fails on a unique index",
)
def test_first_split_purges_overlapping_labels(info_sets):
    """
    Split 0 tests groups 0-16 and 17-33 (interval day 0 to day 35); labels 34 and 35 start inside it and are purged.
    """
    cv_gen = CombinatorialPurgedKFold(n_splits=6, n_test_splits=2, samples_info_sets=info_sets)
    train, test = next(iter(cv_gen.split(info_sets)))

    np.testing.assert_array_equal(test, np.arange(0, 34))
    np.testing.assert_array_equal(train, np.arange(36, 100))


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="#23 problems 1 and 4: pct_embargo is not accepted, and self.embargo = 0 overwrites the embargo "
    "(also needs problems 3 and 5)",
)
def test_purge_and_embargo(info_sets):
    """
    pct_embargo=0.05 on 100 samples embargoes the 5 labels after every test group that is not at the end of the data.
    """
    cv_gen = CombinatorialPurgedKFold(n_splits=6, n_test_splits=2, samples_info_sets=info_sets, pct_embargo=0.05)
    splits = list(cv_gen.split(info_sets))

    cv_gen_no_embargo = CombinatorialPurgedKFold(
        n_splits=6, n_test_splits=2, samples_info_sets=info_sets, pct_embargo=0.0
    )
    splits_no = list(cv_gen_no_embargo.split(info_sets))

    _assert_disjoint(splits)
    _assert_disjoint(splits_no)

    def embargoed(i):
        return set(splits_no[i][0]) - set(splits[i][0])

    # Test groups (1,2): positions 34-35 are purged, 36-40 embargoed
    assert embargoed(0) == set(range(36, 41))
    # Test groups (1,3): 17-18 and 51-52 are purged, 19-23 and 53-57 embargoed
    assert embargoed(1) == set(range(19, 24)) | set(range(53, 58))
    # Test groups (5,6): group 5 is followed by test group 6, and group 6 ends the data
    assert embargoed(-1) == set()
    # The embargo only removes labels
    assert all(set(splits[i][0]) <= set(splits_no[i][0]) for i in range(15))


@pytest.mark.filterwarnings("error:Series.__getitem__ treating keys as positions:FutureWarning")
@pytest.mark.xfail(
    strict=True,
    raises=(FutureWarning, KeyError),  # pandas 2.2 deprecation; pandas 3 treats the integer key as a label
    reason="#23 problem 2: positional Series[int] lookups on a DatetimeIndex (combinatorial.py:157,164,166)",
)
def test_split_uses_no_positional_label_lookup():
    """
    split must not rely on Series.__getitem__ with integer keys on a DatetimeIndex.

    Two labels start at every bar, so get_loc returns slices and problem 3 is not reached. Split 0 tests positions
    0-33 (bars 0-16, last label ends at bar 18) and purges positions 34-37 (bars 17-18).
    """
    samples_info_sets = _two_labels_per_bar(pd.date_range(start="2019-01-01", periods=50, freq="D"), pd.Timedelta("2D"))
    cv_gen = CombinatorialPurgedKFold(n_splits=6, n_test_splits=2, samples_info_sets=samples_info_sets)
    train, test = next(iter(cv_gen.split(samples_info_sets)))

    np.testing.assert_array_equal(test, np.arange(0, 34))
    np.testing.assert_array_equal(train, np.arange(38, 100))


@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason="#23 problem 2: positional Series[int] lookups fail on an integer index not starting at 0",
)
def test_split_integer_index_not_starting_at_zero():
    """
    Labels indexed by bar number 1000-1049, two per bar, each ending two bars later; same splits as the date case.
    """
    samples_info_sets = _two_labels_per_bar(pd.RangeIndex(1000, 1050), 2)
    cv_gen = CombinatorialPurgedKFold(n_splits=6, n_test_splits=2, samples_info_sets=samples_info_sets)
    train, test = next(iter(cv_gen.split(samples_info_sets)))

    np.testing.assert_array_equal(test, np.arange(0, 34))
    np.testing.assert_array_equal(train, np.arange(38, 100))


@pytest.mark.filterwarnings("ignore:Series.__getitem__ treating keys as positions:FutureWarning")
@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="#23 problem 5: leftover debug code after the split loop raises once the generator is exhausted",
)
def test_split_generator_can_be_exhausted():
    """
    list(split(X)) returns all 15 splits.

    Two labels start at every bar, so get_loc returns equal-length slices and problems 3 and 6 are not reached.
    The problem 2 deprecation warning is ignored here only; the problem 2 tests pin it.
    """
    samples_info_sets = _two_labels_per_bar(pd.date_range(start="2019-01-01", periods=50, freq="D"), pd.Timedelta("2D"))
    cv_gen = CombinatorialPurgedKFold(n_splits=6, n_test_splits=2, samples_info_sets=samples_info_sets)
    splits = list(cv_gen.split(samples_info_sets))

    assert len(splits) == 15
    _assert_disjoint(splits)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="#23 problem 6: _fill_backtest_paths receives the unconcatenated per-label list (ragged np.array)",
)
def test_backtest_paths_hold_split_train_indices():
    """
    After the first split, both path elements it tests hold its 1-D train indices.

    Two labels start at every bar and three at the last one (101 labels), so get_loc returns slices of unequal
    length and problem 3 is not reached. Split 0 tests positions 0-33 and purges 34-37.
    """
    index = pd.date_range(start="2019-01-01", periods=50, freq="D").repeat(2)
    index = index.append(index[-1:])
    samples_info_sets = pd.Series(index + pd.Timedelta("2D"), index=index)
    cv_gen = CombinatorialPurgedKFold(n_splits=6, n_test_splits=2, samples_info_sets=samples_info_sets)
    train, test = next(iter(cv_gen.split(samples_info_sets)))

    np.testing.assert_array_equal(test, np.arange(0, 34))
    np.testing.assert_array_equal(train, np.arange(38, 101))
    np.testing.assert_array_equal(cv_gen.backtest_paths[0][0]["train"], train)
    np.testing.assert_array_equal(cv_gen.backtest_paths[0][1]["train"], train)


def test_errors_raise_invalid_samples_info_sets():
    """
    samples_info_sets must be a pd.Series.
    """
    with pytest.raises(ValueError):
        CombinatorialPurgedKFold(n_splits=6, n_test_splits=3, samples_info_sets=[1, 2, 3, 4])


def test_split_raises_on_length_mismatch(info_sets):
    """
    split raises ValueError when X and samples_info_sets differ in length.
    """
    cv_gen = CombinatorialPurgedKFold(n_splits=6, n_test_splits=2, samples_info_sets=info_sets)

    with pytest.raises(ValueError):
        for _ in cv_gen.split(info_sets.iloc[2:]):
            pass
