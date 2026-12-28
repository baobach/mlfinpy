.. _roadmap:

#####################
Roadmap and Changelog
#####################

mlfinpy implements the methods of López de Prado, M. (2018), *Advances in Financial Machine Learning*, Wiley, and
related work. The package structure and public API follow the open-source mlfinlab 0.12.3 layout where it makes sense,
so that research code moves between the two easily; the implementation is written for mlfinpy. The name-by-name
mapping is in :ref:`api-mapping`.

Current state (0.1.3)
=====================

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Area
     - Status
     - Notes
   * - Financial data structures (Ch. 2)
     - Done
     - Standard, time, imbalance and run bars. Dynamic (``pd.Series``) thresholds are missing (#6).
   * - Filters (Ch. 2)
     - Done
     - CUSUM and z-score filters.
   * - Labeling (Ch. 3)
     - Done
     - Triple-barrier, meta-labeling, fixed horizon, raw return, trend scanning. Asymmetric barriers without a side
       are requested (#4).
   * - Sampling and sample weights (Ch. 4)
     - Done
     - Uniqueness, sequential bootstrap, return attribution and time-decay weights.
   * - Fractional differentiation (Ch. 5)
     - Done
     -
   * - Ensemble (Ch. 6)
     - Done, broken on new scikit-learn
     - Sequentially bootstrapped bagging fails with scikit-learn >= 1.6 (#14). No documentation page yet.
   * - Cross-validation (Ch. 7)
     - Partial
     - ``PurgedKFold``, ``CombinatorialPurgedKFold``. ``PurgedSplit`` missing; embargo parameter named
       inconsistently between the two classes. No documentation page yet.
   * - Feature importance (Ch. 8)
     - Missing
     -
   * - Bet sizing (Ch. 10)
     - Done
     - No documentation page yet.
   * - Backtest statistics (Ch. 14)
     - Missing
     -
   * - Portfolio optimisation (Ch. 16 and later work)
     - Missing
     - HRP, CLA, then NCO, HERC, TIC, mean-variance, risk estimators and metrics.
   * - Structural breaks (Ch. 17)
     - Done
     - No documentation page yet.
   * - Entropy and microstructural features (Ch. 18-19)
     - Missing
     - Includes bulk volume classification.
   * - Multi-product series (Ch. 2.4)
     - Missing
     - ETF trick, futures roll.
   * - Multiprocessing (Ch. 20)
     - Done
     -

Test suite: 166 tests in 21 files. The reference structure has 466 tests in 65 files; 165 of the 169 that cover modules
mlfinpy already has are matched, and 297 cover modules mlfinpy does not have yet.

Roadmap
=======

Work runs one phase at a time. Every item is a GitHub issue and lands through a pull request (see
:doc:`Contributing`). Tests come first: a module's suite is merged before its implementation.

Phase 1: Development pipeline
-----------------------------

Issue and PR templates, contributor guide, CI triggers, branch protection, labels and milestones (#17, #19).

Phase 2: Test migration
-----------------------

* Existing modules (#21): port the 4 missing reference cases (combinatorial purged CV, ``plot_min_ffd``) and the dynamic
  threshold assertions; make tests write to temporary directories; seed random generators.
* Missing modules (#22): add their suites as pending tests (``pytest.importorskip``), adapted to current pandas and
  scikit-learn (for example, no ``load_boston`` or ``base_estimator``), with the six small fixtures they need.
  Each suite switches on when its module lands.

Phase 3: Fix the current modules
--------------------------------

* Packaging: ``import mlfinpy`` fails after ``pip install mlfinpy`` because scikit-learn is declared as an optional
  extra (#27); keep the 66.7 MB tick sample out of the wheel (#26).
* Open issues: #14 (scikit-learn ``ensure_all_finite``), #5 (missing volume values), #6 (dynamic threshold), #4
  (asymmetric barriers).
* Cross-validation (#23): one embargo parameter name for both splitters; replace positional indexing on a ``DatetimeIndex``
  in ``CombinatorialPurgedKFold``; export ``PurgedKFold``.
* Exports (#24): ``plot_min_ffd`` from ``mlfinpy.util``; import every subpackage from ``mlfinpy``.
* Documentation pages for bet sizing, cross-validation, ensemble and structural breaks (#25).

Phase 4: Modules, one at a time
-------------------------------

Each module goes issue -> tests PR -> implementation PR -> documentation -> release.

#. Feature importance (Ch. 8): MDI, MDA, SFI, orthogonal features.
#. Backtest statistics (Ch. 14): Sharpe ratio variants, drawdown, bet timing; backtest haircuts.
#. Portfolio optimisation: HRP and CLA (Ch. 16) first, then risk estimators and metrics, NCO, HERC, TIC and
   mean-variance.
#. Microstructural and entropy features (Ch. 18-19), bulk volume classification.
#. Multi-product series (Ch. 2.4): ETF trick, futures roll.
#. ``PurgedSplit``.
#. Clustering (ONC, feature clusters) and codependence measures.
#. Additional labels: tail sets, matrix flags, excess over mean or median, return versus benchmark.
#. Online portfolio selection (optional; not part of López de Prado's work).

Changelog
=========

0.1.4 (unreleased)
------------------

- Fix ``import mlfinpy`` after ``pip install mlfinpy``: scikit-learn is now a required dependency instead of the
  ``optionals`` extra, which is removed (#27).
- CI: build the wheel, install it into a clean virtualenv without extras and import every subpackage.
- Fix ``SequentiallyBootstrappedBaggingClassifier`` and ``SequentiallyBootstrappedBaggingRegressor`` on
  scikit-learn >= 1.6, which renamed the ``check_X_y`` argument ``force_all_finite`` to ``ensure_all_finite``;
  scikit-learn 1.5 is still supported (#14).
- CI: run the test suite with the newest dependency versions that ``pyproject.toml`` allows, next to the locked ones.

0.1.3
-----

New module, bug fix and documentation release:

- Add the Bet Sizing module (Chapter 10): probability, dynamic, budget and reserve bet sizing, EF3M mixture fitting.
- Fix ``PurgedKFold`` so training labels that overlap the start of a test fold are purged (#11, #12).
- Replace deprecated pandas and NumPy calls.
- Docs: cite López de Prado, M. (2018), *Advances in Financial Machine Learning*, Wiley, on every page that
  implements the book; use note boxes for literature references.
- CI: move GitHub Actions to Node 24, run tests with single-threaded BLAS, cancel superseded runs.
- Python classifiers now match the supported versions (3.11+).

Known issue: ``SequentiallyBootstrappedBagging*`` fails with scikit-learn >= 1.6 (#14).

0.1.2
-----

- Add the Cross Validation module (Chapter 7): ``PurgedKFold``, ``CombinatorialPurgedKFold``, ``ml_cross_val_score``.
- Add the Sample Weights module (Chapter 4): weights by return attribution and time decay.
- Add the Structural Breaks module (Chapter 17): Chow-type, Chu-Stinchcombe-White CUSUM and SADF tests.
- Add Trend Scanning labels to the labeling module.
- Release workflow publishes to PyPI on tag push.

0.1.1
-----

Patch with additional method to label the data:

- Update Fixed-time horizon and Raw return labeling methods in the labeling module.
- Add tests for the new labeling methods.
- Update docs with detail articles and user guides.

To-do:
- Complete the user guide section.
- Add more tests to improve code coverage.
- Update ensemble module and cross-validation module.

0.1.0
-----

Initial release:

- Data Structure module
- Labeling module
- Sampling module
- Filters module
- Tests
- Docs
