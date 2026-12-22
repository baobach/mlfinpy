.. _roadmap:

#####################
Roadmap and Changelog
#####################

0.1.3
=====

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
=====

- Add the Cross Validation module (Chapter 7): ``PurgedKFold``, ``CombinatorialPurgedKFold``, ``ml_cross_val_score``.
- Add the Sample Weights module (Chapter 4): weights by return attribution and time decay.
- Add the Structural Breaks module (Chapter 17): Chow-type, Chu-Stinchcombe-White CUSUM and SADF tests.
- Add Trend Scanning labels to the labeling module.
- Release workflow publishes to PyPI on tag push.

0.1.1
=====

Patch with additional method to label the data:

- Update Fixed-time horizon and Raw return labeling methods in the labeling module.
- Add tests for the new labeling methods.
- Update docs with detail articles and user guides.

To-do:
- Complete the user guide section.
- Add more tests to improve code coverage.
- Update ensemble module and cross-validation module.

0.1.0
=====

Initial release:

- Data Structure module
- Labeling module
- Sampling module
- Filters module
- Tests
- Docs
