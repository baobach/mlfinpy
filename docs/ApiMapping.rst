.. _api-mapping:

###########
API Mapping
###########

mlfinpy keeps the package structure and public names of the open-source mlfinlab 0.12.3 layout where it can, so code
written against one moves to the other with few changes. This page lists every place where the two differ. Update it
in the same pull request whenever a reference name is ported or renamed.

Naming rules
============

* New modules keep the reference package and function names (``feature_importance``, ``backtest_statistics``,
  ``portfolio_optimization``, ``microstructural_features``, ``multi_product``, ``clustering``, ``codependence``).
* Parameter names follow the reference unless a dependency renamed them (for example scikit-learn's
  ``base_estimator`` -> ``estimator``) or the reference name was ambiguous. Every rename is listed below.
* Private helpers are not part of the API and are not mapped.

Packages and files
==================

.. list-table::
   :header-rows: 1
   :widths: 45 45 10

   * - Reference
     - mlfinpy
     - Change
   * - ``data_structures``
     - ``data_structure``
     - package
   * - ``data_structures.standard_data_structures``
     - ``data_structure.standard_bars``
     - file
   * - ``data_structures.time_data_structures``
     - ``data_structure.time_bars``
     - file
   * - ``data_structures.imbalance_data_structures``
     - ``data_structure.imbalance_bars``
     - file
   * - ``data_structures.run_data_structures``
     - ``data_structure.run_bars``
     - file
   * - ``datasets``
     - ``dataset``
     - package
   * - ``features.fracdiff``
     - ``util.frac_diff``
     - package
   * - ``util.misc``
     - ``util.helper``
     - file

Functions and classes
=====================

.. list-table::
   :header-rows: 1
   :widths: 40 40 20

   * - Reference
     - mlfinpy
     - Change
   * - ``labeling.apply_pt_sl_on_t1(close, events, pt_sl, molecule)``
     - ``labeling.triple_barriers(close, events, pt_sl, molecule)``
     - renamed
   * - ``data_structures.base_bars._crop_data_frame_in_batches``
     - ``util.helper.crop_data_frame_in_batches``
     - moved

Parameters
==========

.. list-table::
   :header-rows: 1
   :widths: 35 20 20 25

   * - Function or class
     - Reference
     - mlfinpy
     - Note
   * - ``BaseBars``, ``StandardBars``, ``EMA/ConstImbalanceBars``, ``EMA/ConstRunBars``
     - ``metric``
     - ``inform_bar_type``
     -
   * - ``BaseImbalanceBars``
     - ``metric``
     - ``immb_bar_type``
     -
   * - ``BaseRunBars``
     - ``metric``
     - ``run_bar_type``
     -
   * - ``BaseBars.run``
     - ``data``
     - ``raw_tick_data``
     -
   * - ``SequentiallyBootstrappedBagging{Classifier,Regressor}``
     - ``base_estimator``
     - ``estimator``
     - follows scikit-learn >= 1.2
   * - ``PurgedKFold``
     - ``embargo`` (int)
     - ``pct_embargo`` (float, default 0.0)
     - fraction of samples; the reference's own tests also use ``pct_embargo``
   * - ``CombinatorialPurgedKFold``
     - ``embargo``
     - ``embargo``
     - to be aligned with ``PurgedKFold`` (Phase 3)

Not yet in mlfinpy
==================

Within existing modules:

* ``cross_validation.PurgedSplit``
* ``util.volume_classifier.get_bvc_buy_volume``
* ``pd.Series`` (dynamic) thresholds in ``get_dollar_bars``, ``get_volume_bars``, ``get_tick_bars`` (#6)

Exported by the reference but not by mlfinpy (Phase 3):

* ``PurgedKFold`` from ``mlfinpy.cross_validation``
* ``plot_min_ffd`` from ``mlfinpy.util``
* ``bet_sizing``, ``cross_validation``, ``ensemble``, ``structural_breaks`` from the top-level ``mlfinpy`` package

Whole packages: ``feature_importance``, ``backtest_statistics``, ``portfolio_optimization``,
``microstructural_features``, ``multi_product``, ``clustering``, ``codependence``, ``online_portfolio_selection``,
and the labels ``tail_sets``, ``matrix_flags``, ``excess_over_mean``, ``excess_over_median``,
``return_vs_benchmark``. See :ref:`roadmap` for the order.

Tests
=====

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Reference
     - mlfinpy
   * - ``test_standard_data_structures.py``, ``test_time_data_structures.py``, ``test_imbalance_data_structures.py``
     - ``test_standard_data_structure.py``, ``test_time_data_structure.py``, ``test_imbalance_data_structure.py``
   * - ``test_fracdiff.py``
     - ``test_frac_diff.py``
   * - ``test_volatility_features.py::test_vol_features``
     - ``test_volatility.py::test_volatility``

Ported test files keep the reference file name unless the module was renamed.
